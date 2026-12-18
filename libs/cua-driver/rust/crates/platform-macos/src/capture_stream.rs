//! Persistent self-excluding ScreenCaptureKit (`SCStream`) frame cache (macOS).
//!
//! Maintains a warm `SCStream` receiving BGRA frames from the main display with
//! `SCContentFilter::create().with_display(...).with_excluding_windows(...)` so
//! agent overlays, virtual cursors, annotation HUDs, and preview panels never
//! occlude model vision.
//!
//! Callers register and unregister excluded `CGWindowID`s through the
//! thread-safe exclusion registry (`register_excluded_window_id`,
//! `unregister_excluded_window_id`, `excluded_window_ids`). The active cursor
//! overlay window ID (`crate::cursor::overlay::overlay_window_id()`) is always
//! unioned automatically. Whenever the excluded window set, target display ID,
//! or `display_generation` changes, the stream's `SCContentFilter` is updated
//! in-place or rebuilt before serving a frame.

use core_graphics::display::CGMainDisplayID;
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::{CompressionType, FilterType as PngFilterType, PngEncoder};
use image::{ExtendedColorType, ImageEncoder};
use screencapturekit::cm::{CMSampleBuffer, CMSampleBufferExt, CMSampleBufferSCExt, CMTime, SCFrameStatus};
use screencapturekit::prelude::{
    PixelFormat, SCContentFilter, SCShareableContent, SCStream, SCStreamConfiguration,
    SCStreamOutputTrait, SCStreamOutputType,
};
use screencapturekit::stream::delegate_trait::StreamCallbacks;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

use crate::display_fence;

/// Upper bound on captured frame dimensions to prevent unbounded allocations.
const MAX_STREAM_CAPTURE_DIM: u32 = 16_384;
/// Maximum time to wait for the first frame after starting a fresh `SCStream`.
const FIRST_FRAME_TIMEOUT: Duration = Duration::from_millis(2_000);
/// Maximum time to wait for a post-filter-update frame before rebuilding.
const FILTER_UPDATE_FRAME_TIMEOUT: Duration = Duration::from_millis(450);

// ── Thread-safe excluded-window registry ─────────────────────────────────────

struct ExclusionRegistry {
    ids: Mutex<BTreeSet<u32>>,
    epoch: AtomicU64,
    cached_snapshot: RwLock<(u64, Option<u32>, Arc<[u32]>)>,
}

impl ExclusionRegistry {
    fn new() -> Self {
        Self {
            ids: Mutex::new(BTreeSet::new()),
            epoch: AtomicU64::new(1),
            cached_snapshot: RwLock::new((0, None, Arc::from([] as [u32; 0]))),
        }
    }

    fn register(&self, window_id: u32) -> bool {
        if window_id == 0 {
            return false;
        }
        let mut guard = self.ids.lock().unwrap_or_else(|e| e.into_inner());
        let inserted = guard.insert(window_id);
        if inserted {
            self.epoch.fetch_add(1, Ordering::AcqRel);
        }
        inserted
    }

    fn unregister(&self, window_id: u32) -> bool {
        if window_id == 0 {
            return false;
        }
        let mut guard = self.ids.lock().unwrap_or_else(|e| e.into_inner());
        let removed = guard.remove(&window_id);
        if removed {
            self.epoch.fetch_add(1, Ordering::AcqRel);
        }
        removed
    }

    fn has_registered(&self) -> bool {
        !self.ids.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    fn snapshot_arc_with_overlay(&self, overlay_id: Option<u32>) -> Arc<[u32]> {
        let epoch = self.epoch.load(Ordering::Acquire);
        {
            let cache = self
                .cached_snapshot
                .read()
                .unwrap_or_else(|e| e.into_inner());
            if cache.0 == epoch && cache.1 == overlay_id {
                return Arc::clone(&cache.2);
            }
        }
        let ids = {
            let guard = self.ids.lock().unwrap_or_else(|e| e.into_inner());
            merge_excluded_window_ids(&guard, overlay_id)
        };
        let arc: Arc<[u32]> = Arc::from(ids);
        let mut cache = self
            .cached_snapshot
            .write()
            .unwrap_or_else(|e| e.into_inner());
        *cache = (epoch, overlay_id, Arc::clone(&arc));
        arc
    }

    #[cfg(test)]
    fn snapshot_with_overlay(&self, overlay_id: Option<u32>) -> Vec<u32> {
        self.snapshot_arc_with_overlay(overlay_id).to_vec()
    }

    #[cfg(test)]
    fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }
}

fn exclusion_registry() -> &'static ExclusionRegistry {
    static REGISTRY: OnceLock<ExclusionRegistry> = OnceLock::new();
    REGISTRY.get_or_init(ExclusionRegistry::new)
}

/// Union registered excluded window IDs with an optional overlay `CGWindowID`,
/// filtering out `0` and returning a deterministically sorted, deduplicated list.
pub(crate) fn merge_excluded_window_ids(
    registered: &BTreeSet<u32>,
    overlay_id: Option<u32>,
) -> Vec<u32> {
    let mut ids: Vec<u32> = Vec::with_capacity(registered.len() + usize::from(overlay_id.is_some()));
    for &id in registered {
        if id != 0 {
            ids.push(id);
        }
    }
    if let Some(overlay) = overlay_id {
        if overlay != 0 && ids.binary_search(&overlay).is_err() {
            ids.push(overlay);
            ids.sort_unstable();
        }
    }
    ids
}

/// Register an agent-owned `CGWindowID` (overlay, HUD, virtual cursor, PiP,
/// annotation panel) to exclude from `SCStream` display captures.
pub fn register_excluded_window_id(window_id: u32) {
    let _ = exclusion_registry().register(window_id);
}

/// Unregister a previously excluded `CGWindowID`.
pub fn unregister_excluded_window_id(window_id: u32) {
    let _ = exclusion_registry().unregister(window_id);
}

/// Returns `true` when at least one auxiliary agent window ID is explicitly
/// registered in the exclusion registry (independent of the cursor overlay
/// window, which tracks its own visibility via `overlay_may_show_pixels()`).
pub fn has_registered_excluded_windows() -> bool {
    exclusion_registry().has_registered()
}

/// Zero-allocation cached snapshot of excluded `CGWindowID`s for hot-path
/// capture checks.
pub fn excluded_window_ids_arc() -> Arc<[u32]> {
    exclusion_registry().snapshot_arc_with_overlay(crate::cursor::overlay::overlay_window_id())
}

/// Return the sorted, deduplicated set of `CGWindowID`s excluded from display
/// capture, always unioning registered IDs with the active cursor overlay
/// window ID when present.
pub fn excluded_window_ids() -> Vec<u32> {
    excluded_window_ids_arc().to_vec()
}

// ── Warm frame representation & encoding ─────────────────────────────────────

/// Immutable BGRA frame captured by the warm `SCStream` receiver.
#[derive(Debug)]
pub struct WarmDisplayFrame {
    pub width: u32,
    pub height: u32,
    pub display_id: u32,
    pub display_generation: u64,
    pub captured_monotonic_ns: u64,
    pub filter_epoch: u64,
    pub frame_seq: u64,
    pub excluded_window_ids: Vec<u32>,
    pub bgra: Vec<u8>,
}

/// Encoded display capture along with its fence metadata.
#[derive(Debug)]
pub struct WarmDisplayCapture {
    pub bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub display_id: u32,
    pub display_generation: u64,
    pub captured_monotonic_ns: u64,
    pub excluded_window_ids: Vec<u32>,
}

/// Convert packed BGRA8 pixels to packed RGBA8 into `dst` (single pass, reusing
/// allocation to avoid kernel page-fault overhead on Retina framebuffers).
pub fn bgra_to_rgba_into(bgra: &[u8], dst: &mut Vec<u8>) {
    let len = bgra.len() & !3;
    if dst.len() < len {
        dst.resize(len, 0);
    } else {
        dst.truncate(len);
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on all aarch64 targets (including Apple Silicon);
        // both slices have equal length `len` and are accessed strictly in-bounds.
        unsafe {
            bgra_to_rgba_neon(&bgra[..len], &mut dst[..len]);
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    for (src_px, dst_px) in bgra[..len].chunks_exact(4).zip(dst.chunks_exact_mut(4)) {
        dst_px[0] = src_px[2]; // R
        dst_px[1] = src_px[1]; // G
        dst_px[2] = src_px[0]; // B
        dst_px[3] = src_px[3]; // A
    }
}

/// Convert packed BGRA8 pixels to packed RGB8 (dropping alpha) into `dst`.
pub fn bgra_to_rgb_into(bgra: &[u8], dst: &mut Vec<u8>) {
    let _ = bgra_to_rgb_and_check_opaque(bgra, dst);
}

/// Convert packed BGRA8 pixels to packed RGB8 into `dst` in a single pass,
/// returning `true` when every pixel is fully opaque (`alpha == 255`).
pub fn bgra_to_rgb_and_check_opaque(bgra: &[u8], dst: &mut Vec<u8>) -> bool {
    let pixel_count = bgra.len() / 4;
    let target_len = pixel_count * 3;
    if dst.len() < target_len {
        dst.resize(target_len, 0);
    } else {
        dst.truncate(target_len);
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64; slices have exact lengths
        // `pixel_count * 4` and `pixel_count * 3`.
        return unsafe {
            bgra_to_rgb_and_check_opaque_neon(&bgra[..pixel_count * 4], &mut dst[..target_len])
        };
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut alpha_and = 0xFFu8;
        for (src_px, dst_px) in bgra[..pixel_count * 4]
            .chunks_exact(4)
            .zip(dst[..target_len].chunks_exact_mut(3))
        {
            dst_px[0] = src_px[2]; // R
            dst_px[1] = src_px[1]; // G
            dst_px[2] = src_px[0]; // B
            alpha_and &= src_px[3];
        }
        alpha_and == 0xFF
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn bgra_to_rgba_neon(src: &[u8], dst: &mut [u8]) {
    use std::arch::aarch64::{uint8x16x4_t, vld4q_u8, vst4q_u8};

    let pixels = src.len() / 4;
    let vec_pixels = pixels & !15;
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;
    while i < vec_pixels {
        let px = vld4q_u8(src_ptr.add(i * 4));
        let swapped = uint8x16x4_t(px.2, px.1, px.0, px.3);
        vst4q_u8(dst_ptr.add(i * 4), swapped);
        i += 16;
    }
    for (s, d) in src[vec_pixels * 4..]
        .chunks_exact(4)
        .zip(dst[vec_pixels * 4..].chunks_exact_mut(4))
    {
        d[0] = s[2];
        d[1] = s[1];
        d[2] = s[0];
        d[3] = s[3];
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn bgra_to_rgb_and_check_opaque_neon(src: &[u8], dst: &mut [u8]) -> bool {
    use std::arch::aarch64::{uint8x16x3_t, vandq_u8, vdupq_n_u8, vld4q_u8, vminvq_u8, vst3q_u8};

    let pixels = src.len() / 4;
    let vec_pixels = pixels & !15;
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let mut alpha_acc = vdupq_n_u8(0xFF);
    let mut i = 0usize;
    while i < vec_pixels {
        let px = vld4q_u8(src_ptr.add(i * 4));
        alpha_acc = vandq_u8(alpha_acc, px.3);
        let rgb = uint8x16x3_t(px.2, px.1, px.0);
        vst3q_u8(dst_ptr.add(i * 3), rgb);
        i += 16;
    }
    let mut alpha_and = vminvq_u8(alpha_acc);
    for (s, d) in src[vec_pixels * 4..]
        .chunks_exact(4)
        .zip(dst[vec_pixels * 3..].chunks_exact_mut(3))
    {
        d[0] = s[2];
        d[1] = s[1];
        d[2] = s[0];
        alpha_and &= s[3];
    }
    alpha_and == 0xFF
}

thread_local! {
    static RGBA_SCRATCH_BUF: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    static RGB_SCRATCH_BUF: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Fast in-memory PNG encoding from tightly-packed BGRA8 pixels.
///
/// Display captures from ScreenCaptureKit are fully opaque (`alpha == 255`);
/// converting to packed `Rgb8` cuts filter + deflate volume by 25% while
/// preserving exact RGB pixels. If any pixel has `alpha < 255`, falls back to
/// `Rgba8` so transparency is preserved losslessly.
pub fn encode_bgra_to_png_fast(bgra: &[u8], width: u32, height: u32) -> anyhow::Result<Vec<u8>> {
    let expected = (width as u64)
        .checked_mul(height as u64)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| anyhow::anyhow!("BGRA buffer dimension overflow for {width}x{height}"))?;
    if bgra.len() as u64 != expected {
        anyhow::bail!(
            "encode_bgra_to_png_fast: buffer len {} != {width}*{height}*4 ({expected})",
            bgra.len()
        );
    }
    RGB_SCRATCH_BUF.with(|rgb_cell| {
        let mut rgb = rgb_cell.borrow_mut();
        if bgra_to_rgb_and_check_opaque(bgra, &mut rgb) {
            let mut out = Vec::with_capacity((rgb.len() / 6).max(4096));
            let encoder = PngEncoder::new_with_quality(
                &mut out,
                CompressionType::Fast,
                PngFilterType::Up,
            );
            encoder.write_image(&rgb, width, height, ExtendedColorType::Rgb8)?;
            return Ok(out);
        }
        drop(rgb);
        RGBA_SCRATCH_BUF.with(|rgba_cell| {
            let mut rgba = rgba_cell.borrow_mut();
            bgra_to_rgba_into(bgra, &mut rgba);
            let mut out = Vec::with_capacity((bgra.len() / 6).max(4096));
            let encoder = PngEncoder::new_with_quality(
                &mut out,
                CompressionType::Fast,
                PngFilterType::Up,
            );
            encoder.write_image(&rgba, width, height, ExtendedColorType::Rgba8)?;
            Ok(out)
        })
    })
}

/// Fast in-memory JPEG encoding from tightly-packed BGRA8 pixels.
pub fn encode_bgra_to_jpeg_fast(
    bgra: &[u8],
    width: u32,
    height: u32,
    quality: u8,
) -> anyhow::Result<Vec<u8>> {
    let expected = (width as u64)
        .checked_mul(height as u64)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| anyhow::anyhow!("BGRA buffer dimension overflow for {width}x{height}"))?;
    if bgra.len() as u64 != expected {
        anyhow::bail!(
            "encode_bgra_to_jpeg_fast: buffer len {} != {width}*{height}*4 ({expected})",
            bgra.len()
        );
    }
    RGB_SCRATCH_BUF.with(|cell| {
        let mut rgb = cell.borrow_mut();
        bgra_to_rgb_into(bgra, &mut rgb);
        let mut out = Vec::with_capacity(rgb.len() / 12);
        let mut encoder = JpegEncoder::new_with_quality(&mut out, quality.clamp(1, 95));
        encoder.encode(&rgb, width, height, ExtendedColorType::Rgb8)?;
        Ok(out)
    })
}

/// Strip optional row-stride padding from a locked BGRA pixel buffer into a
/// tightly-packed `Vec<u8>`.
pub(crate) fn copy_bgra_rows(
    src: &[u8],
    width: usize,
    height: usize,
    bytes_per_row: usize,
) -> anyhow::Result<Vec<u8>> {
    let row_bytes = width
        .checked_mul(4)
        .ok_or_else(|| anyhow::anyhow!("BGRA row size overflow for width {width}"))?;
    if bytes_per_row < row_bytes {
        anyhow::bail!("bytes_per_row ({bytes_per_row}) < width*4 ({row_bytes})");
    }
    let min_src_len = bytes_per_row
        .checked_mul(height)
        .ok_or_else(|| anyhow::anyhow!("BGRA source slice overflow"))?;
    if src.len() < min_src_len {
        anyhow::bail!(
            "locked pixel buffer too short: {} < {min_src_len}",
            src.len()
        );
    }
    if bytes_per_row == row_bytes {
        return Ok(src[..min_src_len].to_vec());
    }
    let total = row_bytes
        .checked_mul(height)
        .ok_or_else(|| anyhow::anyhow!("packed BGRA buffer size overflow"))?;
    let mut packed = Vec::with_capacity(total);
    for row in 0..height {
        let start = row * bytes_per_row;
        packed.extend_from_slice(&src[start..start + row_bytes]);
    }
    Ok(packed)
}

// ── Persistent warm SCStream receiver & manager ──────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq)]
struct StreamConfigSignature {
    display_id: u32,
    display_generation: u64,
    excluded_ids: Vec<u32>,
}

struct WarmStreamShared {
    display_id: u32,
    display_generation: u64,
    active_filter_epoch: AtomicU64,
    next_frame_seq: AtomicU64,
    waiter_count: AtomicU64,
    stream_failed: AtomicBool,
    excluded_ids: RwLock<Vec<u32>>,
    latest_frame: RwLock<Option<Arc<WarmDisplayFrame>>>,
    wait_lock: Mutex<u64>,
    frame_ready: Condvar,
}

impl WarmStreamShared {
    fn new(display_id: u32, display_generation: u64, excluded_ids: Vec<u32>) -> Self {
        Self {
            display_id,
            display_generation,
            active_filter_epoch: AtomicU64::new(1),
            next_frame_seq: AtomicU64::new(1),
            waiter_count: AtomicU64::new(0),
            stream_failed: AtomicBool::new(false),
            excluded_ids: RwLock::new(excluded_ids),
            latest_frame: RwLock::new(None),
            wait_lock: Mutex::new(0),
            frame_ready: Condvar::new(),
        }
    }

    fn load_latest_frame(&self) -> Option<Arc<WarmDisplayFrame>> {
        self.latest_frame
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(Arc::clone)
    }

    fn publish_frame(&self, frame: Arc<WarmDisplayFrame>) {
        let seq = frame.frame_seq;
        {
            let mut slot = self.latest_frame.write().unwrap_or_else(|e| e.into_inner());
            *slot = Some(frame);
        }
        if self.waiter_count.load(Ordering::Acquire) > 0 {
            let mut guard = self.wait_lock.lock().unwrap_or_else(|e| e.into_inner());
            *guard = seq;
            self.frame_ready.notify_all();
        }
    }

    fn mark_failed(&self) {
        self.stream_failed.store(true, Ordering::Release);
        let _guard = self.wait_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.frame_ready.notify_all();
    }

    fn clear_latest_frame(&self) {
        let mut slot = self.latest_frame.write().unwrap_or_else(|e| e.into_inner());
        *slot = None;
    }

    fn wait_for_filter_epoch(
        &self,
        required_epoch: u64,
        min_monotonic_ns: u64,
        timeout: Duration,
    ) -> anyhow::Result<Arc<WarmDisplayFrame>> {
        struct WaiterGuard<'a>(&'a AtomicU64);
        impl Drop for WaiterGuard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::AcqRel);
            }
        }
        self.waiter_count.fetch_add(1, Ordering::AcqRel);
        let _waiter_guard = WaiterGuard(&self.waiter_count);

        let deadline = Instant::now() + timeout;
        loop {
            if let Some(frame) = self.load_latest_frame() {
                if frame.filter_epoch >= required_epoch
                    && frame.captured_monotonic_ns >= min_monotonic_ns
                {
                    return Ok(frame);
                }
            }
            if self.stream_failed.load(Ordering::Acquire) {
                anyhow::bail!("warm SCStream stopped with an error before delivering a frame");
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                anyhow::bail!(
                    "warm SCStream timed out after {} ms waiting for frame (filter_epoch={required_epoch})",
                    timeout.as_millis()
                );
            }
            let guard = self.wait_lock.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(frame) = self.load_latest_frame() {
                if frame.filter_epoch >= required_epoch
                    && frame.captured_monotonic_ns >= min_monotonic_ns
                {
                    return Ok(frame);
                }
            }
            if self.stream_failed.load(Ordering::Acquire) {
                anyhow::bail!("warm SCStream stopped with an error before delivering a frame");
            }
            let (_guard, _) = self
                .frame_ready
                .wait_timeout(guard, remaining)
                .unwrap_or_else(|e| e.into_inner());
        }
    }
}

struct WarmStreamOutputHandler {
    shared: Arc<WarmStreamShared>,
}

impl SCStreamOutputTrait for WarmStreamOutputHandler {
    fn did_output_sample_buffer(&self, sample_buffer: CMSampleBuffer, of_type: SCStreamOutputType) {
        if of_type != SCStreamOutputType::Screen {
            return;
        }
        // Only publish frames that contain complete rendered pixels. `Idle`
        // frames indicate the display did not change since the last complete
        // frame, so preserving the last `Complete` frame is exact.
        if sample_buffer.frame_status() != Some(SCFrameStatus::Complete) {
            return;
        }
        // Capture fence state at callback entry (before pixel copy) so an
        // in-flight callback that began before `update_content_filter` finished
        // can never inherit the post-update filter epoch or timestamp, and any
        // frame arriving after a display reconfiguration is dropped immediately.
        let captured_monotonic_ns = display_fence::monotonic_now_ns();
        let filter_epoch = self.shared.active_filter_epoch.load(Ordering::Acquire);
        let excluded_window_ids = self
            .shared
            .excluded_ids
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if display_fence::current_display_generation() != self.shared.display_generation {
            return;
        }

        let Some(pixel_buffer) = sample_buffer.image_buffer() else {
            return;
        };
        let Ok(guard) = pixel_buffer.lock_read_only() else {
            return;
        };
        let width = guard.width();
        let height = guard.height();
        let bytes_per_row = guard.bytes_per_row();
        if width == 0
            || height == 0
            || width > MAX_STREAM_CAPTURE_DIM as usize
            || height > MAX_STREAM_CAPTURE_DIM as usize
        {
            return;
        }
        let Ok(bgra) = copy_bgra_rows(guard.as_slice(), width, height, bytes_per_row) else {
            return;
        };
        drop(guard);

        // Re-check display generation after copying pixels so a mid-copy display
        // switch cannot publish a stale frame.
        if display_fence::current_display_generation() != self.shared.display_generation {
            return;
        }

        let frame_seq = self.shared.next_frame_seq.fetch_add(1, Ordering::AcqRel);
        let frame = Arc::new(WarmDisplayFrame {
            width: width as u32,
            height: height as u32,
            display_id: self.shared.display_id,
            display_generation: self.shared.display_generation,
            captured_monotonic_ns,
            filter_epoch,
            frame_seq,
            excluded_window_ids,
            bgra,
        });
        self.shared.publish_frame(frame);
    }
}

struct ActiveWarmStream {
    stream: SCStream,
    signature: StreamConfigSignature,
    matched_excluded_ids: Vec<u32>,
    shared: Arc<WarmStreamShared>,
}

impl ActiveWarmStream {
    fn is_healthy(&self) -> bool {
        !self.shared.stream_failed.load(Ordering::Acquire)
    }

    fn matches(&self, target: &StreamConfigSignature, required_excluded_id: Option<u32>) -> bool {
        self.is_healthy()
            && self.signature == *target
            && required_excluded_id
                .is_none_or(|req| self.matched_excluded_ids.binary_search(&req).is_ok())
    }
}

impl Drop for ActiveWarmStream {
    fn drop(&mut self) {
        let _ = self.stream.stop_capture();
    }
}

fn warm_stream_slot() -> &'static Mutex<Option<ActiveWarmStream>> {
    static STREAM: OnceLock<Mutex<Option<ActiveWarmStream>>> = OnceLock::new();
    STREAM.get_or_init(|| Mutex::new(None))
}

fn rounded_stream_dim(value: f64, label: &str) -> anyhow::Result<u32> {
    if !value.is_finite() || value <= 0.0 {
        anyhow::bail!("invalid SCStream {label}: {value}");
    }
    let rounded = value.round();
    if !rounded.is_finite() || rounded < 1.0 || rounded > f64::from(MAX_STREAM_CAPTURE_DIM) {
        anyhow::bail!("SCStream {label} {rounded} out of range 1..={MAX_STREAM_CAPTURE_DIM}");
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    Ok(rounded as u32)
}

/// Silent Screen Recording TCC preflight (`CGPreflightScreenCaptureAccess`).
///
/// Always checked before invoking `SCShareableContent::get()`, `SCStream`, or
/// `SCScreenshotManager` so ungranted/unsigned test or benchmark binaries
/// never trigger macOS TCC permission popups.
pub fn screen_capture_preflight_granted() -> bool {
    crate::permissions::status::screen_recording_granted()
}

fn build_display_filter_and_config(
    display_id: u32,
    excluded_ids: &[u32],
    required_excluded_id: Option<u32>,
) -> anyhow::Result<(SCContentFilter, SCStreamConfiguration, Vec<u32>)> {
    if !screen_capture_preflight_granted() {
        anyhow::bail!(
            "Screen Recording permission not granted (CGPreflightScreenCaptureAccess returned false)"
        );
    }
    let content = SCShareableContent::get()
        .map_err(|e| anyhow::anyhow!("SCShareableContent::get failed: {e}"))?;
    let display = content
        .displays()
        .into_iter()
        .find(|d| d.display_id() == display_id)
        .ok_or_else(|| {
            anyhow::anyhow!("ScreenCaptureKit does not list display {display_id}")
        })?;

    let windows = content.windows();
    let mut matched_windows = Vec::new();
    let mut matched_ids = Vec::new();
    for window in &windows {
        let wid = window.window_id();
        if excluded_ids.binary_search(&wid).is_ok() {
            matched_windows.push(window);
            matched_ids.push(wid);
        }
    }
    matched_ids.sort_unstable();
    matched_ids.dedup();

    if let Some(required) = required_excluded_id {
        if matched_ids.binary_search(&required).is_err() {
            anyhow::bail!(
                "ScreenCaptureKit does not list required excluded window {required}"
            );
        }
    }

    let mut filter = SCContentFilter::create()
        .with_display(&display)
        .with_excluding_windows(&matched_windows)
        .build();
    filter.set_include_menu_bar(true);

    let scale = f64::from(filter.point_pixel_scale()).max(1.0);
    let rect = filter.content_rect();
    let (width_pts, height_pts) = if rect.size.width.is_finite()
        && rect.size.height.is_finite()
        && rect.size.width > 0.0
        && rect.size.height > 0.0
    {
        (rect.size.width, rect.size.height)
    } else {
        let frame = display.frame();
        (frame.size.width, frame.size.height)
    };
    let pixel_w = rounded_stream_dim(width_pts * scale, "width")?;
    let pixel_h = rounded_stream_dim(height_pts * scale, "height")?;

    let frame_interval = CMTime::new(1, 30);
    let config = SCStreamConfiguration::new()
        .with_width(pixel_w)
        .with_height(pixel_h)
        .with_pixel_format(PixelFormat::BGRA)
        .with_shows_cursor(false)
        .with_minimum_frame_interval(&frame_interval)
        .with_queue_depth(3);

    Ok((filter, config, matched_ids))
}

fn start_fresh_stream(
    signature: StreamConfigSignature,
    required_excluded_id: Option<u32>,
) -> anyhow::Result<(ActiveWarmStream, Arc<WarmDisplayFrame>)> {
    let (filter, config, matched_excluded_ids) = build_display_filter_and_config(
        signature.display_id,
        &signature.excluded_ids,
        required_excluded_id,
    )?;

    let shared = Arc::new(WarmStreamShared::new(
        signature.display_id,
        signature.display_generation,
        matched_excluded_ids.clone(),
    ));
    let delegate_shared = Arc::clone(&shared);
    let delegate = StreamCallbacks::new().on_error(move |error| {
        tracing::warn!("warm SCStream stopped with error: {error}");
        delegate_shared.mark_failed();
    });

    let mut stream = SCStream::new_with_delegate(&filter, &config, delegate);
    if stream
        .add_output_handler(
            WarmStreamOutputHandler {
                shared: Arc::clone(&shared),
            },
            SCStreamOutputType::Screen,
        )
        .is_none()
    {
        anyhow::bail!("SCStream::add_output_handler rejected Screen output");
    }
    stream
        .start_capture()
        .map_err(|e| anyhow::anyhow!("SCStream::start_capture failed: {e}"))?;

    let active = ActiveWarmStream {
        stream,
        signature,
        matched_excluded_ids,
        shared: Arc::clone(&shared),
    };
    let frame = shared.wait_for_filter_epoch(1, 0, FIRST_FRAME_TIMEOUT)?;
    Ok((active, frame))
}

/// Acquire the latest self-excluding main-display frame from the persistent
/// warm `SCStream` cache.
///
/// Automatically updates the `SCContentFilter` if the excluded window set
/// changed, or rebuilds the stream if the main display ID or
/// `display_generation` changed.
pub fn acquire_warm_display_frame(
    required_excluded_id: Option<u32>,
) -> anyhow::Result<Arc<WarmDisplayFrame>> {
    if !screen_capture_preflight_granted() {
        anyhow::bail!(
            "Screen Recording permission not granted (CGPreflightScreenCaptureAccess returned false)"
        );
    }
    // SAFETY: `CGMainDisplayID` is thread-safe and reads current WindowServer state.
    let display_id = unsafe { CGMainDisplayID() };
    let display_generation = display_fence::current_display_generation();
    let excluded_ids = excluded_window_ids();
    let target = StreamConfigSignature {
        display_id,
        display_generation,
        excluded_ids,
    };

    let mut guard = warm_stream_slot()
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    // Fast path: healthy stream already matching display, generation, and exclusions.
    if let Some(active) = guard.as_ref() {
        if active.matches(&target, required_excluded_id) {
            let expected_epoch = active.shared.active_filter_epoch.load(Ordering::Acquire);
            if let Some(frame) = active.shared.load_latest_frame() {
                if frame.filter_epoch >= expected_epoch
                    && frame.display_generation == display_generation
                {
                    return Ok(frame);
                }
            }
            // Stream is healthy and matching, wait briefly for a frame.
            if let Ok(frame) = active
                .shared
                .wait_for_filter_epoch(expected_epoch, 0, FILTER_UPDATE_FRAME_TIMEOUT)
            {
                if frame.display_generation == display_generation {
                    return Ok(frame);
                }
            }
        }
    }

    // Live filter-update path: same display & display_generation, only excluded_ids changed.
    if let Some(active) = guard.as_mut() {
        if active.is_healthy()
            && active.signature.display_id == target.display_id
            && active.signature.display_generation == target.display_generation
        {
            match build_display_filter_and_config(
                target.display_id,
                &target.excluded_ids,
                required_excluded_id,
            ) {
                Ok((filter, _config, matched_ids)) => {
                    // Apply the new SCContentFilter FIRST so in-flight callbacks
                    // rendered with the previous filter cannot inherit the new
                    // epoch or excluded_ids metadata.
                    if active.stream.update_content_filter(&filter).is_ok() {
                        let min_monotonic_ns = display_fence::monotonic_now_ns();
                        {
                            let mut ex = active
                                .shared
                                .excluded_ids
                                .write()
                                .unwrap_or_else(|e| e.into_inner());
                            *ex = matched_ids.clone();
                        }
                        let next_epoch = active
                            .shared
                            .active_filter_epoch
                            .fetch_add(1, Ordering::AcqRel)
                            + 1;
                        active.shared.clear_latest_frame();
                        active.signature = target.clone();
                        active.matched_excluded_ids = matched_ids;
                        if let Ok(frame) = active.shared.wait_for_filter_epoch(
                            next_epoch,
                            min_monotonic_ns,
                            FILTER_UPDATE_FRAME_TIMEOUT,
                        ) {
                            if frame.display_generation == display_generation {
                                return Ok(frame);
                            }
                        }
                    }
                }
                Err(err) => {
                    // Fail closed without tearing down a healthy stream if a required
                    // overlay window isn't listed yet.
                    return Err(err);
                }
            }
        }
    }

    // Cold start or display-switch/recovery rebuild.
    *guard = None;
    let (active, frame) = start_fresh_stream(target, required_excluded_id)?;
    *guard = Some(active);
    Ok(frame)
}

/// Capture the main display as PNG bytes via the warm self-excluding `SCStream`.
pub fn capture_main_display_png(
    required_excluded_id: Option<u32>,
) -> anyhow::Result<WarmDisplayCapture> {
    let frame = acquire_warm_display_frame(required_excluded_id)?;
    let bytes = encode_bgra_to_png_fast(&frame.bgra, frame.width, frame.height)?;
    Ok(WarmDisplayCapture {
        bytes,
        width: frame.width,
        height: frame.height,
        display_id: frame.display_id,
        display_generation: frame.display_generation,
        captured_monotonic_ns: frame.captured_monotonic_ns,
        excluded_window_ids: frame.excluded_window_ids.clone(),
    })
}

/// Capture the main display as JPEG bytes via the warm self-excluding `SCStream`.
pub fn capture_main_display_jpeg(
    required_excluded_id: Option<u32>,
    quality: u8,
) -> anyhow::Result<WarmDisplayCapture> {
    let frame = acquire_warm_display_frame(required_excluded_id)?;
    let bytes = encode_bgra_to_jpeg_fast(&frame.bgra, frame.width, frame.height, quality)?;
    Ok(WarmDisplayCapture {
        bytes,
        width: frame.width,
        height: frame.height,
        display_id: frame.display_id,
        display_generation: frame.display_generation,
        captured_monotonic_ns: frame.captured_monotonic_ns,
        excluded_window_ids: frame.excluded_window_ids.clone(),
    })
}

/// Stop and release the process-global warm `SCStream` if active.
pub fn stop_warm_display_stream() {
    let mut guard = warm_stream_slot()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    *guard = None;
}

/// Public benchmark handle exposing the warm frame slot read path directly so
/// headless CI environments can benchmark warm-slot acquisition + fence
/// validation + encode without Screen Recording TCC approval.
pub struct WarmFrameCacheBenchSlot {
    shared: Arc<WarmStreamShared>,
}

impl WarmFrameCacheBenchSlot {
    pub fn new_with_frame(
        width: u32,
        height: u32,
        display_id: u32,
        display_generation: u64,
        captured_monotonic_ns: u64,
        bgra: Vec<u8>,
    ) -> Self {
        let shared = Arc::new(WarmStreamShared::new(
            display_id,
            display_generation,
            excluded_window_ids(),
        ));
        shared.publish_frame(Arc::new(WarmDisplayFrame {
            width,
            height,
            display_id,
            display_generation,
            captured_monotonic_ns,
            filter_epoch: 1,
            frame_seq: 1,
            excluded_window_ids: excluded_window_ids(),
            bgra,
        }));
        Self { shared }
    }

    pub fn acquire_frame(&self) -> Arc<WarmDisplayFrame> {
        self.shared
            .load_latest_frame()
            .expect("benchmark slot always contains a frame")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exclusion_registry_unions_dedupes_and_ignores_zero() {
        let reg = ExclusionRegistry::new();
        assert!(!reg.register(0));
        assert_eq!(reg.epoch(), 1);

        assert!(reg.register(300));
        assert!(reg.register(100));
        assert!(!reg.register(300), "duplicate insert must not bump epoch");
        assert_eq!(reg.epoch(), 3);

        // Union with overlay window ID (both distinct and overlapping).
        assert_eq!(reg.snapshot_with_overlay(Some(200)), vec![100, 200, 300]);
        assert_eq!(reg.snapshot_with_overlay(Some(100)), vec![100, 300]);
        assert_eq!(reg.snapshot_with_overlay(Some(0)), vec![100, 300]);
        assert_eq!(reg.snapshot_with_overlay(None), vec![100, 300]);

        assert!(reg.unregister(100));
        assert!(!reg.unregister(100));
        assert_eq!(reg.epoch(), 4);
        assert_eq!(reg.snapshot_with_overlay(Some(200)), vec![200, 300]);
    }

    #[test]
    fn public_exclusion_registry_round_trips_multi_window_ids() {
        let ids = [900_001, 900_002, 900_003];
        for id in ids {
            register_excluded_window_id(id);
        }
        let snapshot = excluded_window_ids();
        for id in ids {
            assert!(snapshot.contains(&id), "missing registered id {id}");
        }
        // Sorted and deduplicated.
        assert!(snapshot.windows(2).all(|w| w[0] < w[1]));

        for id in ids {
            unregister_excluded_window_id(id);
        }
        let after = excluded_window_ids();
        for id in ids {
            assert!(!after.contains(&id), "unregistered id {id} remained");
        }
    }

    #[test]
    fn copy_bgra_rows_strips_stride_padding_accurately() {
        // 2x2 image with 4 bytes of padding per row (bytes_per_row = 12, row_bytes = 8).
        let src: Vec<u8> = vec![
            1, 2, 3, 4, 5, 6, 7, 8, 99, 99, 99, 99, // row 0 + pad
            9, 10, 11, 12, 13, 14, 15, 16, 88, 88, 88, 88, // row 1 + pad
        ];
        let packed = copy_bgra_rows(&src, 2, 2, 12).expect("strip row stride");
        assert_eq!(
            packed,
            vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
        );
    }

    #[test]
    fn fast_png_and_jpeg_encoders_swizzle_bgra_to_valid_images() {
        // 2x2 BGRA: blue=10, green=20, red=30, alpha=255.
        let mut bgra = Vec::with_capacity(16);
        for _ in 0..4 {
            bgra.extend_from_slice(&[10, 20, 30, 255]);
        }
        let png = encode_bgra_to_png_fast(&bgra, 2, 2).expect("encode PNG");
        assert_eq!(
            cua_driver_core::image_utils::png_dimensions(&png).unwrap(),
            (2, 2)
        );
        let decoded = image::load_from_memory(&png).unwrap().to_rgba8();
        assert_eq!(decoded.get_pixel(0, 0).0, [30, 20, 10, 255]);

        let jpeg = encode_bgra_to_jpeg_fast(&bgra, 2, 2, 85).expect("encode JPEG");
        assert_eq!(&jpeg[0..2], &[0xFF, 0xD8]);
    }

    #[test]
    fn neon_and_tail_swizzle_handles_opaque_and_translucent_non_aligned_frames() {
        // 17x3 = 51 pixels exercises both the 16-pixel NEON vector loop (48 px)
        // and the 3-pixel scalar tail.
        let (w, h) = (17u32, 3u32);
        let mut opaque_bgra = Vec::with_capacity((w * h * 4) as usize);
        for idx in 0..(w * h) {
            let b = (idx % 251) as u8;
            let g = ((idx * 3) % 251) as u8;
            let r = ((idx * 7) % 251) as u8;
            opaque_bgra.extend_from_slice(&[b, g, r, 255]);
        }
        let opaque_png = encode_bgra_to_png_fast(&opaque_bgra, w, h).expect("opaque PNG");
        let decoded_opaque = image::load_from_memory(&opaque_png).unwrap().to_rgba8();
        for idx in 0..(w * h) {
            let x = idx % w;
            let y = idx / w;
            let expected = [
                ((idx * 7) % 251) as u8,
                ((idx * 3) % 251) as u8,
                (idx % 251) as u8,
                255,
            ];
            assert_eq!(decoded_opaque.get_pixel(x, y).0, expected);
        }

        // Now mark the final tail pixel translucent (alpha = 128) to confirm
        // lossless RGBA8 fallback preserves alpha across both vector and tail pixels.
        let mut translucent_bgra = opaque_bgra;
        let last_alpha_idx = translucent_bgra.len() - 1;
        translucent_bgra[last_alpha_idx] = 128;
        let translucent_png =
            encode_bgra_to_png_fast(&translucent_bgra, w, h).expect("translucent PNG");
        let decoded_translucent = image::load_from_memory(&translucent_png)
            .unwrap()
            .to_rgba8();
        assert_eq!(decoded_translucent.get_pixel(w - 1, h - 1).0[3], 128);
        assert_eq!(decoded_translucent.get_pixel(0, 0).0[3], 255);
    }

    #[test]
    fn exclusion_arc_cache_invalidates_on_register_and_unregister() {
        let reg = ExclusionRegistry::new();
        let a = reg.snapshot_arc_with_overlay(Some(42));
        let b = reg.snapshot_arc_with_overlay(Some(42));
        assert!(Arc::ptr_eq(&a, &b), "unchanged epoch reuses cached Arc");
        assert_eq!(&*a, &[42]);

        reg.register(77);
        let c = reg.snapshot_arc_with_overlay(Some(42));
        assert!(!Arc::ptr_eq(&a, &c), "register invalidates cached Arc");
        assert_eq!(&*c, &[42, 77]);

        reg.unregister(77);
        let d = reg.snapshot_arc_with_overlay(Some(42));
        assert_eq!(&*d, &[42]);
        assert!(!reg.has_registered());
    }

    #[test]
    fn has_registered_ignores_overlay_only_union() {
        let reg = ExclusionRegistry::new();
        assert!(!reg.has_registered());
        assert_eq!(reg.snapshot_with_overlay(Some(1234)), vec![1234]);
        assert!(
            !reg.has_registered(),
            "overlay-only union must not make has_registered() report true"
        );
        reg.register(5678);
        assert!(reg.has_registered());
        reg.unregister(5678);
        assert!(!reg.has_registered());
    }

    #[test]
    fn filter_update_rejects_pre_update_epoch_and_timestamp_frames() {
        let shared = Arc::new(WarmStreamShared::new(1, 1, vec![]));
        let pre_update_ns = display_fence::monotonic_now_ns();

        // Publish a pre-update frame (epoch 1).
        shared.publish_frame(Arc::new(WarmDisplayFrame {
            width: 1,
            height: 1,
            display_id: 1,
            display_generation: 1,
            captured_monotonic_ns: pre_update_ns,
            filter_epoch: 1,
            frame_seq: 1,
            excluded_window_ids: vec![],
            bgra: vec![0, 0, 0, 255],
        }));

        // Simulate completing `update_content_filter`: record min timestamp,
        // advance epoch to 2, and clear the pre-update cached slot.
        let min_monotonic_ns = pre_update_ns.saturating_add(10);
        let next_epoch = shared.active_filter_epoch.fetch_add(1, Ordering::AcqRel) + 1;
        shared.clear_latest_frame();

        // An in-flight pre-update callback publishing with epoch 1 or an older
        // timestamp must NOT satisfy `wait_for_filter_epoch(next_epoch, min_monotonic_ns)`.
        shared.publish_frame(Arc::new(WarmDisplayFrame {
            width: 1,
            height: 1,
            display_id: 1,
            display_generation: 1,
            captured_monotonic_ns: pre_update_ns,
            filter_epoch: 1,
            frame_seq: 2,
            excluded_window_ids: vec![],
            bgra: vec![1, 1, 1, 255],
        }));
        assert!(
            shared
                .wait_for_filter_epoch(next_epoch, min_monotonic_ns, Duration::from_millis(20))
                .is_err(),
            "pre-update frame must never satisfy post-update filter epoch"
        );

        // A post-update frame with epoch >= next_epoch and timestamp >= min_monotonic_ns succeeds.
        shared.publish_frame(Arc::new(WarmDisplayFrame {
            width: 1,
            height: 1,
            display_id: 1,
            display_generation: 1,
            captured_monotonic_ns: min_monotonic_ns,
            filter_epoch: next_epoch,
            frame_seq: 3,
            excluded_window_ids: vec![77],
            bgra: vec![2, 2, 2, 255],
        }));
        let accepted = shared
            .wait_for_filter_epoch(next_epoch, min_monotonic_ns, Duration::from_millis(50))
            .expect("post-update frame must be accepted");
        assert_eq!(accepted.frame_seq, 3);
        assert_eq!(accepted.excluded_window_ids, vec![77]);
    }
}
