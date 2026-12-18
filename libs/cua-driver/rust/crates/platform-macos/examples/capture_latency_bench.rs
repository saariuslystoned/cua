//! Benchmark comparing baseline one-shot macOS display capture/encode against
//! the persistent warm self-excluding `SCStream` cache + fast encode + display
//! fence validation.
//!
//! Emits machine-readable `METRIC key=value` lines for automated latency
//! tracking. Falls back cleanly to a deterministic synthetic Retina frame
//! benchmark if ScreenCaptureKit permission is unavailable in headless CI.

use platform_macos::{capture, capture_stream, display_fence};
use std::time::Instant;

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p / 100.0) * (sorted.len().saturating_sub(1) as f64)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn synthetic_retina_bgra(width: u32, height: u32) -> Vec<u8> {
    let mut buf = vec![0u8; (width as usize) * (height as usize) * 4];
    for y in 0..height as usize {
        for x in 0..width as usize {
            let i = (y * width as usize + x) * 4;
            // Realistic desktop-like gradient + UI bands (neither pure solid nor pure noise).
            let band = ((y / 48) % 8) as u8;
            buf[i] = ((x / 8) as u8).wrapping_add(band.wrapping_mul(17)); // B
            buf[i + 1] = ((y / 8) as u8).wrapping_add(band.wrapping_mul(29)); // G
            buf[i + 2] = (((x + y) / 16) as u8).wrapping_add(band.wrapping_mul(11)); // R
            buf[i + 3] = 255; // A
        }
    }
    buf
}

fn run_live_benchmark() -> anyhow::Result<()> {
    // Exercise multi-window exclusion registry unioning alongside overlay exclusion.
    const BENCH_EXCLUDED_ID: u32 = 9_999_001;
    capture_stream::register_excluded_window_id(BENCH_EXCLUDED_ID);

    // Warm up the persistent SCStream once before timed iterations.
    let first_frame = capture_stream::acquire_warm_display_frame(None)?;
    let frame_w = first_frame.width;
    let frame_h = first_frame.height;
    let excluded = capture_stream::excluded_window_ids();

    // Baseline: cold one-shot ScreenCaptureKit capture + default PNG encode + fence check.
    let oneshot_iters = 5usize;
    let mut oneshot_ms = Vec::with_capacity(oneshot_iters);
    for _ in 0..oneshot_iters {
        let start = Instant::now();
        let stamp = display_fence::capture_fence_stamp();
        let bytes = capture::screenshot_display_bytes_oneshot_sck(&excluded, None)
            .or_else(|_| capture::screenshot_display_bytes_shell())?;
        let _ = display_fence::validate_display_generation(stamp.display_generation)?;
        let dims = capture::png_dimensions(&bytes)?;
        assert!(dims.0 > 0 && dims.1 > 0);
        oneshot_ms.push(start.elapsed().as_secs_f64() * 1_000.0);
    }

    // Warmup iterations for the warm SCStream + encode path.
    for _ in 0..3 {
        let frame = capture_stream::acquire_warm_display_frame(None)?;
        let _ = display_fence::validate_display_generation(frame.display_generation)?;
        let _ = capture_stream::encode_bgra_to_png_fast(&frame.bgra, frame.width, frame.height)?;
    }

    // Timed warm SCStream frame acquisition + fence validation + fresh PNG encode.
    let warm_iters = 25usize;
    let mut warm_ms = Vec::with_capacity(warm_iters);
    let mut warm_acquire_us = Vec::with_capacity(warm_iters);
    let mut warm_png_bytes = 0usize;
    for _ in 0..warm_iters {
        let t0 = Instant::now();
        let frame = capture_stream::acquire_warm_display_frame(None)?;
        let _ = display_fence::validate_display_generation(frame.display_generation)?;
        let acquire_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        let png = capture_stream::encode_bgra_to_png_fast(&frame.bgra, frame.width, frame.height)?;
        let dims = capture::png_dimensions(&png)?;
        assert_eq!(dims, (frame.width, frame.height));
        warm_png_bytes = png.len();
        warm_acquire_us.push(acquire_us);
        warm_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
    }

    // Also measure warm SCStream + fast JPEG encode (quality 85).
    let mut warm_jpeg_ms = Vec::with_capacity(warm_iters);
    let mut warm_jpeg_bytes = 0usize;
    for _ in 0..warm_iters {
        let t0 = Instant::now();
        let frame = capture_stream::acquire_warm_display_frame(None)?;
        let _ = display_fence::validate_display_generation(frame.display_generation)?;
        let jpeg =
            capture_stream::encode_bgra_to_jpeg_fast(&frame.bgra, frame.width, frame.height, 85)?;
        assert!(jpeg.len() > 2 && jpeg[0] == 0xFF && jpeg[1] == 0xD8);
        warm_jpeg_bytes = jpeg.len();
        warm_jpeg_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
    }

    capture_stream::unregister_excluded_window_id(BENCH_EXCLUDED_ID);
    capture_stream::stop_warm_display_stream();

    oneshot_ms.sort_by(|a, b| a.total_cmp(b));
    warm_ms.sort_by(|a, b| a.total_cmp(b));
    warm_acquire_us.sort_by(|a, b| a.total_cmp(b));
    warm_jpeg_ms.sort_by(|a, b| a.total_cmp(b));

    let oneshot_p50 = percentile(&oneshot_ms, 50.0);
    let oneshot_p95 = percentile(&oneshot_ms, 95.0);
    let warm_p50 = percentile(&warm_ms, 50.0);
    let warm_p95 = percentile(&warm_ms, 95.0);
    let acquire_p50_us = percentile(&warm_acquire_us, 50.0);
    let warm_jpeg_p50 = percentile(&warm_jpeg_ms, 50.0);
    let warm_jpeg_p95 = percentile(&warm_jpeg_ms, 95.0);
    let speedup = if warm_p50 > 0.0 {
        oneshot_p50 / warm_p50
    } else {
        0.0
    };

    println!(
        "# capture_latency_bench mode=live_scstream dims={frame_w}x{frame_h} \
         warm_png_bytes={warm_png_bytes} warm_jpeg_bytes={warm_jpeg_bytes}"
    );
    println!("METRIC oneshot_p50_ms={oneshot_p50:.3}");
    println!("METRIC oneshot_p95_ms={oneshot_p95:.3}");
    println!("METRIC warm_p50_ms={warm_p50:.3}");
    println!("METRIC warm_p95_ms={warm_p95:.3}");
    println!("METRIC speedup_x={speedup:.3}");
    println!("METRIC warm_acquire_p50_us={acquire_p50_us:.3}");
    println!("METRIC warm_jpeg_p50_ms={warm_jpeg_p50:.3}");
    println!("METRIC warm_jpeg_p95_ms={warm_jpeg_p95:.3}");
    Ok(())
}

fn run_synthetic_benchmark() -> anyhow::Result<()> {
    const BENCH_EXCLUDED_ID: u32 = 9_999_001;
    capture_stream::register_excluded_window_id(BENCH_EXCLUDED_ID);

    let (w, h) = (2560u32, 1440u32);
    let bgra = synthetic_retina_bgra(w, h);
    let stamp = display_fence::capture_fence_stamp();

    // Baseline: legacy BGRA -> RGBA full-copy + default PNG encoder + fence validation.
    let baseline_iters = 5usize;
    let mut oneshot_ms = Vec::with_capacity(baseline_iters);
    for _ in 0..baseline_iters {
        let t0 = Instant::now();
        let _excluded = capture_stream::excluded_window_ids();
        let _ = display_fence::validate_display_generation(stamp.display_generation)?;
        let png = cua_driver_core::image_utils::encode_bgra_to_png(&bgra, w, h)?;
        let dims = capture::png_dimensions(&png)?;
        assert_eq!(dims, (w, h));
        oneshot_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
    }

    // Seed a synthetic frame into the warm slot to benchmark the full warm
    // acquisition + exclusion check + fence validation + fresh encode hot path.
    let slot = capture_stream::WarmFrameCacheBenchSlot::new_with_frame(
        w,
        h,
        1,
        stamp.display_generation,
        stamp.captured_monotonic_ns,
        bgra,
    );

    // Warmup iterations so thread-local scratch buffers and caches settle.
    for _ in 0..3 {
        let frame = slot.acquire_frame();
        let _ = display_fence::validate_display_generation(frame.display_generation)?;
        let _ = capture_stream::encode_bgra_to_png_fast(&frame.bgra, frame.width, frame.height)?;
    }

    let warm_iters = 25usize;
    let mut warm_ms = Vec::with_capacity(warm_iters);
    let mut warm_acquire_us = Vec::with_capacity(warm_iters);
    let mut warm_png_bytes = 0usize;
    for _ in 0..warm_iters {
        let t0 = Instant::now();
        let frame = slot.acquire_frame();
        let _excluded = capture_stream::excluded_window_ids_arc();
        let _ = display_fence::validate_display_generation(frame.display_generation)?;
        let acquire_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        let png = capture_stream::encode_bgra_to_png_fast(&frame.bgra, frame.width, frame.height)?;
        let dims = capture::png_dimensions(&png)?;
        assert_eq!(dims, (w, h));
        warm_png_bytes = png.len();
        warm_acquire_us.push(acquire_us);
        warm_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
    }

    let mut warm_jpeg_ms = Vec::with_capacity(warm_iters);
    let mut warm_jpeg_bytes = 0usize;
    for _ in 0..warm_iters {
        let t0 = Instant::now();
        let frame = slot.acquire_frame();
        let _ = display_fence::validate_display_generation(frame.display_generation)?;
        let jpeg =
            capture_stream::encode_bgra_to_jpeg_fast(&frame.bgra, frame.width, frame.height, 85)?;
        assert!(jpeg.len() > 2 && jpeg[0] == 0xFF && jpeg[1] == 0xD8);
        warm_jpeg_bytes = jpeg.len();
        warm_jpeg_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
    }

    capture_stream::unregister_excluded_window_id(BENCH_EXCLUDED_ID);

    oneshot_ms.sort_by(|a, b| a.total_cmp(b));
    warm_ms.sort_by(|a, b| a.total_cmp(b));
    warm_acquire_us.sort_by(|a, b| a.total_cmp(b));
    warm_jpeg_ms.sort_by(|a, b| a.total_cmp(b));

    let oneshot_p50 = percentile(&oneshot_ms, 50.0);
    let oneshot_p95 = percentile(&oneshot_ms, 95.0);
    let warm_p50 = percentile(&warm_ms, 50.0);
    let warm_p95 = percentile(&warm_ms, 95.0);
    let acquire_p50_us = percentile(&warm_acquire_us, 50.0);
    let warm_jpeg_p50 = percentile(&warm_jpeg_ms, 50.0);
    let warm_jpeg_p95 = percentile(&warm_jpeg_ms, 95.0);
    let speedup = if warm_p50 > 0.0 {
        oneshot_p50 / warm_p50
    } else {
        0.0
    };

    println!(
        "# capture_latency_bench mode=in_memory_frame dims={w}x{h} \
         warm_png_bytes={warm_png_bytes} warm_jpeg_bytes={warm_jpeg_bytes}"
    );
    println!("METRIC oneshot_p50_ms={oneshot_p50:.3}");
    println!("METRIC oneshot_p95_ms={oneshot_p95:.3}");
    println!("METRIC warm_p50_ms={warm_p50:.3}");
    println!("METRIC warm_p95_ms={warm_p95:.3}");
    println!("METRIC speedup_x={speedup:.3}");
    println!("METRIC warm_acquire_p50_us={acquire_p50_us:.3}");
    println!("METRIC warm_jpeg_p50_ms={warm_jpeg_p50:.3}");
    println!("METRIC warm_jpeg_p95_ms={warm_jpeg_p95:.3}");
    Ok(())
}

fn main() -> anyhow::Result<()> {
    // Never invoke live ScreenCaptureKit / screencapture by default so unsigned
    // benchmark builds never trigger macOS TCC dialogs. Require BOTH explicit
    // opt-in (`CUA_LIVE_TCC_BENCH=1`) and a silent `CGPreflightScreenCaptureAccess()`
    // pass before touching live capture APIs.
    let live_opt_in = std::env::var("CUA_LIVE_TCC_BENCH").as_deref() == Ok("1");
    if live_opt_in && capture_stream::screen_capture_preflight_granted() {
        run_live_benchmark()
    } else {
        run_synthetic_benchmark()
    }
}
