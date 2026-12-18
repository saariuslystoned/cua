//! Optional clean-room `IOKit`/`IOHID` (`IOHIDPostEvent`) relative-delta
//! pointer backend with macOS pointer acceleration curve calibration.
//!
//! Some macOS applications ignore or mis-route synthetic `CGEvent`s posted via
//! `CGEventPost` / `CGEventPostToPid`. This module provides an opt-in
//! `IOHIDPostEvent` transport guarded by macOS Input Monitoring TCC permission
//! (`CGPreflightListenEventAccess()`).
//!
//! Relative HID mouse deltas pass through macOS's pointer acceleration curve
//! before advancing the screen cursor. [`PointerAccelerationCurve`] reads the
//! system's acceleration setting (`IOHIDGetAccelerationWithKey` / `IOHIDSystem`
//! `HIDParameters`) and inverts the transfer curve into bounded multi-step
//! relative integer ticks so accumulated motion lands accurately on target
//! coordinates.

use std::ffi::{c_char, c_void};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use core_foundation::{
    base::{CFAllocatorRef, CFType, CFTypeRef, TCFType},
    boolean::CFBoolean,
    dictionary::CFDictionary,
    number::CFNumber,
    string::{CFString, CFStringRef},
};

use crate::input::diagnostics::{input_monitoring_granted, INPUT_MONITORING_MISSING_CODE};

const K_IO_MAIN_PORT_DEFAULT: u32 = 0;
const K_IO_HID_PARAM_CONNECT_TYPE: u32 = 1;
const K_NX_EVENT_DATA_VERSION: u32 = 2;

// Public event-type constants from `<IOKit/hidsystem/IOLLEvent.h>`.
const NX_LMOUSEDOWN: u32 = 1;
const NX_LMOUSEUP: u32 = 2;
const NX_RMOUSEDOWN: u32 = 3;
const NX_RMOUSEUP: u32 = 4;
const NX_MOUSEMOVED: u32 = 5;
const NX_OMOUSEDOWN: u32 = 25;
const NX_OMOUSEUP: u32 = 26;

// Public option bits from `<IOKit/hidsystem/IOHIDLib.h>`.
const K_IO_HID_SET_RELATIVE_CURSOR_POSITION: u32 = 0x0000_0004;

/// Default macOS pointer acceleration (`45056 / 65536 = 0.6875`).
pub const DEFAULT_MACOS_ACCELERATION: f64 = 0.6875;
/// Nominal HID mouse polling cadence (Hz) used to map per-tick counts to speed.
pub const DEFAULT_SAMPLE_RATE_HZ: f64 = 125.0;
/// Default maximum per-tick integer delta on each axis.
pub const DEFAULT_MAX_STEP_DELTA: i32 = 16;
/// Hard safety cap on relative ticks emitted for a single move.
pub const MAX_RELATIVE_STEPS: usize = 512;

/// Short TTL cache for system pointer acceleration settings read from `IOHIDSystem`.
const ACCEL_CURVE_CACHE_TTL: Duration = Duration::from_secs(1);

fn accel_curve_cache() -> &'static Mutex<Option<(Instant, PointerAccelerationCurve)>> {
    static CACHE: OnceLock<Mutex<Option<(Instant, PointerAccelerationCurve)>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(None))
}

/// Clear the cached system pointer acceleration curve.
pub fn invalidate_acceleration_cache() {
    let mut cache = accel_curve_cache().lock().unwrap_or_else(|e| e.into_inner());
    *cache = None;
}

/// Structured errors from the optional `IOHIDPostEvent` relative-delta backend.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum HidDeltaError {
    #[error("Input Monitoring permission is required for IOHIDPostEvent delivery")]
    InputMonitoringMissing,
    #[error("IOHIDSystem service is unavailable")]
    HidSystemUnavailable,
    #[error("IOServiceOpen(IOHIDSystem) failed with kern_return_t {0}")]
    OpenFailed(i32),
    #[error("IOHIDPostEvent failed with kern_return_t {0}")]
    PostFailed(i32),
}

impl HidDeltaError {
    /// Stable machine-readable error code for structured tool/CLI responses.
    pub fn code(&self) -> &'static str {
        match self {
            Self::InputMonitoringMissing => INPUT_MONITORING_MISSING_CODE,
            Self::HidSystemUnavailable => "iohid_system_unavailable",
            Self::OpenFailed(_) => "iohid_open_failed",
            Self::PostFailed(_) => "iohid_post_failed",
        }
    }
}

/// Mouse button for [`HidDeltaBackend`] clicks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HidMouseButton {
    Left,
    Right,
    Middle,
}

/// Calibrated macOS pointer acceleration transfer model.
///
/// Maps raw integer relative HID counts `(dx, dy)` per tick into effective
/// screen-point displacement and provides a deterministic inverse decomposition
/// into bounded multi-step relative ticks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointerAccelerationCurve {
    /// Normalized macOS pointer acceleration setting from
    /// `IOHIDGetAccelerationWithKey` (typically `0.0..=3.0`, default `0.6875`).
    pub acceleration: f64,
    /// True when macOS linear pointer scaling
    /// (`HIDUseLinearScalingMouseAcceleration`) is enabled.
    pub linear_scaling: bool,
    /// Nominal polling rate in Hz used when estimating per-tick pointer speed.
    pub sample_rate_hz: f64,
}

impl Default for PointerAccelerationCurve {
    fn default() -> Self {
        Self {
            acceleration: DEFAULT_MACOS_ACCELERATION,
            linear_scaling: false,
            sample_rate_hz: DEFAULT_SAMPLE_RATE_HZ,
        }
    }
}

impl PointerAccelerationCurve {
    /// Construct a curve from explicit parameters, sanitizing non-finite or
    /// out-of-range inputs.
    pub fn new(acceleration: f64, linear_scaling: bool) -> Self {
        let accel = if acceleration.is_finite() {
            acceleration.clamp(0.0, 3.0)
        } else {
            DEFAULT_MACOS_ACCELERATION
        };
        Self {
            acceleration: accel,
            linear_scaling,
            sample_rate_hz: DEFAULT_SAMPLE_RATE_HZ,
        }
    }

    /// Read the active system pointer acceleration parameters from `IOHIDSystem`
    /// without using the TTL cache.
    ///
    /// Reads `HIDParameters` directly from the IORegistry without opening a
    /// user client (zero TCC prompts). Only queries `IOHIDGetAccelerationWithKey`
    /// over an `IOHIDParamUserClient` handle when Input Monitoring is already
    /// granted (`CGPreflightListenEventAccess()`). Falls back to macOS defaults
    /// (`0.6875`, ballistic curve) if unavailable.
    pub fn from_system_uncached() -> Self {
        let (param_accel, linear_scaling) = read_hid_parameters();
        let live_accel = if input_monitoring_granted() {
            read_iohid_acceleration_with_key()
        } else {
            None
        };
        let acceleration = live_accel
            .or(param_accel)
            .unwrap_or(DEFAULT_MACOS_ACCELERATION);
        Self::new(acceleration, linear_scaling)
    }

    /// Read the active system pointer acceleration parameters from `IOHIDSystem`
    /// with a short bounded TTL cache (`1 s`) to avoid repeated IORegistry
    /// round-trips on hot pointer-move paths.
    pub fn from_system() -> Self {
        let now = Instant::now();
        {
            let cache = accel_curve_cache().lock().unwrap_or_else(|e| e.into_inner());
            if let Some((at, curve)) = *cache {
                if now.saturating_duration_since(at) < ACCEL_CURVE_CACHE_TTL {
                    return curve;
                }
            }
        }
        let curve = Self::from_system_uncached();
        let mut cache = accel_curve_cache().lock().unwrap_or_else(|e| e.into_inner());
        *cache = Some((Instant::now(), curve));
        curve
    }

    /// Compute the scalar acceleration gain applied to a relative HID tick of
    /// radial magnitude `radial_counts = hypot(dx, dy)`.
    ///
    /// Properties guaranteed for all `radial_counts >= 0.0`:
    /// - Strictly positive (`>= 1.0`).
    /// - Monotonically non-decreasing in both `radial_counts` and `acceleration`.
    /// - Smooth ballistic transition (low-speed precision region -> quadratic
    ///   knee -> bounded high-speed gain cap) when `linear_scaling == false`,
    ///   and constant linear gain when `linear_scaling == true` or
    ///   `acceleration == 0.0`.
    pub fn gain_for_step(&self, radial_counts: f64) -> f64 {
        let accel = if self.acceleration.is_finite() {
            self.acceleration.clamp(0.0, 3.0)
        } else {
            DEFAULT_MACOS_ACCELERATION
        };
        if accel <= 0.0 || !radial_counts.is_finite() || radial_counts <= 0.0 {
            return 1.0;
        }
        if self.linear_scaling {
            // Linear scaling disables the non-linear ballistic knee while
            // preserving a sensitivity multiplier proportional to `accel`.
            return 1.0 + 0.5 * accel;
        }

        // Standard macOS ballistic pointer acceleration transfer curve:
        // - `base_gain`: small-motion precision multiplier near 1.0
        // - `knee`: normalized device speed (relative to 125 Hz baseline)
        // - Smooth Hill/S-curve ramp `s^2 / (1 + s^2)` saturating at `max_gain`.
        let rate_scale = (self.sample_rate_hz / DEFAULT_SAMPLE_RATE_HZ).clamp(0.25, 8.0);
        let speed = (radial_counts * rate_scale) / 6.0;
        let s2 = speed * speed;
        let ramp = s2 / (1.0 + s2);

        let base_gain = 1.0 + 0.15 * accel;
        let extra_gain = accel * (1.25 + 0.35 * accel);
        base_gain + extra_gain * ramp
    }

    /// Forward model: screen-point displacement `(eff_dx, eff_dy)` produced by
    /// one relative HID tick `(dx, dy)`.
    #[inline]
    pub fn effective_displacement(&self, dx: i32, dy: i32) -> (f64, f64) {
        if dx == 0 && dy == 0 {
            return (0.0, 0.0);
        }
        let fx = f64::from(dx);
        let fy = f64::from(dy);
        // `dx` and `dy` are i32 ticks (typically <= 64); `(fx*fx + fy*fy).sqrt()`
        // avoids `libm::hypot` scaling overhead while remaining exact.
        let gain = self.gain_for_step((fx * fx + fy * fy).sqrt());
        (fx * gain, fy * gain)
    }

    /// Sum the predicted screen displacement across a sequence of relative ticks.
    pub fn simulate_path(&self, steps: &[(i32, i32)]) -> (f64, f64) {
        let mut total_x = 0.0;
        let mut total_y = 0.0;
        for &(dx, dy) in steps {
            let (ex, ey) = self.effective_displacement(dx, dy);
            total_x += ex;
            total_y += ey;
        }
        (total_x, total_y)
    }

    /// Invert `effective_displacement` for a radial screen-space magnitude
    /// `target_radial >= 0.0` using a closed-form linear fast path or bounded
    /// monotone binary search, returning the raw radial counts `r` whose
    /// `r * gain_for_step(r) ≈ target_radial`.
    fn inverse_radial_counts(&self, target_radial: f64, max_radial: f64, max_eff: f64) -> f64 {
        if !target_radial.is_finite() || target_radial <= 0.0 {
            return 0.0;
        }
        if target_radial >= max_eff {
            return max_radial;
        }
        if self.linear_scaling || self.acceleration <= 0.0 {
            return (target_radial / self.gain_for_step(1.0)).min(max_radial);
        }
        let mut lo = 0.0_f64;
        let mut hi = max_radial;
        // 12 iterations narrow a [0, 64] interval to < 0.016 counts, well below
        // the 1-count integer tick quantization floor.
        for _ in 0..12 {
            let mid = 0.5 * (lo + hi);
            let eff = mid * self.gain_for_step(mid);
            if eff < target_radial {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }

    /// Deterministically decompose a desired screen-space displacement
    /// `(target_dx, target_dy)` into bounded multi-step relative HID ticks
    /// `Vec<(i32, i32)>` such that `simulate_path(&steps)` lands accurately on
    /// `(target_dx, target_dy)`.
    ///
    /// Each emitted tick obeys `dx.abs() <= max_step` and `dy.abs() <= max_step`
    /// where `max_step = max_step_delta.clamp(1, 64)`.
    pub fn decompose_relative_steps(
        &self,
        target_dx: f64,
        target_dy: f64,
        max_step_delta: i32,
    ) -> Vec<(i32, i32)> {
        if !target_dx.is_finite() || !target_dy.is_finite() {
            return Vec::new();
        }
        let max_step = max_step_delta.clamp(1, 64);
        let max_step_f = f64::from(max_step);
        let min_unit_gain = self.gain_for_step(1.0);
        let max_eff = max_step_f * self.gain_for_step(max_step_f);
        // Stop once the remaining distance is smaller than half a 1-count tick.
        let stop_threshold = (0.5 * min_unit_gain).max(0.5);

        let initial_dist = target_dx.hypot(target_dy);
        if initial_dist <= stop_threshold {
            return Vec::new();
        }
        let estimated_steps = ((initial_dist / max_eff.max(1.0)).ceil() as usize + 4)
            .min(MAX_RELATIVE_STEPS);

        let mut rem_x = target_dx;
        let mut rem_y = target_dy;
        let mut steps = Vec::with_capacity(estimated_steps);

        for _ in 0..MAX_RELATIVE_STEPS {
            let rem_dist_sq = rem_x * rem_x + rem_y * rem_y;
            let rem_dist = rem_dist_sq.sqrt();
            if rem_dist <= stop_threshold {
                break;
            }

            let raw_radial = self.inverse_radial_counts(rem_dist, max_step_f, max_eff);
            let scale = raw_radial / rem_dist;
            let cand_x = (rem_x * scale).clamp(-max_step_f, max_step_f);
            let cand_y = (rem_y * scale).clamp(-max_step_f, max_step_f);

            // Evaluate only the deduplicated floor/ceil lattice neighbors
            // (at most 2x2 = 4 candidates instead of 3x3 = 9).
            let fx = (cand_x.floor() as i32).clamp(-max_step, max_step);
            let cx = (cand_x.ceil() as i32).clamp(-max_step, max_step);
            let fy = (cand_y.floor() as i32).clamp(-max_step, max_step);
            let cy = (cand_y.ceil() as i32).clamp(-max_step, max_step);

            let xs_len = if fx == cx { 1 } else { 2 };
            let xs = [fx, cx];
            let ys_len = if fy == cy { 1 } else { 2 };
            let ys = [fy, cy];

            let mut best_step: Option<(i32, i32)> = None;
            let mut best_err_sq = rem_dist_sq;

            for &sx in &xs[..xs_len] {
                for &sy in &ys[..ys_len] {
                    if sx == 0 && sy == 0 {
                        continue;
                    }
                    let (ex, ey) = self.effective_displacement(sx, sy);
                    let dx = rem_x - ex;
                    let dy = rem_y - ey;
                    let err_sq = dx * dx + dy * dy;
                    if err_sq + 1e-12 < best_err_sq {
                        best_err_sq = err_sq;
                        best_step = Some((sx, sy));
                    }
                }
            }

            // When very close to the target, also consider 1-count cardinal
            // nudges if the lattice candidates all overshot.
            if best_step.is_none() {
                for (sx, sy) in [
                    (rem_x.signum() as i32, 0),
                    (0, rem_y.signum() as i32),
                    (rem_x.signum() as i32, rem_y.signum() as i32),
                ] {
                    if sx == 0 && sy == 0 {
                        continue;
                    }
                    let (ex, ey) = self.effective_displacement(sx, sy);
                    let dx = rem_x - ex;
                    let dy = rem_y - ey;
                    let err_sq = dx * dx + dy * dy;
                    if err_sq + 1e-12 < best_err_sq {
                        best_err_sq = err_sq;
                        best_step = Some((sx, sy));
                    }
                }
            }

            let Some((sx, sy)) = best_step else {
                break;
            };
            let (ex, ey) = self.effective_displacement(sx, sy);
            rem_x -= ex;
            rem_y -= ey;
            steps.push((sx, sy));
        }

        steps
    }
}

/// Public `IOGPoint` layout from `<IOKit/graphics/IOGraphicsTypes.h>`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoGPoint {
    x: i16,
    y: i16,
}

/// Public `NXEventData.mouse` layout from `<IOKit/hidsystem/IOLLEvent.h>`.
#[repr(C)]
#[derive(Clone, Copy)]
struct NxMouseData {
    subx: u8,
    suby: u8,
    event_num: i16,
    click: i32,
    pressure: u8,
    button_number: u8,
    sub_type: u8,
    reserved2: u8,
    reserved3: i32,
    tablet_padding: [u8; 40],
}

/// Public `NXEventData.mouseMove` layout from `<IOKit/hidsystem/IOLLEvent.h>`.
#[repr(C)]
#[derive(Clone, Copy)]
struct NxMouseMoveData {
    dx: i32,
    dy: i32,
    subx: u8,
    suby: u8,
    sub_type: u8,
    reserved1: u8,
    reserved2: i32,
    tablet_padding: [u8; 40],
}

/// Public `NXEventData` union from `<IOKit/hidsystem/IOLLEvent.h>`.
#[repr(C)]
union NxEventData {
    mouse: NxMouseData,
    mouse_move: NxMouseMoveData,
    raw: [u8; 64],
}

impl Default for NxEventData {
    fn default() -> Self {
        Self { raw: [0u8; 64] }
    }
}

#[link(name = "IOKit", kind = "framework")]
extern "C" {
    fn IOServiceMatching(name: *const c_char) -> *mut c_void;
    fn IOServiceGetMatchingService(main_port: u32, matching: *mut c_void) -> u32;
    fn IOServiceOpen(service: u32, owning_task: u32, connect_type: u32, connect: *mut u32) -> i32;
    fn IOServiceClose(connect: u32) -> i32;
    fn IOObjectRelease(object: u32) -> i32;
    fn IORegistryEntryCreateCFProperty(
        entry: u32,
        key: CFStringRef,
        allocator: CFAllocatorRef,
        options: u32,
    ) -> CFTypeRef;
    fn IOHIDGetAccelerationWithKey(connect: u32, key: CFStringRef, acceleration: *mut f64) -> i32;
    fn IOHIDPostEvent(
        connect: u32,
        event_type: u32,
        location: IoGPoint,
        event_data: *const NxEventData,
        event_data_version: u32,
        event_flags: u32,
        options: u32,
    ) -> i32;
}

extern "C" {
    static mach_task_self_: u32;
}

/// Optional `IOHIDPostEvent` relative-delta pointer backend.
///
/// Opens an `IOHIDParamUserClient` connection to `IOHIDSystem` only after
/// verifying Input Monitoring TCC access (`CGPreflightListenEventAccess()`).
/// Automatically closes the IOKit connection on `Drop`.
pub struct HidDeltaBackend {
    connect: u32,
    curve: PointerAccelerationCurve,
}

impl HidDeltaBackend {
    /// Open an `IOHIDPostEvent` pointer session after checking Input Monitoring
    /// permission (`CGPreflightListenEventAccess()`).
    pub fn open() -> Result<Self, HidDeltaError> {
        Self::open_with_permission(input_monitoring_granted())
    }

    /// Testable constructor accepting an explicit Input Monitoring grant flag.
    pub fn open_with_permission(has_input_monitoring: bool) -> Result<Self, HidDeltaError> {
        if !has_input_monitoring {
            return Err(HidDeltaError::InputMonitoringMissing);
        }
        let connect = open_hid_param_connect()?;
        let curve = PointerAccelerationCurve::from_system();
        Ok(Self { connect, curve })
    }

    /// Return the calibrated macOS pointer acceleration curve for this session.
    pub fn curve(&self) -> PointerAccelerationCurve {
        self.curve
    }

    /// Post one relative pointer tick `(dx, dy)` via `IOHIDPostEvent`.
    pub fn post_relative_move(&self, dx: i32, dy: i32) -> Result<(), HidDeltaError> {
        let mut data = NxEventData::default();
        data.mouse_move = NxMouseMoveData {
            dx,
            dy,
            subx: 0,
            suby: 0,
            sub_type: 0,
            reserved1: 0,
            reserved2: 0,
            tablet_padding: [0u8; 40],
        };
        let kr = unsafe {
            IOHIDPostEvent(
                self.connect,
                NX_MOUSEMOVED,
                IoGPoint::default(),
                &data,
                K_NX_EVENT_DATA_VERSION,
                0,
                K_IO_HID_SET_RELATIVE_CURSOR_POSITION,
            )
        };
        if kr == 0 {
            Ok(())
        } else {
            Err(HidDeltaError::PostFailed(kr))
        }
    }

    /// Move the pointer from `(from_x, from_y)` to `(to_x, to_y)` using
    /// acceleration-calibrated bounded relative HID ticks.
    ///
    /// Returns the number of relative HID ticks posted.
    pub fn move_to(
        &self,
        from_x: f64,
        from_y: f64,
        to_x: f64,
        to_y: f64,
    ) -> Result<usize, HidDeltaError> {
        let steps = self
            .curve
            .decompose_relative_steps(to_x - from_x, to_y - from_y, DEFAULT_MAX_STEP_DELTA);
        for &(dx, dy) in &steps {
            self.post_relative_move(dx, dy)?;
            std::thread::sleep(std::time::Duration::from_millis(8));
        }
        Ok(steps.len())
    }

    /// Post a single mouse button down/up pair via `IOHIDPostEvent`.
    pub fn click_button(
        &self,
        button: HidMouseButton,
        click_state: i32,
    ) -> Result<(), HidDeltaError> {
        let (down_ty, up_ty, button_number) = match button {
            HidMouseButton::Left => (NX_LMOUSEDOWN, NX_LMOUSEUP, 0u8),
            HidMouseButton::Right => (NX_RMOUSEDOWN, NX_RMOUSEUP, 1u8),
            HidMouseButton::Middle => (NX_OMOUSEDOWN, NX_OMOUSEUP, 2u8),
        };
        self.post_button_event(down_ty, button_number, click_state, 255)?;
        std::thread::sleep(std::time::Duration::from_millis(24));
        self.post_button_event(up_ty, button_number, click_state, 0)?;
        Ok(())
    }

    /// Move to `(to_x, to_y)` via calibrated relative HID ticks and perform
    /// `count` clicks of `button`.
    pub fn click_at(
        &self,
        from_x: f64,
        from_y: f64,
        to_x: f64,
        to_y: f64,
        button: HidMouseButton,
        count: usize,
    ) -> Result<(), HidDeltaError> {
        self.move_to(from_x, from_y, to_x, to_y)?;
        std::thread::sleep(std::time::Duration::from_millis(12));
        for idx in 0..count.max(1) {
            self.click_button(button, (idx + 1) as i32)?;
            if count > 1 && idx + 1 < count {
                std::thread::sleep(std::time::Duration::from_millis(60));
            }
        }
        Ok(())
    }

    fn post_button_event(
        &self,
        event_type: u32,
        button_number: u8,
        click_state: i32,
        pressure: u8,
    ) -> Result<(), HidDeltaError> {
        let mut data = NxEventData::default();
        data.mouse = NxMouseData {
            subx: 0,
            suby: 0,
            event_num: 0,
            click: click_state.max(1),
            pressure,
            button_number,
            sub_type: 0,
            reserved2: 0,
            reserved3: 0,
            tablet_padding: [0u8; 40],
        };
        let kr = unsafe {
            IOHIDPostEvent(
                self.connect,
                event_type,
                IoGPoint::default(),
                &data,
                K_NX_EVENT_DATA_VERSION,
                0,
                0,
            )
        };
        if kr == 0 {
            Ok(())
        } else {
            Err(HidDeltaError::PostFailed(kr))
        }
    }
}

impl Drop for HidDeltaBackend {
    fn drop(&mut self) {
        if self.connect != 0 {
            unsafe {
                let _ = IOServiceClose(self.connect);
            }
            self.connect = 0;
        }
    }
}

fn open_hid_param_connect() -> Result<u32, HidDeltaError> {
    unsafe {
        let matching = IOServiceMatching(b"IOHIDSystem\0".as_ptr().cast());
        if matching.is_null() {
            return Err(HidDeltaError::HidSystemUnavailable);
        }
        let service = IOServiceGetMatchingService(K_IO_MAIN_PORT_DEFAULT, matching);
        if service == 0 {
            return Err(HidDeltaError::HidSystemUnavailable);
        }
        let mut connect: u32 = 0;
        let kr = IOServiceOpen(
            service,
            mach_task_self_,
            K_IO_HID_PARAM_CONNECT_TYPE,
            &mut connect,
        );
        let _ = IOObjectRelease(service);
        if kr != 0 || connect == 0 {
            return Err(HidDeltaError::OpenFailed(kr));
        }
        Ok(connect)
    }
}

fn read_iohid_acceleration_with_key() -> Option<f64> {
    let connect = open_hid_param_connect().ok()?;
    let mut accel = 0.0_f64;
    let keys = ["HIDMouseAcceleration", "HIDPointerAcceleration"];
    let mut result = None;
    for key_name in keys {
        let key = CFString::new(key_name);
        let kr =
            unsafe { IOHIDGetAccelerationWithKey(connect, key.as_concrete_TypeRef(), &mut accel) };
        if kr == 0 && accel.is_finite() && accel >= 0.0 {
            result = Some(accel);
            break;
        }
    }
    unsafe {
        let _ = IOServiceClose(connect);
    }
    result
}

fn read_hid_parameters() -> (Option<f64>, bool) {
    unsafe {
        let matching = IOServiceMatching(b"IOHIDSystem\0".as_ptr().cast());
        if matching.is_null() {
            return (None, false);
        }
        let service = IOServiceGetMatchingService(K_IO_MAIN_PORT_DEFAULT, matching);
        if service == 0 {
            return (None, false);
        }
        let key = CFString::new("HIDParameters");
        let prop = IORegistryEntryCreateCFProperty(
            service,
            key.as_concrete_TypeRef(),
            std::ptr::null(),
            0,
        );
        let _ = IOObjectRelease(service);
        if prop.is_null() {
            return (None, false);
        }
        let cf_value = CFType::wrap_under_create_rule(prop);
        let Some(dict) = cf_value.downcast::<CFDictionary>() else {
            return (None, false);
        };
        let accel_key = CFString::new("HIDPointerAcceleration");
        let accel = dict
            .find(accel_key.as_CFTypeRef())
            .map(|ptr| CFType::wrap_under_get_rule(*ptr))
            .and_then(|v| v.downcast::<CFNumber>())
            .and_then(|n| n.to_i64())
            .filter(|&raw| raw >= 0)
            // HIDParameters stores acceleration as 16.16 fixed-point.
            .map(|raw| (raw as f64) / 65536.0);
        let linear_key = CFString::new("HIDUseLinearScalingMouseAcceleration");
        let linear = dict
            .find(linear_key.as_CFTypeRef())
            .map(|ptr| CFType::wrap_under_get_rule(*ptr))
            .map(|v| {
                if let Some(b) = v.downcast::<CFBoolean>() {
                    bool::from(b)
                } else if let Some(n) = v.downcast::<CFNumber>() {
                    n.to_i64().unwrap_or(0) != 0
                } else {
                    false
                }
            })
            .unwrap_or(false);
        (accel, linear)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_input_monitoring_returns_structured_error_code() {
        let err = HidDeltaBackend::open_with_permission(false)
            .err()
            .expect("must fail without input monitoring");
        assert_eq!(err, HidDeltaError::InputMonitoringMissing);
        assert_eq!(err.code(), "input_monitoring_missing");
    }

    #[test]
    fn zero_delta_produces_no_steps() {
        let curve = PointerAccelerationCurve::default();
        assert!(curve.decompose_relative_steps(0.0, 0.0, 16).is_empty());
        assert!(curve
            .decompose_relative_steps(f64::NAN, 10.0, 16)
            .is_empty());
        assert!(curve
            .decompose_relative_steps(10.0, f64::INFINITY, 16)
            .is_empty());
    }

    #[test]
    fn ballistic_gain_is_monotonic_in_speed_and_acceleration() {
        let low = PointerAccelerationCurve::new(0.5, false);
        let high = PointerAccelerationCurve::new(2.0, false);

        for curve in [low, high] {
            let mut prev = curve.gain_for_step(0.0);
            for r in [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0] {
                let g = curve.gain_for_step(r);
                assert!(
                    g >= prev,
                    "gain must be non-decreasing: r={r}, prev={prev}, g={g}"
                );
                prev = g;
            }
        }
        for r in [1.0, 4.0, 12.0, 32.0] {
            assert!(
                high.gain_for_step(r) > low.gain_for_step(r),
                "higher acceleration must yield greater gain at r={r}"
            );
        }
    }

    #[test]
    fn inverse_decomposition_lands_accurately_across_curves_and_distances() {
        let curves = [
            PointerAccelerationCurve::new(0.0, false),
            PointerAccelerationCurve::new(0.6875, false),
            PointerAccelerationCurve::new(1.5, false),
            PointerAccelerationCurve::new(3.0, false),
            PointerAccelerationCurve::new(0.6875, true),
            PointerAccelerationCurve::new(2.0, true),
        ];
        let targets = [
            (1.0, 0.0),
            (0.0, -7.0),
            (13.5, -24.25),
            (-180.0, 95.0),
            (640.0, 480.0),
            (-1280.0, -720.0),
        ];

        for curve in curves {
            let max_step = 16;
            let min_unit_gain = curve.gain_for_step(1.0);
            let tolerance = (min_unit_gain * 0.85).max(1.0);
            for (tx, ty) in targets {
                let steps = curve.decompose_relative_steps(tx, ty, max_step);
                if tx.hypot(ty) > 0.5 * min_unit_gain {
                    assert!(
                        !steps.is_empty(),
                        "target ({tx}, {ty}) beyond half-quantum must emit steps for {curve:?}"
                    );
                }
                assert!(steps.len() <= MAX_RELATIVE_STEPS);
                for &(dx, dy) in &steps {
                    assert!(
                        dx.abs() <= max_step && dy.abs() <= max_step,
                        "step ({dx}, {dy}) exceeded max_step={max_step}"
                    );
                }
                let (sim_x, sim_y) = curve.simulate_path(&steps);
                let error = (tx - sim_x).hypot(ty - sim_y);
                assert!(
                    error <= tolerance,
                    "curve={curve:?} target=({tx}, {ty}) sim=({sim_x:.2}, {sim_y:.2}) err={error:.3} > tol={tolerance:.3}"
                );
            }
        }
    }

    #[test]
    fn system_curve_probe_returns_finite_valid_parameters() {
        invalidate_acceleration_cache();
        let uncached = PointerAccelerationCurve::from_system_uncached();
        let cached = PointerAccelerationCurve::from_system();
        assert_eq!(uncached, cached);
        assert!(cached.acceleration.is_finite());
        assert!((0.0..=3.0).contains(&cached.acceleration));
        assert!(cached.gain_for_step(4.0) >= 1.0);
    }
}
