//! Monotonic capture timestamps and display-reconfiguration frame fences (macOS).
//!
//! Tracks display topology, resolution, backing-scale, and main-display switches
//! via `CGDisplayRegisterReconfigurationCallback`, incrementing an atomic
//! `display_generation` counter (starting at `1`) whenever the active display
//! configuration changes.
//!
//! Every frame and capture publication is stamped with `(display_generation,
//! captured_monotonic_ns)`. Coordinate-bound actions can validate both their
//! supplied `display_generation` and any referenced `capture_id`'s generation
//! against the live counter, failing closed pre-delivery with
//! `"stale_display_frame"` instead of clicking stale coordinates after a
//! display switch or scale change.

use core_graphics::display::{
    CGDirectDisplayID, CGDisplayChangeSummaryFlags, CGDisplayRegisterReconfigurationCallback,
};
use cua_driver_core::protocol::ToolResult;
use std::ffi::c_void;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

/// Structured wire refusal code emitted when a display switch or
/// reconfiguration invalidates a previously captured frame.
pub const STALE_DISPLAY_FRAME_CODE: &str = "stale_display_frame";

static DISPLAY_GENERATION: AtomicU64 = AtomicU64::new(1);
static DISPLAY_OBSERVER_REGISTERED: OnceLock<()> = OnceLock::new();
static MONOTONIC_FALLBACK_ORIGIN: OnceLock<Instant> = OnceLock::new();

/// Snapshot of the monotonic clock and active display generation taken at
/// capture time.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DisplayFenceStamp {
    pub display_generation: u64,
    pub captured_monotonic_ns: u64,
}

/// Mismatch returned when a caller or capture references a stale display
/// generation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DisplayGenerationMismatch {
    pub expected: u64,
    pub current: u64,
}

impl fmt::Display for DisplayGenerationMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "stale display generation: expected {}, current is {}",
            self.expected, self.current
        )
    }
}

impl std::error::Error for DisplayGenerationMismatch {}

/// Monotonic timestamp in nanoseconds from macOS's `CLOCK_UPTIME_RAW` clock
/// (falling back to a process-local `Instant` epoch if the syscall fails).
pub fn monotonic_now_ns() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `clock_gettime` writes to a valid stack `timespec` and is
    // thread-safe on macOS.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_UPTIME_RAW, &mut ts) };
    if rc == 0 && ts.tv_sec >= 0 && ts.tv_nsec >= 0 {
        let secs = ts.tv_sec as u64;
        let nanos = ts.tv_nsec as u64;
        if let Some(total) = secs.checked_mul(1_000_000_000).and_then(|s| s.checked_add(nanos)) {
            if total > 0 {
                return total;
            }
        }
    }
    let origin = MONOTONIC_FALLBACK_ORIGIN.get_or_init(Instant::now);
    u64::try_from(origin.elapsed().as_nanos())
        .unwrap_or(u64::MAX)
        .max(1)
}

/// Returns `true` when `CGDisplayRegisterReconfigurationCallback` flags indicate
/// a completed display topology, mode, scale, or main-display reconfiguration.
///
/// macOS invokes the callback twice per transition: first with
/// `kCGDisplayBeginConfigurationFlag` before changes take effect, and again
/// without that bit once the new display state is active. Bumping on the
/// completed transition avoids double-counting while still invalidating every
/// frame captured prior to the change.
pub fn should_bump_for_reconfiguration_flags(raw_flags: u32) -> bool {
    let flags = CGDisplayChangeSummaryFlags::from_bits_truncate(raw_flags);
    if flags.contains(CGDisplayChangeSummaryFlags::kCGDisplayBeginConfigurationFlag) {
        return false;
    }
    let relevant = CGDisplayChangeSummaryFlags::kCGDisplayMovedFlag
        | CGDisplayChangeSummaryFlags::kCGDisplaySetMainFlag
        | CGDisplayChangeSummaryFlags::kCGDisplaySetModeFlag
        | CGDisplayChangeSummaryFlags::kCGDisplayAddFlag
        | CGDisplayChangeSummaryFlags::kCGDisplayRemoveFlag
        | CGDisplayChangeSummaryFlags::kCGDisplayEnabledFlag
        | CGDisplayChangeSummaryFlags::kCGDisplayDisabledFlag
        | CGDisplayChangeSummaryFlags::kCGDisplayMirrorFlag
        | CGDisplayChangeSummaryFlags::kCGDisplayUnMirrorFlag
        | CGDisplayChangeSummaryFlags::kCGDisplayDesktopShapeChangedFlag;
    flags.intersects(relevant)
}

unsafe extern "C" fn display_reconfiguration_callback(
    _display: CGDirectDisplayID,
    flags: u32,
    _user_info: *const c_void,
) {
    if should_bump_for_reconfiguration_flags(flags) {
        bump_display_generation_inner();
    }
}

fn bump_display_generation_inner() -> u64 {
    let previous = DISPLAY_GENERATION.fetch_add(1, Ordering::AcqRel);
    let next = previous.wrapping_add(1);
    if next == 0 {
        DISPLAY_GENERATION.store(1, Ordering::Release);
        1
    } else {
        next
    }
}

/// Idempotently register the CoreGraphics display reconfiguration callback so
/// any display switch, resolution change, scale change, or topology update
/// atomically advances `display_generation`.
pub fn ensure_display_reconfiguration_observer() {
    DISPLAY_OBSERVER_REGISTERED.get_or_init(|| {
        // SAFETY: `display_reconfiguration_callback` is a valid C-ABI function
        // pointer with static lifetime and requires no user_info pointer.
        let status = unsafe {
            CGDisplayRegisterReconfigurationCallback(
                display_reconfiguration_callback,
                std::ptr::null(),
            )
        };
        if status != 0 {
            tracing::warn!(
                status,
                "CGDisplayRegisterReconfigurationCallback returned non-zero status"
            );
        }
    });
}

/// Current monotonic display generation (starts at `1`).
pub fn current_display_generation() -> u64 {
    ensure_display_reconfiguration_observer();
    DISPLAY_GENERATION.load(Ordering::Acquire)
}

/// Capture both the active `display_generation` and a fresh monotonic
/// nanosecond timestamp.
pub fn capture_fence_stamp() -> DisplayFenceStamp {
    DisplayFenceStamp {
        display_generation: current_display_generation(),
        captured_monotonic_ns: monotonic_now_ns(),
    }
}

/// Deterministically advance `display_generation` for tests and benchmarks,
/// returning the new generation.
pub fn bump_display_generation_for_test() -> u64 {
    ensure_display_reconfiguration_observer();
    bump_display_generation_inner()
}

/// Process-local lock for unit tests that mutate the global `DISPLAY_GENERATION`
/// atomic, preventing parallel test threads from racing on exact generation
/// equality assertions.
#[cfg(test)]
pub(crate) fn display_generation_test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: OnceLock<std::sync::Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// Validate that a caller-supplied `display_generation` matches the live host
/// display generation.
pub fn validate_display_generation(expected: u64) -> Result<u64, DisplayGenerationMismatch> {
    let current = current_display_generation();
    if expected == 0 || expected != current {
        return Err(DisplayGenerationMismatch { expected, current });
    }
    Ok(current)
}

/// Extract an optional `display_generation` field from tool arguments.
///
/// Absent or `null` yields `Ok(None)`. A positive integer yields `Ok(Some(v))`.
/// `0` fails closed with `"stale_display_frame"`, and malformed types fail with
/// `"invalid_arguments"`.
pub fn parse_optional_display_generation(args: &serde_json::Value) -> Result<Option<u64>, ToolResult> {
    let Some(raw) = args.get("display_generation") else {
        return Ok(None);
    };
    if raw.is_null() {
        return Ok(None);
    }
    let Some(value) = raw.as_u64() else {
        return Err(
            ToolResult::error("display_generation must be a positive integer.")
                .with_structured(serde_json::json!({
                    "code": "invalid_arguments",
                    "effect": "refused",
                })),
        );
    };
    if value == 0 {
        let current = current_display_generation();
        return Err(stale_display_frame_tool_result(
            Some(0),
            current,
            "display_generation 0 is invalid; acquire a fresh capture before acting",
        ));
    }
    Ok(Some(value))
}

/// Validate an optional `display_generation` argument in `args` against the
/// live display generation, failing closed pre-delivery with
/// `"stale_display_frame"` on mismatch.
pub fn validate_optional_display_generation_arg(
    args: &serde_json::Value,
) -> Result<Option<u64>, ToolResult> {
    let Some(expected) = parse_optional_display_generation(args)? else {
        return Ok(None);
    };
    match validate_display_generation(expected) {
        Ok(current) => Ok(Some(current)),
        Err(mismatch) => Err(stale_display_frame_tool_result(
            Some(mismatch.expected),
            mismatch.current,
            mismatch,
        )),
    }
}

/// Build the canonical structured pre-delivery refusal for a stale display
/// frame.
pub fn stale_display_frame_tool_result(
    expected: Option<u64>,
    current: u64,
    detail: impl fmt::Display,
) -> ToolResult {
    let mut structured = serde_json::json!({
        "code": STALE_DISPLAY_FRAME_CODE,
        "effect": "refused",
        "current_display_generation": current,
    });
    if let Some(expected_gen) = expected {
        structured["expected_display_generation"] = serde_json::json!(expected_gen);
    }
    ToolResult::error(format!(
        "Display configuration changed ({detail}). Take a fresh capture before acting."
    ))
    .with_structured(structured)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monotonic_timestamps_are_positive_and_non_decreasing() {
        let first = monotonic_now_ns();
        let second = monotonic_now_ns();
        let third = monotonic_now_ns();
        assert!(first > 0, "monotonic timestamp must be positive");
        assert!(second >= first, "timestamps must not go backwards");
        assert!(third >= second, "timestamps must not go backwards");
    }

    #[test]
    fn display_generation_starts_nonzero_and_bumps_monotonically() {
        let _guard = display_generation_test_lock();
        let before = current_display_generation();
        assert!(before >= 1);
        let after = bump_display_generation_for_test();
        assert!(after > before);
        assert_eq!(current_display_generation(), after);

        let stamp = capture_fence_stamp();
        assert_eq!(stamp.display_generation, after);
        assert!(stamp.captured_monotonic_ns > 0);
    }

    #[test]
    fn reconfiguration_flags_filter_begin_and_accept_topology_changes() {
        assert!(!should_bump_for_reconfiguration_flags(0));
        assert!(!should_bump_for_reconfiguration_flags(
            CGDisplayChangeSummaryFlags::kCGDisplayBeginConfigurationFlag.bits()
        ));
        assert!(!should_bump_for_reconfiguration_flags(
            (CGDisplayChangeSummaryFlags::kCGDisplayBeginConfigurationFlag
                | CGDisplayChangeSummaryFlags::kCGDisplaySetModeFlag)
                .bits()
        ));

        for flag in [
            CGDisplayChangeSummaryFlags::kCGDisplayMovedFlag,
            CGDisplayChangeSummaryFlags::kCGDisplaySetMainFlag,
            CGDisplayChangeSummaryFlags::kCGDisplaySetModeFlag,
            CGDisplayChangeSummaryFlags::kCGDisplayAddFlag,
            CGDisplayChangeSummaryFlags::kCGDisplayRemoveFlag,
            CGDisplayChangeSummaryFlags::kCGDisplayEnabledFlag,
            CGDisplayChangeSummaryFlags::kCGDisplayDisabledFlag,
            CGDisplayChangeSummaryFlags::kCGDisplayMirrorFlag,
            CGDisplayChangeSummaryFlags::kCGDisplayUnMirrorFlag,
            CGDisplayChangeSummaryFlags::kCGDisplayDesktopShapeChangedFlag,
        ] {
            assert!(
                should_bump_for_reconfiguration_flags(flag.bits()),
                "expected reconfiguration flag {flag:?} to bump display_generation"
            );
        }
    }

    #[test]
    fn validate_display_generation_rejects_stale_and_zero_values() {
        let _guard = display_generation_test_lock();
        let gen = bump_display_generation_for_test();
        assert_eq!(validate_display_generation(gen), Ok(gen));
        assert_eq!(
            validate_display_generation(0),
            Err(DisplayGenerationMismatch {
                expected: 0,
                current: gen,
            })
        );

        let next = bump_display_generation_for_test();
        assert_eq!(
            validate_display_generation(gen),
            Err(DisplayGenerationMismatch {
                expected: gen,
                current: next,
            })
        );

        let refusal = validate_optional_display_generation_arg(&serde_json::json!({
            "display_generation": gen
        }))
        .unwrap_err();
        let structured = refusal.structured_content.expect("structured refusal");
        assert_eq!(structured["code"], STALE_DISPLAY_FRAME_CODE);
        assert_eq!(structured["effect"], "refused");
        assert_eq!(structured["expected_display_generation"], gen);
        assert_eq!(structured["current_display_generation"], next);
    }
}
