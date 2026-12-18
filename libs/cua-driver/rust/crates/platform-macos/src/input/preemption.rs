//! Passive source-tagged `CGEventTap` physical-input watcher for macOS.
//!
//! Runs a listen-only `CGEventTap` (`kCGHIDEventTap` with `kCGSessionEventTap`
//! fallback, `kCGEventTapOptionListenOnly`) on a dedicated background
//! `CFRunLoop` thread. Events tagged with [`AGENT_EVENT_SOURCE_USER_DATA`] via
//! `kCGEventSourceUserData` are ignored so synthetic agent actions and
//! held-input cleanup events never self-preempt.
//!
//! When ListenEvent permission or Window Server graphic-session access is
//! absent (for example in headless CI), the watcher degrades gracefully without
//! crashing or raising an OS permission prompt while keeping the underlying
//! [`PreemptionController`] active for deterministic state-machine checks.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use core_foundation::runloop::{kCFRunLoopCommonModes, kCFRunLoopDefaultMode};
use serde::{Deserialize, Serialize};
use tracing::{debug, warn};

pub use cua_driver_core::preemption::{
    monotonic_now_ms, InputObservationOutcome, InterruptionKind, PhysicalEventKind,
    PhysicalInputEvent, PreemptionConfig, PreemptionConfigPatch, PreemptionController,
    PreemptionGuard, PreemptionNack, PreemptionReason, PreemptionStateSnapshot,
    AGENT_EVENT_SOURCE_USER_DATA, MACOS_KEYCODE_ESCAPE,
};

use crate::input::held_inputs::{
    held_inputs_snapshot, release_all_held_inputs, HeldInputsSnapshot, ReleasedInputsReceipt,
};

// Standard public CoreGraphics constants (<CoreGraphics/CGEventTypes.h>).
const K_CG_HID_EVENT_TAP: u32 = 0;
const K_CG_SESSION_EVENT_TAP: u32 = 1;
const K_CG_HEAD_INSERT_EVENT_TAP: u32 = 0;
const K_CG_EVENT_TAP_OPTION_LISTEN_ONLY: u32 = 0x0000_0001;

pub(crate) const K_CG_EVENT_LEFT_MOUSE_DOWN: u32 = 1;
pub(crate) const K_CG_EVENT_LEFT_MOUSE_UP: u32 = 2;
pub(crate) const K_CG_EVENT_RIGHT_MOUSE_DOWN: u32 = 3;
pub(crate) const K_CG_EVENT_RIGHT_MOUSE_UP: u32 = 4;
pub(crate) const K_CG_EVENT_MOUSE_MOVED: u32 = 5;
pub(crate) const K_CG_EVENT_LEFT_MOUSE_DRAGGED: u32 = 6;
pub(crate) const K_CG_EVENT_RIGHT_MOUSE_DRAGGED: u32 = 7;
pub(crate) const K_CG_EVENT_KEY_DOWN: u32 = 10;
pub(crate) const K_CG_EVENT_KEY_UP: u32 = 11;
pub(crate) const K_CG_EVENT_FLAGS_CHANGED: u32 = 12;
pub(crate) const K_CG_EVENT_SCROLL_WHEEL: u32 = 22;
pub(crate) const K_CG_EVENT_OTHER_MOUSE_DOWN: u32 = 25;
pub(crate) const K_CG_EVENT_OTHER_MOUSE_UP: u32 = 26;
pub(crate) const K_CG_EVENT_OTHER_MOUSE_DRAGGED: u32 = 27;

const K_CG_EVENT_TAP_DISABLED_BY_TIMEOUT: u32 = 0xFFFF_FFFE;
const K_CG_EVENT_TAP_DISABLED_BY_USER_INPUT: u32 = 0xFFFF_FFFF;

const K_CG_KEYBOARD_EVENT_AUTOREPEAT: u32 = 8;
const K_CG_KEYBOARD_EVENT_KEYCODE: u32 = 9;
const K_CG_EVENT_SOURCE_USER_DATA: u32 = 42;

const PREEMPTION_EVENT_MASK: u64 = (1u64 << K_CG_EVENT_LEFT_MOUSE_DOWN)
    | (1u64 << K_CG_EVENT_LEFT_MOUSE_UP)
    | (1u64 << K_CG_EVENT_RIGHT_MOUSE_DOWN)
    | (1u64 << K_CG_EVENT_RIGHT_MOUSE_UP)
    | (1u64 << K_CG_EVENT_MOUSE_MOVED)
    | (1u64 << K_CG_EVENT_LEFT_MOUSE_DRAGGED)
    | (1u64 << K_CG_EVENT_RIGHT_MOUSE_DRAGGED)
    | (1u64 << K_CG_EVENT_KEY_DOWN)
    | (1u64 << K_CG_EVENT_KEY_UP)
    | (1u64 << K_CG_EVENT_FLAGS_CHANGED)
    | (1u64 << K_CG_EVENT_SCROLL_WHEEL)
    | (1u64 << K_CG_EVENT_OTHER_MOUSE_DOWN)
    | (1u64 << K_CG_EVENT_OTHER_MOUSE_UP)
    | (1u64 << K_CG_EVENT_OTHER_MOUSE_DRAGGED);

type CGEventTapProxy = *mut c_void;
type CGEventRef = *mut c_void;
type CFMachPortRef = *mut c_void;
type CFRunLoopRef = *mut c_void;
type CFRunLoopSourceRef = *mut c_void;
type CFAllocatorRef = *const c_void;

type CGEventTapCallBack = extern "C" fn(
    proxy: CGEventTapProxy,
    event_type: u32,
    event: CGEventRef,
    user_info: *mut c_void,
) -> CGEventRef;

#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {
    fn CGPreflightListenEventAccess() -> bool;
    fn CGEventTapCreate(
        tap: u32,
        place: u32,
        options: u32,
        events_of_interest: u64,
        callback: CGEventTapCallBack,
        user_info: *mut c_void,
    ) -> CFMachPortRef;
    fn CGEventTapEnable(tap: CFMachPortRef, enable: bool);
    fn CGEventGetIntegerValueField(event: CGEventRef, field: u32) -> i64;
}

#[link(name = "CoreFoundation", kind = "framework")]
extern "C" {
    fn CFMachPortCreateRunLoopSource(
        allocator: CFAllocatorRef,
        port: CFMachPortRef,
        order: isize,
    ) -> CFRunLoopSourceRef;
    fn CFMachPortInvalidate(port: CFMachPortRef);
    fn CFRunLoopGetCurrent() -> CFRunLoopRef;
    fn CFRunLoopAddSource(
        rl: CFRunLoopRef,
        source: CFRunLoopSourceRef,
        mode: core_foundation::string::CFStringRef,
    );
    fn CFRunLoopRemoveSource(
        rl: CFRunLoopRef,
        source: CFRunLoopSourceRef,
        mode: core_foundation::string::CFStringRef,
    );
    fn CFRunLoopRunInMode(
        mode: core_foundation::string::CFStringRef,
        seconds: f64,
        return_after_source_handled: u8,
    ) -> i32;
    fn CFRunLoopStop(rl: CFRunLoopRef);
    fn CFRunLoopWakeUp(rl: CFRunLoopRef);
    fn CFRetain(cf: *const c_void) -> *const c_void;
    fn CFRelease(cf: *const c_void);
}

/// Check whether macOS ListenEvent (Input Monitoring) access is currently
/// granted without triggering an OS permission prompt.
pub fn has_listen_event_access() -> bool {
    unsafe { CGPreflightListenEventAccess() }
}

/// Pure classification of raw `CGEvent` type and integer fields into a
/// normalized [`PhysicalInputEvent`].
pub fn classify_cg_event_fields(
    event_type: u32,
    keycode: i64,
    autorepeat: i64,
    source_user_data: i64,
    timestamp_ms: u64,
) -> Option<PhysicalInputEvent> {
    let kind = match event_type {
        K_CG_EVENT_MOUSE_MOVED
        | K_CG_EVENT_LEFT_MOUSE_DRAGGED
        | K_CG_EVENT_RIGHT_MOUSE_DRAGGED
        | K_CG_EVENT_OTHER_MOUSE_DRAGGED => PhysicalEventKind::PointerMove,

        K_CG_EVENT_LEFT_MOUSE_DOWN
        | K_CG_EVENT_LEFT_MOUSE_UP
        | K_CG_EVENT_RIGHT_MOUSE_DOWN
        | K_CG_EVENT_RIGHT_MOUSE_UP
        | K_CG_EVENT_OTHER_MOUSE_DOWN
        | K_CG_EVENT_OTHER_MOUSE_UP
        | K_CG_EVENT_SCROLL_WHEEL => PhysicalEventKind::ClickOrScroll,

        K_CG_EVENT_KEY_DOWN => PhysicalEventKind::KeyDown {
            keycode: keycode.clamp(0, u16::MAX as i64) as u16,
            is_autorepeat: autorepeat != 0,
        },

        K_CG_EVENT_KEY_UP | K_CG_EVENT_FLAGS_CHANGED => PhysicalEventKind::KeyOther,

        _ => return None,
    };

    Some(PhysicalInputEvent {
        kind,
        source_user_data,
        timestamp_ms,
    })
}

/// Diagnostic snapshot of the passive macOS `CGEventTap` listener.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EventTapWatcherStatus {
    pub tap_active: bool,
    pub tap_location: String,
    pub listen_event_access: bool,
    pub graphic_access: bool,
    pub tap_reenable_count: u64,
    pub tap_disabled_by_user: bool,
    pub tap_unavailable_reason: Option<String>,
}

struct TapCallbackContext {
    controller: Arc<PreemptionController>,
    tap_port: AtomicPtr<c_void>,
    tap_reenable_count: Arc<AtomicU64>,
    tap_disabled_by_user: Arc<AtomicBool>,
}

extern "C" fn event_tap_callback(
    _proxy: CGEventTapProxy,
    event_type: u32,
    event: CGEventRef,
    user_info: *mut c_void,
) -> CGEventRef {
    if user_info.is_null() {
        return event;
    }

    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let ctx = unsafe { &*(user_info as *const TapCallbackContext) };

        if event_type == K_CG_EVENT_TAP_DISABLED_BY_TIMEOUT {
            let port = ctx.tap_port.load(Ordering::Acquire);
            if !port.is_null() {
                unsafe {
                    CGEventTapEnable(port, true);
                }
                ctx.tap_reenable_count.fetch_add(1, Ordering::Relaxed);
            }
            return;
        }

        if event_type == K_CG_EVENT_TAP_DISABLED_BY_USER_INPUT {
            ctx.tap_disabled_by_user.store(true, Ordering::Release);
            return;
        }

        if event.is_null() {
            return;
        }

        let source_user_data =
            unsafe { CGEventGetIntegerValueField(event, K_CG_EVENT_SOURCE_USER_DATA) };
        if source_user_data == AGENT_EVENT_SOURCE_USER_DATA {
            return;
        }

        let (keycode, autorepeat) = if event_type == K_CG_EVENT_KEY_DOWN {
            unsafe {
                (
                    CGEventGetIntegerValueField(event, K_CG_KEYBOARD_EVENT_KEYCODE),
                    CGEventGetIntegerValueField(event, K_CG_KEYBOARD_EVENT_AUTOREPEAT),
                )
            }
        } else {
            (0, 0)
        };

        if let Some(physical_event) = classify_cg_event_fields(
            event_type,
            keycode,
            autorepeat,
            source_user_data,
            monotonic_now_ms(),
        ) {
            let _ = ctx.controller.record_physical_event(physical_event);
        }
    }));

    // Passive listen-only tap always returns the original event unmodified.
    event
}

struct TapThreadHandle {
    run_loop: AtomicPtr<c_void>,
    stop_requested: Arc<AtomicBool>,
    join_handle: Mutex<Option<JoinHandle<()>>>,
}

impl TapThreadHandle {
    fn stop(&self) {
        self.stop_requested.store(true, Ordering::Release);
        let rl = self.run_loop.swap(std::ptr::null_mut(), Ordering::AcqRel);
        if !rl.is_null() {
            unsafe {
                CFRunLoopStop(rl);
                CFRunLoopWakeUp(rl);
                CFRelease(rl as *const c_void);
            }
        }
        if let Some(handle) = self
            .join_handle
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
        {
            let _ = handle.join();
        }
    }
}

impl Drop for TapThreadHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

/// macOS preemption watcher owning the [`PreemptionController`], passive
/// `CGEventTap` background thread (when permitted), and latest held-input
/// release receipt from double-Escape abort handling.
pub struct MacosPreemptionWatcher {
    controller: Arc<PreemptionController>,
    tap_active: AtomicBool,
    tap_location: Mutex<String>,
    listen_event_access: bool,
    graphic_access: bool,
    tap_reenable_count: Arc<AtomicU64>,
    tap_disabled_by_user: Arc<AtomicBool>,
    tap_unavailable_reason: Mutex<Option<String>>,
    last_release_receipt: Arc<Mutex<Option<ReleasedInputsReceipt>>>,
    thread_handle: Mutex<Option<TapThreadHandle>>,
}

fn event_tap_disabled_reason_from(
    in_test: bool,
    env_disable: bool,
    args: &[String],
) -> Option<(&'static str, &'static str)> {
    if in_test {
        return Some(("disabled_in_test", "disabled_in_test"));
    }
    if env_disable {
        return Some(("disabled_by_env", "disabled_by_env"));
    }
    if args.iter().any(|arg| arg == "--no-permissions-gate") {
        return Some((
            "disabled_by_no_permissions_gate",
            "disabled_by_no_permissions_gate",
        ));
    }
    None
}

fn event_tap_disabled_reason() -> Option<(&'static str, &'static str)> {
    let env_disable = std::env::var("CUA_DISABLE_EVENT_TAP").ok().as_deref() == Some("1")
        || std::env::var("CUA_DRIVER_DISABLE_EVENT_TAP")
            .ok()
            .as_deref()
            == Some("1");
    let args: Vec<String> = std::env::args().collect();
    event_tap_disabled_reason_from(cfg!(test), env_disable, &args)
}

impl MacosPreemptionWatcher {
    /// Create a watcher and start the passive listen-only `CGEventTap` on a
    /// background `CFRunLoop` thread when graphic-session and ListenEvent
    /// permissions are available. Degrades cleanly otherwise.
    pub fn start_default() -> Arc<Self> {
        Self::start_with_release_fn(PreemptionConfig::default(), Arc::new(release_all_held_inputs))
    }

    /// Create a watcher without starting an OS `CGEventTap` thread (intended
    /// for deterministic unit and integration tests).
    pub fn new_for_test(
        config: PreemptionConfig,
        release_fn: Arc<dyn Fn() -> ReleasedInputsReceipt + Send + Sync>,
    ) -> Arc<Self> {
        let last_release_receipt = Arc::new(Mutex::new(None));
        let receipt_slot = last_release_receipt.clone();
        let controller = Arc::new(PreemptionController::new(
            config,
            Some(Arc::new(move || {
                let receipt = release_fn();
                *receipt_slot
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(receipt);
            })),
        ));

        Arc::new(Self {
            controller,
            tap_active: AtomicBool::new(false),
            tap_location: Mutex::new("test_injected".to_owned()),
            listen_event_access: false,
            graphic_access: false,
            tap_reenable_count: Arc::new(AtomicU64::new(0)),
            tap_disabled_by_user: Arc::new(AtomicBool::new(false)),
            tap_unavailable_reason: Mutex::new(Some("test_mode_no_os_tap".to_owned())),
            last_release_receipt,
            thread_handle: Mutex::new(None),
        })
    }

    fn start_with_release_fn(
        config: PreemptionConfig,
        release_fn: Arc<dyn Fn() -> ReleasedInputsReceipt + Send + Sync>,
    ) -> Arc<Self> {
        let last_release_receipt = Arc::new(Mutex::new(None));
        let receipt_slot = last_release_receipt.clone();
        let controller = Arc::new(PreemptionController::new(
            config,
            Some(Arc::new(move || {
                let receipt = release_fn();
                *receipt_slot
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(receipt);
            })),
        ));

        let tap_reenable_count = Arc::new(AtomicU64::new(0));
        let tap_disabled_by_user = Arc::new(AtomicBool::new(false));
        let disabled_reason = event_tap_disabled_reason();
        let graphic_access = if disabled_reason.is_none() {
            crate::session::has_graphic_access()
        } else {
            false
        };
        // Always check CGPreflightListenEventAccess() silently BEFORE ever
        // considering CGEventTapCreate so unsigned/unpermitted binaries never
        // trigger a macOS TCC Input Monitoring dialog.
        let listen_event_access = if disabled_reason.is_none() && graphic_access {
            has_listen_event_access()
        } else {
            false
        };

        let watcher = Arc::new(Self {
            controller: controller.clone(),
            tap_active: AtomicBool::new(false),
            tap_location: Mutex::new("unavailable".to_owned()),
            listen_event_access,
            graphic_access,
            tap_reenable_count: tap_reenable_count.clone(),
            tap_disabled_by_user: tap_disabled_by_user.clone(),
            tap_unavailable_reason: Mutex::new(None),
            last_release_receipt,
            thread_handle: Mutex::new(None),
        });

        if let Some((location, reason)) = disabled_reason {
            *watcher.tap_location.lock().unwrap() = location.to_owned();
            *watcher.tap_unavailable_reason.lock().unwrap() = Some(reason.to_owned());
            return watcher;
        }

        if !graphic_access {
            debug!("preemption event tap degraded: no Window Server graphic-session access");
            *watcher.tap_unavailable_reason.lock().unwrap() =
                Some("no_graphic_session".to_owned());
            return watcher;
        }

        if !listen_event_access {
            debug!("preemption event tap degraded: ListenEvent (Input Monitoring) access not granted");
            *watcher.tap_unavailable_reason.lock().unwrap() =
                Some("input_monitoring_not_granted".to_owned());
            return watcher;
        }

        let (tx, rx) = mpsc::channel::<Result<(String, usize), String>>();
        let bg_controller = controller;
        let bg_reenable = tap_reenable_count;
        let bg_disabled = tap_disabled_by_user;
        let stop_requested = Arc::new(AtomicBool::new(false));
        let bg_stop_requested = stop_requested.clone();

        match thread::Builder::new()
            .name("cua-macos-eventtap-preemption".to_owned())
            .spawn(move || {
                run_event_tap_thread(
                    bg_controller,
                    bg_reenable,
                    bg_disabled,
                    bg_stop_requested,
                    tx,
                );
            }) {
            Ok(join_handle) => match rx.recv_timeout(Duration::from_secs(2)) {
                Ok(Ok((location, rl_addr))) => {
                    watcher.tap_active.store(true, Ordering::Release);
                    *watcher.tap_location.lock().unwrap() = location;
                    *watcher.thread_handle.lock().unwrap() = Some(TapThreadHandle {
                        run_loop: AtomicPtr::new(rl_addr as *mut c_void),
                        stop_requested,
                        join_handle: Mutex::new(Some(join_handle)),
                    });
                }
                Ok(Err(reason)) => {
                    warn!(%reason, "preemption event tap degraded gracefully");
                    *watcher.tap_unavailable_reason.lock().unwrap() = Some(reason);
                    let _ = join_handle.join();
                }
                Err(_) => {
                    stop_requested.store(true, Ordering::Release);
                    warn!("preemption event tap startup timed out; continuing in degraded mode");
                    *watcher.tap_unavailable_reason.lock().unwrap() =
                        Some("event_tap_startup_timeout".to_owned());
                }
            },
            Err(err) => {
                warn!(%err, "failed to spawn preemption event tap thread");
                *watcher.tap_unavailable_reason.lock().unwrap() =
                    Some(format!("thread_spawn_failed: {err}"));
            }
        }

        watcher
    }

    /// Underlying [`PreemptionController`] installed on `ToolRegistry`.
    pub fn controller(&self) -> Arc<PreemptionController> {
        self.controller.clone()
    }

    /// Feed a synthetic or captured [`PhysicalInputEvent`] directly into the
    /// controller (primarily for deterministic testing).
    pub fn observe_physical_event(&self, event: PhysicalInputEvent) -> InputObservationOutcome {
        self.controller.record_physical_event(event)
    }

    /// Current status of the macOS `CGEventTap` listener.
    pub fn watcher_status(&self) -> EventTapWatcherStatus {
        EventTapWatcherStatus {
            tap_active: self.tap_active.load(Ordering::Acquire),
            tap_location: self
                .tap_location
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone(),
            listen_event_access: self.listen_event_access,
            graphic_access: self.graphic_access,
            tap_reenable_count: self.tap_reenable_count.load(Ordering::Relaxed),
            tap_disabled_by_user: self.tap_disabled_by_user.load(Ordering::Acquire),
            tap_unavailable_reason: self
                .tap_unavailable_reason
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone(),
        }
    }

    /// Latest held-input release receipt produced by a double-Escape abort.
    pub fn last_release_receipt(&self) -> Option<ReleasedInputsReceipt> {
        self.last_release_receipt
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Snapshot of currently tracked held synthetic inputs.
    pub fn held_inputs(&self) -> HeldInputsSnapshot {
        held_inputs_snapshot()
    }

    /// Explicitly stop the background `CFRunLoop` thread if active.
    pub fn stop(&self) {
        self.tap_active.store(false, Ordering::Release);
        if let Some(handle) = self
            .thread_handle
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
        {
            handle.stop();
        }
    }
}

fn run_event_tap_thread(
    controller: Arc<PreemptionController>,
    tap_reenable_count: Arc<AtomicU64>,
    tap_disabled_by_user: Arc<AtomicBool>,
    stop_requested: Arc<AtomicBool>,
    ready_tx: mpsc::Sender<Result<(String, usize), String>>,
) {
    let ctx = Box::new(TapCallbackContext {
        controller,
        tap_port: AtomicPtr::new(std::ptr::null_mut()),
        tap_reenable_count,
        tap_disabled_by_user,
    });
    let ctx_ptr = Box::into_raw(ctx) as *mut c_void;

    let (tap_port, location) = unsafe {
        let hid_port = CGEventTapCreate(
            K_CG_HID_EVENT_TAP,
            K_CG_HEAD_INSERT_EVENT_TAP,
            K_CG_EVENT_TAP_OPTION_LISTEN_ONLY,
            PREEMPTION_EVENT_MASK,
            event_tap_callback,
            ctx_ptr,
        );
        if !hid_port.is_null() {
            (hid_port, "hid".to_owned())
        } else {
            let session_port = CGEventTapCreate(
                K_CG_SESSION_EVENT_TAP,
                K_CG_HEAD_INSERT_EVENT_TAP,
                K_CG_EVENT_TAP_OPTION_LISTEN_ONLY,
                PREEMPTION_EVENT_MASK,
                event_tap_callback,
                ctx_ptr,
            );
            (session_port, "session".to_owned())
        }
    };

    if tap_port.is_null() {
        let _ = ready_tx.send(Err("cg_event_tap_create_returned_null".to_owned()));
        unsafe {
            drop(Box::from_raw(ctx_ptr as *mut TapCallbackContext));
        }
        return;
    }

    unsafe {
        (*(ctx_ptr as *const TapCallbackContext))
            .tap_port
            .store(tap_port, Ordering::Release);
    }

    let run_loop_source = unsafe { CFMachPortCreateRunLoopSource(std::ptr::null(), tap_port, 0) };
    if run_loop_source.is_null() {
        let _ = ready_tx.send(Err("cf_mach_port_run_loop_source_null".to_owned()));
        unsafe {
            CFMachPortInvalidate(tap_port);
            CFRelease(tap_port as *const c_void);
            drop(Box::from_raw(ctx_ptr as *mut TapCallbackContext));
        }
        return;
    }

    unsafe {
        let rl = CFRunLoopGetCurrent();
        // Retain one reference handed to TapThreadHandle for shutdown signaling.
        CFRetain(rl as *const c_void);
        CFRunLoopAddSource(rl, run_loop_source, kCFRunLoopCommonModes);
        CGEventTapEnable(tap_port, true);

        if ready_tx.send(Ok((location, rl as usize))).is_err() {
            CFRunLoopRemoveSource(rl, run_loop_source, kCFRunLoopCommonModes);
            CFMachPortInvalidate(tap_port);
            CFRelease(run_loop_source as *const c_void);
            CFRelease(tap_port as *const c_void);
            CFRelease(rl as *const c_void);
            drop(Box::from_raw(ctx_ptr as *mut TapCallbackContext));
            return;
        }

        // Run in bounded slices checking `stop_requested` so a stop() call that
        // races ahead of the first run-loop entry can never deadlock join().
        while !stop_requested.load(Ordering::Acquire) {
            CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.25, 0);
        }

        CFRunLoopRemoveSource(rl, run_loop_source, kCFRunLoopCommonModes);
        CFMachPortInvalidate(tap_port);
        CFRelease(run_loop_source as *const c_void);
        CFRelease(tap_port as *const c_void);
        drop(Box::from_raw(ctx_ptr as *mut TapCallbackContext));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::held_inputs::{
        HeldInputsTracker, HeldModifierKey, HeldMouseButton, SyntheticReleasePoster,
    };

    #[derive(Default)]
    struct MockPoster {
        count: Mutex<usize>,
        tags: Mutex<Vec<i64>>,
    }

    impl SyntheticReleasePoster for MockPoster {
        fn post_mouse_up(
            &self,
            _button: HeldMouseButton,
            _point: Option<(f64, f64)>,
            source_user_data: i64,
        ) -> bool {
            *self.count.lock().unwrap() += 1;
            self.tags.lock().unwrap().push(source_user_data);
            true
        }

        fn post_modifier_up(&self, _modifier: HeldModifierKey, source_user_data: i64) -> bool {
            *self.count.lock().unwrap() += 1;
            self.tags.lock().unwrap().push(source_user_data);
            true
        }

        fn post_clear_flags(&self, source_user_data: i64) -> bool {
            *self.count.lock().unwrap() += 1;
            self.tags.lock().unwrap().push(source_user_data);
            true
        }
    }

    #[test]
    fn classify_cg_event_fields_maps_pointer_click_keyboard_and_autorepeat() {
        let mv = classify_cg_event_fields(K_CG_EVENT_MOUSE_MOVED, 0, 0, 0, 100).unwrap();
        assert_eq!(mv.kind, PhysicalEventKind::PointerMove);
        assert_eq!(mv.source_user_data, 0);

        let click = classify_cg_event_fields(K_CG_EVENT_LEFT_MOUSE_DOWN, 0, 0, 0, 101).unwrap();
        assert_eq!(click.kind, PhysicalEventKind::ClickOrScroll);

        let scroll = classify_cg_event_fields(K_CG_EVENT_SCROLL_WHEEL, 0, 0, 0, 102).unwrap();
        assert_eq!(scroll.kind, PhysicalEventKind::ClickOrScroll);

        let esc_repeat = classify_cg_event_fields(
            K_CG_EVENT_KEY_DOWN,
            i64::from(MACOS_KEYCODE_ESCAPE),
            1,
            0,
            103,
        )
        .unwrap();
        assert_eq!(
            esc_repeat.kind,
            PhysicalEventKind::KeyDown {
                keycode: MACOS_KEYCODE_ESCAPE,
                is_autorepeat: true,
            }
        );

        let tagged = classify_cg_event_fields(
            K_CG_EVENT_MOUSE_MOVED,
            0,
            0,
            AGENT_EVENT_SOURCE_USER_DATA,
            104,
        )
        .unwrap();
        assert_eq!(tagged.source_user_data, AGENT_EVENT_SOURCE_USER_DATA);

        assert!(
            classify_cg_event_fields(K_CG_EVENT_TAP_DISABLED_BY_TIMEOUT, 0, 0, 0, 105).is_none()
        );
    }

    #[test]
    fn double_escape_in_watcher_releases_held_buttons_and_modifiers_with_agent_tag() {
        let tracker = Arc::new(HeldInputsTracker::new());
        let poster = Arc::new(MockPoster::default());

        tracker.mark_mouse_button_down(HeldMouseButton::Left, Some((42.0, 84.0)));
        tracker.mark_modifier_down(HeldModifierKey::Command);
        tracker.mark_modifier_down(HeldModifierKey::Shift);

        let tracker_cb = tracker.clone();
        let poster_cb = poster.clone();
        let watcher = MacosPreemptionWatcher::new_for_test(
            PreemptionConfig::default(),
            Arc::new(move || tracker_cb.release_all_with(poster_cb.as_ref())),
        );

        // Tagged agent Escape events do nothing.
        assert_eq!(
            watcher.observe_physical_event(
                classify_cg_event_fields(
                    K_CG_EVENT_KEY_DOWN,
                    i64::from(MACOS_KEYCODE_ESCAPE),
                    0,
                    AGENT_EVENT_SOURCE_USER_DATA,
                    1_000,
                )
                .unwrap()
            ),
            InputObservationOutcome::IgnoredAgentEvent
        );
        assert!(watcher.last_release_receipt().is_none());

        // First untagged Escape + autorepeat Escape do not latch abort.
        watcher.observe_physical_event(
            classify_cg_event_fields(
                K_CG_EVENT_KEY_DOWN,
                i64::from(MACOS_KEYCODE_ESCAPE),
                0,
                0,
                2_000,
            )
            .unwrap(),
        );
        watcher.observe_physical_event(
            classify_cg_event_fields(
                K_CG_EVENT_KEY_DOWN,
                i64::from(MACOS_KEYCODE_ESCAPE),
                1,
                0,
                2_100,
            )
            .unwrap(),
        );
        assert!(!watcher.controller().is_abort_latched());
        assert!(watcher.last_release_receipt().is_none());

        // Second non-repeat untagged Escape within 400ms triggers abort + release.
        let outcome = watcher.observe_physical_event(
            classify_cg_event_fields(
                K_CG_EVENT_KEY_DOWN,
                i64::from(MACOS_KEYCODE_ESCAPE),
                0,
                0,
                2_250,
            )
            .unwrap(),
        );
        assert_eq!(
            outcome,
            InputObservationOutcome::HumanInterrupted {
                interruption_revision: 3,
                interruption_kind: InterruptionKind::DoubleEscape,
                double_escape_abort: true,
            }
        );
        assert!(watcher.controller().is_abort_latched());

        let receipt = watcher
            .last_release_receipt()
            .expect("double-Escape must invoke release_all_held_inputs");
        assert!(receipt.had_held_inputs);
        assert_eq!(receipt.released_buttons, vec![HeldMouseButton::Left]);
        assert_eq!(
            receipt.released_modifiers,
            vec![HeldModifierKey::Shift, HeldModifierKey::Command]
        );
        assert!(receipt.cleared_flags_event_posted);
        assert_eq!(receipt.posted_event_count, 4);
        assert_eq!(receipt.event_source_user_data, AGENT_EVENT_SOURCE_USER_DATA);
        assert!(tracker.snapshot().held_buttons.is_empty());
        assert!(tracker.snapshot().held_modifiers.is_empty());
        assert!(poster
            .tags
            .lock()
            .unwrap()
            .iter()
            .all(|tag| *tag == AGENT_EVENT_SOURCE_USER_DATA));
    }

    #[test]
    fn start_default_never_starts_live_event_tap_in_test_builds() {
        let watcher = MacosPreemptionWatcher::start_default();
        let status = watcher.watcher_status();
        assert!(!status.tap_active);
        assert_eq!(status.tap_location, "disabled_in_test");
        assert_eq!(
            status.tap_unavailable_reason.as_deref(),
            Some("disabled_in_test")
        );
        watcher.stop();
    }

    #[test]
    fn event_tap_disable_guards_honor_test_env_and_no_permissions_gate() {
        assert_eq!(
            event_tap_disabled_reason_from(true, false, &[]),
            Some(("disabled_in_test", "disabled_in_test"))
        );
        assert_eq!(
            event_tap_disabled_reason_from(false, true, &[]),
            Some(("disabled_by_env", "disabled_by_env"))
        );
        assert_eq!(
            event_tap_disabled_reason_from(
                false,
                false,
                &["cua-driver".into(), "--no-permissions-gate".into()]
            ),
            Some((
                "disabled_by_no_permissions_gate",
                "disabled_by_no_permissions_gate"
            ))
        );
        assert_eq!(
            event_tap_disabled_reason_from(false, false, &["cua-driver".into(), "mcp".into()]),
            None
        );
    }
}
