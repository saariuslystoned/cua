//! macOS input-pipeline diagnostics: Input Monitoring TCC status and Secure
//! Event Input detection (including owning PID resolution via IOKit).
//!
//! Uses only public Apple frameworks:
//! - `CoreGraphics`: `CGPreflightListenEventAccess` / `CGRequestListenEventAccess`
//! - `Carbon` (HIToolbox): `IsSecureEventInputEnabled`
//! - `IOKit`: `IOServiceGetMatchingService` (`IOHIDSystem`),
//!   `IORegistryEntrySearchCFProperty` / `IORegistryGetRootEntry` for
//!   `IOConsoleUsers` (`kCGSSessionSecureInputPID` / `CGSSessionSecureInputPID`).

use std::cell::RefCell;
use std::ffi::{c_char, c_void};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use core_foundation::{
    array::CFArray,
    base::{CFAllocatorRef, CFType, CFTypeRef, TCFType},
    boolean::CFBoolean,
    dictionary::CFDictionary,
    number::CFNumber,
    string::{CFString, CFStringRef},
};

/// Stable structured diagnostic/error code emitted when macOS Secure Event
/// Input is active during keyboard dispatch.
pub const SECURE_EVENT_INPUT_ACTIVE_CODE: &str = "secure_event_input_active";

/// Stable structured error code emitted when a caller requests an Input
/// Monitoring-gated transport (such as `IOHIDPostEvent`) without the TCC grant.
pub const INPUT_MONITORING_MISSING_CODE: &str = "input_monitoring_missing";

const K_IO_MAIN_PORT_DEFAULT: u32 = 0;
const K_IO_REGISTRY_ITERATE_RECURSIVELY: u32 = 0x0000_0001;
const K_IO_REGISTRY_ITERATE_PARENTS: u32 = 0x0000_0002;

/// Short TTL for `CGPreflightListenEventAccess()` (which performs an XPC round
/// trip to `tccd` taking ~15-20 ms per uncached call).
const INPUT_MONITORING_CACHE_TTL: Duration = Duration::from_millis(250);

/// Short TTL for the IOKit `IOConsoleUsers` owning-PID lookup. Note that
/// `IsSecureEventInputEnabled()` itself is always queried live so transitions
/// into/out of Secure Event Input are observed immediately with zero lag.
const SECURE_INPUT_PID_CACHE_TTL: Duration = Duration::from_millis(50);

#[derive(Default)]
struct DiagnosticsCache {
    input_monitoring: Option<(Instant, bool)>,
    console_secure_input_pid: Option<(Instant, Option<u32>)>,
    last_secure_enabled: bool,
}

fn diagnostics_cache() -> &'static Mutex<DiagnosticsCache> {
    static CACHE: OnceLock<Mutex<DiagnosticsCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(DiagnosticsCache::default()))
}

/// Clear all cached diagnostic probes (for example immediately after an
/// explicit user permission prompt or in tests).
pub fn invalidate_diagnostics_cache() {
    let mut cache = diagnostics_cache().lock().unwrap_or_else(|e| e.into_inner());
    cache.input_monitoring = None;
    cache.console_secure_input_pid = None;
    cache.last_secure_enabled = false;
}

#[link(name = "Carbon", kind = "framework")]
extern "C" {
    /// Carbon `Boolean` (`unsigned char`) — non-zero when any process holds
    /// macOS Secure Event Input (password fields, Terminal Secure Keyboard
    /// Entry, lock screen, etc.).
    fn IsSecureEventInputEnabled() -> u8;
}

#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {
    fn CGPreflightListenEventAccess() -> bool;
    fn CGRequestListenEventAccess() -> bool;
}

#[link(name = "IOKit", kind = "framework")]
extern "C" {
    fn IOServiceMatching(name: *const c_char) -> *mut c_void;
    fn IOServiceGetMatchingService(main_port: u32, matching: *mut c_void) -> u32;
    fn IORegistryGetRootEntry(main_port: u32) -> u32;
    fn IORegistryEntryCreateCFProperty(
        entry: u32,
        key: CFStringRef,
        allocator: CFAllocatorRef,
        options: u32,
    ) -> CFTypeRef;
    fn IORegistryEntrySearchCFProperty(
        entry: u32,
        plane: *const c_char,
        key: CFStringRef,
        allocator: CFAllocatorRef,
        options: u32,
    ) -> CFTypeRef;
    fn IOObjectRelease(object: u32) -> i32;
}

/// Snapshot of macOS Secure Event Input state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SecureInputState {
    pub enabled: bool,
    pub owning_pid: Option<u32>,
}

/// Combined input-injection diagnostic snapshot surfaced across permissions,
/// health_report, doctor, and pre-keystroke checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct InputDiagnostics {
    pub input_monitoring: bool,
    pub secure_event_input_enabled: bool,
    pub secure_event_input_pid: Option<u32>,
}

/// Structured error returned by fail-closed keyboard paths when Secure Event
/// Input blocks synthetic keystroke delivery.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{}", format_secure_input_message(self.owning_pid))]
pub struct SecureInputActiveError {
    pub owning_pid: Option<u32>,
}

impl SecureInputActiveError {
    pub fn code(&self) -> &'static str {
        SECURE_EVENT_INPUT_ACTIVE_CODE
    }
}

/// Human-readable description of an active Secure Event Input state.
pub fn format_secure_input_message(owning_pid: Option<u32>) -> String {
    match owning_pid {
        Some(pid) => format!(
            "Secure Event Input is active (owning pid {pid}); macOS may block synthetic keyboard events."
        ),
        None => {
            "Secure Event Input is active; macOS may block synthetic keyboard events.".to_owned()
        }
    }
}

/// Uncached live Input Monitoring TCC grant status (`CGPreflightListenEventAccess()`).
pub fn input_monitoring_granted_uncached() -> bool {
    unsafe { CGPreflightListenEventAccess() }
}

/// Live Input Monitoring TCC grant status (`CGPreflightListenEventAccess()`)
/// with a short bounded TTL cache (`250 ms`) to avoid paying a ~15-20 ms
/// `tccd` XPC round trip on every input/diagnostic hot-path call.
pub fn input_monitoring_granted() -> bool {
    let now = Instant::now();
    {
        let cache = diagnostics_cache().lock().unwrap_or_else(|e| e.into_inner());
        if let Some((at, granted)) = cache.input_monitoring {
            if now.saturating_duration_since(at) < INPUT_MONITORING_CACHE_TTL {
                return granted;
            }
        }
    }
    let granted = input_monitoring_granted_uncached();
    let mut cache = diagnostics_cache().lock().unwrap_or_else(|e| e.into_inner());
    cache.input_monitoring = Some((Instant::now(), granted));
    granted
}

/// Request Input Monitoring TCC access (`CGRequestListenEventAccess()`).
///
/// Only call from explicit user-facing permission grant flows — never from
/// read-only status checks or background tools.
pub fn request_input_monitoring() -> bool {
    invalidate_diagnostics_cache();
    unsafe { CGRequestListenEventAccess() }
}

/// Live `IsSecureEventInputEnabled()` query from HIToolbox/Carbon.
pub fn is_secure_event_input_enabled() -> bool {
    unsafe { IsSecureEventInputEnabled() != 0 }
}

/// Query the active console session's `CGSSessionSecureInputPID` directly from
/// IOKit (`IOHIDSystem` / `IOConsoleUsers`) with a short bounded TTL (`50 ms`),
/// without gating on `IsSecureEventInputEnabled()`.
///
/// Useful for diagnostics and latency benchmarking; callers deciding whether
/// Secure Event Input is active should use [`secure_input_state`].
pub fn console_secure_input_pid() -> Option<u32> {
    let now = Instant::now();
    {
        let cache = diagnostics_cache().lock().unwrap_or_else(|e| e.into_inner());
        if let Some((at, pid)) = cache.console_secure_input_pid {
            if now.saturating_duration_since(at) < SECURE_INPUT_PID_CACHE_TTL {
                return pid;
            }
        }
    }
    let pid = query_console_users_secure_input_pid();
    let mut cache = diagnostics_cache().lock().unwrap_or_else(|e| e.into_inner());
    cache.console_secure_input_pid = Some((Instant::now(), pid));
    pid
}

/// Query the PID currently holding Secure Event Input from the IOKit registry
/// (`IOHIDSystem` -> parent `IOConsoleUsers` -> `kCGSSessionSecureInputPID` /
/// `CGSSessionSecureInputPID`).
///
/// Returns `None` when Secure Event Input is not active or no owning PID is
/// exposed by WindowServer.
pub fn secure_event_input_pid() -> Option<u32> {
    if !is_secure_event_input_enabled() {
        return None;
    }
    console_secure_input_pid()
}

/// Query both `IsSecureEventInputEnabled()` and (when active) the owning PID.
pub fn secure_input_state() -> SecureInputState {
    let enabled = is_secure_event_input_enabled();
    let transitioned_active = {
        let mut cache = diagnostics_cache().lock().unwrap_or_else(|e| e.into_inner());
        let became_active = enabled && !cache.last_secure_enabled;
        if became_active {
            cache.console_secure_input_pid = None;
        }
        cache.last_secure_enabled = enabled;
        became_active
    };
    let owning_pid = if enabled {
        let _ = transitioned_active;
        console_secure_input_pid()
    } else {
        None
    };
    SecureInputState {
        enabled,
        owning_pid,
    }
}

/// Read the complete input diagnostic snapshot (`input_monitoring`,
/// `secure_event_input_enabled`, and `secure_event_input_pid`).
pub fn current_input_diagnostics() -> InputDiagnostics {
    let secure = secure_input_state();
    InputDiagnostics {
        input_monitoring: input_monitoring_granted(),
        secure_event_input_enabled: secure.enabled,
        secure_event_input_pid: secure.owning_pid,
    }
}

/// Query `IOConsoleUsers` directly from IOKit (without gating on
/// `IsSecureEventInputEnabled`) and extract the active console session's
/// Secure Input PID if present and non-zero.
pub(crate) fn query_console_users_secure_input_pid() -> Option<u32> {
    let console_users_ref = copy_console_users_property()?;
    // SAFETY: `copy_console_users_property` returns an owned `+1` CFTypeRef.
    let cf_value = unsafe { CFType::wrap_under_create_rule(console_users_ref) };
    let array = cf_value.downcast::<CFArray>()?;
    extract_secure_input_pid_from_console_users(&array)
}

struct CachedCfKeys {
    io_console_users: CFString,
    on_console: CFString,
    k_secure_input_pid: CFString,
    secure_input_pid: CFString,
}

impl CachedCfKeys {
    fn new() -> Self {
        Self {
            io_console_users: CFString::new("IOConsoleUsers"),
            on_console: CFString::new("kCGSSessionOnConsoleKey"),
            k_secure_input_pid: CFString::new("kCGSSessionSecureInputPID"),
            secure_input_pid: CFString::new("CGSSessionSecureInputPID"),
        }
    }
}

thread_local! {
    static DIAGNOSTIC_CF_KEYS: RefCell<Option<CachedCfKeys>> = const { RefCell::new(None) };
}

fn with_cached_keys<R>(f: impl FnOnce(&CachedCfKeys) -> R) -> R {
    DIAGNOSTIC_CF_KEYS.with(|slot| {
        let mut guard = slot.borrow_mut();
        let keys = guard.get_or_insert_with(CachedCfKeys::new);
        f(keys)
    })
}

fn copy_console_users_property() -> Option<CFTypeRef> {
    with_cached_keys(|keys| {
        let key_ref = keys.io_console_users.as_concrete_TypeRef();
        unsafe {
            // Fast path: IOConsoleUsers lives directly on the IORegistry root
            // entry, avoiding an IOServiceMatching lookup and parent walk.
            let root = IORegistryGetRootEntry(K_IO_MAIN_PORT_DEFAULT);
            if root != 0 {
                let prop = IORegistryEntryCreateCFProperty(root, key_ref, std::ptr::null(), 0);
                let _ = IOObjectRelease(root);
                if !prop.is_null() {
                    return Some(prop);
                }
            }

            // Fallback: query through IOHIDSystem searching parents up IOService.
            let matching = IOServiceMatching(b"IOHIDSystem\0".as_ptr().cast());
            if !matching.is_null() {
                // IOServiceGetMatchingService consumes one reference to `matching`.
                let hid_service = IOServiceGetMatchingService(K_IO_MAIN_PORT_DEFAULT, matching);
                if hid_service != 0 {
                    let prop = IORegistryEntrySearchCFProperty(
                        hid_service,
                        b"IOService\0".as_ptr().cast(),
                        key_ref,
                        std::ptr::null(),
                        K_IO_REGISTRY_ITERATE_RECURSIVELY | K_IO_REGISTRY_ITERATE_PARENTS,
                    );
                    let _ = IOObjectRelease(hid_service);
                    if !prop.is_null() {
                        return Some(prop);
                    }
                }
            }
            None
        }
    })
}

fn extract_secure_input_pid_from_console_users(users: &CFArray) -> Option<u32> {
    with_cached_keys(|keys| {
        let mut fallback_pid = None;
        for raw_ptr in users.iter() {
            let entry = unsafe { CFType::wrap_under_get_rule(*raw_ptr) };
            let Some(dict) = entry.downcast::<CFDictionary>() else {
                continue;
            };
            let pid = read_positive_pid(&dict, &keys.k_secure_input_pid)
                .or_else(|| read_positive_pid(&dict, &keys.secure_input_pid));
            let Some(pid) = pid else {
                continue;
            };
            let is_on_console = dict
                .find(keys.on_console.as_CFTypeRef())
                .map(|ptr| unsafe { CFType::wrap_under_get_rule(*ptr) })
                .and_then(|value| value.downcast::<CFBoolean>())
                .map(bool::from)
                .unwrap_or(false);
            if is_on_console {
                return Some(pid);
            }
            fallback_pid.get_or_insert(pid);
        }
        fallback_pid
    })
}

fn read_positive_pid(dict: &CFDictionary, key: &CFString) -> Option<u32> {
    let raw_ptr = dict.find(key.as_CFTypeRef())?;
    let raw = unsafe { CFType::wrap_under_get_rule(*raw_ptr) }.downcast::<CFNumber>()?;
    let value = raw.to_i64()?;
    u32::try_from(value).ok().filter(|&pid| pid > 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_session_dict(on_console: bool, pid_key: Option<(&str, i64)>) -> CFType {
        let mut pairs: Vec<(CFString, CFType)> = vec![(
            CFString::new("kCGSSessionOnConsoleKey"),
            CFBoolean::from(on_console).as_CFType(),
        )];
        if let Some((key, pid)) = pid_key {
            pairs.push((CFString::new(key), CFNumber::from(pid).as_CFType()));
        }
        CFDictionary::from_CFType_pairs(&pairs).as_CFType()
    }

    fn to_untyped_array(items: &[CFType]) -> CFArray {
        let typed = CFArray::from_CFTypes(items);
        typed.as_CFType().downcast::<CFArray>().expect("CFArray")
    }

    #[test]
    fn extracts_k_prefixed_and_unprefixed_secure_input_pid_preferring_console_session() {
        let background = make_session_dict(false, Some(("CGSSessionSecureInputPID", 1111)));
        let console = make_session_dict(true, Some(("kCGSSessionSecureInputPID", 2222)));
        let users = to_untyped_array(&[background, console]);
        assert_eq!(extract_secure_input_pid_from_console_users(&users), Some(2222));

        let unprefixed = to_untyped_array(&[make_session_dict(
            true,
            Some(("CGSSessionSecureInputPID", 3333)),
        )]);
        assert_eq!(
            extract_secure_input_pid_from_console_users(&unprefixed),
            Some(3333)
        );
    }

    #[test]
    fn ignores_zero_and_missing_secure_input_pids() {
        let zero = make_session_dict(true, Some(("kCGSSessionSecureInputPID", 0)));
        let missing = make_session_dict(true, None);
        let users = to_untyped_array(&[zero, missing]);
        assert_eq!(extract_secure_input_pid_from_console_users(&users), None);
    }

    #[test]
    fn falls_back_to_non_console_session_when_only_entry_has_pid() {
        let non_console = make_session_dict(false, Some(("kCGSSessionSecureInputPID", 4444)));
        let users = to_untyped_array(&[non_console]);
        assert_eq!(extract_secure_input_pid_from_console_users(&users), Some(4444));
    }

    #[test]
    fn input_diagnostics_json_schema_has_expected_fields() {
        let diag = InputDiagnostics {
            input_monitoring: true,
            secure_event_input_enabled: true,
            secure_event_input_pid: Some(4242),
        };
        let json = serde_json::to_value(diag).expect("serialize diagnostics");
        assert_eq!(json["input_monitoring"], true);
        assert_eq!(json["secure_event_input_enabled"], true);
        assert_eq!(json["secure_event_input_pid"], 4242);
    }

    #[test]
    fn live_probe_executes_cleanly_without_panicking() {
        invalidate_diagnostics_cache();
        let first = current_input_diagnostics();
        let second = current_input_diagnostics();
        assert_eq!(first.input_monitoring, second.input_monitoring);
        if !first.secure_event_input_enabled {
            assert_eq!(
                first.secure_event_input_pid, None,
                "owning PID must be None when Secure Event Input is inactive"
            );
        }
    }
}
