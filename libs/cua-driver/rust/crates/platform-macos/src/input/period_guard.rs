//! Reversible RAII guard for macOS `NSAutomaticPeriodSubstitutionEnabled`.
//!
//! When synthetic keyboard events type consecutive spaces (`"  "`) into Cocoa
//! text views (`NSTextView`, `NSTextField`, Notes, Mail, etc.), macOS can
//! silently rewrite `"  "` into `". "` if `NSAutomaticPeriodSubstitutionEnabled`
//! is enabled (or unset, which defaults to enabled on modern macOS).
//!
//! [`PeriodSubstitutionGuard`] disables `NSAutomaticPeriodSubstitutionEnabled`
//! only for the duration of a synthetic burst that actually contains consecutive
//! spaces, and restores the exact original preference state (including deleting
//! the key if it was originally absent) on `Drop`. Reference counting ensures
//! concurrent or nested guards never clobber the true original setting.

use std::sync::{Arc, Mutex, OnceLock};

use core_foundation::{
    base::{CFType, CFTypeRef, TCFType},
    boolean::CFBoolean,
    number::CFNumber,
    string::{CFString, CFStringRef},
};

/// macOS `NSGlobalDomain` preference controlling double-space-to-period
/// substitution in AppKit text views.
pub const AUTOMATIC_PERIOD_SUBSTITUTION_KEY: &str = "NSAutomaticPeriodSubstitutionEnabled";

/// Return `true` when `text` contains two or more consecutive ASCII spaces that
/// could trigger macOS automatic period substitution.
pub fn needs_period_substitution_guard(text: &str) -> bool {
    text.contains("  ")
}

/// Exact observed state of a boolean user default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreferenceValue {
    /// Key was not set in the preference domain.
    Absent,
    /// Key was explicitly set to a boolean value.
    Bool(bool),
}

/// Abstract preference backend so unit tests can verify every restoration and
/// concurrency invariant deterministically without mutating the host's
/// `NSGlobalDomain`.
pub(crate) trait PreferenceStore: Send + Sync {
    fn read(&self) -> PreferenceValue;
    fn write(&self, value: PreferenceValue);
}

#[link(name = "CoreFoundation", kind = "framework")]
extern "C" {
    static kCFPreferencesAnyApplication: CFStringRef;
    static kCFPreferencesCurrentUser: CFStringRef;
    static kCFPreferencesAnyHost: CFStringRef;

    fn CFPreferencesCopyValue(
        key: CFStringRef,
        application_id: CFStringRef,
        user_name: CFStringRef,
        host_name: CFStringRef,
    ) -> CFTypeRef;

    fn CFPreferencesSetValue(
        key: CFStringRef,
        value: CFTypeRef,
        application_id: CFStringRef,
        user_name: CFStringRef,
        host_name: CFStringRef,
    );

    fn CFPreferencesSynchronize(
        application_id: CFStringRef,
        user_name: CFStringRef,
        host_name: CFStringRef,
    ) -> u8;
}

/// `CFPreferences` store targeting either `NSGlobalDomain`
/// (`kCFPreferencesAnyApplication`) or an explicit bundle/suite domain.
#[derive(Debug, Clone)]
pub(crate) struct CfPreferencesStore {
    domain: Option<String>,
    key: String,
}

impl CfPreferencesStore {
    pub(crate) fn global_domain() -> Self {
        Self {
            domain: None,
            key: AUTOMATIC_PERIOD_SUBSTITUTION_KEY.to_owned(),
        }
    }

    #[cfg(test)]
    pub(crate) fn named_domain(domain: impl Into<String>) -> Self {
        Self {
            domain: Some(domain.into()),
            key: AUTOMATIC_PERIOD_SUBSTITUTION_KEY.to_owned(),
        }
    }

    fn with_domain_ref<R>(&self, f: impl FnOnce(CFStringRef, CFStringRef) -> R) -> R {
        let key_cf = CFString::new(&self.key);
        match self.domain.as_deref() {
            Some(domain) => {
                let domain_cf = CFString::new(domain);
                f(key_cf.as_concrete_TypeRef(), domain_cf.as_concrete_TypeRef())
            }
            None => unsafe { f(key_cf.as_concrete_TypeRef(), kCFPreferencesAnyApplication) },
        }
    }
}

impl PreferenceStore for CfPreferencesStore {
    fn read(&self) -> PreferenceValue {
        self.with_domain_ref(|key_ref, app_ref| unsafe {
            let raw = CFPreferencesCopyValue(
                key_ref,
                app_ref,
                kCFPreferencesCurrentUser,
                kCFPreferencesAnyHost,
            );
            if raw.is_null() {
                return PreferenceValue::Absent;
            }
            let value = CFType::wrap_under_create_rule(raw);
            if let Some(boolean) = value.downcast::<CFBoolean>() {
                PreferenceValue::Bool(bool::from(boolean))
            } else if let Some(number) = value.downcast::<CFNumber>() {
                PreferenceValue::Bool(number.to_i64().unwrap_or(0) != 0)
            } else {
                PreferenceValue::Absent
            }
        })
    }

    fn write(&self, value: PreferenceValue) {
        self.with_domain_ref(|key_ref, app_ref| unsafe {
            match value {
                PreferenceValue::Absent => {
                    CFPreferencesSetValue(
                        key_ref,
                        std::ptr::null(),
                        app_ref,
                        kCFPreferencesCurrentUser,
                        kCFPreferencesAnyHost,
                    );
                }
                PreferenceValue::Bool(enabled) => {
                    let cf_bool = CFBoolean::from(enabled);
                    CFPreferencesSetValue(
                        key_ref,
                        cf_bool.as_CFTypeRef(),
                        app_ref,
                        kCFPreferencesCurrentUser,
                        kCFPreferencesAnyHost,
                    );
                }
            }
            let _ = CFPreferencesSynchronize(
                app_ref,
                kCFPreferencesCurrentUser,
                kCFPreferencesAnyHost,
            );
        });
    }
}

#[derive(Default)]
struct GuardState {
    active_count: usize,
    saved_original: Option<PreferenceValue>,
    mutated: bool,
}

pub(crate) struct GuardCoordinator<S: PreferenceStore> {
    store: S,
    state: Mutex<GuardState>,
}

impl<S: PreferenceStore> GuardCoordinator<S> {
    pub(crate) fn new(store: S) -> Self {
        Self {
            store,
            state: Mutex::new(GuardState::default()),
        }
    }

    pub(crate) fn acquire(self: &Arc<Self>) -> ScopedPeriodGuard<S> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.active_count == 0 {
            let original = self.store.read();
            let needs_disable = original != PreferenceValue::Bool(false);
            if needs_disable {
                self.store.write(PreferenceValue::Bool(false));
            }
            state.saved_original = Some(original);
            state.mutated = needs_disable;
        }
        state.active_count += 1;
        ScopedPeriodGuard {
            coordinator: Some(Arc::clone(self)),
        }
    }

    fn release(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.active_count == 0 {
            return;
        }
        state.active_count -= 1;
        if state.active_count == 0 {
            let mutated = state.mutated;
            let saved = state.saved_original.take();
            state.mutated = false;
            if mutated {
                if let Some(original) = saved {
                    self.store.write(original);
                }
            }
        }
    }
}

/// RAII handle tied to a [`GuardCoordinator`]. Restores the original
/// preference value when the final active guard drops.
pub(crate) struct ScopedPeriodGuard<S: PreferenceStore> {
    coordinator: Option<Arc<GuardCoordinator<S>>>,
}

impl<S: PreferenceStore> ScopedPeriodGuard<S> {
    pub(crate) fn noop() -> Self {
        Self { coordinator: None }
    }

    pub(crate) fn is_active(&self) -> bool {
        self.coordinator.is_some()
    }
}

impl<S: PreferenceStore> Drop for ScopedPeriodGuard<S> {
    fn drop(&mut self) {
        if let Some(coordinator) = self.coordinator.take() {
            coordinator.release();
        }
    }
}

fn global_coordinator() -> &'static Arc<GuardCoordinator<CfPreferencesStore>> {
    static COORDINATOR: OnceLock<Arc<GuardCoordinator<CfPreferencesStore>>> = OnceLock::new();
    COORDINATOR.get_or_init(|| Arc::new(GuardCoordinator::new(CfPreferencesStore::global_domain())))
}

/// Reversible RAII guard that temporarily disables
/// `NSAutomaticPeriodSubstitutionEnabled` in `NSGlobalDomain` during synthetic
/// text bursts containing consecutive spaces.
pub struct PeriodSubstitutionGuard {
    inner: ScopedPeriodGuard<CfPreferencesStore>,
}

impl PeriodSubstitutionGuard {
    /// Acquire the guard only if `text` contains consecutive spaces (`"  "`).
    ///
    /// For normal text without consecutive spaces this returns a zero-cost
    /// no-op guard without touching `CFPreferences`.
    pub fn for_text(text: &str) -> Self {
        if needs_period_substitution_guard(text) {
            Self::acquire()
        } else {
            Self {
                inner: ScopedPeriodGuard::noop(),
            }
        }
    }

    /// Unconditionally acquire the `NSAutomaticPeriodSubstitutionEnabled` guard
    /// until the returned value is dropped.
    pub fn acquire() -> Self {
        Self {
            inner: global_coordinator().acquire(),
        }
    }

    /// True when this guard actively suppresses automatic period substitution.
    pub fn is_active(&self) -> bool {
        self.inner.is_active()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct MockStore {
        value: Mutex<PreferenceValue>,
        writes: AtomicUsize,
    }

    impl MockStore {
        fn new(initial: PreferenceValue) -> Self {
            Self {
                value: Mutex::new(initial),
                writes: AtomicUsize::new(0),
            }
        }

        fn current(&self) -> PreferenceValue {
            *self.value.lock().unwrap()
        }

        fn write_count(&self) -> usize {
            self.writes.load(Ordering::SeqCst)
        }
    }

    impl PreferenceStore for MockStore {
        fn read(&self) -> PreferenceValue {
            self.current()
        }

        fn write(&self, value: PreferenceValue) {
            self.writes.fetch_add(1, Ordering::SeqCst);
            *self.value.lock().unwrap() = value;
        }
    }

    #[test]
    fn detects_consecutive_spaces_accurately() {
        assert!(!needs_period_substitution_guard(""));
        assert!(!needs_period_substitution_guard("hello world"));
        assert!(!needs_period_substitution_guard("a b c"));
        assert!(needs_period_substitution_guard("hello  world"));
        assert!(needs_period_substitution_guard("  "));
        assert!(needs_period_substitution_guard("indent   code"));
    }

    #[test]
    fn for_text_is_noop_without_consecutive_spaces() {
        let guard = PeriodSubstitutionGuard::for_text("hello world");
        assert!(!guard.is_active());
    }

    #[test]
    fn restores_explicit_true_preference_on_drop() {
        let coordinator = Arc::new(GuardCoordinator::new(MockStore::new(PreferenceValue::Bool(
            true,
        ))));
        {
            let guard = coordinator.acquire();
            assert!(guard.is_active());
            assert_eq!(coordinator.store.current(), PreferenceValue::Bool(false));
        }
        assert_eq!(coordinator.store.current(), PreferenceValue::Bool(true));
        assert_eq!(coordinator.store.write_count(), 2);
    }

    #[test]
    fn restores_absent_preference_on_drop() {
        let coordinator = Arc::new(GuardCoordinator::new(MockStore::new(
            PreferenceValue::Absent,
        )));
        {
            let _guard = coordinator.acquire();
            assert_eq!(coordinator.store.current(), PreferenceValue::Bool(false));
        }
        assert_eq!(coordinator.store.current(), PreferenceValue::Absent);
        assert_eq!(coordinator.store.write_count(), 2);
    }

    #[test]
    fn already_disabled_preference_performs_zero_writes() {
        let coordinator = Arc::new(GuardCoordinator::new(MockStore::new(PreferenceValue::Bool(
            false,
        ))));
        {
            let _guard = coordinator.acquire();
            assert_eq!(coordinator.store.current(), PreferenceValue::Bool(false));
        }
        assert_eq!(coordinator.store.current(), PreferenceValue::Bool(false));
        assert_eq!(coordinator.store.write_count(), 0);
    }

    #[test]
    fn nested_guards_preserve_original_value_until_final_drop() {
        let coordinator = Arc::new(GuardCoordinator::new(MockStore::new(PreferenceValue::Bool(
            true,
        ))));
        let outer = coordinator.acquire();
        assert_eq!(coordinator.store.current(), PreferenceValue::Bool(false));
        {
            let _inner = coordinator.acquire();
            assert_eq!(coordinator.store.current(), PreferenceValue::Bool(false));
        }
        // Still held by `outer`: must remain disabled.
        assert_eq!(coordinator.store.current(), PreferenceValue::Bool(false));
        drop(outer);
        assert_eq!(coordinator.store.current(), PreferenceValue::Bool(true));
        assert_eq!(coordinator.store.write_count(), 2);
    }

    #[test]
    fn restores_preference_when_unwinding_from_panic() {
        let coordinator = Arc::new(GuardCoordinator::new(MockStore::new(PreferenceValue::Bool(
            true,
        ))));
        let coord_clone = Arc::clone(&coordinator);
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _guard = coord_clone.acquire();
            assert_eq!(coord_clone.store.current(), PreferenceValue::Bool(false));
            panic!("simulated failure mid-typing");
        }));
        assert!(outcome.is_err());
        assert_eq!(coordinator.store.current(), PreferenceValue::Bool(true));
    }

    #[test]
    fn cfpreferences_round_trip_restores_ephemeral_test_domain() {
        let domain = format!("com.trycua.driver.test.period-guard.{}", uuid::Uuid::new_v4());
        let store = CfPreferencesStore::named_domain(domain);
        // Ensure clean initial Absent state.
        store.write(PreferenceValue::Absent);
        assert_eq!(store.read(), PreferenceValue::Absent);

        let coordinator = Arc::new(GuardCoordinator::new(store));
        {
            let _guard = coordinator.acquire();
            assert_eq!(coordinator.store.read(), PreferenceValue::Bool(false));
        }
        assert_eq!(coordinator.store.read(), PreferenceValue::Absent);

        // Now test explicit true -> false -> true round-trip, then clean up.
        coordinator.store.write(PreferenceValue::Bool(true));
        assert_eq!(coordinator.store.read(), PreferenceValue::Bool(true));
        {
            let _guard = coordinator.acquire();
            assert_eq!(coordinator.store.read(), PreferenceValue::Bool(false));
        }
        assert_eq!(coordinator.store.read(), PreferenceValue::Bool(true));
        coordinator.store.write(PreferenceValue::Absent);
    }
}
