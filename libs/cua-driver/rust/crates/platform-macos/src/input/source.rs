//! Centralized synthetic `CGEventSource` construction and agent-origin tagging.
//!
//! Every synthetic `CGEvent` created by the macOS input layer should either:
//! 1. Originate from an event source returned by [`agent_event_source`] (which
//!    zeros macOS's default 250 ms local-events suppression interval and stamps
//!    [`AGENT_EVENT_SOURCE_USER_DATA`] onto the source), or
//! 2. Carry [`AGENT_EVENT_SOURCE_USER_DATA`] directly via [`stamp_agent_event`]
//!    when a null/default source is required to preserve `CombinedSessionState`
//!    semantics (for example, bare modifier transitions or global pixel scroll).
//!
//! Downstream event taps inspect `EventField::EVENT_SOURCE_USER_DATA` against
//! [`AGENT_EVENT_SOURCE_USER_DATA`] to separate agent-synthesized events from
//! physical human input without heuristics.

use std::cell::RefCell;

use core_graphics::{
    event::{CGEvent, EventField},
    event_source::{CGEventSource, CGEventSourceStateID},
};
use foreign_types::ForeignType;

/// Magic `kCGEventSourceUserData` tag (`"CUA_AGNT"` in ASCII big-endian)
/// stamped onto every synthetic `CGEventSource` and `CGEvent` created by the
/// driver.
///
/// Frozen cross-module contract: event-tap watchers filter agent traffic by
/// comparing `EventField::EVENT_SOURCE_USER_DATA` against this value.
pub const AGENT_EVENT_SOURCE_USER_DATA: i64 = 0x4355_415F_4147_4E54;

/// Local-events suppression interval configured on every agent `CGEventSource`.
///
/// macOS defaults newly created `CGEventSource` instances to a 0.25 s (250 ms)
/// suppression window during which physical mouse/keyboard events are dropped
/// or delayed after synthetic injection. Zeroing this interval eliminates that
/// artificial lag and keeps physical input responsive immediately.
pub const AGENT_LOCAL_EVENTS_SUPPRESSION_INTERVAL_SECS: f64 = 0.0;

#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {
    fn CGEventSourceSetLocalEventsSuppressionInterval(
        source: core_graphics::sys::CGEventSourceRef,
        seconds: f64,
    );
    fn CGEventSourceGetLocalEventsSuppressionInterval(
        source: core_graphics::sys::CGEventSourceRef,
    ) -> f64;
    fn CGEventSourceSetUserData(
        source: core_graphics::sys::CGEventSourceRef,
        user_data: i64,
    );
    fn CGEventSourceGetUserData(source: core_graphics::sys::CGEventSourceRef) -> i64;
}

/// Apply the driver's standard suppression interval (`0.0`) and user-data tag
/// ([`AGENT_EVENT_SOURCE_USER_DATA`]) to an existing `CGEventSource`.
pub fn configure_agent_event_source(source: &CGEventSource) {
    let ptr = source.as_ptr();
    unsafe {
        CGEventSourceSetLocalEventsSuppressionInterval(
            ptr,
            AGENT_LOCAL_EVENTS_SUPPRESSION_INTERVAL_SECS,
        );
        CGEventSourceSetUserData(ptr, AGENT_EVENT_SOURCE_USER_DATA);
    }
}

/// Create a fresh `CGEventSource` for `state` configured with `0.0` local-events
/// suppression interval and [`AGENT_EVENT_SOURCE_USER_DATA`].
pub fn new_agent_event_source_with_state(
    state: CGEventSourceStateID,
) -> anyhow::Result<CGEventSource> {
    let source = CGEventSource::new(state)
        .map_err(|_| anyhow::anyhow!("CGEventSource::new({state:?}) failed"))?;
    configure_agent_event_source(&source);
    Ok(source)
}

/// Create a fresh `HIDSystemState` `CGEventSource` configured with `0.0`
/// local-events suppression interval and [`AGENT_EVENT_SOURCE_USER_DATA`].
pub fn new_agent_event_source() -> anyhow::Result<CGEventSource> {
    new_agent_event_source_with_state(CGEventSourceStateID::HIDSystemState)
}

thread_local! {
    static THREAD_AGENT_SOURCE: RefCell<Option<CGEventSource>> = const { RefCell::new(None) };
}

/// Return a configured `HIDSystemState` `CGEventSource` for synthetic agent
/// input on the calling thread.
///
/// Reuses a thread-local `CGEventSource` pre-configured with a `0.0`
/// local-events suppression interval and [`AGENT_EVENT_SOURCE_USER_DATA`],
/// avoiding per-call CoreGraphics allocation and setter FFI overhead while
/// remaining thread-safe (`CGEventSource` handles stay confined to the owning
/// thread).
pub fn agent_event_source() -> anyhow::Result<CGEventSource> {
    cached_agent_event_source()
}

/// Return a thread-local cached `HIDSystemState` `CGEventSource` configured
/// with `0.0` suppression interval and [`AGENT_EVENT_SOURCE_USER_DATA`].
///
/// `CGEventSource` is a CoreFoundation reference-counted handle; cloning it
/// retains the existing handle on the calling thread without allocating a new
/// source on every event.
pub fn cached_agent_event_source() -> anyhow::Result<CGEventSource> {
    THREAD_AGENT_SOURCE.with(|slot| {
        if let Some(existing) = slot.borrow().as_ref() {
            return Ok(existing.clone());
        }
        let fresh = new_agent_event_source()?;
        *slot.borrow_mut() = Some(fresh.clone());
        Ok(fresh)
    })
}

/// Read the configured local-events suppression interval (in seconds) of a
/// `CGEventSource`.
pub fn suppression_interval(source: &CGEventSource) -> f64 {
    unsafe { CGEventSourceGetLocalEventsSuppressionInterval(source.as_ptr()) }
}

/// Read the `kCGEventSourceUserData` tag stored on a `CGEventSource`.
pub fn source_user_data(source: &CGEventSource) -> i64 {
    unsafe { CGEventSourceGetUserData(source.as_ptr()) }
}

/// Stamp [`AGENT_EVENT_SOURCE_USER_DATA`] directly onto a `CGEvent`.
///
/// Used on bare/null-source events (such as `CGEventCreateKeyboardEvent(NULL, ...)`
/// or `CGEventCreateScrollWheelEvent2(NULL, ...)`) that intentionally keep the
/// default `CombinedSessionState` source while still identifying themselves as
/// agent-synthesized traffic.
pub fn stamp_agent_event(event: &CGEvent) {
    event.set_integer_value_field(
        EventField::EVENT_SOURCE_USER_DATA,
        AGENT_EVENT_SOURCE_USER_DATA,
    );
}

/// Read `EventField::EVENT_SOURCE_USER_DATA` from a `CGEvent`.
pub fn event_source_user_data(event: &CGEvent) -> i64 {
    event.get_integer_value_field(EventField::EVENT_SOURCE_USER_DATA)
}

/// Return `true` when `event` carries [`AGENT_EVENT_SOURCE_USER_DATA`].
pub fn is_agent_event(event: &CGEvent) -> bool {
    event_source_user_data(event) == AGENT_EVENT_SOURCE_USER_DATA
}

#[cfg(test)]
mod tests {
    use super::*;
    use core_graphics::{
        event::{CGEventType, CGMouseButton, ScrollEventUnit},
        geometry::CGPoint,
    };

    #[test]
    fn magic_user_data_constant_matches_ascii_cua_agnt() {
        assert_eq!(
            AGENT_EVENT_SOURCE_USER_DATA,
            i64::from_be_bytes(*b"CUA_AGNT")
        );
        assert_eq!(AGENT_EVENT_SOURCE_USER_DATA, 0x4355_415F_4147_4E54);
    }

    #[test]
    fn agent_event_source_zeros_suppression_interval_and_stamps_user_data() {
        let default_source =
            CGEventSource::new(CGEventSourceStateID::HIDSystemState).expect("default source");
        assert!(
            suppression_interval(&default_source) > 0.0,
            "macOS default suppression interval should be non-zero (typically 0.25s)"
        );
        assert_eq!(source_user_data(&default_source), 0);

        let source = agent_event_source().expect("agent event source");
        assert_eq!(suppression_interval(&source), 0.0);
        assert_eq!(source_user_data(&source), AGENT_EVENT_SOURCE_USER_DATA);
    }

    #[test]
    fn events_from_agent_source_carry_user_data_tag() {
        let source = agent_event_source().expect("agent event source");

        let mouse = CGEvent::new_mouse_event(
            source.clone(),
            CGEventType::MouseMoved,
            CGPoint::new(10.0, 20.0),
            CGMouseButton::Left,
        )
        .expect("mouse event");
        assert!(is_agent_event(&mouse));
        assert_eq!(event_source_user_data(&mouse), AGENT_EVENT_SOURCE_USER_DATA);

        let key = CGEvent::new_keyboard_event(source.clone(), 0, true).expect("keyboard event");
        assert!(is_agent_event(&key));

        let scroll = CGEvent::new_scroll_event(source, ScrollEventUnit::LINE, 2, 1, 0, 0)
            .expect("scroll event");
        assert!(is_agent_event(&scroll));
    }

    #[test]
    fn stamp_agent_event_tags_bare_events() {
        let raw_source =
            CGEventSource::new(CGEventSourceStateID::CombinedSessionState).expect("raw source");
        let event = CGEvent::new_keyboard_event(raw_source, 0, true).expect("raw key event");
        assert!(!is_agent_event(&event));

        stamp_agent_event(&event);
        assert!(is_agent_event(&event));
        assert_eq!(event_source_user_data(&event), AGENT_EVENT_SOURCE_USER_DATA);
    }

    #[test]
    fn cached_agent_event_source_preserves_zero_suppression_and_tag() {
        let first = cached_agent_event_source().expect("first cached source");
        let second = cached_agent_event_source().expect("second cached source");
        assert_eq!(suppression_interval(&first), 0.0);
        assert_eq!(suppression_interval(&second), 0.0);
        assert_eq!(source_user_data(&first), AGENT_EVENT_SOURCE_USER_DATA);
        assert_eq!(source_user_data(&second), AGENT_EVENT_SOURCE_USER_DATA);
    }
}
