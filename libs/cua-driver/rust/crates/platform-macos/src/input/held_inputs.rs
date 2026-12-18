//! Held synthetic mouse-button and modifier-key tracker with guaranteed
//! source-tagged cleanup (`release_all_held_inputs`).
//!
//! When a double-Escape hardware abort or interrupted drag occurs, any held
//! synthetic mouse buttons (left/right/center) or modifier keys
//! (Shift/Control/Option/Command/Fn) are released immediately by posting
//! source-tagged `CGEvent` up/flags-clear events carrying
//! [`AGENT_EVENT_SOURCE_USER_DATA`] so held inputs never remain stuck and
//! cleanup events never self-preempt the passive event tap.

use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

use core_graphics::{
    event::{CGEvent, CGEventFlags, CGEventTapLocation, CGEventType, CGMouseButton},
    event_source::{CGEventSource, CGEventSourceStateID},
    geometry::CGPoint,
};
use foreign_types::ForeignType;
use serde::{Deserialize, Serialize};

pub use cua_driver_core::preemption::AGENT_EVENT_SOURCE_USER_DATA;

const K_CG_EVENT_SOURCE_USER_DATA: u32 = 42;
const K_CG_EVENT_FLAGS_CHANGED: u32 = 12;

// Standard macOS virtual keycodes (<HIToolbox/Events.h>).
const K_VK_COMMAND: u16 = 55;
const K_VK_SHIFT: u16 = 56;
const K_VK_OPTION: u16 = 58;
const K_VK_CONTROL: u16 = 59;
const K_VK_FUNCTION: u16 = 63;

#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {
    fn CGEventSourceSetLocalEventsSuppressionInterval(
        source: core_graphics::sys::CGEventSourceRef,
        seconds: f64,
    );
    fn CGEventSourceSetUserData(source: core_graphics::sys::CGEventSourceRef, user_data: i64);
    fn CGEventSetIntegerValueField(event: core_graphics::sys::CGEventRef, field: u32, value: i64);
    fn CGEventSetType(event: core_graphics::sys::CGEventRef, event_type: u32);
}

/// Synthetic mouse button tracked while held down.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HeldMouseButton {
    Left,
    Right,
    Center,
}

impl HeldMouseButton {
    fn cg_up_type_and_button(self) -> (CGEventType, CGMouseButton) {
        match self {
            Self::Left => (CGEventType::LeftMouseUp, CGMouseButton::Left),
            Self::Right => (CGEventType::RightMouseUp, CGMouseButton::Right),
            Self::Center => (CGEventType::OtherMouseUp, CGMouseButton::Center),
        }
    }
}

/// Synthetic modifier key tracked while held down.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HeldModifierKey {
    Shift,
    Control,
    Option,
    Command,
    Fn,
}

impl HeldModifierKey {
    /// Standard macOS virtual keycode for this modifier key.
    pub const fn virtual_keycode(self) -> u16 {
        match self {
            Self::Shift => K_VK_SHIFT,
            Self::Control => K_VK_CONTROL,
            Self::Option => K_VK_OPTION,
            Self::Command => K_VK_COMMAND,
            Self::Fn => K_VK_FUNCTION,
        }
    }

    /// Parse a user/tool modifier name (`cmd`, `shift`, `option`/`alt`, `ctrl`, `fn`).
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "shift" => Some(Self::Shift),
            "ctrl" | "control" => Some(Self::Control),
            "opt" | "option" | "alt" => Some(Self::Option),
            "cmd" | "command" | "meta" | "super" => Some(Self::Command),
            "fn" | "function" => Some(Self::Fn),
            _ => None,
        }
    }
}

/// Current snapshot of tracked held synthetic inputs.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct HeldInputsSnapshot {
    pub held_buttons: Vec<HeldMouseButton>,
    pub held_modifiers: Vec<HeldModifierKey>,
}

/// Structured receipt returned by [`release_all_held_inputs`].
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ReleasedInputsReceipt {
    pub released_buttons: Vec<HeldMouseButton>,
    pub released_modifiers: Vec<HeldModifierKey>,
    pub cleared_flags_event_posted: bool,
    pub posted_event_count: usize,
    pub event_source_user_data: i64,
    pub had_held_inputs: bool,
}

/// Abstraction over OS event posting so held-input release sequences can be
/// deterministically verified in unit tests without injecting OS input.
pub trait SyntheticReleasePoster {
    fn post_mouse_up(
        &self,
        button: HeldMouseButton,
        point: Option<(f64, f64)>,
        source_user_data: i64,
    ) -> bool;

    fn post_modifier_up(&self, modifier: HeldModifierKey, source_user_data: i64) -> bool;

    fn post_clear_flags(&self, source_user_data: i64) -> bool;
}

/// Live macOS `CoreGraphics` release poster using `AGENT_EVENT_SOURCE_USER_DATA`.
#[derive(Debug, Default, Clone, Copy)]
pub struct MacOsReleasePoster;

impl MacOsReleasePoster {
    fn create_tagged_source(source_user_data: i64) -> Option<CGEventSource> {
        let source = CGEventSource::new(CGEventSourceStateID::HIDSystemState).ok()?;
        unsafe {
            CGEventSourceSetLocalEventsSuppressionInterval(source.as_ptr(), 0.0);
            CGEventSourceSetUserData(source.as_ptr(), source_user_data);
        }
        Some(source)
    }

    fn stamp_event(event: &CGEvent, source_user_data: i64) {
        unsafe {
            CGEventSetIntegerValueField(
                event.as_ptr(),
                K_CG_EVENT_SOURCE_USER_DATA,
                source_user_data,
            );
        }
    }
}

impl SyntheticReleasePoster for MacOsReleasePoster {
    fn post_mouse_up(
        &self,
        button: HeldMouseButton,
        point: Option<(f64, f64)>,
        source_user_data: i64,
    ) -> bool {
        if cfg!(test) || !crate::session::has_graphic_access() {
            return false;
        }
        let Some(source) = Self::create_tagged_source(source_user_data) else {
            return false;
        };
        let cg_point = match point {
            Some((x, y)) => CGPoint::new(x, y),
            None => CGEvent::new(source.clone())
                .map(|ev| ev.location())
                .unwrap_or_else(|_| CGPoint::new(0.0, 0.0)),
        };
        let (up_type, cg_button) = button.cg_up_type_and_button();
        let Ok(event) = CGEvent::new_mouse_event(source, up_type, cg_point, cg_button) else {
            return false;
        };
        event.set_flags(CGEventFlags::CGEventFlagNull);
        Self::stamp_event(&event, source_user_data);
        event.post(CGEventTapLocation::HID);
        true
    }

    fn post_modifier_up(&self, modifier: HeldModifierKey, source_user_data: i64) -> bool {
        if cfg!(test) || !crate::session::has_graphic_access() {
            return false;
        }
        let Some(source) = Self::create_tagged_source(source_user_data) else {
            return false;
        };
        let Ok(event) = CGEvent::new_keyboard_event(source, modifier.virtual_keycode(), false)
        else {
            return false;
        };
        event.set_flags(CGEventFlags::CGEventFlagNull);
        Self::stamp_event(&event, source_user_data);
        event.post(CGEventTapLocation::HID);
        true
    }

    fn post_clear_flags(&self, source_user_data: i64) -> bool {
        if cfg!(test) || !crate::session::has_graphic_access() {
            return false;
        }
        let Some(source) = Self::create_tagged_source(source_user_data) else {
            return false;
        };
        let Ok(event) = CGEvent::new(source) else {
            return false;
        };
        unsafe {
            CGEventSetType(event.as_ptr(), K_CG_EVENT_FLAGS_CHANGED);
        }
        event.set_flags(CGEventFlags::CGEventFlagNull);
        Self::stamp_event(&event, source_user_data);
        event.post(CGEventTapLocation::HID);
        true
    }
}

#[derive(Debug, Default)]
struct HeldInputsState {
    buttons: BTreeMap<HeldMouseButton, (usize, Option<(f64, f64)>)>,
    modifiers: BTreeMap<HeldModifierKey, usize>,
}

/// Thread-safe tracker for held synthetic mouse buttons and modifier keys.
#[derive(Debug, Default)]
pub struct HeldInputsTracker {
    state: Mutex<HeldInputsState>,
}

impl HeldInputsTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a held synthetic mouse button and optional screen coordinates.
    pub fn mark_mouse_button_down(&self, button: HeldMouseButton, point: Option<(f64, f64)>) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let entry = state.buttons.entry(button).or_insert((0, None));
        entry.0 = entry.0.saturating_add(1);
        if point.is_some() {
            entry.1 = point;
        }
    }

    /// Update the screen coordinate of an already-held synthetic mouse button.
    /// Does not re-insert a button that was already released (e.g. by abort).
    pub fn update_mouse_button_point(&self, button: HeldMouseButton, point: (f64, f64)) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some((_, stored_point)) = state.buttons.get_mut(&button) {
            *stored_point = Some(point);
        }
    }

    /// Clear a tracked synthetic mouse button once released normally.
    pub fn mark_mouse_button_up(&self, button: HeldMouseButton) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some((count, _)) = state.buttons.get_mut(&button) {
            if *count <= 1 {
                state.buttons.remove(&button);
            } else {
                *count -= 1;
            }
        }
    }

    /// Record a held synthetic modifier key.
    pub fn mark_modifier_down(&self, modifier: HeldModifierKey) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let count = state.modifiers.entry(modifier).or_insert(0);
        *count = count.saturating_add(1);
    }

    /// Clear a tracked synthetic modifier key once released normally.
    pub fn mark_modifier_up(&self, modifier: HeldModifierKey) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(count) = state.modifiers.get_mut(&modifier) {
            if *count <= 1 {
                state.modifiers.remove(&modifier);
            } else {
                *count -= 1;
            }
        }
    }

    /// Snapshot currently tracked held buttons and modifiers.
    pub fn snapshot(&self) -> HeldInputsSnapshot {
        let state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        HeldInputsSnapshot {
            held_buttons: state.buttons.keys().copied().collect(),
            held_modifiers: state.modifiers.keys().copied().collect(),
        }
    }

    /// Atomically drain all tracked held inputs and post source-tagged release
    /// events through `poster`.
    pub fn release_all_with<P: SyntheticReleasePoster>(&self, poster: &P) -> ReleasedInputsReceipt {
        let (buttons, modifiers) = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let buttons: Vec<(HeldMouseButton, Option<(f64, f64)>)> =
                std::mem::take(&mut state.buttons)
                    .into_iter()
                    .map(|(btn, (_, pt))| (btn, pt))
                    .collect();
            let modifiers: Vec<HeldModifierKey> =
                std::mem::take(&mut state.modifiers).into_keys().collect();
            (buttons, modifiers)
        };

        let had_held_inputs = !buttons.is_empty() || !modifiers.is_empty();
        let mut released_buttons = Vec::with_capacity(buttons.len());
        let mut released_modifiers = Vec::with_capacity(modifiers.len());
        let mut posted_event_count = 0;

        for (button, point) in buttons {
            if poster.post_mouse_up(button, point, AGENT_EVENT_SOURCE_USER_DATA) {
                posted_event_count += 1;
            }
            released_buttons.push(button);
        }

        for modifier in modifiers {
            if poster.post_modifier_up(modifier, AGENT_EVENT_SOURCE_USER_DATA) {
                posted_event_count += 1;
            }
            released_modifiers.push(modifier);
        }

        let cleared_flags_event_posted = if !released_modifiers.is_empty() {
            let posted = poster.post_clear_flags(AGENT_EVENT_SOURCE_USER_DATA);
            if posted {
                posted_event_count += 1;
            }
            posted
        } else {
            false
        };

        ReleasedInputsReceipt {
            released_buttons,
            released_modifiers,
            cleared_flags_event_posted,
            posted_event_count,
            event_source_user_data: AGENT_EVENT_SOURCE_USER_DATA,
            had_held_inputs,
        }
    }
}

/// RAII guard tracking held synthetic mouse button and/or modifier keys for the
/// lifetime of a gesture (such as a drag, hotkey, or modified key press).
///
/// Dropping the guard clears the tracked entries. If a double-Escape abort
/// already invoked [`release_all_held_inputs`] mid-gesture, dropping the guard
/// is an idempotent no-op.
pub struct HeldInputsGuard<'a> {
    tracker: &'a HeldInputsTracker,
    button: Option<HeldMouseButton>,
    modifiers: Vec<HeldModifierKey>,
}

impl<'a> HeldInputsGuard<'a> {
    /// Track an optional held mouse button and list of modifier names on `tracker`.
    pub fn track(
        tracker: &'a HeldInputsTracker,
        button: Option<(HeldMouseButton, Option<(f64, f64)>)>,
        modifier_names: &[&str],
    ) -> Self {
        let tracked_button = button.map(|(btn, pt)| {
            tracker.mark_mouse_button_down(btn, pt);
            btn
        });
        let mut tracked_modifiers = Vec::new();
        for name in modifier_names {
            if let Some(modifier) = HeldModifierKey::from_name(name) {
                if !tracked_modifiers.contains(&modifier) {
                    tracker.mark_modifier_down(modifier);
                    tracked_modifiers.push(modifier);
                }
            }
        }
        Self {
            tracker,
            button: tracked_button,
            modifiers: tracked_modifiers,
        }
    }

    /// Update the live screen coordinate for the tracked mouse button while a
    /// drag is in flight.
    pub fn update_point(&self, point: (f64, f64)) {
        if let Some(button) = self.button {
            self.tracker.update_mouse_button_point(button, point);
        }
    }
}

impl HeldInputsGuard<'static> {
    /// Track an optional held mouse button and modifier names on the
    /// process-wide [`global_held_inputs`] tracker.
    pub fn track_global(
        button: Option<(HeldMouseButton, Option<(f64, f64)>)>,
        modifier_names: &[&str],
    ) -> Self {
        Self::track(global_held_inputs(), button, modifier_names)
    }
}

impl Drop for HeldInputsGuard<'_> {
    fn drop(&mut self) {
        if let Some(button) = self.button.take() {
            self.tracker.mark_mouse_button_up(button);
        }
        for modifier in self.modifiers.drain(..) {
            self.tracker.mark_modifier_up(modifier);
        }
    }
}

/// Process-wide held synthetic input tracker.
pub fn global_held_inputs() -> &'static HeldInputsTracker {
    static TRACKER: OnceLock<HeldInputsTracker> = OnceLock::new();
    TRACKER.get_or_init(HeldInputsTracker::new)
}

/// Track a held synthetic mouse button on the process-wide tracker.
pub fn track_mouse_button_down(button: HeldMouseButton, point: Option<(f64, f64)>) {
    global_held_inputs().mark_mouse_button_down(button, point);
}

/// Clear a released synthetic mouse button on the process-wide tracker.
pub fn track_mouse_button_up(button: HeldMouseButton) {
    global_held_inputs().mark_mouse_button_up(button);
}

/// Track a held synthetic modifier key on the process-wide tracker.
pub fn track_modifier_down(modifier: HeldModifierKey) {
    global_held_inputs().mark_modifier_down(modifier);
}

/// Clear a released synthetic modifier key on the process-wide tracker.
pub fn track_modifier_up(modifier: HeldModifierKey) {
    global_held_inputs().mark_modifier_up(modifier);
}

/// Return a snapshot of currently tracked held synthetic inputs.
pub fn held_inputs_snapshot() -> HeldInputsSnapshot {
    global_held_inputs().snapshot()
}

/// Guaranteed release of every currently tracked held synthetic mouse button
/// and modifier key, posting source-tagged (`AGENT_EVENT_SOURCE_USER_DATA`)
/// mouse-up, modifier key-up, and flags-clear `CGEvent`s.
pub fn release_all_held_inputs() -> ReleasedInputsReceipt {
    global_held_inputs().release_all_with(&MacOsReleasePoster)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, PartialEq)]
    enum PostedEvent {
        MouseUp {
            button: HeldMouseButton,
            point: Option<(f64, f64)>,
            tag: i64,
        },
        ModifierUp {
            modifier: HeldModifierKey,
            tag: i64,
        },
        ClearFlags {
            tag: i64,
        },
    }

    #[derive(Default)]
    struct RecordingPoster {
        events: Mutex<Vec<PostedEvent>>,
    }

    impl RecordingPoster {
        fn events(&self) -> Vec<PostedEvent> {
            self.events
                .lock()
                .unwrap()
                .iter()
                .map(|ev| match ev {
                    PostedEvent::MouseUp { button, point, tag } => PostedEvent::MouseUp {
                        button: *button,
                        point: *point,
                        tag: *tag,
                    },
                    PostedEvent::ModifierUp { modifier, tag } => PostedEvent::ModifierUp {
                        modifier: *modifier,
                        tag: *tag,
                    },
                    PostedEvent::ClearFlags { tag } => PostedEvent::ClearFlags { tag: *tag },
                })
                .collect()
        }
    }

    impl SyntheticReleasePoster for RecordingPoster {
        fn post_mouse_up(
            &self,
            button: HeldMouseButton,
            point: Option<(f64, f64)>,
            source_user_data: i64,
        ) -> bool {
            self.events.lock().unwrap().push(PostedEvent::MouseUp {
                button,
                point,
                tag: source_user_data,
            });
            true
        }

        fn post_modifier_up(&self, modifier: HeldModifierKey, source_user_data: i64) -> bool {
            self.events.lock().unwrap().push(PostedEvent::ModifierUp {
                modifier,
                tag: source_user_data,
            });
            true
        }

        fn post_clear_flags(&self, source_user_data: i64) -> bool {
            self.events.lock().unwrap().push(PostedEvent::ClearFlags {
                tag: source_user_data,
            });
            true
        }
    }

    #[test]
    fn release_all_posts_tagged_up_and_flags_clear_events_and_drains_state() {
        let tracker = HeldInputsTracker::new();
        let poster = RecordingPoster::default();

        tracker.mark_mouse_button_down(HeldMouseButton::Left, Some((120.0, 240.0)));
        tracker.mark_mouse_button_down(HeldMouseButton::Right, None);
        tracker.mark_modifier_down(HeldModifierKey::Shift);
        tracker.mark_modifier_down(HeldModifierKey::Command);
        tracker.mark_modifier_down(HeldModifierKey::Fn);

        let snap = tracker.snapshot();
        assert_eq!(
            snap.held_buttons,
            vec![HeldMouseButton::Left, HeldMouseButton::Right]
        );
        assert_eq!(
            snap.held_modifiers,
            vec![
                HeldModifierKey::Shift,
                HeldModifierKey::Command,
                HeldModifierKey::Fn
            ]
        );

        let receipt = tracker.release_all_with(&poster);
        assert!(receipt.had_held_inputs);
        assert_eq!(receipt.event_source_user_data, AGENT_EVENT_SOURCE_USER_DATA);
        assert_eq!(
            receipt.released_buttons,
            vec![HeldMouseButton::Left, HeldMouseButton::Right]
        );
        assert_eq!(
            receipt.released_modifiers,
            vec![
                HeldModifierKey::Shift,
                HeldModifierKey::Command,
                HeldModifierKey::Fn
            ]
        );
        assert!(receipt.cleared_flags_event_posted);
        assert_eq!(receipt.posted_event_count, 6);

        let events = poster.events();
        assert_eq!(
            events,
            vec![
                PostedEvent::MouseUp {
                    button: HeldMouseButton::Left,
                    point: Some((120.0, 240.0)),
                    tag: AGENT_EVENT_SOURCE_USER_DATA,
                },
                PostedEvent::MouseUp {
                    button: HeldMouseButton::Right,
                    point: None,
                    tag: AGENT_EVENT_SOURCE_USER_DATA,
                },
                PostedEvent::ModifierUp {
                    modifier: HeldModifierKey::Shift,
                    tag: AGENT_EVENT_SOURCE_USER_DATA,
                },
                PostedEvent::ModifierUp {
                    modifier: HeldModifierKey::Command,
                    tag: AGENT_EVENT_SOURCE_USER_DATA,
                },
                PostedEvent::ModifierUp {
                    modifier: HeldModifierKey::Fn,
                    tag: AGENT_EVENT_SOURCE_USER_DATA,
                },
                PostedEvent::ClearFlags {
                    tag: AGENT_EVENT_SOURCE_USER_DATA,
                },
            ]
        );

        // Tracker is drained: a second release is a clean no-op.
        let second = tracker.release_all_with(&poster);
        assert!(!second.had_held_inputs);
        assert_eq!(second.posted_event_count, 0);
        assert!(tracker.snapshot().held_buttons.is_empty());
        assert!(tracker.snapshot().held_modifiers.is_empty());
    }

    #[test]
    fn modifier_virtual_keycodes_match_macos_constants() {
        assert_eq!(HeldModifierKey::Command.virtual_keycode(), 55);
        assert_eq!(HeldModifierKey::Shift.virtual_keycode(), 56);
        assert_eq!(HeldModifierKey::Option.virtual_keycode(), 58);
        assert_eq!(HeldModifierKey::Control.virtual_keycode(), 59);
        assert_eq!(HeldModifierKey::Fn.virtual_keycode(), 63);
    }

    #[test]
    fn raii_held_inputs_guard_tracks_updates_and_cleans_up_around_abort() {
        let tracker = HeldInputsTracker::new();
        let poster = RecordingPoster::default();

        // Normal lifecycle: button & modifiers tracked while guard lives, cleared on drop.
        {
            let guard = HeldInputsGuard::track(
                &tracker,
                Some((HeldMouseButton::Left, Some((10.0, 20.0)))),
                &["cmd", "shift", "cmd"],
            );
            guard.update_point((55.0, 66.0));
            let snap = tracker.snapshot();
            assert_eq!(snap.held_buttons, vec![HeldMouseButton::Left]);
            assert_eq!(
                snap.held_modifiers,
                vec![HeldModifierKey::Shift, HeldModifierKey::Command]
            );
        }
        assert!(tracker.snapshot().held_buttons.is_empty());
        assert!(tracker.snapshot().held_modifiers.is_empty());

        // Mid-drag abort lifecycle: release_all_with releases at updated point and
        // subsequent update_point / drop does not re-insert released state.
        {
            let guard = HeldInputsGuard::track(
                &tracker,
                Some((HeldMouseButton::Right, Some((1.0, 2.0)))),
                &["option", "ctrl"],
            );
            guard.update_point((90.0, 120.0));
            let receipt = tracker.release_all_with(&poster);
            assert!(receipt.had_held_inputs);
            assert_eq!(receipt.released_buttons, vec![HeldMouseButton::Right]);
            assert_eq!(
                receipt.released_modifiers,
                vec![HeldModifierKey::Control, HeldModifierKey::Option]
            );
            assert_eq!(
                poster.events()[0],
                PostedEvent::MouseUp {
                    button: HeldMouseButton::Right,
                    point: Some((90.0, 120.0)),
                    tag: AGENT_EVENT_SOURCE_USER_DATA,
                }
            );
            // Late progress update after abort must not re-add the released button.
            guard.update_point((100.0, 130.0));
            assert!(tracker.snapshot().held_buttons.is_empty());
        }
        assert!(tracker.snapshot().held_buttons.is_empty());
        assert!(tracker.snapshot().held_modifiers.is_empty());
    }
}
