//! Background input synthesis for macOS.
//!
//! Two strategies:
//! 1. **AX action** (`element_index` path): `AXUIElementPerformAction` — pure
//!    RPC, works on hidden/backgrounded windows, no cursor move, no focus steal.
//! 2. **CGEvent / SkyLight** (`x, y` path): synthesize CGEvents and post them
//!    to the target pid. Prefers `SLEventPostToPid` (SkyLight SPI) over the
//!    public `CGEventPostToPid` to reach Catalyst/Chromium apps and trigger
//!    the activity-monitor tickle required for live-input detection.

pub mod ax_actions;
pub mod diagnostics;
pub mod held_inputs;
pub mod hid_delta;
pub mod interactive;
pub mod keyboard;
pub mod mouse;
pub mod period_guard;
pub mod pointer_toolkit;
pub mod preemption;
pub mod skylight;
pub mod source;

pub use ax_actions::perform_ax_action;
pub use diagnostics::{
    current_input_diagnostics, input_monitoring_granted, is_secure_event_input_enabled,
    secure_event_input_pid, secure_input_state, InputDiagnostics, SecureInputActiveError,
    SecureInputState, INPUT_MONITORING_MISSING_CODE, SECURE_EVENT_INPUT_ACTIVE_CODE,
};
pub use held_inputs::{
    release_all_held_inputs, HeldInputsGuard, HeldInputsSnapshot, HeldInputsTracker,
    HeldModifierKey, HeldMouseButton, ReleasedInputsReceipt,
};
pub use hid_delta::{HidDeltaBackend, HidDeltaError, HidMouseButton, PointerAccelerationCurve};
pub use interactive::{
    GesturePhase, InteractiveDeliveryMode, InteractiveInputBatch, InteractiveInputConfig,
    InteractiveInputError, InteractiveInputEvent, InteractiveInputReceipt, InteractiveInputSession,
    KeyState, Modifier, PointerButton, PointerPhase,
};
pub use keyboard::{hotkey, press_key, type_text};
pub use mouse::click_at_xy;
pub use period_guard::{needs_period_substitution_guard, PeriodSubstitutionGuard};
pub use source::{
    agent_event_source, is_agent_event, stamp_agent_event, AGENT_EVENT_SOURCE_USER_DATA,
};
