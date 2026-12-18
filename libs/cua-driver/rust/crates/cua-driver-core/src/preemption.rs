//! Human-preemption state machine, quiet-period cooldowns, post-interruption
//! observation gating, and double-Escape abort latch.
//!
//! Platform backends feed passive physical-input events (e.g. from a macOS
//! listen-only `CGEventTap`) into [`PreemptionController`]. Synthetic events
//! carrying [`AGENT_EVENT_SOURCE_USER_DATA`] are ignored so agent-generated
//! input never self-preempts.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::protocol::ToolResult;

/// Deterministic 64-bit tag (`"CUA_AGNT"` in ASCII) stamped on synthetic
/// agent-generated input events (`kCGEventSourceUserData` on macOS).
///
/// Passive physical-input listeners ignore any event whose source user-data
/// matches this value so agent actions and held-input cleanup events never
/// self-preempt.
pub const AGENT_EVENT_SOURCE_USER_DATA: i64 = 0x4355_415F_4147_4E54;

/// Standard macOS virtual keycode for the Escape key (`kVK_Escape`).
pub const MACOS_KEYCODE_ESCAPE: u16 = 53;

/// Default quiet-period cooldown (ms) after physical pointer motion.
pub const DEFAULT_POINTER_QUIET_MS: u64 = 350;

/// Default quiet-period cooldown (ms) after physical keyboard activity.
pub const DEFAULT_KEYBOARD_QUIET_MS: u64 = 500;

/// Default quiet-period cooldown (ms) after physical mouse click or scroll.
pub const DEFAULT_CLICK_QUIET_MS: u64 = 500;

/// Default double-Escape detection window (ms) for hardware abort latch.
pub const DEFAULT_DOUBLE_ESCAPE_WINDOW_MS: u64 = 400;

/// Upper bound (ms) accepted for quiet-period cooldown configuration.
pub const MAX_QUIET_MS: u64 = 60_000;

/// Bounds (ms) accepted for `double_escape_window_ms` configuration.
pub const MIN_DOUBLE_ESCAPE_WINDOW_MS: u64 = 50;
pub const MAX_DOUBLE_ESCAPE_WINDOW_MS: u64 = 5_000;

const DEFAULT_SESSION_KEY: &str = "__default__";

/// Return monotonic milliseconds elapsed since process-wide preemption epoch.
///
/// Starts at `1` so timestamp `0` is never confused with an uninitialized mark.
pub fn monotonic_now_ms() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    let origin = EPOCH.get_or_init(Instant::now);
    origin.elapsed().as_millis().min(u64::MAX as u128) as u64 + 1
}

/// Kind of physical human input that caused an interruption or abort.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterruptionKind {
    Pointer,
    Keyboard,
    Click,
    DoubleEscape,
}

impl InterruptionKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pointer => "pointer",
            Self::Keyboard => "keyboard",
            Self::Click => "click",
            Self::DoubleEscape => "double_escape",
        }
    }
}

/// Structured refusal reason emitted when preemption or abort halts dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreemptionReason {
    HumanPreempted,
    ReobserveRequiredAfterInterruption,
    DoubleEscapeAbort,
}

impl PreemptionReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HumanPreempted => "human_preempted",
            Self::ReobserveRequiredAfterInterruption => "reobserve_required_after_interruption",
            Self::DoubleEscapeAbort => "double_escape_abort",
        }
    }
}

/// Tunable preemption cooldown and double-Escape abort timings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreemptionConfig {
    pub pointer_quiet_ms: u64,
    pub keyboard_quiet_ms: u64,
    pub click_quiet_ms: u64,
    pub double_escape_window_ms: u64,
}

impl Default for PreemptionConfig {
    fn default() -> Self {
        Self {
            pointer_quiet_ms: DEFAULT_POINTER_QUIET_MS,
            keyboard_quiet_ms: DEFAULT_KEYBOARD_QUIET_MS,
            click_quiet_ms: DEFAULT_CLICK_QUIET_MS,
            double_escape_window_ms: DEFAULT_DOUBLE_ESCAPE_WINDOW_MS,
        }
    }
}

/// Partial runtime update applied by `configure_preemption`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PreemptionConfigPatch {
    pub pointer_quiet_ms: Option<u64>,
    pub keyboard_quiet_ms: Option<u64>,
    pub click_quiet_ms: Option<u64>,
    pub double_escape_window_ms: Option<u64>,
    pub clear_abort: bool,
}

/// Normalized physical input event fed from a platform event listener.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhysicalEventKind {
    PointerMove,
    ClickOrScroll,
    KeyDown { keycode: u16, is_autorepeat: bool },
    KeyOther,
}

/// Timestamped physical input sample carrying its OS event-source user data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhysicalInputEvent {
    pub kind: PhysicalEventKind,
    pub source_user_data: i64,
    pub timestamp_ms: u64,
}

/// Result of feeding one [`PhysicalInputEvent`] into [`PreemptionController`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputObservationOutcome {
    /// Event carried [`AGENT_EVENT_SOURCE_USER_DATA`] and was ignored.
    IgnoredAgentEvent,
    /// Untagged physical input updated cooldowns and `interruption_revision`.
    HumanInterrupted {
        interruption_revision: u64,
        interruption_kind: InterruptionKind,
        double_escape_abort: bool,
    },
}

/// Structured NACK payload emitted when human preemption, post-interruption
/// re-observation enforcement, or double-Escape abort refuses execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreemptionNack {
    pub reason: PreemptionReason,
    pub interruption_revision: u64,
    pub interruption_kind: InterruptionKind,
    pub cooldown_remaining_ms: u64,
    pub completed_steps: usize,
    pub halted_at_step: Option<usize>,
}

impl PreemptionNack {
    /// Serialize into the canonical structured JSON payload.
    pub fn to_json(&self, tool_name: &str) -> Value {
        json!({
            "status": "refused",
            "effect": "refused",
            "delivery": "not_sent",
            "code": self.reason.as_str(),
            "reason": self.reason.as_str(),
            "tool": tool_name,
            "interruption_revision": self.interruption_revision,
            "interruption_kind": self.interruption_kind.as_str(),
            "cooldown_remaining_ms": self.cooldown_remaining_ms,
            "completed_steps": self.completed_steps,
            "halted_at_step": self.halted_at_step,
        })
    }

    /// Build a human-readable + machine-structured [`ToolResult`] refusal.
    pub fn to_tool_result(&self, tool_name: &str) -> ToolResult {
        let message = match self.reason {
            PreemptionReason::HumanPreempted => format!(
                "{tool_name} refused ({}): physical {} input detected (interruption_revision={}, cooldown_remaining_ms={})",
                self.reason.as_str(),
                self.interruption_kind.as_str(),
                self.interruption_revision,
                self.cooldown_remaining_ms,
            ),
            PreemptionReason::ReobserveRequiredAfterInterruption => format!(
                "{tool_name} refused ({}): fresh get_window_state or get_desktop_state observation required at interruption_revision={} after physical {} input",
                self.reason.as_str(),
                self.interruption_revision,
                self.interruption_kind.as_str(),
            ),
            PreemptionReason::DoubleEscapeAbort => format!(
                "{tool_name} refused ({}): double-Escape abort is latched (interruption_revision={}); call configure_preemption with clear_abort=true after re-observing",
                self.reason.as_str(),
                self.interruption_revision,
            ),
        };
        ToolResult::error(message).with_structured(self.to_json(tool_name))
    }
}

/// Snapshot of the preemption state machine for `get_preemption_state`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreemptionStateSnapshot {
    pub interruption_revision: u64,
    pub observed_interruption_revision: u64,
    pub reobserve_required: bool,
    pub abort_latched: bool,
    pub last_interruption_kind: Option<InterruptionKind>,
    pub cooldown_remaining_ms: u64,
    pub pointer_cooldown_remaining_ms: u64,
    pub keyboard_cooldown_remaining_ms: u64,
    pub click_cooldown_remaining_ms: u64,
    pub active_batches: usize,
    pub config: PreemptionConfig,
}

/// RAII token tracking an in-flight `run_steps` batch.
pub struct ActiveBatchGuard {
    active_batches: Arc<AtomicUsize>,
}

impl Drop for ActiveBatchGuard {
    fn drop(&mut self) {
        self.active_batches.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Hook installed on [`crate::tool::ToolRegistry`] so native dispatch and
/// `run_steps` share one preemption/abort source of truth.
pub trait PreemptionGuard: Send + Sync {
    /// Current monotonic interruption revision.
    fn interruption_revision(&self) -> u64;

    /// Whether the double-Escape hardware abort latch is currently active.
    fn is_abort_latched(&self) -> bool;

    /// Check whether a single tool invocation is allowed right now.
    fn check_action(
        &self,
        tool_name: &str,
        args: &Value,
        session_key: Option<&str>,
    ) -> Result<(), PreemptionNack>;

    /// Check whether step `step_index` of an active `run_steps` batch may
    /// execute, given the `batch_start_revision` captured when the batch began.
    fn check_batch_step(
        &self,
        step_tool_name: &str,
        step_args: &Value,
        session_key: Option<&str>,
        batch_start_revision: u64,
        completed_steps: usize,
        step_index: usize,
    ) -> Result<(), PreemptionNack>;

    /// Record a successful observation (`get_window_state` / `get_desktop_state`)
    /// captured at `observed_revision` for `session_key`.
    fn record_observation(&self, session_key: Option<&str>, observed_revision: u64);

    /// Drop tracked observation revision when a session ends.
    fn retire_session(&self, session_key: &str);

    /// Mark a `run_steps` batch as actively executing until the guard drops.
    fn enter_batch(&self) -> ActiveBatchGuard;

    /// Return a structured snapshot for `get_preemption_state`.
    fn state_snapshot(&self, session_key: Option<&str>) -> PreemptionStateSnapshot;

    /// Apply configuration overrides and/or `clear_abort`.
    fn configure(&self, patch: PreemptionConfigPatch) -> PreemptionConfig;
}

/// Whether `tool_name` is an observation tool that refreshes post-interruption
/// screen/UI grounding.
pub fn is_observation_tool(tool_name: &str) -> bool {
    matches!(tool_name, "get_window_state" | "get_desktop_state")
}

/// Whether `tool_name` (or its arguments) is coordinate-addressed and therefore
/// requires a fresh post-interruption observation before resuming after a human
/// interruption.
pub fn is_coordinate_action(tool_name: &str, args: &Value) -> bool {
    if matches!(
        tool_name,
        "click"
            | "double_click"
            | "right_click"
            | "middle_click"
            | "drag"
            | "mouse_drag"
            | "parallel_mouse_drag"
            | "move_cursor"
            | "scroll"
            | "mouse_button_down"
            | "mouse_button_up"
            | "browser_pointer"
    ) {
        return true;
    }

    // Keyboard or focus-by-pixel calls that carry explicit screen/window
    // coordinates also depend on fresh visual grounding.
    if is_guarded_action_tool(tool_name) {
        if let Some(obj) = args.as_object() {
            let has_xy = obj.get("x").is_some_and(|v| v.is_number())
                && obj.get("y").is_some_and(|v| v.is_number());
            let has_drag_xy = (obj.get("from_x").is_some_and(|v| v.is_number())
                && obj.get("from_y").is_some_and(|v| v.is_number()))
                || (obj.get("x1").is_some_and(|v| v.is_number())
                    && obj.get("y1").is_some_and(|v| v.is_number()));
            return has_xy || has_drag_xy;
        }
    }
    false
}

/// Whether `tool_name` performs desktop/UI input that must yield to human
/// preemption and double-Escape aborts.
pub fn is_guarded_action_tool(tool_name: &str) -> bool {
    matches!(
        tool_name,
        "click"
            | "double_click"
            | "right_click"
            | "middle_click"
            | "drag"
            | "mouse_drag"
            | "parallel_mouse_drag"
            | "move_cursor"
            | "scroll"
            | "mouse_button_down"
            | "mouse_button_up"
            | "type_text"
            | "type_text_chars"
            | "press_key"
            | "hotkey"
            | "set_value"
            | "invoke_menu"
            | "bring_to_front"
            | "set_window_frame"
            | "browser_click"
            | "browser_type"
            | "browser_pointer"
    )
}

#[derive(Debug, Default)]
struct PreemptionState {
    config: PreemptionConfig,
    interruption_revision: u64,
    last_interruption_kind: Option<InterruptionKind>,
    pointer_cooldown_until_ms: Option<u64>,
    keyboard_cooldown_until_ms: Option<u64>,
    click_cooldown_until_ms: Option<u64>,
    last_escape_down_ms: Option<u64>,
    abort_latched: bool,
    observed_revisions: HashMap<String, u64>,
}

impl PreemptionState {
    fn active_cooldown(&self, now_ms: u64) -> Option<(InterruptionKind, u64)> {
        let pointer_rem = self
            .pointer_cooldown_until_ms
            .map_or(0, |until| until.saturating_sub(now_ms));
        let keyboard_rem = self
            .keyboard_cooldown_until_ms
            .map_or(0, |until| until.saturating_sub(now_ms));
        let click_rem = self
            .click_cooldown_until_ms
            .map_or(0, |until| until.saturating_sub(now_ms));

        let mut best: Option<(InterruptionKind, u64)> = None;
        for (kind, rem) in [
            (InterruptionKind::Pointer, pointer_rem),
            (InterruptionKind::Keyboard, keyboard_rem),
            (InterruptionKind::Click, click_rem),
        ] {
            if rem == 0 {
                continue;
            }
            best = match best {
                None => Some((kind, rem)),
                Some((best_kind, best_rem)) => {
                    if rem > best_rem
                        || (rem == best_rem && self.last_interruption_kind == Some(kind))
                    {
                        Some((kind, rem))
                    } else {
                        Some((best_kind, best_rem))
                    }
                }
            };
        }
        best
    }

    fn observed_revision_for(&self, session_key: Option<&str>) -> u64 {
        let key = session_key.unwrap_or(DEFAULT_SESSION_KEY);
        self.observed_revisions.get(key).copied().unwrap_or(0)
    }
}

/// Thread-safe preemption controller shared between the platform input listener,
/// `ToolRegistry`, `run_steps`, and preemption MCP tools.
pub struct PreemptionController {
    state: Mutex<PreemptionState>,
    revision_atomic: AtomicU64,
    abort_atomic: AtomicBool,
    active_batches: Arc<AtomicUsize>,
    on_abort_release: Option<Arc<dyn Fn() + Send + Sync>>,
}

impl Default for PreemptionController {
    fn default() -> Self {
        Self::new(PreemptionConfig::default(), None)
    }
}

impl PreemptionController {
    /// Create a controller with explicit initial config and an optional
    /// callback executed immediately whenever a double-Escape abort latches
    /// (for example `release_all_held_inputs()` on macOS).
    pub fn new(
        config: PreemptionConfig,
        on_abort_release: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Self {
        Self {
            state: Mutex::new(PreemptionState {
                config,
                ..PreemptionState::default()
            }),
            revision_atomic: AtomicU64::new(0),
            abort_atomic: AtomicBool::new(false),
            active_batches: Arc::new(AtomicUsize::new(0)),
            on_abort_release,
        }
    }

    /// Process a normalized physical-input event.
    ///
    /// Events carrying [`AGENT_EVENT_SOURCE_USER_DATA`] are ignored cleanly.
    /// When double-Escape triggers, the abort latch is set before dropping the
    /// internal lock and invoking the configured `on_abort_release` hook.
    pub fn record_physical_event(&self, event: PhysicalInputEvent) -> InputObservationOutcome {
        if event.source_user_data == AGENT_EVENT_SOURCE_USER_DATA {
            return InputObservationOutcome::IgnoredAgentEvent;
        }

        let (outcome, should_run_release_hook) = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let now = event.timestamp_ms;
            let mut double_escape_triggered = false;

            let kind = match event.kind {
                PhysicalEventKind::PointerMove => {
                    state.pointer_cooldown_until_ms =
                        Some(now.saturating_add(state.config.pointer_quiet_ms));
                    InterruptionKind::Pointer
                }
                PhysicalEventKind::ClickOrScroll => {
                    state.click_cooldown_until_ms =
                        Some(now.saturating_add(state.config.click_quiet_ms));
                    InterruptionKind::Click
                }
                PhysicalEventKind::KeyDown {
                    keycode,
                    is_autorepeat,
                } => {
                    state.keyboard_cooldown_until_ms =
                        Some(now.saturating_add(state.config.keyboard_quiet_ms));
                    if keycode == MACOS_KEYCODE_ESCAPE {
                        if !is_autorepeat {
                            if let Some(prev_ms) = state.last_escape_down_ms {
                                if now >= prev_ms
                                    && now.saturating_sub(prev_ms)
                                        <= state.config.double_escape_window_ms
                                {
                                    state.abort_latched = true;
                                    state.last_escape_down_ms = None;
                                    double_escape_triggered = true;
                                } else {
                                    state.last_escape_down_ms = Some(now);
                                }
                            } else {
                                state.last_escape_down_ms = Some(now);
                            }
                        }
                    } else {
                        state.last_escape_down_ms = None;
                    }
                    if double_escape_triggered {
                        InterruptionKind::DoubleEscape
                    } else {
                        InterruptionKind::Keyboard
                    }
                }
                PhysicalEventKind::KeyOther => {
                    state.keyboard_cooldown_until_ms =
                        Some(now.saturating_add(state.config.keyboard_quiet_ms));
                    InterruptionKind::Keyboard
                }
            };

            state.interruption_revision = state.interruption_revision.saturating_add(1);
            let rev = state.interruption_revision;
            state.last_interruption_kind = Some(kind);
            self.revision_atomic.store(rev, Ordering::Release);
            if double_escape_triggered {
                self.abort_atomic.store(true, Ordering::Release);
            }

            (
                InputObservationOutcome::HumanInterrupted {
                    interruption_revision: rev,
                    interruption_kind: kind,
                    double_escape_abort: double_escape_triggered,
                },
                double_escape_triggered,
            )
        };

        if should_run_release_hook {
            if let Some(hook) = self.on_abort_release.as_ref() {
                hook();
            }
        }

        outcome
    }

    /// Deterministic time-parameterized check for a single tool invocation.
    pub fn check_action_at(
        &self,
        tool_name: &str,
        args: &Value,
        session_key: Option<&str>,
        now_ms: u64,
    ) -> Result<(), PreemptionNack> {
        if !is_guarded_action_tool(tool_name) {
            return Ok(());
        }
        let state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        Self::evaluate_action(&state, tool_name, args, session_key, now_ms, 0, None)
    }

    /// Deterministic time-parameterized check for one step inside `run_steps`.
    #[allow(clippy::too_many_arguments)]
    pub fn check_batch_step_at(
        &self,
        step_tool_name: &str,
        step_args: &Value,
        session_key: Option<&str>,
        batch_start_revision: u64,
        completed_steps: usize,
        step_index: usize,
        now_ms: u64,
    ) -> Result<(), PreemptionNack> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        if state.abort_latched {
            return Err(PreemptionNack {
                reason: PreemptionReason::DoubleEscapeAbort,
                interruption_revision: state.interruption_revision,
                interruption_kind: InterruptionKind::DoubleEscape,
                cooldown_remaining_ms: 0,
                completed_steps,
                halted_at_step: Some(step_index),
            });
        }

        if let Some((kind, remaining_ms)) = state.active_cooldown(now_ms) {
            return Err(PreemptionNack {
                reason: PreemptionReason::HumanPreempted,
                interruption_revision: state.interruption_revision,
                interruption_kind: kind,
                cooldown_remaining_ms: remaining_ms,
                completed_steps,
                halted_at_step: Some(step_index),
            });
        }

        // If a physical interruption occurred after this batch started, halt
        // queued steps even if the quiet cooldown already elapsed so the caller
        // re-observes before executing stale queued actions.
        if state.interruption_revision > batch_start_revision {
            let kind = state
                .last_interruption_kind
                .unwrap_or(InterruptionKind::Pointer);
            return Err(PreemptionNack {
                reason: PreemptionReason::ReobserveRequiredAfterInterruption,
                interruption_revision: state.interruption_revision,
                interruption_kind: kind,
                cooldown_remaining_ms: 0,
                completed_steps,
                halted_at_step: Some(step_index),
            });
        }

        if is_guarded_action_tool(step_tool_name) {
            Self::evaluate_action(
                &state,
                step_tool_name,
                step_args,
                session_key,
                now_ms,
                completed_steps,
                Some(step_index),
            )?;
        }

        Ok(())
    }

    fn evaluate_action(
        state: &PreemptionState,
        tool_name: &str,
        args: &Value,
        session_key: Option<&str>,
        now_ms: u64,
        completed_steps: usize,
        halted_at_step: Option<usize>,
    ) -> Result<(), PreemptionNack> {
        if state.abort_latched {
            return Err(PreemptionNack {
                reason: PreemptionReason::DoubleEscapeAbort,
                interruption_revision: state.interruption_revision,
                interruption_kind: InterruptionKind::DoubleEscape,
                cooldown_remaining_ms: 0,
                completed_steps,
                halted_at_step,
            });
        }

        if let Some((kind, remaining_ms)) = state.active_cooldown(now_ms) {
            return Err(PreemptionNack {
                reason: PreemptionReason::HumanPreempted,
                interruption_revision: state.interruption_revision,
                interruption_kind: kind,
                cooldown_remaining_ms: remaining_ms,
                completed_steps,
                halted_at_step,
            });
        }

        if state.interruption_revision > 0 {
            let kind = state
                .last_interruption_kind
                .unwrap_or(InterruptionKind::Pointer);

            // If the caller explicitly supplied an interruption_revision token,
            // reject any stale value fail-closed.
            if let Some(supplied) = args.get("interruption_revision").and_then(Value::as_u64) {
                if supplied < state.interruption_revision {
                    return Err(PreemptionNack {
                        reason: PreemptionReason::ReobserveRequiredAfterInterruption,
                        interruption_revision: state.interruption_revision,
                        interruption_kind: kind,
                        cooldown_remaining_ms: 0,
                        completed_steps,
                        halted_at_step,
                    });
                }
            }

            if is_coordinate_action(tool_name, args)
                && state.observed_revision_for(session_key) < state.interruption_revision
            {
                return Err(PreemptionNack {
                    reason: PreemptionReason::ReobserveRequiredAfterInterruption,
                    interruption_revision: state.interruption_revision,
                    interruption_kind: kind,
                    cooldown_remaining_ms: 0,
                    completed_steps,
                    halted_at_step,
                });
            }
        }

        Ok(())
    }

    /// Deterministic time-parameterized snapshot for unit tests and tools.
    pub fn state_snapshot_at(
        &self,
        session_key: Option<&str>,
        now_ms: u64,
    ) -> PreemptionStateSnapshot {
        let state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let pointer_rem = state
            .pointer_cooldown_until_ms
            .map_or(0, |until| until.saturating_sub(now_ms));
        let keyboard_rem = state
            .keyboard_cooldown_until_ms
            .map_or(0, |until| until.saturating_sub(now_ms));
        let click_rem = state
            .click_cooldown_until_ms
            .map_or(0, |until| until.saturating_sub(now_ms));
        let cooldown_remaining_ms = pointer_rem.max(keyboard_rem).max(click_rem);
        let observed = state.observed_revision_for(session_key);
        PreemptionStateSnapshot {
            interruption_revision: state.interruption_revision,
            observed_interruption_revision: observed,
            reobserve_required: state.interruption_revision > 0
                && observed < state.interruption_revision,
            abort_latched: state.abort_latched,
            last_interruption_kind: state.last_interruption_kind,
            cooldown_remaining_ms,
            pointer_cooldown_remaining_ms: pointer_rem,
            keyboard_cooldown_remaining_ms: keyboard_rem,
            click_cooldown_remaining_ms: click_rem,
            active_batches: self.active_batches.load(Ordering::Acquire),
            config: state.config,
        }
    }
}

impl PreemptionGuard for PreemptionController {
    fn interruption_revision(&self) -> u64 {
        self.revision_atomic.load(Ordering::Acquire)
    }

    fn is_abort_latched(&self) -> bool {
        self.abort_atomic.load(Ordering::Acquire)
    }

    fn check_action(
        &self,
        tool_name: &str,
        args: &Value,
        session_key: Option<&str>,
    ) -> Result<(), PreemptionNack> {
        self.check_action_at(tool_name, args, session_key, monotonic_now_ms())
    }

    fn check_batch_step(
        &self,
        step_tool_name: &str,
        step_args: &Value,
        session_key: Option<&str>,
        batch_start_revision: u64,
        completed_steps: usize,
        step_index: usize,
    ) -> Result<(), PreemptionNack> {
        self.check_batch_step_at(
            step_tool_name,
            step_args,
            session_key,
            batch_start_revision,
            completed_steps,
            step_index,
            monotonic_now_ms(),
        )
    }

    fn record_observation(&self, session_key: Option<&str>, observed_revision: u64) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let key = session_key.unwrap_or(DEFAULT_SESSION_KEY).to_owned();
        let entry = state.observed_revisions.entry(key).or_insert(0);
        if observed_revision > *entry {
            *entry = observed_revision;
        }
    }

    fn retire_session(&self, session_key: &str) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.observed_revisions.remove(session_key);
    }

    fn enter_batch(&self) -> ActiveBatchGuard {
        self.active_batches.fetch_add(1, Ordering::AcqRel);
        ActiveBatchGuard {
            active_batches: self.active_batches.clone(),
        }
    }

    fn state_snapshot(&self, session_key: Option<&str>) -> PreemptionStateSnapshot {
        self.state_snapshot_at(session_key, monotonic_now_ms())
    }

    fn configure(&self, patch: PreemptionConfigPatch) -> PreemptionConfig {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(ms) = patch.pointer_quiet_ms {
            state.config.pointer_quiet_ms = ms.min(MAX_QUIET_MS);
        }
        if let Some(ms) = patch.keyboard_quiet_ms {
            state.config.keyboard_quiet_ms = ms.min(MAX_QUIET_MS);
        }
        if let Some(ms) = patch.click_quiet_ms {
            state.config.click_quiet_ms = ms.min(MAX_QUIET_MS);
        }
        if let Some(ms) = patch.double_escape_window_ms {
            state.config.double_escape_window_ms =
                ms.clamp(MIN_DOUBLE_ESCAPE_WINDOW_MS, MAX_DOUBLE_ESCAPE_WINDOW_MS);
        }
        if patch.clear_abort {
            state.abort_latched = false;
            state.last_escape_down_ms = None;
            self.abort_atomic.store(false, Ordering::Release);
        }
        state.config
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn tagged_agent_events_never_self_preempt_while_untagged_human_events_do() {
        let controller = PreemptionController::default();

        // Synthetic agent pointer, click, and Escape events are all ignored.
        for kind in [
            PhysicalEventKind::PointerMove,
            PhysicalEventKind::ClickOrScroll,
            PhysicalEventKind::KeyDown {
                keycode: MACOS_KEYCODE_ESCAPE,
                is_autorepeat: false,
            },
            PhysicalEventKind::KeyDown {
                keycode: MACOS_KEYCODE_ESCAPE,
                is_autorepeat: false,
            },
        ] {
            let outcome = controller.record_physical_event(PhysicalInputEvent {
                kind,
                source_user_data: AGENT_EVENT_SOURCE_USER_DATA,
                timestamp_ms: 1_000,
            });
            assert_eq!(outcome, InputObservationOutcome::IgnoredAgentEvent);
        }
        assert_eq!(controller.interruption_revision(), 0);
        assert!(!controller.is_abort_latched());
        assert!(controller
            .check_action_at("click", &json!({"x": 10, "y": 20}), Some("s1"), 1_000)
            .is_ok());

        // Untagged human pointer, click, and keyboard events increment revision.
        assert_eq!(
            controller.record_physical_event(PhysicalInputEvent {
                kind: PhysicalEventKind::PointerMove,
                source_user_data: 0,
                timestamp_ms: 2_000,
            }),
            InputObservationOutcome::HumanInterrupted {
                interruption_revision: 1,
                interruption_kind: InterruptionKind::Pointer,
                double_escape_abort: false,
            }
        );
        assert_eq!(
            controller.record_physical_event(PhysicalInputEvent {
                kind: PhysicalEventKind::ClickOrScroll,
                source_user_data: 0,
                timestamp_ms: 2_010,
            }),
            InputObservationOutcome::HumanInterrupted {
                interruption_revision: 2,
                interruption_kind: InterruptionKind::Click,
                double_escape_abort: false,
            }
        );
        assert_eq!(
            controller.record_physical_event(PhysicalInputEvent {
                kind: PhysicalEventKind::KeyDown {
                    keycode: 0,
                    is_autorepeat: false,
                },
                source_user_data: 0,
                timestamp_ms: 2_020,
            }),
            InputObservationOutcome::HumanInterrupted {
                interruption_revision: 3,
                interruption_kind: InterruptionKind::Keyboard,
                double_escape_abort: false,
            }
        );
        assert_eq!(controller.interruption_revision(), 3);
    }

    #[test]
    fn independent_pointer_keyboard_and_click_cooldowns_expire_separately() {
        let controller = PreemptionController::new(
            PreemptionConfig {
                pointer_quiet_ms: 350,
                keyboard_quiet_ms: 500,
                click_quiet_ms: 800,
                double_escape_window_ms: 400,
            },
            None,
        );

        // Fire pointer at t=1000 (expires 1350) and keyboard at t=1000 (expires 1500).
        controller.record_physical_event(PhysicalInputEvent {
            kind: PhysicalEventKind::PointerMove,
            source_user_data: 0,
            timestamp_ms: 1_000,
        });
        controller.record_physical_event(PhysicalInputEvent {
            kind: PhysicalEventKind::KeyDown {
                keycode: 12,
                is_autorepeat: false,
            },
            source_user_data: 0,
            timestamp_ms: 1_000,
        });

        // At t=1300: pointer has 50ms left, keyboard has 200ms left.
        let snap_1300 = controller.state_snapshot_at(Some("s1"), 1_300);
        assert_eq!(snap_1300.pointer_cooldown_remaining_ms, 50);
        assert_eq!(snap_1300.keyboard_cooldown_remaining_ms, 200);
        assert_eq!(snap_1300.click_cooldown_remaining_ms, 0);
        let err = controller
            .check_action_at("click", &json!({"x": 1, "y": 2}), Some("s1"), 1_300)
            .unwrap_err();
        assert_eq!(err.reason, PreemptionReason::HumanPreempted);
        assert_eq!(err.interruption_kind, InterruptionKind::Keyboard);
        assert_eq!(err.cooldown_remaining_ms, 200);

        // At t=1400: pointer cooldown expired, keyboard still has 100ms left.
        let snap_1400 = controller.state_snapshot_at(Some("s1"), 1_400);
        assert_eq!(snap_1400.pointer_cooldown_remaining_ms, 0);
        assert_eq!(snap_1400.keyboard_cooldown_remaining_ms, 100);

        // Click at t=1450 sets independent 800ms click cooldown (until 2250).
        controller.record_physical_event(PhysicalInputEvent {
            kind: PhysicalEventKind::ClickOrScroll,
            source_user_data: 0,
            timestamp_ms: 1_450,
        });
        // At t=1600: pointer & keyboard expired, click still has 650ms left.
        let snap_1600 = controller.state_snapshot_at(Some("s1"), 1_600);
        assert_eq!(snap_1600.pointer_cooldown_remaining_ms, 0);
        assert_eq!(snap_1600.keyboard_cooldown_remaining_ms, 0);
        assert_eq!(snap_1600.click_cooldown_remaining_ms, 650);
        let err = controller
            .check_action_at("type_text", &json!({"text": "hi"}), Some("s1"), 1_600)
            .unwrap_err();
        assert_eq!(err.reason, PreemptionReason::HumanPreempted);
        assert_eq!(err.interruption_kind, InterruptionKind::Click);
        assert_eq!(err.cooldown_remaining_ms, 650);

        // At t=2250: all cooldowns expired; non-coordinate text allowed while
        // coordinate click still requires fresh observation.
        assert!(controller
            .check_action_at("type_text", &json!({"text": "hi"}), Some("s1"), 2_250)
            .is_ok());
        let err = controller
            .check_action_at("click", &json!({"x": 1, "y": 2}), Some("s1"), 2_250)
            .unwrap_err();
        assert_eq!(
            err.reason,
            PreemptionReason::ReobserveRequiredAfterInterruption
        );
        assert_eq!(err.cooldown_remaining_ms, 0);
    }

    #[test]
    fn coordinate_actions_fail_closed_until_fresh_post_interruption_observation() {
        let controller = PreemptionController::default();

        controller.record_physical_event(PhysicalInputEvent {
            kind: PhysicalEventKind::PointerMove,
            source_user_data: 0,
            timestamp_ms: 1_000,
        });
        let rev = controller.interruption_revision();
        assert_eq!(rev, 1);

        // After pointer cooldown expires (1000 + 350 = 1350), every coordinate
        // action must refuse with reobserve_required_after_interruption.
        for tool in [
            "click",
            "double_click",
            "right_click",
            "middle_click",
            "drag",
            "move_cursor",
            "scroll",
        ] {
            let err = controller
                .check_action_at(tool, &json!({"x": 100, "y": 200}), Some("s1"), 1_500)
                .unwrap_err();
            assert_eq!(
                err.reason,
                PreemptionReason::ReobserveRequiredAfterInterruption,
                "tool {tool} must require fresh observation"
            );
            assert_eq!(err.interruption_revision, 1);
            assert_eq!(err.cooldown_remaining_ms, 0);
        }

        // Fresh observation for session "s1" at revision 1 unblocks "s1" only.
        controller.record_observation(Some("s1"), rev);
        assert!(controller
            .check_action_at("click", &json!({"x": 100, "y": 200}), Some("s1"), 1_500)
            .is_ok());
        assert_eq!(
            controller
                .check_action_at("click", &json!({"x": 100, "y": 200}), Some("s2"), 1_500)
                .unwrap_err()
                .reason,
            PreemptionReason::ReobserveRequiredAfterInterruption
        );
        // Supplying an explicitly stale interruption_revision still fails closed.
        assert_eq!(
            controller
                .check_action_at(
                    "click",
                    &json!({"x": 100, "y": 200, "interruption_revision": 0}),
                    Some("s1"),
                    1_500
                )
                .unwrap_err()
                .reason,
            PreemptionReason::ReobserveRequiredAfterInterruption
        );
    }

    #[test]
    fn double_escape_ignores_autorepeat_latches_abort_and_invokes_release_hook() {
        let release_calls = Arc::new(AtomicUsize::new(0));
        let hook_counter = release_calls.clone();
        let controller = PreemptionController::new(
            PreemptionConfig::default(),
            Some(Arc::new(move || {
                hook_counter.fetch_add(1, Ordering::SeqCst);
            })),
        );

        // First physical Escape key-down at t=1000.
        let first = controller.record_physical_event(PhysicalInputEvent {
            kind: PhysicalEventKind::KeyDown {
                keycode: MACOS_KEYCODE_ESCAPE,
                is_autorepeat: false,
            },
            source_user_data: 0,
            timestamp_ms: 1_000,
        });
        assert_eq!(
            first,
            InputObservationOutcome::HumanInterrupted {
                interruption_revision: 1,
                interruption_kind: InterruptionKind::Keyboard,
                double_escape_abort: false,
            }
        );

        // Auto-repeat Escape within window MUST NOT trigger double-Escape abort.
        let repeat = controller.record_physical_event(PhysicalInputEvent {
            kind: PhysicalEventKind::KeyDown {
                keycode: MACOS_KEYCODE_ESCAPE,
                is_autorepeat: true,
            },
            source_user_data: 0,
            timestamp_ms: 1_080,
        });
        assert_eq!(
            repeat,
            InputObservationOutcome::HumanInterrupted {
                interruption_revision: 2,
                interruption_kind: InterruptionKind::Keyboard,
                double_escape_abort: false,
            }
        );
        assert!(!controller.is_abort_latched());
        assert_eq!(release_calls.load(Ordering::SeqCst), 0);

        // Second non-repeat physical Escape within 400ms (1350 - 1000 = 350ms)
        // triggers double-Escape abort and calls the release hook immediately.
        let second = controller.record_physical_event(PhysicalInputEvent {
            kind: PhysicalEventKind::KeyDown {
                keycode: MACOS_KEYCODE_ESCAPE,
                is_autorepeat: false,
            },
            source_user_data: 0,
            timestamp_ms: 1_350,
        });
        assert_eq!(
            second,
            InputObservationOutcome::HumanInterrupted {
                interruption_revision: 3,
                interruption_kind: InterruptionKind::DoubleEscape,
                double_escape_abort: true,
            }
        );
        assert!(controller.is_abort_latched());
        assert_eq!(release_calls.load(Ordering::SeqCst), 1);

        // Even long after cooldown expires, abort remains latched until cleared.
        let err = controller
            .check_action_at("click", &json!({"x": 10, "y": 10}), Some("s1"), 9_000)
            .unwrap_err();
        assert_eq!(err.reason, PreemptionReason::DoubleEscapeAbort);
        assert_eq!(err.interruption_kind, InterruptionKind::DoubleEscape);
        assert_eq!(err.interruption_revision, 3);

        // Clearing abort unlatches it, while still requiring fresh observation
        // at interruption_revision=3 before coordinate actions resume.
        controller.configure(PreemptionConfigPatch {
            clear_abort: true,
            ..Default::default()
        });
        assert!(!controller.is_abort_latched());
        let err = controller
            .check_action_at("click", &json!({"x": 10, "y": 10}), Some("s1"), 9_000)
            .unwrap_err();
        assert_eq!(
            err.reason,
            PreemptionReason::ReobserveRequiredAfterInterruption
        );
        controller.record_observation(Some("s1"), 3);
        assert!(controller
            .check_action_at("click", &json!({"x": 10, "y": 10}), Some("s1"), 9_000)
            .is_ok());
    }

    #[test]
    fn double_escape_outside_window_or_broken_by_other_key_does_not_abort() {
        let controller = PreemptionController::default();

        controller.record_physical_event(PhysicalInputEvent {
            kind: PhysicalEventKind::KeyDown {
                keycode: MACOS_KEYCODE_ESCAPE,
                is_autorepeat: false,
            },
            source_user_data: 0,
            timestamp_ms: 1_000,
        });
        // Outside 400ms window (1450 - 1000 = 450ms).
        controller.record_physical_event(PhysicalInputEvent {
            kind: PhysicalEventKind::KeyDown {
                keycode: MACOS_KEYCODE_ESCAPE,
                is_autorepeat: false,
            },
            source_user_data: 0,
            timestamp_ms: 1_450,
        });
        assert!(!controller.is_abort_latched());

        // Broken by another key-down before second Escape.
        controller.record_physical_event(PhysicalInputEvent {
            kind: PhysicalEventKind::KeyDown {
                keycode: 0, // 'a'
                is_autorepeat: false,
            },
            source_user_data: 0,
            timestamp_ms: 1_500,
        });
        controller.record_physical_event(PhysicalInputEvent {
            kind: PhysicalEventKind::KeyDown {
                keycode: MACOS_KEYCODE_ESCAPE,
                is_autorepeat: false,
            },
            source_user_data: 0,
            timestamp_ms: 1_550,
        });
        assert!(!controller.is_abort_latched());
    }
}
