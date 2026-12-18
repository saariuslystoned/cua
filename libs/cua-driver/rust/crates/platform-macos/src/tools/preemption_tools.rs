//! MCP tools for inspecting and configuring macOS human preemption and
//! double-Escape abort state (`get_preemption_state`, `configure_preemption`).

use std::sync::{Arc, OnceLock};

use async_trait::async_trait;
use cua_driver_core::{
    preemption::{
        PreemptionConfigPatch, PreemptionGuard, MAX_DOUBLE_ESCAPE_WINDOW_MS, MAX_QUIET_MS,
        MIN_DOUBLE_ESCAPE_WINDOW_MS,
    },
    protocol::ToolResult,
    tool::{Tool, ToolDef},
    tool_schema::session_schema,
};
use serde_json::{json, Value};

use crate::input::preemption::MacosPreemptionWatcher;

fn preemption_state_json(watcher: &MacosPreemptionWatcher, session_key: Option<&str>) -> Value {
    let snap = watcher.controller().state_snapshot(session_key);
    let watcher_status = watcher.watcher_status();
    let held_inputs = watcher.held_inputs();
    let last_release_receipt = watcher.last_release_receipt();
    json!({
        "interruption_revision": snap.interruption_revision,
        "observed_interruption_revision": snap.observed_interruption_revision,
        "reobserve_required": snap.reobserve_required,
        "abort_latched": snap.abort_latched,
        "last_interruption_kind": snap.last_interruption_kind.map(|k| k.as_str()),
        "cooldown_remaining_ms": snap.cooldown_remaining_ms,
        "pointer_cooldown_remaining_ms": snap.pointer_cooldown_remaining_ms,
        "keyboard_cooldown_remaining_ms": snap.keyboard_cooldown_remaining_ms,
        "click_cooldown_remaining_ms": snap.click_cooldown_remaining_ms,
        "active_batches": snap.active_batches,
        "config": snap.config,
        "watcher": watcher_status,
        "held_inputs": held_inputs,
        "last_release_receipt": last_release_receipt,
    })
}

fn parse_optional_u64(
    args: &Value,
    field: &str,
    min: u64,
    max: u64,
) -> Result<Option<u64>, ToolResult> {
    match args.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let Some(n) = value.as_u64() else {
                return Err(ToolResult::error(format!(
                    "configure_preemption: `{field}` must be a non-negative integer in [{min}, {max}]."
                ))
                .with_structured(json!({
                    "status": "refused",
                    "code": "invalid_arguments",
                    "field": field,
                    "detail": format!("expected integer in [{min}, {max}]"),
                })));
            };
            if n < min || n > max {
                return Err(ToolResult::error(format!(
                    "configure_preemption: `{field}` value {n} is out of range [{min}, {max}]."
                ))
                .with_structured(json!({
                    "status": "refused",
                    "code": "invalid_arguments",
                    "field": field,
                    "detail": format!("value {n} is outside [{min}, {max}]"),
                })));
            }
            Ok(Some(n))
        }
    }
}

/// Read-only inspection tool reporting current preemption revision, active
/// quiet cooldowns, observation-gate status, abort latch, and EventTap health.
pub struct GetPreemptionStateTool {
    watcher: Arc<MacosPreemptionWatcher>,
}

impl GetPreemptionStateTool {
    pub fn new(watcher: Arc<MacosPreemptionWatcher>) -> Self {
        Self { watcher }
    }
}

static GET_PREEMPTION_DEF: OnceLock<ToolDef> = OnceLock::new();

#[async_trait]
impl Tool for GetPreemptionStateTool {
    fn def(&self) -> &ToolDef {
        GET_PREEMPTION_DEF.get_or_init(|| ToolDef {
            name: "get_preemption_state".into(),
            description: "Report the current human-preemption and double-Escape abort state: \
                `interruption_revision`, `observed_interruption_revision`, `reobserve_required`, \
                `abort_latched`, independent pointer/keyboard/click cooldowns, configured timers, \
                passive `CGEventTap` watcher diagnostics, tracked held inputs, and the latest \
                held-input release receipt."
                .into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "session": session_schema()
                },
                "additionalProperties": false
            }),
            read_only: true,
            destructive: false,
            idempotent: true,
            open_world: false,
        })
    }

    async fn invoke(&self, args: Value) -> ToolResult {
        let session_key = args.get("_session_id").and_then(Value::as_str);
        let payload = preemption_state_json(&self.watcher, session_key);
        let rev = payload["interruption_revision"].as_u64().unwrap_or(0);
        let abort_latched = payload["abort_latched"].as_bool().unwrap_or(false);
        let cooldown = payload["cooldown_remaining_ms"].as_u64().unwrap_or(0);
        ToolResult::text(format!(
            "preemption: revision={rev} abort_latched={abort_latched} cooldown_remaining_ms={cooldown}"
        ))
        .with_structured(payload)
    }
}

/// Configuration tool allowing runtime tuning of independent quiet-period
/// cooldowns, `double_escape_window_ms`, and explicit `clear_abort: true`.
pub struct ConfigurePreemptionTool {
    watcher: Arc<MacosPreemptionWatcher>,
}

impl ConfigurePreemptionTool {
    pub fn new(watcher: Arc<MacosPreemptionWatcher>) -> Self {
        Self { watcher }
    }
}

static CONFIGURE_PREEMPTION_DEF: OnceLock<ToolDef> = OnceLock::new();

#[async_trait]
impl Tool for ConfigurePreemptionTool {
    fn def(&self) -> &ToolDef {
        CONFIGURE_PREEMPTION_DEF.get_or_init(|| ToolDef {
            name: "configure_preemption".into(),
            description: "Configure human-preemption quiet-period cooldowns \
                (`pointer_quiet_ms`, `keyboard_quiet_ms`, `click_quiet_ms`), \
                `double_escape_window_ms`, or clear a latched double-Escape abort \
                (`clear_abort: true`). Clearing an abort preserves the monotonic \
                `interruption_revision` so coordinate actions still require a fresh \
                post-interruption observation."
                .into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "pointer_quiet_ms": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": MAX_QUIET_MS,
                        "description": "Quiet-period cooldown in milliseconds after physical pointer motion (default 350)."
                    },
                    "keyboard_quiet_ms": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": MAX_QUIET_MS,
                        "description": "Quiet-period cooldown in milliseconds after physical keyboard input (default 500)."
                    },
                    "click_quiet_ms": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": MAX_QUIET_MS,
                        "description": "Quiet-period cooldown in milliseconds after physical mouse click or scroll (default 500)."
                    },
                    "double_escape_window_ms": {
                        "type": "integer",
                        "minimum": MIN_DOUBLE_ESCAPE_WINDOW_MS,
                        "maximum": MAX_DOUBLE_ESCAPE_WINDOW_MS,
                        "description": "Maximum interval in milliseconds between two physical Escape key-downs to trigger abort (default 400)."
                    },
                    "clear_abort": {
                        "type": "boolean",
                        "description": "When true, unlatches an active double-Escape abort state."
                    },
                    "session": session_schema()
                },
                "additionalProperties": false
            }),
            read_only: false,
            destructive: false,
            idempotent: true,
            open_world: false,
        })
    }

    async fn invoke(&self, args: Value) -> ToolResult {
        let pointer_quiet_ms = match parse_optional_u64(&args, "pointer_quiet_ms", 0, MAX_QUIET_MS)
        {
            Ok(v) => v,
            Err(err) => return err,
        };
        let keyboard_quiet_ms =
            match parse_optional_u64(&args, "keyboard_quiet_ms", 0, MAX_QUIET_MS) {
                Ok(v) => v,
                Err(err) => return err,
            };
        let click_quiet_ms = match parse_optional_u64(&args, "click_quiet_ms", 0, MAX_QUIET_MS) {
            Ok(v) => v,
            Err(err) => return err,
        };
        let double_escape_window_ms = match parse_optional_u64(
            &args,
            "double_escape_window_ms",
            MIN_DOUBLE_ESCAPE_WINDOW_MS,
            MAX_DOUBLE_ESCAPE_WINDOW_MS,
        ) {
            Ok(v) => v,
            Err(err) => return err,
        };
        let clear_abort = match args.get("clear_abort") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            Some(_) => {
                return ToolResult::error("configure_preemption: `clear_abort` must be a boolean.")
                    .with_structured(json!({
                        "status": "refused",
                        "code": "invalid_arguments",
                        "field": "clear_abort",
                        "detail": "expected boolean",
                    }));
            }
        };

        let _updated = self.watcher.controller().configure(PreemptionConfigPatch {
            pointer_quiet_ms,
            keyboard_quiet_ms,
            click_quiet_ms,
            double_escape_window_ms,
            clear_abort,
        });

        let session_key = args.get("_session_id").and_then(Value::as_str);
        let payload = preemption_state_json(&self.watcher, session_key);
        ToolResult::text(format!(
            "preemption configured: pointer_quiet_ms={} keyboard_quiet_ms={} click_quiet_ms={} double_escape_window_ms={} abort_latched={}",
            payload["config"]["pointer_quiet_ms"],
            payload["config"]["keyboard_quiet_ms"],
            payload["config"]["click_quiet_ms"],
            payload["config"]["double_escape_window_ms"],
            payload["abort_latched"],
        ))
        .with_structured(payload)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::held_inputs::{
        HeldInputsTracker, HeldModifierKey, HeldMouseButton, ReleasedInputsReceipt,
        SyntheticReleasePoster,
    };
    use crate::input::preemption::{
        classify_cg_event_fields, K_CG_EVENT_KEY_DOWN, MACOS_KEYCODE_ESCAPE,
    };
    use cua_driver_core::preemption::{PreemptionConfig, AGENT_EVENT_SOURCE_USER_DATA};

    struct NoopPoster;
    impl SyntheticReleasePoster for NoopPoster {
        fn post_mouse_up(
            &self,
            _button: HeldMouseButton,
            _point: Option<(f64, f64)>,
            _source_user_data: i64,
        ) -> bool {
            true
        }
        fn post_modifier_up(&self, _modifier: HeldModifierKey, _source_user_data: i64) -> bool {
            true
        }
        fn post_clear_flags(&self, _source_user_data: i64) -> bool {
            true
        }
    }

    #[tokio::test]
    async fn get_and_configure_preemption_tools_tune_cooldowns_and_clear_abort() {
        let tracker = Arc::new(HeldInputsTracker::new());
        tracker.mark_mouse_button_down(HeldMouseButton::Center, Some((5.0, 6.0)));
        tracker.mark_modifier_down(HeldModifierKey::Option);
        let tracker_cb = tracker.clone();
        let watcher = MacosPreemptionWatcher::new_for_test(
            PreemptionConfig::default(),
            Arc::new(move || -> ReleasedInputsReceipt { tracker_cb.release_all_with(&NoopPoster) }),
        );

        let get_tool = GetPreemptionStateTool::new(watcher.clone());
        let cfg_tool = ConfigurePreemptionTool::new(watcher.clone());

        let initial = get_tool.invoke(json!({"_session_id": "s1"})).await;
        assert_ne!(initial.is_error, Some(true));
        let initial_json = initial.structured_content.unwrap();
        assert_eq!(initial_json["interruption_revision"], 0);
        assert_eq!(initial_json["config"]["pointer_quiet_ms"], 350);
        assert_eq!(initial_json["config"]["keyboard_quiet_ms"], 500);
        assert_eq!(initial_json["config"]["click_quiet_ms"], 500);
        assert_eq!(initial_json["config"]["double_escape_window_ms"], 400);

        // Trigger double-Escape abort.
        watcher.observe_physical_event(
            classify_cg_event_fields(
                K_CG_EVENT_KEY_DOWN,
                i64::from(MACOS_KEYCODE_ESCAPE),
                0,
                0,
                1_000,
            )
            .unwrap(),
        );
        watcher.observe_physical_event(
            classify_cg_event_fields(
                K_CG_EVENT_KEY_DOWN,
                i64::from(MACOS_KEYCODE_ESCAPE),
                0,
                0,
                1_200,
            )
            .unwrap(),
        );

        let aborted = get_tool.invoke(json!({"_session_id": "s1"})).await;
        let aborted_json = aborted.structured_content.unwrap();
        assert_eq!(aborted_json["abort_latched"], true);
        assert_eq!(
            aborted_json["last_release_receipt"]["event_source_user_data"],
            AGENT_EVENT_SOURCE_USER_DATA
        );
        assert_eq!(
            aborted_json["last_release_receipt"]["released_buttons"],
            json!(["center"])
        );
        assert_eq!(
            aborted_json["last_release_receipt"]["released_modifiers"],
            json!(["option"])
        );

        // Tune all timers and clear abort via configure_preemption.
        let updated = cfg_tool
            .invoke(json!({
                "_session_id": "s1",
                "pointer_quiet_ms": 200,
                "keyboard_quiet_ms": 600,
                "click_quiet_ms": 750,
                "double_escape_window_ms": 300,
                "clear_abort": true,
            }))
            .await;
        assert_ne!(updated.is_error, Some(true));
        let updated_json = updated.structured_content.unwrap();
        assert_eq!(updated_json["abort_latched"], false);
        assert_eq!(updated_json["reobserve_required"], true);
        assert_eq!(updated_json["config"]["pointer_quiet_ms"], 200);
        assert_eq!(updated_json["config"]["keyboard_quiet_ms"], 600);
        assert_eq!(updated_json["config"]["click_quiet_ms"], 750);
        assert_eq!(updated_json["config"]["double_escape_window_ms"], 300);

        // Out-of-range configuration fails closed with invalid_arguments.
        let invalid = cfg_tool
            .invoke(json!({"double_escape_window_ms": 10}))
            .await;
        assert_eq!(invalid.is_error, Some(true));
        assert_eq!(
            invalid.structured_content.unwrap()["code"],
            "invalid_arguments"
        );
    }
}
