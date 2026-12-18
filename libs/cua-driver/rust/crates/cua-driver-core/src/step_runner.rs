//! Preemption-aware sequential batch runner (`run_steps`).
//!
//! Executes an ordered sequence of registered tool calls through the canonical
//! [`crate::tool::ToolRegistry`] dispatch path, checking the active
//! [`crate::preemption::PreemptionGuard`] immediately before every step (and
//! during inter-step delays) so human physical input or a double-Escape abort
//! halts queued actions cleanly with a structured NACK payload.

use std::sync::OnceLock;
use std::time::Duration;

use async_trait::async_trait;
use serde_json::{json, Map, Value};

use crate::preemption::PreemptionNack;
use crate::protocol::{Content, ToolResult};
use crate::recording_tools::ReplayRegistrySlot;
use crate::tool::{Tool, ToolDef};
use crate::tool_args::ArgsExt;
use crate::tool_schema::session_schema;

const MAX_STEP_DELAY_MS: u64 = 10_000;
const DELAY_POLL_SLICE_MS: u64 = 20;

/// MCP tool executing a bounded sequence of actions with pre-step human
/// preemption and double-Escape abort gating.
pub struct RunStepsTool {
    registry: ReplayRegistrySlot,
}

impl RunStepsTool {
    pub fn new(registry: ReplayRegistrySlot) -> Self {
        Self { registry }
    }
}

static RUN_STEPS_DEF: OnceLock<ToolDef> = OnceLock::new();

#[derive(Debug)]
struct ParsedStep {
    tool: String,
    arguments: Map<String, Value>,
    delay_ms: u64,
}

fn parse_steps(args: &Value) -> Result<Vec<ParsedStep>, ToolResult> {
    let Some(raw_steps) = args.get("steps").and_then(Value::as_array) else {
        return Err(
            ToolResult::error("run_steps: missing required array field `steps`.").with_structured(
                json!({
                    "status": "refused",
                    "code": "invalid_arguments",
                    "detail": "steps must be an array of step objects",
                }),
            ),
        );
    };

    let mut steps = Vec::with_capacity(raw_steps.len());
    for (idx, item) in raw_steps.iter().enumerate() {
        let Some(obj) = item.as_object() else {
            return Err(ToolResult::error(format!(
                "run_steps: steps[{idx}] must be a JSON object."
            ))
            .with_structured(json!({
                "status": "refused",
                "code": "invalid_arguments",
                "detail": format!("steps[{idx}] must be a JSON object"),
            })));
        };
        let Some(tool) = obj
            .get("tool")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty())
        else {
            return Err(ToolResult::error(format!(
                "run_steps: steps[{idx}].tool must be a non-empty string."
            ))
            .with_structured(json!({
                "status": "refused",
                "code": "invalid_arguments",
                "detail": format!("steps[{idx}].tool must be a non-empty string"),
            })));
        };
        if tool == "run_steps" {
            return Err(ToolResult::error(format!(
                "run_steps: nested run_steps at steps[{idx}] is not permitted."
            ))
            .with_structured(json!({
                "status": "refused",
                "code": "invalid_arguments",
                "detail": "nested run_steps is not permitted",
            })));
        }
        let arguments = match obj.get("arguments") {
            None | Some(Value::Null) => Map::new(),
            Some(Value::Object(map)) => map.clone(),
            Some(_) => {
                return Err(ToolResult::error(format!(
                    "run_steps: steps[{idx}].arguments must be a JSON object."
                ))
                .with_structured(json!({
                    "status": "refused",
                    "code": "invalid_arguments",
                    "detail": format!("steps[{idx}].arguments must be a JSON object"),
                })));
            }
        };
        let delay_ms = obj
            .get("delay_ms")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            .min(MAX_STEP_DELAY_MS);
        steps.push(ParsedStep {
            tool: tool.to_owned(),
            arguments,
            delay_ms,
        });
    }
    Ok(steps)
}

fn summarize_step_result(index: usize, tool: &str, result: &ToolResult) -> Value {
    let text = result.content.iter().find_map(|c| match c {
        Content::Text { text, .. } => Some(text.clone()),
        _ => None,
    });
    let mut entry = json!({
        "step": index,
        "tool": tool,
        "is_error": result.is_error == Some(true),
    });
    if let Some(text) = text {
        entry["text"] = Value::String(text);
    }
    if let Some(structured) = result.structured_content.as_ref() {
        entry["structured"] = structured.clone();
    }
    entry
}

fn is_preemption_reason(reason: &str) -> bool {
    matches!(
        reason,
        "human_preempted" | "reobserve_required_after_interruption" | "double_escape_abort"
    )
}

fn batch_nack_result(
    nack: &PreemptionNack,
    total_steps: usize,
    results: Vec<Value>,
) -> ToolResult {
    let mut result = nack.to_tool_result("run_steps");
    if let Some(Value::Object(map)) = result.structured_content.as_mut() {
        let remaining = match nack.halted_at_step {
            Some(step_index) => total_steps.saturating_sub(step_index),
            None => total_steps.saturating_sub(nack.completed_steps),
        };
        map.insert("total_steps".to_owned(), json!(total_steps));
        map.insert("remaining_steps".to_owned(), json!(remaining));
        map.insert("results".to_owned(), Value::Array(results));
    }
    result
}

#[async_trait]
impl Tool for RunStepsTool {
    fn def(&self) -> &ToolDef {
        RUN_STEPS_DEF.get_or_init(|| ToolDef {
            name: "run_steps".into(),
            description: "Execute an ordered batch of registered tool steps sequentially through \
                the canonical dispatch boundary. Immediately halts queued steps before the next \
                step executes if physical human input triggers preemption or if a double-Escape \
                hardware abort latches, returning a structured NACK payload with \
                `reason`, `interruption_revision`, `interruption_kind`, `cooldown_remaining_ms`, \
                `completed_steps`, and `halted_at_step`."
                .into(),
            input_schema: json!({
                "type": "object",
                "required": ["steps"],
                "properties": {
                    "steps": {
                        "type": "array",
                        "description": "Ordered sequence of tool invocations to execute.",
                        "items": {
                            "type": "object",
                            "required": ["tool"],
                            "properties": {
                                "tool": {
                                    "type": "string",
                                    "description": "Registered tool name to invoke."
                                },
                                "arguments": {
                                    "type": "object",
                                    "description": "Arguments JSON object passed to the step tool (default {})."
                                },
                                "delay_ms": {
                                    "type": "integer",
                                    "minimum": 0,
                                    "maximum": 10000,
                                    "description": "Optional delay in milliseconds after this step completes (default 0)."
                                }
                            },
                            "additionalProperties": false
                        }
                    },
                    "stop_on_error": {
                        "type": "boolean",
                        "default": true,
                        "description": "Stop on the first step that returns a tool error (default true). Human preemption and double-Escape abort always halt."
                    },
                    "interruption_revision": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Optional observed interruption_revision forwarded to steps that omit their own."
                    },
                    "session": session_schema()
                },
                "additionalProperties": false
            }),
            read_only: false,
            destructive: false,
            idempotent: false,
            open_world: false,
        })
    }

    async fn invoke(&self, args: Value) -> ToolResult {
        let steps = match parse_steps(&args) {
            Ok(steps) => steps,
            Err(err) => return err,
        };
        let stop_on_error = args.bool_or("stop_on_error", true);
        // `ToolRegistry::invoke_authorized` saves the caller's unprefixed public
        // session label in `_public_session_label` before namespacing `session`
        // with `__cua_runtime_<id>:`. Forward the unprefixed public label to
        // nested `registry.invoke` calls so session-bound authorization contexts
        // match `context.public_session()` cleanly.
        let top_public_session = args
            .get("_public_session_label")
            .and_then(Value::as_str)
            .or_else(|| {
                args.get("session")
                    .and_then(Value::as_str)
                    .filter(|s| !s.starts_with("__cua_runtime_"))
            })
            .map(str::to_owned);
        let runtime_session = args
            .get("_session_id")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let top_interruption_revision = args.get("interruption_revision").and_then(Value::as_u64);

        let registry = {
            let guard = self
                .registry
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.upgrade()
        };
        let Some(registry) = registry else {
            return ToolResult::error(
                "run_steps: internal registry reference is unavailable (init_self_weak not called).",
            )
            .with_structured(json!({
                "status": "refused",
                "code": "registry_unavailable",
            }));
        };

        let preemption_guard = registry.preemption_guard();
        let _batch_guard = preemption_guard.as_ref().map(|g| g.enter_batch());
        let batch_start_revision = preemption_guard
            .as_ref()
            .map_or(0, |g| g.interruption_revision());

        let total_steps = steps.len();
        let mut completed_steps: usize = 0;
        let mut results: Vec<Value> = Vec::with_capacity(total_steps);

        if total_steps == 0 {
            if let Some(guard) = preemption_guard.as_ref() {
                if guard.is_abort_latched() {
                    let nack = PreemptionNack {
                        reason: crate::preemption::PreemptionReason::DoubleEscapeAbort,
                        interruption_revision: guard.interruption_revision(),
                        interruption_kind: crate::preemption::InterruptionKind::DoubleEscape,
                        cooldown_remaining_ms: 0,
                        completed_steps: 0,
                        halted_at_step: None,
                    };
                    return batch_nack_result(&nack, 0, results);
                }
            }
        }

        for (idx, step) in steps.into_iter().enumerate() {
            let mut step_args = step.arguments;
            if let Some(session) = top_public_session.as_ref() {
                step_args
                    .entry("session".to_owned())
                    .or_insert_with(|| Value::String(session.clone()));
            }
            if let Some(rev) = top_interruption_revision {
                step_args
                    .entry("interruption_revision".to_owned())
                    .or_insert_with(|| json!(rev));
            }
            let step_args_val = Value::Object(step_args);

            // Check preemption/abort immediately before dispatching each step.
            if let Some(guard) = preemption_guard.as_ref() {
                if let Err(nack) = guard.check_batch_step(
                    &step.tool,
                    &step_args_val,
                    runtime_session.as_deref(),
                    batch_start_revision,
                    completed_steps,
                    idx,
                ) {
                    return batch_nack_result(&nack, total_steps, results);
                }
            }

            let step_result = registry.invoke(&step.tool, step_args_val).await;

            // If the nested step itself returned a preemption NACK, halt the
            // batch immediately and preserve the canonical batch NACK shape.
            if step_result.is_error == Some(true) {
                if let Some(structured) = step_result.structured_content.as_ref() {
                    if let Some(reason_str) = structured
                        .get("reason")
                        .or_else(|| structured.get("code"))
                        .and_then(Value::as_str)
                        .filter(|r| is_preemption_reason(r))
                    {
                        let mut merged = structured.clone();
                        if let Some(map) = merged.as_object_mut() {
                            map.insert("completed_steps".to_owned(), json!(completed_steps));
                            map.insert("halted_at_step".to_owned(), json!(idx));
                            map.insert("total_steps".to_owned(), json!(total_steps));
                            map.insert(
                                "remaining_steps".to_owned(),
                                json!(total_steps.saturating_sub(idx)),
                            );
                            map.insert("results".to_owned(), Value::Array(results));
                        }
                        return ToolResult::error(format!(
                            "run_steps halted at step {idx} ({reason_str}) after {completed_steps}/{total_steps} steps"
                        ))
                        .with_structured(merged);
                    }
                }
            }

            let errored = step_result.is_error == Some(true);
            results.push(summarize_step_result(idx, &step.tool, &step_result));

            if errored {
                if stop_on_error {
                    return ToolResult::error(format!(
                        "run_steps stopped at step {idx} ({}): step returned an error",
                        step.tool
                    ))
                    .with_structured(json!({
                        "status": "error",
                        "code": "step_failed",
                        "completed_steps": completed_steps,
                        "halted_at_step": idx,
                        "total_steps": total_steps,
                        "remaining_steps": total_steps.saturating_sub(idx),
                        "interruption_revision": preemption_guard.as_ref().map_or(0, |g| g.interruption_revision()),
                        "results": results,
                    }));
                }
            } else {
                completed_steps += 1;
            }

            // Sleep between steps in short slices so physical human input or
            // double-Escape aborts wake the loop without blocking.
            if step.delay_ms > 0 && idx + 1 < total_steps {
                let mut remaining_ms = step.delay_ms;
                while remaining_ms > 0 {
                    if let Some(guard) = preemption_guard.as_ref() {
                        if guard.is_abort_latched()
                            || guard.interruption_revision() > batch_start_revision
                        {
                            break;
                        }
                    }
                    let slice = remaining_ms.min(DELAY_POLL_SLICE_MS);
                    tokio::time::sleep(Duration::from_millis(slice)).await;
                    remaining_ms -= slice;
                }
            }
        }

        let current_rev = preemption_guard
            .as_ref()
            .map_or(0, |g| g.interruption_revision());
        ToolResult::text(format!(
            "Completed {completed_steps}/{total_steps} steps (interruption_revision={current_rev})."
        ))
        .with_structured(json!({
            "status": "completed",
            "completed_steps": completed_steps,
            "total_steps": total_steps,
            "halted_at_step": Value::Null,
            "interruption_revision": current_rev,
            "results": results,
        }))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    use async_trait::async_trait;
    use serde_json::{json, Value};

    use crate::authorization::PermissionMode;
    use crate::preemption::{
        monotonic_now_ms, InterruptionKind, PhysicalEventKind, PhysicalInputEvent,
        PreemptionConfig, PreemptionConfigPatch, PreemptionController, PreemptionGuard,
        AGENT_EVENT_SOURCE_USER_DATA, MACOS_KEYCODE_ESCAPE,
    };
    use crate::protocol::ToolResult;
    use crate::session_authorization::{
        DelegatedSessionRequest, EffectiveAuthorizationContext, SessionAuthorizationRegistry,
        SessionModeCeiling,
    };
    use crate::tool::{Tool, ToolDef, ToolRegistry};
    use std::time::Duration;

    struct StubActionTool {
        def: ToolDef,
        calls: Arc<AtomicUsize>,
        on_invoke: Option<Arc<dyn Fn(usize) + Send + Sync>>,
    }

    impl StubActionTool {
        fn new(
            name: &str,
            read_only: bool,
            calls: Arc<AtomicUsize>,
            on_invoke: Option<Arc<dyn Fn(usize) + Send + Sync>>,
        ) -> Self {
            Self {
                def: ToolDef {
                    name: name.to_owned(),
                    description: format!("stub {name}"),
                    input_schema: json!({"type": "object", "properties": {}}),
                    read_only,
                    destructive: false,
                    idempotent: read_only,
                    open_world: false,
                },
                calls,
                on_invoke,
            }
        }
    }

    #[async_trait]
    impl Tool for StubActionTool {
        fn def(&self) -> &ToolDef {
            &self.def
        }

        async fn invoke(&self, _args: Value) -> ToolResult {
            let n = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
            if let Some(cb) = self.on_invoke.as_ref() {
                cb(n);
            }
            if self.def.name == "get_window_state" {
                ToolResult::text("observed").with_structured(json!({
                    "pid": 42,
                    "window_id": 7,
                }))
            } else if self.def.name == "get_desktop_state" {
                ToolResult::text("observed desktop").with_structured(json!({
                    "platform": "macos",
                    "display": "main",
                    "screenshot_width": 1440,
                    "screenshot_height": 900,
                    "screen_width": 1440,
                    "screen_height": 900,
                    "scale_factor": 2.0,
                    "screenshot_mime_type": "image/png"
                }))
            } else {
                ToolResult::text(format!("executed {} #{n}", self.def.name))
                    .with_structured(json!({
                        "status": "ok",
                        "tool": self.def.name,
                        "delivery": "delivered",
                    }))
            }
        }
    }

    fn unrestricted_context() -> Arc<EffectiveAuthorizationContext> {
        let ceiling = SessionModeCeiling::for_trusted_sessions(
            [PermissionMode::Unrestricted],
            true,
            Duration::from_secs(60),
            Duration::from_secs(30),
        )
        .unwrap();
        SessionAuthorizationRegistry::with_ceiling(ceiling)
            .compatibility_context(PermissionMode::Unrestricted, None)
            .unwrap()
    }

    #[tokio::test]
    async fn mid_batch_human_preemption_halts_remaining_steps_with_structured_nack() {
        let controller = Arc::new(PreemptionController::new(
            PreemptionConfig {
                pointer_quiet_ms: 5_000,
                keyboard_quiet_ms: 5_000,
                click_quiet_ms: 5_000,
                double_escape_window_ms: 400,
            },
            None,
        ));
        let click_calls = Arc::new(AtomicUsize::new(0));
        let trigger_controller = controller.clone();

        let mut registry = ToolRegistry::new();
        registry.set_preemption_guard(controller.clone());
        registry.register_step_runner_tool();
        registry.register(Box::new(StubActionTool::new(
            "click",
            false,
            click_calls.clone(),
            Some(Arc::new(move |call_no| {
                if call_no == 1 {
                    // Synthetic tagged agent event must NOT preempt.
                    trigger_controller.record_physical_event(PhysicalInputEvent {
                        kind: PhysicalEventKind::PointerMove,
                        source_user_data: AGENT_EVENT_SOURCE_USER_DATA,
                        timestamp_ms: monotonic_now_ms(),
                    });
                } else if call_no == 2 {
                    // Untagged human physical pointer motion preempts step 2.
                    trigger_controller.record_physical_event(PhysicalInputEvent {
                        kind: PhysicalEventKind::PointerMove,
                        source_user_data: 0,
                        timestamp_ms: monotonic_now_ms(),
                    });
                }
            })),
        )));
        let registry = Arc::new(registry);
        registry.init_self_weak();

        let res = registry
            .invoke_with_context(
                "run_steps",
                json!({
                    "session": "batch-preempt",
                    "steps": [
                        { "tool": "click", "arguments": { "x": 10, "y": 10 } },
                        { "tool": "click", "arguments": { "x": 20, "y": 20 } },
                        { "tool": "click", "arguments": { "x": 30, "y": 30 } },
                        { "tool": "click", "arguments": { "x": 40, "y": 40 } }
                    ]
                }),
                unrestricted_context(),
            )
            .await;

        assert_eq!(res.is_error, Some(true));
        // Step 0 ran (tagged agent move ignored), step 1 ran (human move fired),
        // steps 2 & 3 were halted before execution.
        assert_eq!(click_calls.load(Ordering::SeqCst), 2);
        let structured = res.structured_content.expect("structured NACK");
        assert_eq!(structured["reason"], "human_preempted");
        assert_eq!(structured["code"], "human_preempted");
        assert_eq!(structured["interruption_revision"], 1);
        assert_eq!(structured["interruption_kind"], "pointer");
        assert!(structured["cooldown_remaining_ms"].as_u64().unwrap_or(0) > 0);
        assert_eq!(structured["completed_steps"], 2);
        assert_eq!(structured["halted_at_step"], 2);
        assert_eq!(structured["total_steps"], 4);
        assert_eq!(structured["remaining_steps"], 2);
    }

    #[tokio::test]
    async fn coordinate_action_fails_closed_until_get_window_state_records_new_revision() {
        let controller = Arc::new(PreemptionController::new(
            PreemptionConfig {
                pointer_quiet_ms: 0,
                keyboard_quiet_ms: 0,
                click_quiet_ms: 0,
                double_escape_window_ms: 400,
            },
            None,
        ));
        let click_calls = Arc::new(AtomicUsize::new(0));
        let obs_calls = Arc::new(AtomicUsize::new(0));

        let mut registry = ToolRegistry::new();
        registry.set_preemption_guard(controller.clone());
        registry.register(Box::new(StubActionTool::new(
            "click",
            false,
            click_calls.clone(),
            None,
        )));
        registry.register(Box::new(StubActionTool::new(
            "get_window_state",
            true,
            obs_calls.clone(),
            None,
        )));
        let registry = Arc::new(registry);
        registry.init_self_weak();

        // Trigger a physical human click (0ms cooldown so we test the
        // post-cooldown re-observation gate directly).
        controller.record_physical_event(PhysicalInputEvent {
            kind: PhysicalEventKind::ClickOrScroll,
            source_user_data: 0,
            timestamp_ms: monotonic_now_ms(),
        });
        assert_eq!(controller.interruption_revision(), 1);

        let ctx = unrestricted_context();

        // Coordinate click must fail closed before observation.
        let refused = registry
            .invoke_with_context(
                "click",
                json!({"session": "obs-gate", "x": 50, "y": 60}),
                ctx.clone(),
            )
            .await;
        assert_eq!(refused.is_error, Some(true));
        assert_eq!(click_calls.load(Ordering::SeqCst), 0);
        let refused_json = refused.structured_content.expect("structured refusal");
        assert_eq!(
            refused_json["reason"],
            "reobserve_required_after_interruption"
        );
        assert_eq!(refused_json["interruption_revision"], 1);
        assert_eq!(refused_json["interruption_kind"], "click");
        assert_eq!(refused_json["cooldown_remaining_ms"], 0);

        // Fresh observation records interruption_revision=1 and surfaces it.
        let obs = registry
            .invoke_with_context(
                "get_window_state",
                json!({"session": "obs-gate"}),
                ctx.clone(),
            )
            .await;
        assert_ne!(obs.is_error, Some(true));
        assert_eq!(obs_calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            obs.structured_content.as_ref().unwrap()["interruption_revision"],
            1
        );

        // Coordinate click now succeeds for the same session.
        let ok = registry
            .invoke_with_context(
                "click",
                json!({"session": "obs-gate", "x": 50, "y": 60}),
                ctx,
            )
            .await;
        assert_ne!(ok.is_error, Some(true));
        assert_eq!(click_calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn double_escape_mid_batch_latches_abort_releases_inputs_and_halts_batch() {
        let released = Arc::new(AtomicUsize::new(0));
        let released_cb = released.clone();
        let controller = Arc::new(PreemptionController::new(
            PreemptionConfig::default(),
            Some(Arc::new(move || {
                released_cb.fetch_add(1, Ordering::SeqCst);
            })),
        ));
        let click_calls = Arc::new(AtomicUsize::new(0));
        let abort_controller = controller.clone();

        let mut registry = ToolRegistry::new();
        registry.set_preemption_guard(controller.clone());
        registry.register_step_runner_tool();
        registry.register(Box::new(StubActionTool::new(
            "click",
            false,
            click_calls.clone(),
            Some(Arc::new(move |call_no| {
                if call_no == 1 {
                    let t = monotonic_now_ms();
                    abort_controller.record_physical_event(PhysicalInputEvent {
                        kind: PhysicalEventKind::KeyDown {
                            keycode: MACOS_KEYCODE_ESCAPE,
                            is_autorepeat: false,
                        },
                        source_user_data: 0,
                        timestamp_ms: t,
                    });
                    // Auto-repeat must not abort.
                    abort_controller.record_physical_event(PhysicalInputEvent {
                        kind: PhysicalEventKind::KeyDown {
                            keycode: MACOS_KEYCODE_ESCAPE,
                            is_autorepeat: true,
                        },
                        source_user_data: 0,
                        timestamp_ms: t + 50,
                    });
                    assert!(!abort_controller.is_abort_latched());
                    // Second real Escape within window latches abort.
                    abort_controller.record_physical_event(PhysicalInputEvent {
                        kind: PhysicalEventKind::KeyDown {
                            keycode: MACOS_KEYCODE_ESCAPE,
                            is_autorepeat: false,
                        },
                        source_user_data: 0,
                        timestamp_ms: t + 120,
                    });
                }
            })),
        )));
        let registry = Arc::new(registry);
        registry.init_self_weak();

        let ctx = unrestricted_context();
        let res = registry
            .invoke_with_context(
                "run_steps",
                json!({
                    "session": "abort-batch",
                    "steps": [
                        { "tool": "click", "arguments": { "x": 10, "y": 10 } },
                        { "tool": "click", "arguments": { "x": 20, "y": 20 } }
                    ]
                }),
                ctx.clone(),
            )
            .await;

        assert_eq!(res.is_error, Some(true));
        assert_eq!(click_calls.load(Ordering::SeqCst), 1);
        assert_eq!(released.load(Ordering::SeqCst), 1);
        let structured = res.structured_content.expect("abort NACK");
        assert_eq!(structured["reason"], "double_escape_abort");
        assert_eq!(structured["interruption_kind"], InterruptionKind::DoubleEscape.as_str());
        assert_eq!(structured["completed_steps"], 1);
        assert_eq!(structured["halted_at_step"], 1);

        // Subsequent calls remain latched until clear_abort.
        let blocked = registry
            .invoke_with_context(
                "click",
                json!({"session": "abort-batch", "x": 1, "y": 1}),
                ctx,
            )
            .await;
        assert_eq!(blocked.is_error, Some(true));
        assert_eq!(
            blocked.structured_content.unwrap()["reason"],
            "double_escape_abort"
        );

        controller.configure(PreemptionConfigPatch {
            clear_abort: true,
            ..Default::default()
        });
        assert!(!controller.is_abort_latched());
    }

    #[tokio::test]
    async fn mid_observation_interruption_keeps_coordinate_gate_closed_until_fresh_desktop_state() {
        let controller = Arc::new(PreemptionController::new(
            PreemptionConfig {
                pointer_quiet_ms: 0,
                keyboard_quiet_ms: 0,
                click_quiet_ms: 0,
                double_escape_window_ms: 400,
            },
            None,
        ));
        let click_calls = Arc::new(AtomicUsize::new(0));
        let win_obs_calls = Arc::new(AtomicUsize::new(0));
        let desktop_obs_calls = Arc::new(AtomicUsize::new(0));
        let mid_obs_controller = controller.clone();

        let mut registry = ToolRegistry::new();
        registry.set_preemption_guard(controller.clone());
        registry.register(Box::new(StubActionTool::new(
            "click",
            false,
            click_calls.clone(),
            None,
        )));
        registry.register(Box::new(StubActionTool::new(
            "get_window_state",
            true,
            win_obs_calls.clone(),
            Some(Arc::new(move |_| {
                // Human moves mouse while get_window_state is capturing!
                mid_obs_controller.record_physical_event(PhysicalInputEvent {
                    kind: PhysicalEventKind::PointerMove,
                    source_user_data: 0,
                    timestamp_ms: monotonic_now_ms(),
                });
            })),
        )));
        registry.register(Box::new(StubActionTool::new(
            "get_desktop_state",
            true,
            desktop_obs_calls.clone(),
            None,
        )));
        let registry = Arc::new(registry);
        registry.init_self_weak();

        let ctx = unrestricted_context();

        // get_window_state starts at rev=0, human interrupts mid-capture (rev->1).
        let stale_obs = registry
            .invoke_with_context(
                "get_window_state",
                json!({"session": "mid-obs"}),
                ctx.clone(),
            )
            .await;
        assert_ne!(stale_obs.is_error, Some(true));
        assert_eq!(
            stale_obs.structured_content.as_ref().unwrap()["interruption_revision"],
            0
        );
        assert_eq!(controller.interruption_revision(), 1);

        // Coordinate click must STILL fail closed because rev=1 was not observed.
        let refused = registry
            .invoke_with_context(
                "click",
                json!({"session": "mid-obs", "x": 15, "y": 25}),
                ctx.clone(),
            )
            .await;
        assert_eq!(refused.is_error, Some(true));
        assert_eq!(click_calls.load(Ordering::SeqCst), 0);
        assert_eq!(
            refused.structured_content.unwrap()["reason"],
            "reobserve_required_after_interruption"
        );

        // Fresh get_desktop_state captures at rev=1 and unblocks coordinate click.
        let fresh_obs = registry
            .invoke_with_context(
                "get_desktop_state",
                json!({"session": "mid-obs"}),
                ctx.clone(),
            )
            .await;
        assert_ne!(fresh_obs.is_error, Some(true));
        assert_eq!(
            fresh_obs.structured_content.as_ref().unwrap()["interruption_revision"],
            1
        );

        let ok = registry
            .invoke_with_context(
                "click",
                json!({"session": "mid-obs", "x": 15, "y": 25}),
                ctx,
            )
            .await;
        assert_ne!(ok.is_error, Some(true));
        assert_eq!(click_calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn session_bound_run_steps_forwards_unprefixed_public_session_label() {
        let controller = Arc::new(PreemptionController::default());
        let click_calls = Arc::new(AtomicUsize::new(0));

        let mut registry = ToolRegistry::new();
        registry.set_preemption_guard(controller);
        registry.register_step_runner_tool();
        registry.register(Box::new(StubActionTool::new(
            "click",
            false,
            click_calls.clone(),
            None,
        )));
        let registry = Arc::new(registry);
        registry.init_self_weak();

        let ceiling = SessionModeCeiling::for_trusted_sessions(
            [PermissionMode::Unrestricted],
            true,
            Duration::from_secs(60),
            Duration::from_secs(30),
        )
        .unwrap();
        let auth_registry = SessionAuthorizationRegistry::with_ceiling(ceiling);
        let (host, connection) = auth_registry.trusted_in_process_binding();
        auth_registry
            .bind_delegated_session(
                &host,
                &connection,
                DelegatedSessionRequest {
                    public_session: "alpha".to_owned(),
                    transport_session: "transport-alpha".to_owned(),
                    mode: PermissionMode::Unrestricted,
                    ttl: Duration::from_secs(60),
                    idle_ttl: Duration::from_secs(30),
                    capability_manifest: None,
                },
            )
            .unwrap();
        let bound_ctx = auth_registry
            .resolve_delegated(&connection, "alpha", "transport-alpha")
            .unwrap();
        assert_eq!(bound_ctx.public_session(), Some("alpha"));

        let res = registry
            .invoke_with_context(
                "run_steps",
                json!({
                    "session": "alpha",
                    "steps": [
                        { "tool": "click", "arguments": { "x": 10, "y": 20 } },
                        { "tool": "click", "arguments": { "x": 30, "y": 40 } }
                    ]
                }),
                bound_ctx,
            )
            .await;

        assert_ne!(
            res.is_error,
            Some(true),
            "session-bound run_steps must not reject nested steps with prefixed session label: {res:?}"
        );
        assert_eq!(click_calls.load(Ordering::SeqCst), 2);
        let structured = res.structured_content.unwrap();
        assert_eq!(structured["status"], "completed");
        assert_eq!(structured["completed_steps"], 2);
        assert_eq!(structured["total_steps"], 2);
    }

    struct FailingThenSucceedingTool {
        def: ToolDef,
        calls: Arc<AtomicUsize>,
        on_second: Arc<dyn Fn() + Send + Sync>,
    }

    #[async_trait]
    impl Tool for FailingThenSucceedingTool {
        fn def(&self) -> &ToolDef {
            &self.def
        }

        async fn invoke(&self, _args: Value) -> ToolResult {
            let n = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
            if n == 1 {
                ToolResult::error("transient failure on step 0")
            } else {
                if n == 2 {
                    (self.on_second)();
                }
                ToolResult::text("ok").with_structured(json!({
                    "status": "ok",
                    "delivery": "delivered"
                }))
            }
        }
    }

    #[tokio::test]
    async fn remaining_steps_counts_only_unexecuted_steps_when_stop_on_error_is_false() {
        let controller = Arc::new(PreemptionController::new(
            PreemptionConfig {
                pointer_quiet_ms: 5_000,
                keyboard_quiet_ms: 5_000,
                click_quiet_ms: 5_000,
                double_escape_window_ms: 400,
            },
            None,
        ));
        let calls = Arc::new(AtomicUsize::new(0));
        let trigger = controller.clone();

        let mut registry = ToolRegistry::new();
        registry.set_preemption_guard(controller);
        registry.register_step_runner_tool();
        registry.register(Box::new(FailingThenSucceedingTool {
            def: ToolDef {
                name: "click".into(),
                description: "fail-then-succeed stub".into(),
                input_schema: json!({"type": "object", "properties": {}}),
                read_only: false,
                destructive: false,
                idempotent: false,
                open_world: false,
            },
            calls: calls.clone(),
            on_second: Arc::new(move || {
                trigger.record_physical_event(PhysicalInputEvent {
                    kind: PhysicalEventKind::PointerMove,
                    source_user_data: 0,
                    timestamp_ms: monotonic_now_ms(),
                });
            }),
        }));
        let registry = Arc::new(registry);
        registry.init_self_weak();

        let res = registry
            .invoke_with_context(
                "run_steps",
                json!({
                    "session": "rem-count",
                    "stop_on_error": false,
                    "steps": [
                        { "tool": "click", "arguments": { "x": 1, "y": 1 } },
                        { "tool": "click", "arguments": { "x": 2, "y": 2 } },
                        { "tool": "click", "arguments": { "x": 3, "y": 3 } },
                        { "tool": "click", "arguments": { "x": 4, "y": 4 } }
                    ]
                }),
                unrestricted_context(),
            )
            .await;

        assert_eq!(res.is_error, Some(true));
        // Step 0 failed (executed), step 1 succeeded & triggered preemption,
        // steps 2 and 3 remained unexecuted.
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        let structured = res.structured_content.expect("preemption NACK");
        assert_eq!(structured["reason"], "human_preempted");
        assert_eq!(structured["completed_steps"], 1);
        assert_eq!(structured["halted_at_step"], 2);
        assert_eq!(structured["total_steps"], 4);
        assert_eq!(structured["remaining_steps"], 2);
    }
}
