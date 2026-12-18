// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Cua AI, Inc.

//! MCP tools for click-through vector annotations on the macOS overlay panel.
//!
//! Annotations are keyed by `annotation_id`, rendered via `tiny-skia` on the
//! transparent non-activating `NSPanel`, and excluded automatically from
//! `ScreenCaptureKit` captures via `cursor::overlay::overlay_window_ids()`.

use async_trait::async_trait;
use cua_driver_core::{
    protocol::ToolResult,
    tool::{Tool, ToolDef},
    tool_args::ArgsExt,
};
use cursor_overlay::{
    default_fill_alpha, default_stroke_width, parse_annotation_color, AnnotationKind,
    OverlayAnnotation,
};
use serde_json::Value;
use std::sync::{Arc, OnceLock};

use super::ToolState;

fn opt_f64(args: &Value, key: &str) -> Result<Option<f64>, ToolResult> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .or_else(|| v.as_i64().map(|n| n as f64))
            .map(Some)
            .ok_or_else(|| ToolResult::error(format!("'{key}' must be a number."))),
    }
}

fn opt_u64(args: &Value, key: &str) -> Result<Option<u64>, ToolResult> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .map(Some)
            .ok_or_else(|| ToolResult::error(format!("'{key}' must be a non-negative integer."))),
    }
}

fn opt_bool(args: &Value, key: &str) -> Result<Option<bool>, ToolResult> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_bool()
            .map(Some)
            .ok_or_else(|| ToolResult::error(format!("'{key}' must be a boolean."))),
    }
}

// ── set_overlay_annotation ───────────────────────────────────────────────────

pub struct SetOverlayAnnotationTool {
    state: Arc<ToolState>,
}

impl SetOverlayAnnotationTool {
    pub fn new(state: Arc<ToolState>) -> Self {
        Self { state }
    }
}

static SET_ANNOTATION_DEF: OnceLock<ToolDef> = OnceLock::new();

fn set_annotation_def() -> &'static ToolDef {
    SET_ANNOTATION_DEF.get_or_init(|| ToolDef {
        name: "set_overlay_annotation".into(),
        description: "Create or update a click-through vector annotation on the macOS overlay \
            panel, keyed by annotation_id. Supports 'box', 'rect', 'circle', and 'label' \
            primitives with optional TTL expiry and selective hover-triggered dismiss controls. \
            Automatically excluded from ScreenCaptureKit captures."
            .into(),
        input_schema: serde_json::json!({
            "type": "object",
            "required": ["annotation_id", "kind", "x", "y"],
            "properties": {
                "session": cua_driver_core::tool_schema::session_schema(),
                "annotation_id": {
                    "type": "string",
                    "description": "Stable identifier used to upsert or remove this annotation."
                },
                "kind": {
                    "type": "string",
                    "enum": ["box", "rect", "circle", "label"],
                    "description": "Vector annotation primitive kind."
                },
                "x": {
                    "type": "number",
                    "description": "Logical screen X coordinate (top-left origin; center X for 'circle')."
                },
                "y": {
                    "type": "number",
                    "description": "Logical screen Y coordinate (top-left origin; center Y for 'circle')."
                },
                "width": {
                    "type": "number",
                    "description": "Width in logical points (required for 'box' and 'rect'; optional override for 'label')."
                },
                "height": {
                    "type": "number",
                    "description": "Height in logical points (required for 'box' and 'rect'; optional override for 'label')."
                },
                "radius": {
                    "type": "number",
                    "description": "Radius in logical points (required for 'circle')."
                },
                "color": {
                    "type": "string",
                    "description": "Accent/stroke color as hex (#RGB, #RRGGBB, #RRGGBBAA) or name (cyan, blue, green, red, amber, orange, yellow, purple, magenta, white)."
                },
                "stroke_width": {
                    "type": "number",
                    "description": "Optional stroke width in logical points."
                },
                "fill_alpha": {
                    "type": "number",
                    "description": "Optional translucent fill opacity in [0.0, 1.0]."
                },
                "text": {
                    "type": "string",
                    "description": "Label text (required for 'label', optional caption badge for 'box'/'rect'/'circle')."
                },
                "label": {
                    "type": "string",
                    "description": "Alias for 'text'."
                },
                "dismissible": {
                    "type": "boolean",
                    "default": true,
                    "description": "When true, hovering over the annotation reveals a compact click-to-dismiss control while keeping underlying apps click-through."
                },
                "ttl_ms": {
                    "type": "integer",
                    "description": "Optional time-to-live in milliseconds before the annotation auto-expires."
                }
            },
            "additionalProperties": false
        }),
        read_only: false,
        destructive: false,
        idempotent: true,
        open_world: false,
    })
}

#[async_trait]
impl Tool for SetOverlayAnnotationTool {
    fn def(&self) -> &ToolDef {
        set_annotation_def()
    }

    async fn invoke(&self, args: Value) -> ToolResult {
        if !self.state.cursor_overlay_available {
            return super::cursor_overlay_unavailable();
        }
        let annotation_id = match args.require_str("annotation_id") {
            Ok(id) => id,
            Err(err) => return err,
        };
        let kind_str = match args.require_str("kind") {
            Ok(k) => k,
            Err(err) => return err,
        };
        let Some(kind) = AnnotationKind::parse(&kind_str) else {
            return ToolResult::error(format!(
                "Invalid annotation kind '{kind_str}': expected 'box', 'rect', 'circle', or 'label'."
            ));
        };
        let x = match args.require_f64("x") {
            Ok(v) => v,
            Err(err) => return err,
        };
        let y = match args.require_f64("y") {
            Ok(v) => v,
            Err(err) => return err,
        };
        let width = match opt_f64(&args, "width") {
            Ok(v) => v,
            Err(err) => return err,
        };
        let height = match opt_f64(&args, "height") {
            Ok(v) => v,
            Err(err) => return err,
        };
        let radius = match opt_f64(&args, "radius") {
            Ok(v) => v,
            Err(err) => return err,
        };
        let color = match parse_annotation_color(args.opt_str("color").as_deref()) {
            Ok(c) => c,
            Err(err) => return ToolResult::error(err),
        };
        let stroke_width = match opt_f64(&args, "stroke_width") {
            Ok(Some(v)) => v as f32,
            Ok(None) => default_stroke_width(kind),
            Err(err) => return err,
        };
        let fill_alpha = match opt_f64(&args, "fill_alpha") {
            Ok(Some(v)) => v as f32,
            Ok(None) => default_fill_alpha(kind),
            Err(err) => return err,
        };
        let text = args.opt_str("text").or_else(|| args.opt_str("label"));
        let dismissible = match opt_bool(&args, "dismissible") {
            Ok(Some(v)) => v,
            Ok(None) => true,
            Err(err) => return err,
        };
        let ttl_ms = match opt_u64(&args, "ttl_ms") {
            Ok(v) => v,
            Err(err) => return err,
        };
        let now_ms = crate::cursor::overlay::annotation_monotonic_now_ms();
        let expires_at_ms = ttl_ms.map(|ttl| now_ms.saturating_add(ttl));
        let session = args
            .opt_str("session")
            .or_else(|| args.opt_str("_session_id"))
            .filter(|s| !s.is_empty());

        let annotation = OverlayAnnotation {
            annotation_id: annotation_id.clone(),
            kind,
            x,
            y,
            width,
            height,
            radius,
            color,
            stroke_width,
            fill_alpha,
            text,
            dismissible,
            ttl_ms,
            created_at_ms: now_ms,
            expires_at_ms,
            session,
        };

        let stored = match crate::cursor::overlay::upsert_annotation(annotation) {
            Ok(ann) => ann,
            Err(err) => return ToolResult::error(err),
        };
        let active_count = crate::cursor::overlay::list_annotations().len();
        ToolResult::text(format!(
            "Overlay annotation '{}' ({}) set.",
            stored.annotation_id,
            stored.kind.as_str()
        ))
        .with_structured(serde_json::json!({
            "annotation": stored.to_summary_json(),
            "active_count": active_count,
            "overlay_window_ids": crate::cursor::overlay::overlay_window_ids(),
        }))
    }
}

// ── remove_overlay_annotation ────────────────────────────────────────────────

pub struct RemoveOverlayAnnotationTool {
    state: Arc<ToolState>,
}

impl RemoveOverlayAnnotationTool {
    pub fn new(state: Arc<ToolState>) -> Self {
        Self { state }
    }
}

static REMOVE_ANNOTATION_DEF: OnceLock<ToolDef> = OnceLock::new();

fn remove_annotation_def() -> &'static ToolDef {
    REMOVE_ANNOTATION_DEF.get_or_init(|| ToolDef {
        name: "remove_overlay_annotation".into(),
        description: "Remove a single click-through overlay annotation by annotation_id.".into(),
        input_schema: serde_json::json!({
            "type": "object",
            "required": ["annotation_id"],
            "properties": {
                "session": cua_driver_core::tool_schema::session_schema(),
                "annotation_id": {
                    "type": "string",
                    "description": "Identifier of the annotation to remove."
                }
            },
            "additionalProperties": false
        }),
        read_only: false,
        destructive: false,
        idempotent: true,
        open_world: false,
    })
}

#[async_trait]
impl Tool for RemoveOverlayAnnotationTool {
    fn def(&self) -> &ToolDef {
        remove_annotation_def()
    }

    async fn invoke(&self, args: Value) -> ToolResult {
        if !self.state.cursor_overlay_available {
            return super::cursor_overlay_unavailable();
        }
        let annotation_id = match args.require_str("annotation_id") {
            Ok(id) => id,
            Err(err) => return err,
        };
        let (removed, remaining) = crate::cursor::overlay::remove_annotation(&annotation_id);
        ToolResult::text(if removed {
            format!("Removed overlay annotation '{annotation_id}'.")
        } else {
            format!("Overlay annotation '{annotation_id}' was not present.")
        })
        .with_structured(serde_json::json!({
            "annotation_id": annotation_id,
            "removed": removed,
            "remaining": remaining,
        }))
    }
}

// ── clear_overlay_annotations ────────────────────────────────────────────────

pub struct ClearOverlayAnnotationsTool {
    state: Arc<ToolState>,
}

impl ClearOverlayAnnotationsTool {
    pub fn new(state: Arc<ToolState>) -> Self {
        Self { state }
    }
}

static CLEAR_ANNOTATIONS_DEF: OnceLock<ToolDef> = OnceLock::new();

fn clear_annotations_def() -> &'static ToolDef {
    CLEAR_ANNOTATIONS_DEF.get_or_init(|| ToolDef {
        name: "clear_overlay_annotations".into(),
        description: "Clear all active click-through vector annotations from the macOS overlay."
            .into(),
        input_schema: serde_json::json!({
            "type": "object",
            "properties": {
                "session": cua_driver_core::tool_schema::session_schema()
            },
            "additionalProperties": false
        }),
        read_only: false,
        destructive: false,
        idempotent: true,
        open_world: false,
    })
}

#[async_trait]
impl Tool for ClearOverlayAnnotationsTool {
    fn def(&self) -> &ToolDef {
        clear_annotations_def()
    }

    async fn invoke(&self, _args: Value) -> ToolResult {
        if !self.state.cursor_overlay_available {
            return super::cursor_overlay_unavailable();
        }
        let cleared = crate::cursor::overlay::clear_annotations();
        ToolResult::text(format!("Cleared {cleared} overlay annotation(s).")).with_structured(
            serde_json::json!({
                "cleared": cleared,
                "remaining": 0,
            }),
        )
    }
}

// ── list_overlay_annotations ─────────────────────────────────────────────────

pub struct ListOverlayAnnotationsTool {
    state: Arc<ToolState>,
}

impl ListOverlayAnnotationsTool {
    pub fn new(state: Arc<ToolState>) -> Self {
        Self { state }
    }
}

static LIST_ANNOTATIONS_DEF: OnceLock<ToolDef> = OnceLock::new();

fn list_annotations_def() -> &'static ToolDef {
    LIST_ANNOTATIONS_DEF.get_or_init(|| ToolDef {
        name: "list_overlay_annotations".into(),
        description: "List all active click-through vector annotations currently displayed on the \
            macOS overlay panel."
            .into(),
        input_schema: serde_json::json!({
            "type": "object",
            "properties": {
                "session": cua_driver_core::tool_schema::session_schema()
            },
            "additionalProperties": false
        }),
        read_only: true,
        destructive: false,
        idempotent: true,
        open_world: false,
    })
}

#[async_trait]
impl Tool for ListOverlayAnnotationsTool {
    fn def(&self) -> &ToolDef {
        list_annotations_def()
    }

    async fn invoke(&self, _args: Value) -> ToolResult {
        if !self.state.cursor_overlay_available {
            return super::cursor_overlay_unavailable();
        }
        let annotations = crate::cursor::overlay::list_annotations();
        let summaries: Vec<Value> = annotations
            .iter()
            .map(OverlayAnnotation::to_summary_json)
            .collect();
        let count = summaries.len();
        ToolResult::text(format!("{count} active overlay annotation(s).")).with_structured(
            serde_json::json!({
                "annotations": summaries,
                "count": count,
                "overlay_window_ids": crate::cursor::overlay::overlay_window_ids(),
            }),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static ANNOTATION_TOOL_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn available_state() -> Arc<ToolState> {
        Arc::new(ToolState::new_for_test(true))
    }

    #[tokio::test]
    async fn annotation_tools_crud_all_four_kinds() {
        let _guard = ANNOTATION_TOOL_TEST_LOCK.lock().unwrap();
        let state = available_state();
        let set = SetOverlayAnnotationTool::new(state.clone());
        let list = ListOverlayAnnotationsTool::new(state.clone());
        let remove = RemoveOverlayAnnotationTool::new(state.clone());
        let clear = ClearOverlayAnnotationsTool::new(state.clone());

        let _ = clear.invoke(serde_json::json!({})).await;

        for payload in [
            serde_json::json!({
                "annotation_id": "t-box",
                "kind": "box",
                "x": 10.0,
                "y": 20.0,
                "width": 120.0,
                "height": 60.0,
                "color": "cyan",
                "label": "Button",
                "dismissible": true
            }),
            serde_json::json!({
                "annotation_id": "t-rect",
                "kind": "rect",
                "x": 160.0,
                "y": 20.0,
                "width": 90.0,
                "height": 45.0,
                "color": "#22C55E",
                "fill_alpha": 0.25
            }),
            serde_json::json!({
                "annotation_id": "t-circle",
                "kind": "circle",
                "x": 80.0,
                "y": 140.0,
                "radius": 24.0,
                "color": "amber"
            }),
            serde_json::json!({
                "annotation_id": "t-label",
                "kind": "label",
                "x": 180.0,
                "y": 140.0,
                "text": "Click target",
                "color": "purple"
            }),
        ] {
            let res = set.invoke(payload).await;
            assert_ne!(res.is_error, Some(true), "unexpected error: {res:?}");
        }

        let listed = list.invoke(serde_json::json!({})).await;
        assert_eq!(listed.structured_content.as_ref().unwrap()["count"], 4);

        let rm = remove
            .invoke(serde_json::json!({"annotation_id": "t-circle"}))
            .await;
        assert_eq!(rm.structured_content.as_ref().unwrap()["removed"], true);
        assert_eq!(rm.structured_content.as_ref().unwrap()["remaining"], 3);

        let cleared = clear.invoke(serde_json::json!({})).await;
        assert_eq!(cleared.structured_content.as_ref().unwrap()["cleared"], 3);

        let listed_after = list.invoke(serde_json::json!({})).await;
        assert_eq!(
            listed_after.structured_content.as_ref().unwrap()["count"],
            0
        );
    }

    #[tokio::test]
    async fn annotation_tool_rejects_invalid_geometry_and_refuses_when_unavailable() {
        let _guard = ANNOTATION_TOOL_TEST_LOCK.lock().unwrap();
        let unavailable = Arc::new(ToolState::new_for_test(false));
        let set_unavail = SetOverlayAnnotationTool::new(unavailable);
        let res = set_unavail
            .invoke(serde_json::json!({
                "annotation_id": "a",
                "kind": "circle",
                "x": 10,
                "y": 10,
                "radius": 20
            }))
            .await;
        assert_eq!(res.is_error, Some(true));

        let set = SetOverlayAnnotationTool::new(available_state());
        let missing_radius = set
            .invoke(serde_json::json!({
                "annotation_id": "bad-circle",
                "kind": "circle",
                "x": 10,
                "y": 10
            }))
            .await;
        assert_eq!(missing_radius.is_error, Some(true));
    }

    #[tokio::test]
    async fn registry_dispatch_authorizes_cursor_mode_and_annotation_tools() {
        let _guard = ANNOTATION_TOOL_TEST_LOCK.lock().unwrap();
        let mut registry = cua_driver_core::tool::ToolRegistry::new();
        super::super::register_all(&mut registry, false, true, true, None);

        // Clean any prior annotations first.
        let clear_res = registry
            .invoke("clear_overlay_annotations", serde_json::json!({}))
            .await;
        assert_ne!(clear_res.is_error, Some(true), "{clear_res:?}");

        // Exercise set_agent_cursor_enabled with optional mode="parked" through
        // the full authorized ToolRegistry boundary.
        let enabled_res = registry
            .invoke(
                "set_agent_cursor_enabled",
                serde_json::json!({"session": "reg-s4", "enabled": true, "mode": "parked"}),
            )
            .await;
        assert_ne!(enabled_res.is_error, Some(true), "{enabled_res:?}");
        assert_eq!(
            enabled_res.structured_content.as_ref().unwrap()["mode"],
            "parked"
        );

        let mode_res = registry
            .invoke(
                "set_agent_cursor_mode",
                serde_json::json!({"session": "reg-s4", "mode": "hardware"}),
            )
            .await;
        assert_ne!(mode_res.is_error, Some(true), "{mode_res:?}");
        assert_eq!(
            mode_res.structured_content.as_ref().unwrap()["mode"],
            "hardware"
        );

        let set_res = registry
            .invoke(
                "set_overlay_annotation",
                serde_json::json!({
                    "session": "reg-s4",
                    "annotation_id": "reg-box",
                    "kind": "box",
                    "x": 20,
                    "y": 30,
                    "width": 100,
                    "height": 50,
                    "label": "Submit"
                }),
            )
            .await;
        assert_ne!(set_res.is_error, Some(true), "{set_res:?}");

        let list_res = registry
            .invoke(
                "list_overlay_annotations",
                serde_json::json!({"session": "reg-s4"}),
            )
            .await;
        assert_ne!(list_res.is_error, Some(true), "{list_res:?}");
        assert_eq!(list_res.structured_content.as_ref().unwrap()["count"], 1);

        let rm_res = registry
            .invoke(
                "remove_overlay_annotation",
                serde_json::json!({"session": "reg-s4", "annotation_id": "reg-box"}),
            )
            .await;
        assert_ne!(rm_res.is_error, Some(true), "{rm_res:?}");
        assert_eq!(rm_res.structured_content.as_ref().unwrap()["removed"], true);
    }
}
