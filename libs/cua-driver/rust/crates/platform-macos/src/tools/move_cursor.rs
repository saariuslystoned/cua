use async_trait::async_trait;
use cua_driver_contract::MoveCursorInput;
use cua_driver_core::{
    protocol::ToolResult,
    tool::{Tool, ToolDef},
    tool_args::parse_typed_projection,
};
use serde_json::Value;
use std::sync::Arc;

use super::ToolState;

pub struct MoveCursorTool {
    state: Arc<ToolState>,
}

impl MoveCursorTool {
    pub fn new(state: Arc<ToolState>) -> Self {
        Self { state }
    }
}

static DEF: std::sync::OnceLock<ToolDef> = std::sync::OnceLock::new();

fn def() -> &'static ToolDef {
    DEF.get_or_init(|| ToolDef {
        name: "move_cursor".into(),
        description: "Move a cursor to (x, y). In window scope (default), moves only the \
            agent cursor overlay. With scope=desktop, moves the real OS pointer in native \
            get_desktop_state screenshot coordinates.".into(),
        input_schema: serde_json::json!({
            "type": "object",
            "required": ["x", "y"],
            "properties": {
                "session": { "type": "string", "description": "For multi-call work, prefer a short public session label and repeat it on every call that accepts it. Omit it to use the authenticated transport's implicit lifecycle session." },
                "x": { "type": "number" },
                "y": { "type": "number" },
                "scope": { "type": "string", "enum": ["window", "desktop"], "default": "window" },
                "cursor_id": { "type": "string", "description": "Cursor instance to move. Default: 'default'." }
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
impl Tool for MoveCursorTool {
    fn def(&self) -> &ToolDef {
        def()
    }

    async fn invoke(&self, args: Value) -> ToolResult {
        use cua_driver_core::tool_args::ArgsExt;
        if args.opt_str("scope").as_deref() == Some("desktop") {
            let input = match parse_typed_projection::<MoveCursorInput>("move_cursor", &args) {
                Ok(input) => input,
                Err(result) => return result,
            };
            let cursor_id = super::cursor_tools::resolve_cursor_key(&args);
            let mode = self.state.cursor_registry.mode(&cursor_id);
            let (x, y) = (input.x, input.y);
            if mode == cursor_overlay::CursorMode::Parked {
                if !self.state.cursor_overlay_available {
                    return super::cursor_overlay_unavailable();
                }
                // Convert native screenshot coordinates to logical points using
                // CoreGraphics display mode metadata (silent, zero TCC permissions,
                // no screencapture subprocess).
                let scale = super::get_screen_size::main_screen_size()
                    .map(|(_, _, s)| if s > 0.0 { s } else { 1.0 })
                    .unwrap_or(1.0);
                let (x, y) = (x / scale, y / scale);
                // Parked-pointer virtual cursor mode: update virtual coordinates
                // and animate the click-through NSPanel WITHOUT warping the
                // physical macOS OS cursor via CGDisplay::warp_mouse_cursor_position.
                self.state.cursor_registry.update_position(&cursor_id, x, y);
                crate::cursor::overlay::animate_cursor_to(cursor_id.clone(), x, y).await;
                return ToolResult::text(format!(
                    "Moved virtual parked cursor '{cursor_id}' to ({x:.1}, {y:.1}) without disturbing the physical pointer."
                ))
                .with_structured(serde_json::json!({
                    "scope": "desktop",
                    "mode": "parked",
                    "physical_cursor_moved": false,
                    "session": cursor_id,
                    "x": x,
                    "y": y
                }));
            }
            let (x, y) = super::desktop_screenshot_point(x, y).await;
            let result =
                tokio::task::spawn_blocking(move || crate::input::mouse::move_cursor_desktop(x, y))
                    .await;
            return match result {
                Ok(Ok(())) => ToolResult::text(format!(
                    "Moved the real desktop pointer to ({x:.1}, {y:.1})."
                ))
                .with_structured(serde_json::json!({
                    "scope": "desktop",
                    "mode": "hardware",
                    "physical_cursor_moved": true,
                    "x": x,
                    "y": y,
                    "effect": "unverifiable"
                })),
                Ok(Err(error)) => {
                    ToolResult::error(format!("desktop pointer move failed: {error}"))
                }
                Err(error) => ToolResult::error(format!("desktop pointer task failed: {error}")),
            };
        }
        if !self.state.cursor_overlay_available {
            return super::cursor_overlay_unavailable();
        }
        let x = match args.require_f64("x") {
            Ok(v) => v,
            Err(e) => return e,
        };
        let y = match args.require_f64("y") {
            Ok(v) => v,
            Err(e) => return e,
        };
        let cursor_id = super::cursor_tools::resolve_cursor_key(&args);
        let mode = self.state.cursor_registry.mode(&cursor_id);

        self.state.cursor_registry.update_position(&cursor_id, x, y);
        // Drive the DRAWN cursor via the same path as click's animation. A raw
        // `MoveTo` doesn't reliably bring a brand-new session cursor on-screen —
        // it sits at the off-screen sentinel until a click seeds it, so the
        // visible cursor wouldn't move (the reported position would, but the
        // overlay wouldn't). `animate_cursor_to` seeds the sentinel on-screen
        // then glides in, identical to `click`. No-op for an empty (anonymous)
        // key or when the overlay is disabled for this cursor.
        crate::cursor::overlay::animate_cursor_to(cursor_id.clone(), x, y).await;
        ToolResult::text(format!(
            "Agent cursor '{cursor_id}' moved to ({x:.1}, {y:.1})."
        ))
        .with_structured(serde_json::json!({
            "scope": "window",
            "mode": mode.as_str(),
            "physical_cursor_moved": false,
            "session": cursor_id,
            "x": x,
            "y": y
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[tokio::test]
    async fn parked_mode_updates_virtual_position_without_physical_cursor_warp() {
        let state = Arc::new(super::super::ToolState::new_for_test(true));
        let session = "parked-move-test";
        state
            .cursor_registry
            .set_mode(session, cursor_overlay::CursorMode::Parked);

        let tool = MoveCursorTool::new(state.clone());

        // 1. Window scope updates virtual coordinates directly without physical warp.
        let win_res = tool
            .invoke(json!({
                "session": session,
                "x": 145.0,
                "y": 260.0
            }))
            .await;
        assert_ne!(win_res.is_error, Some(true), "unexpected error: {win_res:?}");
        let win_structured = win_res
            .structured_content
            .as_ref()
            .expect("structured output");
        assert_eq!(win_structured["mode"], "parked");
        assert_eq!(win_structured["physical_cursor_moved"], false);
        assert_eq!(win_structured["x"], 145.0);
        assert_eq!(win_structured["y"], 260.0);

        // 2. Even with scope="desktop", parked mode updates the virtual cursor
        // coordinates and never invokes CGDisplay::warp_mouse_cursor_position.
        let res = tool
            .invoke(json!({
                "session": session,
                "scope": "desktop",
                "x": 321.5,
                "y": 234.5
            }))
            .await;
        assert_ne!(res.is_error, Some(true), "unexpected error: {res:?}");
        let structured = res.structured_content.as_ref().expect("structured output");
        assert_eq!(structured["mode"], "parked");
        assert_eq!(structured["physical_cursor_moved"], false);
        let expected_x = structured["x"].as_f64().expect("structured x");
        let expected_y = structured["y"].as_f64().expect("structured y");

        let stored = state
            .cursor_registry
            .get(session)
            .and_then(|s| s.position)
            .expect("virtual position recorded");
        assert_eq!((stored.x, stored.y), (expected_x, expected_y));
    }
}
