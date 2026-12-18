// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Cua AI, Inc.

//! Click-through vector annotation primitives and selective hover-triggered
//! dismiss controls for the overlay surface.
//!
//! Annotations are keyed by `annotation_id`, rendered via `tiny-skia` into the
//! same transparent overlay pixmap as agent cursors, and excluded from
//! `ScreenCaptureKit` captures via the overlay panel window ID list.
//!
//! ## Click-through invariant
//!
//! Underlying applications must remain interactive at all times:
//! - Outside any dismissible annotation: `should_ignore_mouse_events() == true`.
//! - Hovering over a dismissible annotation body reveals its compact `×` pill,
//!   while `should_ignore_mouse_events()` remains `true`.
//! - Only while the hardware pointer is directly inside the revealed `×`
//!   dismiss control rect does `should_ignore_mouse_events()` become `false`.
//! - Leaving the `×` pill or dismissing the annotation immediately restores
//!   `should_ignore_mouse_events() == true`.

use fontdue::layout::{CoordinateSystem, Layout, LayoutSettings, TextStyle};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;
use tiny_skia::{
    Color, FillRule, LineCap, LineJoin, Paint, Path, PathBuilder, Pixmap, PixmapPaint, Rect,
    Stroke, Transform,
};

const FONT_BYTES: &[u8] = include_bytes!("../assets/Inter.ttf");
const LABEL_FONT_SIZE: f32 = 12.0;
const BADGE_FONT_SIZE: f32 = 11.0;
const LABEL_PAD_X: f64 = 10.0;
const LABEL_PAD_Y: f64 = 6.0;
const LABEL_MIN_WIDTH: f64 = 44.0;
const LABEL_MIN_HEIGHT: f64 = 24.0;
const MAX_ANNOTATION_TEXT_CHARS: usize = 96;

/// Default accent color (cyan `#5EC0E8`) for annotations without an explicit color.
pub const DEFAULT_ANNOTATION_COLOR: [u8; 4] = [0x5E, 0xC0, 0xE8, 0xFF];

/// Logical size (width and height in points) of the compact `×` dismiss pill.
pub const DISMISS_PILL_SIZE: f64 = 20.0;

/// Extra hit-testing margin (in logical points) around an annotation's bounds
/// so hovering near a thin stroke reliably reveals the dismiss pill.
const HOVER_HIT_MARGIN: f64 = 4.0;

/// Supported vector annotation primitive kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnnotationKind {
    /// Stroked bounding box with corner accents and optional caption badge.
    Box,
    /// Filled translucent + stroked rectangle with optional caption badge.
    Rect,
    /// Circle/ring centered at `(x, y)` with `radius` and optional caption badge.
    Circle,
    /// Floating rounded text pill/tag anchored at `(x, y)`.
    Label,
}

impl AnnotationKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Box => "box",
            Self::Rect => "rect",
            Self::Circle => "circle",
            Self::Label => "label",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "box" => Some(Self::Box),
            "rect" => Some(Self::Rect),
            "circle" => Some(Self::Circle),
            "label" => Some(Self::Label),
            _ => None,
        }
    }
}

/// Axis-aligned rectangle in logical screen points (top-left origin).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogicalRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl LogicalRect {
    pub const fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    pub fn right(self) -> f64 {
        self.x + self.width
    }

    pub fn bottom(self) -> f64 {
        self.y + self.height
    }

    pub fn center(self) -> (f64, f64) {
        (self.x + self.width * 0.5, self.y + self.height * 0.5)
    }

    pub fn contains(self, px: f64, py: f64) -> bool {
        self.width > 0.0
            && self.height > 0.0
            && px >= self.x
            && px <= self.x + self.width
            && py >= self.y
            && py <= self.y + self.height
    }

    pub fn expanded(self, margin: f64) -> Self {
        Self {
            x: self.x - margin,
            y: self.y - margin,
            width: (self.width + margin * 2.0).max(0.0),
            height: (self.height + margin * 2.0).max(0.0),
        }
    }
}

/// A single keyed vector annotation rendered on the overlay panel.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OverlayAnnotation {
    pub annotation_id: String,
    pub kind: AnnotationKind,
    pub x: f64,
    pub y: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius: Option<f64>,
    /// RGBA color `[r, g, b, a]`.
    pub color: [u8; 4],
    /// Stroke thickness in logical points.
    pub stroke_width: f32,
    /// Translucent fill opacity in `0.0..=1.0`.
    pub fill_alpha: f32,
    /// Optional caption or label text (required for `AnnotationKind::Label`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// Whether hovering reveals a compact click-to-dismiss `×` control.
    pub dismissible: bool,
    /// Optional time-to-live in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttl_ms: Option<u64>,
    /// Monotonic creation/update timestamp in milliseconds.
    pub created_at_ms: u64,
    /// Optional monotonic expiration timestamp in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at_ms: Option<u64>,
    /// Optional owning session identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session: Option<String>,
}

impl OverlayAnnotation {
    /// Validate geometry and text invariants for this annotation.
    pub fn validate(&self) -> Result<(), String> {
        if self.annotation_id.trim().is_empty() {
            return Err("annotation_id must be a non-empty string".into());
        }
        if !self.x.is_finite() || !self.y.is_finite() {
            return Err("x and y must be finite numbers".into());
        }
        if !self.stroke_width.is_finite() || self.stroke_width <= 0.0 {
            return Err("stroke_width must be a positive finite number".into());
        }
        if !self.fill_alpha.is_finite() || !(0.0..=1.0).contains(&self.fill_alpha) {
            return Err("fill_alpha must be between 0.0 and 1.0".into());
        }
        match self.kind {
            AnnotationKind::Box | AnnotationKind::Rect => {
                let w = self.width.ok_or_else(|| {
                    format!("kind '{}' requires a positive width", self.kind.as_str())
                })?;
                let h = self.height.ok_or_else(|| {
                    format!("kind '{}' requires a positive height", self.kind.as_str())
                })?;
                if !w.is_finite() || w <= 0.0 || !h.is_finite() || h <= 0.0 {
                    return Err(format!(
                        "kind '{}' requires finite positive width and height",
                        self.kind.as_str()
                    ));
                }
            }
            AnnotationKind::Circle => {
                let r = self
                    .radius
                    .ok_or_else(|| "kind 'circle' requires a positive radius".to_owned())?;
                if !r.is_finite() || r <= 0.0 {
                    return Err("kind 'circle' requires a finite positive radius".into());
                }
            }
            AnnotationKind::Label => {
                let text = self.text.as_deref().unwrap_or("").trim();
                if text.is_empty() {
                    return Err("kind 'label' requires non-empty text or label".into());
                }
            }
        }
        if let Some(ttl) = self.ttl_ms {
            if ttl == 0 {
                return Err("ttl_ms must be greater than 0 when provided".into());
            }
        }
        Ok(())
    }

    /// Format the color as `#RRGGBB` or `#RRGGBBAA`.
    pub fn color_hex(&self) -> String {
        let [r, g, b, a] = self.color;
        if a == 255 {
            format!("#{r:02X}{g:02X}{b:02X}")
        } else {
            format!("#{r:02X}{g:02X}{b:02X}{a:02X}")
        }
    }

    /// Logical bounding box of the annotation in screen points (top-left origin).
    pub fn bounds(&self) -> LogicalRect {
        match self.kind {
            AnnotationKind::Box | AnnotationKind::Rect => LogicalRect::new(
                self.x,
                self.y,
                self.width.unwrap_or(0.0).max(0.0),
                self.height.unwrap_or(0.0).max(0.0),
            ),
            AnnotationKind::Circle => {
                let r = self.radius.unwrap_or(0.0).max(0.0);
                LogicalRect::new(self.x - r, self.y - r, r * 2.0, r * 2.0)
            }
            AnnotationKind::Label => {
                let (w, h) = measure_label_pill_logical(
                    self.text.as_deref().unwrap_or(""),
                    self.width,
                    self.height,
                );
                LogicalRect::new(self.x, self.y, w, h)
            }
        }
    }

    /// Logical rect of the compact `×` dismiss control for this annotation.
    ///
    /// Anchored at the top-right corner of the annotation bounds (or on the
    /// top-right 45° perimeter arc for circles so large circles have zero gap
    /// between the body and the dismiss pill).
    pub fn dismiss_control_rect(&self) -> LogicalRect {
        let size = DISMISS_PILL_SIZE;
        match self.kind {
            AnnotationKind::Label => {
                let b = self.bounds();
                let dx = (b.right() - size * 0.35).max(0.0);
                let dy = (b.y - size * 0.35).max(0.0);
                LogicalRect::new(dx, dy, size, size)
            }
            AnnotationKind::Circle => {
                let r = self.radius.unwrap_or(0.0).max(0.0);
                let offset = r * std::f64::consts::FRAC_1_SQRT_2;
                let cx = self.x + offset;
                let cy = self.y - offset;
                LogicalRect::new(
                    (cx - size * 0.5).max(0.0),
                    (cy - size * 0.5).max(0.0),
                    size,
                    size,
                )
            }
            AnnotationKind::Box | AnnotationKind::Rect => {
                let b = self.bounds();
                let dx = (b.right() - size * 0.5).max(0.0);
                let dy = (b.y - size * 0.5).max(0.0);
                LogicalRect::new(dx, dy, size, size)
            }
        }
    }

    /// Whether a point hits the hover-reveal area of this annotation.
    pub fn hits_hover_body(&self, px: f64, py: f64) -> bool {
        match self.kind {
            AnnotationKind::Circle => {
                let r = self.radius.unwrap_or(0.0).max(0.0) + HOVER_HIT_MARGIN;
                let dx = px - self.x;
                let dy = py - self.y;
                dx * dx + dy * dy <= r * r
            }
            AnnotationKind::Box | AnnotationKind::Rect | AnnotationKind::Label => {
                self.bounds().expanded(HOVER_HIT_MARGIN).contains(px, py)
            }
        }
    }

    pub fn is_expired(&self, now_ms: u64) -> bool {
        self.expires_at_ms.is_some_and(|exp| now_ms >= exp)
    }

    pub fn to_summary_json(&self) -> serde_json::Value {
        serde_json::json!({
            "annotation_id": self.annotation_id,
            "kind": self.kind.as_str(),
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "radius": self.radius,
            "color": self.color_hex(),
            "stroke_width": self.stroke_width,
            "fill_alpha": self.fill_alpha,
            "text": self.text,
            "dismissible": self.dismissible,
            "ttl_ms": self.ttl_ms,
            "expires_at_ms": self.expires_at_ms,
            "session": self.session,
        })
    }
}

/// Sanitize annotation text by removing control characters, collapsing runs of
/// whitespace to single spaces, and bounding total scalar length.
pub fn sanitize_annotation_text(input: &str) -> Option<String> {
    let mut out = String::new();
    let mut pending_space = false;
    for ch in input.chars() {
        if ch.is_control() {
            continue;
        }
        if ch.is_whitespace() {
            pending_space = !out.is_empty();
            continue;
        }
        if pending_space {
            out.push(' ');
            pending_space = false;
        }
        out.push(ch);
    }
    let trimmed = out.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut chars = trimmed.chars();
    let mut bounded: String = chars.by_ref().take(MAX_ANNOTATION_TEXT_CHARS).collect();
    if chars.next().is_some() {
        bounded.pop();
        bounded.push('…');
    }
    Some(bounded)
}

/// Parse a hex color (`#RGB`, `#RRGGBB`, `#RRGGBBAA`) or common color name.
pub fn parse_annotation_color(input: Option<&str>) -> Result<[u8; 4], String> {
    let Some(raw) = input.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(DEFAULT_ANNOTATION_COLOR);
    };
    match raw.to_ascii_lowercase().as_str() {
        "cyan" => return Ok([0x5E, 0xC0, 0xE8, 0xFF]),
        "blue" => return Ok([0x3B, 0x82, 0xF6, 0xFF]),
        "green" => return Ok([0x22, 0xC5, 0x5E, 0xFF]),
        "red" => return Ok([0xEF, 0x44, 0x44, 0xFF]),
        "amber" => return Ok([0xF5, 0x9E, 0x0B, 0xFF]),
        "orange" => return Ok([0xF9, 0x73, 0x16, 0xFF]),
        "yellow" => return Ok([0xEA, 0xB3, 0x08, 0xFF]),
        "purple" => return Ok([0xA8, 0x55, 0xF7, 0xFF]),
        "magenta" => return Ok([0xEC, 0x48, 0x99, 0xFF]),
        "white" => return Ok([0xFF, 0xFF, 0xFF, 0xFF]),
        _ => {}
    }

    let hex = raw.strip_prefix('#').unwrap_or(raw);
    let parse_byte = |slice: &str| {
        u8::from_str_radix(slice, 16)
            .map_err(|_| format!("invalid color '{raw}': expected hex (#RRGGBB) or named color"))
    };
    match hex.len() {
        3 => {
            let r = parse_byte(&hex[0..1])? * 17;
            let g = parse_byte(&hex[1..2])? * 17;
            let b = parse_byte(&hex[2..3])? * 17;
            Ok([r, g, b, 255])
        }
        6 => Ok([
            parse_byte(&hex[0..2])?,
            parse_byte(&hex[2..4])?,
            parse_byte(&hex[4..6])?,
            255,
        ]),
        8 => Ok([
            parse_byte(&hex[0..2])?,
            parse_byte(&hex[2..4])?,
            parse_byte(&hex[4..6])?,
            parse_byte(&hex[6..8])?,
        ]),
        _ => Err(format!(
            "invalid color '{raw}': expected #RGB, #RRGGBB, #RRGGBBAA, or named color"
        )),
    }
}

/// Default stroke width (in logical points) for an annotation kind.
pub const fn default_stroke_width(kind: AnnotationKind) -> f32 {
    match kind {
        AnnotationKind::Box => 2.5,
        AnnotationKind::Rect => 2.0,
        AnnotationKind::Circle => 2.5,
        AnnotationKind::Label => 1.25,
    }
}

/// Default translucent fill opacity in `0.0..=1.0` for an annotation kind.
pub const fn default_fill_alpha(kind: AnnotationKind) -> f32 {
    match kind {
        AnnotationKind::Box => 0.08,
        AnnotationKind::Rect => 0.22,
        AnnotationKind::Circle => 0.10,
        AnnotationKind::Label => 0.88,
    }
}

/// Outcome of one hardware pointer hover/click poll against the annotation store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HoverUpdate {
    /// True if visible annotation/hover pixels changed (requiring repaint).
    pub visual_changed: bool,
    /// Desired `NSWindow.ignoresMouseEvents` value after this update.
    /// Always `true` unless the pointer is directly inside an active dismiss pill.
    pub ignores_mouse_events: bool,
    /// Set to `Some(annotation_id)` when a click on the dismiss pill dismissed it.
    pub dismissed_id: Option<String>,
}

/// Insertion-ordered store of active vector annotations and hover-dismiss state.
#[derive(Debug, Default)]
pub struct AnnotationStore {
    items: IndexMap<String, OverlayAnnotation>,
    /// Dismissible annotation whose compact `×` control is currently revealed.
    hovered_annotation_id: Option<String>,
    /// Annotation whose `×` dismiss pill directly contains the hardware pointer.
    active_dismiss_target: Option<String>,
    /// Previous polled left-button state (for rising-edge click detection).
    was_mouse_down: bool,
}

impl AnnotationStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn get(&self, annotation_id: &str) -> Option<&OverlayAnnotation> {
        self.items.get(annotation_id)
    }

    pub fn iter(&self) -> impl Iterator<Item = &OverlayAnnotation> {
        self.items.values()
    }

    pub fn list(&self) -> Vec<&OverlayAnnotation> {
        self.items.values().collect()
    }

    pub fn has_dismissible(&self) -> bool {
        self.items.values().any(|ann| ann.dismissible)
    }

    pub fn has_expiring(&self) -> bool {
        self.items.values().any(|ann| ann.expires_at_ms.is_some())
    }

    pub fn hovered_annotation_id(&self) -> Option<&str> {
        self.hovered_annotation_id.as_deref()
    }

    pub fn active_dismiss_target(&self) -> Option<&str> {
        self.active_dismiss_target.as_deref()
    }

    /// Click-through invariant: `true` everywhere outside a revealed dismiss pill.
    pub fn should_ignore_mouse_events(&self) -> bool {
        self.active_dismiss_target.is_none()
    }

    /// Insert or replace an annotation by `annotation_id`.
    pub fn upsert(&mut self, mut annotation: OverlayAnnotation) -> Result<(), String> {
        annotation.text = annotation
            .text
            .as_deref()
            .and_then(sanitize_annotation_text);
        annotation.validate()?;
        let id = annotation.annotation_id.clone();
        let dismissible = annotation.dismissible;
        self.items.insert(id.clone(), annotation);
        if !dismissible {
            if self.hovered_annotation_id.as_deref() == Some(id.as_str()) {
                self.hovered_annotation_id = None;
            }
            if self.active_dismiss_target.as_deref() == Some(id.as_str()) {
                self.active_dismiss_target = None;
            }
        }
        Ok(())
    }

    /// Remove one annotation by `annotation_id`. Returns `true` if it existed.
    pub fn remove(&mut self, annotation_id: &str) -> bool {
        let removed = self.items.shift_remove(annotation_id).is_some();
        if removed {
            if self.hovered_annotation_id.as_deref() == Some(annotation_id) {
                self.hovered_annotation_id = None;
            }
            if self.active_dismiss_target.as_deref() == Some(annotation_id) {
                self.active_dismiss_target = None;
            }
        }
        removed
    }

    /// Remove all annotations. Returns how many were removed.
    pub fn clear(&mut self) -> usize {
        let count = self.items.len();
        self.items.clear();
        self.hovered_annotation_id = None;
        self.active_dismiss_target = None;
        count
    }

    /// Prune all annotations whose `expires_at_ms <= now_ms`. Returns count removed.
    pub fn prune_expired(&mut self, now_ms: u64) -> usize {
        let expired: Vec<String> = self
            .items
            .iter()
            .filter_map(|(id, ann)| ann.is_expired(now_ms).then(|| id.clone()))
            .collect();
        let count = expired.len();
        for id in expired {
            self.remove(&id);
        }
        count
    }

    /// Update selective hover-triggered dismiss state from a hardware pointer
    /// sample `(x, y)` in logical screen coordinates (top-left origin) and
    /// current left-mouse-button state.
    pub fn update_pointer_hover(
        &mut self,
        pointer: Option<(f64, f64)>,
        mouse_down: bool,
    ) -> HoverUpdate {
        let rising_click = mouse_down && !self.was_mouse_down;
        self.was_mouse_down = mouse_down;

        let prev_hovered = self.hovered_annotation_id.clone();
        let prev_dismiss = self.active_dismiss_target.clone();

        let Some((px, py)) = pointer else {
            self.hovered_annotation_id = None;
            self.active_dismiss_target = None;
            let visual_changed = prev_hovered.is_some() || prev_dismiss.is_some();
            return HoverUpdate {
                visual_changed,
                ignores_mouse_events: true,
                dismissed_id: None,
            };
        };

        // 1. Keep priority on the currently revealed dismiss pill so moving
        //    from an annotation onto its corner `×` pill never flickers off.
        let mut next_hovered: Option<String> = None;
        let mut next_dismiss: Option<String> = None;

        if let Some(current_id) = prev_hovered.as_deref() {
            if let Some(ann) = self.items.get(current_id).filter(|a| a.dismissible) {
                if ann.dismiss_control_rect().contains(px, py) {
                    next_hovered = Some(current_id.to_owned());
                    next_dismiss = Some(current_id.to_owned());
                }
            }
        }

        // 2. Otherwise hit-test dismissible annotations topmost-first (reverse
        //    insertion order).
        if next_hovered.is_none() {
            for ann in self.items.values().rev() {
                if !ann.dismissible {
                    continue;
                }
                if ann.hits_hover_body(px, py) {
                    next_hovered = Some(ann.annotation_id.clone());
                    if ann.dismiss_control_rect().contains(px, py) {
                        next_dismiss = Some(ann.annotation_id.clone());
                    }
                    break;
                }
            }
        }

        // 3. Rising-edge click directly inside an already-revealed `×` pill
        //    dismisses the annotation and immediately restores click-through.
        if rising_click {
            if let Some(target_id) = next_dismiss.as_deref() {
                if prev_hovered.as_deref() == Some(target_id) && self.remove(target_id) {
                    return HoverUpdate {
                        visual_changed: true,
                        ignores_mouse_events: true,
                        dismissed_id: Some(target_id.to_owned()),
                    };
                }
            }
        }

        self.hovered_annotation_id = next_hovered;
        self.active_dismiss_target = next_dismiss;

        let visual_changed =
            self.hovered_annotation_id != prev_hovered || self.active_dismiss_target != prev_dismiss;

        HoverUpdate {
            visual_changed,
            ignores_mouse_events: self.should_ignore_mouse_events(),
            dismissed_id: None,
        }
    }

    /// Handle an explicit pointer click at `(x, y)` (e.g. from AppKit event
    /// delivery when `ignoresMouseEvents == false`). Dismisses the hovered
    /// annotation if `(x, y)` lies inside its dismiss control rect and
    /// immediately restores `should_ignore_mouse_events() == true`.
    pub fn click_at(&mut self, x: f64, y: f64) -> Option<String> {
        let candidate = self
            .active_dismiss_target
            .clone()
            .or_else(|| self.hovered_annotation_id.clone())?;
        let hits = self
            .items
            .get(&candidate)
            .is_some_and(|ann| ann.dismissible && ann.dismiss_control_rect().contains(x, y));
        if hits && self.remove(&candidate) {
            Some(candidate)
        } else {
            None
        }
    }
}

// ── Font & geometry helpers ──────────────────────────────────────────────────

fn font() -> Option<&'static fontdue::Font> {
    static FONT: OnceLock<Option<fontdue::Font>> = OnceLock::new();
    FONT.get_or_init(|| {
        fontdue::Font::from_bytes(
            FONT_BYTES,
            fontdue::FontSettings {
                scale: 40.0,
                ..Default::default()
            },
        )
        .ok()
    })
    .as_ref()
}

#[derive(Debug, Clone, Copy)]
struct TextBounds {
    min_x: f32,
    min_y: f32,
    width: f32,
    height: f32,
}

fn text_layout(font: &fontdue::Font, text: &str, font_size: f32) -> Layout {
    let mut layout = Layout::new(CoordinateSystem::PositiveYDown);
    layout.reset(&LayoutSettings::default());
    layout.append(&[font], &TextStyle::new(text, font_size, 0));
    layout
}

fn text_bounds(layout: &Layout) -> Option<TextBounds> {
    let glyphs = layout.glyphs();
    if glyphs.is_empty() {
        return None;
    }
    let min_x = glyphs.iter().map(|g| g.x).fold(f32::INFINITY, f32::min);
    let max_x = glyphs
        .iter()
        .map(|g| g.x + g.width as f32)
        .fold(f32::NEG_INFINITY, f32::max);
    let min_y = glyphs.iter().map(|g| g.y).fold(f32::INFINITY, f32::min);
    let max_y = glyphs
        .iter()
        .map(|g| g.y + g.height as f32)
        .fold(f32::NEG_INFINITY, f32::max);
    Some(TextBounds {
        min_x,
        min_y,
        width: (max_x - min_x).max(0.0),
        height: (max_y - min_y).max(0.0),
    })
}

fn measure_label_pill_logical(
    text: &str,
    explicit_width: Option<f64>,
    explicit_height: Option<f64>,
) -> (f64, f64) {
    let (tw, th) = font()
        .and_then(|f| {
            let layout = text_layout(f, text, LABEL_FONT_SIZE);
            text_bounds(&layout).map(|b| (b.width as f64, b.height as f64))
        })
        .unwrap_or_else(|| (text.chars().count() as f64 * 7.0, 12.0));
    let w = explicit_width
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or_else(|| (tw + LABEL_PAD_X * 2.0).max(LABEL_MIN_WIDTH));
    let h = explicit_height
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or_else(|| (th + LABEL_PAD_Y * 2.0).max(LABEL_MIN_HEIGHT));
    (w, h)
}

fn rounded_rect_path(rect: Rect, radius: f32) -> Option<Path> {
    const K: f32 = 0.552_284_8;
    let x = rect.x();
    let y = rect.y();
    let width = rect.width();
    let height = rect.height();
    let r = radius.min(width * 0.5).min(height * 0.5).max(0.0);
    let mut pb = PathBuilder::new();
    pb.move_to(x + r, y);
    pb.line_to(x + width - r, y);
    pb.cubic_to(x + width - r + r * K, y, x + width, y + r - r * K, x + width, y + r);
    pb.line_to(x + width, y + height - r);
    pb.cubic_to(
        x + width,
        y + height - r + r * K,
        x + width - r + r * K,
        y + height,
        x + width - r,
        y + height,
    );
    pb.line_to(x + r, y + height);
    pb.cubic_to(
        x + r - r * K,
        y + height,
        x,
        y + height - r + r * K,
        x,
        y + height - r,
    );
    pb.line_to(x, y + r);
    pb.cubic_to(x, y + r - r * K, x + r - r * K, y, x + r, y);
    pb.close();
    pb.finish()
}

fn solid_paint(rgba: [u8; 4]) -> Paint<'static> {
    Paint {
        shader: tiny_skia::Shader::SolidColor(Color::from_rgba8(
            rgba[0], rgba[1], rgba[2], rgba[3],
        )),
        anti_alias: true,
        ..Default::default()
    }
}

fn paint_text(
    pm: &mut Pixmap,
    text: &str,
    font_size: f32,
    center_rect: Rect,
    text_rgba: [u8; 4],
) {
    let Some(f) = font() else {
        return;
    };
    let layout = text_layout(f, text, font_size);
    let Some(bounds) = text_bounds(&layout) else {
        return;
    };
    let origin_x = center_rect.x() + (center_rect.width() - bounds.width) * 0.5 - bounds.min_x;
    let origin_y = center_rect.y() + (center_rect.height() - bounds.height) * 0.5 - bounds.min_y;
    let alpha_scale = f32::from(text_rgba[3]) / 255.0;

    for glyph in layout.glyphs() {
        let (metrics, bitmap) = f.rasterize_config(glyph.key);
        if metrics.width == 0 || metrics.height == 0 {
            continue;
        }
        let Some(mut glyph_pm) = Pixmap::new(metrics.width as u32, metrics.height as u32) else {
            continue;
        };
        for (pixel, coverage) in glyph_pm
            .data_mut()
            .chunks_exact_mut(4)
            .zip(bitmap.iter().copied())
        {
            let a = (f32::from(coverage) * alpha_scale).round().clamp(0.0, 255.0) as u8;
            let af = f32::from(a) / 255.0;
            let pr = (f32::from(text_rgba[0]) * af).round() as u8;
            let pg = (f32::from(text_rgba[1]) * af).round() as u8;
            let pb = (f32::from(text_rgba[2]) * af).round() as u8;
            pixel.copy_from_slice(&[pr, pg, pb, a]);
        }
        pm.draw_pixmap(
            (origin_x + glyph.x).round() as i32,
            (origin_y + glyph.y).round() as i32,
            glyph_pm.as_ref(),
            &PixmapPaint::default(),
            Transform::identity(),
            None,
        );
    }
}

fn paint_caption_badge(
    pm: &mut Pixmap,
    text: &str,
    anchor_x: f32,
    anchor_y: f32,
    accent: [u8; 4],
    sf: f32,
) {
    let font_size = BADGE_FONT_SIZE * sf;
    let (tw, th) = font()
        .and_then(|f| {
            let layout = text_layout(f, text, font_size);
            text_bounds(&layout).map(|b| (b.width, b.height))
        })
        .unwrap_or((text.chars().count() as f32 * 6.5 * sf, 11.0 * sf));
    let pad_x = 7.0 * sf;
    let pad_y = 4.0 * sf;
    let badge_w = (tw + pad_x * 2.0).max(28.0 * sf);
    let badge_h = (th + pad_y * 2.0).max(18.0 * sf);
    let bx = anchor_x.clamp(2.0 * sf, (pm.width() as f32 - badge_w - 2.0 * sf).max(2.0 * sf));
    let by = if anchor_y - badge_h - 4.0 * sf >= 2.0 * sf {
        anchor_y - badge_h - 4.0 * sf
    } else {
        (anchor_y + 4.0 * sf).min((pm.height() as f32 - badge_h - 2.0 * sf).max(2.0 * sf))
    };
    let Some(rect) = Rect::from_xywh(bx, by, badge_w, badge_h) else {
        return;
    };
    let Some(path) = rounded_rect_path(rect, badge_h * 0.5) else {
        return;
    };
    pm.fill_path(
        &path,
        &solid_paint([16, 20, 28, 224]),
        FillRule::Winding,
        Transform::identity(),
        None,
    );
    pm.stroke_path(
        &path,
        &solid_paint([accent[0], accent[1], accent[2], 230]),
        &Stroke {
            width: 1.2 * sf,
            ..Default::default()
        },
        Transform::identity(),
        None,
    );
    paint_text(pm, text, font_size, rect, [255, 255, 255, 245]);
}

fn paint_dismiss_pill(
    pm: &mut Pixmap,
    rect_logical: LogicalRect,
    origin_x: f64,
    origin_y: f64,
    accent: [u8; 4],
    active: bool,
    sf: f32,
) {
    let s = f64::from(sf);
    let x = ((rect_logical.x - origin_x) * s) as f32;
    let y = ((rect_logical.y - origin_y) * s) as f32;
    let w = (rect_logical.width * s) as f32;
    let h = (rect_logical.height * s) as f32;
    let cx = x + w * 0.5;
    let cy = y + h * 0.5;
    let radius = w.min(h) * 0.5;

    let Some(circle) = PathBuilder::from_circle(cx, cy, radius) else {
        return;
    };
    let bg = if active {
        [0xE1, 0x1D, 0x48, 0xF2] // high-contrast rose/red on direct hover
    } else {
        [0x14, 0x18, 0x22, 0xE6] // dark neutral frosted circle
    };
    pm.fill_path(
        &circle,
        &solid_paint(bg),
        FillRule::Winding,
        Transform::identity(),
        None,
    );
    let rim = if active {
        [255, 255, 255, 245]
    } else {
        [accent[0], accent[1], accent[2], 230]
    };
    pm.stroke_path(
        &circle,
        &solid_paint(rim),
        &Stroke {
            width: 1.4 * sf,
            ..Default::default()
        },
        Transform::identity(),
        None,
    );

    // Draw crisp vector `×` glyph centered inside the pill.
    let arm = radius * 0.42;
    let mut pb = PathBuilder::new();
    pb.move_to(cx - arm, cy - arm);
    pb.line_to(cx + arm, cy + arm);
    pb.move_to(cx + arm, cy - arm);
    pb.line_to(cx - arm, cy + arm);
    if let Some(cross) = pb.finish() {
        pm.stroke_path(
            &cross,
            &solid_paint([255, 255, 255, 250]),
            &Stroke {
                width: 1.8 * sf,
                line_cap: LineCap::Round,
                line_join: LineJoin::Round,
                ..Default::default()
            },
            Transform::identity(),
            None,
        );
    }
}

/// Paint every active annotation in `store` into `pm`, plus the compact `×`
/// dismiss control for whichever dismissible annotation is currently hovered.
pub fn paint_annotations(
    pm: &mut Pixmap,
    store: &AnnotationStore,
    origin_x: f64,
    origin_y: f64,
    backing_scale: f32,
) {
    if store.is_empty() {
        return;
    }
    let sf = backing_scale.max(1.0);
    let s = f64::from(sf);

    for ann in store.iter() {
        let [r, g, b, base_a] = ann.color;
        let base_af = f32::from(base_a) / 255.0;
        let fill_a = (255.0 * ann.fill_alpha.clamp(0.0, 1.0) * base_af).round() as u8;
        let stroke_a = (240.0 * base_af).round() as u8;
        let stroke_w = ann.stroke_width * sf;

        match ann.kind {
            AnnotationKind::Box => {
                let bounds = ann.bounds();
                let bx = ((bounds.x - origin_x) * s) as f32;
                let by = ((bounds.y - origin_y) * s) as f32;
                let bw = (bounds.width * s) as f32;
                let bh = (bounds.height * s) as f32;
                if let Some(rect) = Rect::from_xywh(bx, by, bw, bh) {
                    if fill_a > 0 {
                        pm.fill_rect(rect, &solid_paint([r, g, b, fill_a]), Transform::identity(), None);
                    }
                    let mut pb = PathBuilder::new();
                    pb.push_rect(rect);
                    if let Some(path) = pb.finish() {
                        pm.stroke_path(
                            &path,
                            &solid_paint([r, g, b, stroke_a]),
                            &Stroke {
                                width: stroke_w,
                                ..Default::default()
                            },
                            Transform::identity(),
                            None,
                        );
                    }
                    // Corner accents (L-brackets at all four corners).
                    let corner = (bw.min(bh) * 0.22).clamp(6.0 * sf, 18.0 * sf);
                    let mut cpb = PathBuilder::new();
                    // Top-left
                    cpb.move_to(bx, by + corner);
                    cpb.line_to(bx, by);
                    cpb.line_to(bx + corner, by);
                    // Top-right
                    cpb.move_to(bx + bw - corner, by);
                    cpb.line_to(bx + bw, by);
                    cpb.line_to(bx + bw, by + corner);
                    // Bottom-right
                    cpb.move_to(bx + bw, by + bh - corner);
                    cpb.line_to(bx + bw, by + bh);
                    cpb.line_to(bx + bw - corner, by + bh);
                    // Bottom-left
                    cpb.move_to(bx + corner, by + bh);
                    cpb.line_to(bx, by + bh);
                    cpb.line_to(bx, by + bh - corner);
                    if let Some(corners) = cpb.finish() {
                        pm.stroke_path(
                            &corners,
                            &solid_paint([255, 255, 255, 240]),
                            &Stroke {
                                width: (stroke_w * 1.45).max(2.5 * sf),
                                line_cap: LineCap::Round,
                                line_join: LineJoin::Round,
                                ..Default::default()
                            },
                            Transform::identity(),
                            None,
                        );
                    }
                    if let Some(caption) = ann.text.as_deref() {
                        paint_caption_badge(pm, caption, bx, by, ann.color, sf);
                    }
                }
            }
            AnnotationKind::Rect => {
                let bounds = ann.bounds();
                let bx = ((bounds.x - origin_x) * s) as f32;
                let by = ((bounds.y - origin_y) * s) as f32;
                let bw = (bounds.width * s) as f32;
                let bh = (bounds.height * s) as f32;
                if let Some(rect) = Rect::from_xywh(bx, by, bw, bh) {
                    if let Some(path) = rounded_rect_path(rect, 6.0 * sf) {
                        if fill_a > 0 {
                            pm.fill_path(
                                &path,
                                &solid_paint([r, g, b, fill_a]),
                                FillRule::Winding,
                                Transform::identity(),
                                None,
                            );
                        }
                        pm.stroke_path(
                            &path,
                            &solid_paint([r, g, b, stroke_a]),
                            &Stroke {
                                width: stroke_w,
                                ..Default::default()
                            },
                            Transform::identity(),
                            None,
                        );
                    }
                    if let Some(caption) = ann.text.as_deref() {
                        paint_caption_badge(pm, caption, bx, by, ann.color, sf);
                    }
                }
            }
            AnnotationKind::Circle => {
                let cx = ((ann.x - origin_x) * s) as f32;
                let cy = ((ann.y - origin_y) * s) as f32;
                let radius = (ann.radius.unwrap_or(0.0).max(0.0) * s) as f32;
                if let Some(circle) = PathBuilder::from_circle(cx, cy, radius) {
                    if fill_a > 0 {
                        pm.fill_path(
                            &circle,
                            &solid_paint([r, g, b, fill_a]),
                            FillRule::Winding,
                            Transform::identity(),
                            None,
                        );
                    }
                    pm.stroke_path(
                        &circle,
                        &solid_paint([r, g, b, stroke_a]),
                        &Stroke {
                            width: stroke_w,
                            ..Default::default()
                        },
                        Transform::identity(),
                        None,
                    );
                    if let Some(caption) = ann.text.as_deref() {
                        paint_caption_badge(pm, caption, cx - radius, cy - radius, ann.color, sf);
                    }
                }
            }
            AnnotationKind::Label => {
                let bounds = ann.bounds();
                let lx = ((bounds.x - origin_x) * s) as f32;
                let ly = ((bounds.y - origin_y) * s) as f32;
                let lw = (bounds.width * s) as f32;
                let lh = (bounds.height * s) as f32;
                if let Some(rect) = Rect::from_xywh(lx, ly, lw, lh) {
                    if let Some(pill) = rounded_rect_path(rect, lh * 0.5) {
                        let bg_a = (235.0 * ann.fill_alpha.clamp(0.25, 1.0)).round() as u8;
                        pm.fill_path(
                            &pill,
                            &solid_paint([16, 20, 28, bg_a]),
                            FillRule::Winding,
                            Transform::identity(),
                            None,
                        );
                        pm.stroke_path(
                            &pill,
                            &solid_paint([r, g, b, stroke_a]),
                            &Stroke {
                                width: stroke_w.max(1.25 * sf),
                                ..Default::default()
                            },
                            Transform::identity(),
                            None,
                        );
                    }
                    if let Some(text) = ann.text.as_deref() {
                        paint_text(pm, text, LABEL_FONT_SIZE * sf, rect, [255, 255, 255, 248]);
                    }
                }
            }
        }

        // Reveal the compact `×` dismiss pill only when this dismissible
        // annotation is hovered by the user's hardware pointer.
        if ann.dismissible && store.hovered_annotation_id() == Some(ann.annotation_id.as_str()) {
            let active = store.active_dismiss_target() == Some(ann.annotation_id.as_str());
            paint_dismiss_pill(
                pm,
                ann.dismiss_control_rect(),
                origin_x,
                origin_y,
                ann.color,
                active,
                sf,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_box(id: &str, dismissible: bool, ttl_ms: Option<u64>) -> OverlayAnnotation {
        OverlayAnnotation {
            annotation_id: id.into(),
            kind: AnnotationKind::Box,
            x: 40.0,
            y: 50.0,
            width: 120.0.into(),
            height: 80.0.into(),
            radius: None,
            color: DEFAULT_ANNOTATION_COLOR,
            stroke_width: default_stroke_width(AnnotationKind::Box),
            fill_alpha: default_fill_alpha(AnnotationKind::Box),
            text: Some("Submit".into()),
            dismissible,
            ttl_ms,
            created_at_ms: 1_000,
            expires_at_ms: ttl_ms.map(|ttl| 1_000 + ttl),
            session: Some("sess-1".into()),
        }
    }

    fn non_empty_pixel_count(pm: &Pixmap) -> usize {
        pm.data().chunks_exact(4).filter(|px| px[3] > 0).count()
    }

    #[test]
    fn all_four_annotation_kinds_upsert_update_render_and_clear() {
        let mut store = AnnotationStore::new();

        let box_ann = sample_box("box-1", true, None);
        let rect_ann = OverlayAnnotation {
            annotation_id: "rect-1".into(),
            kind: AnnotationKind::Rect,
            x: 200.0,
            y: 50.0,
            width: Some(100.0),
            height: Some(60.0),
            radius: None,
            color: parse_annotation_color(Some("green")).unwrap(),
            stroke_width: default_stroke_width(AnnotationKind::Rect),
            fill_alpha: default_fill_alpha(AnnotationKind::Rect),
            text: Some("Region".into()),
            dismissible: true,
            ttl_ms: None,
            created_at_ms: 1_000,
            expires_at_ms: None,
            session: None,
        };
        let circle_ann = OverlayAnnotation {
            annotation_id: "circle-1".into(),
            kind: AnnotationKind::Circle,
            x: 100.0,
            y: 220.0,
            width: None,
            height: None,
            radius: Some(32.0),
            color: parse_annotation_color(Some("#F59E0B")).unwrap(),
            stroke_width: default_stroke_width(AnnotationKind::Circle),
            fill_alpha: default_fill_alpha(AnnotationKind::Circle),
            text: None,
            dismissible: true,
            ttl_ms: None,
            created_at_ms: 1_000,
            expires_at_ms: None,
            session: None,
        };
        let label_ann = OverlayAnnotation {
            annotation_id: "label-1".into(),
            kind: AnnotationKind::Label,
            x: 200.0,
            y: 200.0,
            width: None,
            height: None,
            radius: None,
            color: parse_annotation_color(Some("purple")).unwrap(),
            stroke_width: default_stroke_width(AnnotationKind::Label),
            fill_alpha: default_fill_alpha(AnnotationKind::Label),
            text: Some("Target field".into()),
            dismissible: true,
            ttl_ms: None,
            created_at_ms: 1_000,
            expires_at_ms: None,
            session: None,
        };

        // Verify every kind individually renders non-empty pixels.
        for ann in [box_ann.clone(), rect_ann.clone(), circle_ann.clone(), label_ann.clone()] {
            let mut single = AnnotationStore::new();
            single.upsert(ann.clone()).unwrap();
            let mut pm = Pixmap::new(400, 320).unwrap();
            paint_annotations(&mut pm, &single, 0.0, 0.0, 1.0);
            assert!(
                non_empty_pixel_count(&pm) > 50,
                "kind {:?} should paint visible pixels",
                ann.kind
            );
            store.upsert(ann).unwrap();
        }
        assert_eq!(store.len(), 4);

        // Upsert with same annotation_id updates in-place without duplicating.
        let mut updated = box_ann;
        updated.text = Some("Updated".into());
        updated.color = parse_annotation_color(Some("red")).unwrap();
        store.upsert(updated).unwrap();
        assert_eq!(store.len(), 4);
        assert_eq!(store.get("box-1").unwrap().text.as_deref(), Some("Updated"));

        // Remove one, then clear the rest.
        assert!(store.remove("rect-1"));
        assert!(!store.remove("rect-1"));
        assert_eq!(store.len(), 3);
        assert_eq!(store.clear(), 3);
        assert!(store.is_empty());
    }

    #[test]
    fn ttl_expiry_prunes_only_expired_annotations_and_restores_click_through() {
        let mut store = AnnotationStore::new();
        store.upsert(sample_box("ephemeral", true, Some(500))).unwrap();
        store.upsert(sample_box("persistent", true, None)).unwrap();

        // Hover directly on ephemeral's dismiss pill so ignores_mouse_events is false.
        let pill = store.get("ephemeral").unwrap().dismiss_control_rect();
        let (cx, cy) = pill.center();
        let _ = store.update_pointer_hover(Some((60.0, 70.0)), false);
        // Move to ephemeral's pill (persistent is on top of ephemeral in z-order,
        // so use distinct coordinates or remove persistent first — here test
        // directly by removing persistent's overlap).
        store.remove("persistent");
        store
            .upsert(OverlayAnnotation {
                annotation_id: "persistent".into(),
                x: 260.0,
                ..sample_box("persistent", true, None)
            })
            .unwrap();
        let u1 = store.update_pointer_hover(Some((60.0, 70.0)), false);
        assert!(u1.ignores_mouse_events);
        let u2 = store.update_pointer_hover(Some((cx, cy)), false);
        assert!(!u2.ignores_mouse_events);

        // Before TTL expires (now_ms = 1499): both remain.
        assert_eq!(store.prune_expired(1_499), 0);
        assert_eq!(store.len(), 2);

        // At TTL expiry (now_ms = 1500): ephemeral is pruned and click-through restores.
        assert_eq!(store.prune_expired(1_500), 1);
        assert!(store.get("ephemeral").is_none());
        assert!(store.get("persistent").is_some());
        assert!(store.should_ignore_mouse_events());
    }

    #[test]
    fn selective_hover_dismiss_keeps_ignores_mouse_events_true_everywhere_outside_pill() {
        let mut store = AnnotationStore::new();
        store.upsert(sample_box("a1", true, None)).unwrap();

        let ann = store.get("a1").unwrap().clone();
        let pill = ann.dismiss_control_rect();
        let (pill_cx, pill_cy) = pill.center();

        // 1. Pointer outside annotation: no pill revealed, click-through true.
        let out = store.update_pointer_hover(Some((5.0, 5.0)), false);
        assert!(out.ignores_mouse_events);
        assert_eq!(store.hovered_annotation_id(), None);
        assert!(store.should_ignore_mouse_events());

        // 2. Pointer over annotation body (outside dismiss pill): pill revealed,
        //    but ignores_mouse_events STAYS TRUE so underlying app is clickable.
        let body = store.update_pointer_hover(Some((80.0, 90.0)), false);
        assert!(body.visual_changed);
        assert!(body.ignores_mouse_events);
        assert_eq!(store.hovered_annotation_id(), Some("a1"));
        assert_eq!(store.active_dismiss_target(), None);

        // Verify the revealed pill paints additional pixels.
        let mut pm_hovered = Pixmap::new(300, 200).unwrap();
        paint_annotations(&mut pm_hovered, &store, 0.0, 0.0, 1.0);

        // 3. Pointer moves directly onto the compact dismiss pill:
        //    ignores_mouse_events toggles to false ONLY for this pill.
        let on_pill = store.update_pointer_hover(Some((pill_cx, pill_cy)), false);
        assert!(on_pill.visual_changed);
        assert!(!on_pill.ignores_mouse_events);
        assert_eq!(store.active_dismiss_target(), Some("a1"));
        assert!(!store.should_ignore_mouse_events());

        // 4. Leaving the pill immediately restores ignores_mouse_events = true.
        let left_pill = store.update_pointer_hover(Some((80.0, 90.0)), false);
        assert!(left_pill.ignores_mouse_events);
        assert_eq!(store.active_dismiss_target(), None);
        assert!(store.should_ignore_mouse_events());

        // 5. Re-enter pill and click: dismisses annotation and IMMEDIATELY
        //    restores ignores_mouse_events = true.
        let re_enter = store.update_pointer_hover(Some((pill_cx, pill_cy)), false);
        assert!(!re_enter.ignores_mouse_events);

        let clicked = store.update_pointer_hover(Some((pill_cx, pill_cy)), true);
        assert_eq!(clicked.dismissed_id.as_deref(), Some("a1"));
        assert!(clicked.ignores_mouse_events);
        assert!(store.is_empty());
        assert!(store.should_ignore_mouse_events());

        // Also check that a fresh pixel render after dismissal is completely blank.
        let mut pm_after = Pixmap::new(300, 200).unwrap();
        paint_annotations(&mut pm_after, &store, 0.0, 0.0, 1.0);
        assert_eq!(non_empty_pixel_count(&pm_after), 0);
        assert!(non_empty_pixel_count(&pm_hovered) > 0);
    }

    #[test]
    fn held_mouse_drag_entering_dismiss_pill_does_not_accidentally_dismiss() {
        let mut store = AnnotationStore::new();
        store.upsert(sample_box("drag-safe", true, None)).unwrap();
        let pill = store.get("drag-safe").unwrap().dismiss_control_rect();
        let (cx, cy) = pill.center();

        // Mouse is already held down outside the pill (user dragging).
        let _ = store.update_pointer_hover(Some((80.0, 90.0)), true);
        // Drag passes over the dismiss pill while still held down: no dismiss.
        let sweep = store.update_pointer_hover(Some((cx, cy)), true);
        assert_eq!(sweep.dismissed_id, None);
        assert_eq!(store.len(), 1);
    }

    #[test]
    fn large_circle_dismiss_pill_anchors_on_perimeter_without_hover_gap() {
        let mut store = AnnotationStore::new();
        let circle = OverlayAnnotation {
            annotation_id: "big-circle".into(),
            kind: AnnotationKind::Circle,
            x: 200.0,
            y: 200.0,
            width: None,
            height: None,
            radius: Some(100.0),
            color: DEFAULT_ANNOTATION_COLOR,
            stroke_width: default_stroke_width(AnnotationKind::Circle),
            fill_alpha: default_fill_alpha(AnnotationKind::Circle),
            text: None,
            dismissible: true,
            ttl_ms: None,
            created_at_ms: 1_000,
            expires_at_ms: None,
            session: None,
        };
        let pill = circle.dismiss_control_rect();
        let (cx, cy) = pill.center();
        // Pill center sits right on the circle perimeter (distance == radius).
        assert!(((cx - 200.0).hypot(cy - 200.0) - 100.0).abs() < 1.0);
        assert!(circle.hits_hover_body(cx, cy));

        store.upsert(circle).unwrap();
        // Blind click before pill was revealed does not dismiss.
        let blind = store.update_pointer_hover(Some((cx, cy)), true);
        assert_eq!(blind.dismissed_id, None);
        assert_eq!(store.len(), 1);

        // Release and click once revealed via direct click_at -> dismisses and restores click-through.
        let _ = store.update_pointer_hover(Some((cx, cy)), false);
        assert!(!store.should_ignore_mouse_events());
        assert_eq!(store.click_at(cx, cy).as_deref(), Some("big-circle"));
        assert!(store.should_ignore_mouse_events());
    }
}
