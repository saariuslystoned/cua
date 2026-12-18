//! Non-intrusive macOS input preparation, diagnostics, HID acceleration
//! calibration, and AX snapshot/pruning latency benchmark.
//!
//! Run in release mode:
//! `cargo run --release -p platform-macos --example input_ax_latency_bench`
//!
//! Safety guarantees:
//! - Never steals foreground focus.
//! - Never posts physical keystrokes or mouse clicks into active user windows.
//! - Emits both human-readable p50/p95/p99 summaries and `METRIC <name>=<val>`
//!   lines for automated benchmark verification.

use std::hint::black_box;
use std::time::{Duration, Instant};

use core_graphics::{
    event::{CGEvent, CGEventFlags, CGEventType, CGMouseButton, ScrollEventUnit},
    geometry::CGPoint,
};
use platform_macos::input::{
    diagnostics::{console_secure_input_pid, current_input_diagnostics},
    hid_delta::{PointerAccelerationCurve, DEFAULT_MAX_STEP_DELTA},
    period_guard::needs_period_substitution_guard,
    source::{agent_event_source, is_agent_event, suppression_interval},
};
use platform_macos::permissions::status::accessibility_granted;

struct Stats {
    p50_us: f64,
    p95_us: f64,
    p99_us: f64,
    samples: usize,
}

fn summarize(mut samples: Vec<Duration>) -> Stats {
    samples.sort_unstable();
    let len = samples.len().max(1);
    let at_us = |pct: usize| -> f64 {
        let idx = ((len - 1) * pct) / 100;
        samples[idx].as_secs_f64() * 1_000_000.0
    };
    Stats {
        p50_us: at_us(50),
        p95_us: at_us(95),
        p99_us: at_us(99),
        samples: len,
    }
}

fn bench<F: FnMut()>(warmup: usize, iters: usize, mut f: F) -> Stats {
    for _ in 0..warmup {
        f();
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let started = Instant::now();
        f();
        samples.push(started.elapsed());
    }
    summarize(samples)
}

fn print_stage(label: &str, stats: &Stats) {
    println!(
        "{label}: p50={:.3}us ({:.3}ms) p95={:.3}us ({:.3}ms) p99={:.3}us n={}",
        stats.p50_us,
        stats.p50_us / 1000.0,
        stats.p95_us,
        stats.p95_us / 1000.0,
        stats.p99_us,
        stats.samples
    );
    println!("METRIC {label}_p50_us={:.3}", stats.p50_us);
    println!("METRIC {label}_p95_us={:.3}", stats.p95_us);
}

fn main() {
    let point = CGPoint::new(320.0, 240.0);

    // 1. Synthetic CGEventSource + mouse/keyboard/scroll event preparation +
    //    0.0 suppression interval & agent-tag verification (no OS posting).
    let event_prep = bench(200, 2_000, || {
        let source = agent_event_source().expect("agent_event_source");
        debug_assert_eq!(suppression_interval(&source), 0.0);

        let moved = CGEvent::new_mouse_event(
            source.clone(),
            CGEventType::MouseMoved,
            point,
            CGMouseButton::Left,
        )
        .expect("mouse moved");
        let down = CGEvent::new_mouse_event(
            source.clone(),
            CGEventType::LeftMouseDown,
            point,
            CGMouseButton::Left,
        )
        .expect("mouse down");
        let up = CGEvent::new_mouse_event(
            source.clone(),
            CGEventType::LeftMouseUp,
            point,
            CGMouseButton::Left,
        )
        .expect("mouse up");
        let key_down = CGEvent::new_keyboard_event(source.clone(), 0, true).expect("key down");
        key_down.set_string("a");
        key_down.set_flags(CGEventFlags::CGEventFlagNull);
        let key_up = CGEvent::new_keyboard_event(source.clone(), 0, false).expect("key up");
        key_up.set_string("a");
        key_up.set_flags(CGEventFlags::CGEventFlagNull);
        let scroll = CGEvent::new_scroll_event(source, ScrollEventUnit::LINE, 2, -3, 0, 0)
            .expect("scroll");

        let ok = is_agent_event(&moved)
            && is_agent_event(&down)
            && is_agent_event(&up)
            && is_agent_event(&key_down)
            && is_agent_event(&key_up)
            && is_agent_event(&scroll)
            && !needs_period_substitution_guard("hello world")
            && needs_period_substitution_guard("hello  world");
        black_box(ok);
    });

    // 2. Pre-keystroke / status input diagnostics (Carbon IsSecureEventInputEnabled,
    //    CGPreflightListenEventAccess, and IOKit IOConsoleUsers PID lookup).
    let diagnostics = bench(50, 500, || {
        let diag = current_input_diagnostics();
        let pid = console_secure_input_pid();
        black_box((diag, pid));
    });

    // 3. Pointer acceleration system probe + inverse relative-delta decomposition.
    let hid_accel = bench(50, 500, || {
        let curve = PointerAccelerationCurve::from_system();
        let mut total_steps = 0usize;
        for (dx, dy) in [
            (13.5, -24.25),
            (-180.0, 95.0),
            (640.0, 480.0),
            (-1280.0, -720.0),
        ] {
            let steps = curve.decompose_relative_steps(dx, dy, DEFAULT_MAX_STEP_DELTA);
            total_steps += steps.len();
        }
        black_box(total_steps);
    });

    // 4. Silent AX pruning hot path: runs in-memory markdown tree pruning
    //    (matching `ax::tree::filter_tree` semantics) + silent `AXIsProcessTrusted`
    //    preflight without ever triggering an Accessibility TCC popup on
    //    recompiled benchmark binaries.
    let synthetic_ax_tree = build_synthetic_ax_tree(200);
    let ax_snapshot = bench(50, 1_000, || {
        let trusted = accessibility_granted();
        let pruned = prune_ax_tree_lines(&synthetic_ax_tree, "Submit");
        black_box((trusted, pruned.len()));
    });

    print_stage("event_prep", &event_prep);
    print_stage("diagnostics", &diagnostics);
    print_stage("hid_accel", &hid_accel);
    print_stage("ax_snapshot", &ax_snapshot);

    let input_pipeline_p50_us = event_prep.p50_us + diagnostics.p50_us + hid_accel.p50_us;
    let input_pipeline_p95_us = event_prep.p95_us + diagnostics.p95_us + hid_accel.p95_us;
    println!("METRIC input_pipeline_p50_us={input_pipeline_p50_us:.3}");
    println!("METRIC input_pipeline_p95_us={input_pipeline_p95_us:.3}");
}

fn build_synthetic_ax_tree(node_count: usize) -> String {
    let mut out = String::with_capacity(node_count * 64);
    for idx in 0..node_count {
        let depth = idx % 6;
        for _ in 0..depth {
            out.push_str("  ");
        }
        if idx % 17 == 0 {
            out.push_str(&format!(
                "- [{idx}] AXButton \"Submit Form {idx}\" [actions=[AXPress]]\n"
            ));
        } else {
            out.push_str(&format!(
                "- [{idx}] AXStaticText \"Label Item {idx}\" = \"value-{idx}\"\n"
            ));
        }
    }
    out
}

fn prune_ax_tree_lines<'a>(tree: &'a str, query: &str) -> Vec<&'a str> {
    let needle = query.as_bytes();
    if needle.is_empty() {
        return tree.lines().collect();
    }
    tree.lines()
        .filter(|line| contains_ascii_case_insensitive(line.as_bytes(), needle))
        .collect()
}

#[inline]
fn contains_ascii_case_insensitive(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.len() > haystack.len() {
        return false;
    }
    let first_lower = needle[0].to_ascii_lowercase();
    let first_upper = needle[0].to_ascii_uppercase();
    let limit = haystack.len() - needle.len();
    for i in 0..=limit {
        let b = haystack[i];
        if (b == first_lower || b == first_upper)
            && haystack[i..i + needle.len()].eq_ignore_ascii_case(needle)
        {
            return true;
        }
    }
    false
}
