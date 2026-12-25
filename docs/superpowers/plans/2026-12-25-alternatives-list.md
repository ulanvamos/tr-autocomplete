# Alternatives list on ↑ — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Executed natively in one session.

**Goal:** ↑ opens a list of up to 3 suggestions; ↑/↓ move, the accept key inserts.

**Architecture:** The hook decides from one shared atomic (`LIST_KEYS_OFF/READY/OPEN`) whether ↑/↓/Esc are ours. The controller collects the alternatives in `tick` once a suggestion has settled, so they are ready before ↑. The renderer draws a list when `RenderCommand.list` has rows.

**Tech Stack:** Rust, Win32 hook, Direct2D. **Spec:** `docs/superpowers/specs/2026-12-25-alternatives-list-design.md`

## Global Constraints
- At most 3 rows, best first in data and at the bottom on screen; fewer than 2 means ↑ goes to the app.
- Only unmodified ↑/↓/Esc; the hook path stays atomics + `try_send`.
- Setting `show_alternatives`, default `true`.

## Review Focus
- Focus or menu change while the list is open: keys are released at once.
- Key-up of a swallowed arrow must not reach the app, and one we did not swallow must.
- Typing while another row is selected continues from the best suggestion.
- A model answer arriving while the list is open must not change it.
- Alternatives of a chained word bring their leading space.

### Task 1: Hook (`core-types/types.rs`, `win-platform/hook.rs`, `lib.rs`)
- [x] `EditAction::MoveSelection { up: bool, timestamp_ms: u64 }`, `list_key(vk, down, &ModifierState, state: u8) -> Option<ListKey>`; tests for each state, modifiers, key-up bookkeeping.

### Task 2: Controller (`daemon/controller.rs`, `config.rs`)
- [x] `collect_alternatives`, `move_selection`, `close_list`, `with_list_keys_flag`, `set_show_alternatives`; tests for open, move, close, accept+undo, type, Esc, chain, single candidate, setting off.

### Task 3: Overlay (`core-types/types.rs`, `overlay-ui/layout.rs`, `renderer.rs`)
- [x] `RenderCommand { list: Vec<String>, selected: usize }`; geometry above the caret, below when there is no room; real render test.

### Task 4: Setting and docs (`settings.rs`, `dashboard.rs`, `dashboard.html`, `app.rs`, usage readme)

### Task 5: Clippy, all tests, replay with the real model, look at the rendered list.
