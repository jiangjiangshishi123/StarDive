# StarDive Client Contract Fixtures

This directory holds machine-readable cross-platform test fixtures and the bidirectional parity ledger enforcing the [StarDive Brain↔Client Contract Specification](../../docs/design/client-contract.md) across:

- **Shared Python Brain**: `src/freefall/` → verified by [`tests/test_client_contract.py`](../../tests/test_client_contract.py)
- **macOS Swift Client**: `app/Sources/FreefallCore/` + `FreefallClient/` → verified by [`app/Tests/FreefallCoreTests/ClientContractTests.swift`](../../app/Tests/FreefallCoreTests/ClientContractTests.swift) and [`app/Tests/FreefallClientTests/ClientContractClientTests.swift`](../../app/Tests/FreefallClientTests/ClientContractClientTests.swift)
- **Windows / Linux Rust Client**: `clients/core/` + `clients/windows/` → verified by [`clients/core/tests/client_contract.rs`](../../clients/core/tests/client_contract.rs)

Run the three contract test suites directly from the repo root:

- Python: `.venv/bin/python -m pytest tests/test_client_contract.py`
- macOS Swift: `app/scripts/test.sh --filter ClientContract`
- Rust (Windows / Linux): `cargo test --locked --manifest-path clients/Cargo.toml -p freefall-client-core --test client_contract`

## Files

| File | Purpose | Runners |
| --- | --- | --- |
| `parity_matrix.json` | **Bidirectional macOS ↔ Windows capability & security ledger (Scheme A)** — prevents either platform from silently drifting away from the other | Python (live), Swift (schema), Rust (schema) |
| `native_voice_input_cases.json` | Session-only transcript observations for ordinary input and repetition for restricted turns without reliable evidence (`CAP-AUDIO-02` / `R-AUDIO-02`) | Python (`test_native_voice_input.py`), Swift and Rust (question decoding) |
| `live_step_cause_cases.json` | Optional Live timing causes and rejected private or unallowlisted fields (`CAP-DIAG-01` / `R-TIME-12`) | Python and Windows bridge, Swift diagnostics, Rust wire exclusion |
| `realtime_connection_cases.json` | Local connection timing records and rejected fields (`CAP-DIAG-02` / `R-TIME-13`) | Python and Windows bridge, Swift diagnostics, Rust wire exclusion |
| `planner_completion_cases.json` | Ordinary planner judgments, unverified claims and repeated input after a client receipt (`CAP-AGENTOS-04`) | Shared Python brain with simulated macOS and Windows clients |
| `budget_params.json` | Canonical per-task token budget defaults, presets (`0 / 1M / 2M / 5M`), soft-checkpoint defaults (`0`), and untrusted CWD keys | Python (live), Swift (schema), Rust (schema) |
| `platform_params.json` | Shared invariant constants & sanctioned OS adaptations — 100% live-asserted against production code | Python (live), Swift (live), Rust (live) |
| `live_longform_cases.json` | Long-form interruption, hold and scope notices before a visible draft, then a draft and one final answer across a delayed duplex handshake (`CAP-PROTO-03`) | Python (routing and cleanup), Swift, Rust and Windows UI (draft replacement and next answer) |
| `voice_steering_cases.json` | Spoken directions, matched options, retained constraints and task corrections (`CAP-PROTO-03` / `R-SESS-13`) | Shared Python Live brain with simulated macOS and Windows clients |
| `native_private_task_cases.json` | Session and request restrictions on native tasks, including clarification, tool replies, revision learning and resuming memory (`CAP-UX-05` / `R-PROD-08`) | Shared Python brain with simulated macOS and Windows clients |
| `explicit_memory_pause_cases.json` | Pausing and resuming an explicit Live database on a held or recreated agent (`CAP-UX-05` / `R-PROD-08`) | Shared Python brain with simulated macOS and Windows clients |
| `error_codes.json` | Canonical wire error code catalog (aligned 1:1 with `seed_trace.ERRORS` and `protocol/freefall-protocol.v1.json`), `CommandResult` schema cases, `WireSink` zero-delivery cases, and end-to-end client receipt probes | Python, Swift (`FreefallClientTests`), Rust |
| `readonly_view_cases.json` | Full-screen heartbeat and native inspect continuity, crop ownership and terminal notices (`CAP-VISION-02`) | Python (`test_qwen_readonly_view.py`), Swift and Rust (frame request and terminal notice decoding) |
| `error_feedback_cases.json` | Structured `ErrorEvent` display-decision, settings-pane routing, and non-rewriting pass-through cases (`CAP-UX-02` / `A8`) | Python, Swift, Rust (`client_contract.rs` wire decode + `session_host.rs` routing) |
| `unsupported_ui_cases.json` | Recovering an answer after an unsupported component, shared attempt limits and truthful terminal feedback (CAP-UX-02) | Python Live tests for both clients |
| `file_fallback_cases.json` | No-action file claim after the existing correction budget, standalone task error and non-final Live notice (`CAP-FILE-01`) | Python (`test_qwen_file_fallback.py`), Swift and Rust (wire decode), macOS and Windows (completion counters and next answer) |
| `no_change_completion_cases.json` | Evidence after cropped clicks or repeated unchanged inputs, one additional observation per turn and no unverified success (`CAP-AX-INSPECT-01`) | Shared Python brain (`test_qwen_no_change_recovery.py`), simulated macOS and Windows hosts |
| `gate1_cases.json` | Gate 1 temporal/epoch/takeover-cooldown & Gate 2–5 `FinalReviewGate` traces | Python (schema), Swift, Rust |
| `arbiter_cases.json` | Physical takeover `InputArbiter` & double-Esc `KillSwitch` traces | Python (schema), Swift, Rust |
| `uncertain_input_cases.json` | Standalone resume phrases and questions after an unacknowledged Live click or text input (`R-RCPT-10`) | Python (session and wire events), Swift and Rust (question decoding) |
| `takeover_resume_cases.json` | Initial and follow-up questions over text and Live, with no options or approval tokens | Python, Swift, Rust |
| `keys_cases.json` | Key alias normalization & combo parsing (`press`, `hold`, `release`) | Python (`darwin` + `win32`), Swift, Rust |
| `open_resolution.json` | Symmetric `CAP-OPEN-01` open target resolution fixtures (URL scheme/format validation, well-known & plain folder resolution, multi-ID app matching with `Identity` > `Localized` and fail-closed ties) | Python, Swift (`FreefallClientTests`), Rust (`freefall-windows` + `client_contract.rs`) |
| `self_quit_cases.json` | Symmetric `CAP-QUIT-01` / `R-QUIT-01` self-quit wire validation, `app.quit` capability opt-in gating, and fail-closed client execution gate matrix | Python, Swift (`FreefallClientTests`), Rust (`client_contract.rs`) |
| `plan_cases.json` | Cross-runner `EventPlan` fixtures (click, double, adaptive & polyline drag, scroll rounding, press modifier ordering, idempotent hold/release, UTF-16/CRLF chunking) | Python, Swift, Rust |
| `ax_guard_cases.json` | Cross-runner Gate 4 semantic safety fixtures (keywords, safe compounds, `help`/`identifier`, destructive chords, `R-G4-07` Backspace, fail-closed AX timeout) | Python (schema), Swift (`FreefallClientTests`), Rust |
| `client_state_cases.json` | Real wire-shape `client.state` fixtures serialized from macOS & Windows validated against `protocol/freefall-protocol.v1.json` and Python `WireGate` / `is_terminal_context` | Python, Swift (decode), Rust (decode/shape) |
| `platform_forks_allowlist.json` | Baseline ceiling on `resolve_platform` / `sys.platform` / `.platform` sites in `src/freefall/{server,live,safety,brain}/` and known pre-Phase-2 unregistered client error tokens | Python |
| `pending_{python,swift,rust}.json` | Strict bidirectional divergence trackers: unlisted divergences fail immediately, and listed cases MUST fail until fixed so stale entries are deleted promptly | Python, Swift, Rust |

The `visual_advisor` section of [budget_params.json](budget_params.json) defines round limits and cooldowns. When a fallback is available, the primary stream can use at most 6 seconds of the shared 10-second round. Neither stream can run past the task deadline. [Advisor tests](../../tests/test_visual_advisor_budget.py) exercise timeouts, cancellation and remaining time.

## Rules for Contributors & AI Agents

1. **Bidirectional Parity (Scheme A)**: Neither macOS nor Windows may add or alter a user-facing product capability, safety gate, or security hardening unilaterally. Implement both sides together, or explicitly register the other platform as `"status": "pending"` with `"reason"` and `"tracking"` in `parity_matrix.json`.
2. **Fixture Is the Source of Truth**: Encode target contract behavior in the JSON fixtures, never bug-compatibility workarounds. Track temporary known bugs in `pending_*.json` and delete them as soon as the fix lands.
3. **No Secret / Local Path Contamination**: Keep all fixture paths repo-relative and all tokens strictly synthetic.
