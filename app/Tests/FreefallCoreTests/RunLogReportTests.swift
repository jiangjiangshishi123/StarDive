@testable import FreefallCore
import Testing

@Suite struct RunLogReportTests {
    let hint = "Run log may be incomplete. Check free disk space and write permissions for the log folder."

    @Test(arguments: ["run log stopped: cannot write ", "run log may be incomplete: cannot close "], ["\n", "\r\n"])
    func theReportKeepsOnlyTheHint(prefix: String, newline: String) {
        let warning = prefix + "private folder/run.jsonl: private OS message"
        let log = ["brain listening", warning, "task 7 done: private summary"].joined(separator: newline)
        let result = DiagnosticReport.safeLines(log, secrets: [])
        #expect(result.lines == ["brain listening", hint, "task 7 done"])
        #expect(result.left == 0)
    }

    @Test(arguments: ["", "    ", "\t"])
    func aWarningCannotBeCopiedByTracebackHandling(indent: String) {
        let result = DiagnosticReport.safeLines("""
            Traceback (most recent call last):
            \(indent)run log stopped: cannot write private-folder/run.jsonl: private OS message
            task 8 done: private summary
            """, secrets: [])
        #expect(result.lines == ["Traceback (most recent call last):", hint, "task 8 done"])
    }

    @Test(arguments: ["", "  ", "\t "])
    func aWarningAfterACarriageReturnReplacesTheWholeLine(indent: String) {
        let log = "provider ready\r\(indent)run log may be incomplete: cannot close private.jsonl: private reason"
        #expect(DiagnosticReport.safeLines(log, secrets: []).lines == [hint])
    }

    @Test func similarLinesStayOut() {
        let result = DiagnosticReport.safeLines("""
            run log stopped: cannot write
            run log may be incomplete: cannot close
            run log stopped: cannot read private.jsonl
              run log stopped: cannot write private.jsonl
            task 1 done: run log stopped: cannot write private.jsonl
            """, secrets: [])
        #expect(result.lines == ["task 1 done"] && result.left == 4)
    }

    @Test func theHintCountsTowardsTheLimit() {
        let result = DiagnosticReport.safeLines("""
            brain listening
            run log stopped: cannot write private.jsonl: private reason
            task 9 done: private summary
            """, secrets: [], limit: 2)
        #expect(result.lines == [hint, "task 9 done"])
        #expect(result.left == 1)
    }

    @Test func sanitizedAgentTraceLinesAreKeptAndTamperedLinesAreDropped() {
        let validStep = "agent.trace ts=2026-12-25T06:35:12Z agent=stardive sid=a1b2c3d4 turn=1 step=2 idx=1 ev=step in=voice mode=drive tier=inspect inspect_src=model hires=ok src=2048x1280 sent=1024x640 tiles=640 roi=1 wire_b=196210 verbs=click ctrl=observe rcpt=dispatched ttft_ms=19 dur_ms=420 in_tok=1216 out_tok=8 jpeg_q=89 jpeg_sub=0"
        let validTiming = "agent.trace ts=2026-12-25T06:35:12Z agent=stardive sid=a1b2c3d4 turn=1 step=2 idx=1 ev=timing in=voice mode=drive fseq=42 cap_send_ms=14 frame_age_ms=22 prep_ms=9 submit_tok_ms=195 ttft_ms=180 tok_ready_ms=35 disp_ack_ms=28 send_inj_ms=290 cap_inj_ms=304 dur_ms=260"
        let validDowngraded = "agent.trace ts=2026-12-25T06:35:13Z agent=stardive sid=a1b2c3d4 turn=1 step=3 idx=2 ev=step in=voice mode=drive tier=inspect inspect_src=click_loop hires=ok src=2048x1280 sent=1280x768 tiles=960 downgraded=1 wire_b=240100 verbs=click ctrl=observe rcpt=dispatched ttft_ms=25 dur_ms=460 jpeg_q=64 jpeg_sub=2"
        let validCode = "agent.trace ts=2026-12-26T05:00:00Z agent=stardive sid=a1b2c3d4 turn=1 step=1 idx=0 ev=step in=voice mode=drive ctrl=failed rcpt=error err=ConnectionClosedError code=4400"
        let validPermDenied = "agent.trace ts=2026-12-28T03:00:00Z agent=stardive sid=a1b2c3d4 turn=1 step=1 idx=0 ev=step in=voice mode=drive ctrl=failed rcpt=post_permission_denied err=post_permission_denied"
        let validSpeaker = "agent.trace ts=2026-12-26T05:00:01Z agent=stardive sid=a1b2c3d4 ev=speaker_rejected in=voice mode=drive voiced_ms=600 speaker_reason=mismatch speaker_similarity=0.250"
        let validVoiceContext = "agent.trace ts=2026-12-28T18:59:23Z agent=stardive sid=a1b2c3d4 turn=1 ev=voice_context context=independent asr=final utterance_id=1"
        let validVoiceIntent = "agent.trace ts=2026-12-28T18:59:24Z agent=stardive sid=a1b2c3d4 turn=1 ev=voice_context intent=target_conflict"
        let validEnd = "agent.trace ts=2026-12-25T06:35:14Z agent=stardive sid=a1b2c3d4 turn=1 ev=turn_end in=voice mode=drive steps=2 outcome=done cruise=1 inspect=1 model_inspect=1 auto_inspect=0 hires_ok=1 hires_miss=0 verbs=inspect,click dur_ms=1200"
        let tampered = [
            "agent.trace ts=2026-12-25T06:35:12Z agent=stardive ev=step note=\"Dana secret\"",
            "agent.trace ts=2026-12-25T06:35:12Z agent=stardive ev=step unknown=123",
            "agent.trace ts=2026-12-25T06:35:12Z agent=stardive ev=timing cap_inj_ms=-5",
            "agent.trace ts=2026-12-25T06:35:12Z agent=stardive ev=timing fseq=secret",
            "agent.trace ts=2026-12-25T06:35:12Z agent=stardive ev=step model=https://evil.example/v1",
            "agent.trace ts=2026-12-25T06:35:12Z agent=stardive ev=step model=/var/private/secret",
            "agent.trace ts=2026-12-25T06:35:12Z agent=stardive ev=step model=sk-proj-1234567890",
            "agent.trace ts=2026-12-25T06:35:12Z agent=stardive ev=step verbs=click,pay_dana",
            "agent.trace ts=2026-12-25T06:35:12Z agent=stardive ev=step turn=abc",
            "agent.trace ts=2026-12-26T05:00:00Z agent=stardive ev=step code=abc",
            "agent.trace ts=2026-12-26T05:00:01Z agent=stardive ev=speaker_rejected speaker_reason=secret",
            "agent.trace ts=2026-12-26T05:00:01Z agent=stardive ev=speaker_rejected speaker_similarity=1.500",
            "agent.trace ts=2026-12-28T18:59:23Z agent=stardive ev=voice_context context=secret_transcript",
            "agent.trace ts=2026-12-28T18:59:23Z agent=stardive ev=voice_context utterance_id=secret",
            "agent.trace ts=2026-12-25T06:35:12Z agent=stardive",
        ]
        let log = ([validStep, validTiming, validDowngraded, validCode, validPermDenied, validSpeaker, validVoiceContext, validVoiceIntent] + tampered + [validEnd]).joined(separator: "\n")
        let result = DiagnosticReport.safeLines(log, secrets: ["sk-proj-1234567890"])
        #expect(result.lines == [validStep, validTiming, validDowngraded, validCode, validPermDenied, validSpeaker, validVoiceContext, validVoiceIntent, validEnd])
        #expect(result.left == tampered.count)
    }

    @Test func allowedAgentTraceAcceptsSyncedComboTimedKeysAndBargeFields() {
        let valid = [
            "agent.trace ts=2026-12-29T01:02:03Z agent=stardive sid=a1b2c3d4 ev=session_start in=voice mode=drive caps=frame_inspect,tile_grid,ax,timed_keys",
            "agent.trace ts=2026-12-29T01:02:04Z agent=stardive sid=a1b2c3d4 turn=1 step=1 idx=0 ev=step in=voice mode=drive tier=inspect inspect_src=pre_click_roi verbs=combo rcpt=combo_dispatched",
            "agent.trace ts=2026-12-29T01:02:05Z agent=stardive sid=a1b2c3d4 turn=1 step=2 idx=1 ev=step in=voice mode=drive tier=inspect inspect_src=sticky_roi verbs=timed_keys rcpt=hollow_done_retry",
            "agent.trace ts=2026-12-29T01:02:06Z agent=stardive sid=a1b2c3d4 turn=1 step=3 idx=2 ev=step in=voice mode=drive tier=inspect inspect_src=done_hires_verify verbs=hold_key,release_key,hold,release rcpt=done_needs_hires_verify",
            "agent.trace ts=2026-12-29T01:02:07Z agent=stardive sid=a1b2c3d4 turn=1 step=4 idx=3 ev=step in=voice mode=drive inspect_src=roi_coord_echo rcpt=user_utterance_echo_in_type,combo_aborted,combo_aborted_unknown",
            "agent.trace ts=2026-12-29T01:02:07Z agent=stardive sid=a1b2c3d4 turn=1 step=5 idx=4 ev=step in=voice mode=drive rcpt=empty_combo,timed_keys_unsupported,mode_unavailable,combo_rejected",
            "agent.trace ts=2026-12-29T01:02:08Z agent=stardive sid=a1b2c3d4 turn=1 ev=turn_end in=voice mode=drive inspect_src=watchdog cancel_why=voice_barge_in barge_abs=2 barge_abt=1 barge_coa=0 outcome=cancelled",
            "agent.trace ts=2026-12-29T01:02:09Z agent=stardive sid=a1b2c3d4 ev=session_end mode=drive turns=2 steps=5 idle_ff=3 ws_roll=1",
        ]
        let invalid = [
            "agent.trace ts=2026-12-29T01:02:09Z agent=stardive sid=a1b2c3d4 ev=turn_end cancel_why=secret_reason",
            "agent.trace ts=2026-12-29T01:02:09Z agent=stardive sid=a1b2c3d4 ev=turn_end barge_abs=two",
            "agent.trace ts=2026-12-29T01:02:09Z agent=stardive sid=a1b2c3d4 ev=session_end idle_ff=bad",
            "agent.trace ts=2026-12-29T01:02:09Z agent=stardive sid=a1b2c3d4 ev=session_start caps=frame_inspect,unknown_cap",
        ]
        let result = DiagnosticReport.safeLines((valid + invalid).joined(separator: "\n"), secrets: [])
        #expect(result.lines == valid)
        #expect(result.left == invalid.count)
    }

    private func makeReportFacts() -> DiagnosticReport.Facts {
        var review = FinalReviewStats()
        review.totalActionsEvaluated = 14
        review.actionsAllowed = 12
        review.vetoedGate1TemporalEpoch = 1
        review.vetoedGate2ReadOnlyOrTarget = 1
        return DiagnosticReport.Facts(
            appVersion: "0.99.5",
            macOS: "Version 15.4 (Build 24E248)",
            macModel: "Mac15,6",
            mode: "drive",
            captureMode: "screen",
            provider: "Raixis",
            model: "qwen3.8-omni-flash-realtime",
            modelKey: "not-needed",
            brain: "connected at ws://127.0.0.1:8765/v1/session",
            permissions: .init(screenRecording: true, accessibility: true, microphone: .allowed, screenFramesSeen: true),
            lastTask: .init(state: "stopped", mode: "drive", steps: 18, seconds: 42.3),
            lastProblem: "Model request timed out after 30s",
            mediaStats: .init(sentFrames: 320, droppedFrames: 4, sentEvents: 91),
            finalReviewStats: review
        )
    }

    private func makeAgentTraceLine(step: Int) -> String {
        "agent.trace ts=2026-12-29T08:00:00Z agent=stardive sid=a1b2c3d4 turn=1 step=\(step) idx=\(step) ev=step in=voice mode=drive tier=inspect inspect_src=model hires=ok src=2048x1280 sent=1792x1120 tiles=1960 wire_b=210000 verbs=click ctrl=observe rcpt=dispatched ttft_ms=24 dur_ms=145 in_tok=1800 out_tok=16"
    }

    @Test func smallLogsUseExactLegacyFormatFastPath() {
        let facts = makeReportFacts()
        let report = DiagnosticReport.text(
            facts,
            logs: [
                (name: "brain.log", text: "brain listening on ws://127.0.0.1:8765\n\(makeAgentTraceLine(step: 1))\nignored raw\n"),
                (name: "client.log", text: ClientLogStore.formatLine(category: .session, level: .info, message: "connected ok") + "\n"),
            ],
            secrets: []
        )
        #expect(report.count <= DiagnosticReport.maxReportChars)
        #expect(report.contains("--- brain.log: 2 lines kept, 1 left out ---"))
        #expect(report.contains("--- client.log: 1 lines kept, 0 left out ---"))
        #expect(!report.contains("(newest tail)"))
        #expect(!report.contains("omitted older logs"))
    }

    @Test func largeActiveSessionEnforcesBudgetPreservesNewestBrainTailClientErrorsAndSkipsRotated() {
        let facts = makeReportFacts()
        let brainLog = (1...300).map(makeAgentTraceLine(step:)).joined(separator: "\n") + "\n"
        let rotatedBrain1 = (1...200)
            .map { "ERROR old-rotated-brain1-line-\($0) " + String(repeating: "b", count: 80) }
            .joined(separator: "\n") + "\n"
        let rotatedBrain2 = (1...100)
            .map { "ERROR old-rotated-brain2-line-\($0) " + String(repeating: "c", count: 80) }
            .joined(separator: "\n") + "\n"

        var clientEntries: [String] = []
        for i in 1...200 {
            if i == 15 {
                clientEntries.append(ClientLogStore.formatLine(category: .input, level: .error, message: "early-client-error-marker-15 CGEventTap lost"))
            } else if i == 40 {
                clientEntries.append(ClientLogStore.formatLine(category: .audio, level: .warning, message: "early-client-warning-marker-40 mic route switched"))
            } else {
                clientEntries.append(ClientLogStore.formatLine(category: .session, level: .info, message: "client-info-seq-\(i) " + String(repeating: "x", count: 60)))
            }
        }
        let clientLog = clientEntries.joined(separator: "\n") + "\n"
        let rotatedClient1 = (1...120)
            .map { ClientLogStore.formatLine(category: .session, level: .info, message: "old-rotated-client1-\($0)") }
            .joined(separator: "\n") + "\n"

        let report = DiagnosticReport.text(
            facts,
            logs: [
                (name: "brain.log", text: brainLog),
                (name: "brain.1.log", text: rotatedBrain1),
                (name: "brain.2.log", text: rotatedBrain2),
                (name: "client.log", text: clientLog),
                (name: "client.1.log", text: rotatedClient1),
            ],
            secrets: []
        )

        // Hard size cap strictly respected.
        #expect(report.count <= DiagnosticReport.maxReportChars)

        // Complete Facts header preserved verbatim.
        #expect(report.contains("App: 0.99.5"))
        #expect(report.contains("Mode: drive, capture: screen"))
        #expect(report.contains("Last task: stopped, drive mode, 18 steps, 42.3 s"))
        #expect(report.contains("Media: sentFrames=320, droppedFrames=4, sentEvents=91"))
        #expect(report.contains("FinalReview: evaluated=14, allowed=12"))
        #expect(report.contains("Last problem: Model request timed out after 30s"))

        // Brain keeps continuous newest tail in chronological order.
        #expect(report.contains("--- brain.log: "))
        #expect(report.contains("left out (newest tail) ---"))
        #expect(report.contains("step=300 idx=300"))
        #expect(report.contains("step=299 idx=299"))
        #expect(!report.contains("step=1 idx=1"))
        if let r299 = report.range(of: "step=299 idx=299"), let r300 = report.range(of: "step=300 idx=300") {
            #expect(r299.lowerBound < r300.lowerBound)
        } else {
            Issue.record("Expected both step=299 and step=300 in brain.log tail")
        }

        // Client keeps newest tail AND early [ERROR] / [WARNING] in chronological order with gap marker.
        #expect(report.contains("--- client.log: "))
        #expect(report.contains("early-client-error-marker-15"))
        #expect(report.contains("early-client-warning-marker-40"))
        #expect(report.contains("…(earlier info lines omitted)…"))
        #expect(report.contains("client-info-seq-200"))
        if let rErr = report.range(of: "early-client-error-marker-15"),
           let rWarn = report.range(of: "early-client-warning-marker-40"),
           let rTail = report.range(of: "client-info-seq-200") {
            #expect(rErr.lowerBound < rWarn.lowerBound)
            #expect(rWarn.lowerBound < rTail.lowerBound)
        } else {
            Issue.record("Expected early error, early warning, and newest tail in client.log")
        }

        // Rotated historical logs are skipped when active pools consume the budget.
        #expect(!report.contains("--- brain.1.log:"))
        #expect(!report.contains("--- brain.2.log:"))
        #expect(!report.contains("--- client.1.log:"))
        #expect(!report.contains("old-rotated-brain1-line-"))
        #expect(!report.contains("old-rotated-client1-"))
        #expect(report.contains("--- omitted older logs (size cap): brain.1.log, brain.2.log, client.1.log ---"))

        // Chaining with UserFeedback.compactDiagnosticReport keeps facts + newest brain.log line.
        let compact = UserFeedback.compactDiagnosticReport(report)
        #expect(compact.count <= UserFeedback.maxCompactReportLength)
        #expect(compact.contains("App: 0.99.5"))
        #expect(compact.contains("step=300 idx=300"))
    }

    @Test func brainCrashRestartPreservesRotatedBrainTracebackWithoutStarvingClientLog() {
        let facts = makeReportFacts()
        let activeBrain = "brain listening on ws://127.0.0.1:8765\n"
        var rotatedLines = (1...195).map(makeAgentTraceLine(step:))
        rotatedLines.append(contentsOf: [
            "Traceback (most recent call last):",
            "  File \"/Users/dev/stardive/session.py\", line 412, in run_turn",
            "    await adapter.stream_turn(frame)",
            "  File \"/Users/dev/stardive/ws.py\", line 88, in send",
            "RuntimeError: fatal_crash_marker_ws_closed",
        ])
        let rotatedBrain1 = rotatedLines.joined(separator: "\n") + "\n"
        let clientLog = (1...200)
            .map { ClientLogStore.formatLine(category: .session, level: .info, message: "client-heartbeat-\($0) " + String(repeating: "z", count: 55)) }
            .joined(separator: "\n") + "\n"

        let report = DiagnosticReport.text(
            facts,
            logs: [
                (name: "brain.log", text: activeBrain),
                (name: "brain.1.log", text: rotatedBrain1),
                (name: "client.log", text: clientLog),
            ],
            secrets: [],
            home: "/Users/dev"
        )

        #expect(report.count <= DiagnosticReport.maxReportChars)
        #expect(report.contains("--- brain.log: 1 lines kept, 0 left out ---"))
        #expect(report.contains("brain listening on ws://127.0.0.1:8765"))

        // Brain pool surplus feeds brain.1.log and preserves the entire multi-line crash Traceback in order.
        #expect(report.contains("--- brain.1.log: "))
        #expect(report.contains("Traceback (most recent call last):"))
        #expect(report.contains("File \"~/stardive/session.py\", line 412, in run_turn"))
        #expect(report.contains("RuntimeError: fatal_crash_marker_ws_closed"))
        if let rTb = report.range(of: "Traceback (most recent call last):"),
           let rErr = report.range(of: "RuntimeError: fatal_crash_marker_ws_closed") {
            #expect(rTb.lowerBound < rErr.lowerBound)
        } else {
            Issue.record("Expected Traceback before RuntimeError in brain.1.log")
        }

        // Client pool still gets its 25% share and is never starved.
        #expect(report.contains("--- client.log: "))
        #expect(report.contains("client-heartbeat-200"))
        #expect(!report.contains("…(earlier info lines omitted)…"))

        // Compact feedback report keeps Facts, 1-line brain.log, AND the crash Traceback from brain.1.log.
        let compact = UserFeedback.compactDiagnosticReport(report)
        #expect(compact.count <= UserFeedback.maxCompactReportLength)
        #expect(compact.contains("App: 0.99.5"))
        #expect(compact.contains("RuntimeError: fatal_crash_marker_ws_closed"))
    }

    @Test func customMaxCharsAndTinyBudgetNeverTruncateFactsHeader() {
        let facts = makeReportFacts()
        let brainLog = (1...200).map(makeAgentTraceLine(step:)).joined(separator: "\n") + "\n"
        let clientLog = (1...150)
            .map { ClientLogStore.formatLine(category: .session, level: .info, message: "info-only-\($0) " + String(repeating: "a", count: 60)) }
            .joined(separator: "\n") + "\n"

        // Custom tighter cap strictly respected.
        let tighter = DiagnosticReport.text(
            facts,
            logs: [(name: "brain.log", text: brainLog), (name: "client.log", text: clientLog)],
            secrets: [],
            maxChars: 4_000
        )
        #expect(tighter.count <= 4_000)
        #expect(tighter.contains("App: 0.99.5"))
        #expect(tighter.contains("step=200 idx=200"))
        #expect(tighter.contains("info-only-150"))
        #expect(!tighter.contains("…(earlier info lines omitted)…"))

        // Even when maxChars is smaller than the Facts header, Facts are preserved completely with 0 log sections.
        let headerOnly = DiagnosticReport.text(
            facts,
            logs: [(name: "brain.log", text: brainLog)],
            secrets: [],
            maxChars: 100
        )
        #expect(headerOnly.contains("App: 0.99.5"))
        #expect(headerOnly.contains("FinalReview: evaluated=14, allowed=12"))
        #expect(!headerOnly.contains("--- brain.log:"))
    }

    @Test func diagnosticReportEmitsConfirmationsFactLine() {
        var onFacts = makeReportFacts()
        onFacts.confirmations = true
        let onText = DiagnosticReport.text(onFacts, logs: [], secrets: [])
        #expect(onText.contains("Confirmations: on"))

        var offFacts = makeReportFacts()
        offFacts.confirmations = false
        let offText = DiagnosticReport.text(offFacts, logs: [], secrets: [])
        #expect(offText.contains("Confirmations: off"))
    }
}
