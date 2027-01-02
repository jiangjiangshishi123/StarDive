import ApplicationServices
import CoreVideo
import Foundation
import Testing
@testable import FreefallClient
@testable import FreefallCore

/// Exercise the wire receiver through the final OS boundary using synthetic frames and a recording poster.
@MainActor @Suite struct LaneBDispatchTests {
    private let display = PointerDispatchTests.display

    private func session(_ poster: EventPoster, mode: InputMode = .drive,
                         provider: String? = LiveProviders.raixisStarDive,
                         confirmations: Bool = true) -> ClientSession {
        var config = SessionConfig()
        config.mode = mode
        config.captureEnabled = false
        config.inputTap = false
        config.seedDirect = true
        config.confirmations = confirmations
        let s = ClientSession(config: config, overlay: OverlayController(), poster: poster)
        s.bindOverlay()
        if let provider {
            s.startLive(provider: provider)
            s.handle(Envelope(type: EventType.liveState, ts: 0, data: ["on": true, "provider": .string(provider)]))
        }
        let endpoint = ScreenEndpoint(id: display.id, rect: CGRect(x: 0, y: 0, width: display.widthPt,
                                                                    height: display.heightPt), scale: 1)
        s.inventory = { DisplayTopology([endpoint], main: endpoint.id) }
        s.executor.stubReviewRecipient()
        s.readClickOutcome = { _ in .empty }
        s.readFocusedOutcome = { .resolved(AXTargetSnapshot(role: "AXButton", title: "取消", defaultButton: "永久删除")) }
        s.recordFrame(CapturedFrame(jpeg: Data(), seq: 1, ts: s.clock.now(), width: 1280, height: 800,
                                   display: display, changedRect: nil, lumaGrid: grid()))
        return s
    }

    private func grid(_ x: Int? = nil, y: Int = 400) -> FrameLumaGrid {
        let cols = FrameGate.cols, rows = FrameGate.rows
        var samples = [UInt8](repeating: 40, count: cols * rows * 3)
        if let x {
            let index = y * rows / 800 * cols + x * cols / 1280
            for i in 0..<3 { samples[index + i] = 240 }
        }
        return FrameLumaGrid(cols: cols, rows: rows, width: 1280, height: 800, samples: samples)
    }

    private func send(_ line: String, to s: ClientSession, sensitive: Bool = false,
                      epoch: Int? = 0, batchReadonly: Bool = false, seq: Int = 1,
                      cmdID: String = "review") async throws -> ExecOutcome {
        var result: ExecOutcome?
        s.events.commandDone = { _, out in result = out }
        var item: [String: JSONValue] = [
            "line": .string(line), "mode": .string(s.config.mode.rawValue), "cmd_id": .string(cmdID),
            "frame_seq": .number(Double(seq)), "sensitive_intent": .bool(sensitive)
        ]
        if let epoch { item["epoch"] = .number(Double(epoch)) }
        if batchReadonly { item["readonly_mode"] = false }
        s.handle(Envelope(type: EventType.commands, ts: 0, data: [
            "cmds": [.object(item)], "readonly_mode": .bool(batchReadonly)
        ]))
        let deadline = ContinuousClock.now + .seconds(2)
        while result == nil && ContinuousClock.now < deadline { await Task.yield() }
        return try #require(result)
    }

    @Test(arguments: ["click 640 400", "press return", "press cmd+delete"])
    func pausedTypedTurnCannotFallBackToLocalApproval(_ line: String) async throws {
        let poster = RecordingPoster()
        let s = session(poster, provider: nil)
        s.sendText("删除所选项目", liveProvider: LiveProviders.raixisStarDive)
        var shown = 0
        s.events.confirmationShown = { _ in shown += 1 }
        let result = try await send(line, to: s, sensitive: true, epoch: 3)
        #expect(shown == 0)
        #expect(result.error == "local_ax_guard_cancelled")
        #expect(poster.log.isEmpty)
    }

    @Test(arguments: ["hold return", "hold space", "press return"])
    func highRiskKeyWhenFocusIsIncomplete(_ line: String) async throws {
        let poster = RecordingPoster()
        let s = session(poster)
        s.lastFocus = (role: "AXButton", title: "确定", context: "确认删除这个项目？")
        s.readFocusedOutcome = {
            line == "press return" ? .empty : .resolved(AXTargetSnapshot(role: "AXButton", title: "永久删除"))
        }
        let result = try await send(line, to: s)
        #expect(result.error == "local_ax_guard_cancelled")
        #expect(poster.log.isEmpty)
        _ = s.executor.releaseAll()
    }

    @Test(arguments: ["click 640 400", "move 640 400", "release all"])
    func batchReadOnlyCannotBeDowngradedByCommand(_ line: String) async throws {
        let poster = RecordingPoster()
        let s = session(poster)
        let result = try await send(line, to: s, batchReadonly: true)
        #expect(result.error == "readonly_mode")
        #expect(poster.log.isEmpty)
    }

    @Test func resumingAudioKeepsEpochUntilTheTaskReallyRetires() {
        let s = session(RecordingPoster())
        let provider = LiveProviders.raixisStarDive
        let gate = s.finalReviewGate
        #expect(gate.checkTemporalAndEpoch(frameTs: 0, epoch: 3).isAllowed)
        s.stopLive(keepTask: true)
        s.handle(Envelope(type: EventType.liveState, ts: 1, data: [
            "on": false, "audio_on": false, "task_active": true, "provider": .string(provider)
        ]))
        #expect(s.hasExplicitDrainingTask)
        s.startLive(provider: provider)
        s.handle(Envelope(type: EventType.liveState, ts: 2, data: [
            "on": true, "audio_on": true, "task_active": true, "provider": .string(provider)
        ]))
        #expect(!s.hasDrainingLive)
        #expect(gate.minAcceptedEpoch == 3)
        #expect(gate.evaluateAnnotation(frameTs: 2, epoch: 2).errorCode == "stale_context")
        s.stopLive()
        s.handle(Envelope(type: EventType.liveState, ts: 3, data: ["on": false, "provider": .string(provider)]))
        s.startLive(provider: provider)
        s.handle(Envelope(type: EventType.liveState, ts: 4, data: ["on": true, "provider": .string(provider)]))
        #expect(gate.minAcceptedEpoch == 0)
    }

    @Test func serverActivityFencesOldFramesWithoutGuessingANewEpoch() async throws {
        let poster = RecordingPoster()
        let s = session(poster)
        let gate = s.finalReviewGate
        #expect(gate.checkTemporalAndEpoch(frameTs: 0, epoch: 3).isAllowed)
        s.handle(Envelope(type: EventType.liveActivity, ts: 0, data: [
            "who": "agent", "active": false, "interrupted": true, "cancel_actions": true
        ]))
        #expect(gate.minAcceptedEpoch == 3)
        #expect(gate.checkTemporalAndEpoch(frameTs: 0, epoch: 3).errorCode == "stale_context")
        s.history.record(seq: 2, ts: s.clock.now(), changedRect: [])
        #expect(gate.evaluateAnnotation(frameTs: s.clock.now(), epoch: 3).isAllowed)
        #expect(gate.checkTemporalAndEpoch(frameTs: s.clock.now(), epoch: 4).isAllowed)
        #expect(gate.evaluateAnnotation(frameTs: s.clock.now(), epoch: 3).errorCode == "stale_context")
        #expect(poster.log.isEmpty)
    }

    @Test(arguments: ["fresh", "expired", "differentDisplay", "priorCommand"])
    func onlyFreshFocusFromThisSurfaceCanEscalateTimeout(_ kind: String) async throws {
        let poster = RecordingPoster()
        let s = session(poster)
        s.lastFocus = (role: "AXButton", title: "确定", context: "确认删除项目？")
        if kind == "expired" { s.lastFocusReadAt = s.clock.now() - 2 }
        if kind == "priorCommand" { s.lastFocusAfter = "old" }
        if kind == "differentDisplay" {
            let next = DisplayGeometry(id: 9, x: 0, y: 0, widthPt: 800, heightPt: 600, scale: 1)
            s.recordFrame(CapturedFrame(jpeg: Data(), seq: 2, ts: s.clock.now(), width: 800,
                                        height: 600, display: next, changedRect: nil))
            #expect(s.lastFocus == nil)
        }
        s.readFocusedOutcome = { .timedOut }
        let out = try await send("press return", to: s, seq: kind == "differentDisplay" ? 2 : 1)
        #expect(out.ok == (kind != "fresh"))
        #expect(poster.log.isEmpty == (kind == "fresh"))
    }

    @Test(arguments: ["timeout", "empty", "shortcut"])
    func approvalCannotTransferToAnotherProcess(_ kind: String) async throws {
        let poster = RecordingPoster()
        let s = session(poster, mode: .background)
        var current = ProcessIdentity(pid: 2111111111, startSec: 10, startUsec: 0)
        s.executor.screenClickProcess = { _ in current }
        s.executor.lastPID = current.pid
        s.executor.processIdentity = { _ in current }
        s.executor.targetAlive = { $0 == current }
        s.executor.preferAX = false
        s.readAppClickOutcome = { _, _ in kind == "timeout" ? .timedOut : .empty }
        let item: [String: JSONValue] = [
            "cmd_id": "first", "line": kind == "shortcut" ? "press cmd+delete" : "click 640 400",
            "mode": "background", "frame_seq": 1, "epoch": 0, "sensitive_intent": true, "confirm_handoff": true
        ]
        let first = try await sendReviewCommand(item, to: s)
        let token = try #require(first.observed["confirm_token"])
        current = ProcessIdentity(pid: current.pid, startSec: 11, startUsec: 0)
        let result = try await sendReviewCommand(item, to: s, token: token)
        #expect(result.error == "stale_target")
        #expect(poster.log.isEmpty)
    }

    nonisolated private static func inspectFrames(_ change: String) async throws -> [CapturedFrame] {
        let area = DisplayGeometry(id: 1, x: 0, y: 0, widthPt: 1512, heightPt: 982, scale: 2)
        var frames = [CapturedFrame]()
        var options = CaptureOptions()
        options.emitTileGrid = false
        let capture = ScreenCapturer(options: options, clock: SessionClock()) { frames.append($0) }
        defer { capture.stop() }
        capture.display = area
        capture.fullDisplay = area
        capture.secureFields = { _ in .mask([]) }
        capture.setStarDiveSampling(true)
        #expect(!capture.configuration(for: area).showsCursor)
        #expect(!capture.configuration(for: area, maxEdge: 2048).showsCursor)

        func picture(_ width: Int, _ height: Int, _ content: String) throws -> CVPixelBuffer {
            var buffer: CVPixelBuffer?
            try #require(CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_32BGRA, nil, &buffer) == kCVReturnSuccess)
            let pb = try #require(buffer)
            CVPixelBufferLockBaseAddress(pb, [])
            defer { CVPixelBufferUnlockBaseAddress(pb, []) }
            let base = try #require(CVPixelBufferGetBaseAddress(pb))
            for y in 0..<height {
                let row = base.advanced(by: y * CVPixelBufferGetBytesPerRow(pb)).assumingMemoryBound(to: UInt32.self)
                row.update(repeating: content == "page" ? 0xff333333 : 0xffeeeeee, count: width)
                let dy = abs(y - height / 2 - (content == "scroll" ? 18 : 0))
                if content == "corners" && (y < 20 || y >= height - 20) {
                    row.advanced(by: y < 20 ? 0 : width - 20).update(repeating: 0xff000000, count: 20)
                }
                if content == "popup", dy < width / 20 {
                    row.advanced(by: width / 3).update(repeating: 0xff303030, count: width / 3)
                } else if dy < width / 100 {
                    // A subpixel edge crosses the two different point-sampling phases.
                    let edge = width / 2 + (content == "button" ? width / 90 : width / 500)
                    row.advanced(by: width / 2 - width / 50).update(
                        repeating: 0xff222222, count: edge - (width / 2 - width / 50))
                    if content != "button" { row[edge] = width == 1280 ? 0xff888888 : 0xffeeeeee }
                    if content == "icon" && dy < 5 {
                        row.advanced(by: width / 2 - 12).update(repeating: 0xffeeeeee, count: 8)
                    }
                }
            }
            return pb
        }

        let cruise = try picture(1280, 831, "static")
        let inspect = try picture(2048, 1330, ["dismissed", "revert"].contains(change) ? "popup" : "static")
        let after = try picture(1280, 831, change == "revert" ? "popup" : change)
        capture.queue.sync {
            capture.now = { 0 }
            capture.process(cruise, status: .complete, displayTime: nil, captured: 0)
            capture.now = { 0.1 }
            capture.process(inspect, status: .complete, displayTime: nil, captured: 0.1, fromSnapshot: true, maxEdge: 2048)
            capture.now = { 0.4 }
            capture.process(after, status: .complete, displayTime: nil, captured: 0.4)
        }
        if change == "static" {
            #expect(frames.count == 2)
            capture.queue.sync {
                capture.now = { 1.2 }
                capture.process(after, status: .idle, displayTime: nil, captured: 1.2)
            }
            #expect(frames.last?.lumaGrid?.width == 1280)
            // Two distant edits produce a real full-screen diff around an unchanged target.
            let corners = try picture(1280, 831, "corners")
            capture.queue.sync {
                capture.now = { 1.5 }
                capture.process(corners, status: .complete, displayTime: nil, captured: 1.5)
            }
            #expect(frames.last?.changedRect == [0, 0, 1280, 831])
        } else if change == "revert" {
            capture.queue.sync {
                capture.now = { 0.7 }
                capture.process(cruise, status: .complete, displayTime: nil, captured: 0.7)
            }
        }
        try #require(frames.count == (["static", "revert"].contains(change) ? 4 : 3))
        #expect(frames[1].width == 2048 && frames[1].height == 1330)
        #expect(frames[2].width == 1280 && frames[2].height == 831)
        return frames
    }

    @Test(.serialized, arguments: ["static", "button", "icon", "popup", "dismissed", "scroll", "page", "revert"])
    func inspectToCruiseClick(_ change: String) async throws {
        let frames = try await Self.inspectFrames(change)
        let poster = RecordingPoster()
        let s = session(poster)
        s.history = FrameHistory()
        for frame in frames { s.recordFrame(frame) }
        let out = try await send("click 1024 665", to: s, seq: 2)
        #expect(out.ok == (change == "static"))
        #expect(out.error == (change == "static" ? nil : "stale_target"))
        #expect(poster.log.filter { $0.0.kind == .mouseDown }.count == (change == "static" ? 1 : 0))
    }

    @Test(arguments: [1, 4]) func distinguishCaretFromStatusLight(rows: Int) async throws {
        let poster = RecordingPoster()
        let s = session(poster)
        var samples = grid().samples
        for row in 78..<(78 + rows) { samples[row * FrameGate.cols + 128] = 255 }
        let caret = FrameLumaGrid(cols: FrameGate.cols, rows: FrameGate.rows, width: 1280, height: 800, samples: samples)
        s.history.record(seq: 2, ts: s.clock.now(), changedRect: [640, 390, 1, 20], grid: caret, display: display)
        let result = try await send("click 640 400", to: s)
        #expect(result.ok == (rows == 4))
        #expect(poster.log.filter { $0.0.kind == .mouseDown }.count == (rows == 4 ? 1 : 0))
    }

    @Test(.serialized, arguments: ["click 640 400", "drag 640 400 900 400", "drag 900 400 640 400"], [false, true])
    func hoverMutationIsCheckedAgainBeforeButtonDown(line: String, weakHover: Bool) async throws {
        final class HoverPoster: EventPoster {
            var sent: [OSEvent.Kind] = []
            var onMove: () -> Void = {}
            func post(_ event: OSEvent, to target: PostTarget) {
                sent.append(event.kind)
                if event.kind == .mouseMove { onMove() }
            }
        }
        let poster = HoverPoster()
        let s = session(poster)
        let next = weakHover ? FrameLumaGrid(cols: FrameGate.cols, rows: FrameGate.rows, width: 1280, height: 800,
                                             samples: grid(640).samples.map { $0 == 240 ? 52 : $0 }) : grid(640)
        let area = display
        poster.onMove = { [weak s] in
            guard let s else { return }
            s.history.record(seq: 2, ts: s.clock.now(), changedRect: [640, 400, 15, 5], grid: next, display: area)
        }
        let result = try await send(line, to: s)
        let hoveringSource = line != "drag 900 400 640 400"
        if weakHover && hoveringSource {
            #expect(result.ok)
            let buttons = poster.sent.filter { $0 != .mouseDrag && $0 != .sleep }
            #expect(buttons == [.mouseMove, .mouseDown, .mouseUp])
            #expect(poster.sent.contains(.mouseDrag) == line.hasPrefix("drag"))
            return
        }
        #expect(result.error == "stale_target")
        #expect(result.via == "hid-events" && result.observed["posted"] == "1")
        #expect(poster.sent == [.mouseMove])
    }

    @Test("Moderate post-move hover highlight passes standard clicks while high-risk and popup hijacks still veto")
    func moderateHoverHighlightAllowsStandardClickButHighRiskRemainsStrict() async throws {
        final class HoverPoster: EventPoster {
            var sent: [OSEvent.Kind] = []
            var onMove: () -> Void = {}
            func post(_ event: OSEvent, to target: PostTarget) {
                sent.append(event.kind)
                if event.kind == .mouseMove { onMove() }
            }
        }
        func runHover(line: String, hoveredLuma: UInt8, sensitive: Bool,
                      postMoveTitle: String = "保存") async throws -> (ExecOutcome, [OSEvent.Kind]) {
            let poster = HoverPoster()
            let s = session(poster)
            var currentTitle = "保存"
            s.readClickOutcome = { _ in .resolved(AXTargetSnapshot(role: "AXButton", title: currentTitle)) }
            let next = FrameLumaGrid(cols: FrameGate.cols, rows: FrameGate.rows, width: 1280, height: 800,
                                     samples: grid(640).samples.map { $0 == 240 ? hoveredLuma : $0 })
            let area = display
            poster.onMove = { [weak s] in
                guard let s else { return }
                currentTitle = postMoveTitle
                s.history.record(seq: 2, ts: s.clock.now(), changedRect: [640, 400, 15, 5], grid: next, display: area)
            }
            let out = try await send(line, to: s, sensitive: sensitive)
            return (out, poster.sent)
        }

        // Standard click with realistic UI hover tint (40 -> 76, delta 36 <= 48) and unchanged AX target succeeds.
        let (standardHover, standardEvents) = try await runHover(line: "click 640 400", hoveredLuma: 76, sensitive: false)
        #expect(standardHover.ok)
        #expect(standardEvents == [.mouseMove, .mouseDown, .mouseUp])

        // Same-process low-contrast target swap (delta 36 <= 48, AX title "保存" -> "取消") vetoes before mouseDown.
        let (swappedHover, swappedEvents) = try await runHover(
            line: "click 640 400", hoveredLuma: 76, sensitive: false, postMoveTitle: "取消"
        )
        #expect(swappedHover.error == "stale_target")
        #expect(swappedEvents == [.mouseMove])

        // Sensitive click stays strict (delta 36 > 16) and vetoes before mouseDown.
        let (sensitiveHover, sensitiveEvents) = try await runHover(line: "click 640 400", hoveredLuma: 76, sensitive: true)
        #expect(sensitiveHover.error == "stale_target")
        #expect(sensitiveEvents == [.mouseMove])

        // High-contrast hover hijack (40 -> 140, delta 100 > 48) still vetoes standard clicks.
        let (hijackHover, hijackEvents) = try await runHover(line: "click 640 400", hoveredLuma: 140, sensitive: false)
        #expect(hijackHover.error == "stale_target")
        #expect(hijackEvents == [.mouseMove])

        // Non-hovered drag destination (changed at 640,400 while cursor moved to 900,400) stays strict.
        let (dropChanged, dropEvents) = try await runHover(line: "drag 900 400 640 400", hoveredLuma: 76, sensitive: false)
        #expect(dropChanged.error == "stale_target")
        #expect(dropEvents == [.mouseMove])

        // Closed-curve polyline drag (start == end at 640,400) must NOT relax the drop endpoint.
        let (closedCurve, closedEvents) = try await runHover(
            line: "drag 640 400 900 400 640 400", hoveredLuma: 76, sensitive: false
        )
        #expect(closedCurve.error == "stale_target")
        #expect(closedEvents == [.mouseMove])

        // Empty AX snapshots before and after move provide no control identity evidence -> fail closed.
        let emptyPoster = HoverPoster()
        let emptySession = session(emptyPoster)
        emptySession.readClickOutcome = { _ in .empty }
        let modGrid = FrameLumaGrid(cols: FrameGate.cols, rows: FrameGate.rows, width: 1280, height: 800,
                                    samples: grid(640).samples.map { $0 == 240 ? 76 : $0 })
        let area = display
        emptyPoster.onMove = { [weak emptySession] in
            guard let emptySession else { return }
            emptySession.history.record(seq: 2, ts: emptySession.clock.now(), changedRect: [640, 400, 15, 5], grid: modGrid, display: area)
        }
        let emptyOut = try await send("click 640 400", to: emptySession)
        #expect(emptyOut.error == "stale_target")
        #expect(emptyPoster.sent == [.mouseMove])

        // Frame 3 high-contrast hijack arriving DURING the post-hover AX recheck must still veto before mouseDown.
        let racePoster = HoverPoster()
        let raceSession = session(racePoster)
        let hijackGrid = FrameLumaGrid(cols: FrameGate.cols, rows: FrameGate.rows, width: 1280, height: 800,
                                       samples: grid(640).samples.map { $0 == 240 ? 140 : $0 })
        var axReadCount = 0
        raceSession.readClickOutcome = { [weak raceSession] _ in
            axReadCount += 1
            if axReadCount == 2, let raceSession {
                raceSession.history.record(seq: 3, ts: raceSession.clock.now(), changedRect: [640, 400, 15, 5], grid: hijackGrid, display: area)
            }
            return .resolved(AXTargetSnapshot(role: "AXButton", title: "保存"))
        }
        racePoster.onMove = { [weak raceSession] in
            guard let raceSession else { return }
            raceSession.history.record(seq: 2, ts: raceSession.clock.now(), changedRect: [640, 400, 15, 5], grid: modGrid, display: area)
        }
        let raceOut = try await send("click 640 400", to: raceSession)
        #expect(raceOut.error == "stale_target")
        #expect(racePoster.sent == [.mouseMove])
    }

    @Test("Gate 3 allows a re-observed non-risky click on continuous animation while keeping drags, sensitive, risky, and changed targets strict")
    func gate3ContinuousAnimationReobservationAllowsIdenticalNonRiskyClick() async throws {
        let poster = RecordingPoster()
        let s = session(poster)
        var currentSnap = AXTargetSnapshot(role: "AXButton", title: "播放")
        s.readClickOutcome = { _ in .resolved(currentSnap) }
        let area = display
        let frame2 = FrameLumaGrid(cols: FrameGate.cols, rows: FrameGate.rows, width: 1280, height: 800,
                                   samples: grid(640).samples.map { $0 == 240 ? 100 : $0 })
        let frame3 = FrameLumaGrid(cols: FrameGate.cols, rows: FrameGate.rows, width: 1280, height: 800,
                                   samples: grid(640).samples.map { $0 == 240 ? 180 : $0 })
        let frame4 = FrameLumaGrid(cols: FrameGate.cols, rows: FrameGate.rows, width: 1280, height: 800,
                                   samples: grid(640).samples.map { $0 == 240 ? 60 : $0 })

        // Frame 2 mutates pixels under (640, 400) before Click #1 (against seq=1): MUST veto first hit!
        s.history.record(seq: 2, ts: s.clock.now(), changedRect: [620, 380, 40, 40], grid: frame2, display: area)
        s.frames[2] = s.frames[1]
        let first = try await send("click 640 400", to: s, seq: 1, cmdID: "c1")
        #expect(!first.ok && first.error == "stale_target" && first.via == "none")
        #expect(s.finalReviewGate.stats.vetoedGate3SurfaceMutation == 1)

        // Replaying the SAME seq=1 without observing a newer frame MUST still veto!
        let sameSeqReplay = try await send("click 640 400", to: s, seq: 1, cmdID: "c2")
        #expect(!sameSeqReplay.ok && sameSeqReplay.error == "stale_target")

        // Frame 3 mutates again during inference for Click #2 (against strictly newer seq=2) on identical "播放" button:
        // Gate 3 recognizes continuous animation on the exact same non-risky control and allows the click!
        s.history.record(seq: 3, ts: s.clock.now(), changedRect: [620, 380, 40, 40], grid: frame3, display: area)
        s.frames[3] = s.frames[1]
        let second = try await send("click 640 400", to: s, seq: 2, cmdID: "c3")
        #expect(second.ok)

        // Security invariants stay strictly fail-closed on animated targets:
        // 1) Risky button ("删除") never qualifies for animated Gate 3 bypass.
        currentSnap = AXTargetSnapshot(role: "AXButton", title: "删除")
        s.history.record(seq: 4, ts: s.clock.now(), changedRect: [620, 380, 40, 40], grid: frame4, display: area)
        s.frames[4] = s.frames[1]
        let risky1 = try await send("click 640 400", to: s, seq: 2, cmdID: "c4")
        #expect(!risky1.ok && risky1.error == "stale_target")
        let risky2 = try await send("click 640 400", to: s, seq: 3, cmdID: "c5")
        #expect(!risky2.ok && risky2.error == "stale_target")

        // 2) Control swap between veto #1 ("播放") and click #2 ("取消") still vetoes!
        currentSnap = AXTargetSnapshot(role: "AXButton", title: "播放")
        let swap1 = try await send("click 640 400", to: s, seq: 2, cmdID: "c6")
        #expect(!swap1.ok && swap1.error == "stale_target")
        currentSnap = AXTargetSnapshot(role: "AXButton", title: "取消")
        let swap2 = try await send("click 640 400", to: s, seq: 3, cmdID: "c7")
        #expect(!swap2.ok && swap2.error == "stale_target")

        // 3) Sensitive intent stays strictly fail-closed even on identical non-risky button!
        currentSnap = AXTargetSnapshot(role: "AXButton", title: "播放")
        let sens1 = try await send("click 640 400", to: s, seq: 2, cmdID: "c8")
        #expect(!sens1.ok && sens1.error == "stale_target")
        let sens2 = try await send("click 640 400", to: s, sensitive: true, seq: 3, cmdID: "c9")
        #expect(!sens2.ok && sens2.error == "stale_target")

        // 4) Generic container (`AXWebArea`) without verified top-level window identity stays fail-closed!
        currentSnap = AXTargetSnapshot(role: "AXWebArea", title: "Video Page")
        s.readTopWindowIdentity = { _ in nil }
        let web1 = try await send("click 640 400", to: s, seq: 2, cmdID: "c10")
        #expect(!web1.ok && web1.error == "stale_target")
        let web2 = try await send("click 640 400", to: s, seq: 3, cmdID: "c11")
        #expect(!web2.ok && web2.error == "stale_target")
    }

    @Test("Gate 4 confirm_handoff records vetoedGate4HighRisk symmetrically with Windows")
    func confirmHandoffRecordsGate4VetoStat() async throws {
        let poster = RecordingPoster()
        let s = session(poster)
        s.readClickOutcome = { _ in .resolved(AXTargetSnapshot(role: "AXButton", title: "永久删除")) }
        let item: [String: JSONValue] = [
            "cmd_id": "g4_handoff_1",
            "line": "click 640 400",
            "mode": "drive",
            "frame_seq": 1,
            "epoch": 0,
            "confirm_handoff": true,
        ]
        let out = try await sendReviewCommand(item, to: s)
        #expect(!out.ok && out.error == "local_ax_guard_confirm")
        #expect(out.observed["confirm_token"]?.hasPrefix("cfm_") == true)
        #expect(s.finalReviewGate.stats.vetoedGate4HighRisk == 1)
        #expect(poster.log.isEmpty)
    }

    @Test("Gate 3 animated web/canvas surface allows re-observed simple click with all 5 hard guards enforced")
    func gate3AnimatedWebCanvasSurfaceEnforcesAllFiveHardGuards() async throws {
        let poster = RecordingPoster()
        let s = session(poster)
        let area = display
        let basePID: pid_t = 2111111111
        var currentProcess = ProcessIdentity(pid: basePID, startSec: 1, startUsec: 0)
        s.executor.screenClickProcess = { _ in currentProcess }
        s.executor.targetAlive = { $0 == currentProcess }
        s.executor.frontmostPID = { currentProcess.pid }
        s.executor.processIdentity = { $0 == currentProcess.pid ? currentProcess : nil }

        var currentWin: ClientSession.Gate3TopWindowIdentity? = ClientSession.Gate3TopWindowIdentity(
            windowNumber: 700,
            ownerPID: basePID,
            layer: 0,
            title: "植物大战僵尸 - Google Chrome",
            bounds: CGRect(x: 0, y: 0, width: 1280, height: 800)
        )
        s.readTopWindowIdentity = { _ in currentWin }

        var currentOutcome: AXReadOutcome = .resolved(AXTargetSnapshot(role: "AXWebArea", title: "植物大战僵尸"))
        s.readClickOutcome = { _ in currentOutcome }

        var nextSeq: UInt32 = 1
        func pushMutatedFrame(luma: UInt8) -> UInt32 {
            nextSeq += 1
            let g = FrameLumaGrid(
                cols: FrameGate.cols,
                rows: FrameGate.rows,
                width: 1280,
                height: 800,
                samples: grid(640).samples.map { $0 == 240 ? luma : $0 }
            )
            s.history.record(seq: nextSeq, ts: s.clock.now(), changedRect: [620, 380, 40, 40], grid: g, display: area)
            s.frames[nextSeq] = s.frames[1]
            return nextSeq
        }

        // 1) All 4 macOS web/canvas roles (`AXWebArea`, `AXGroup`, `AXImage`, `AXGenericElement`):
        //    First hit MUST strictly veto `stale_target` (R-G3-11), replay same seq vetoes,
        //    strictly newer seq within <= 48pt passes and consumes the 1-shot memo (3rd hit vetoes again).
        for (idx, role) in ["AXWebArea", "AXGroup", "AXImage", "AXGenericElement"].enumerated() {
            s.bumpSurfaceEpochForTest()
            currentOutcome = .resolved(AXTargetSnapshot(role: role, title: role == "AXWebArea" ? "植物大战僵尸" : ""))
            let fA = pushMutatedFrame(luma: UInt8(70 + idx * 10))
            let first = try await send("click 640 400", to: s, seq: Int(fA - 1), cmdID: "wc_\(role)_1")
            #expect(!first.ok && first.error == "stale_target" && first.via == "none")

            let sameSeq = try await send("click 640 400", to: s, seq: Int(fA - 1), cmdID: "wc_\(role)_same")
            #expect(!sameSeq.ok && sameSeq.error == "stale_target")

            _ = pushMutatedFrame(luma: UInt8(140 + idx * 10))
            let second = try await send("click 650 400", to: s, seq: Int(fA), cmdID: "wc_\(role)_2")
            #expect(second.ok, "expected re-observed click on animated \(role) canvas to pass")

            // 1-shot memo was consumed on hit #2: hit #3 on new mutation vetoes again.
            let fC = pushMutatedFrame(luma: UInt8(200 + idx * 5))
            let third = try await send("click 650 400", to: s, seq: Int(fC - 1), cmdID: "wc_\(role)_3")
            #expect(!third.ok && third.error == "stale_target")
        }

        // 2) double_click works; right_click and drag ALWAYS fail closed.
        s.bumpSurfaceEpochForTest()
        currentOutcome = .resolved(AXTargetSnapshot(role: "AXWebArea", title: "植物大战僵尸"))
        let fD1 = pushMutatedFrame(luma: 90)
        _ = try await send("double 640 400", to: s, seq: Int(fD1 - 1), cmdID: "wc_dbl_1")
        _ = pushMutatedFrame(luma: 150)
        let dbl2 = try await send("double 640 400", to: s, seq: Int(fD1), cmdID: "wc_dbl_2")
        #expect(dbl2.ok)

        let fR1 = pushMutatedFrame(luma: 85)
        let rc1 = try await send("click 640 400 right", to: s, seq: Int(fR1 - 1), cmdID: "wc_rc_1")
        let fR2 = pushMutatedFrame(luma: 155)
        let rc2 = try await send("click 640 400 right", to: s, seq: Int(fR1), cmdID: "wc_rc_2")
        #expect(!rc1.ok && rc1.error == "stale_target")
        #expect(!rc2.ok && rc2.error == "stale_target")

        let drag1 = try await send("drag 640 400 700 400", to: s, seq: Int(fR2 - 1), cmdID: "wc_drag_1")
        let fDr2 = pushMutatedFrame(luma: 95)
        let drag2 = try await send("drag 640 400 700 400", to: s, seq: Int(fDr2 - 1), cmdID: "wc_drag_2")
        #expect(!drag1.ok && drag1.error == "stale_target")
        #expect(!drag2.ok && drag2.error == "stale_target")

        // 3) Guard 2: sensitive_intent, risk keyword, non-empty dialog, and AX failure stay fail-closed.
        let fS1 = pushMutatedFrame(luma: 75)
        _ = try await send("click 640 400", to: s, seq: Int(fS1 - 1), cmdID: "wc_sens_1")
        _ = pushMutatedFrame(luma: 145)
        let sens2 = try await send("click 640 400", to: s, sensitive: true, seq: Int(fS1), cmdID: "wc_sens_2")
        #expect(!sens2.ok && sens2.error == "stale_target")

        currentOutcome = .resolved(AXTargetSnapshot(role: "AXWebArea", title: "确认支付"))
        let fRisk1 = pushMutatedFrame(luma: 80)
        _ = try await send("click 640 400", to: s, seq: Int(fRisk1 - 1), cmdID: "wc_risk_1")
        _ = pushMutatedFrame(luma: 150)
        let risk2 = try await send("click 640 400", to: s, seq: Int(fRisk1), cmdID: "wc_risk_2")
        #expect(!risk2.ok && risk2.error == "stale_target")

        currentOutcome = .resolved(AXTargetSnapshot(role: "AXGroup", title: "", dialog: "提示框"))
        let fDlg1 = pushMutatedFrame(luma: 82)
        _ = try await send("click 640 400", to: s, seq: Int(fDlg1 - 1), cmdID: "wc_dlg_1")
        _ = pushMutatedFrame(luma: 152)
        let dlg2 = try await send("click 640 400", to: s, seq: Int(fDlg1), cmdID: "wc_dlg_2")
        #expect(!dlg2.ok && dlg2.error == "stale_target")

        currentOutcome = .timedOut
        let fTo1 = pushMutatedFrame(luma: 84)
        _ = try await send("click 640 400", to: s, seq: Int(fTo1 - 1), cmdID: "wc_to_1")
        _ = pushMutatedFrame(luma: 154)
        let to2 = try await send("click 640 400", to: s, seq: Int(fTo1), cmdID: "wc_to_2")
        #expect(!to2.ok && to2.error == "stale_target")

        // 4) Guard 4: top-level window identity / title / bounds / ownerPID mutation vetoes immediately!
        currentOutcome = .resolved(AXTargetSnapshot(role: "AXWebArea", title: "植物大战僵尸"))
        let baseWin = ClientSession.Gate3TopWindowIdentity(
            windowNumber: 700, ownerPID: basePID, layer: 0,
            title: "植物大战僵尸 - Google Chrome", bounds: CGRect(x: 0, y: 0, width: 1280, height: 800)
        )
        let windowMutations: [(String, ClientSession.Gate3TopWindowIdentity?)] = [
            ("windowNumber_changed", .init(windowNumber: 701, ownerPID: basePID, layer: 0, title: baseWin.title, bounds: baseWin.bounds)),
            ("title_changed", .init(windowNumber: 700, ownerPID: basePID, layer: 0, title: "结账 - Google Chrome", bounds: baseWin.bounds)),
            ("bounds_changed", .init(windowNumber: 700, ownerPID: basePID, layer: 0, title: baseWin.title, bounds: CGRect(x: 100, y: 100, width: 500, height: 400))),
            ("layer_changed", .init(windowNumber: 700, ownerPID: basePID, layer: 3, title: baseWin.title, bounds: baseWin.bounds)),
            ("ownerPID_mismatch", .init(windowNumber: 700, ownerPID: basePID + 1, layer: 0, title: baseWin.title, bounds: baseWin.bounds)),
            ("window_missing", nil),
        ]
        for (tag, mutatedWin) in windowMutations {
            currentWin = baseWin
            let fW1 = pushMutatedFrame(luma: 65)
            let w1 = try await send("click 640 400", to: s, seq: Int(fW1 - 1), cmdID: "wc_\(tag)_1")
            #expect(!w1.ok && w1.error == "stale_target")
            currentWin = mutatedWin
            _ = pushMutatedFrame(luma: 165)
            let w2 = try await send("click 640 400", to: s, seq: Int(fW1), cmdID: "wc_\(tag)_2")
            #expect(!w2.ok && w2.error == "stale_target", "expected veto on \(tag)")
        }

        // 5) Guard 4 & 5: process change, distance > 48pt, and surfaceEpoch change veto immediately!
        currentWin = baseWin
        let fP1 = pushMutatedFrame(luma: 70)
        _ = try await send("click 640 400", to: s, seq: Int(fP1 - 1), cmdID: "wc_proc_1")
        currentProcess = ProcessIdentity(pid: basePID + 2, startSec: 2, startUsec: 0)
        currentWin = .init(windowNumber: 700, ownerPID: currentProcess.pid, layer: 0, title: baseWin.title, bounds: baseWin.bounds)
        _ = pushMutatedFrame(luma: 170)
        let proc2 = try await send("click 640 400", to: s, seq: Int(fP1), cmdID: "wc_proc_2")
        #expect(!proc2.ok && proc2.error == "stale_target")

        // Distance > 48 pt vetoes (both 615 and 665 sit within 32px of mutated pixel 640, and 665 - 615 = 50pt > 48pt).
        s.bumpSurfaceEpochForTest()
        let fDist1 = pushMutatedFrame(luma: 72)
        let dist1 = try await send("click 615 400", to: s, seq: Int(fDist1 - 1), cmdID: "wc_dist_1")
        #expect(!dist1.ok && dist1.error == "stale_target")
        _ = pushMutatedFrame(luma: 172)
        let dist2 = try await send("click 665 400", to: s, seq: Int(fDist1), cmdID: "wc_dist_2")
        #expect(!dist2.ok && dist2.error == "stale_target")

        // surfaceEpoch bump vetoes.
        s.bumpSurfaceEpochForTest()
        let fEp1 = pushMutatedFrame(luma: 74)
        _ = try await send("click 640 400", to: s, seq: Int(fEp1 - 1), cmdID: "wc_ep_1")
        s.bumpSurfaceEpochForTest()
        _ = pushMutatedFrame(luma: 174)
        let ep2 = try await send("click 640 400", to: s, seq: Int(fEp1), cmdID: "wc_ep_2")
        #expect(!ep2.ok && ep2.error == "stale_target")
    }

    @Test("Live-stream animated click survives wait + scheduled_inspect + 10s slow advisor + ROI jitter + overlay churn while preserving all safety guards")
    func liveStreamAnimatedClickSurvivesWaitInspectSlowAdvisorAndOverlayChurn() async throws {
        final class ClockBox: @unchecked Sendable {
            private let lock = NSLock()
            private var nanos: UInt64 = 1_000_000_000
            func read() -> UInt64 { lock.withLock { nanos } }
            func advance(_ seconds: Double) { lock.withLock { nanos += UInt64(seconds * 1e9) } }
        }
        let clockBox = ClockBox()
        let fakeClock = SessionClock(startNanos: clockBox.read(), uptimeNanos: { clockBox.read() })
        func advance(_ seconds: Double) { clockBox.advance(seconds) }

        let poster = RecordingPoster()
        var config = SessionConfig()
        config.mode = .drive
        config.captureEnabled = false
        config.inputTap = false
        config.seedDirect = true
        config.confirmations = true
        let s = ClientSession(config: config, overlay: OverlayController(), poster: poster, clock: fakeClock)
        defer { s.close() }
        s.bindOverlay()
        s.startLive(provider: LiveProviders.raixisStarDive)
        s.handle(Envelope(type: EventType.liveState, ts: 0, data: ["on": true, "provider": .string(LiveProviders.raixisStarDive)]))
        let area = display
        let endpoint = ScreenEndpoint(id: area.id, rect: CGRect(x: 0, y: 0, width: area.widthPt, height: area.heightPt), scale: 1)
        s.inventory = { DisplayTopology([endpoint], main: endpoint.id) }
        let browserPID: pid_t = 2111111112
        let browserProc = ProcessIdentity(pid: browserPID, startSec: 7, startUsec: 0)
        s.executor.screenClickProcess = { _ in browserProc }
        s.executor.targetAlive = { $0 == browserProc }
        s.executor.frontmostPID = { browserPID }
        s.executor.processIdentity = { $0 == browserPID ? browserProc : nil }

        let liveWin = ClientSession.Gate3TopWindowIdentity(
            windowNumber: 888,
            ownerPID: browserPID,
            layer: 0,
            title: "主播直播间 - 抖音直播 - Google Chrome",
            bounds: CGRect(x: 0, y: 0, width: 1280, height: 800)
        )
        var currentWin: ClientSession.Gate3TopWindowIdentity? = liveWin
        s.readTopWindowIdentity = { _ in currentWin }

        var currentOutcome: AXReadOutcome = .resolved(AXTargetSnapshot(role: "AXUnknown", title: ""))
        s.readClickOutcome = { _ in currentOutcome }

        var nextSeq: UInt32 = 1
        s.recordFrame(CapturedFrame(jpeg: Data(), seq: 1, ts: fakeClock.now(), width: 1280, height: 800,
                                    display: area, changedRect: nil, lumaGrid: grid()))
        func pushAnimatedFrame(luma: UInt8) -> UInt32 {
            nextSeq += 1
            let g = FrameLumaGrid(
                cols: FrameGate.cols,
                rows: FrameGate.rows,
                width: 1280,
                height: 800,
                samples: grid(640).samples.map { $0 == 240 ? luma : $0 }
            )
            s.history.record(seq: nextSeq, ts: fakeClock.now(), changedRect: [600, 360, 100, 100], grid: g, display: area)
            s.frames[nextSeq] = s.frames[1]
            return nextSeq
        }

        // 1) step=8 on live-stream `<video>` (`AXUnknown`): 1st click ALWAYS vetoes `stale_target`.
        advance(0.2)
        let f2 = pushAnimatedFrame(luma: 80)
        advance(2.0)  // slow LLM turn > 1.5s staleMs!
        let step8 = try await send("click 640 400", to: s, seq: Int(f2 - 1), cmdID: "ls_step8")
        #expect(!step8.ok && step8.error == "stale_target")

        // 2) step=9 `wait 0` + step=10 `scheduled_inspect` (ROI crop frame with cropRegion != nil) + 10s slow advisor.
        let waitOut = try await send("wait 0", to: s, seq: Int(f2), cmdID: "ls_step9_wait")
        #expect(waitOut.ok)
        nextSeq += 1
        s.recordFrameIfFullSurface(CapturedFrame(
            jpeg: Data(), seq: nextSeq, ts: fakeClock.now(), width: 992, height: 640,
            display: area, changedRect: nil, cropRegion: [200, 200, 500, 500], inspectID: 10
        ))
        advance(10.0)  // > old 6s TTL, <= new 15s TTL!

        // 3) step=11: re-observed click on strictly newer full-surface frame with 36pt ROI jitter,
        //    anonymous overlay role shift (`AXUnknown` -> `AXGroup` / unlabeled `AXButton`),
        //    and live-stream `cardContext` timer churn -> MUST PASS (1-shot)!
        let f3 = pushAnimatedFrame(luma: 150)
        advance(2.0)  // another slow turn > 1.5s staleMs
        _ = pushAnimatedFrame(luma: 210)
        currentOutcome = .resolved(AXTargetSnapshot(role: "AXButton", title: "", label: "", cardContext: "01:46 在线 1.2万"))
        let step11 = try await send("click 676 400", to: s, seq: Int(f3), cmdID: "ls_step11")
        #expect(step11.ok, "expected re-observed live-stream click after wait+ROI+10s+36pt jitter to pass, got \(step11.error ?? "nil")")

        // 4) 1-shot consumed: next click on newly mutated frame vetoes again!
        let f5 = pushAnimatedFrame(luma: 95)
        let afterConsume = try await send("click 676 400", to: s, seq: Int(f5 - 1), cmdID: "ls_after_consume")
        #expect(!afterConsume.ok && afterConsume.error == "stale_target")

        // 5) Named control with recycled AXUIElement identity & live cardContext churn ALSO passes 1-shot!
        var snap1 = AXTargetSnapshot(role: "AXButton", title: "暂停", cardContext: "02:01")
        snap1.identity = .init(pid: browserPID, element: AXUIElementCreateApplication(browserPID))
        var snap2 = AXTargetSnapshot(role: "AXButton", title: "暂停", cardContext: "02:09")
        snap2.identity = .init(pid: browserPID, element: AXUIElementCreateSystemWide())
        currentOutcome = .resolved(snap1)
        let fn1 = pushAnimatedFrame(luma: 110)
        let n1 = try await send("click 640 400", to: s, seq: Int(fn1 - 1), cmdID: "ls_named_1")
        #expect(!n1.ok && n1.error == "stale_target")
        advance(8.0)
        _ = pushAnimatedFrame(luma: 185)
        currentOutcome = .resolved(snap2)
        let n2 = try await send("click 655 400", to: s, seq: Int(fn1), cmdID: "ls_named_2")
        #expect(n2.ok, "named control should survive AXUIElement recycle + cardContext timer churn")

        // 6) Past 15s TTL strictly expires and vetoes!
        currentOutcome = .resolved(AXTargetSnapshot(role: "AXUnknown", title: ""))
        let ft1 = pushAnimatedFrame(luma: 70)
        _ = try await send("click 640 400", to: s, seq: Int(ft1 - 1), cmdID: "ls_ttl_1")
        advance(16.0)
        _ = pushAnimatedFrame(luma: 160)
        let ttlExpired = try await send("click 640 400", to: s, seq: Int(ft1), cmdID: "ls_ttl_2")
        #expect(!ttlExpired.ok && ttlExpired.error == "stale_target")

        // 7) Safety guards stay strictly fail-closed:
        //    generic confirmation caption ("确定"/"OK"), tipping risk keyword in cardContext ("100钻"),
        //    dialog appearance, and top-window change ALL strictly veto!
        let unsafeCases: [(String, AXTargetSnapshot, ClientSession.Gate3TopWindowIdentity?)] = [
            ("generic_ok", AXTargetSnapshot(role: "AXButton", title: "确定"), liveWin),
            ("card_tipping", AXTargetSnapshot(role: "AXButton", title: "", cardContext: "嘉年华 100钻"), liveWin),
            ("dialog_popup", AXTargetSnapshot(role: "AXGroup", title: "", dialog: "提示框"), liveWin),
            ("window_changed", AXTargetSnapshot(role: "AXUnknown", title: ""), .init(
                windowNumber: 889, ownerPID: browserPID, layer: 0, title: "结账 - Google Chrome", bounds: liveWin.bounds
            )),
        ]
        for (tag, secondSnap, secondWin) in unsafeCases {
            s.bumpSurfaceEpochForTest()
            currentWin = liveWin
            currentOutcome = .resolved(AXTargetSnapshot(role: "AXUnknown", title: ""))
            let fu1 = pushAnimatedFrame(luma: 60)
            let u1 = try await send("click 640 400", to: s, seq: Int(fu1 - 1), cmdID: "ls_\(tag)_1")
            #expect(!u1.ok && u1.error == "stale_target")
            advance(1.0)
            currentWin = secondWin
            currentOutcome = .resolved(secondSnap)
            _ = pushAnimatedFrame(luma: 190)
            let u2 = try await send("click 640 400", to: s, seq: Int(fu1), cmdID: "ls_\(tag)_2")
            #expect(!u2.ok && u2.error == "stale_target", "expected strict veto for \(tag)")
        }
    }

    @Test("Post-mouseMove Gate 3 hover veto emits pre_press_veto fact and records animated memo only for harmless unchanged buttons")
    func postMoveGate3HoverVetoReportsPrePressFactAndWritesSafeAnimatedMemo() async throws {
        final class HoverPoster: EventPoster {
            var sent: [OSEvent.Kind] = []
            var onMove: () -> Void = {}
            func post(_ event: OSEvent, to target: PostTarget) {
                sent.append(event.kind)
                if event.kind == .mouseMove { onMove() }
            }
        }
        func mutatedGrid(_ luma: UInt8) -> FrameLumaGrid {
            FrameLumaGrid(cols: FrameGate.cols, rows: FrameGate.rows, width: 1280, height: 800,
                          samples: grid(640).samples.map { $0 == 240 ? luma : $0 })
        }

        // 1) Harmless button with Δ > 48 hover flyout:
        //    First click strictly vetoes `stale_target` (R-G3-11), preserves R-RCPT-04 (`via="hid-events"`,
        //    `posted="1"`), attaches `pre_press_veto="1"`, and writes `gate3AnimatedMemo`.
        //    Replaying the same seq=1 still vetoes; re-observing on strictly newer seq=2 allows click #2.
        do {
            let poster = HoverPoster()
            let s = session(poster)
            let area = display
            s.readClickOutcome = { _ in .resolved(AXTargetSnapshot(role: "AXButton", title: "图层")) }
            var nextSeq: UInt32 = 2
            var nextLuma: UInt8 = 180
            poster.onMove = { [weak s] in
                guard let s else { return }
                let seq = nextSeq
                nextSeq += 1
                let luma = nextLuma
                nextLuma = (luma == 180) ? 220 : 180
                s.history.record(seq: seq, ts: s.clock.now(), changedRect: [620, 380, 40, 40],
                                 grid: mutatedGrid(luma), display: area)
                s.frames[seq] = s.frames[1]
            }

            let first = try await send("click 640 400", to: s, seq: 1, cmdID: "hover1")
            #expect(!first.ok && first.error == "stale_target")
            #expect(first.via == "hid-events")
            #expect(first.observed["posted"] == "1")
            #expect(first.observed["pre_press_veto"] == "1")
            #expect(poster.sent == [.mouseMove])
            #expect(s.finalReviewGate.stats.vetoedGate3SurfaceMutation == 1)

            // Same frame_seq=1 replay without observing the post-hover frame MUST still veto
            // at pre-move Gate 3 (zero-delivery, no mouseMove or pre_press_veto).
            poster.sent.removeAll()
            let sameSeq = try await send("click 640 400", to: s, seq: 1, cmdID: "hover1_same")
            #expect(!sameSeq.ok && sameSeq.error == "stale_target")
            #expect(sameSeq.via == "none" && sameSeq.observed["pre_press_veto"] == nil)
            #expect(poster.sent.isEmpty)

            // Strictly newer frame_seq=2 (re-observed after hover) consumes the memo and passes
            // even when post-move hover mutates Δ > 48 again on the exact same harmless button.
            poster.sent.removeAll()
            let second = try await send("click 640 400", to: s, seq: 2, cmdID: "hover2")
            #expect(second.ok)
            #expect(poster.sent == [.mouseMove, .mouseDown, .mouseUp])
        }

        // 2) Continuous post-hover animation arriving before click #2's pre-move check ALSO passes via memo.
        do {
            let poster = HoverPoster()
            let s = session(poster)
            let area = display
            s.readClickOutcome = { _ in .resolved(AXTargetSnapshot(role: "AXButton", title: "卫星")) }
            var nextSeq: UInt32 = 2
            poster.onMove = { [weak s] in
                guard let s else { return }
                let seq = nextSeq
                nextSeq += 1
                s.history.record(seq: seq, ts: s.clock.now(), changedRect: [620, 380, 40, 40],
                                 grid: mutatedGrid(seq % 2 == 0 ? 180 : 120), display: area)
                s.frames[seq] = s.frames[1]
            }
            let first = try await send("click 640 400", to: s, seq: 1, cmdID: "anim_hover1")
            #expect(!first.ok && first.error == "stale_target" && first.observed["pre_press_veto"] == "1")

            // Frame 3 mutates again BEFORE click #2 (against seq=2) dispatches.
            s.history.record(seq: 3, ts: s.clock.now(), changedRect: [620, 380, 40, 40],
                             grid: mutatedGrid(230), display: area)
            s.frames[3] = s.frames[1]
            nextSeq = 4
            poster.sent.removeAll()
            let second = try await send("click 640 400", to: s, seq: 2, cmdID: "anim_hover2")
            #expect(second.ok)
            #expect(poster.sent == [.mouseMove, .mouseDown, .mouseUp])
        }

        // 3) High-risk target ("删除") MUST NOT write memo on post-move veto; next frame still vetoes.
        do {
            let poster = HoverPoster()
            let s = session(poster, confirmations: false)
            let area = display
            s.readClickOutcome = { _ in .resolved(AXTargetSnapshot(role: "AXButton", title: "删除")) }
            var nextSeq: UInt32 = 2
            poster.onMove = { [weak s] in
                guard let s else { return }
                let seq = nextSeq
                nextSeq += 1
                s.history.record(seq: seq, ts: s.clock.now(), changedRect: [620, 380, 40, 40],
                                 grid: mutatedGrid(seq % 2 == 0 ? 180 : 120), display: area)
                s.frames[seq] = s.frames[1]
            }
            let risky1 = try await send("click 640 400", to: s, seq: 1, cmdID: "risky_h1")
            #expect(!risky1.ok && risky1.error == "stale_target" && risky1.observed["pre_press_veto"] == "1")
            #expect(poster.sent == [.mouseMove])

            poster.sent.removeAll()
            let risky2 = try await send("click 640 400", to: s, seq: 2, cmdID: "risky_h2")
            #expect(!risky2.ok && risky2.error == "stale_target")
            #expect(poster.sent == [.mouseMove])
        }

        // 4) Post-move target identity swap (hijack popup "图层" -> "取消") MUST NOT write memo;
        //    next frame still strictly vetoes.
        do {
            let poster = HoverPoster()
            let s = session(poster)
            let area = display
            var currentTitle = "图层"
            var nextSeq: UInt32 = 2
            s.readClickOutcome = { _ in .resolved(AXTargetSnapshot(role: "AXButton", title: currentTitle)) }
            poster.onMove = { [weak s] in
                guard let s else { return }
                let seq = nextSeq
                nextSeq += 1
                if seq == 2 { currentTitle = "取消" }
                s.history.record(seq: seq, ts: s.clock.now(), changedRect: [620, 380, 40, 40],
                                 grid: mutatedGrid(seq % 2 == 0 ? 180 : 120), display: area)
                s.frames[seq] = s.frames[1]
            }
            let swap1 = try await send("click 640 400", to: s, seq: 1, cmdID: "swap_h1")
            #expect(!swap1.ok && swap1.error == "stale_target" && swap1.observed["pre_press_veto"] == "1")
            #expect(poster.sent == [.mouseMove])

            // Even if the button settles back to "图层" (or stays "取消"), no memo was recorded on swap1!
            currentTitle = "图层"
            poster.sent.removeAll()
            let swap2 = try await send("click 640 400", to: s, seq: 2, cmdID: "swap_h2")
            #expect(!swap2.ok && swap2.error == "stale_target")
            #expect(poster.sent == [.mouseMove])
        }

        // 5) Sensitive intent or generic container (`AXWebArea`) MUST NOT write memo on post-move veto.
        for kind in ["sensitive", "generic"] {
            let poster = HoverPoster()
            let s = session(poster)
            let area = display
            s.readClickOutcome = { _ in
                kind == "generic"
                    ? .resolved(AXTargetSnapshot(role: "AXWebArea", title: "Map"))
                    : .resolved(AXTargetSnapshot(role: "AXButton", title: "图层"))
            }
            var nextSeq: UInt32 = 2
            poster.onMove = { [weak s] in
                guard let s else { return }
                let seq = nextSeq
                nextSeq += 1
                s.history.record(seq: seq, ts: s.clock.now(), changedRect: [620, 380, 40, 40],
                                 grid: mutatedGrid(seq % 2 == 0 ? 180 : 120), display: area)
                s.frames[seq] = s.frames[1]
            }
            let out1 = try await send("click 640 400", to: s, sensitive: kind == "sensitive", seq: 1, cmdID: "sec1_\(kind)")
            #expect(!out1.ok && out1.error == "stale_target")
            #expect(poster.sent == [.mouseMove])

            poster.sent.removeAll()
            let out2 = try await send("click 640 400", to: s, sensitive: kind == "sensitive", seq: 2, cmdID: "sec2_\(kind)")
            #expect(!out2.ok && out2.error == "stale_target")
            #expect(poster.sent == [.mouseMove])
        }
    }

    @Test("pre_press_veto is emitted only for stale_target after pure mouseMove with zero press or release events")
    func prePressVetoFactGuardsPressAndErrorBoundaries() {
        final class TriggerPoster: EventPoster {
            var sent: [OSEvent.Kind] = []
            var onEvent: (OSEvent.Kind) -> Void = { _ in }
            func post(_ event: OSEvent, to target: PostTarget) {
                sent.append(event.kind)
                onEvent(event.kind)
            }
        }
        let mapping = Mapping(shotW: 1280, shotH: 800, display: PointerDispatchTests.display)

        // 1) stale_target after mouseMove (before mouseDown) -> via="hid-events", posted="1", pre_press_veto="1".
        do {
            let poster = TriggerPoster()
            let ex = Executor(mode: .drive, poster: poster)
            var veto: String?
            poster.onEvent = { kind in if kind == .mouseMove { veto = "stale_target" } }
            let out = ex.execute(.click(x: 640, y: 400, button: .left, count: 1), mapping: mapping,
                                 preDispatchCheck: { veto })
            #expect(!out.ok && out.error == "stale_target")
            #expect(out.via == "hid-events" && out.observed["posted"] == "1")
            #expect(out.observed["pre_press_veto"] == "1")
            #expect(poster.sent == [.mouseMove])
        }

        // 2) stale_target AFTER mouseDown has already posted -> MUST NOT attach pre_press_veto.
        do {
            let poster = TriggerPoster()
            let ex = Executor(mode: .drive, poster: poster)
            var veto: String?
            poster.onEvent = { kind in if kind == .mouseDown { veto = "stale_target" } }
            let out = ex.execute(.click(x: 640, y: 400, button: .left, count: 1), mapping: mapping,
                                 preDispatchCheck: { veto })
            #expect(!out.ok && out.error == "stale_target")
            #expect(out.via == "hid-events" && out.observed["posted"] == "2")
            #expect(out.observed["pre_press_veto"] == nil)
            #expect(poster.sent.contains(.mouseDown))
        }

        // 3) stale_context after mouseMove -> MUST NOT attach pre_press_veto.
        do {
            let poster = TriggerPoster()
            let ex = Executor(mode: .drive, poster: poster)
            var veto: String?
            poster.onEvent = { kind in if kind == .mouseMove { veto = "stale_context" } }
            let out = ex.execute(.click(x: 640, y: 400, button: .left, count: 1), mapping: mapping,
                                 preDispatchCheck: { veto })
            #expect(!out.ok && out.error == "stale_context")
            #expect(out.via == "hid-events" && out.observed["posted"] == "1")
            #expect(out.observed["pre_press_veto"] == nil)
        }

        // 4) stale_target after keyDown -> MUST NOT attach pre_press_veto.
        do {
            let poster = TriggerPoster()
            let ex = Executor(mode: .drive, poster: poster)
            var veto: String?
            poster.onEvent = { kind in if kind == .keyDown { veto = "stale_target" } }
            let out = ex.execute(.press(keys: ["shift", "a"]), mapping: mapping,
                                 preDispatchCheck: { veto })
            #expect(!out.ok && out.error == "stale_target")
            #expect(out.via == "hid-events" && out.observed["posted"] == "1")
            #expect(out.observed["pre_press_veto"] == nil)
        }

        // 5) Held modifier released by catch-block releaseAll() after post-move veto -> MUST NOT attach pre_press_veto.
        do {
            let poster = TriggerPoster()
            let ex = Executor(mode: .drive, poster: poster)
            #expect(ex.execute(.hold(key: "shift"), mapping: mapping).ok)
            poster.sent.removeAll()
            var veto: String?
            poster.onEvent = { kind in if kind == .mouseMove { veto = "stale_target" } }
            let out = ex.execute(.click(x: 640, y: 400, button: .left, count: 1), mapping: mapping,
                                 preDispatchCheck: { veto })
            #expect(!out.ok && out.error == "stale_target")
            #expect(out.via == "hid-events" && out.observed["posted"] == "1")
            #expect(out.observed["pre_press_veto"] == nil)
            #expect(poster.sent == [.mouseMove, .keyUp])
        }
    }

    @Test("Drive click hitting StarDive own floating window reports off_target_window with own_floating_window observed reason")
    func ownFloatingWindowRefusalIncludesStructuralReason() async throws {
        let poster = RecordingPoster()
        let s = session(poster)
        let mapped = try #require(s.frames[1]).toGlobal(640, 400)
        s.executor.hitsOwnFloatingWindow = { pt in abs(pt.x - mapped.x) <= 20 && abs(pt.y - mapped.y) <= 20 }
        let out = try await send("click 640 400", to: s, seq: 1, cmdID: "own1")
        #expect(!out.ok)
        #expect(out.error == "off_target_window")
        #expect(out.via == "none")
        #expect(out.observed["posted"] == "0")
        #expect(out.observed["reason"] == "own_floating_window")
    }

    @Test func sensitiveReturnWithGenericDefaultAndCancelFocusRequiresReview() async throws {
        let poster = RecordingPoster()
        let s = session(poster)
        s.readFocusedOutcome = { .resolved(AXTargetSnapshot(role: "AXButton", title: "取消", defaultButton: "确定")) }
        let result = try await send("press return", to: s, sensitive: true)
        #expect(result.error == "local_ax_guard_cancelled")
        #expect(poster.log.isEmpty)
    }

    @Test func changingTheKeyboardRecipientDuringAXReadRefusesTheKey() async throws {
        let poster = RecordingPoster()
        let s = session(poster)
        var pid: pid_t = 42
        s.executor.frontmostPID = { pid }
        s.executor.processIdentity = { ProcessIdentity(pid: $0, startSec: 10, startUsec: 0) }
        s.readFocusedOutcome = {
            pid = 43
            return .resolved(AXTargetSnapshot(role: "AXTextField", title: "搜索"))
        }
        let result = try await send("press return", to: s)
        #expect(result.error == "stale_target")
        #expect(poster.log.isEmpty)
    }

    @Test(arguments: ["drag", "move", "offset", "no-prompts", "late"])
    func rejectChangedPatchBeforeDispatch(_ kind: String) async throws {
        let poster = RecordingPoster()
        let s = session(poster, mode: kind == "late" ? .background : .drive,
                        provider: kind == "drag" ? LiveProviders.seedRealtime : LiveProviders.raixisStarDive,
                        confirmations: kind != "no-prompts")
        let x = kind == "offset" ? 655 : 640
        let next = grid(x)
        var gate = FrameGate()
        gate.commit(grid().samples)
        let changed = try #require(gate.diff(next.samples, width: 1280, height: 800))
        let update = {
            s.history.record(seq: 2, ts: s.clock.now(), changedRect: changed, grid: next, display: self.display)
        }
        if kind == "late" {
            let target = ProcessIdentity(pid: 2111111111, startSec: 10, startUsec: 0)
            s.executor.screenClickProcess = { _ in target }
            s.executor.targetAlive = { _ in true }
            s.readAppClickOutcome = { _, _ in .empty }
            s.executor.pixelHit = { _, _ in update(); return nil }
        } else {
            update()
        }
        let line = kind == "move" ? "move 640 400" : "click 640 400"
        let result = try await send(kind == "drag" ? "drag 100 100 640 400" : line,
                                    to: s, epoch: kind == "drag" ? nil : 0)
        #expect(result.error == "stale_target")
        #expect(poster.log.isEmpty)
    }
}

extension Executor {
    /// No real app lookup in tests that approve a drive-mode prompt.
    func stubReviewRecipient() {
        let process = ProcessIdentity(pid: 2111111111, startSec: 1, startUsec: 0)
        screenClickProcess = { _ in process }
        targetAlive = { $0 == process }
        frontmostPID = { process.pid }
        processIdentity = { $0 == process.pid ? process : nil }
    }
}

@Suite struct LaneBNativeBoundaryTests {
    @Test func interruptionDuringKeyTargetCheckPreventsKeyDown() {
        let poster = RecordingPoster()
        let ex = Executor(mode: .drive, poster: poster)
        var interrupted = false
        ex.activePreDispatchCheck = { interrupted ? "stale_context" : nil }
        #expect(throws: Executor.FinalReviewVetoed.self) {
            try ex.postAll([OSEvent(.keyDown, key: "return")], to: .system, beforeKey: {
                interrupted = true
                return true
            })
        }
        #expect(poster.log.isEmpty)
    }

    @Test func backgroundCancellationAfterFirstKeyReportsPartialDelivery() {
        final class StopAfterKey: EventPoster {
            weak var executor: Executor?
            var keys: [OSEvent.Kind] = []
            func post(_ e: OSEvent, to target: PostTarget) {
                keys.append(e.kind)
                if e.kind == .keyDown { executor?.cancel() }
            }
        }
        let recorder = StopAfterKey()
        let ex = Executor(mode: .background, poster: recorder)
        recorder.executor = ex
        ex.preferAX = false
        ex.lastPID = 2111111111
        let out = ex.execute(.press(keys: ["cmd", "s"]), mapping: nil)
        #expect(!out.ok)
        #expect(out.via == "pid-events")
        #expect(out.postedAt != nil)
        #expect(out.observed["posted"] == "1")
        #expect(recorder.keys == [.keyDown, .keyUp])
        #expect(ex.held.isEmpty)
    }

    @Test(arguments: ["select", "replace"])
    func interruptedAXSelectionMakesNoFurtherWrite(_ step: String) throws {
        let input = BackgroundSelectAllTests.Field()
        let ex = Executor(mode: .background, poster: RecordingPoster())
        let field = input.field()
        if step == "replace" {
            try #require(ex.selectAll(field: field, pid: 42, planned: []) { _ in true }.ok)
        }
        ex.activePreDispatchCheck = { "stale_context" }
        let before = input.range
        let out: ExecOutcome
        if step == "select" {
            out = ex.selectAll(field: field, pid: 42, planned: []) { _ in true }
        } else {
            let selection = try #require(ex.selectedAll)
            out = ex.replaceSelection(selection, text: "replacement", pid: 42, requested: nil, planned: [])
        }
        #expect(out.error == "stale_context")
        #expect(input.range == before)
        #expect(input.writes.isEmpty)
    }

    @Test(arguments: ["beforeSelection", "finalAXRead"])
    func directoryVetoBeforeEachNativeWrite(_ phase: String) {
        let ex = Executor(mode: .background, poster: RecordingPoster())
        let target = ProcessIdentity(pid: 2111111111, startSec: 2, startUsec: 3)
        ex.targetAlive = { $0 == target }
        ex.frontmostPID = { nil }
        var selected = 0, pressed = 0
        var finalRead = false, interrupted = phase == "beforeSelection"
        ex.activePreDispatchCheck = { interrupted ? "stale_context" : nil }
        let hit = Executor.FileRowHit(
            pid: target.pid, frame: CGRect(x: 0, y: 0, width: 100, height: 30), enabled: true,
            stillMatches: { true }, select: { selected += 1; return true },
            readyForKeys: { if finalRead { interrupted = true }; return true },
            listFocused: { true }, isDirectoryTarget: true
        )
        let out = ex.openFolder(hit, at: CGPoint(x: 10, y: 10), target: target) {
            .available(recheck: { finalRead = true; return true }, press: { pressed += 1; return .success })
        }
        #expect(out.error == "stale_context")
        #expect(selected == (phase == "beforeSelection" ? 0 : 1))
        #expect(pressed == 0)
    }
}

extension LaneBNativeBoundaryTests {
    @Test(arguments: ["focus", "fallback", "insert"])
    func elementFallbackRetainsVeto(_ stage: String) {
        let poster = RecordingPoster()
        let ex = Executor(mode: .drive, poster: poster)
        ex.frontmostPID = { 42 }
        var revoked = stage == "focus"
        var writes = 0
        ex.activePreDispatchCheck = { revoked ? "stale_context" : nil }
        let out = ex.typeIntoElement("abc", pid: 42, mapping: nil, focus: {
            if revoked { Issue.record("Focus after veto") }
            if stage == "fallback" { revoked = true; return false }
            return true
        }, axInsert: {
            revoked = true
            return nil
        }, clickCenter: {
            writes += 1
            return ExecOutcome(ok: true, via: "test")
        })
        #expect(out.error == "stale_context")
        #expect(poster.log.isEmpty)
        #expect(writes == 0)
    }

    @Test func nestedExecuteRestoresOuterCheck() {
        let poster = RecordingPoster()
        let ex = Executor(mode: .drive, poster: poster)
        var blocked = false
        ex.activePreDispatchCheck = { blocked ? "stale_context" : nil }
        #expect(ex.execute(.say(text: "ready"), mapping: nil).ok)
        blocked = true
        let out = ex.execute(.press(keys: ["return"]), mapping: nil)
        #expect(out.error == "stale_context" && out.via == "none")
        #expect(poster.log.isEmpty)
    }

    @MainActor @Test func idleDoubleEscapeRecordsOneStopAndTapFailureRefusesDrive() throws {
        var cfg = SessionConfig()
        cfg.mode = .drive
        cfg.captureEnabled = false
        let session = ClientSession(config: cfg, overlay: nil, poster: RecordingPoster())
        session.start(installTap: { _ in false }, ready: { Issue.record("Connected without takeover tap") })
        #expect(session.tap == nil)
        session.start(installTap: { _ in true }, ready: {})
        let tap = try #require(session.tap)
        for t in [1.0, 1.15] {
            tap.handle(ObservedInput(kind: .keyDown, keyCode: Keys.escapeKeyCode, userData: 0, time: t))
        }
        #expect(session.finalReviewGate.stats.interruptsRecorded == 1)
        #expect(session.finalReviewGate.lastInterruptTs == 1.15)
    }
}
