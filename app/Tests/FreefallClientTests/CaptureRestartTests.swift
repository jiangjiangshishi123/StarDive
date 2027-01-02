import AppKit
import Foundation
import ScreenCaptureKit
import Testing
@testable import FreefallClient
import FreefallCore

/// The system stops a running capture when its display sleeps or is replaced.
/// No screen capture or permission prompt here: only the session's response.
@MainActor
@Suite struct CaptureRestartTests {
    @Test func restartDelayDoublesUpToThirtySeconds() {
        #expect((0...6).map { ClientSession.captureRestartDelay(after: $0) } == [1, 2, 4, 8, 16, 30, 30])
    }

    @Test func restartsTheCurrentCaptureOnceAfterASystemStop() {
        let session = ClientSession(config: SessionConfig())
        let old = session.newCapturer()
        let current = session.newCapturer()
        session.capturer = current
        var logs: [String] = []
        session.events.log = { logs.append($0) }

        session.captureStopped(old)  // a capturer already replaced
        #expect(session.captureRestart == nil)

        session.captureStopped(current)
        session.captureStopped(current)  // a second report while one restart waits
        #expect(session.captureRestart != nil && session.captureRestarts == 1)
        #expect(logs == ["capture: stopped by the system; restarting in 1 s"])

        session.close()
        #expect(session.captureRestart == nil)
        session.captureStopped(current)
        #expect(session.captureRestart == nil && logs.count == 1)
    }

    /// A start that fails while restarting: SCStreamErrorDomain, as for a display that is not there.
    static let gone = NSError(domain: "SCStreamErrorDomain", code: -3815)

    @Test func aFailedRestartIsTriedAgainAndReportedOnlyAfterAboutAMinute() {
        let session = ClientSession(config: SessionConfig())
        let c = session.newCapturer()
        session.capturer = c
        session.captureRestarts = 1  // the system stopped capture and it restarted once
        var logs: [String] = []
        var errors: [String] = []
        session.events.log = { logs.append($0) }
        session.events.error = { errors.append($0.code) }

        session.captureStartFailed(c, error: Self.gone, permitted: true)
        #expect(session.captureRestart != nil && session.captureRestarts == 2)
        #expect(logs.last == "capture: restart failed; restarting in 2 s" && errors.isEmpty)

        session.captureRestarts = 6  // about a minute of tries
        session.captureStartFailed(c, error: Self.gone, permitted: true)
        #expect(session.captureRestart != nil && errors == ["capture_start"])
        session.close()
    }

    @Test func whileTheDisplaysSleepARestartWaitsForThemToWake() {
        let session = ClientSession(config: SessionConfig())
        let c = session.newCapturer()
        session.capturer = c
        session.captureRestarts = 1
        session.screensAsleep = true
        var logs: [String] = []
        session.events.log = { logs.append($0) }

        session.captureStartFailed(c, error: Self.gone, permitted: true)
        #expect(session.captureRestart == nil && !session.capturing)
        #expect(logs.last == "capture: waiting for the displays to wake")

        session.screensWoke()
        #expect(!session.screensAsleep && session.captureRestart != nil)
        #expect(logs.last == "capture: the displays woke; restarting in 1.5 s")
        session.close()
    }

    @Test func wakingDisplaysLeaveARunningCaptureAlone() {
        let session = ClientSession(config: SessionConfig())
        session.capturer = session.newCapturer()
        session.capturing = true
        session.screensWoke()  // no system stop since the last frame
        #expect(session.captureRestart == nil && session.captureRestarts == 0)
    }

    @Test func aRestartWithoutPermissionIsReportedNotRetried() {
        let session = ClientSession(config: SessionConfig())
        let c = session.newCapturer()
        session.capturer = c
        session.captureRestarts = 1
        var errors: [String] = []
        session.events.error = { errors.append($0.code) }
        session.captureStartFailed(c, error: Self.gone, permitted: false)
        #expect(session.captureRestart == nil && errors == ["capture_start"])
    }

    @Test func systemStopSharingIsNotAPermissionFailureAndNeedsAnExplicitReconnect() {
        let session = ClientSession(config: SessionConfig())
        defer { session.close() }
        let old = session.newCapturer()
        let source = session.newCapturer()
        session.capturer = source
        session.capturing = true
        session.noteScreenFrame()
        var errors: [ErrorEvent] = []
        session.events.error = { errors.append($0) }
        var interruptions: [ScreenCaptureInterruption] = []
        session.events.captureInterrupted = { interruptions.append($0) }
        let stopped = NSError(domain: SCStreamError.errorDomain, code: -3817)
        session.captureStopped(old, error: stopped)
        #expect(session.capturing && errors.isEmpty)
        session.captureStopped(source, error: NSError(domain: "Other", code: -3817))
        #expect(session.captureRestart != nil)
        session.captureStopped(source, error: stopped)
        session.captureStopped(source, error: stopped)
        session.screensWoke()
        #expect(!session.capturing && session.lastScreenFrameAt == nil && source.stopped)
        #expect(session.captureRestart == nil && !session.restartsCapture(source))
        #expect(interruptions == [.stopped])
        #expect(errors == [ErrorEvent(code: "capture_start", message: ScreenCapturer.sharingStopped)])
    }

    /// Stop and Escape pause input, not capture: a capture the system stops
    /// during the pause restarts, so the user resumes onto the current screen.
    @Test func aPauseDoesNotHoldBackARestart() {
        let session = ClientSession(config: SessionConfig())
        let c = session.newCapturer()
        session.capturer = c
        var logs: [String] = []
        session.events.log = { logs.append($0) }

        session.captureStopped(c)
        session.userStop()  // a restart waits when the user pauses
        #expect(session.stopped && session.captureRestart != nil && session.restartsCapture(c))

        session.captureStartFailed(c, error: Self.gone, permitted: true)  // it ran, during the pause, and failed
        #expect(session.captureRestart != nil && session.captureRestarts == 2)
        #expect(logs.last == "capture: restart failed; restarting in 2 s")

        session.captureRestart?.cancel()
        session.captureRestart = nil
        session.captureStopped(c)  // the system stops capture again, still paused
        #expect(session.captureRestart != nil && session.captureRestarts == 3)
        session.close()
    }

    @Test func aClosedSessionOrAReplacedCaptureIsNotRestarted() {
        let session = ClientSession(config: SessionConfig())
        let c = session.newCapturer()
        session.capturer = c
        session.capturer = session.newCapturer()
        #expect(!session.restartsCapture(c))

        session.capturer = c
        session.captureRestarts = 1
        session.close()
        #expect(!session.restartsCapture(c))
        session.scheduleCaptureRestart(of: c, why: "capture: the displays woke")
        session.screensWoke()
        #expect(session.captureRestart == nil && session.captureRestarts == 1)
    }

    /// A last picture of the stopped stream (a snapshot, or a frame already on
    /// its way) can arrive while the restart waits. Counting it as a recovery
    /// made the restart, when it failed, look like a first start: reported at
    /// once and never tried again.
    @Test func aLateFrameOfTheStoppedStreamIsNotARecovery() {
        let session = ClientSession(config: SessionConfig())
        let c = session.newCapturer()
        session.capturer = c
        var errors: [String] = []
        session.events.error = { errors.append($0.code) }

        session.captureStopped(c)
        session.captureRecovered()
        #expect(session.captureRestarts == 1)

        session.cancelCaptureRestart()  // the restart ran, and failed
        session.captureStartFailed(c, error: Self.gone, permitted: true)
        #expect(session.captureRestart != nil && session.captureRestarts == 2 && errors.isEmpty)

        session.cancelCaptureRestart()  // the next one ran, and a frame came
        session.captureRecovered()
        #expect(session.captureRestarts == 0)
        session.close()
    }

    @Test func aRecoveredCaptureGetsAFreshDelayAndOneReportOnTheNextInterruption() {
        var config = SessionConfig()
        config.sharedDisplayID = 7
        config.inputTap = false
        let session = ClientSession(config: config)
        defer { session.close() }
        var logs: [String] = []
        var errors: [String] = []
        session.events.log = { logs.append($0) }
        session.events.error = { errors.append($0.code) }

        for outage in 1...2 {
            let c = session.newCapturer()
            session.capturer = c
            session.captureStopped(c)
            #expect(session.captureRestart != nil && session.captureRestarts == 1)
            #expect(logs.last == "capture: stopped by the system; restarting in 1 s")

            // Advance the scheduled attempts without starting a real stream.
            for attempt in 1...7 {
                session.cancelCaptureRestart()
                session.captureStartFailed(c, error: Self.gone, permitted: true)
                #expect(session.captureRestart != nil)
                #expect(errors.count == (attempt < 6 ? outage - 1 : outage))
            }
            session.cancelCaptureRestart()
            var frame = LocalTestCaptureTests.sampleFrame(7)
            frame.seq = UInt32(outage)
            session.recordFrame(frame)
            #expect(session.lastFrameSeq == frame.seq)
            #expect(session.captureRestarts == 0)
        }
        #expect(errors == ["capture_start", "capture_start"])
    }

    @Test func aWakeDoesNotRetryAfterPermissionIsLost() {
        let session = ClientSession(config: SessionConfig())
        defer { session.close() }
        let c = session.newCapturer()
        session.capturer = c
        session.captureStopped(c)
        session.cancelCaptureRestart()
        var errors: [String] = []
        session.events.error = { errors.append($0.code) }

        session.captureStartFailed(c, error: Self.gone, permitted: false)
        session.screensWoke()
        #expect(session.captureRestart == nil && errors == ["capture_start"])
    }

    @Test func restartingKeepsTheScreenChosenByThePointerAtSessionStart() {
        var config = SessionConfig()
        config.sharedDisplayID = nil
        let session = ClientSession(config: config)
        defer { session.close() }
        let original = session.configCapture { 7 }
        #expect(original.displayID == 7)
        let source = ScreenCapturer(options: original, clock: session.clock) { _ in }
        session.capturer = source
        source.stop()  // The restart stops the source before creating its replacement.

        let afterWake = session.configCapture { 8 }
        #expect(afterWake.displayID == 7)
    }

    @Test func stoppingTheSourceDuringBackoffPreventsItsRestart() throws {
        var config = SessionConfig()
        config.sharedDisplayID = 7
        config.inputTap = false
        let session = ClientSession(config: config)
        defer { session.close() }
        let c = session.newCapturer()
        session.capturer = c
        c.onStop = { [weak session, weak c] _ in
            if let c { session?.captureStopped(c) }
        }

        c.streamStopped(Self.gone)
        try #require(session.captureRestart != nil && session.restartsCapture(c))
        c.stop()  // the bound process exited while the restart was waiting
        #expect(!session.restartsCapture(c))
    }

    @Test func ownStopIsNotRestarted() {
        let session = ClientSession(config: SessionConfig())
        let c = session.newCapturer()
        session.capturer = c
        var notifications = 0
        c.onStop = { _ in notifications += 1 }
        c.stop()
        c.streamStopped(Self.gone)
        #expect(notifications == 0)
        session.captureStopped(c)
        #expect(session.captureRestart == nil && session.captureRestarts == 0)
    }

    /// Closing a MacBook lid marks displays asleep (`Displays.inventory()` returns
    /// `nil` or marks the built-in display sleeping) before ScreenCaptureKit
    /// finishes stopping the stream. An in-flight frame landing in that window
    /// must be dropped without tearing down the session or forcing display review.
    @Test func inFlightFrameDuringLidCloseDoesNotEndSingleDisplaySharing() async throws {
        var config = SessionConfig()
        config.sharedDisplayID = 7
        config.inputTap = false
        let session = ClientSession(config: config)
        defer { session.close() }
        var topology: DisplayTopology? = nil
        session.inventory = { topology }
        var ended: [String] = []
        session.events.sharingEnded = { ended.append($0) }
        var sent = 0
        session.events.frame = { _ in sent += 1 }

        let c = session.newCapturer()
        session.capturer = c
        session.capturing = true
        let frame = LocalTestCaptureTests.sampleFrame(7)

        // 1. All displays asleep / mid-reconfiguration (`inventory()` returns `nil`).
        c.onFrame(frame)
        await Task.yield()
        try await Task.sleep(for: .milliseconds(20))
        #expect(ended.isEmpty && !session.stopped && sent == 0)

        // 2. Clamshell lid close: built-in display 7 is sleeping while display 3 stays awake.
        topology = DisplayTopology([
            ScreenEndpoint(id: 3, rect: CGRect(x: -800, y: 0, width: 800, height: 500), scale: 1),
            ScreenEndpoint(id: 7, active: false, sleeping: true, rect: CGRect(x: 0, y: 0, width: 800, height: 500), scale: 1),
        ], main: 3)
        c.onFrame(frame)
        try await Task.sleep(for: .milliseconds(20))
        #expect(ended.isEmpty && !session.stopped && sent == 0)

        // 3. `screensAsleep == true` (e.g. stand-in display during lid transition).
        session.screensAsleep = true
        topology = DisplayTopology([
            ScreenEndpoint(id: 3, rect: CGRect(x: -800, y: 0, width: 800, height: 500), scale: 1),
        ], main: 3)
        c.onFrame(frame)
        try await Task.sleep(for: .milliseconds(20))
        #expect(ended.isEmpty && !session.stopped && sent == 0)

        // 4. Genuine awake display removal still ends sharing and requests review.
        session.screensAsleep = false
        c.onFrame(frame)
        for _ in 0..<20 where ended.isEmpty { try await Task.sleep(for: .milliseconds(10)) }
        #expect(ended == ["display_changed"] && session.stopped && sent == 0)
    }

    @Test func systemSleepAndWakeNotificationsDeferAndRestoreCaptureWithoutDuplicateRestarts() {
        let session = ClientSession(config: SessionConfig())
        defer { session.close() }
        let c = session.newCapturer()
        session.capturer = c
        session.capturing = true
        var logs: [String] = []
        session.events.log = { logs.append($0) }
        let center = NotificationCenter()
        session.watchScreens(center: center)

        // Sleep arrives first, then SCStream reports stop while asleep.
        center.post(name: NSWorkspace.willSleepNotification, object: nil)
        #expect(session.screensAsleep)
        session.captureStopped(c)
        #expect(session.captureRestart == nil && !session.capturing && session.captureRestarts == 1)

        // Paired system + display wake notifications schedule a single 1 s restart.
        center.post(name: NSWorkspace.didWakeNotification, object: nil)
        center.post(name: NSWorkspace.screensDidWakeNotification, object: nil)
        #expect(!session.screensAsleep && session.captureRestart != nil && session.captureRestarts == 2)
        #expect(logs.filter { $0.contains("the displays woke") }.count == 1)
    }

    @Test func sleepCancelsPendingSystemStopRestartUntilWake() {
        let session = ClientSession(config: SessionConfig())
        defer { session.close() }
        let c = session.newCapturer()
        session.capturer = c
        session.capturing = true
        let center = NotificationCenter()
        session.watchScreens(center: center)

        // Stream stops slightly before macOS delivers screensDidSleepNotification.
        session.captureStopped(c)
        #expect(session.captureRestart != nil && session.captureRestarts == 1)

        center.post(name: NSWorkspace.screensDidSleepNotification, object: nil)
        #expect(session.screensAsleep && session.captureRestart == nil && !session.capturing && session.captureRestarts == 1)

        center.post(name: NSWorkspace.screensDidWakeNotification, object: nil)
        #expect(!session.screensAsleep && session.captureRestart != nil && session.captureRestarts == 2)
    }

    @Test func screenLockWithoutDisplaySleepRecoversOnUnlock() {
        let session = ClientSession(config: SessionConfig())
        defer { session.close() }
        let c = session.newCapturer()
        session.capturer = c
        session.capturing = true
        let workspace = NotificationCenter()
        let distributed = NotificationCenter()
        session.watchScreens(center: workspace, distributedCenter: distributed)

        distributed.post(name: ClientSession.screenLockedNotification, object: nil)
        #expect(session.screenLocked && !session.displayAsleep && !session.sessionInactive && session.screensAsleep)
        session.captureStopped(c)
        #expect(session.captureRestart == nil && !session.capturing && session.captureRestarts == 1)

        distributed.post(name: ClientSession.screenUnlockedNotification, object: nil)
        #expect(!session.screenLocked && !session.screensAsleep)
        #expect(session.captureRestart != nil && session.captureRestarts == 2)
    }

    @Test func screenLockAndDisplaySleepDoNotResumeOnDisplayWakeAlone() {
        let session = ClientSession(config: SessionConfig())
        defer { session.close() }
        let c = session.newCapturer()
        session.capturer = c
        session.capturing = true
        let workspace = NotificationCenter()
        let distributed = NotificationCenter()
        session.watchScreens(center: workspace, distributedCenter: distributed)

        distributed.post(name: ClientSession.screenLockedNotification, object: nil)
        workspace.post(name: NSWorkspace.screensDidSleepNotification, object: nil)
        #expect(session.screenLocked && session.displayAsleep && session.screensAsleep)
        session.captureStopped(c)
        #expect(session.captureRestart == nil && !session.capturing && session.captureRestarts == 1)

        // Display wakes briefly while still locked: must NOT restart capture yet.
        workspace.post(name: NSWorkspace.screensDidWakeNotification, object: nil)
        #expect(!session.displayAsleep && session.screenLocked && session.screensAsleep)
        #expect(session.captureRestart == nil && session.captureRestarts == 1)

        // Unlocking clears the final gate and schedules capture recovery.
        distributed.post(name: ClientSession.screenUnlockedNotification, object: nil)
        #expect(!session.screenLocked && !session.screensAsleep)
        #expect(session.captureRestart != nil && session.captureRestarts == 2)
    }

    @Test func fastUserSwitchResignAndBecomeActiveRestoresCapture() {
        let session = ClientSession(config: SessionConfig())
        defer { session.close() }
        let c = session.newCapturer()
        session.capturer = c
        session.capturing = true
        let workspace = NotificationCenter()
        let distributed = NotificationCenter()
        session.watchScreens(center: workspace, distributedCenter: distributed)

        workspace.post(name: NSWorkspace.sessionDidResignActiveNotification, object: nil)
        #expect(session.sessionInactive && session.screensAsleep)
        session.captureStopped(c)
        #expect(session.captureRestart == nil && !session.capturing && session.captureRestarts == 1)

        // Display wake while another user session is active must not resume.
        workspace.post(name: NSWorkspace.screensDidWakeNotification, object: nil)
        #expect(session.screensAsleep && session.captureRestart == nil)

        workspace.post(name: NSWorkspace.sessionDidBecomeActiveNotification, object: nil)
        #expect(!session.sessionInactive && !session.screensAsleep)
        #expect(session.captureRestart != nil && session.captureRestarts == 2)
    }

    @Test func screenObserversDetachOnCloseAndDeinit() {
        let workspace = NotificationCenter()
        let distributed = NotificationCenter()

        let session = ClientSession(config: SessionConfig())
        session.watchScreens(center: workspace, distributedCenter: distributed)
        session.close()
        distributed.post(name: ClientSession.screenLockedNotification, object: nil)
        workspace.post(name: NSWorkspace.sessionDidResignActiveNotification, object: nil)
        #expect(!session.screensAsleep && !session.screenLocked && !session.sessionInactive)

        weak var weakSession: ClientSession?
        do {
            let ephemeral = ClientSession(config: SessionConfig())
            ephemeral.watchScreens(center: workspace, distributedCenter: distributed)
            weakSession = ephemeral
        }
        #expect(weakSession == nil)
        workspace.post(name: NSWorkspace.screensDidSleepNotification, object: nil)
        distributed.post(name: ClientSession.screenLockedNotification, object: nil)
        workspace.post(name: NSWorkspace.sessionDidBecomeActiveNotification, object: nil)
        distributed.post(name: ClientSession.screenUnlockedNotification, object: nil)
    }

    @Test func wakeWindowTransient3817RetriesTwiceWithBoundedBackoffAndStopsOnThirdOrActiveStream() {
        var cfg = SessionConfig()
        cfg.capture.preflight = { true }
        let session = ClientSession(config: cfg)
        defer { session.close() }
        let logDir = FileManager.default.temporaryDirectory.appendingPathComponent("wake-3817-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: logDir) }
        let store = ClientLogStore(logURL: logDir.appendingPathComponent("client.log"), maxFileBytes: 64 * 1024, keepRotations: 2, mirrorToOSLog: false)
        session.logger = store

        var logs: [String] = []
        var interruptions: [ScreenCaptureInterruption] = []
        session.events.log = { logs.append($0) }
        session.events.captureInterrupted = { interruptions.append($0) }
        let stopped = NSError(domain: SCStreamError.errorDomain, code: -3817)

        // 1) Wake sets lastWakeOrUnlockAt; fresh stream (framesSeen == 0) with preflight == true
        //    gets 2 bounded retries (2s -> 4s), then 3rd -3817 enters .stopped with sanitized diagnostics.
        let c1 = session.newCapturer()
        session.capturer = c1
        session.captureRestarts = 1
        session.screensWoke()
        #expect(session.lastWakeOrUnlockAt != nil)
        #expect(logs.last == "capture: the displays woke; restarting in 1.5 s")
        session.cancelCaptureRestart()

        session.captureStopped(c1, error: stopped)
        #expect(interruptions.isEmpty && session.wakeStoppedRetries == 1 && session.captureRestart != nil)
        #expect(logs.last == "capture: transient wake stop; restarting in 2 s")

        // Second -3817 on replacement stream (framesSeen == 0) backs off to 4s.
        session.cancelCaptureRestart()
        let c2 = session.newCapturer()
        session.capturer = c2
        session.captureStopped(c2, error: stopped)
        #expect(interruptions.isEmpty && session.wakeStoppedRetries == 2 && session.captureRestart != nil)
        #expect(logs.last == "capture: transient wake stop; restarting in 4 s")

        // Third -3817 exhausts the bounded retry budget -> enters .stopped with real permitted=true & prior_restarts.
        session.cancelCaptureRestart()
        let c3 = session.newCapturer()
        session.capturer = c3
        session.captureStopped(c3, error: stopped)
        #expect(interruptions == [.stopped] && session.captureRestart == nil && c3.stopped)
        let logText = store.logsForReport().map(\.text).joined(separator: "\n")
        #expect(logText.contains("permitted=true"))
        #expect(logText.contains("prior_restarts=4"))
        #expect(logText.contains("frames_seen=0"))

        // 2) Active stream (framesSeen > 0) receiving -3817 even right after wake MUST NOT retry
        //    (the user explicitly clicked macOS "Stop Sharing").
        var activeCfg = SessionConfig()
        activeCfg.capture.preflight = { true }
        let activeSession = ClientSession(config: activeCfg)
        defer { activeSession.close() }
        var activeInterruptions: [ScreenCaptureInterruption] = []
        activeSession.events.captureInterrupted = { activeInterruptions.append($0) }
        let activeCapturer = activeSession.newCapturer()
        activeCapturer.framesSeen = 5
        activeSession.capturer = activeCapturer
        activeSession.screensWoke()
        activeSession.captureStopped(activeCapturer, error: stopped)
        #expect(activeInterruptions == [.stopped] && activeSession.captureRestart == nil && activeSession.wakeStoppedRetries == 0)

        // 3) Preflight == false NEVER retries -3817 even within the wake window.
        var deniedCfg = SessionConfig()
        deniedCfg.capture.preflight = { false }
        let deniedSession = ClientSession(config: deniedCfg)
        defer { deniedSession.close() }
        var deniedInterruptions: [ScreenCaptureInterruption] = []
        deniedSession.events.captureInterrupted = { deniedInterruptions.append($0) }
        let deniedCapturer = deniedSession.newCapturer()
        deniedSession.capturer = deniedCapturer
        deniedSession.screensWoke()
        deniedSession.captureStopped(deniedCapturer, error: stopped)
        #expect(deniedInterruptions == [.stopped] && deniedSession.captureRestart == nil && deniedSession.wakeStoppedRetries == 0)

        // 4) Outside the 10 s wake window, -3817 NEVER retries even with framesSeen == 0.
        var lateCfg = SessionConfig()
        lateCfg.capture.preflight = { true }
        let lateSession = ClientSession(config: lateCfg)
        defer { lateSession.close() }
        var lateInterruptions: [ScreenCaptureInterruption] = []
        lateSession.events.captureInterrupted = { lateInterruptions.append($0) }
        let lateCapturer = lateSession.newCapturer()
        lateSession.capturer = lateCapturer
        lateSession.lastWakeOrUnlockAt = lateSession.clock.now() - 12.0
        lateSession.captureStopped(lateCapturer, error: stopped)
        #expect(lateInterruptions == [.stopped] && lateSession.captureRestart == nil)
    }
}
