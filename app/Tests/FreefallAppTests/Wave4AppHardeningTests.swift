import Foundation
import Testing
@testable import FreefallApp
@testable import FreefallClient
@testable import FreefallCore

private final class Wave4StubMic: MicrophoneStreaming {
    var deviceID: UInt32?
    var onChunk: ((Data) -> Void)?
    var onLevel: ((Double) -> Void)?
    var hasInputDevice = true
    func start() throws {}
    func stop() {}
}

private func deliverFrame(_ client: ClientSession) {
    client.events.frame(CapturedFrame(
        jpeg: Data(),
        seq: 1,
        ts: 1,
        width: 64,
        height: 40,
        display: DisplayGeometry(id: 1, x: 0, y: 0, widthPt: 64, heightPt: 40, scale: 1)
    ))
}

@Suite struct Wave4AppHardeningTests {
    // MARK: - P1-8: Accessibility hold red overlay pill clears upon frame recovery

    @Test @MainActor func accessibilityHoldRedOverlayPillClearsAfterGrantAndRealFrame() {
        let suite = "Wave4AppHardeningTests.ax-hold.\(UUID().uuidString)"
        let store = UserDefaults(suiteName: suite)!
        defer { store.removePersistentDomain(forName: suite) }

        let state = AppState(store: store, mic: Wave4StubMic(), edition: .openSource)
        state.readPermissions = { .init(screenRecording: true, accessibility: true, microphone: .allowed) }
        state.recordReadiness = { _ in }
        state.startAudioWatch = { _ in { } }

        let client = ClientSession(config: SessionConfig(), overlay: state.overlay)
        state.session = client
        state.wire(client)

        // 1) Simulate Accessibility hold: error event + lasting heldFrames(.noAccess) setting localized overlay text.
        client.events.error(ErrorEvent(code: "accessibility", message: ScreenCapturer.needsAccessibility))
        client.heldFrames(.noAccess, since: 1.0)

        let localizedLabel = CompanionNotice.fit(CompanionNotice.screenHold(SecureFieldMask.Hold.noAccess.rawValue).short)
        #expect(state.answerIsProblem && state.problemPane == .privacy)
        #expect(state.overlay.model.state == .error)
        #expect(state.overlay.model.labelText == localizedLabel)

        // A frame without `noteScreenFrame()` (not a real captured frame) must not clear the error pill.
        deliverFrame(client)
        #expect(state.answerIsProblem)
        #expect(state.overlay.model.state == .error)

        // Once Accessibility is granted and a real frame arrives, both the card and red overlay pill clear.
        client.heldFrames(nil, since: 0)
        client.noteScreenFrame()
        deliverFrame(client)
        #expect(!state.answerIsProblem && state.answer == nil && state.problemPane == nil)
        #expect(state.overlay.model.state == .idle)

        // 2) Legacy English overlayText also clears cleanly when a real frame arrives.
        client.events.error(ErrorEvent(code: "accessibility", message: ScreenCapturer.needsAccessibility))
        state.overlay.model.showError(SecureFieldMask.Hold.noAccess.overlayText)
        #expect(state.overlay.model.state == .error)
        client.noteScreenFrame()
        deliverFrame(client)
        #expect(!state.answerIsProblem)
        #expect(state.overlay.model.state == .idle)

        // 3) Linked-display / direct heldFrames(.noAccess) without `events.error` still clears red pill on frame recovery.
        client.heldFrames(.noAccess, since: 2.0)
        #expect(state.overlay.model.state == .error)
        client.heldFrames(nil, since: 0)
        client.noteScreenFrame()
        deliverFrame(client)
        #expect(state.overlay.model.state == .idle)

        // 4) An unrelated overlay error is NOT cleared by screen frames.
        state.overlay.model.showError("Blocked for safety")
        client.noteScreenFrame()
        deliverFrame(client)
        #expect(state.overlay.model.state == .error)
        #expect(state.overlay.model.labelText == CompanionNotice.fit("Blocked for safety"))

        // 5) When a confirmation card is active, screen frames must not clear the overlay.
        state.overlay.model.showError(localizedLabel)
        state.overlay.model.confirm = BuddyModel.Confirm(id: "c1", summary: "Check action", total: 10, start: 0)
        client.noteScreenFrame()
        deliverFrame(client)
        #expect(state.overlay.model.confirm != nil)
        #expect(state.overlay.model.state == .error)
        state.overlay.model.answerConfirm(false)
    }

    @Test @MainActor func nonNoAccessScreenHoldOverlayClearsOnHoldClearAndKeepsUnrelatedErrors() {
        let suite = "Wave4AppHardeningTests.screen-hold.\(UUID().uuidString)"
        let store = UserDefaults(suiteName: suite)!
        defer { store.removePersistentDomain(forName: suite) }

        let state = AppState(store: store, mic: Wave4StubMic(), edition: .openSource)
        state.readPermissions = { .init(screenRecording: true, accessibility: true, microphone: .allowed) }
        state.recordReadiness = { _ in }
        state.startAudioWatch = { _ in { } }

        let client = ClientSession(config: SessionConfig(), overlay: state.overlay)
        defer { client.close() }
        state.session = client
        state.wire(client)

        // 1) Every non-.noAccess screen hold clears immediately when heldFrames(nil, since: 0) arrives.
        let nonAccessHolds: [SecureFieldMask.Hold] = [
            .webPageHidden, .focusedUnknown, .webFieldUnknown, .webPageTooLarge, .windowScanPending, .noBounds,
        ]
        for hold in nonAccessHolds {
            state.live = false
            client.heldFrames(hold, since: 1.0)
            #expect(state.overlay.model.state == .error, "\(hold) should show error state")
            #expect(state.overlay.model.labelText == CompanionNotice.fit(CompanionNotice.screenHold(hold.rawValue).short))

            client.heldFrames(nil, since: 0)
            #expect(state.overlay.model.state == .idle, "\(hold) should clear to .idle when not live")
        }

        // 2) When Live is active, clearing a non-.noAccess screen hold restores .listening.
        state.live = true
        client.heldFrames(.webPageHidden, since: 2.0)
        #expect(state.overlay.model.state == .error)
        client.heldFrames(nil, since: 0)
        #expect(state.overlay.model.state == .listening)

        // 3) Frame recovery in AppState also clears raw overlayText of non-.noAccess holds.
        state.live = false
        state.overlay.model.showError(SecureFieldMask.Hold.webPageHidden.overlayText)
        #expect(state.overlay.model.state == .error)
        client.noteScreenFrame()
        deliverFrame(client)
        #expect(state.overlay.model.state == .idle)

        // 4) Unrelated error notices are NOT cleared by heldFrames(nil, since: 0) or frames.
        state.overlay.model.showError("Blocked for safety")
        client.heldFrames(nil, since: 0)
        #expect(state.overlay.model.state == .error)
        #expect(state.overlay.model.labelText == CompanionNotice.fit("Blocked for safety"))

        // 5) Active confirmation cards are NOT cleared by heldFrames(nil, since: 0).
        state.overlay.model.showError(CompanionNotice.screenHold(SecureFieldMask.Hold.focusedUnknown.rawValue).short)
        state.overlay.model.confirm = BuddyModel.Confirm(id: "c2", summary: "Confirm action", total: 10, start: 0)
        client.heldFrames(nil, since: 0)
        #expect(state.overlay.model.confirm != nil)
        #expect(state.overlay.model.state == .error)
        state.overlay.model.answerConfirm(false)
    }
}
