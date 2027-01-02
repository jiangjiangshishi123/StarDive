import AVFoundation
import Foundation
import Testing
@testable import FreefallClient

@Suite struct AudioHighPassFilterTests {
    private static func sineWave(freqHz: Double, sampleRate: Double = 24_000.0, count: Int, amplitude: Float = 0.5) -> [Float] {
        (0..<count).map { i in
            amplitude * Float(sin(2.0 * Double.pi * freqHz * Double(i) / sampleRate))
        }
    }

    private static func rms(_ samples: ArraySlice<Float>) -> Double {
        guard !samples.isEmpty else { return 0 }
        var sum = 0.0
        for s in samples {
            let d = Double(s)
            sum += d * d
        }
        return (sum / Double(samples.count)).squareRoot()
    }

    @Test func coefficientsMatchWindowsButterworth100HzAt24kHz() {
        let hp = HighPassFilter100Hz(sampleRate: 24_000.0, cutoffHz: 100.0)
        // Exact analytical 2nd-order Butterworth HPF @ fs=24000, fc=100, Q=1/sqrt(2)
        // matching clients/windows/src/audio.rs `HighPassFilter::new(24_000, 100.0)`.
        let w0 = 2.0 * Double.pi * 100.0 / 24_000.0
        let cosW0 = cos(w0)
        let sinW0 = sin(w0)
        let alpha = sinW0 / (2.0 * 0.5.squareRoot())
        let a0 = 1.0 + alpha
        #expect(abs(hp.b0 - Float(((1.0 + cosW0) * 0.5) / a0)) < 1e-6)
        #expect(abs(hp.b1 - Float((-(1.0 + cosW0)) / a0)) < 1e-6)
        #expect(abs(hp.b2 - Float(((1.0 + cosW0) * 0.5) / a0)) < 1e-6)
        #expect(abs(hp.a1 - Float((-2.0 * cosW0) / a0)) < 1e-6)
        #expect(abs(hp.a2 - Float((1.0 - alpha) / a0)) < 1e-6)
    }

    @Test func stronglyAttenuatesDCAnd50HzLowFrequencyRumble() {
        // 1. DC offset rejection: steady-state tail must collapse near zero (> 40 dB attenuation).
        var hp = HighPassFilter100Hz()
        var dc = [Float](repeating: 0.6, count: 4_800) // 200 ms @ 24 kHz
        hp.processInPlace(&dc)
        let dcTailPeak = dc[3_600...].map { abs($0) }.max() ?? 1.0
        #expect(dcTailPeak < 0.005)

        // 2. 50 Hz mains / fan / desk hum: analytical 2nd-order Butterworth gain = 1/sqrt(1 + 2^4) ~= 0.2425 (-12.3 dB).
        hp.reset()
        let raw50 = Self.sineWave(freqHz: 50.0, count: 9_600, amplitude: 0.5)
        var filtered50 = raw50
        hp.processInPlace(&filtered50)
        let inRms50 = Self.rms(raw50[4_800...])
        let outRms50 = Self.rms(filtered50[4_800...])
        let gain50 = outRms50 / inRms50
        #expect(gain50 < 0.27)
        #expect(gain50 > 0.21)

        // 3. 100 Hz cutoff: analytical gain = 1/sqrt(2) ~= 0.7071 (-3.0 dB).
        hp.reset()
        let raw100 = Self.sineWave(freqHz: 100.0, count: 9_600, amplitude: 0.5)
        var filtered100 = raw100
        hp.processInPlace(&filtered100)
        let gain100 = Self.rms(filtered100[4_800...]) / Self.rms(raw100[4_800...])
        #expect(gain100 > 0.68 && gain100 < 0.74)
    }

    @Test(arguments: [300.0, 500.0, 1_000.0, 2_000.0, 3_000.0])
    func preservesFlatSpeechPassband300HzTo3kHz(freqHz: Double) {
        var hp = HighPassFilter100Hz()
        let raw = Self.sineWave(freqHz: freqHz, count: 9_600, amplitude: 0.5)
        var filtered = raw
        hp.processInPlace(&filtered)
        let gain = Self.rms(filtered[4_800...]) / Self.rms(raw[4_800...])
        // Passband 300 Hz..3 kHz stays flat within ~0.1 dB (gain in 0.985..1.005).
        #expect(gain > 0.985 && gain < 1.005)
    }

    @Test func chunkedInt16ProcessingMatchesContiguousAndResetRestoresInitialState() {
        let total = 4_800
        let input: [Int16] = (0..<total).map { i in
            let low = 0.3 * sin(2.0 * Double.pi * 40.0 * Double(i) / 24_000.0)
            let voice = 0.4 * sin(2.0 * Double.pi * 1_000.0 * Double(i) / 24_000.0)
            return Int16(clamping: Int(((low + voice) * 32_768.0).rounded()))
        }

        var contiguousFilter = HighPassFilter100Hz()
        var contiguousOut = input
        contiguousFilter.processInPlace(&contiguousOut)

        var chunkedFilter = HighPassFilter100Hz()
        var chunkedOut: [Int16] = []
        chunkedOut.reserveCapacity(total)
        for start in stride(from: 0, to: total, by: 480) {
            var block = Array(input[start..<min(start + 480, total)])
            chunkedFilter.processInPlace(&block)
            chunkedOut.append(contentsOf: block)
        }
        #expect(chunkedOut == contiguousOut)

        // Reset restores exact zero-state output.
        chunkedFilter.reset()
        var afterReset = input
        chunkedFilter.processInPlace(&afterReset)
        #expect(afterReset == contiguousOut)
    }

    @Test func sanitizesNonFiniteSamplesWithoutPoisoningFilterState() {
        var hp = HighPassFilter100Hz()
        var buf: [Float] = [0.2, .nan, .infinity, -.infinity, 0.3, -0.3]
        hp.processInPlace(&buf)
        #expect(buf.allSatisfy { $0.isFinite })
    }

    @Test func micStreamerApplies100HzHighPassBeforeChunkOutput() throws {
        let fmt = try #require(AVAudioFormat(standardFormatWithSampleRate: 24_000, channels: 1))
        func makeBuf(freqHz: Double, amp: Float) throws -> AVAudioPCMBuffer {
            let count = 9_600 // 400 ms
            let b = try #require(AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: AVAudioFrameCount(count)))
            b.frameLength = AVAudioFrameCount(count)
            let ch = try #require(b.floatChannelData)[0]
            for i in 0..<count {
                ch[i] = amp * Float(sin(2.0 * Double.pi * freqHz * Double(i) / 24_000.0))
            }
            return b
        }
        func decodeSamples(_ chunks: [Data]) -> [Int16] {
            let all = chunks.reduce(Data(), +)
            return all.withUnsafeBytes { raw in
                stride(from: 0, to: raw.count, by: 2).map {
                    Int16(littleEndian: raw.loadUnaligned(fromByteOffset: $0, as: Int16.self))
                }
            }
        }

        // 50 Hz rumble attenuated by MicStreamer's built-in 100 Hz HPF.
        let micLow = MicStreamer()
        var lowChunks: [Data] = []
        micLow.onChunk = { lowChunks.append($0) }
        micLow.handle(try makeBuf(freqHz: 50.0, amp: 0.5))
        let lowSamples = decodeSamples(lowChunks)
        try #require(lowSamples.count >= 7_200)
        let lowTailRms = AudioLevel.rms(Array(lowSamples.suffix(4_800)))
        // Unfiltered 0.5 sine RMS ~= 0.3536; after 100 Hz HPF at 50 Hz ~= 0.085.
        #expect(lowTailRms < 0.10)

        // 1 kHz voice preserved flat by MicStreamer's built-in 100 Hz HPF.
        let micVoice = MicStreamer()
        var voiceChunks: [Data] = []
        micVoice.onChunk = { voiceChunks.append($0) }
        micVoice.handle(try makeBuf(freqHz: 1_000.0, amp: 0.5))
        let voiceSamples = decodeSamples(voiceChunks)
        try #require(voiceSamples.count >= 7_200)
        let voiceTailRms = AudioLevel.rms(Array(voiceSamples.suffix(4_800)))
        #expect(voiceTailRms > 0.33 && voiceTailRms < 0.37)
    }
}
