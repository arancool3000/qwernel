// ear: realtime on-device ear for Rivet Live.
// Mic (with Apple voice processing = echo cancellation, so it doesn't hear Rivet's own voice)
// -> streaming on-device speech recognition (partial + final text)
// -> per-20ms prosody (loudness dB, pitch Hz).
// Prints one JSON object per line on stdout.
import AVFoundation
import Speech
import Foundation

setvbuf(stdout, nil, _IOLBF, 0)
func emit(_ d: [String: Any]) {
    if let j = try? JSONSerialization.data(withJSONObject: d), let s = String(data: j, encoding: .utf8) { print(s) }
}

let locale = Locale(identifier: CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "en-GB")
guard let rec = SFSpeechRecognizer(locale: locale), rec.supportsOnDeviceRecognition else {
    emit(["error": "on-device speech recognition not available for this language"]); exit(1)
}

let sem = DispatchSemaphore(value: 0)
SFSpeechRecognizer.requestAuthorization { st in
    if st != .authorized { emit(["error": "speech recognition permission denied"]); exit(1) }
    sem.signal()
}
sem.wait()

let engine = AVAudioEngine()
let input = engine.inputNode
if ProcessInfo.processInfo.environment["NOAEC"] == nil && !CommandLine.arguments.contains("noaec") { try? input.setVoiceProcessingEnabled(true) }          // echo cancellation
let fmt = input.outputFormat(forBus: 0)
let sr = fmt.sampleRate

var request: SFSpeechAudioBufferRecognitionRequest!
var task: SFSpeechRecognitionTask?
var lastText = ""

func startTask() {
    request = SFSpeechAudioBufferRecognitionRequest()
    request.requiresOnDeviceRecognition = true
    request.shouldReportPartialResults = true
    request.addsPunctuation = true
    task = rec.recognitionTask(with: request) { res, err in
        if let r = res {
            let t = r.bestTranscription.formattedString
            if t != lastText { lastText = t; emit(["partial": t]) }
            if r.isFinal {
                let segs = r.bestTranscription.segments.map { ["w": $0.substring, "t": $0.timestamp, "d": $0.duration] as [String: Any] }
                emit(["final": t, "words": segs])
                lastText = ""
                startTask()
            }
        } else if let e = err {
            emit(["recog_error": e.localizedDescription])
            lastText = ""
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { startTask() }
        }
    }
}
startTask()

// prosody: RMS dB + autocorrelation pitch on ~20 ms frames
func pitch(_ x: UnsafePointer<Float>, _ n: Int) -> Double {
    // normalised autocorrelation (each lag compared with its own overlap energy)
    let minLag = Int(sr / 400), maxLag = min(Int(sr / 70), n / 2)
    if maxLag <= minLag { return 0 }
    var best = 0.0, bestLag = 0
    for lag in minLag...maxLag {
        var c = 0.0, e1 = 0.0, e2 = 0.0
        var i = 0
        while i < n - lag { let a = Double(x[i]), b = Double(x[i + lag]); c += a * b; e1 += a * a; e2 += b * b; i += 2 }
        let r = c / max(sqrt(e1 * e2), 1e-9)
        if r > best { best = r; bestLag = lag }
    }
    return best > 0.3 ? sr / Double(bestLag) : 0
}

input.installTap(onBus: 0, bufferSize: AVAudioFrameCount(sr * 0.02), format: fmt) { buf, _ in
    request.append(buf)
    guard let ch = buf.floatChannelData?[0] else { return }
    let n = Int(buf.frameLength)
    var s = 0.0
    for i in 0..<n { s += Double(ch[i] * ch[i]) }
    let db = 10 * log10(max(s / Double(max(n, 1)), 1e-10))
    emit(["db": (db * 10).rounded() / 10, "hz": (pitch(ch, n) * 10).rounded() / 10])
}

do { try engine.start() } catch { emit(["error": "mic: \(error.localizedDescription)"]); exit(1) }
emit(["ready": true, "rate": sr])

// stdin commands: "reset" restarts recognition (after Rivet finishes speaking)
DispatchQueue.global().async {
    while let line = readLine() {
        if line == "reset" { task?.finish() }
        if line == "quit" { exit(0) }
    }
}
RunLoop.main.run()
