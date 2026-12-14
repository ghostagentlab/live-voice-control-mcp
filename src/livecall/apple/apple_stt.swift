// Streaming speech-to-text helper for the voice call test: Apple's on-device recognizer (SpeechAnalyzer,
// macOS 26+). The server pipes the mic audio in while the user talks, so their words are written as they speak.
//
// stdin, framed: 1 byte kind + 4 bytes little-endian length + payload
//   "A"  audio: 16 kHz mono Int16 little-endian PCM
//   "B"  the user started talking: a fresh recognizer for this utterance
//   "F"  they stopped: finish this utterance's recognizer and reply with its words (later audio waits for "B")
// stdout, one JSON object per line:
//   {"ready": true, ...}                                once, when the model is loaded
//   {"flush": n, "text": "...", "ms": x, "caught_up": b} one per "F", in order
//   {"error": "..."}
//
// Why a fresh recognizer per utterance: tested 23 Oct on macOS 27 — in one long session, finalize(through: end
// of input) never returns, and after the first finalised stretch every later final came back garbled (",...
// going to sleep") while the live words were right; live words alone hold back the last ~second. A session's
// first and only final pass is right, so each utterance gets its own session, finished when they stop.
//
// Arguments: [locale, default en-GB] [comma-separated words to expect — names and jargon, e.g. the dashboard's
// STT_VOCAB; given to Apple as contextual strings]
//
// Build: swiftc -O -swift-version 5 -parse-as-library apple_stt.swift -o apple_stt
import AVFoundation
import CoreMedia
import Foundation
import Speech

func emit(_ obj: [String: Any]) {
    guard var d = try? JSONSerialization.data(withJSONObject: obj) else { return }
    d.append(10)
    FileHandle.standardOutput.write(d)
}

func step(_ s: String) {                            // progress, on stderr
    FileHandle.standardError.write(("apple_stt: " + s + "\n").data(using: .utf8)!)
}

let debug = ProcessInfo.processInfo.environment["DEBUG"] != nil
// APPLE_MODULE=dictation → Apple's dictation recognizer (the one that honours the word list); default: SpeechTranscriber
let useDictation = ProcessInfo.processInfo.environment["APPLE_MODULE"] == "dictation"

/// One utterance's words as the recognizer reports them.
final class Words: @unchecked Sendable {
    private let lock = NSLock()
    private var finals: [String] = []
    private var pending = ""                         // the words it's still deciding on
    private var heardTo = 0.0                        // audio time the recognizer has reached

    func add(_ r: any SpeechModuleResult, text: AttributedString, range: CMTimeRange) {
        let s = String(text.characters)
        if debug {
            step(String(format: "%@ %.2f–%.2f: %@", r.isFinal ? "FINAL" : "live ", range.start.seconds,
                        range.end.seconds, s))
        }
        lock.lock(); defer { lock.unlock() }
        if r.isFinal {
            finals.append(s)
            pending = ""
        } else {
            pending = s
        }
        heardTo = max(heardTo, range.end.seconds)
    }
    var through: Double { lock.lock(); defer { lock.unlock() }; return heardTo }
    var text: String {
        lock.lock(); defer { lock.unlock() }
        return (finals + [pending]).joined(separator: " ").split(separator: " ").joined(separator: " ")
    }
}

final class Session: @unchecked Sendable {
    let analyzer: SpeechAnalyzer
    let feed: AsyncStream<AnalyzerInput>.Continuation
    let words = Words()
    var fed: Int64 = 0                               // samples sent to this session
    private var reader: Task<Void, Never>?

    private init(analyzer: SpeechAnalyzer, feed: AsyncStream<AnalyzerInput>.Continuation) {
        self.analyzer = analyzer
        self.feed = feed
    }

    static func make(locale: Locale, format: AVAudioFormat, words: [String]) async throws -> Session {
        // The word list only works with Apple's dictation recognizer: SpeechTranscriber ignores contextual
        // strings (Apple dev forums 811083 / 801877; seen here 23 Oct — no change with the list)
        let module: any SpeechModule
        let dictation = useDictation ? DictationTranscriber(locale: locale, contentHints: [.shortForm],
                                                             transcriptionOptions: [.punctuation],
                                                             reportingOptions: [.volatileResults],
                                                             attributeOptions: [.audioTimeRange]) : nil
        let speech = useDictation ? nil : SpeechTranscriber(locale: locale, transcriptionOptions: [],
                                                            reportingOptions: [.volatileResults, .fastResults],
                                                            attributeOptions: [.audioTimeRange])
        module = dictation ?? speech!
        let analyzer = SpeechAnalyzer(modules: [module],
                                      options: .init(priority: .userInitiated, modelRetention: .processLifetime))
        if !words.isEmpty {                              // names and jargon to expect (the user's word list)
            let context = AnalysisContext()
            context.contextualStrings[.general] = words
            try await analyzer.setContext(context)
        }
        try await analyzer.prepareToAnalyze(in: format)
        let (inputs, feed) = AsyncStream.makeStream(of: AnalyzerInput.self)
        try await analyzer.start(inputSequence: inputs)
        let s = Session(analyzer: analyzer, feed: feed)
        let w = s.words
        s.reader = Task {
            do {
                if let d = dictation {
                    for try await r in d.results { w.add(r, text: r.text, range: r.range) }
                } else if let t = speech {
                    for try await r in t.results { w.add(r, text: r.text, range: r.range) }
                }
            } catch {}
        }
        return s
    }

    /// He stopped: finish this session, so the recognizer decides its last words too (its one final pass
    /// is right; it's the second one in a session that came back garbled).
    func finish() async {
        feed.finish()
        let a = analyzer, r = reader
        await withTaskGroup(of: Void.self) { g in
            g.addTask { try? await a.finalizeAndFinishThroughEndOfInput(); _ = await r?.value }
            g.addTask { try? await Task.sleep(nanoseconds: 800_000_000) }   // never hang the call on it
            _ = await g.next()
            g.cancelAll()
        }
    }

    func close() {
        feed.finish()
        reader?.cancel()
        let a = analyzer
        Task { await a.cancelAndFinishNow() }
    }
}

enum Command { case audio(Data), begin, flush }

@main
struct AppleSTT {
    static func main() async {
        do { try await run() } catch { emit(["error": "\(error)"]); exit(1) }
    }

    static func run() async throws {
        guard SpeechTranscriber.isAvailable else { emit(["error": "SpeechTranscriber is not available"]); exit(1) }
        let want = Locale(identifier: CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "en-GB")
        let vocab = CommandLine.arguments.count > 2         // "Kokoro, Tailscale, …" (the word list)
            ? CommandLine.arguments[2].split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces.union(.punctuationCharacters)) }.filter { !$0.isEmpty }
            : []
        let found = useDictation ? await DictationTranscriber.supportedLocale(equivalentTo: want)
                                 : await SpeechTranscriber.supportedLocale(equivalentTo: want)
        guard let locale = found else {
            emit(["error": "locale not supported: \(want.identifier)"]); exit(1)
        }
        let probe: any SpeechModule = useDictation
            ? DictationTranscriber(locale: locale, preset: .progressiveShortDictation)
            : SpeechTranscriber(locale: locale, preset: .progressiveTranscription)
        let status = await AssetInventory.status(forModules: [probe])
        if status != .installed, let req = try await AssetInventory.assetInstallationRequest(supporting: [probe]) {
            step("downloading the language model…")
            try await req.downloadAndInstall()             // the language model, once per Mac
        }
        guard let fmt = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [probe]),
              fmt.sampleRate == 16000, fmt.channelCount == 1 else {
            emit(["error": "unexpected audio format"]); exit(1)
        }
        // a fresh session is always prepared in the background, so "B" never waits for one
        var next = Task { try await Session.make(locale: locale, format: fmt, words: vocab) }
        _ = try await next.value

        // stdin is read on its own thread (blocking reads); commands are handled in order below
        let (commands, push) = AsyncStream.makeStream(of: Command.self)
        Thread.detachNewThread {
            let input = FileHandle.standardInput
            while true {
                let head = input.readData(ofLength: 5)
                if head.count < 5 { break }
                let n = Int(head[1]) | Int(head[2]) << 8 | Int(head[3]) << 16 | Int(head[4]) << 24
                let body = n > 0 ? input.readData(ofLength: n) : Data()
                switch head[0] {
                case UInt8(ascii: "A"): push.yield(.audio(body))
                case UInt8(ascii: "B"): push.yield(.begin)
                case UInt8(ascii: "F"): push.yield(.flush)
                default: break
                }
            }
            push.finish()
        }
        emit(["ready": true, "locale": locale.identifier, "format": "\(fmt)", "assets": "\(status)",
              "words": vocab.count])

        var session: Session?
        var flushes = 0
        for await cmd in commands {
            switch cmd {
            case .begin:
                let t0 = Date()
                session?.close()
                session = try await next.value
                next = Task { try await Session.make(locale: locale, format: fmt, words: vocab) }
                if debug { step("begin: session ready in \(Int(Date().timeIntervalSince(t0) * 1000)) ms") }
            case .audio(let data):
                guard let s = session else { continue }     // nothing before the first "B"
                let n = data.count / 2
                guard n > 0, let buf = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: AVAudioFrameCount(n)) else { continue }
                buf.frameLength = AVAudioFrameCount(n)
                data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                    let src = raw.bindMemory(to: Int16.self)
                    if let dst = buf.int16ChannelData?[0] {
                        for i in 0..<n { dst[i] = Int16(littleEndian: src[i]) }
                    } else if let dst = buf.floatChannelData?[0] {
                        for i in 0..<n { dst[i] = Float(Int16(littleEndian: src[i])) / 32768 }
                    }
                }
                s.feed.yield(AnalyzerInput(buffer: buf))
                s.fed += Int64(n)
            case .flush:
                flushes += 1
                let t0 = Date()
                guard let s = session else {
                    emit(["flush": flushes, "text": "", "ms": 0, "caught_up": true]); continue
                }
                // live words alone lag: the recognizer holds back the last ~second until more audio comes, so
                // finish the session (one final pass); audio after this waits for the next "B"
                let end = Double(s.fed) / 16000
                await s.finish()
                session = nil
                emit(["flush": flushes, "text": s.words.text, "caught_up": s.words.through >= end - 0.1,
                      "ms": (Date().timeIntervalSince(t0) * 10000).rounded() / 10])
            }
        }
        session?.close()
    }
}
