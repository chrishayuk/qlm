import Foundation
import CryptoKit

enum PreviewLimits {
    static let responseTimeout: TimeInterval = 15
    // Reading a checkpoint can take much longer than answering from it.
    static let loadTimeout: TimeInterval = 180
    static let responseMiB = 16
    static let responseBytes = responseMiB * 1024 * 1024
    static let promptBytes = 4096
    static let occurrenceStep = "occurrence_read"
}

// This client never chooses a token. A worker is bound to one verified bundle.
struct Pins: Decodable {
    let checkpoint, engine, manifest, binary, api: String
    let limit: Int
    static func resources(_ cli: URL) -> URL {
        cli.deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("Resources")
    }
    static func read(_ cli: URL) throws -> Pins {
        let data = try Data(contentsOf: resources(cli).appendingPathComponent("worker.json"))
        let pins = try JSONDecoder().decode(Pins.self, from: data)
        func digest(_ url: URL) throws -> String {
            let bytes = try Data(contentsOf: url, options: .mappedIfSafe)
            return SHA256.hash(data: bytes).map { String(format:"%02x", $0) }.joined()
        }
        guard pins.api == "qlm/1", pins.limit > 0,
              try digest(cli) == pins.binary,
              try digest(resources(cli).appendingPathComponent("model/manifest.json")) == pins.manifest
        else { throw RPCError(message:"This worker or checkpoint differs from its build record.") }
        return pins
    }
}

struct WorkerInfo: Decodable {
    struct Capabilities: Decodable {
        let occurrence_links, generation, position_evidence: Bool
    }
    let checkpoint_id, engine_revision, api: String
    let max_tokens: Int
    let capabilities: Capabilities
}

private struct Reply<T: Decodable>: Decodable {
    let id: Int
    let jsonrpc: String
    let error: RPCError?
    let result: T?
}

// A request blocks the actor, so stopping one has to reach the process from outside it.
// The first reason to end a request wins and is what the caller is told.
private final class Flight: @unchecked Sendable {
    enum Ending { case interrupted, timedOut }
    private let lock = NSLock()
    private var process: Process?
    private var ending: Ending?

    func begin(_ task: Process) {
        lock.withLock { process = task; ending = nil }
    }
    func end(_ reason: Ending) {
        lock.withLock {
            guard let process, ending == nil else { return }
            ending = reason
            if process.isRunning { process.terminate() }
        }
    }
    func finish() -> Ending? {
        lock.withLock { process = nil; return ending }
    }
}

// The actor serialises reads from the pipe. The timeout ends the worker,
// so a late response cannot be mistaken for the next request.
actor Worker {
    private let flight = Flight()
    private let cli: URL
    let local: LocalCheckpoint?
    private let timeout, loadTimeout: TimeInterval
    private var process: Process?
    private var input: FileHandle?
    private var output: FileHandle?
    private var serial = 0
    private var loaded: WorkerInfo?
    private var complaints: FileHandle?

    init(_ executable: URL, local: LocalCheckpoint? = nil, timeout: TimeInterval = PreviewLimits.responseTimeout,
         loadTimeout: TimeInterval = PreviewLimits.loadTimeout) {
        cli = executable
        self.timeout = timeout
        self.loadTimeout = loadTimeout
        self.local = local
    }
    deinit { if let p = process, p.isRunning { p.terminate() } }
    // Ends a request in flight. An idle worker stays loaded.
    nonisolated func interrupt() { flight.end(.interrupted) }

    // Cancelling the surrounding task ends the request instead of waiting for its reply.
    // Use one request at a time per worker. Cancelling a queued one also ends the one in flight.
    nonisolated func cancellable<T: Sendable>(_ body: () async throws -> T) async throws -> T {
        try await withTaskCancellationHandler(operation:body,onCancel:{ interrupt() })
    }

    func stop() {
        if let p = process, p.isRunning { p.terminate() }
        input = nil
        output = nil
        try? complaints?.close()
        complaints = nil
        loaded = nil
        process = nil
    }

    func start() throws -> WorkerInfo {
        if let info = loaded, process?.isRunning == true { return info }
        stop()
        let pins = try Pins.read(cli)
        try local?.verify()
        let task = Process(), reader = Pipe(), writer = Pipe()
        task.executableURL = cli
        task.arguments = ["rpc", local?.directory.path ?? Pins.resources(cli).appendingPathComponent("model").path,
                          "--max-tokens", String(local?.budget ?? pins.limit)]
        task.standardInput = writer
        task.standardOutput = reader
        // The engine explains a refusal on its error output. A file cannot block it as a full pipe would.
        let notes = FileManager.default.temporaryDirectory.appendingPathComponent("qlm-worker-" + UUID().uuidString)
        try Data().write(to:notes)
        defer { try? FileManager.default.removeItem(at:notes) }
        let sink = try FileHandle(forWritingTo:notes)
        complaints = try FileHandle(forReadingFrom:notes)
        task.standardError = sink
        try task.run()
        try? sink.close()
        process = task
        input = writer.fileHandleForWriting
        // Writing to a worker that has exited must throw here, not end the app.
        _ = fcntl(writer.fileHandleForWriting.fileDescriptor,F_SETNOSIGPIPE,1)
        output = reader.fileHandleForReading
        let info: WorkerInfo = try request("model.info", [:])
        guard info.api == pins.api, info.engine_revision == pins.engine,
              info.checkpoint_id == (local?.id ?? pins.checkpoint), info.max_tokens == (local?.budget ?? pins.limit),
              info.capabilities.generation, local != nil || info.capabilities.occurrence_links,
              info.capabilities.position_evidence else {
            stop()
            throw RPCError(message:"Worker identity or required capabilities do not match.")
        }
        loaded = info
        return info
    }

    func request<T: Decodable>(_ method: String, _ params: [String:Any]) throws -> T {
        let data = try exchange(method,params)
        do {
            guard let result = try JSONDecoder().decode(Reply<T>.self,from:data).result else {
                throw RPCError(message:"Missing engine result.")
            }
            return result
        } catch { stop(); throw error }
    }

    // The engine's own reason is always quoted. These words are how it names a form it does not know.
    static func refusal(_ said: String, engine: String) -> String {
        let reason = said.trimmingCharacters(in:.whitespacesAndNewlines)
        let form = ["admitted","unknown field","unsupported"].contains { reason.contains($0) }
        let plain = form ?
            "This app's engine (\(engine.prefix(8))) does not accept this checkpoint's format. It probably needs a different engine version, so open it in the app built for it." :
            "The engine could not open this checkpoint."
        return plain + " The engine said: " + reason
    }

    private struct Header: Decodable {
        let id: Int
        let jsonrpc: String
        let error: RPCError?
    }

    func exchange(_ method: String, _ params: [String:Any]) throws -> Data {
        guard let p = process, let input, let output else { throw CancellationError() }
        try Task.checkCancellation()
        // The first reply arrives only after the checkpoint has been read.
        let allowed = loaded == nil ? loadTimeout : timeout
        serial += 1
        let frame: [String:Any] = ["jsonrpc":"2.0","id":serial,"method":method,"params":params]
        let bytes = try JSONSerialization.data(withJSONObject:frame) + Data([10])
        flight.begin(p)
        let watchdog = DispatchWorkItem { [flight] in flight.end(.timedOut) }
        DispatchQueue.global().asyncAfter(deadline:.now()+allowed,execute:watchdog)
        defer { watchdog.cancel() }
        do {
            try input.write(contentsOf:bytes)
            var data = Data()
            while data.last != 10 {
                let chunk = output.availableData
                if chunk.isEmpty, loaded == nil, let said = (try? complaints?.read(upToCount:2000)) ?? nil, !said.isEmpty {
                    throw RPCError(message:Self.refusal(String(decoding:said,as:UTF8.self),engine:(try? Pins.read(cli).engine) ?? "unknown"))
                }
                guard !chunk.isEmpty, data.count + chunk.count <= PreviewLimits.responseBytes else {
                    throw RPCError(message:"Engine stopped or exceeded the \(PreviewLimits.responseMiB) MiB response limit.")
                }
                data.append(chunk)
            }
            let reply = try JSONDecoder().decode(Header.self,from:data)
            guard reply.jsonrpc == "2.0", reply.id == serial else {
                throw RPCError(message:"Unexpected engine response ID.")
            }
            if let error = reply.error { throw error }
            if flight.finish() == .interrupted { throw CancellationError() }
            return data
        } catch {
            let ending = flight.finish()
            stop()
            switch ending {
            case .interrupted: throw CancellationError()
            case .timedOut:
                throw RPCError(message:"The engine did not answer within \(Int(allowed)) s and was stopped.")
            case nil: throw error
            }
        }
    }

    func predict(_ text:String, removing:[Int]?) throws -> DEL4Read {
        guard text.utf8.count <= PreviewLimits.promptBytes else { throw RPCError(message:"Use at most \(PreviewLimits.promptBytes) bytes.") }
        _ = try start()
        var params:[String:Any] = ["prompt":text,"distribution":true,"max_tokens":1]
        let intact: DEL4Read.Row = try request("model.run",params)
        guard let pair = removing else { return try DEL4Read.display(intact, intact.distribution) }
        let rows = intact.distribution.evidence.tokens
        guard pair.count == 2, pair.allSatisfy({ rows.indices.contains($0) && rows[$0].count == 2 }) else {
            throw RPCError(message:"Invalid occurrence handle.")
        }
        let a = rows[pair[0]][0], b = rows[pair[1]][0]
        let matches = intact.distribution.links.filter { $0.count == 3 && $0[1] == a && $0[2] == b }
        guard matches.count == 1 else { throw RPCError(message:"Ambiguous or absent link.") }
        let change:[String:Any] = ["source":a,"old":b,"new":NSNull()]
        params["edits"] = [["distance":matches[0][0],"changes":[change]]]
        let edited: DEL4Read.Row = try request("model.run",params)
        guard edited.interventions?.count == 1, let d = edited.interventions?.first,
              !d.links.contains(matches[0]) else { throw RPCError(message:"Edit not applied.") }
        return try DEL4Read.display(edited,d)
    }
}

// Only the bundled executable runs. A local directory supplies data, never code.
struct LocalCheckpoint {
    private struct Manifest: Decodable {
        struct Vocabulary: Decodable { let file, sha256: String; let size: Int }
        let checkpoint_id: String
        let vocab: Vocabulary
    }
    let directory: URL
    let id: String
    let budget: Int
    let end: Int
    let unknown: Int?
    let words: [String]
    private let manifestHash: Data

    init(_ directory: URL, budget: Int) throws {
        guard (1...4096).contains(budget) else { throw RPCError(message:"Invalid context budget.") }
        let data = try Data(contentsOf:directory.appendingPathComponent("manifest.json"))
        let manifest = try JSONDecoder().decode(Manifest.self,from:data)
        let v = manifest.vocab
        guard v.file == "vocab.txt", v.size > 0 else { throw RPCError(message:"Unsupported vocabulary.") }
        let bytes = try Data(contentsOf:directory.appendingPathComponent(v.file))
        guard SHA256.hash(data:bytes).map({String(format:"%02x",$0)}).joined() == v.sha256,
              let text = String(data:bytes,encoding:.utf8) else { throw RPCError(message:"Vocabulary mismatch.") }
        var words = text.components(separatedBy:"\n")
        if words.last == "" { words.removeLast() }
        guard words.count == v.size else { throw RPCError(message:"Vocabulary size mismatch.") }
        self.directory = directory
        self.budget = budget
        id = manifest.checkpoint_id
        manifestHash = Data(SHA256.hash(data:data))
        end = words.count
        unknown = words.lastIndex(of:"<unk>")
        self.words = words
    }

    func verify() throws {
        guard try LocalCheckpoint(directory,budget:budget).manifestHash == manifestHash else {
            throw RPCError(message:"Checkpoint changed. Reopen the directory to start a new conversation.")
        }
    }
}

// The app supplies the random numbers. The engine draws every word with them.
struct Sampling: Equatable, Sendable {
    static let top = 40
    let temperature: Double
    let seed: Int
    // Numbers already used by earlier tokens of the same reply.
    var skip = 0

    var label: String { "Sampled · temperature \(temperature.formatted(.number.precision(.fractionLength(1)))) · top \(Self.top) · seed \(seed)" }

    // SplitMix64: a fixed seed always gives the same numbers, each at least 0 and below 1.
    func uniforms(_ count: Int) -> [Double] {
        var state = UInt64(bitPattern:Int64(seed))
        return Array((0..<(skip + count)).map { _ in
            state &+= 0x9E3779B97F4A7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
            z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
            return Double((z ^ (z >> 31)) >> 11) * 0x1p-53
        }.dropFirst(skip))
    }

    static func request(_ prompt: String, limit: Int, ends: Int, sampling: Sampling?) -> [String:Any] {
        var params: [String:Any] = ["prompt":prompt,"max_tokens":limit,"ends":ends,"distribution":true]
        if let sampling { params["sample"] = ["temperature":sampling.temperature,"top":top,"uniforms":sampling.uniforms(limit)] as [String:Any] }
        return params
    }

    // The engine must report the settings that were asked for.
    static func matches(_ reported: Any?, _ asked: Sampling?) -> Bool {
        guard let asked else { return reported is NSNull }
        guard let row = reported as? [String:Any] else { return false }
        return row["temperature"] as? Double == asked.temperature && row["top"] as? Int == top
    }
}

struct LocalTurn: Identifiable {
    let id = UUID()
    let input, prompt: String
    let limit: Int
    let ends: Int
    let sampling: Sampling?
    let text: String
    let promptIDs, ids: [Int]
    let unknownPositions: [Int]?
    let firstEnd: Bool
    let stopped: Bool
    let evidence: Data
    let distribution: Data
    let digest: Data
    let distributionDigest: Data
    struct Outcome { let id: Int; let label: String; let p: Double }
    let top: [Outcome]
    let chosen: Outcome?
    let reads: TurnReads
    let words: [String]
    let end: Int

    static func prompt(history: [LocalTurn], input: String) -> String {
        guard let last = history.last else { return input }
        return [last.prompt,last.text,input].filter { !$0.isEmpty }.joined(separator:"\n")
    }

    static func canonical(_ object: Any) throws -> Data {
        try JSONSerialization.data(withJSONObject:object,options:[.sortedKeys,.withoutEscapingSlashes])
    }

    // Rust writes each END as a line break. Name them, so an early or empty ending stays visible.
    var marked: String {
        let pieces = text.components(separatedBy:"\n")
        guard pieces.count - 1 == ids.filter({ $0 == end }).count else { return text }
        return pieces.joined(separator:"〈end〉\n").trimmingCharacters(in:.newlines)
    }
    // The first token closed the sentence that was typed, and one END was allowed.
    var closedInput: Bool { firstEnd && ids.count == 1 && ends == 1 }

    init(input: String, prompt: String, limit: Int, ends: Int, sampling: Sampling? = nil, model: LocalCheckpoint,
         answer: [String:Any]) throws {
        if let error = answer["error"] as? String { throw RPCError(message:error) }
        guard let ids = answer["ids"] as? [Int], ids.count <= limit,
              (limit == 0 || !ids.isEmpty),
              let text = answer["text"] as? String, let encoded = answer["prompt_ids"] as? [Int],
              let dist = answer["distribution"] as? [String:Any],
              let logs = dist["log_probs"] as? [Double], logs.indices.contains(model.end),
              ids.allSatisfy({ logs.indices.contains($0) }),
              let graph = dist["evidence"] as? [String:Any] else {
            throw RPCError(message:"Missing generation or graph evidence.")
        }
        self.input = input
        self.prompt = prompt
        self.limit = limit
        self.ends = ends
        self.sampling = sampling
        self.ids = ids
        self.text = text
        promptIDs = encoded
        // Occurrence readers can extend the vocabulary for this document.
        // Spelling IDs can follow END, so distribution length alone is insufficient.
        let vocabulary = dist["vocab"] as? [String]
        let end = vocabulary?.count ?? model.end
        guard logs.indices.contains(end) else { throw RPCError(message:"Missing END position.") }
        firstEnd = ids.first == end
        stopped = ids.last == end && ids.filter { $0 == end }.count == ends
        let unknownID = vocabulary == nil ? model.unknown : vocabulary?.lastIndex(of:"<unk>")
        unknownPositions = unknownID.map { unknown in encoded.indices.filter { encoded[$0] == unknown } }
        evidence = try Self.canonical(graph)
        distribution = try Self.canonical(logs)
        distributionDigest = Data(SHA256.hash(data:distribution))
        // Display only. The engine has already chosen its output.
        let names = vocabulary ?? model.words
        words = names
        self.end = end
        reads = try TurnReads(evidence:graph,links:dist["links"] as? [[Int]],identities:dist["identity_links"] as? [[String:Any]],words:names,end:end)
        func outcome(_ id: Int) -> Outcome {
            Outcome(id:id,label:id == end ? "〈end〉" : names.indices.contains(id) ? names[id] : "#\(id)",p:exp(logs[id]))
        }
        chosen = ids.first.map(outcome)
        top = logs.indices.sorted { (logs[$0],$1) > (logs[$1],$0) }.prefix(5).map(outcome)
        var payload = answer
        payload.removeValue(forKey:"settings")
        digest = Data(SHA256.hash(data:try Self.canonical(payload)))
    }
}

extension Worker {
    func generate(input: String, prompt: String, limit: Int, ends: Int = 1, sampling: Sampling? = nil) throws -> LocalTurn {
        guard let local, (0...64).contains(limit), (1...3).contains(ends), limit <= local.budget,
              !input.isEmpty, prompt.utf8.count <= PreviewLimits.promptBytes else {
            throw RPCError(message:"Check the token limit and the 4096-byte transcript limit.")
        }
        _ = try start()
        do {
            let data = try exchange("session.open",Sampling.request(prompt,limit:limit,ends:ends,sampling:sampling))
            guard let envelope = try JSONSerialization.jsonObject(with:data) as? [String:Any],
                  let result = envelope["result"] as? [String:Any], let session = result["session"] as? Int,
                  let answer = result["answer"] as? [String:Any],
                  let settings = answer["settings"] as? [String:Any],
                  settings["max_tokens"] as? Int == limit,
                  settings["ends"] as? Int == ends, settings["close"] as? Bool == false,
                  Sampling.matches(settings["sample"],sampling), settings["derivations"] as? Bool == false else { throw RPCError(message:"Unexpected session response.") }
            let turn = try LocalTurn(input:input,prompt:prompt,limit:limit,ends:ends,sampling:sampling,model:local,answer:answer)
            struct Replay: Decodable { let replay_equal: Bool }
            let replay: Replay = try request("session.replay",["session":session])
            guard replay.replay_equal else { throw RPCError(message:"Session replay differs.") }
            let closed = try exchange("session.close",["session":session])
            guard let reply = try JSONSerialization.jsonObject(with:closed) as? [String:Any],
                  reply["result"] is NSNull else { throw RPCError(message:"Session close failed.") }
            return turn
        } catch { stop(); throw error }
    }
}
