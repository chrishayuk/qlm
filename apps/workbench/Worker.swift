import Foundation
import CryptoKit

enum PreviewLimits {
    static let responseTimeout: TimeInterval = 15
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

// The actor serialises reads from the pipe. The timeout ends the worker,
// so a late response cannot be mistaken for the next request.
actor Worker {
    private let cli: URL
    private var process: Process?
    private var input: FileHandle?
    private var output: FileHandle?
    private var serial = 0
    private var loaded: WorkerInfo?

    init(_ executable: URL) { cli = executable }
    deinit { if let p = process, p.isRunning { p.terminate() } }
    func stop() {
        if let p = process, p.isRunning { p.terminate() }
        input = nil
        output = nil
        loaded = nil
        process = nil
    }

    func start() throws -> WorkerInfo {
        if let info = loaded, process?.isRunning == true { return info }
        stop()
        let pins = try Pins.read(cli)
        let task = Process(), reader = Pipe(), writer = Pipe()
        task.executableURL = cli
        task.arguments = ["rpc", Pins.resources(cli).appendingPathComponent("model").path,
                          "--max-tokens", String(pins.limit)]
        task.standardInput = writer
        task.standardOutput = reader
        try task.run()
        process = task
        input = writer.fileHandleForWriting
        output = reader.fileHandleForReading
        let info: WorkerInfo = try request("model.info", [:])
        guard info.api == pins.api, info.engine_revision == pins.engine,
              info.checkpoint_id == pins.checkpoint, info.max_tokens == pins.limit,
              info.capabilities.generation, info.capabilities.occurrence_links,
              info.capabilities.position_evidence else {
            stop()
            throw RPCError(message:"Worker identity or required capabilities do not match.")
        }
        loaded = info
        return info
    }

    func request<T: Decodable>(_ method: String, _ params: [String:Any]) throws -> T {
        guard let p = process, let input, let output else { throw CancellationError() }
        serial += 1
        let frame: [String:Any] = ["jsonrpc":"2.0","id":serial,"method":method,"params":params]
        let bytes = try JSONSerialization.data(withJSONObject:frame) + Data([10])
        let watchdog = DispatchWorkItem { if p.isRunning { p.terminate() } }
        DispatchQueue.global().asyncAfter(deadline:.now()+PreviewLimits.responseTimeout,execute:watchdog)
        defer { watchdog.cancel() }
        do {
            try input.write(contentsOf:bytes)
            var data = Data()
            while data.last != 10 {
                let chunk = output.availableData
                guard !chunk.isEmpty, data.count + chunk.count <= PreviewLimits.responseBytes else {
                    throw RPCError(message:"Engine stopped or exceeded the \(PreviewLimits.responseMiB) MiB response limit.")
                }
                data.append(chunk)
            }
            let reply = try JSONDecoder().decode(Reply<T>.self,from:data)
            guard reply.jsonrpc == "2.0", reply.id == serial else {
                throw RPCError(message:"Unexpected engine response ID.")
            }
            if let error = reply.error { throw error }
            guard let result = reply.result else { throw RPCError(message:"Missing engine result.") }
            return result
        } catch {
            stop()
            throw error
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
