import Foundation
import AppKit

// Chat reaches a model only through the engine's HTTP API. The app either starts its own
// engine (the bundled qlm serve) or uses one that is already running at an address the
// owner sets. Rust loads the checkpoint, generates and reports evidence. This client only
// sends text and shows what comes back.
enum EngineSource: String, CaseIterable, Identifiable {
    case own = "Start its own engine"
    case remote = "Connect to a running engine"
    var id: String { rawValue }
}

enum EngineSettings {
    static let source = "qlm.engine.source"
    static let address = "qlm.engine.address"
    static let port = "qlm.engine.port"
    // Folder of the checkpoint the app's own engine serves. Empty means the bundled one.
    static let checkpoint = "qlm.engine.checkpoint"
    static let defaultPort = 11435
    static let contextLimit = 1024
    static let replyTokens = 40
    static let probeTimeout: TimeInterval = 2
}

struct ServedModel: Equatable {
    let checkpoint, engine, name, address: String
    let contextLimit: Int
    let own: Bool
}

struct EngineInfo: Decodable {
    let checkpoint_id, engine_revision: String
    let api: String?
    let max_tokens: Int?
}

@MainActor final class EngineServer: ObservableObject {
    static let shared = EngineServer()
    enum State: Equatable { case stopped, starting(String), ready(ServedModel), failed(String) }
    @Published private(set) var state: State = .stopped
    // Word labels for the served checkpoint, when its folder is on this Mac.
    private(set) var words: [String]?
    private(set) var base: URL?
    private var process: Process?
    private var attempt = 0
    private let executable: URL
    private let defaults: UserDefaults

    init(executable: URL = DEL4Read.executable, defaults: UserDefaults = .standard) {
        self.executable = executable
        self.defaults = defaults
        NotificationCenter.default.addObserver(forName:NSApplication.willTerminateNotification,object:nil,queue:.main) { [weak self] _ in
            MainActor.assumeIsolated { self?.stop() }
        }
    }

    var source: EngineSource { EngineSource(rawValue:defaults.string(forKey:EngineSettings.source) ?? "") ?? .own }
    var port: Int {
        let value = defaults.integer(forKey:EngineSettings.port)
        return (1024...65535).contains(value) ? value : EngineSettings.defaultPort
    }
    var address: String { defaults.string(forKey:EngineSettings.address) ?? "http://127.0.0.1:\(EngineSettings.defaultPort)" }
    var checkpointFolder: String { defaults.string(forKey:EngineSettings.checkpoint) ?? "" }
    var bundled: URL { Pins.resources(executable).appendingPathComponent("model") }

    var model: ServedModel? { if case .ready(let m) = state { return m } else { return nil } }
    var summary: String {
        switch state {
        case .stopped: return "Engine stopped"
        case .starting(let note): return note
        case .ready(let m): return m.name + " · " + (m.own ? "own engine" : "running engine") + " · " + m.address
        case .failed(let message): return "Engine unavailable · " + message
        }
    }

    // The Models page calls this when the owner loads a checkpoint.
    func serve(_ folder: URL) {
        defaults.set(folder.path,forKey:EngineSettings.checkpoint)
        if source == .own { restart() }
    }
    func restart() { stop(); Task { await start() } }

    func stop() {
        attempt += 1
        if let p = process, p.isRunning { p.terminate() }
        process = nil
        base = nil
        words = nil
        state = .stopped
    }

    // Waits for a served model, starting the engine if nothing is running.
    func ready() async throws -> ServedModel {
        if case .stopped = state { await start() }
        if case .failed = state { await start() }
        let began = Date()
        while Date().timeIntervalSince(began) < PreviewLimits.loadTimeout {
            switch state {
            case .ready(let m): return m
            case .failed(let message): throw RPCError(message:message)
            case .stopped: throw RPCError(message:"The engine stopped.")
            case .starting: try await Task.sleep(nanoseconds:250_000_000)
            }
        }
        throw RPCError(message:"The engine did not become ready in \(Int(PreviewLimits.loadTimeout)) s.")
    }

    func start() async {
        if case .starting = state { return }
        if case .ready = state { return }
        attempt += 1
        let mine = attempt
        do {
            let served = source == .own ? try await startOwn(mine) : try await connect(mine)
            guard mine == attempt else { return }
            state = .ready(served)
        } catch {
            guard mine == attempt else { return }
            if let p = process, p.isRunning { p.terminate() }
            process = nil
            base = nil
            state = .failed(error.localizedDescription)
        }
    }

    private func connect(_ mine: Int) async throws -> ServedModel {
        guard let url = URL(string:address.trimmingCharacters(in:.whitespaces)), let scheme = url.scheme,
              ["http","https"].contains(scheme), url.host != nil else {
            throw RPCError(message:"Enter an address such as http://127.0.0.1:\(EngineSettings.defaultPort).")
        }
        state = .starting("Connecting to " + url.absoluteString + "…")
        let info = try await Self.capabilities(url,timeout:PreviewLimits.responseTimeout)
        guard info.api == nil || info.api == "qlm/1" else { throw RPCError(message:"The server does not speak qlm/1.") }
        base = url
        words = nil
        return ServedModel(checkpoint:info.checkpoint_id,engine:info.engine_revision,
                           name:"Model " + info.checkpoint_id.prefix(8),address:url.absoluteString,
                           contextLimit:info.max_tokens ?? EngineSettings.contextLimit,own:false)
    }

    private func startOwn(_ mine: Int) async throws -> ServedModel {
        let pins = try Pins.read(executable)
        // Nothing chosen yet: the newest checkpoint in the folder the Models page remembers.
        let remembered = defaults.string(forKey:"qlm.checkpointFolder") ?? ""
        let newest: URL? = remembered.isEmpty ? nil : CheckpointFolder.scan(URL(fileURLWithPath:remembered)).first?.url
        var folder = checkpointFolder.isEmpty ? (newest ?? bundled) : URL(fileURLWithPath:checkpointFolder)
        if !FileManager.default.fileExists(atPath:folder.appendingPathComponent("manifest.json").path) { folder = bundled }
        let isBundled = folder == bundled
        let limit = isBundled ? pins.limit : EngineSettings.contextLimit
        let local = try? LocalCheckpoint(folder,budget:limit)
        let expected = isBundled ? pins.checkpoint : (local?.id ?? "")
        let name = isBundled ? "Built-in test model" : folder.lastPathComponent
        guard !expected.isEmpty else { throw RPCError(message:"Cannot read the checkpoint in " + folder.path + ".") }
        let url = URL(string:"http://127.0.0.1:\(port)")!
        state = .starting("Starting the engine with " + name + "…")
        // An engine left running on this port is used if it serves the same checkpoint.
        if let info = try? await Self.capabilities(url,timeout:EngineSettings.probeTimeout) {
            guard info.checkpoint_id == expected, info.engine_revision == pins.engine else {
                throw RPCError(message:"Port \(port) is used by another engine (model \(info.checkpoint_id.prefix(8))). Change the port in Settings.")
            }
        } else {
            let task = Process()
            task.executableURL = executable
            task.arguments = ["serve","--model",folder.path,"--port",String(port),"--max-tokens",String(limit)]
            let notes = FileManager.default.temporaryDirectory.appendingPathComponent("qlm-serve-\(port).log")
            FileManager.default.createFile(atPath:notes.path,contents:nil)
            let sink = try FileHandle(forWritingTo:notes)
            task.standardError = sink
            task.standardOutput = sink
            try task.run()
            try? sink.close()
            process = task
            let began = Date()
            while true {
                guard mine == attempt else { throw CancellationError() }
                if !task.isRunning {
                    let said = (try? String(contentsOf:notes,encoding:.utf8))?.trimmingCharacters(in:.whitespacesAndNewlines) ?? ""
                    throw RPCError(message:"The engine stopped. " + String(said.suffix(400)))
                }
                if let info = try? await Self.capabilities(url,timeout:EngineSettings.probeTimeout) {
                    guard info.checkpoint_id == expected, info.engine_revision == pins.engine else {
                        throw RPCError(message:"The engine serves a different checkpoint or revision.")
                    }
                    break
                }
                guard Date().timeIntervalSince(began) < PreviewLimits.loadTimeout else {
                    throw RPCError(message:"The engine did not start in \(Int(PreviewLimits.loadTimeout)) s.")
                }
                state = .starting("Reading \(name), \(Int(Date().timeIntervalSince(began))) s…")
                try await Task.sleep(nanoseconds:500_000_000)
            }
        }
        base = url
        words = local?.words
        return ServedModel(checkpoint:expected,engine:pins.engine,name:name,address:url.absoluteString,
                           contextLimit:limit,own:true)
    }

    // One generation through /qlm/v1/run. The row is what the engine returned.
    func run(prompt: String, limit: Int, ends: Int, sampling: Sampling? = nil) async throws -> [String:Any] {
        guard let base else { throw RPCError(message:"No engine is connected.") }
        let params = Sampling.request(prompt,limit:limit,ends:ends,sampling:sampling)
        let row = try await Self.call(base.appendingPathComponent("qlm/v1/run"),body:params,timeout:PreviewLimits.loadTimeout)
        if let message = row["error"] as? String { throw RPCError(message:message) }
        return row
    }

    nonisolated static func capabilities(_ base: URL, timeout: TimeInterval) async throws -> EngineInfo {
        let data = try await fetch(base.appendingPathComponent("qlm/v1/capabilities"),body:nil,timeout:timeout)
        return try JSONDecoder().decode(EngineInfo.self,from:data)
    }

    nonisolated static func call(_ url: URL, body: [String:Any], timeout: TimeInterval) async throws -> [String:Any] {
        let data = try await fetch(url,body:body,timeout:timeout)
        guard let row = try JSONSerialization.jsonObject(with:data) as? [String:Any] else {
            throw RPCError(message:"The engine's reply is not a JSON object.")
        }
        return row
    }

    nonisolated static func fetch(_ url: URL, body: [String:Any]?, timeout: TimeInterval) async throws -> Data {
        var request = URLRequest(url:url,timeoutInterval:timeout)
        if let body {
            request.httpMethod = "POST"
            request.setValue("application/json",forHTTPHeaderField:"Content-Type")
            request.httpBody = try JSONSerialization.data(withJSONObject:body)
        }
        let (data,response) = try await URLSession.shared.data(for:request)
        guard data.count <= PreviewLimits.responseBytes else { throw RPCError(message:"The engine's reply exceeds \(PreviewLimits.responseMiB) MiB.") }
        guard let http = response as? HTTPURLResponse else { throw RPCError(message:"No HTTP response.") }
        guard http.statusCode == 200 else {
            struct Failure: Decodable { struct Body: Decodable { let code, message: String }; let error: Body }
            if let failure = try? JSONDecoder().decode(Failure.self,from:data) {
                throw RPCError(message:"The engine refused (\(failure.error.code)): " + failure.error.message)
            }
            throw RPCError(message:"The engine answered HTTP \(http.statusCode).")
        }
        return data
    }
}
