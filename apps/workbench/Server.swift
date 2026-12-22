import Foundation
import AppKit

// Chat reaches a model only through the engine's HTTP API. The app either starts its own
// engine (the bundled qlm serve) or uses one that is already running at an address the
// owner sets. Rust loads the checkpoint, generates and reports evidence. This client only
// sends text and shows what comes back.
// Raw values are stored in settings. Labels are for the screen only.
enum EngineSource: String, CaseIterable, Identifiable {
    case own, remote
    var id: String { rawValue }
    var label: String { self == .own ? "Start its own engine" : "Connect to a running engine" }
}

enum EngineSettings {
    static let source = "qlm.engine.source"
    static let address = "qlm.engine.address"
    static let port = "qlm.engine.port"
    // Folder of the checkpoint the app's own engine serves. Empty means the bundled one.
    static let checkpoint = "qlm.engine.checkpoint"
    // The folder the Models page lists checkpoints from.
    static let checkpointFolder = "qlm.checkpointFolder"
    static let defaultPort = 11435
    static var defaultAddress: String { "http://127.0.0.1:\(defaultPort)" }
    // Seconds to wait for a stopped engine to release its port before it is killed.
    static let exitWait: TimeInterval = 10
    static let contextLimit = 1024
    static let api = "qlm/1"
    static let replyTokens = 40
    static let probeTimeout: TimeInterval = 2
    // The only hosts Chat sends prompts to until the engine authenticates clients.
    static let loopbackHosts: Set<String> = ["127.0.0.1", "localhost", "::1"]
}

struct ServedModel: Equatable {
    // engine is the revision that answers; pinned is this app's build record.
    let checkpoint, engine, pinned, name, address: String
    let contextLimit: Int
    let own: Bool
}

struct EngineInfo: Decodable {
    let checkpoint_id, engine_revision, api: String
    let max_tokens: Int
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

    init(executable: URL = BundledEngine.executable, defaults: UserDefaults = .standard) {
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
    var address: String { defaults.string(forKey:EngineSettings.address) ?? EngineSettings.defaultAddress }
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
    func restart() { Task { await shutdown(); await start() } }

    // Ends this app's engine without waiting, as when the app quits.
    func stop() {
        attempt += 1
        if let p = process, p.isRunning { p.terminate() }
        process = nil
        base = nil
        words = nil
        state = .stopped
        EngineRecord.clear(defaults)
    }

    // Ends this app's engine and waits until it has released its port.
    func shutdown() async {
        let ending = process
        stop()
        await Self.wait(ending)
    }

    nonisolated static func wait(_ task: Process?) async {
        guard let task else { return }
        let began = Date()
        while task.isRunning && Date().timeIntervalSince(began) < EngineSettings.exitWait {
            try? await Task.sleep(nanoseconds:100_000_000)
        }
        if task.isRunning { kill(task.processIdentifier,SIGKILL) }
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
              ["http","https"].contains(scheme), let host = url.host else {
            throw RPCError(message:"Enter an address such as \(EngineSettings.defaultAddress).")
        }
        // Prompts go only to this Mac until the engine authenticates clients (#299, item 3).
        guard EngineSettings.loopbackHosts.contains(host.lowercased()) else {
            throw RPCError(message:"Only an engine on this Mac can be used: 127.0.0.1, localhost or ::1. For an engine on another Mac, open an SSH tunnel on the same port, for example ssh -N -L \(EngineSettings.defaultPort):127.0.0.1:\(EngineSettings.defaultPort) HOST, and connect to \(EngineSettings.defaultAddress).")
        }
        state = .starting("Connecting to " + url.absoluteString + "…")
        let info = try await Self.capabilities(url,timeout:PreviewLimits.responseTimeout)
        guard mine == attempt else { throw CancellationError() }
        guard info.api == EngineSettings.api else { throw RPCError(message:"The server does not speak \(EngineSettings.api).") }
        let pinned = (try? Pins.read(executable).engine) ?? ""
        let note = info.engine_revision == pinned ? "" : " · engine \(info.engine_revision.prefix(8)), not this app's \(pinned.prefix(8))"
        base = url
        words = nil
        return ServedModel(checkpoint:info.checkpoint_id,engine:info.engine_revision,pinned:pinned,
                           name:"Model " + info.checkpoint_id.prefix(8) + note,address:url.absoluteString,
                           contextLimit:info.max_tokens,own:false)
    }

    private func startOwn(_ mine: Int) async throws -> ServedModel {
        let pins = try Pins.read(executable)
        // An engine this app started and did not stop, for example after a crash.
        await EngineRecord.end(defaults,executable:executable)
        guard mine == attempt else { throw CancellationError() }
        let folder = try servedFolder()
        let isBundled = folder == bundled
        let limit = isBundled ? pins.limit : EngineSettings.contextLimit
        let local = try LocalCheckpoint(folder,budget:limit)
        let expected = isBundled ? pins.checkpoint : local.id
        let name = isBundled ? "Built-in test model" : folder.lastPathComponent
        let url = URL(string:"http://127.0.0.1:\(port)")!
        state = .starting("Starting the engine with " + name + "…")
        if let info = try? await Self.capabilities(url,timeout:EngineSettings.probeTimeout) {
            guard mine == attempt else { throw CancellationError() }
            throw RPCError(message:"Port \(port) is used by an engine this app did not start (model \(info.checkpoint_id.prefix(8))). Stop it or change the port in Settings.")
        }
        guard mine == attempt else { throw CancellationError() }
        let task = Process()
        task.executableURL = executable
        task.arguments = ["serve","--model",folder.path,"--port",String(port),"--max-tokens",String(limit)]
        let notes = FileManager.default.temporaryDirectory.appendingPathComponent("qlm-serve-" + UUID().uuidString + ".log")
        FileManager.default.createFile(atPath:notes.path,contents:nil)
        defer { try? FileManager.default.removeItem(at:notes) }
        let sink = try FileHandle(forWritingTo:notes)
        task.standardError = sink
        task.standardOutput = sink
        try task.run()
        try? sink.close()
        process = task
        EngineRecord.save(defaults,pid:task.processIdentifier)
        do {
            let began = Date()
            while true {
                guard mine == attempt else { throw CancellationError() }
                if !task.isRunning {
                    let said = (try? String(contentsOf:notes,encoding:.utf8))?.trimmingCharacters(in:.whitespacesAndNewlines) ?? ""
                    throw RPCError(message:"The engine stopped. " + String(said.suffix(400)))
                }
                if let info = try? await Self.capabilities(url,timeout:EngineSettings.probeTimeout) {
                    guard info.checkpoint_id == expected, info.engine_revision == pins.engine, info.api == pins.api else {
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
        } catch {
            // This attempt's engine never serves, whoever has started since.
            if task.isRunning { task.terminate() }
            if process === task { process = nil; EngineRecord.clear(defaults) }
            throw error
        }
        guard mine == attempt else { throw CancellationError() }
        base = url
        words = local.words
        return ServedModel(checkpoint:expected,engine:pins.engine,pinned:pins.engine,name:name,address:url.absoluteString,
                           contextLimit:limit,own:true)
    }

    // The checkpoint chosen for Chat. A chosen one that has gone is reported, never replaced.
    private func servedFolder() throws -> URL {
        if !checkpointFolder.isEmpty {
            let chosen = URL(fileURLWithPath:checkpointFolder)
            guard FileManager.default.fileExists(atPath:chosen.appendingPathComponent("manifest.json").path) else {
                throw RPCError(message:"Checkpoint not found: " + chosen.path + ". Choose another under Models.")
            }
            return chosen
        }
        let remembered = defaults.string(forKey:EngineSettings.checkpointFolder) ?? ""
        let newest: URL? = remembered.isEmpty ? nil : CheckpointFolder.scan(URL(fileURLWithPath:remembered)).first?.url
        return newest ?? bundled
    }

    // One generation through /qlm/v1/run. The row is what the engine returned.
    func run(prompt: String, limit: Int, ends: Int, sampling: Sampling? = nil) async throws -> [String:Any] {
        guard let base else { throw RPCError(message:"No engine is connected.") }
        let params = Sampling.request(prompt,limit:limit,ends:ends,sampling:sampling)
        let row = try await Self.call(base.appendingPathComponent("qlm/v1/run"),body:params,timeout:PreviewLimits.responseTimeout)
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
        let (data,response) = try await EngineHTTP.session.data(for:request)
        guard data.count <= PreviewLimits.responseBytes else { throw RPCError(message:"The engine's reply exceeds \(PreviewLimits.responseMiB) MiB.") }
        guard let http = response as? HTTPURLResponse else { throw RPCError(message:"No HTTP response.") }
        guard http.statusCode == 200 else {
            struct Failure: Decodable { struct Body: Decodable { let code, message: String }; let error: Body }
            if let failure = try? JSONDecoder().decode(Failure.self,from:data) {
                throw RPCError(message:"The engine refused (\(failure.error.code)): " + failure.error.message)
            }
            if (300..<400).contains(http.statusCode) {
                throw RPCError(message:"The engine answered with a redirect (HTTP \(http.statusCode)). Prompts are not passed on to another address.")
            }
            throw RPCError(message:"The engine answered HTTP \(http.statusCode).")
        }
        return data
    }
}

// Requests go only to the address the user chose: a redirect is never followed, so an
// answer at this address cannot pass prompts on to another host.
final class EngineHTTP: NSObject, URLSessionTaskDelegate, Sendable {
    static let session = URLSession(configuration:.ephemeral,delegate:EngineHTTP(),delegateQueue:nil)
    func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest) async -> URLRequest? { nil }
}

// The process ID of the engine this app started, kept in its settings so that an engine left
// behind by a crash is ended at the next launch. Only a process running this app's own
// engine executable is ended.
enum EngineRecord {
    static let key = "qlm.engine.pid"
    static func save(_ d: UserDefaults, pid: Int32) { d.set(Int(pid),forKey:key) }
    static func clear(_ d: UserDefaults) { d.removeObject(forKey:key) }
    @MainActor static func end(_ d: UserDefaults, executable: URL) async {
        let pid = Int32(d.integer(forKey:key))
        clear(d)
        guard pid > 0, kill(pid,0) == 0 else { return }
        var path = [CChar](repeating:0,count:4096)
        guard proc_pidpath(pid,&path,UInt32(path.count)) > 0,
              String(cString:path) == executable.resolvingSymlinksInPath().path else { return }
        kill(pid,SIGTERM)
        let began = Date()
        while kill(pid,0) == 0 && Date().timeIntervalSince(began) < EngineSettings.exitWait {
            try? await Task.sleep(nanoseconds:100_000_000)
        }
        if kill(pid,0) == 0 { kill(pid,SIGKILL) }
    }
}
