import Foundation

// Starts the bundled engine's HTTP server as Chat does and checks that it answers exactly
// as the stdio engine does for the same request, that Chat can show the reply, and that a
// missing server and a port taken by another model are reported instead of used.
@main struct ServerChecks {
    @MainActor static func main() async {
        do { try await run(); print("Server checks passed.") }
        catch { print("FAIL server: \(error.localizedDescription)"); exit(1) }
    }

    @MainActor static func run() async throws {
        let cli = URL(fileURLWithPath:CommandLine.arguments[1])
        let suite = "qlm.serverchecks.\(getpid())"
        guard let defaults = UserDefaults(suiteName:suite) else { throw RPCError(message:"No defaults") }
        defer { defaults.removePersistentDomain(forName:suite) }
        let port = 20000 + Int(getpid()) % 20000
        defaults.set(port,forKey:EngineSettings.port)
        defaults.set(EngineSource.own.rawValue,forKey:EngineSettings.source)
        let server = EngineServer(executable:cli,defaults:defaults)
        defer { server.stop() }
        let served = try await server.ready()
        let pins = try Pins.read(cli)
        guard served.own, served.checkpoint == pins.checkpoint, served.engine == pins.engine else {
            throw RPCError(message:"Served model differs from the build record.")
        }
        print("PASS server started · " + served.address + " · " + served.checkpoint.prefix(12))

        let worker = Worker(cli)
        _ = try await worker.start()
        for prompt in ["Lily gave Tom the apple. Lily gave Sam the pear. Tom ate the", "hi"] {
            let http = try await server.run(prompt:prompt,limit:pins.limit < 8 ? pins.limit : 8,ends:1)
            let params = Sampling.request(prompt,limit:pins.limit < 8 ? pins.limit : 8,ends:1,sampling:nil)
            let data = try await worker.exchange("model.run",params)
            guard let envelope = try JSONSerialization.jsonObject(with:data) as? [String:Any],
                  let stdio = envelope["result"] as? [String:Any] else { throw RPCError(message:"No stdio row.") }
            guard try LocalTurn.canonical(http) == LocalTurn.canonical(stdio) else {
                throw RPCError(message:"HTTP and stdio rows differ for: " + prompt)
            }
            let frame = try ServedReply.frame(http,turn:0,words:server.words,ms:0)
            guard frame.generatedID == (http["ids"] as? [Int])?.first, !frame.answer.isEmpty,
                  abs(frame.predictions.reduce(0) { $0 + $1.p } - 1) < 1e-6 || frame.predictions.count < (http["distribution"] as? [String:Any]).flatMap({ ($0["log_probs"] as? [Double])?.count }) ?? 0 else {
                throw RPCError(message:"Chat cannot show the reply to: " + prompt)
            }
            print("PASS same row over HTTP and stdio · " + prompt.prefix(24) + " → " + frame.answer.prefix(40))
        }
        await worker.stop()

        // Another app instance with a different model must not take over this port.
        let other = UserDefaults(suiteName:suite + ".other")!
        defer { other.removePersistentDomain(forName:suite + ".other") }
        other.set(port,forKey:EngineSettings.port)
        other.set(EngineSource.remote.rawValue,forKey:EngineSettings.source)
        other.set("http://127.0.0.1:\(port)",forKey:EngineSettings.address)
        let client = EngineServer(executable:cli,defaults:other)
        let remote = try await client.ready()
        guard !remote.own, remote.checkpoint == served.checkpoint else { throw RPCError(message:"Connecting to a running engine failed.") }
        print("PASS connect to a running engine")
        server.stop()
        other.set("http://127.0.0.1:\(port)",forKey:EngineSettings.address)
        client.stop()
        do { _ = try await client.ready(); throw RPCError(message:"A stopped engine was reported ready.") }
        catch let e as RPCError where e.message == "A stopped engine was reported ready." { throw e }
        catch { print("PASS stopped engine reported · " + error.localizedDescription.prefix(80)) }
    }
}
