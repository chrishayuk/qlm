import Foundation

// Starts the bundled engine's HTTP server as Chat does, and checks that:
// - it answers exactly as the stdio engine does for the same request, and Chat can show the reply;
// - another client can connect to it as a running engine, and an address off this Mac is refused;
// - a second app engine on a port already taken is refused, not adopted;
// - a chosen checkpoint that has gone is reported, never replaced by the built-in model;
// - a stopped engine releases its port and is reported as unreachable.
@main struct ServerChecks {
    @MainActor static func main() async {
        do { try await run(); print("Server checks passed.") }
        catch { print("FAIL server: \(error.localizedDescription)"); exit(1) }
    }

    @MainActor static func settings(_ name: String, port: Int, _ source: EngineSource) -> UserDefaults {
        let suite = "qlm.serverchecks.\(getpid()).\(name)"
        let d = UserDefaults(suiteName:suite)!
        d.removePersistentDomain(forName:suite)
        d.set(port,forKey:EngineSettings.port)
        d.set(source.rawValue,forKey:EngineSettings.source)
        d.set("http://127.0.0.1:\(port)",forKey:EngineSettings.address)
        return d
    }

    // A port nothing answers on, starting from one derived from the process ID.
    static func freePort() async -> Int {
        var port = 20000 + Int(getpid()) % 20000
        while (try? await EngineServer.capabilities(URL(string:"http://127.0.0.1:\(port)")!,timeout:1)) != nil { port += 1 }
        return port
    }

    @MainActor static func expectFailure(_ server: EngineServer, _ words: String, _ label: String) async throws {
        do { _ = try await server.ready() } catch {
            guard error.localizedDescription.contains(words) else {
                throw RPCError(message:label + ": unexpected message " + error.localizedDescription)
            }
            print("PASS " + label + " · " + error.localizedDescription.prefix(90))
            return
        }
        throw RPCError(message:label + ": reported ready")
    }

    @MainActor static func run() async throws {
        let cli = URL(fileURLWithPath:CommandLine.arguments[1])
        let pins = try Pins.read(cli)
        let port = await freePort()
        let server = EngineServer(executable:cli,defaults:settings("own",port:port,.own))
        let served = try await server.ready()
        guard served.own, served.checkpoint == pins.checkpoint, served.engine == pins.engine else {
            throw RPCError(message:"Served model differs from the build record.")
        }
        print("PASS server started · " + served.address + " · " + served.checkpoint.prefix(12))

        let worker = Worker(cli)
        _ = try await worker.start()
        let limit = min(pins.limit,8)
        for prompt in ["Lily gave Tom the apple. Lily gave Sam the pear. Tom ate the", "hi"] {
            let http = try await server.run(prompt:prompt,limit:limit,ends:1)
            let data = try await worker.exchange("model.run",Sampling.request(prompt,limit:limit,ends:1,sampling:nil))
            guard let envelope = try JSONSerialization.jsonObject(with:data) as? [String:Any],
                  let stdio = envelope["result"] as? [String:Any] else { throw RPCError(message:"No stdio row.") }
            guard try LocalTurn.canonical(http) == LocalTurn.canonical(stdio) else {
                throw RPCError(message:"HTTP and stdio rows differ for: " + prompt)
            }
            let frame = try ServedReply.frame(http,turn:0,words:server.words,ms:0)
            guard frame.generatedID == (http["ids"] as? [Int])?.first, !frame.answer.isEmpty else {
                throw RPCError(message:"Chat cannot show the reply to: " + prompt)
            }
            print("PASS same row over HTTP and stdio · " + prompt.prefix(24) + " → " + frame.answer.prefix(40))
        }
        await worker.stop()

        let client = EngineServer(executable:cli,defaults:settings("client",port:port,.remote))
        let remote = try await client.ready()
        guard !remote.own, remote.checkpoint == served.checkpoint else { throw RPCError(message:"Connecting to a running engine failed.") }
        print("PASS connect to a running engine")

        for outside in ["http://192.168.1.20:\(port)", "https://example.com", "http://127.0.0.1.example.com:\(port)"] {
            let away = settings("away",port:port,.remote)
            away.set(outside,forKey:EngineSettings.address)
            try await expectFailure(EngineServer(executable:cli,defaults:away),"SSH tunnel","an address off this Mac is refused before any request · " + outside)
        }

        let second = EngineServer(executable:cli,defaults:settings("second",port:port,.own))
        try await expectFailure(second,"did not start","a taken port is refused, not adopted")

        let gone = settings("gone",port:await freePort() + 1,.own)
        gone.set("/nonexistent/qlm-checkpoint",forKey:EngineSettings.checkpoint)
        try await expectFailure(EngineServer(executable:cli,defaults:gone),"Checkpoint not found","a missing checkpoint is reported")

        await server.shutdown()
        client.stop()
        try await expectFailure(client,"connect","a stopped engine is unreachable")
    }
}
