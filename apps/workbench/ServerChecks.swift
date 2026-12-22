import Foundation

// Starts the bundled engine's HTTP server as Chat does, and checks that:
// - it answers exactly as the stdio engine does for the same request, link removals included, and Chat can show the reply;
// - another client can connect to it as a running engine, and an address off this Mac is refused;
// - a second app engine on a port already taken is refused, not adopted;
// - a chosen checkpoint that has gone is reported, never replaced by the built-in model;
// - a stopped engine releases its port and is reported as unreachable;
// - a redirect from the chosen address is refused, not followed to another host.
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

    // A one-reply HTTP server on this Mac that redirects every request to the real engine.
    // Following it would reach a working engine, so success here means the client followed it.
    @MainActor static func redirectRefused(_ cli: URL, port: Int) async throws {
        let listener = socket(AF_INET,SOCK_STREAM,0)
        var on: Int32 = 1
        setsockopt(listener,SOL_SOCKET,SO_REUSEADDR,&on,socklen_t(MemoryLayout<Int32>.size))
        var address = sockaddr_in()
        address.sin_family = sa_family_t(AF_INET)
        address.sin_addr.s_addr = inet_addr("127.0.0.1")
        address.sin_port = 0
        let bound = withUnsafePointer(to:&address) { $0.withMemoryRebound(to:sockaddr.self,capacity:1) { bind(listener,$0,socklen_t(MemoryLayout<sockaddr_in>.size)) } }
        guard bound == 0, listen(listener,4) == 0 else { throw RPCError(message:"No redirect listener.") }
        defer { close(listener) }
        var length = socklen_t(MemoryLayout<sockaddr_in>.size)
        _ = withUnsafeMutablePointer(to:&address) { $0.withMemoryRebound(to:sockaddr.self,capacity:1) { getsockname(listener,$0,&length) } }
        let redirect = Int(UInt16(bigEndian:address.sin_port))
        let reply = "HTTP/1.1 307 Temporary Redirect\r\nLocation: http://127.0.0.1:\(port)/qlm/v1/capabilities\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        Thread.detachNewThread {
            while true {
                let client = accept(listener,nil,nil)
                if client < 0 { return }
                var buffer = [UInt8](repeating:0,count:4096)
                _ = read(client,&buffer,buffer.count)
                _ = reply.withCString { write(client,$0,strlen($0)) }
                close(client)
            }
        }
        let away = settings("redirect",port:redirect,.remote)
        away.set("http://127.0.0.1:\(redirect)",forKey:EngineSettings.address)
        try await expectFailure(EngineServer(executable:cli,defaults:away),"redirect","a redirect to another address is refused, not followed")
    }

    // An app killed without quitting leaves its engine running. The next launch ends it, also when
    // that launch connects to a running engine instead of starting its own.
    @MainActor static func leftEngineEnded(_ cli: URL) async throws {
        let port = await freePort()
        let d = settings("left",port:port,.own)
        let killed = EngineServer(executable:cli,defaults:d)
        _ = try await killed.ready()
        defer { killed.stop() }
        guard let record = d.dictionary(forKey:EngineRecord.key) as? [String:String],
              let pid = Int32(record["pid"] ?? ""), let start = record["start"],
              EngineRecord.birth(pid) == start else { throw RPCError(message:"The started engine was not recorded.") }
        for stale: Any in [Int(pid), ["pid":String(pid),"start":start + "0"]] as [Any] {
            d.set(stale,forKey:EngineRecord.key)
            await EngineRecord.end(d,executable:cli)
            guard d.object(forKey:EngineRecord.key) == nil, EngineRecord.birth(pid) == start else {
                throw RPCError(message:"An unverified PID was used for cleanup.")
            }
            _ = try await killed.run(prompt:"a",limit:1,ends:1)
        }
        print("PASS legacy and reused PIDs leave the same executable serving")
        d.set(record,forKey:EngineRecord.key)
        // The killed app never calls stop(). The next launch connects to an address nothing answers on.
        d.set(EngineSource.remote.rawValue,forKey:EngineSettings.source)
        d.set("http://127.0.0.1:\(await freePort())",forKey:EngineSettings.address)
        _ = try? await EngineServer(executable:cli,defaults:d).ready()
        let began = Date()
        while kill(pid,0) == 0 && Date().timeIntervalSince(began) < EngineSettings.exitWait {
            try? await Task.sleep(nanoseconds:100_000_000)
        }
        guard kill(pid,0) != 0, d.object(forKey:EngineRecord.key) == nil else {
            throw RPCError(message:"An engine left by a killed app was still running after the next launch.")
        }
        print("PASS an engine left by a killed app is ended at the next launch, also when it connects to a running engine")
    }

    // A port nothing answers on, starting from one derived from the process ID.
    static func freePort() async -> Int {
        var port = 20000 + Int(getpid()) % 20000
        while (try? await HTTPEngine(base:URL(string:"http://127.0.0.1:\(port)")!).info(timeout:1)) != nil { port += 1 }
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

    // Optional local qualification through the same checkpoint path and Lane as Chat.
    @MainActor static func smoke(_ cli: URL, folder: URL, prompt: String) async throws {
        let local = try LocalCheckpoint(folder,budget:EngineSettings.contextLimit)
        let d = settings("smoke",port:await freePort(),.own)
        d.set(folder.path,forKey:EngineSettings.checkpoint)
        let server = EngineServer(executable:cli,defaults:d)
        defer { server.stop() }
        let lane = Lane(server:server)
        try await lane.start(folder.lastPathComponent)
        guard let model = server.model, model.checkpoint == local.id, model.own else {
            throw RPCError(message:"Wrong checkpoint served.")
        }
        print("Loaded",model.checkpoint,"engine",model.engine)
        try await lane.play(Action(mode:"Continue",text:prompt,limit:8),history:[])
        guard let frame = lane.frame, let id = frame.generatedID, let (turn,_) = lane.inspections[0],
              turn.chosen?.id == id else { throw RPCError(message:"Missing Chat token evidence.") }
        print("PASS Chat",prompt.debugDescription,"→",frame.answer.debugDescription,"IDs",turn.ids,
              "first p",frame.predictions[id].p,"reads",turn.reads.reads.map { $0.name })
        await server.shutdown()
    }

    @MainActor static func run() async throws {
        let cli = URL(fileURLWithPath:CommandLine.arguments[1])
        if CommandLine.arguments.count == 5, CommandLine.arguments[2] == "--checkpoint" {
            try await smoke(cli,folder:URL(fileURLWithPath:CommandLine.arguments[3]),prompt:CommandLine.arguments[4])
            return
        }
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
            guard try LocalTurn.canonical(http.raw) == LocalTurn.canonical(stdio) else {
                throw RPCError(message:"HTTP and stdio rows differ for: " + prompt)
            }
            let frame = try ServedReply.frame(http,turn:0,words:server.words,ms:0)
            guard frame.generatedID == http.ids.first, !frame.answer.isEmpty else {
                throw RPCError(message:"Chat cannot show the reply to: " + prompt)
            }
            print("PASS same row over HTTP and stdio · " + prompt.prefix(24) + " → " + frame.answer.prefix(40))
            // A link removal is the same request through either client, and gives the same row.
            guard let base = server.base else { throw RPCError(message:"No engine address.") }
            let inspector = ChatInspector(client:HTTPEngine(base:base),model:served,local:server.words)
            let turn = try LocalTurn(input:prompt,prompt:prompt,limit:limit,ends:1,local:server.words,row:http)
            if turn.ids.count > 1 {
                var altered = http.raw
                altered["prompt_ids"] = turn.promptIDs + [0]
                let wrong = try LocalTurn(input:prompt,prompt:prompt,limit:limit,ends:1,local:server.words,row:RunRow(altered))
                guard (try? await inspector.step(1,of:wrong)) == nil else {
                    throw RPCError(message:"Accepted a different prefix.")
                }
                print("PASS Chat refuses changed prefix IDs")
            }
            for index in turn.ids.indices {
                let step = try await inspector.step(index,of:turn)
                guard step.basis?.chosen?.id == turn.ids[index],
                      step.basis?.promptIDs == turn.promptIDs + turn.ids.prefix(index) else {
                    throw RPCError(message:"Chat inspector lost the selected position.")
                }
                print("PASS Chat token",index + 1,step.label)
            }
            if let pointer = turn.reads.reads.flatMap({ $0.pointers }).first(where:{ $0.link != nil }) {
                let effect = try await inspector.removing(pointer,from:turn)
                guard effect.turn == turn.id else { throw RPCError(message:"Wrong intervention basis.") }
                var params = Sampling.request(prompt,limit:limit,ends:1,sampling:nil)
                params["edits"] = [pointer.link!.edit]
                var altered = try await inspector.run(params).raw
                var distribution = altered["distribution"] as! [String:Any]
                distribution["links"] = []
                distribution["identity_links"] = []
                altered["distribution"] = distribution
                let missing = try RunRow(altered)
                guard (try? LinkEffect(turn:turn,pointer:pointer,row:missing)) == nil else {
                    throw RPCError(message:"Claimed a removal with no original link.")
                }
                print("PASS Chat removal and missing-link refusal",pointer.name)
            }
            for link in (http.links ?? []).prefix(3) {
                var edited = Sampling.request(prompt,limit:limit,ends:1,sampling:nil)
                edited["edits"] = [Removal.path(link).edit]
                let overHTTP = try await HTTPEngine(base:base).run(edited)
                let overStdio = try await worker.run(edited)
                guard overHTTP.interventions?.count == 1,
                      try LocalTurn.canonical(overHTTP.raw) == LocalTurn.canonical(overStdio.raw) else {
                    throw RPCError(message:"A link removal differs between HTTP and stdio: \(link)")
                }
                print("PASS same removal row over HTTP and stdio · link \(link)")
            }
        }
        await worker.stop()

        try await leftEngineEnded(cli)

        let client = EngineServer(executable:cli,defaults:settings("client",port:port,.remote))
        let remote = try await client.ready()
        guard !remote.own, remote.checkpoint == served.checkpoint else { throw RPCError(message:"Connecting to a running engine failed.") }
        print("PASS connect to a running engine")

        for outside in ["http://192.168.1.20:\(port)", "https://example.com", "http://127.0.0.1.example.com:\(port)"] {
            let away = settings("away",port:port,.remote)
            away.set(outside,forKey:EngineSettings.address)
            try await expectFailure(EngineServer(executable:cli,defaults:away),"SSH tunnel","an address off this Mac is refused before any request · " + outside)
        }

        try await redirectRefused(cli,port:port)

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
