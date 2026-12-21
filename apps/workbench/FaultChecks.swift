import CryptoKit
import Foundation

// Transport failures against a scripted worker. No engine or checkpoint is involved,
// so these checks run on hosted CI. They establish client behaviour only.
@main struct FaultChecks {
    static let info = #"{"api":"qlm/1","checkpoint_id":"c","engine_revision":"e","max_tokens":64,"capabilities":{"occurrence_links":true,"generation":true,"position_evidence":true}}"#

    // The script answers model.info, then applies one fault to the second request.
    static func bundle(_ fault: String, reads: Bool = true, loading: Double = 0) throws -> URL {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("qlm-fault-" + UUID().uuidString)
        let bin = root.appendingPathComponent("MacOS"), model = root.appendingPathComponent("Resources/model")
        for folder in [bin,model] { try FileManager.default.createDirectory(at:folder,withIntermediateDirectories:true) }
        let cli = bin.appendingPathComponent("qlm")
        let script = """
        #!/bin/bash
        read -r line
        sleep \(loading)
        [[ $line =~ \\"id\\":([0-9]+) ]]
        printf '{"jsonrpc":"2.0","id":%s,"result":%s}\\n' "${BASH_REMATCH[1]}" '\(info)'
        \(reads ? "read -r line" : "")
        \(fault)
        """
        try Data(script.utf8).write(to:cli)
        try FileManager.default.setAttributes([.posixPermissions:0o755],ofItemAtPath:cli.path)
        let manifest = Data("{}".utf8)
        try manifest.write(to:model.appendingPathComponent("manifest.json"))
        let pins: [String:Any] = ["checkpoint":"c","engine":"e","api":"qlm/1","limit":64,
                                  "manifest":hex(manifest),"binary":hex(Data(script.utf8))]
        try JSONSerialization.data(withJSONObject:pins).write(to:root.appendingPathComponent("Resources/worker.json"))
        return cli
    }

    static func hex(_ data: Data) -> String { SHA256.hash(data:data).map { String(format:"%02x",$0) }.joined() }
    struct Reply: Decodable { let ok: Bool }

    static func failure(_ fault: String, timeout: TimeInterval, reads: Bool = true) async throws -> (String, TimeInterval) {
        let cli = try bundle(fault,reads:reads)
        defer { try? FileManager.default.removeItem(at:cli.deletingLastPathComponent().deletingLastPathComponent()) }
        let worker = Worker(cli,timeout:timeout)
        _ = try await worker.start()
        if !reads { try await Task.sleep(nanoseconds:300_000_000) }
        let began = ProcessInfo.processInfo.systemUptime
        var message = "accepted"
        do { let _: Reply = try await worker.request("model.run",[:]) }
        catch let error as RPCError { message = error.message }
        catch { message = String(describing:type(of:error)) }
        let elapsed = ProcessInfo.processInfo.systemUptime - began
        await worker.stop()
        return (message,elapsed)
    }

    static func main() async throws {
        var failed = 0
        func check(_ name: String, _ pass: Bool, _ detail: String) {
            print(pass ? "PASS" : "FAIL",name,detail)
            if !pass { failed += 1 }
        }
        let ok = #"printf '%s\n' '{"jsonrpc":"2.0","id":2,"result":{"ok":true}}'"#
        let control = try await failure(ok,timeout:5)
        check("control reply accepted",control.0 == "accepted",control.0)
        let stale = try await failure(#"printf '%s\n' '{"jsonrpc":"2.0","id":1,"result":{"ok":true}}'"#,timeout:5)
        check("stale response ID refused",stale.0 == "Unexpected engine response ID.",stale.0)
        let cut = try await failure(#"printf '%s' '{"jsonrpc":"2.0","id":2,"res'"#,timeout:5)
        check("incomplete response refused",cut.0.hasPrefix("Engine stopped"),cut.0)
        let empty = try await failure(#"printf '%s\n' '{"jsonrpc":"2.0","id":2}'"#,timeout:5)
        check("missing result refused",empty.0 == "Missing engine result.",empty.0)
        let gone = try await failure("exit 0",timeout:5,reads:false)
        check("write to an exited worker refused",gone.0 != "accepted" && gone.1 < 2,gone.0)
        // An interruption without a request in flight must leave the loaded worker usable.
        let calm = try bundle(ok)
        let idle = Worker(calm,timeout:5)
        _ = try await idle.start()
        idle.interrupt()
        let served: Reply? = try? await idle.request("model.run",[:])
        check("interrupting an idle worker keeps it loaded",served?.ok == true,"")
        await idle.stop()
        try? FileManager.default.removeItem(at:calm.deletingLastPathComponent().deletingLastPathComponent())
        let slow = try await failure("exec sleep 6",timeout:1)
        check("timeout names itself",slow.0.contains("did not answer") && slow.1 < 3,"\(slow.0) after \(slow.1)s")

        // Reading a checkpoint has its own, longer limit. Later requests keep the short one.
        let heavy = try bundle("exec sleep 6",loading:2)
        let patient = Worker(heavy,timeout:1,loadTimeout:10)
        let ready = try? await patient.start()
        var late = ""
        do { let _: Reply = try await patient.request("model.run",[:]) } catch let error as RPCError { late = error.message }
        check("a slow load is allowed and a slow answer is not",ready != nil && late.contains("within 1 s"),late)
        let hurried = Worker(heavy,timeout:5,loadTimeout:1)
        var refusal = ""
        do { _ = try await hurried.start() } catch let error as RPCError { refusal = error.message }
        check("a load over its limit names the limit",refusal.contains("within 1 s"),refusal)
        try? FileManager.default.removeItem(at:heavy.deletingLastPathComponent().deletingLastPathComponent())

        // A refusal while loading says why. Only an unknown form is blamed on the engine version.
        func refused(_ said: String) async throws -> String {
            let cli = try bundle("exit 0")
            defer { try? FileManager.default.removeItem(at:cli.deletingLastPathComponent().deletingLastPathComponent()) }
            let script = Data("#!/bin/bash\necho '\(said)' >&2\nexit 1\n".utf8)
            try script.write(to:cli)
            let file = cli.deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("Resources/worker.json")
            var pins = try JSONSerialization.jsonObject(with:Data(contentsOf:file)) as! [String:Any]
            pins["binary"] = hex(script)
            try JSONSerialization.data(withJSONObject:pins).write(to:file)
            do { _ = try await Worker(cli,timeout:5).start() } catch let error as RPCError { return error.message } catch { return "\(error)" }
            return "accepted"
        }
        let newer = try await refused("qlm: config.x: policy is not admitted to a v3 checkpoint")
        check("an unknown form names the engine version",newer.contains("different engine version") && newer.contains("config.x"),newer)
        let missing = try await refused("qlm: vocab.txt: No such file or directory")
        check("a missing file is not blamed on the version",!missing.contains("version") && missing.contains("vocab.txt"),missing)

        // Stop must end a request in flight. It cannot wait for the reply.
        let cli = try bundle("exec sleep 6")
        let worker = Worker(cli,timeout:5)
        _ = try await worker.start()
        let began = ProcessInfo.processInfo.systemUptime
        let job = Task { try await worker.cancellable { let _: Reply = try await worker.request("model.run",[:]) } }
        try await Task.sleep(nanoseconds:300_000_000)
        job.cancel()
        let outcome = await job.result
        let elapsed = ProcessInfo.processInfo.systemUptime - began
        var cancelled = false
        if case .failure(let error) = outcome { cancelled = error is CancellationError }
        check("stop ends a request in flight",elapsed < 2 && cancelled,"after \(elapsed)s \(outcome)")
        let again = try? await worker.start()
        check("worker restarts after stop",again != nil,"")
        await worker.stop()
        try? FileManager.default.removeItem(at:cli.deletingLastPathComponent().deletingLastPathComponent())

        // A request cancelled while it waits for the actor is never sent or answered.
        let hold = try bundle("sleep 1; " + ok)
        let shared = Worker(hold,timeout:5)
        _ = try await shared.start()
        let first = Task { let r: Reply = try await shared.request("model.run",[:]); return r.ok }
        try await Task.sleep(nanoseconds:200_000_000)
        let queued = Task { let _: Reply = try await shared.request("model.run",[:]) }
        try await Task.sleep(nanoseconds:200_000_000)
        queued.cancel()
        let answered = try? await first.value
        var dropped = false
        if case .failure(let error) = await queued.result { dropped = error is CancellationError }
        check("queued request cancelled before it is sent",dropped && answered == true,"")
        await shared.stop()
        try? FileManager.default.removeItem(at:hold.deletingLastPathComponent().deletingLastPathComponent())

        let draws = Sampling(temperature:0.8,seed:0).uniforms(64)
        check("random numbers follow SplitMix64 and continue after a skip",
              draws[0] == Double(UInt64(0xE220A8397B1DCDAF) >> 11) * 0x1p-53 && draws.allSatisfy { (0..<1).contains($0) }
              && Sampling(temperature:0.8,seed:0,skip:5).uniforms(3) == Array(draws[5..<8]),"\(draws[0])")
        check("sampling settings must match the request",Sampling.matches(NSNull(),nil) && !Sampling.matches(NSNull(),Sampling(temperature:0.8,seed:1))
              && Sampling.matches(["temperature":0.8,"top":40] as [String:Any],Sampling(temperature:0.8,seed:1))
              && !Sampling.matches(["temperature":0.7,"top":40] as [String:Any],Sampling(temperature:0.8,seed:1)),"")

        // Checkpoint discovery reads manifests only.
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("qlm-scan-" + UUID().uuidString)
        func place(_ path: String, _ manifest: String, age: TimeInterval) throws {
            let folder = root.appendingPathComponent(path)
            try FileManager.default.createDirectory(at:folder,withIntermediateDirectories:true)
            let file = folder.appendingPathComponent("manifest.json")
            try Data(manifest.utf8).write(to:file)
            try FileManager.default.setAttributes([.modificationDate:Date(timeIntervalSinceNow:-age)],ofItemAtPath:file.path)
        }
        try place("old/weights",#"{"checkpoint_id":"a","vocab":{},"provenance":{"hashes":{"engine":"e","config":"c","population":"p"},"model":{"readout":{"converged":true}}}}"#,age:60)
        try place("new",#"{"checkpoint_id":"b","vocab":{},"provenance":{"model":{"readout":{"converged":false},"mixture":{"converged":true}}}}"#,age:1)
        try place("label",#"{"checkpoint_id":"d","vocab":{},"provenance":{"model":{"note":"readout not converged"}}}"#,age:30)
        try place("mixture",#"{"checkpoint_id":"m","vocab":{},"provenance":{"model":{"mixture":{"converged":true}}}}"#,age:90)
        try place("partial","{",age:0)
        let list = CheckpointFolder.scan(root)
        check("checkpoints listed newest first",list.map(\.name) == ["new","label","old/weights","mixture"],"\(list.map(\.name))")
        check("convergence and hashes as recorded",list.map(\.fitLabel) == ["model.readout NOT CONVERGED · model.mixture converged",
              "model.note NOT CONVERGED · readout convergence not recorded","model.readout converged","model.mixture converged · readout convergence not recorded"]
              && list.map(\.converged) == [false,false,true,false] && list[2].population == "p" && list.first?.engine == nil,"\(list.map(\.fitLabel))")
        check("a chosen checkpoint directory lists itself",CheckpointFolder.scan(root.appendingPathComponent("new")).map(\.checkpoint) == ["b"],"")
        let written = "Labelled experiment.\n**Not** the final model."
        try Data(written.utf8).write(to:root.appendingPathComponent("new.note.txt"))
        try Data(repeating:65,count:5000).write(to:root.appendingPathComponent("label.note.txt"))
        let notes = Dictionary(CheckpointFolder.scan(root).map { ($0.name,$0.note) },uniquingKeysWith:{ a,_ in a })
        check("a note is shown as written, and only when present",notes["new"] == written && notes["mixture"] == .some(nil)
              && notes["label"]??.hasPrefix("The note beside") == true,"\(notes)")
        try? FileManager.default.removeItem(at:root)

        // Reads come from the engine's fields only, with namesakes kept apart by node.
        let words = ["tom","apple","pear"]
        let fixture: [String:Any] = ["tokens":[[1,0],[2,1],[3,0],[4,2]],"reads":[],"uncovered_steps":[["step":"slots"]],
            "refused":[["family":"story","reason":"not_at_position"]],
            "decisions":[["family":"copy","step":"copy","terms":["places":[["node":1,"successor":2,"weight":0.2],["node":3,"successor":4,"weight":0.8]]]]]]
        let encoded = try JSONSerialization.data(withJSONObject:fixture)
        let copied = try JSONSerialization.jsonObject(with:encoded) as! [String:Any]
        let copy = try TurnReads(evidence:copied,links:nil,words:words,end:3)
        let rows = copy.reads.first?.pointers ?? []
        check("copy read keeps namesakes apart",rows.map(\.node) == [3,1] && rows.map { $0.next?.word } == ["pear","apple"] && !copy.removable,"")
        check("absent and unitemised reads are named",copy.unavailable.contains("Story read: not available for this prediction.")
              && copy.unavailable.contains("slots ran, but the engine does not itemise it.")
              && copy.unavailable.contains("Occurrence read: not available for this prediction."),"\(copy.unavailable)")
        var dangling = copied
        dangling["tokens"] = [[1,0]]
        check("a read of an unknown node is refused",(try? TurnReads(evidence:dangling,links:nil,words:words,end:3)) == nil,"")
        let reusing = try JSONSerialization.data(withJSONObject:["tokens":[[1,0],[2,1],[3,0]],"reads":[],"uncovered_steps":[],"refused":[],
            "decisions":[["family":"operator","step":"occurrence_read","terms":["unresolved":[2],"candidates":[
                ["word":1,"witnesses":[2],"score":-3.0,"terms":[:]],["word":0,"witnesses":[1,3],"score":0.5,"terms":[:]]]]]]] as [String:Any])
        let reuse = try TurnReads(evidence:try JSONSerialization.jsonObject(with:reusing) as! [String:Any],links:[],
            identities:[["token":1,"attached":true],["token":3,"attached":true],["token":2,"attached":false]],words:words,end:3)
        let uses = reuse.reads.first?.pointers ?? []
        func operated(_ terms: [String:Any]) throws -> TurnReads {
            let data = try JSONSerialization.data(withJSONObject:["tokens":[[1,0],[2,1],[3,0]],"reads":[],"uncovered_steps":[],"refused":[],
                "decisions":[["family":"operator","step":"occurrence_read","terms":terms]]] as [String:Any])
            return try TurnReads(evidence:try JSONSerialization.jsonObject(with:data) as! [String:Any],links:[],words:words,end:3)
        }
        let fresh = try operated(["form":"new_words","unresolved":[] as [Int],"candidates":[["word":2,"terms":[:] as [String:Any]]],
            "this_sentence":[] as [Any],"earlier":[["word":0,"form":0,"witnesses":[1,3]]]])
        check("the new-word read names the words that counted, not amounts",fresh.reads.first?.name == "New-word read"
              && fresh.reads.first?.note.contains("In earlier sentences: tom #1 #3.") == true && fresh.reads.first?.pointers.isEmpty == true,"\(fresh.reads)")
        let odd = try operated(["form":"another","candidates":[["x":1]]])
        check("an unknown form is named, not guessed",odd.reads.first?.name == "occurrence_read" && odd.reads.first?.pointers.isEmpty == true
              && odd.reads.first?.note.contains("does not itemise") == true,"\(odd.reads)")
        check("reuse read lists words by score with every use",uses.map(\.word) == ["tom","apple"] && uses.first?.note == "also used at #3"
              && uses.map(\.link) == [.use(3),nil] && !reuse.unavailable.contains { $0.hasPrefix("Occurrence") },"\(uses)")
        if failed > 0 { print("\(failed) failed"); exit(1) }
        print("Transport failure checks passed.")
    }
}
