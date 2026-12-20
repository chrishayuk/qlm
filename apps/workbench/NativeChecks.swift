import Foundation

@main struct NativeChecks {
    @MainActor static func main() async throws {
        let executable = URL(fileURLWithPath:CommandLine.arguments[1])
        let lane = Lane(readerURL:executable)
        try await lane.start(chatModels[0])
        print(lane.identity)
        let prefix = "Lily gave Tom the apple. Lily gave Sam the pear."
        for (name, answer) in [("Tom","apple"),("Sam","pear")] {
            let prompt = prefix + " " + name + " ate the"
            try await lane.play(Action(mode:"Continue",text:prompt,limit:1),history:[])
            guard let f = lane.frame, f.answer == answer, let generated = f.generatedID else {
                throw RPCError(message:"Unexpected prediction for \(name)")
            }
            print(f.answer, f.predictions[generated].p)
            guard let e = f.edges.first(where:{ f.nodes[$0.source].label == name && f.nodes[$0.target].label == answer }) else {
                throw RPCError(message:"Missing witness")
            }
            try await parity(executable, lane.worker, prompt, e)
            let edit = try await DEL4Read.next(prompt,turn:0,removing:[e.source,e.target],worker:lane.worker)
            precondition(!edit.edges.contains(e) && edit.predictions[generated].p != f.predictions[generated].p)
            let clean = try await DEL4Read.next(prompt,turn:0,worker:lane.worker)
            precondition(clean.predictions.map(\.p) == f.predictions.map(\.p))
            precondition(clean.answer == f.answer && clean.edges == f.edges && clean.decisions == f.decisions)
        }
        let veto = try await lane.worker.predict(prefix,removing:nil)
        precondition(veto.veto != nil)
        await lane.worker.stop()
        print("Chat, edits, restoration and veto passed.")
    }
}

extension Worker {
    func run(_ payload: Data) throws -> DEL4Read.Row {
        _ = try start()
        guard let params = try JSONSerialization.jsonObject(with: payload) as? [String:Any] else {
            throw RPCError(message:"Expected a run request.")
        }
        return try request("model.run",params)
    }

}

extension NativeChecks {
    static func parity(_ cli: URL, _ worker: Worker, _ prompt: String, _ edge: Link) async throws {
        let pins = try Pins.read(cli)
        var params: [String:Any] = ["prompt":prompt,"distribution":true,"max_tokens":1]
        for edited in [false,true] {
            let data = try JSONSerialization.data(withJSONObject:params)
            let row = try await worker.run(data)
            let task = Process(), input = Pipe(), output = Pipe()
            task.executableURL = cli
            task.arguments = ["run",Pins.resources(cli).appendingPathComponent("model").path,
                              "--max-tokens",String(pins.limit)]
            task.standardInput = input
            task.standardOutput = output
            try task.run()
            try input.fileHandleForWriting.write(contentsOf:data + Data([10]))
            try input.fileHandleForWriting.close()
            let lines = output.fileHandleForReading.readDataToEndOfFile().split(separator:10)
            task.waitUntilExit()
            guard task.terminationStatus == 0, lines.count == 2 else {
                throw RPCError(message:"CLI comparison failed")
            }
            let direct = try JSONDecoder().decode(DEL4Read.Row.self,from:Data(lines[1]))
            guard row == direct, row.error == nil, (row.interventions?.count ?? 0) == (edited ? 1 : 0)
            else { throw RPCError(message:"CLI and Workbench differ") }
            if edited { continue }
            let d = row.distribution
            let a = d.evidence.tokens[edge.source][0], b = d.evidence.tokens[edge.target][0]
            let link = d.links.first { $0[1] == a && $0[2] == b }!
            let change: [String:Any] = ["source":a,"old":b,"new":NSNull()]
            params["edits"] = [["distance":link[0],"changes":[change]]]
            params["sample"] = ["uniforms":[0.41]]
        }
        print("CLI parity passed for original and sampled intervention.")
    }
}
