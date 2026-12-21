import Foundation

@main struct NativeChecks {
    @MainActor static func main() async throws {
        let executable = URL(fileURLWithPath:CommandLine.arguments[1])
        if CommandLine.arguments.count == 5, CommandLine.arguments[2] == "--local" {
            try await localChecks(executable,URL(fileURLWithPath:CommandLine.arguments[3]),
                                  URL(fileURLWithPath:CommandLine.arguments[4]))
            return
        }
        try await localSmoke(executable)
        let lane = Lane(readerURL:executable)
        try await lane.start(chatModels[0])
        print(lane.identity)
        let lines = try PrefixBatch.prompts(" hi \r\n \nhi\nhi")
        precondition(lines == [" hi ", "hi", "hi"])
        for invalid in ["  ", String(repeating:"a\n",count:PrefixBatch.limit + 1),
                        String(repeating:"é",count:PreviewLimits.promptBytes)] {
            precondition((try? PrefixBatch.prompts(invalid)) == nil)
        }
        let greeting = try await DEL4Read.next("hi",turn:0,worker:lane.worker)
        precondition(greeting.selectedEnd && greeting.answer == "〈end〉")
        try await parity(executable,lane.worker,"hi",nil)
        print("END, CLI parity and prefix limits passed.")
        let prefix = "Lily gave Tom the apple. Lily gave Sam the pear."
        for (name, answer) in [("Tom","apple"),("Sam","pear")] {
            let prompt = prefix + " " + name + " ate the"
            try await lane.play(Action(mode:"Continue",text:prompt,limit:1),history:[])
            guard let f = lane.frame, f.answer == answer, !f.selectedEnd, let generated = f.generatedID else {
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
        if CommandLine.arguments.count == 3 {
            let input = try String(contentsOfFile:CommandLine.arguments[2],encoding:.utf8)
            let prompts = try PrefixBatch.prompts(input)
            var ends = 0
            for (index,prompt) in prompts.enumerated() {
                let frame = try await DEL4Read.next(prompt,turn:index,worker:lane.worker)
                if frame.selectedEnd { ends += 1 }
                try await parity(executable,lane.worker,prompt,nil)
            }
            print("CLI parity passed for \(prompts.count) prefixes. END first \(ends)/\(prompts.count).")
        }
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
    static func parity(_ cli: URL, _ worker: Worker, _ prompt: String, _ edge: Link?) async throws {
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
            guard let edge else { return }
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

extension NativeChecks {
    static func localSmoke(_ cli:URL) async throws {
        let folder = Pins.resources(cli).appendingPathComponent("model")
        let local = try LocalCheckpoint(folder,budget:64)
        let worker = Worker(cli,local:local)
        for (text,count) in [("hi",1),("Lily gave Tom the apple.",0),
                             ("Lily gave Tom the apple. Lily gave Sam the pear. Tom ate the",3)] {
            let turn = try await worker.generate(input:text,prompt:text,limit:count)
            try direct(cli,local,turn)
            if count == 1 { precondition(turn.firstEnd) }
            if count == 0 {
                precondition(turn.ids.isEmpty && !turn.firstEnd)
                precondition(LocalTurn.prompt(history:[turn],input:"Tom ate the") == text+"\nTom ate the")
            }
            if count == 3 { precondition(turn.ids.count > 1 && !turn.firstEnd) }
            await worker.stop()
            let cold = try await worker.generate(input:text,prompt:text,limit:count)
            precondition(cold.digest == turn.digest)
        }
        // Remove the supporting link through the same path the Models page uses.
        let relation = "Lily gave Tom the apple. Lily gave Sam the pear. Tom ate the"
        let original = try await worker.generate(input:relation,prompt:relation,limit:1)
        guard let read = original.reads.reads.first(where:{ $0.name == "Occurrence read" }),
              let support = read.pointers.first(where:{ $0.word.lowercased() == "tom" && $0.next?.word == "apple" && $0.link != nil }) else {
            throw RPCError(message:"Missing removable witness.")
        }
        let effect = try await worker.removing(support,from:original)
        guard let answer = effect.changes.first(where:{ $0.label == "apple" }), answer.after < answer.before else {
            throw RPCError(message:"The removal did not lower the supported answer.")
        }
        print("Removed \(support.word) #\(support.node) → apple:",answer.before,"→",answer.after,"reply",effect.text.debugDescription)
        let intact = try await worker.generate(input:relation,prompt:relation,limit:1)
        precondition(intact.digest == original.digest)
        // Later tokens: the engine's evidence for each, and the same step rebuilt from its input.
        let story = try await worker.generate(input:relation,prompt:relation,limit:8)
        precondition(story.ids.count > 2)
        for index in story.ids.indices {
            let step = try await worker.step(index,of:story)
            guard let basis = step.basis, basis.chosen?.id == story.ids[index] else {
                throw RPCError(message:"Token \(index + 1) was not reproduced.")
            }
            print("Token",index + 1,step.label.debugDescription,basis.chosen?.p ?? 0,"reads",step.reads.reads.map { "\($0.name) \($0.pointers.count)" })
        }
        // Two ENDs: a longer reply that starts with the same tokens, with both ENDs marked.
        let longer = try await worker.generate(input:relation,prompt:relation,limit:20,ends:2)
        guard longer.stopped, Array(longer.ids.prefix(story.ids.count)) == story.ids, longer.ids.count > story.ids.count,
              longer.marked.components(separatedBy:"〈end〉").count == 3 else { throw RPCError(message:"The second sentence differs.") }
        try direct(cli,local,longer)
        print("Two sentences:",longer.marked.debugDescription)
        // Sampled: the engine draws with the seeded numbers. The CLI, a repeat and every later token must agree.
        let draw = Sampling(temperature:0.8,seed:1)
        let drawn = try await worker.generate(input:relation,prompt:relation,limit:20,sampling:draw)
        try direct(cli,local,drawn)
        let repeated = try await worker.generate(input:relation,prompt:relation,limit:20,sampling:draw)
        guard repeated.digest == drawn.digest else { throw RPCError(message:"A seed did not repeat.") }
        for index in drawn.ids.indices {
            guard try await worker.step(index,of:drawn).basis?.ids.first == drawn.ids[index] else {
                throw RPCError(message:"Sampled token \(index + 1) was not reproduced.")
            }
        }
        var others = Set<Data>()
        for seed in 2...6 {
            others.insert(try await worker.generate(input:relation,prompt:relation,limit:20,sampling:Sampling(temperature:1.5,seed:seed)).digest)
        }
        guard others.count > 1 else { throw RPCError(message:"The seed has no effect.") }
        print("Sampled:",drawn.marked.debugDescription,"tokens",drawn.ids.count,"· distinct replies from 5 seeds",others.count)
        for (text,count) in [("hi",65),(String(repeating:"a",count:4097),1)] {
            do {
                _ = try await worker.generate(input:text,prompt:text,limit:count)
                fatalError("Local worker accepted an invalid request")
            } catch is RPCError {}
        }
        await worker.stop()
        print("Local checkpoint, observation, multi-token, END, limits, cold reload and CLI parity passed.")
    }

    // The CLI runs independently. The session number, RPC envelope and settings
    // are transport fields. Keep graph evidence, ordered IDs, traces and text.
    static func direct(_ cli: URL, _ model: LocalCheckpoint, _ turn: LocalTurn) throws {
        let task = Process(), input = Pipe(), output = Pipe()
        task.executableURL = cli
        task.arguments = ["run",model.directory.path,"--max-tokens",String(model.budget)]
        task.standardInput = input
        task.standardOutput = output
        try task.run()
        defer { if task.isRunning { task.terminate() } }
        let request: [String:Any] = Sampling.request(turn.prompt,limit:turn.limit,ends:turn.ends,sampling:turn.sampling)
        try input.fileHandleForWriting.write(contentsOf:LocalTurn.canonical(request) + Data([10]))
        try input.fileHandleForWriting.close()
        let lines = output.fileHandleForReading.readDataToEndOfFile().split(separator:10)
        task.waitUntilExit()
        guard task.terminationStatus == 0, lines.count == 2,
              let header = try JSONSerialization.jsonObject(with:lines[0]) as? [String:Any],
              header["checkpoint_id"] as? String == model.id,
              header["engine_revision"] as? String == (try Pins.read(cli)).engine,
              let row = try JSONSerialization.jsonObject(with:lines[1]) as? [String:Any] else {
            throw RPCError(message:"Local CLI failed.")
        }
        let expected = try LocalTurn(input:turn.input,prompt:turn.prompt,limit:turn.limit,ends:turn.ends,sampling:turn.sampling,model:model,answer:row)
        guard turn.digest == expected.digest else { throw RPCError(message:"CLI answer differs.") }
    }

    static func localChecks(_ cli: URL, _ directory: URL, _ fixtures: URL) async throws {
        let model = try LocalCheckpoint(directory,budget:256)
        let worker = Worker(cli,local:model)
        let info = try await worker.start()
        print("Local",info.checkpoint_id,info.engine_revision)
        func lines(_ file:String) throws -> [String] {
            try PrefixBatch.prompts(String(contentsOf:fixtures.appendingPathComponent(file),encoding:.utf8))
        }
        var previous = "", history = [LocalTurn](), samples = [LocalTurn]()
        var scored = 0, exact = 0, firstEnd = 0, abstention = 0, contextOnly = 0
        for line in try lines("chat.tsv") {
            let fields = line.components(separatedBy:"\t")
            guard fields.count == 3 else { throw RPCError(message:"Malformed chat fixture.") }
            if previous != fields[0] { history = []; previous = fields[0] }
            let input = fields[1], observe = fields[2] == "-"
            let prompt = LocalTurn.prompt(history:history,input:input)
            let turn = try await worker.generate(input:input,prompt:prompt,limit:observe ? 0 : 8)
            try direct(cli,model,turn)
            history.append(turn)
            samples.append(turn)
            print(previous,history.count,"unknown",turn.unknownPositions?.count as Any,"ids",turn.ids)
            if observe { contextOnly += 1; continue }
            if turn.firstEnd { firstEnd += 1 }
            // END does not establish deliberate abstention.
            if fields[2] == "<abstain>" { abstention += 1; continue }
            scored += 1
            if turn.text.trimmingCharacters(in:.whitespacesAndNewlines) == fields[2] { exact += 1 }
        }
        print("Context only",contextOnly,"END first",firstEnd,"of",scored+abstention,
              "answer exact",exact,"of",scored,"abstention unmeasured",abstention)
        let lexical = try lines("lexical.txt")
        guard lexical.count.isMultiple(of:2) else { throw RPCError(message:"Unpaired prompts.") }
        var pairs = [LocalTurn]()
        for input in lexical {
            let turn = try await worker.generate(input:input,prompt:input,limit:3)
            try direct(cli,model,turn)
            pairs.append(turn)
            samples.append(turn)
            if pairs.count == 2 {
                print("Equal input IDs",pairs[0].promptIDs == pairs[1].promptIDs,
                      "equal distributions",pairs[0].distributionDigest == pairs[1].distributionDigest)
                pairs = []
            }
        }
        await worker.stop()
        for turn in samples {
            let cold = try await worker.generate(input:turn.input,prompt:turn.prompt,limit:turn.limit,ends:turn.ends)
            guard cold.digest == turn.digest else { throw RPCError(message:"Cold reload changed a row.") }
        }
        print("Cold replay and CLI parity",samples.count)
        try await coverage(worker,lines("controls.tsv"))
        await worker.stop()
    }

    static func coverage(_ worker: Worker, _ rows: [String]) async throws {
        var labels = [String:LocalTurn]()
        for line in rows {
            let fields = line.components(separatedBy:"\t")
            guard fields.count == 4 else { throw RPCError(message:"Malformed synthetic control.") }
            let raw = fields[2], formatted = fields[3].replacingOccurrences(of:"\\n",with:"\n")
            let a = try await worker.generate(input:raw,prompt:raw,limit:0)
            let b = try await worker.generate(input:formatted,prompt:formatted,limit:0)
            let choices = fields[1].components(separatedBy:" ")
            var ids = Set<Int>()
            for label in choices {
                if labels[label] == nil {
                    labels[label] = try await worker.generate(input:label,prompt:label,limit:0)
                }
                if let t = labels[label], t.unknownPositions?.isEmpty == true, t.promptIDs.count == 1 {
                    ids.insert(t.promptIDs[0])
                }
            }
            print("Coverage",fields[0],"raw",a.unknownPositions?.count as Any,
                  "formatted",b.unknownPositions?.count as Any,"distinct single-ID labels",ids.count,"of",choices.count)
        }
    }
}
