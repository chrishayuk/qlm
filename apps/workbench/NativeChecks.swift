import Foundation

@main struct NativeChecks {
    @MainActor static func main() async throws {
        let executable = URL(fileURLWithPath:CommandLine.arguments[1])
        if CommandLine.arguments.count == 5, CommandLine.arguments[2] == "--local" {
            try await localChecks(executable,URL(fileURLWithPath:CommandLine.arguments[3]),
                                  URL(fileURLWithPath:CommandLine.arguments[4]))
            return
        }
        try decoderChecks()
        try await localSmoke(executable)
        let lines = try PrefixBatch.prompts(" hi \r\n \nhi\nhi")
        precondition(lines == [" hi ", "hi", "hi"])
        for invalid in ["  ", String(repeating:"a\n",count:PrefixBatch.limit + 1),
                        String(repeating:"é",count:PreviewLimits.promptBytes)] {
            precondition((try? PrefixBatch.prompts(invalid)) == nil)
        }
        print("Prompt file limits passed.")
    }
}

extension NativeChecks {
    // The one row decoder: what it accepts, refuses and labels.
    static func decoderChecks() throws {
        let row: [String:Any] = ["ids":[1,2],"text":"b\n","prompt_ids":[0],
                                 "distribution":["log_probs":[-1.0,-2.0,-0.5],"vocab":["a","b"]]]
        let decoded = try RunRow(row)
        let words = decoded.vocabulary(local:["x","y","z"])
        precondition(words.end == 2 && words.label(1) == "b" && words.label(2) == Vocabulary.endLabel)
        precondition(words.label(7) == "#7" && words.marked("b\n") == "b" + Vocabulary.endLabel)
        let local = Vocabulary(sent:nil,local:["x","y"],localEnd:2)
        precondition(local.label(0) == "x" && local.label(2) == Vocabulary.endLabel)
        let none = Vocabulary(sent:nil,local:nil)
        precondition(none.label(3) == "#3" && none.end == nil && none.marked("a\nb") == "a\nb")
        for bad: [String:Any] in [["error":"refused"], ["ids":[5],"text":"","distribution":["log_probs":[0.0]]],
                                   ["ids":[0],"text":""], ["text":"","distribution":["log_probs":[0.0]]]] {
            precondition((try? RunRow(bad)) == nil)
        }
        do { _ = try RunRow(["error":"The engine refused this."]); fatalError("accepted an error row") }
        catch let e as RPCError { precondition(e.message == "The engine refused this.") }
        precondition(TranscriptPrompt.next(previousPrompt:nil,previousReply:nil,input:"hi") == "hi")
        precondition(TranscriptPrompt.next(previousPrompt:"a",previousReply:"",input:"c") == "a\nc")
        precondition(TranscriptPrompt.next(previousPrompt:"a",previousReply:"b\n",input:"c") == "a\nb\n\nc")
        // END is decided by id. A word spelled like the END label is a word, and without a
        // vocabulary END is unknown rather than absent.
        func frame(_ ids: [Int], _ vocab: [String]?) throws -> Frame {
            var row: [String:Any] = ["ids":ids,"text":"","prompt_ids":[0],"distribution":["log_probs":[-1.0,-2.0,-0.5]]]
            if let vocab { row["distribution"] = ["log_probs":[-1.0,-2.0,-0.5],"vocab":vocab] }
            return try ServedReply.frame(try RunRow(row),turn:0,words:nil,ms:0)
        }
        let spelled = try frame([0],[Vocabulary.endLabel,"b"])
        precondition(spelled.endID == 2 && !spelled.selectedEnd && !spelled.endUnknown)
        let ended = try frame([2],[Vocabulary.endLabel,"b"])
        precondition(ended.selectedEnd && !ended.endUnknown)
        let unknown = try frame([2],nil)
        precondition(unknown.endID == nil && !unknown.selectedEnd && unknown.endUnknown)
        print("Row decoder, labels, END by id and transcript prompt passed.")
    }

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
        // Remove each supporting link through the same path the Models page uses. Two names, each
        // with its own witness, so a lean towards one word cannot pass for both.
        let prefix = "Lily gave Tom the apple. Lily gave Sam the pear."
        for (name,object) in [("tom","apple"),("sam","pear")] {
            let prompt = prefix + " " + name.capitalized + " ate the"
            let original = try await worker.generate(input:prompt,prompt:prompt,limit:1)
            guard let read = original.reads.reads.first(where:{ $0.name == "Occurrence read" }),
                  let support = read.pointers.first(where:{ $0.word.lowercased() == name && $0.next?.word == object && $0.link != nil }),
                  let link = support.link else {
                throw RPCError(message:"Missing removable witness for \(name) → \(object).")
            }
            let effect = try await worker.removing(support,from:original)
            guard let answer = effect.changes.first(where:{ $0.label == object }), answer.after < answer.before else {
                throw RPCError(message:"Removing \(name) → \(object) did not lower \(object).")
            }
            // The edited request answers exactly as the CLI does for the same request.
            var params = Sampling.request(prompt,limit:1,ends:1,sampling:nil)
            params["edits"] = [link.edit]
            guard let served = try JSONSerialization.jsonObject(with:await worker.exchange("model.run",params)) as? [String:Any],
                  var row = served["result"] as? [String:Any] else { throw RPCError(message:"No removal row.") }
            // settings echoes the request over RPC only; it is a transport field.
            row["settings"] = nil
            let line = try cliRow(cli,local,params)
            guard try LocalTurn.canonical(row) == LocalTurn.canonical(line) else {
                let keys = Set(row.keys).union(line.keys).sorted().filter { k in
                    (try? LocalTurn.canonical([row[k] ?? NSNull()])) != (try? LocalTurn.canonical([line[k] ?? NSNull()]))
                }
                throw RPCError(message:"The removal row for \(name) → \(object) differs from the CLI in \(keys).")
            }
            let intact = try await worker.generate(input:prompt,prompt:prompt,limit:1)
            precondition(intact.digest == original.digest)
            print("Removed \(support.word) #\(support.node) → \(object):",answer.before,"→",answer.after,"· CLI parity · restored")
        }
        // The bare prefix: the engine reports a rule withheld after traversal.
        guard let bare = try JSONSerialization.jsonObject(with:await worker.exchange("model.run",Sampling.request(prefix,limit:1,ends:1,sampling:nil))) as? [String:Any],
              vetoed(bare["result"] as Any) else { throw RPCError(message:"No withheld rule on the bare prefix.") }
        print("Bare prefix reports a withheld rule.")
        let relation = prefix + " Tom ate the"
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
              longer.marked.components(separatedBy:Vocabulary.endLabel).count == 3 else { throw RPCError(message:"The second sentence differs.") }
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
        let request: [String:Any] = Sampling.request(turn.prompt,limit:turn.limit,ends:turn.ends,sampling:turn.sampling)
        let row = try cliRow(cli,model,request)
        let expected = try LocalTurn(input:turn.input,prompt:turn.prompt,limit:turn.limit,ends:turn.ends,sampling:turn.sampling,model:model,answer:row)
        guard turn.digest == expected.digest else { throw RPCError(message:"CLI answer differs.") }
    }

    // Any witness in the row with a rule withheld after traversal.
    static func vetoed(_ value: Any) -> Bool {
        if let object = value as? [String:Any] {
            if let v = object["veto"], !(v is NSNull) { return true }
            return object.values.contains { vetoed($0) }
        }
        if let array = value as? [Any] { return array.contains { vetoed($0) } }
        return false
    }

    static func cliRow(_ cli: URL, _ model: LocalCheckpoint, _ request: [String:Any]) throws -> [String:Any] {
        let task = Process(), input = Pipe(), output = Pipe()
        task.executableURL = cli
        task.arguments = ["run",model.directory.path,"--max-tokens",String(model.budget)]
        task.standardInput = input
        task.standardOutput = output
        try task.run()
        defer { if task.isRunning { task.terminate() } }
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
        return row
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

// Keep duplicate prompts and whitespace. Each nonblank line is a separate trial.
enum PrefixBatch {
    static let limit = 128
    static func prompts(_ input: String) throws -> [String] {
        guard input.utf8.count <= limit * (PreviewLimits.promptBytes + 2) else {
            throw RPCError(message:"Input exceeds the batch byte limit.")
        }
        let lines = input.split(whereSeparator: { $0.isNewline }).map(String.init)
            .filter { !$0.trimmingCharacters(in:.whitespaces).isEmpty }
        guard (1...limit).contains(lines.count) else {
            throw RPCError(message:"Enter between 1 and \(limit) nonblank lines.")
        }
        guard lines.allSatisfy({ $0.utf8.count <= PreviewLimits.promptBytes }) else {
            throw RPCError(message:"A prefix exceeds \(PreviewLimits.promptBytes) UTF-8 bytes.")
        }
        return lines
    }
}
