import Foundation

@main struct FoundationChecks {
    @MainActor static func main() async throws {
        let args = CommandLine.arguments
        let root = URL(fileURLWithPath:args[2]), data = URL(fileURLWithPath:args[3])
        try FileManager.default.createDirectory(at:root,withIntermediateDirectories:true)
        let client = WorkbenchCLI(cli:URL(fileURLWithPath:args[1]),root:root)
        let a = try await client.fit(data.appendingPathComponent("lesson.txt"))
        let b = try await client.fit(data.appendingPathComponent("append.txt"),parent:a)
        let original = try await client.open(a.url,pin:a.id)
        precondition(original.id == a.id && b.info.stories == 120 && a.info.stories == 100)
        let probe = try await client.inspect(a,prompt:"Jo has a blue kite . Jo has a",offset:100)
        let page = probe.prediction.evidence
        precondition(page.matched == 153 && page.admitted == 152 && page.excluded == 1)
        precondition(page.items.first?.admitted == false && page.items.first?.scope == "prompt")
        precondition(page.items.dropFirst().allSatisfy { $0.admitted })
        var thread = Conversation()
        let text = "Jo has a red"
        let first = try await client.turn(original,conversation:thread,text:text,count:4,seed:nil)
        try await client.verify(original,receipt:first.receipt)
        thread.messages.append(first)
        let second = try await client.turn(b,conversation:thread,text:"Ada has a blue",count:4,seed:7)
        precondition(second.result.request.history.isEmpty)
        thread.completion = false
        let next = try await client.turn(b,conversation:thread,text:"Jo likes",count:4,seed:7)
        precondition(next.result.request.history == [first.history])
        thread.messages.append(next)
        let file = root.appendingPathComponent("thread.qlmchat")
        try thread.save(file)
        let reopened = try Conversation.load(file)
        try await client.verify(b,receipt:reopened.messages[1].receipt)
        let pick = try await client.word(a,receipt:first.receipt,index:1)
        let row = try await client.inspect(a,prompt:pick.prefix)
        precondition(row.prediction.row_pin == pick.prediction.row_pin && row.prediction.mass == pick.prediction.mass)
        let damaged = TurnReceipt(record:first.receipt.record+" ",sha256:first.receipt.sha256)
        precondition((try? damaged.read()) == nil)
        do { try await client.verify(b,receipt:first.receipt); fatalError("Cross-model replay accepted") }
        catch is RPCError {}
        let panel = try await client.evaluate(a,input:data.appendingPathComponent("held.txt"))
        let items = try await client.catalogue(a)
        let noMetric = Data(#"{"id":"frozen","title":"Frozen","executable":false,"reason":"Requires another protocol."}"#.utf8)
        let unavailable = try JSONDecoder().decode(Definition.self,from:noMetric)
        precondition(!unavailable.executable && unavailable.metric == nil)
        guard items.contains(where: { $0.id == panel.0.protocol && $0.executable }) else { throw failure("Executable benchmark absent.") }
        try await validate(client,a,b,panel.0,items,data,args)
        print("Foundation-only PASS",a.id,b.id,pick.prediction.row_pin,panel.0.targets,items.count)
    }

    @MainActor static func validate(_ client:WorkbenchCLI,_ a:OpenModel,_ b:OpenModel,_ score:Evaluation,
                                    _ entries:[Definition],_ data:URL,_ args:[String]) async throws {
        let local = try await client.inspect(a,prompt:"Jo has Jo",offset:50)
        let mixed = try await client.inspect(a,prompt:"Jo has Jo",offset:48)
        precondition(local.prediction.evidence.items.map(\.scope) == ["prompt"])
        precondition(mixed.prediction.evidence.items.map(\.scope) == ["historical","historical","prompt"])
        for item in mixed.prediction.evidence.items {
            precondition(item.target.label(item.scope).hasPrefix(item.scope == "prompt" ? "Prompt" : "Story"))
        }
        let null = try JSONDecoder().decode(Prediction.Evidence.Location.self,from:Data(#"{"story":null,"line":0,"slot":1}"#.utf8))
        precondition(null.label("prompt").hasPrefix("Prompt"))
        let lab = Lab()
        lab.models = [a,b]; lab.selected = a.id; lab.inspection = local
        lab.studyPrompt = "é"; precondition(lab.inspection == nil)
        lab.inspection = local; lab.studyPrompt = "e\u{301}"; precondition(lab.inspection == nil)
        lab.inspection = mixed; lab.selected = b.id; precondition(lab.inspection == nil)
        lab.inspection = mixed; lab.models = []
        let message = try await client.turn(a,conversation:Conversation(),text:"Jo",count:1,seed:nil)
        lab.inspectWord(message,index:0)
        precondition(lab.inspection == nil && !lab.problem.isEmpty)
        let file = data.appendingPathComponent("held.txt")
        let left = try await client.measure(a,input:file,nul:false)
        let right = try await client.measure(b,input:file,nul:false)
        let c = try await client.compare(left,right)
        precondition(c.positions.count == score.targets)
        for field in ["vocabulary_pin","population_sha256","protocol","engine","version"] {
            var altered = try object(right.original)
            altered[field] = String(repeating:"f",count:64)
            let raw = try jsonData(altered)
            let wrong = Measurement(score:try JSONDecoder().decode(Evaluation.self,from:raw),original:raw,elapsed:0,model:b,fileBytes:nil)
            do { try left.match(wrong); fatalError("Mismatched \(field) accepted") } catch is RPCError {}
        }
        do { _ = try await client.intervene(a,prefix:"Jo",expected:nil,isCase:false); fatalError("Historical edit accepted") }
        catch is RPCError {}
        let trial = try await client.intervene(b,prefix:"Jo has a red",expected:nil,isCase:false)
        precondition(trial.before.mass == trial.restored.mass && trial.before.pin != trial.restored.pin)
        print("PASS prompt and mixed scope, stale state, mismatched identities, joint restoration")
        guard args.count > 4 else { return }
        let folder = URL(fileURLWithPath:args[4])
        let held = folder.appendingPathComponent("Corpus/held")
        let prompt = try Panel.prompt(held)
        var measurements = [Measurement]()
        for (index,name) in ["100","1000","10000"].enumerated() {
            let model = try await client.open(folder.appendingPathComponent("Models/\(name).db"))
            precondition(model.id == Panel.pins[index])
            for entry in entries where entry.executable && SuiteReport.supported.contains(entry.id) {
                let (report,raw) = try await client.suite(entry,model:model)
                let example = report.cases[0]
                let row = try await client.inspect(model,prompt:example.prompt)
                precondition(row.prediction.row_pin == example.row_pin)
                try raw.write(to:client.root.appendingPathComponent("\(name)-\(entry.id).json"))
                print(name,entry.id,report.summary)
            }
            let measured = try await client.measure(model,input:held,nul:true)
            precondition(measured.score.targets == 16261 && measured.score.unknown == 2825)
            try measured.original.write(to:client.root.appendingPathComponent("\(name).score"))
            for old in measurements {
                let cmp = try await client.compare(old,measured)
                print("paired",old.model.info.stories,name,cmp.improved,cmp.degraded,cmp.unchanged)
            }
            measurements.append(measured)
            if name == "10000" {
                let replay = try await client.intervene(model,prefix:prompt,expected:nil,isCase:true)
                let sources = replay.before.evidence.items.filter { $0.definition == 103 }
                precondition(sources.count == 1 && sources[0].target.story == 7460 && sources[0].outcome == 111)
                let unchanged = try await client.open(model.url)
                precondition(unchanged.id == model.id)
                try replay.export().write(to:client.root.appendingPathComponent("case133.json"))
                print("Case 133 exact",replay.before.mass[177],replay.off.mass[177],replay.restored.mass[177])
            }
        }
    }
}
