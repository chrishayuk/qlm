import Foundation

@main struct FoundationChecks {
    @MainActor static func main() async throws {
        let args = CommandLine.arguments
        let root = URL(fileURLWithPath:args[2]), data = URL(fileURLWithPath:args[3])
        try FileManager.default.createDirectory(at:root,withIntermediateDirectories:true)
        let client = WorkbenchCLI(cli:URL(fileURLWithPath:args[1]),root:root)
        let lexical = try await client.tokenize(text:"Café\tCafé\n茶 🐦", word:"flibberwock", stories:100, key:"un")
        precondition(lexical.words.map(\.start) == [0,6,12,16] && lexical.words.map(\.end) == [5,11,15,20])
        precondition(lexical.words[0].identity == lexical.words[1].identity)
        precondition(lexical.intervention.status == "restored" && lexical.intervention.before != lexical.intervention.withdrawn)
        let early = try await client.tokenize(text:"unhappiness", word:"bird", stories:1, key:"un")
        precondition(early.intervention.status == "unavailable" && early.spans.isEmpty)
        let overlap = try await client.tokenize(text:"unhappiness", word:"🐦", stories:100, key:"un")
        precondition(overlap.spans.contains { $0.form=="un" && $0.evidence.contributes })
        precondition(overlap.spans.contains { $0.form=="unhappiness" && !$0.evidence.contributes })
        let checks = overlap.audit?.witnesses ?? []
        precondition(checks.count == 10 && checks.filter { $0.candidate < $0.prior }.map(\.context) == ["found","found"])
        precondition(overlap.audit?.matched?.improved == 8 && overlap.evidence == "stated")
        precondition(overlap.sources.map(\.name) == ["history-0","history-1","history-2","history-3","prompt"])
        let trial = try await client.withoutSource("history-3", text:"In the garden the little", stories:100)
        let girl = { (r:SourceTrial.Reading) in r.proposals.first { $0.form == "girl" }?.probability ?? 0 }
        precondition(girl(trial.original) > 0.79 && girl(trial.withdrawn) < 0.72 && trial.original.pin != trial.withdrawn.pin)
        let unknown = try? await client.withoutSource("history-9", text:"In the garden the little", stories:100)
        precondition(unknown == nil)
        print("qlm-lexical tokenization PASS",lexical.pin)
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
        let prompts = try await client.compareRows(a,b,prompt:"Jo has a red",label:"Continuation")
        if b.info.capabilities.evidence_pair_version == 1 {
            let match = try await client.evidence(prompts,id:prompts.first.prediction.ranked[0])
            precondition(match.left.pin == a.id && match.right.pin == b.id)
            precondition(!match.truncated && match.matched_uses != nil)
            print("Revision evidence verified",match.matched_uses?.count ?? -1)
        }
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
        var baselines = [String:SuiteRun]()
        var firstModel:OpenModel?
        var measurements = [Measurement]()
        for (index,name) in ["100","1000","10000"].enumerated() {
            let model = try await client.open(folder.appendingPathComponent("Models/\(name).db"))
            precondition(model.id == Panel.pins[index])
            for entry in entries where entry.runnable {
                let input = entry.file.map { folder.appendingPathComponent("Suites/"+$0) }
                if entry.pinned {
                    precondition((try? entry.verifyInput(held)) == nil)
                }
                let (report,raw) = try await client.suite(entry,model:model,source:input)
                let example = report.cases[0]
                let run = SuiteRun(report:report,envelope:raw)
                if entry.id == "foundation.cap.v1" {
                    precondition(report.summary.scored == 0 && report.summary.accuracy == nil)
                    precondition(CaseFilter.unscored.includes(example,pair:nil) && !CaseFilter.miss.includes(example,pair:nil))
                }
                if entry.id == "foundation.arithmetic.v1" {
                    precondition(report.summary.known == 0 && report.summary.scored == 1000)
                    precondition(CaseFilter.absent.includes(example,pair:nil) && CaseFilter.miss.includes(example,pair:nil))
                }
                if let baseline = baselines[entry.id],let a = firstModel {
                    let paired = try await client.compareSuites(baseline,run,model:model)
                    precondition(paired.comparison.cases.count == report.summary.total)
                    let original = baseline.report.cases[0]
                    let pins = (original.row_pin,example.row_pin)
                    let both = try await client.compareRows(a,model,prompt:example.prompt,label:example.id,target:example.gold_id,pins:pins)
                    precondition(both.first.prediction.row_pin == original.row_pin && both.second.prediction.row_pin == example.row_pin)
                    if name == "1000" && entry.id == "foundation.cap.v1" {
                        do {
                            _ = try await client.compareRows(a,model,prompt:example.prompt+" x",label:example.id,pins:pins)
                            fatalError("Stale paired prompt accepted")
                        } catch is RPCError {}
                    }
                    print("Matched suite",entry.id,name,paired.comparison.cases.count,paired.comparison.unscored)
                } else {
                    baselines[entry.id] = run
                    firstModel = model
                }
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
                if model.info.capabilities.position_version == 1 && old.model.info.stories == 100 {
                    guard let change = cmp.positions.first(where:{ $0.delta > 0 && $0.outcome != 0 }),
                          let unknown = cmp.positions.first(where:{ $0.outcome == 0 && $0.delta < 0 }) else { fatalError() }
                    let chosen = name == "1000" ? unknown:change
                    let l = try await client.position(chosen,point:old,held:held,expected:chosen.before)
                    let r = try await client.position(chosen,point:measured,held:held,expected:chosen.after)
                    precondition(l.prompt.utf8.elementsEqual(r.prompt.utf8) && l.unknown == r.unknown)
                    _ = try await client.compareRows(old.model,model,prompt:l.prompt,label:"Position",target:l.outcome,pins:(l.row_pin,r.row_pin))
                    print("Position pair verified",name,l.story,l.line,l.slot,l.unknown)
                }
            }
            measurements.append(measured)
            if name == "10000" {
                if model.info.capabilities.curve_version == 1 {
                    let curve = try await client.efficiency(measurements)
                    precondition(curve?.pairs.count == 2 && curve?.pairs.first?.full_top1_credit_gained == 1428)
                    print("PASS matched efficiency and strict credit changes")
                }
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
