import SwiftUI

extension Lab {
    func runSuite(_ entry:Definition) {
        guard let model = current else { return }
        analysisRun = nil
        perform("Running \(entry.title)…") { [self] in
            let (report,raw) = try await cli.suite(entry,model:model,source:requireSource(entry))
            try Task.checkCancellation()
            guard selected == model.id else { throw failure("Stale model.") }
            try raw.write(to:cli.root.appendingPathComponent(entry.id+"-"+String(model.id.prefix(8))+"-"+UUID().uuidString+".suite"),options:.atomic)
            analysisRun = SuiteRun(report:report,envelope:raw)
            history()
            return "Saved \(entry.id) · \(report.summary.total) cases"
        }
    }
    func replaySuite(_ file:URL) {
        analysisRun = nil
        perform("Replaying the saved benchmark…") { [self] in
            struct Reply:Decodable { let result:SuiteReport }
            let raw = try bounded(file,limit:64_000_000)
            let saved = try JSONDecoder().decode(Reply.self,from:raw).result
            guard let model = models.first(where:{ $0.id == saved.pin }) else { throw failure("Open the recorded model.") }
            let list = try await cli.catalogue(model)
            guard let entry = list.first(where:{ $0.id == saved.protocol }) else { throw failure("Protocol unavailable.") }
            let (report,rerun) = try await cli.suite(entry,model:model,source:requireSource(entry))
            guard raw == rerun else { throw failure("The saved and current results differ.") }
            selected = model.id; definitions = list; analysisRun = SuiteRun(report:report,envelope:raw); page = .evaluation
            return "Exact benchmark replay · \(report.protocol)"
        }
    }
    func inspectCase(_ item:SuiteReport.Example) {
        guard let model = current, suite?.pin == selected else { return }
        inspection = nil; intervention = nil; dual = nil
        perform("Replaying case…") { [self] in
            let result = try await cli.inspect(model,prompt:item.prompt)
            guard result.prediction.row_pin == item.row_pin,model.id == selected else { throw failure("Case row did not replay.") }
            studyPrompt = item.prompt; inspection = result
            note = "\(suite?.protocol ?? "") · \(item.id) · expected \(item.expected)"
            page = .play
            return "Verified \(item.id) · expected \(item.expected)"
        }
    }
}

extension Lab {
    var alternatives:[OpenModel] {
        models.filter { $0.id != selected && $0.info.vocabulary_pin == current?.info.vocabulary_pin &&
            $0.info.engine == current?.info.engine && $0.info.version == current?.info.version }
    }
    var baseline:OpenModel? { alternatives.first { $0.id == comparisonPin } ?? alternatives.first }
    func compareSuite() {
        guard let model = current, let other = baseline, let currentRun = analysisRun,
              let definition = definitions.first(where:{ $0.id == currentRun.report.protocol }) else { return }
        caseComparison = nil
        perform("Replaying the same suite on \(other.pin.name)…") { [self] in
            let (report,data) = try await cli.suite(definition,model:other,source:requireSource(definition))
            let left = SuiteRun(report:report,envelope:data)
            let contrast = try await cli.compareSuites(left,currentRun,model:model)
            try Task.checkCancellation()
            guard selected == model.id, currentRun.report.report_sha256 == suite?.report_sha256,
                  other.id == baseline?.id else { throw failure("Stale comparison.") }
            viewFilter = .all; casePage = 0; viewQuery = ""
            caseComparison = contrast
            return "Paired by Runtime · \(other.pin.name) → \(model.pin.name)"
        }
    }
    func comparePrompt(_ example:SuiteReport.Example? = nil) {
        guard let a = baseline,let b = current else { return }
        let prior = example.flatMap { caseComparison?.originals[$0.id] }
        let pins = prior.flatMap { old in example.map { (old.row_pin,$0.row_pin) } }
        let prefix = example?.prompt ?? studyPrompt
        let title = example.map { "\($0.id) · expected \($0.expected)" } ?? "Current prompt"
        let original = inspection
        dual = nil
        perform("Opening both predictions…") { [self] in
            let pair = try await cli.compareRows(a,b,prompt:prefix,label:title,target:example?.gold_id,pins:pins)
            try Task.checkCancellation()
            guard selected == b.id, baseline?.id == a.id,
                  example != nil || prefix.utf8.elementsEqual(studyPrompt.utf8) else { throw failure("Stale comparison.") }
            if example == nil,let original,original.prediction.row_pin != pair.second.prediction.row_pin {
                throw failure("The selected draw did not replay.")
            }
            studyPrompt = prefix; dual = pair; focusOutcome = pair.target
            if example != nil { inspection = pair.second; note = title }
            page = .learning
            return "Two verified predictions · identical context"
        }
    }
}

extension Lab {
    func inspectChange(_ change:Comparison.Change,comparison:Comparison) {
        guard let a = measurements.first(where:{ $0.model.id == comparison.left }),
              let b = measurements.first(where:{ $0.model.id == comparison.right }),let held = panelURL else { return }
        dual = nil; inspection = nil; intervention = nil
        perform("Verifying the selected position on both models…") { [self] in
            let first = try await cli.position(change,point:a,held:held,expected:change.before)
            let second = try await cli.position(change,point:b,held:held,expected:change.after)
            guard first.prompt.utf8.elementsEqual(second.prompt.utf8),first.target.utf8.elementsEqual(second.target.utf8),
                  first.unknown == second.unknown else { throw failure("The target contexts differ.") }
            let label = "Story \(change.story+100) · line \(change.line) · position \(change.slot) · \(first.target)"
            let pair = try await cli.compareRows(a.model,b.model,prompt:first.prompt,label:label,target:change.outcome,
                                                 pins:(first.row_pin,second.row_pin))
            try Task.checkCancellation()
            selected = b.model.id; comparisonPin = a.model.id
            studyPrompt = first.prompt; inspection = pair.second; note = label
            dual = pair; positionDetails = [first,second]; focusOutcome = change.outcome
            page = .learning
            return "Verified context, target, mass and credits on both checkpoints"
        }
    }
    func align(_ pair:RowComparison,id:Int) {
        matchedUses = nil
        perform("Matching evidence on both revisions…") { [self] in
            let result = try await cli.evidence(pair,id:id)
            guard selected == pair.secondModel.id,dual?.firstModel.id == pair.firstModel.id,
                  pair.second.prefix.utf8.elementsEqual(studyPrompt.utf8) else { throw failure("Stale evidence selection.") }
            matchedUses = result
            return "Matched observation coordinates from Runtime"
        }
    }
}
