import SwiftUI

extension Lab {
    func runSuite(_ entry:Definition) {
        guard let model = current else { return }
        suite = nil
        perform("Running \(entry.title)…") { [self] in
            let (report,raw) = try await cli.suite(entry,model:model)
            try Task.checkCancellation()
            guard selected == model.id else { throw failure("Stale model.") }
            try raw.write(to:cli.root.appendingPathComponent(entry.id+"-"+String(model.id.prefix(8))+"-"+UUID().uuidString+".suite"),options:.atomic)
            suite = report
            history()
            return "Saved \(entry.id) · \(report.summary.total) cases"
        }
    }
    func replaySuite(_ file:URL) {
        suite = nil
        perform("Replaying the saved benchmark…") { [self] in
            struct Reply:Decodable { let result:SuiteReport }
            let raw = try bounded(file,limit:64_000_000)
            let saved = try JSONDecoder().decode(Reply.self,from:raw).result
            guard let model = models.first(where:{ $0.id == saved.pin }) else { throw failure("Open the recorded model.") }
            let list = try await cli.catalogue(model)
            guard let entry = list.first(where:{ $0.id == saved.protocol }) else { throw failure("Protocol unavailable.") }
            let (report,rerun) = try await cli.suite(entry,model:model)
            guard raw == rerun else { throw failure("The saved and current results differ.") }
            selected = model.id; definitions = list; suite = report; page = .evaluation
            return "Exact benchmark replay · \(report.protocol)"
        }
    }
    func inspectCase(_ item:SuiteReport.Example) {
        guard let model = current, suite?.pin == selected else { return }
        inspection = nil; intervention = nil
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

struct CatalogueView:View {
    @ObservedObject var lab:Lab
    @State private var query = ""
    @State private var ready = false
    @State private var page = 0
    var body:some View {
        let entries = lab.definitions
        let active = entries.filter(\.executable)
        let list = (active + entries.filter { !$0.executable }).filter {
            (!ready || $0.executable) && (query.isEmpty || ($0.title+" "+$0.id).localizedCaseInsensitiveContains(query))
        }
        HStack {
            Text("Benchmarks").font(.title2.bold())
            Text("\(active.count) executable · \(entries.count) definitions").foregroundStyle(.secondary)
            Spacer()
            Toggle("Available only",isOn:$ready).onChange(of:ready) { _,_ in page = 0 }
        }
        if let result = lab.suite {
            ResultView(lab:lab,report:result).id(result.report_sha256)
        }
        HStack {
            TextField("Search titles and protocols",text:$query).textFieldStyle(.roundedBorder).onChange(of:query) { _,_ in page = 0 }
            Text("\(list.count) matches")
            Button("Previous") { page -= 1 }.disabled(page == 0)
            Button("Next") { page += 1 }.disabled((page+1)*10 >= list.count)
        }
        ForEach(Array(list.dropFirst(page*10).prefix(10))) { entry in
            VStack(alignment:.leading,spacing:6) {
                HStack {
                    Label(entry.title,systemImage:entry.executable ? "checkmark.circle.fill":"archivebox")
                        .foregroundStyle(entry.executable ? Color.teal:Color.primary).font(.headline)
                    Spacer()
                    if entry.id == "foundation.next.v1" && entry.executable {
                        Button("Run TinyStories") { lab.runPanel(all:false) }
                    } else if entry.executable && SuiteReport.supported.contains(entry.id) {
                        Button("Run suite") { lab.runSuite(entry) }
                    }
                }
                Text(entry.id + "   ·   " + (entry.metric ?? "Scoring unspecified")).font(.callout).textSelection(.enabled)
                if let source = entry.reference?.original { Text("Adapted from \(source) · separate Foundation protocol").font(.caption) }
                if let score = entry.reference?.score { Text("Archived B2Y · \(score) · historical protocol only").bold() }
                if let reason = entry.reason { Text(reason).foregroundStyle(.secondary) }
                if let overlap = entry.overlap { Text(overlap).foregroundStyle(.orange) }
                if let source = entry.source { Text(source).font(.caption).foregroundStyle(.secondary) }
            }
            Divider()
        }
    }
}

struct ResultView:View {
    @ObservedObject var lab:Lab
    let report:SuiteReport
    @State private var page = 0
    @State private var misses = false
    var body:some View {
        let totals = report.summary
        let items = report.cases.filter { !misses || $0.hit == false }
        GroupBox {
            VStack(alignment:.leading,spacing:10) {
                HStack {
                    Text(report.protocol).bold()
                    Text(totals.accuracy.map { $0.formatted(.percent.precision(.fractionLength(2))) } ?? "No verdict")
                    Spacer()
                    Button("Close results") { lab.suite = nil }
                }
                Text("\(totals.hits) hits · \(totals.scored) scored · \(totals.known) known · \(totals.total) total")
                if let hits = totals.phrase_hits { Text("Phrase hits \(hits) · 82 ordinary prompts only · no candidate choice or END") }
                if totals.scored == 0 { Text("No eligible gold forms. Accuracy is undefined.").foregroundStyle(.orange) }
                if totals.known == 0 && totals.scored > 0 { Text("No exact gold forms in vocabulary. Missing answers count as misses.").foregroundStyle(.orange) }
                Text("Foundation protocol · population \(report.population_sha256.prefix(10)) · report \(report.report_sha256.prefix(10))").font(.caption)
                HStack {
                    Toggle("Misses",isOn:$misses).onChange(of:misses) { _,_ in page = 0 }
                    Spacer()
                    Button("Back") { page -= 1 }.disabled(page == 0)
                    Button("More cases") { page += 1 }.disabled((page+1)*5 >= items.count)
                }
                ForEach(Array(items.dropFirst(page*5).prefix(5))) { c in
                    Divider()
                    HStack {
                        VStack(alignment:.leading) {
                            Text("\(c.id) · \(c.hit.map { $0 ? "Hit":"Miss" } ?? "Unscored") · \(c.known ? "known":"unknown")").bold()
                            Text(c.prompt).lineLimit(2)
                            Text("Expected \(c.expected) · Generated \(c.actual.isEmpty ? "∅":c.actual)").textSelection(.enabled)
                            Text("Stop · \(c.stop)").font(.caption)
                            if let rank = c.rank,let mass = c.gold_mass { Text("Gold rank \(rank) · mass \(String(mass))") }
                            if let phrase = c.phrase_hit { Text(phrase ? "Phrase hit":"Phrase miss") }
                        }
                        Spacer()
                        Button("Inspect") { lab.inspectCase(c) }
                    }
                }
            }.padding(10)
        }
    }
}
