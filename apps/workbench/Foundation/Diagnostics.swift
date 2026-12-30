import SwiftUI

struct BaselinePicker:View {
    @ObservedObject var lab:Lab
    var body:some View {
        if let baseline = lab.baseline {
            Picker("Baseline",selection:Binding(get:{ baseline.id },set:{ pin in
                lab.comparisonPin = pin; lab.caseComparison = nil; lab.dual = nil
                lab.viewFilter = .all; lab.casePage = 0
            })) {
                ForEach(lab.alternatives) { Text($0.pin.name).tag($0.id) }
            }.frame(maxWidth:315)
        } else {
            Text("Open another revision with the same vocabulary to compare.").foregroundStyle(.secondary)
        }
    }
}

struct CatalogueView:View {
    @ObservedObject var lab:Lab
    var body:some View {
        let entries = lab.definitions
        let active = entries.filter(\.executable)
        let list = (active + entries.filter { !$0.executable }).filter {
            (!lab.readyOnly || $0.executable) && (!lab.historical || $0.reference?.archived != nil)
            && (lab.suiteQuery.isEmpty || ($0.title+" "+$0.id).localizedCaseInsensitiveContains(lab.suiteQuery))
        }
        HStack {
            Text("Benchmarks").font(.title2.bold())
            Text("\(active.count) executable · \(entries.count) definitions").foregroundStyle(.secondary)
            Spacer()
            Picker("Show",selection:Binding<Int>(get:{ lab.historical ? 2 : lab.readyOnly ? 1 : 0 },set:{
                lab.historical = $0 == 2; lab.readyOnly = $0 == 1; lab.suitePage = 0
            })) {
                Text("All").tag(0); Text("Runnable").tag(1); Text("B2Y archive").tag(2)
            }.labelsHidden().pickerStyle(.segmented).frame(width:300)
        }
        if lab.historical {
            Text("December 21 · internal protocol. Different vocabularies and scoring rules prevent a valid score delta against Foundation.").foregroundStyle(.secondary)
        }
        HStack {
            TextField("Search titles and protocols",text:$lab.suiteQuery).textFieldStyle(.roundedBorder)
                .onChange(of:lab.suiteQuery) { _,_ in lab.suitePage = 0 }
            Text("\(list.count) matches")
            Button("Previous") { lab.suitePage -= 1 }.disabled(lab.suitePage == 0)
            Button("Next") { lab.suitePage += 1 }.disabled((lab.suitePage+1)*10 >= list.count)
        }
        ForEach(Array(list.dropFirst(lab.suitePage*10).prefix(10))) { entry in
            VStack(alignment:.leading,spacing:6) {
                HStack {
                    Label(entry.title,systemImage:entry.executable ? "checkmark.circle.fill":"archivebox")
                        .foregroundStyle(entry.executable ? Color.teal:Color.primary).font(.headline)
                    Spacer()
                    if entry.id == "foundation.next.v1" && entry.executable {
                        Button("Run TinyStories") { lab.runPanel(all:false) }
                    } else if entry.runnable {
                        Button(entry.pinned && lab.source(entry) == nil ? "Locate dataset…":"Run suite") { lab.runSuite(entry) }
                    } else if entry.executable { Text("Requires a different input contract") }
                }
                Text(entry.id + "   ·   " + (entry.metric ?? "Scoring unspecified")).font(.callout).textSelection(.enabled)
                if entry.pinned, let name = entry.file {
                    Text((lab.source(entry) == nil ? "Dataset required · ":"Local dataset · ")+name+" · fingerprint checked on run").font(.caption)
                }
                if let source = entry.reference?.original { Text("Adapted from \(source) · Foundation protocol").font(.caption) }
                if let record = entry.reference?.archived { ArchiveRecord(record:record) }
                if let reason = entry.reason { Text(reason).foregroundStyle(.secondary) }
                if let overlap = entry.overlap { Text(overlap).foregroundStyle(.orange) }
                if let source = entry.source { Text(source).font(.caption).foregroundStyle(.secondary) }
            }
            Divider()
        }
    }
}

struct ArchiveRecord:View {
    let record:Definition.Reference.Archived
    var body:some View {
        VStack(alignment:.leading,spacing:4) {
            Text("\(record.key ?? "Archived")   ·   \(record.score ?? "No score")   ·   \(record.items ?? "—") cases   ·   \(record.gold_oov ?? "—") gold OOV").bold()
            Text("Population \((record.population_sha ?? "—").prefix(12))   ·   Checkpoint \((record.checkpoint_id ?? "—").prefix(12))   ·   Harness \((record.harness_sha ?? "—").prefix(12))")
                .font(.caption.monospaced()).textSelection(.enabled)
        }
    }
}

struct ResultView:View {
    @ObservedObject var lab:Lab
    let report:SuiteReport
    var entry:Definition? { lab.definitions.first { $0.id == report.protocol } }
    var availableFilters:[CaseFilter] {
        CaseFilter.allCases.filter {
            (lab.caseComparison != nil || ![.changed,.regression,.improved].contains($0)) &&
            (report.summary.within_budget != nil || ![.unknownStop,.different,.overBudget].contains($0))
        }
    }
    var items:[SuiteReport.Example] {
        report.cases.filter {
            lab.viewFilter.includes($0,pair:lab.caseComparison?.changes[$0.id]) &&
            (lab.viewQuery.isEmpty || ($0.id+" "+$0.prompt+" "+$0.expected+" "+$0.actual).localizedCaseInsensitiveContains(lab.viewQuery))
        }
    }
    var body:some View {
        let totals = report.summary
        let filtered = items
        HStack {
            Text(entry?.title ?? report.protocol).font(.title2.bold())
            Spacer()
            Button("All benchmarks") { lab.analysisRun = nil }
        }
        HStack {
            metric("Accuracy",totals.accuracy.map { $0.formatted(.percent.precision(.fractionLength(2))) } ?? "No verdict")
            metric(report.coverageTitle,"\(totals.known) / \(totals.total)")
            if let within = totals.within_budget { metric("Within draw limit","\(within) / \(totals.total)") }
            metric("Scored","\(totals.scored) / \(totals.total)")
            metric("Hits",totals.scored == 0 ? "—":"\(totals.hits) / \(totals.scored)")
        }
        VStack(alignment:.leading,spacing:6) {
            Text(report.coverageDetail)
            Text("Acquisition and selection are unmeasured. A reachable answer can still be missed for either reason.").foregroundStyle(.secondary)
            if let n = totals.phrase_hits { Text("Phrase hits \(n) · candidate choice requires END, which this model lacks.") }
            if totals.scored == 0 { Text("No eligible answers. Accuracy is undefined.").foregroundStyle(.orange) }
            DisclosureGroup("Protocol and historical evidence") {
                VStack(alignment:.leading,spacing:5) {
                    Text(entry?.metric ?? report.protocol)
                    Text("\(report.protocol)   ·   Population \(report.population_sha256.prefix(12))   ·   Report \(report.report_sha256.prefix(12))").font(.caption.monospaced())
                    if let id = entry?.reference?.original {
                        Text("Related definition \(id). Differences in vocabulary and scoring prevent a matched historical comparison.")
                        if let record = lab.definitions.first(where:{ $0.id == id })?.reference?.archived {
                            ArchiveRecord(record:record)
                        }
                    }
                }.frame(maxWidth:.infinity,alignment:.leading).textSelection(.enabled)
            }
        }.font(.callout)
        HStack {
            BaselinePicker(lab:lab)
            if lab.baseline != nil { Button("Compare runs") { lab.compareSuite() }.buttonStyle(.borderedProminent) }
        }
        if let pair = lab.caseComparison?.comparison {
            Text("\(pair.improved) improved   ·   \(pair.degraded) regressed   ·   \(pair.unchanged) unchanged   ·   \(pair.unscored) unscored").bold()
        }
        HStack {
            Picker("Filter",selection:$lab.viewFilter) {
                ForEach(availableFilters,id:\.self) { Text($0.rawValue) }
            }.labelsHidden().frame(width:178).onChange(of:lab.viewFilter) { _,_ in lab.casePage = 0 }
            TextField("Find case, prompt or answer",text:$lab.viewQuery).textFieldStyle(.roundedBorder)
                .onChange(of:lab.viewQuery) { _,_ in lab.casePage = 0 }
            Text("\(filtered.count) cases")
            Button("Back") { lab.casePage -= 1 }.disabled(lab.casePage == 0)
            Button("Next") { lab.casePage += 1 }.disabled((lab.casePage+1)*6 >= filtered.count)
        }
        if filtered.isEmpty { Text("No cases match this filter.").foregroundStyle(.secondary) }
        ForEach(Array(filtered.dropFirst(lab.casePage*6).prefix(6))) { item in
            CaseDetail(lab:lab,report:report,item:item)
            Divider()
        }
    }
    func metric(_ label:String,_ value:String)->some View {
        VStack(alignment:.leading,spacing:5) {
            Text(label).foregroundStyle(.secondary)
            Text(value).font(.title2.bold()).monospacedDigit()
        }.frame(maxWidth:.infinity,alignment:.leading).padding(12)
            .background(Color.teal.opacity(0.09),in:RoundedRectangle(cornerRadius:12))
    }
}

struct CaseDetail:View {
    @ObservedObject var lab:Lab
    let report:SuiteReport
    let item:SuiteReport.Example
    var body:some View {
        let pair = lab.caseComparison?.changes[item.id]
        HStack(alignment:.top) {
            VStack(alignment:.leading,spacing:6) {
                Text("\(item.id) · \(item.hit.map { $0 ? "Hit":"Miss" } ?? "Unscored") · \(report.coverage(for:item))").bold()
                Text(item.prompt).lineLimit(3).textSelection(.enabled)
                Text("Expected \(item.expected) · Generated \(item.actual.isEmpty ? "∅":item.actual) · Stop \(item.stop)").textSelection(.enabled)
                if let rank = item.rank,let mass = item.gold_mass { Text("Gold rank \(rank) · mass \(String(mass))") }
                if let phrase = item.phrase_hit { Text(phrase ? "Phrase hit":"Phrase miss").font(.caption) }
                if let pair {
                    Text("Verdict \(pair.change) · first distribution \(pair.same_row ? "unchanged":"changed")").foregroundStyle(.teal)
                }
            }
            Spacer()
            VStack {
                Button("Inspect") { lab.inspectCase(item) }
                if pair != nil { Button("Both rows") { lab.comparePrompt(item) } }
            }
        }
    }
}
