import SwiftUI

enum Workspace:String,Identifiable {
    case chat = "Chat", play = "Playground", models = "Models", training = "Training"
    case tokenization = "Tokenization"
    case curves = "Learning curves", learning = "Learning Inspector"
    case evaluation = "Evaluation", graph = "Graph", notebook = "Experiments", history = "History"
    var id:String { rawValue }
    var symbol:String {
        switch self {
        case .chat:return "bubble.left.and.bubble.right"
        case .play:return "play.circle"
        case .models:return "cube"
        case .tokenization:return "text.viewfinder"
        case .training:return "chart.line.uptrend.xyaxis"
        case .learning:return "magnifyingglass.circle"
        case .curves:return "chart.xyaxis.line"
        case .evaluation:return "checklist"
        case .graph:return "point.3.connected.trianglepath.dotted"
        case .notebook:return "book.closed"
        case .history:return "clock"
        }
    }
}

extension URL {
    var modified:Date { (try? resourceValues(forKeys:[.contentModificationDateKey]).contentModificationDate) ?? .distantPast }
}

struct Observation:Codable {
    let pin,prefix:String
    let receipt:TurnReceipt?
    let index:Int?
    let data:Data
    let note:String
}

@MainActor final class Lab: ObservableObject {
    let cli = WorkbenchCLI(cli:Bundle.main.bundleURL.appendingPathComponent("Contents/MacOS/qlm"),
                           root:FileManager.default.urls(for:.applicationSupportDirectory,in:.userDomainMask)[0]
                            .appendingPathComponent(Bundle.main.object(forInfoDictionaryKey:"QLMReview") as? String ?? "QLM Workbench Foundation"))
    @Published var page = Workspace.chat
    @Published var threads = [Conversation]()
    @Published var conversation = Conversation()
    @Published var draft = ""
    @Published var temporary = false
    @Published var wordBudget = 12
    @Published var chatSeed = 42
    @Published var sample = false
    @Published var recentError = ""
    var previousChat:Conversation?
    var drafts = [UUID:String]()
    @Published var models = [OpenModel]()
    @Published var selected = "" {
        didSet { if oldValue != selected { inspection = nil; intervention = nil; dual = nil; analysisRun = nil; comparisonPin = ""; definitions = []; note = "" } }
    }
    @Published var inspection:Inspection?
    @Published var studyPrompt = "Jo has a red" {
        didSet { if !studyPrompt.utf8.elementsEqual(oldValue.utf8) { intervention = nil; dual = nil; inspection = nil; note = "" } }
    }
    @Published var status = ""
    @Published var problem = ""
    @Published var note = ""
    @Published var job:Task<Void,Never>?
    @Published var saved = [URL]()
    var inputs = [String:URL]()
    var datasets:URL { Bundle.main.bundleURL.deletingLastPathComponent().appendingPathComponent("Suites") }
    func source(_ entry:Definition) -> URL? {
        if let url = inputs[entry.id] { return url }
        guard entry.pinned,let filename = entry.file else { return nil }
        let url = datasets.appendingPathComponent(filename)
        return FileManager.default.fileExists(atPath:url.path) ? url : nil
    }
    func requireSource(_ entry:Definition) throws -> URL? {
        guard entry.pinned else { return nil }
        guard let url = source(entry) ?? choose("Locate "+(entry.file ?? "dataset")) else { throw CancellationError() }
        do { try entry.verifyInput(url) }
        catch { inputs[entry.id] = nil; throw error }
        inputs[entry.id] = url
        return url
    }
    @Published var suiteFiles = [URL]()
    @Published var panels = [Evaluation]()
    @Published var definitions = [Definition]()
    @Published var analysisRun:SuiteRun? {
        didSet { caseComparison = nil; viewFilter = .all; viewQuery = ""; casePage = 0 }
    }
    var suite:SuiteReport? { analysisRun?.report }
    @Published var caseComparison:SuiteContrast?
    @Published var viewFilter:CaseFilter = .all
    @Published var casePage = 0
    @Published var viewQuery = ""
    @Published var dual:RowComparison? {
        didSet { positionDetails = []; matchedUses = nil }
    }
    @Published var comparisonPin = ""
    @Published var focusOutcome:Int?
    @Published var positionDetails:[PositionReport] = []
    @Published var matchedUses:EvidencePair?
    @Published var curvePair = 2
    @Published var curveSearch = ""
    @Published var curvePage = 0
    @Published var curveGains = false
    @Published var suiteQuery = ""
    @Published var historical = false
    @Published var suitePage = 0
    @Published var readyOnly = false
    @Published var intervention:Intervention?
    @Published var efficiency:Efficiency?
    @Published var measurements = [Measurement]()
    @Published var pairs = [Comparison]()
    @Published var panelURL:URL?
    var bundled:URL { Bundle.main.bundleURL.deletingLastPathComponent().appendingPathComponent("Corpus/held") }
    var busy:Bool { job != nil }
    var current:OpenModel? { models.first { $0.id == selected } }
    var library:URL { cli.root.appendingPathComponent("Library.json") }
    struct Source:Codable { let url:URL; let pin:String }
    func choose(_ label:String) -> URL? {
        let panel = NSOpenPanel()
        panel.prompt = label
        return panel.runModal() == .OK ? panel.url : nil
    }
    func files(_ folder:URL) -> [URL] {
        (try? FileManager.default.contentsOfDirectory(at:folder,includingPropertiesForKeys:[.contentModificationDateKey])) ?? []
    }
    func fixture(_ name:String) throws -> URL {
        guard let url = Bundle.main.url(forResource:name,withExtension:"txt") else { throw failure("Example missing.") }
        return url
    }
    func perform(_ label:String,_ body:@escaping () async throws -> String) {
        guard !busy else { return }
        problem = ""
        status = label
        job = Task {
            defer { job = nil }
            do { status = try await body() }
            catch is CancellationError { status = "Stopped" }
            catch { status = "Stopped"; problem = error.localizedDescription }
        }
    }
    func remember(_ model:OpenModel) throws {
        var entries = [Source]()
        if FileManager.default.fileExists(atPath:library.path) {
            entries = try JSONDecoder().decode([Source].self,from:bounded(library,limit:1_000_000))
        }
        entries.removeAll { $0.pin == model.id }
        entries.insert(Source(url:model.url,pin:model.id),at:0)
        try JSONEncoder().encode(entries).write(to:library,options:.atomic)
        models.removeAll { $0.id == model.id }
        models.insert(model,at:0)
        selected = model.id
    }
    func start() {
        guard models.isEmpty else { return }
        perform("Checking local revisions…") { [self] in
            try FileManager.default.createDirectory(at:cli.conversations,withIntermediateDirectories:true)
            loadChats()
            history()
            if FileManager.default.fileExists(atPath:library.path) {
                let entries = try JSONDecoder().decode([Source].self,from:bounded(library,limit:1_000_000))
                var failures = 0
                for entry in entries.prefix(64) {
                    do { models.append(try await cli.open(entry.url,pin:entry.pin)) }
                    catch is CancellationError { throw CancellationError() }
                    catch { failures += 1 }
                }
                if failures > 0 { problem = "\(failures) revisions failed to reopen. Library preserved." }
                selected = models.first?.id ?? ""
            }
            do {
                let sample = Bundle.main.bundleURL.deletingLastPathComponent().appendingPathComponent("Models")
                for name in ["lesson","100","1000","10000"] {
                    let url = sample.appendingPathComponent(name+".db")
                    if FileManager.default.fileExists(atPath:url.path) {
                        do {
                            let found = try await cli.open(url)
                            if !models.contains(where:{ $0.id == found.id }) { models.append(found) }
                        }
                        catch is CancellationError { throw CancellationError() }
                        catch { problem = error.localizedDescription }
                    }
                }
                if selected.isEmpty { selected = models.first(where:{ $0.url.lastPathComponent == "100.db" })?.id ?? models.first?.id ?? "" }
            }
            return models.isEmpty ? "Open a model or train the example lesson." : "Foundation · \(models.count) verified revisions"
        }
    }
    func train(_ source:URL?,append:Bool = false) {
        let parent = append ? current : nil
        if append && parent == nil { return }
        perform(append ? "Appending…":"Learning…") { [self] in
            let input = try source ?? fixture(append ? "append":"lesson")
            let model = try await cli.fit(input,parent:parent)
            try remember(model)
            return "Saved and reopened \(model.pin.name) · \(model.info.tokens) tokens"
        }
    }
    func inspect(offset:Int = 0, next:Bool = false) {
        guard let model = current else { return }
        let prefix = studyPrompt, prior = next ? inspection : nil
        inspection = nil; intervention = nil; dual = nil
        perform("Reading the prediction…") { [self] in
            let result:Inspection
            if let receipt = prior?.receipt, let index = prior?.index {
                result = try await cli.word(model,receipt:receipt,index:index,offset:offset)
            } else { result = try await cli.inspect(model,prompt:prefix,offset:offset) }
            guard model.id == selected, prefix.utf8.elementsEqual(studyPrompt.utf8),
                  prior == nil || prior?.prediction.row_pin == result.prediction.row_pin else { throw failure("Stale selection.") }
            inspection = result
            return "Verified row \(result.prediction.row_pin.prefix(12))"
        }
    }
    func score(_ input:URL?) {
        guard let model = current else { return }
        perform("Evaluating…") { [self] in
            let measured = try await cli.measure(model,input:input ?? fixture("held"),nul:false)
            let score = measured.score, data = measured.original
            try data.write(to:cli.root.appendingPathComponent(UUID().uuidString+".score"),options:.atomic)
            history()
            return "\(score.targets) targets · \(score.bits.formatted()) bits · \(score.perplexity.formatted()) perplexity · saved for \(score.pin.prefix(8))"
        }
    }
    func catalogue() {
        guard let model = current else { return }
        definitions = []
        perform("Reading catalogue…") { [self] in
            let list = try await cli.catalogue(model)
            guard selected == model.id else { throw failure("Stale catalogue.") }
            definitions = list
            return "\(definitions.count) definitions from Runtime"
        }
    }
    func history() {
        let local = files(cli.root).sorted { $0.modified > $1.modified }
        suiteFiles = Array(local.filter { $0.pathExtension == "suite" }.prefix(40))
        saved = local.filter { $0.pathExtension == "observation" }
        panels = local.filter { $0.pathExtension == "score" }.prefix(16).compactMap {
            try? JSONDecoder().decode(Evaluation.self,from:bounded($0,limit:64_000_000))
        }
    }
    func save(_ row:Inspection) {
        guard !temporary else { return }
        do {
            let payload = Observation(pin:row.prediction.pin,prefix:row.prefix,receipt:row.receipt,index:row.index,data:row.raw,note:note)
            try JSONEncoder().encode(payload).write(to:cli.root.appendingPathComponent(UUID().uuidString+".observation"),options:.atomic)
            history()
            status = "Observation saved"
        } catch { problem = error.localizedDescription }
    }
    func replay(_ file:URL) {
        inspection = nil
        perform("Verifying observation…") { [self] in
            let item = try JSONDecoder().decode(Observation.self,from:bounded(file,limit:32_000_000))
            guard let model = models.first(where:{ $0.id == item.pin }) else { throw failure("Open the recorded pin.") }
            let nested = try object(item.data)
            let p = (nested["prediction"] as? Object) ?? nested
            guard let offset = (p["evidence"] as? Object)?["offset"] as? Int else { throw failure("Missing evidence offset.") }
            let result:Inspection
            if let receipt = item.receipt, let index = item.index {
                result = try await cli.word(model,receipt:receipt,index:index,offset:offset)
            } else { result = try await cli.inspect(model,prompt:item.prefix,offset:offset) }
            guard result.raw == item.data && result.prefix.utf8.elementsEqual(item.prefix.utf8) else { throw failure("Replay changed.") }
            selected = model.id
            studyPrompt = result.prefix
            inspection = result
            note = item.note
            page = .notebook
            return "Exact observation replayed"
        }
    }
}
extension Lab {
    func getPanel() -> URL? {
        if let panelURL { return panelURL }
        if FileManager.default.fileExists(atPath:bundled.path) { return bundled }
        return choose("Open TinyStories validation 100–199 (NUL)")
    }
    func runPanel(all:Bool) {
        guard let current, let input = getPanel() else { return }
        measurements = []; pairs = []; efficiency = nil
        perform("Checking validation data…") { [self] in
            let data = try Panel.verified(input)
            panelURL = input
            let set = all ? Panel.pins.compactMap { pin in models.first { $0.id == pin } } : [current]
            guard !all || set.count == 3 else { throw failure("Open the three original Foundation/2 TinyStories revisions first.") }
            let temp = cli.root.appendingPathComponent(UUID().uuidString)
            try data.write(to:temp,options:.atomic)
            defer { try? FileManager.default.removeItem(at:temp) }
            var results = [Measurement](), contrasts = [Comparison]()
            for model in set {
                try Task.checkCancellation()
                status = "Evaluating \(model.pin.name)…"
                let point = try await cli.measure(model,input:temp,nul:true)
                if let first = results.first { try first.match(point) }
                results.append(point)
            }
            if all {
                for (a,b) in [(0,1),(1,2),(0,2)] {
                    status = "Checking paired targets · \(a+1) → \(b+1)"
                    contrasts.append(try await cli.compare(results[a],results[b]))
                }
            }
            let curve = all ? try await cli.efficiency(results) : nil
            try Task.checkCancellation()
            for point in results {
                try point.original.write(to:cli.root.appendingPathComponent(UUID().uuidString+".score"),options:.atomic)
            }
            history()
            measurements = results; pairs = contrasts; efficiency = curve
            if all { page = .curves }
            if !all { return "TinyStories · \(results[0].score.bits.formatted()) bits · \(results[0].score.perplexity.formatted()) perplexity · saved" }
            return "TinyStories · \(results.count) revisions · \(results[0].score.targets) targets each"
        }
    }
    func investigate(sample:Bool) {
        let input = sample ? getPanel() : nil
        if sample && input == nil { return }
        guard let model = sample ? models.first(where:{ $0.id == Panel.pins.last }) : current else {
            problem = "Open the 10,000-story Foundation/2 checkpoint c285c171 for case 133."
            return
        }
        let expected = sample ? nil : inspection?.prediction.row_pin
        let prefix = studyPrompt
        intervention = nil
        perform("Checking the original, withdrawn and restored predictions on a private copy…") { [self] in
            let text = try input.map(Panel.prompt) ?? prefix
            let experiment = try await cli.intervene(model,prefix:text,expected:expected,isCase:sample)
            try Task.checkCancellation()
            if let input {
                panelURL = input
                selected = model.id; studyPrompt = text; inspection = nil; note = ""
            }
            guard selected == model.id, text.utf8.elementsEqual(studyPrompt.utf8) else { throw failure("Stale experiment.") }
            intervention = experiment
            page = .learning
            return "Verified exact restoration · original model unchanged"
        }
    }
    func openEvidence(_ item:Prediction.Evidence.Item) {
        guard let experiment = intervention,let model = current else { return }
        inspection = nil
        perform("Opening source…") { [self] in
            let row = try await cli.inspect(model,prompt:experiment.prefix,offset:item.index)
            guard row.prediction.row_pin == experiment.before.row_pin,selected == model.id,
                  row.prediction.evidence.items.first?.index == item.index,
                  studyPrompt.utf8.elementsEqual(row.prefix.utf8) else { throw failure("Stale evidence.") }
            inspection = row; page = .graph
            return "Verified source · witness \(item.index)"
        }
    }
    func exportTrial() {
        guard !temporary, let experiment = intervention else { return }
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "Intervention.json"
        guard panel.runModal() == .OK,let path = panel.url else { return }
        do { try experiment.export().write(to:path,options:.atomic); status = "Saved prompt and three complete public replies" }
        catch { problem = error.localizedDescription }
    }
}
