import SwiftUI

enum Workspace:String,Identifiable {
    case chat = "Chat", play = "Playground", models = "Models", training = "Training"
    case evaluation = "Evaluation", graph = "Graph", notebook = "Experiments", history = "History"
    var id:String { rawValue }
    var symbol:String {
        switch self {
        case .chat:return "bubble.left.and.bubble.right"
        case .play:return "play.circle"
        case .models:return "cube"
        case .training:return "chart.line.uptrend.xyaxis"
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
                            .appendingPathComponent("QLM Workbench Foundation"))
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
        didSet { if oldValue != selected { inspection = nil; definitions = []; note = "" } }
    }
    @Published var inspection:Inspection?
    @Published var studyPrompt = "Jo has a red" {
        didSet { if !studyPrompt.utf8.elementsEqual(oldValue.utf8) { inspection = nil; note = "" } }
    }
    @Published var status = ""
    @Published var problem = ""
    @Published var note = ""
    @Published var job:Task<Void,Never>?
    @Published var saved = [URL]()
    @Published var panels = [Evaluation]()
    @Published var definitions = [Definition]()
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
            } else {
                let sample = Bundle.main.bundleURL.deletingLastPathComponent().appendingPathComponent("Models")
                for name in ["lesson","100","1000","10000"] {
                    let url = sample.appendingPathComponent(name+".db")
                    if FileManager.default.fileExists(atPath:url.path) {
                        do { try remember(await cli.open(url)) }
                        catch is CancellationError { throw CancellationError() }
                        catch { problem = error.localizedDescription }
                    }
                }
                selected = models.first(where:{ $0.url.lastPathComponent == "100.db" })?.id ?? models.first?.id ?? ""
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
        if !next { inspection = nil }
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
            let (score,data) = try await cli.evaluate(model,input:input ?? fixture("held"))
            try data.write(to:cli.root.appendingPathComponent(UUID().uuidString+".score"),options:.atomic)
            history()
            return "\(score.targets) targets · saved report for \(score.pin.prefix(8))"
        }
    }
    func catalogue() {
        guard let model = current else { return }
        definitions = []
        perform("Reading catalogue…") { [self] in
            definitions = try await cli.catalogue(model)
            return "\(definitions.count) definitions from Runtime"
        }
    }
    func history() {
        let local = files(cli.root).sorted { $0.modified > $1.modified }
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
