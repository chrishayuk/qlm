import SwiftUI
import UniformTypeIdentifiers

let chatModels = ["QLM engine"]
// Chats saved before Chat used the engine's API. They replay on the served model.
let legacyModels = ["Native occurrence model"]
let modes = ["Continue"]

struct Action: Codable, Equatable {
    let mode: String
    var text: String
    var stopped: Bool? = nil
    var limit: Int = 24
    var node: Int? = nil
    var slot: Int? = nil
    var target: Int? = nil

    var description: String {
        guard mode == "Edit" else { return text }
        let from = "#\(node ?? -1)"
        if let slot {
            return "\(from) slot/\(slot) → " + (text.isEmpty ? "removed" : text)
        }
        return "\(from) → \(text)"
    }
}

struct Experiment: Codable, Equatable {
    var model = chatModels[0]
    var other = "Off"
    var actions: [Action] = []

    var updated: Date? = Date()
    var id = UUID()
    var name: String?
    var pinned = false
    var archived = false
    var draft = ""
    // Display and search only. These strings never enter an engine request.
    var replies: [Int:String] = [:]
    // The checkpoint that produced the saved replies. Older chats did not record it.
    var checkpoint: String?

    func section(now: Date, calendar: Calendar) -> String {
        guard let updated, let days = calendar.dateComponents([.day],
            from:calendar.startOfDay(for:updated),to:calendar.startOfDay(for:now)).day else { return "Older" }
        switch days {
        case ...0: return "Today"
        case 1: return "Yesterday"
        case 2...7: return "Previous 7 Days"
        default: return "Older"
        }
    }

    var valid: Bool {
        (chatModels + legacyModels).contains(model) && other == "Off" &&
        actions.count <= 128 && actions.allSatisfy {
            $0.mode == "Continue" && (1...64).contains($0.limit) && $0.text.utf8.count <= PreviewLimits.promptBytes
        }
    }
}

extension Experiment {
    init(from decoder: Decoder) throws {
        let data = try decoder.container(keyedBy:CodingKeys.self)
        model = try data.decode(String.self,forKey:.model)
        other = try data.decode(String.self,forKey:.other)
        actions = try data.decode([Action].self,forKey:.actions)
        updated = try data.decodeIfPresent(Date.self,forKey:.updated)
        id = try data.decodeIfPresent(UUID.self,forKey:.id) ?? UUID()
        name = try data.decodeIfPresent(String.self,forKey:.name)
        pinned = try data.decodeIfPresent(Bool.self,forKey:.pinned) ?? false
        archived = try data.decodeIfPresent(Bool.self,forKey:.archived) ?? false
        draft = try data.decodeIfPresent(String.self,forKey:.draft) ?? ""
        replies = try data.decodeIfPresent([Int:String].self,forKey:.replies) ?? [:]
        checkpoint = try data.decodeIfPresent(String.self,forKey:.checkpoint)
    }
}

struct Notebook: FileDocument, Codable, Equatable {
    static var readableContentTypes: [UTType] { [.init(exportedAs: "uk.chrishay.qlmpreview", conformingTo: .json)] }
    var chats = [Experiment()]
    var active = 0

    mutating func startConversation() {
        let current = chats[active]
        chats.append(Experiment(model:current.model, other:current.other))
        active = chats.count - 1
    }

    mutating func deleteChat(_ id: UUID) {
        guard let index = chats.firstIndex(where: { $0.id == id }) else { return }
        let removed = chats.remove(at:index)
        if chats.isEmpty {
            chats = [Experiment(model:removed.model,other:removed.other)]
            active = 0
        } else if index < active {
            active -= 1
        } else if index == active {
            active = 0
            selectVisible()
        }
    }

    init() {}
    init(data: Data) throws {
        guard data.count <= 64_000_000 else { throw CocoaError(.fileReadTooLarge) }
        let decoder = JSONDecoder()
        if let book = try? decoder.decode(Self.self,from:data) {
            self = book
        } else {
            chats = [try decoder.decode(Experiment.self,from:data)]
        }
        guard chats.indices.contains(active), !chats[active].archived, Set(chats.map(\.id)).count == chats.count, chats.allSatisfy(\.valid) else {
            throw CocoaError(.fileReadCorruptFile)
        }
    }
    init(configuration: ReadConfiguration) throws {
        try self.init(data:configuration.file.regularFileContents ?? Data())
    }
    func encoded() throws -> Data {
        let data = try chats.count == 1 ? JSONEncoder().encode(chats[0]) : JSONEncoder().encode(self)
        guard data.count <= 64_000_000 else { throw CocoaError(.fileWriteOutOfSpace) }
        return data
    }
    func fileWrapper(configuration: WriteConfiguration) throws -> FileWrapper {
        FileWrapper(regularFileWithContents:try encoded())
    }
}

struct Vertex: Codable, Identifiable {
    let id: Int
    let label, kind, origin, status: String
    let editable: Bool
}
struct Link: Codable, Hashable {
    let source, target: Int
    let kind: String
    let weight: Double
    func touches(_ n: Int) -> Bool { source == n || target == n }
}
struct Score: Codable {
    let label: String
    let p: Double
}
struct Computation: Codable {
    let expression, inputs: String
    let paths, values: [Score]
    let count: Int
    let gate: Double
    let probability: Double?
    var caption: String {
        let score = probability.map { String(format:" · %.2f%%", $0*100) } ?? ""
        return "Computed · " + expression + score
    }
}
struct ReadTerm: Codable {
    let node: Int
    let label: String
    let weight, score: Double
}
struct ReadEvidence: Codable {
    let source: String
    let terms: [ReadTerm]
    let total: Int
}
struct Frame: Codable {
    let attention: [ReadEvidence]?
    let used: Int?
    let step, answer, why, changes: String
    let decisions: [String]
    let predictions: [Score]
    let numeric: Computation?
    let emitted, generatedID: Int?
    // The pinned occurrence protocol appends END after every vocabulary entry.
    var selectedEnd: Bool {
        guard let id = generatedID else { return false }
        return predictions.indices.contains(id) && id == predictions.count - 1
    }
    let highlights: [Int]
    let nodes: [Vertex]
    let edges: [Link]
    let ms: Double
    var turn = 0
    enum CodingKeys: String, CodingKey {
        case attention, used, numeric, emitted, generatedID, step, answer, why, changes, predictions, decisions, highlights, nodes, edges, ms
    }
}
struct RPCError: Error, Decodable, LocalizedError {
    let message: String
    var errorDescription: String? { message }
}
struct ModelProfile: Decodable {
    let name, weights, modelID, engine, manifest: String
    let sections: [String]
    let context: Int
    let experimental: Bool
    let evidence: Bool?

    static let catalogue: [String:ModelProfile] = {
        guard let url = Bundle.main.url(forResource:"Models", withExtension:"json"),
              let data = try? Data(contentsOf:url) else { return [:] }
        return (try? JSONDecoder().decode([String:ModelProfile].self,from:data)) ?? [:]
    }()
}

@MainActor final class Lane: ObservableObject {
    @Published var frames: [Frame] = []
    @Published var answers: [Int:String] = [:]
    @Published var identity = ""
    @Published private(set) var profile: ModelProfile?
    @Published var cursor = 0
    var frame: Frame? { frames.indices.contains(cursor) ? frames[cursor] : nil }
    @Published var selected: Int?
    @Published var solo: [Int:String] = [:]
    @Published var inspecting = false
    func inspect(_ index: Int) {
        guard frames.indices.contains(index) else { return }
        cursor = index
        selected = frames[index].emitted
    }

    private var revision = 0
    let worker: Worker
    private let readerURL: URL
    // When set, every turn goes to the model the engine serves over HTTP.
    let server: EngineServer?
    // The text the engine returned for each turn, sent back as context for the next one.
    private var raw: [Int:String] = [:]
    private var prompts: [Int:String] = [:]
    // The HTTP request in flight. Stop cancels it.
    private var request: Task<[String:Any],Error>?
    var predictsOneToken: Bool { profile != nil && server == nil }
    init(readerURL: URL = DEL4Read.executable, server: EngineServer? = nil) {
        worker = Worker(readerURL); self.readerURL = readerURL; self.server = server
    }
    func park() { stop() }
    func stop() {
        worker.interrupt()
        request?.cancel()
        request = nil
        revision += 1
        answers = [:]
        selected = nil
        solo = [:]
        inspecting = false
        frames = []
        cursor = 0
        identity = ""
        profile = nil
        raw = [:]
        prompts = [:]
    }
    func start(_ model: String) async throws {
        let nonce = revision
        if let server {
            let served = try await server.ready()
            guard nonce == revision else { throw CancellationError() }
            identity = "Rust · " + served.checkpoint.prefix(12) + " / " + served.engine.prefix(9) + " · " + served.address
            profile = ModelProfile(name:model,weights:served.name,modelID:served.checkpoint,engine:served.engine,
                manifest:"",sections:[],context:served.contextLimit,experimental:true,evidence:true)
            return
        }
        let info = try await worker.start()
        guard nonce == revision else { throw CancellationError() }
        identity = "Rust · " + info.checkpoint_id.prefix(12) + " / " + info.engine_revision.prefix(9)
        profile = ModelProfile(name:model,weights:"Native checkpoint",modelID:info.checkpoint_id,
            engine:info.engine_revision,manifest:try Pins.read(readerURL).manifest,sections:[PreviewLimits.occurrenceStep],
            context:info.max_tokens,experimental:true,evidence:info.capabilities.position_evidence)
    }
    func play(_ a: Action, history: [Action]) async throws {
        if let server { try await served(a,turn:history.count,server:server); return }
        guard predictsOneToken, a.mode == "Continue", a.limit == 1 else {
            throw RPCError(message:"Only single-token continuation is supported in this preview.")
        }
        let nonce = revision
        let frame = try await DEL4Read.next(a.text,turn:history.count,worker:worker)
        guard nonce == revision else { throw CancellationError() }
        frames.append(frame)
        cursor = frames.count-1
        selected = nil
        answers[history.count] = frame.answer
    }

    private func served(_ a: Action, turn: Int, server: EngineServer) async throws {
        guard a.mode == "Continue" else { throw RPCError(message:"Only messages can be sent to the engine.") }
        let nonce = revision
        let earlier = turn > 0 ? [prompts[turn-1], raw[turn-1]].compactMap { $0 } : []
        let prompt = (earlier + [a.text]).filter { !$0.isEmpty }.joined(separator:"\n")
        guard prompt.utf8.count <= PreviewLimits.promptBytes else {
            throw RPCError(message:"This conversation is over \(PreviewLimits.promptBytes) bytes. Start a new chat.")
        }
        let start = ProcessInfo.processInfo.systemUptime
        let call = Task { try await server.run(prompt:prompt,limit:a.limit,ends:1) }
        request = call
        let row = try await withTaskCancellationHandler { try await call.value } onCancel: { call.cancel() }
        guard nonce == revision else { throw CancellationError() }
        request = nil
        let frame = try ServedReply.frame(row,turn:turn,words:server.words,
                                          ms:(ProcessInfo.processInfo.systemUptime-start)*1000)
        raw[turn] = row["text"] as? String ?? ""
        prompts[turn] = prompt
        frames.append(frame)
        cursor = frames.count-1
        selected = nil
        answers[turn] = frame.answer
    }
}

// A vertical TextField consumes Return in its AppKit editor before SwiftUI's
// submit action. Intercept only unmodified Return while this composer has focus.
struct ComposerReturn: NSViewRepresentable {
    let focused: Bool
    let send: () -> Void
    var recall: (() -> Void)? = nil

    static func blocked(_ text: String, locked: Bool) -> Bool {
        locked || text.utf8.count > PreviewLimits.promptBytes || text.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty
    }

    static func handles(_ key: UInt16, modifiers: NSEvent.ModifierFlags, marked: Bool) -> Bool {
        (key == 36 || key == 76) && !marked &&
            modifiers.intersection([.shift,.command,.control,.option]).isEmpty
    }

    final class Anchor: NSView {
        var monitor: Any?
        var handler: (() -> Void)?
        var recall: (() -> Void)?
        override func hitTest(_ point: NSPoint) -> NSView? { nil }
    }

    func makeNSView(context: Context) -> Anchor {
        let anchor = Anchor()
        anchor.monitor = NSEvent.addLocalMonitorForEvents(matching:.keyDown) { [weak anchor] event in
            guard let anchor, let send = anchor.handler, let window = anchor.window,
                  event.window === window, window.isKeyWindow,
                  let editor = window.firstResponder as? NSTextView else { return event }
            if event.keyCode == 126, !editor.hasMarkedText(), editor.string.isEmpty,
               event.modifierFlags.intersection([.shift,.command,.control,.option]).isEmpty,
               let recall = anchor.recall { recall(); return nil }
            guard Self.handles(event.keyCode, modifiers:event.modifierFlags, marked:editor.hasMarkedText())
            else { return event }
            if !event.isARepeat { send() }
            return nil
        }
        return anchor
    }

    func updateNSView(_ view: Anchor, context: Context) {
        view.recall = recall
        view.handler = focused ? send : nil
    }

    static func dismantleNSView(_ view: Anchor, coordinator: ()) {
        if let monitor = view.monitor { NSEvent.removeMonitor(monitor) }
        view.handler = nil
    }
}

extension Experiment {
    var canReplayElsewhere: Bool {
        !actions.isEmpty && !actions.contains { $0.mode == "Edit" }
    }

    var exportedChat: Notebook {
        var copy = self
        copy.archived = false
        copy.pinned = false
        copy.draft = ""
        var document = Notebook()
        document.chats = [copy]
        return document
    }

    var title: String { name ?? actions.first?.text ?? "New Chat" }

    func matches(_ query: String) -> Bool {
        let q = query.trimmingCharacters(in:.whitespacesAndNewlines)
        return q.isEmpty || title.localizedStandardContains(q)
            || actions.contains { $0.text.localizedStandardContains(q) }
            || replies.values.contains { $0.localizedStandardContains(q) }
    }
}

enum ChatCommand {
    case fork(Int, String?, Bool)
    case rename(String), pin, archive, duplicate, replay(String)
}

extension Notebook {
    mutating func change(_ id: UUID, _ command: ChatCommand) {
        guard let i = chats.firstIndex(where: { $0.id == id }) else { return }
        switch command {
        case .rename(let value):
            let clean = value.trimmingCharacters(in:.whitespacesAndNewlines)
            chats[i].name = clean.isEmpty ? nil : String(clean.prefix(128))
        case .pin: chats[i].pinned.toggle()
        case .archive:
            chats[i].archived.toggle()
            if active == i && chats[i].archived { selectVisible() }
        case .fork(let index, let replacement, let retry):
            guard chats[i].actions.indices.contains(index) else { return }
            var copy = chats[i]
            copy.actions = Array(copy.actions.prefix(index+1))
            if let replacement {
                guard copy.actions[index].mode != "Edit", !ComposerReturn.blocked(replacement,locked:false) else { return }
                copy.actions[index].text = replacement
            }
            if replacement != nil || retry { copy.actions[index].stopped = nil }
            copy.replies = [:]
            copy.id = UUID()
            copy.name = (replacement != nil ? "Edited" : retry ? "Retry" : "Branch") +
                " · " + String(copy.title.prefix(96)) + " · " + String(index+1)
            copy.updated = Date()
            copy.pinned = false
            copy.archived = false
            copy.draft = ""
            chats.append(copy)
            active = chats.count - 1
        case .replay(let target):
            let original = chats[i]
            guard original.canReplayElsewhere, target != original.model,
                  chatModels.contains(target) else { return }
            var branch = Experiment(model:target)
            branch.name = target + " · " + String(original.title.prefix(90))
            branch.actions = original.actions.map { turn in
                var input = turn
                input.stopped = nil
                return input
            }
            chats.append(branch)
            active = chats.count - 1
        case .duplicate:
            var copy = chats[i]
            copy.id = UUID()
            copy.name = String(copy.title.prefix(110)) + " (copy)"
            copy.pinned = false
            copy.archived = false
            copy.updated = Date()
            copy.draft = ""
            chats.append(copy)
            active = chats.count - 1
        }
    }

    mutating func selectVisible() {
        if let i = chats.indices.filter({ !chats[$0].archived }).max(by: {
            (chats[$0].updated ?? .distantPast) < (chats[$1].updated ?? .distantPast)
        }) {
            active = i
        } else { startConversation() }
    }
}

// One local notebook. Portable experiments never use this location.
final class LocalHistory {
    let file: URL
    private var last: Data?
    private var loaded = false

    init(file: URL = URL.applicationSupportDirectory
        .appendingPathComponent("QLM Workbench Stable Preview/History.qlmpreview")) {
        self.file = file
    }

    func read() throws -> Notebook {
        loaded = false
        do {
            let data = try Data(contentsOf:file)
            let book = try Notebook(data:data)
            last = data
            loaded = true
            return book
        } catch let e as CocoaError where e.code == .fileReadNoSuchFile {
            last = nil
            loaded = true
            return Notebook()
        }
    }

    func save(_ book: Notebook) throws {
        guard loaded else { throw CocoaError(.fileReadCorruptFile) }
        let data = try book.encoded()
        if last == data { return }
        let folder = file.deletingLastPathComponent()
        try FileManager.default.createDirectory(at:folder,withIntermediateDirectories:true,
                                                attributes:[.posixPermissions:0o700])
        let existing: Data?
        do { existing = try Data(contentsOf:file) }
        catch let e as CocoaError where e.code == .fileReadNoSuchFile { existing = nil }
        guard existing == last else { throw CocoaError(.fileWriteFileExists) }
        try data.write(to:file,options:.atomic)
        last = data
    }
}

extension Notebook {
    var portable: Notebook {
        var copy = self
        for i in chats.indices { copy.chats[i].draft = "" }
        return copy
    }
}
