import SwiftUI

@main struct Workbench: App {
    @StateObject var hub = MenuHub()
    var body: some Scene {
        Window(Edition.name,id:"home") {
            Home().environmentObject(hub).modifier(EditionBanner())
        }.defaultSize(width:1250,height:820)
        .commands { WorkbenchCommands(hub:hub) }
        MenuBarExtra(Edition.name,systemImage:Edition.experimental ? "flask.fill" : "circle.hexagongrid.fill") {
            TrayMenu(hub:hub)
        }
        DocumentGroup(newDocument: Notebook()) { file in
            ConversationWindow(book:file.$document).environmentObject(hub).modifier(EditionBanner())
        }.defaultSize(width:1330,height:840)
    }
}

// On every window of the experiments app. The other edition shows nothing.
struct EditionBanner: ViewModifier {
    // Read once. It hashes the bundled engine.
    private static let engine = ((try? Pins.read(DEL4Read.executable).engine) ?? "unknown").prefix(8)
    func body(content: Content) -> some View {
        if Edition.experimental {
            VStack(spacing:0) {
                Text("Experiments on an unmerged engine (\(Self.engine)). None of them passed for delivery. This is not the delivered app.")
                    .font(.callout.bold()).foregroundStyle(.black).multilineTextAlignment(.center)
                    .frame(maxWidth:.infinity).padding(.vertical,6).padding(.horizontal,12).background(.orange)
                content
            }
        } else { content }
    }
}

let ice = Color(red:0.37,green:0.82,blue:0.80)
struct Studio: View {
    @Binding var doc: Experiment
    @StateObject var left = Lane()
    @StateObject var right = Lane()
    @State var pending: Action?
    @State var busy = false
    @State var error = ""
    @State var ready = false
    @Binding var draft: String
    @Binding var inspectTarget: UUID?
    @State var singleExport: Notebook?
    @State var exportingChat = false
    @State var afterDismiss: (() -> Void)?
    let local: Bool
    let export: (() -> Void)?
    let temporary: Bool
    let toggleTemporary: (() -> Void)?
    @State var presenting = false
    @State var benchmarking = false
    @State var talking = false
    let change: (HistoryItem,ChatCommand) -> Void
    @EnvironmentObject var hub: MenuHub
    @State var query = ""
    @FocusState var searching: Bool
    let history: [HistoryItem]
    let active: Int
    let requestDelete: (HistoryItem) -> Void
    let replayOnSwitch: Bool
    let newModel: (String) -> Void
    let switchChat: (Int?) -> Void
    @FocusState var composing: Bool
    @AppStorage("qlm.mode") var mode = modes[0]
    @State var generation = 0
    @State var played: [Action] = []

    @State var page = "Chat"
    @AppStorage("qlm.sidebar") var sidebarOpen = true
    @AppStorage("qlm.inspector") var inspectorOpen = true
    @State var tool = "Graph"
    @State var sheet: String?
    @State var parameters = false
    @AppStorage("qlm.font") var fontSize = 17.0
    @AppStorage("qlm.showEvidence") var showEvidence = true
    @State var syncing = false

    var compare: Bool { doc.other != "Off" }
    var locked: Bool { busy || syncing || left.inspecting || right.inspecting }
    var turns: [Action] { doc.actions + (pending.map { [$0] } ?? []) }
    var inspecting: Bool { page == "Inspect" && inspectorOpen }
    var body: some View {
        Group {
        if presenting {
            Playground(lane:left,turns:turns,model:doc.model) { presenting = false }
        } else if talking {
            LocalPlayground { talking = false }
        } else if benchmarking {
            PrefixDiagnostics { benchmarking = false }
        } else {
        GeometryReader { size in
            let narrow = size.size.width < 1020 && page != "Chat"
            HStack(spacing:0) {
                if sidebarOpen && !narrow { sidebar.frame(width:222) }
                VStack(spacing:0) {
                    topBar(narrow)
                    if !ready && !locked && !doc.actions.isEmpty {
                        Button("Replay saved conversation",systemImage:"arrow.clockwise") { execute(nil) }
                            .buttonStyle(.bordered).padding(.bottom,8)
                    }
                    content
                    if !error.isEmpty {
                        Text(error).foregroundStyle(.red).textSelection(.enabled).padding(8)
                    }
                    composer
                }.frame(maxWidth:.infinity,maxHeight:.infinity).background(Color(white:0.092))
            }
        }
        }
        }
        .frame(minWidth:780,minHeight:590)
        .tint(ice).preferredColorScheme(.dark)
        .sheet(isPresented:Binding(get:{ sheet != nil },set:{ if !$0 { sheet = nil } }),onDismiss:{
            let action = afterDismiss
            afterDismiss = nil
            action?()
        }) { options }
        .sheet(isPresented:$showingTranscript,onDismiss:{ snapshot="" }) {
            VStack(spacing:14) {
                HStack {
                    Text("Conversation").font(.title2.bold())
                    Spacer()
                    Button("Copy All") { ConversationText.copy(snapshot); showingTranscript=false }
                    Button("Done") { showingTranscript=false }.keyboardShortcut(.cancelAction)
                }
                TranscriptSelection(text:snapshot,size:fontSize)
                Text("Drag to select across messages, then press ⌘C to copy.").foregroundStyle(.secondary)
            }.padding(20).frame(minWidth:540,idealWidth:700,minHeight:360,idealHeight:540)
        }
        .fileExporter(isPresented:$exportingChat, document:singleExport,
                      contentType:Notebook.readableContentTypes[0],defaultFilename:"QLM Chat") { result in
            if case .failure(let failure) = result { error = failure.localizedDescription }
            singleExport = nil
        }
        .onAppear {
            composing = true
            if inspectTarget == doc.id {
                inspectTarget = nil
                perform(.inspect)
            }
            if replayOnSwitch && !doc.actions.isEmpty && !ready && !busy { execute(nil) }
        }
        .onDisappear {
            if !temporary && ready && !locked { left.park() }
            cancel()
        }
        .focusedSceneValue(\.chatAction, perform)
        .onChange(of:hub.request,initial:true) { _,request in
            guard local, let request else { return }
            hub.request = nil
            perform(request)
        }
        .onChange(of:doc.actions) { _,actions in
            if actions != played && !busy { cancel() }
        }
    }

    func perform(_ command: Shortcut) {
        presenting = false; benchmarking = false; talking = false
        switch command {
        case .newChat: if !locked { switchChat(nil) } else { error = "Finish or stop generation before starting a new chat." }
        case .search: query = ""; sheet = "Search"
        case .settings: sheet = "Settings"
        case .sidebar: sidebarOpen.toggle()
        case .inspector:
            if page == "Chat" { page = "Inspect"; inspectorOpen = true }
            else { inspectorOpen.toggle() }
        case .chat: page = "Chat"
        case .inspect: page = "Inspect"; inspectorOpen = true
        case .compare: page = "Compare"; inspectorOpen = false
        case .larger: fontSize = min(22,fontSize + 1)
        case .smaller: fontSize = max(14,fontSize - 1)
        }
    }

    @ViewBuilder var content: some View {
        if page == "Compare" {
            HStack(spacing:12) {
                Text(doc.model).fontWeight(.medium)
                Image(systemName:"arrow.left.arrow.right").foregroundStyle(.secondary)
                Menu {
                    ForEach(["Off"]+chatModels.filter { $0 != doc.model },id:\.self) { name in
                        Button(name) { setComparison(name) }
                    }
                } label: { chip(compare ? doc.other : "Choose checkpoint", "cpu") }
                    .menuStyle(.borderlessButton).fixedSize()
                    .disabled(locked || doc.actions.contains { $0.mode == "Edit" })
                if compare && !locked && ready { Difference(left:left,right:right) }
            }.padding(.vertical,6)
            if doc.actions.contains(where: { $0.mode == "Edit" }) {
                Text("Comparison is unavailable after a graph intervention.").foregroundStyle(.secondary)
            }
            HStack(spacing:1) {
                conversation(left)
                if compare { Divider(); conversation(right) }
            }
        } else if inspecting {
            HSplitView {
                conversation(left).frame(minWidth:262,idealWidth:355)
                ResearchPanel(lane:left,tool:$tool,editable:canEdit,submit:submit)
                    .frame(minWidth:456,idealWidth:620,maxWidth:.infinity,maxHeight:.infinity)
            }
        } else { conversation(left) }
    }

    func conversation(_ lane: Lane) -> some View {
        VStack(spacing:0) {
            if page == "Compare" && compare {
                HStack {
                    Text(lane === left ? doc.model : doc.other).font(.headline)
                    ModelInfo(name:lane === left ? doc.model : doc.other, live:lane.profile)
                }.padding(8)
            }
            Transcript(lane:lane,turns:turns,saved:lane === left ? doc.replies : [:],enabled:ready && !locked,
                       inspecting:page != "Chat",showEvidence:showEvidence,fontSize:fontSize,fork: { command in
                           if !locked, let item = history.first(where:{ $0.index == active }) { change(item,command) }
                       }, canFork:lane === left && !locked) { i in
                lane.inspect(i)
                if page != "Compare" || !compare {
                    page = "Inspect"
                    inspectorOpen = true
                    tool = "Graph"
                } else {
                    inspectorOpen = true
                    tool = "Graph"
                }
            }
            if page == "Compare" && compare && inspectorOpen && lane.frame != nil {
                ResearchPanel(lane:lane,tool:$tool,editable:false,submit:submit)
                    .frame(minHeight:300,maxHeight:430)
            }
            if page == "Compare" && (!compare || !inspectorOpen) && lane.frame != nil { TimelineBar(lane:lane) }
        }.frame(maxWidth:.infinity,maxHeight:.infinity)
    }

    @State var showingTranscript = false
    @State var snapshot = ""
    @State var copyNotice = false

    func jump(_ lane: Lane, _ index: Int) {
        if let i = lane.frames.lastIndex(where: { $0.turn == index && $0.numeric != nil })
            ?? lane.frames.lastIndex(where: { $0.turn == index }) { lane.inspect(i) }
    }
    func stopOutput() {
        if var action = pending, ["Question","Continue"].contains(action.mode) {
            let count = left.frames.filter { $0.turn == doc.actions.count && $0.generatedID != nil }.count
            if count > 0 {
                action.limit = count
                action.stopped = true
                var copy = doc
                copy.actions.append(action)
                copy.replies = left.answers
                copy.updated = Date()
                doc = copy
                if draft == action.text { draft = "" }
            }
        }
        cancel()
    }

    func cancel() {
        generation += 1
        left.stop()
        right.stop()
        busy = false
        syncing = false
        ready = false
        pending = nil
        played = []
    }
    func submit(_ a: Action) {
        guard !locked else { return }
        guard doc.actions.count < 128 else { error = "128 turns reached. Start a new conversation."; return }
        if a.mode == "Edit", canEdit, let f = left.frame, f.turn + 1 < doc.actions.count {
            var revised = doc.actions
            revised.insert(a,at:f.turn + 1)
            execute(nil,revised:revised)
        } else { execute(a) }
    }
    func execute(_ a: Action?, revised: [Action]? = nil) {
        if a == nil || !ready { cancel() }
        error = ""
        busy = true
        pending = a
        let id = generation
        let history = revised ?? doc.actions
        let model = doc.model, other = doc.other
        Task { @MainActor in
            do {
                if !ready {
                    try await left.start(model)
                    if compare { try await right.start(other) }
                    for (i,item) in history.enumerated() {
                        guard generation == id else { return }
                        try await play(item,Array(history.prefix(i)))
                    }
                }
                guard generation == id else { return }
                if let a {
                    try await play(a,history)
                    guard generation == id else { return }
                    guard history == doc.actions else { cancel(); return }
                    played = history + [a]
                    var updated = doc
                    updated.actions = played
                    updated.replies = left.answers
                    updated.updated = Date()
                    doc = updated
                    composing = true
                    if draft == a.text && a.mode != "Edit" { draft = "" }
                } else {
                    played = history
                    if revised != nil || doc.replies.isEmpty {
                        var updated = doc
                        updated.actions = history
                        updated.replies = left.answers
                        updated.updated = Date()
                        doc = updated
                    }
                }
                ready = true
                pending = nil
                busy = false
            } catch {
                guard generation == id else { return }
                cancel()
                self.error = error.localizedDescription + " • Replay to restore the previous turns."
            }
        }
    }
    func play(_ a: Action, _ context: [Action]) async throws {
        if compare {
            async let second: Void = right.play(a,history:context)
            try await left.play(a,history:context)
            try await second
        } else { try await left.play(a,history:context) }
    }
}

private struct PrefixDiagnostics: View {
    let close: () -> Void
    @State private var input = ""
    @State private var rows: [ResultRow] = []
    @State private var job: Task<Void, Never>?
    @State private var status = ""
    @State private var identity = ""

    private struct ResultRow: Identifiable {
        let id: Int
        let prompt: String
        let frame: Frame
    }

    var body: some View {
        VStack(alignment:.leading,spacing:14) {
            HStack {
                Text("First-token diagnostics").font(.title2.bold())
                Spacer()
                Button("Back to predictions",action:close)
            }
            Text("Paste one prefix per line. Each starts a fresh graph. Blank lines are skipped.")
            Text("END measures how often generation stops immediately. Accuracy requires expected answers. Matching a previous run only checks repeatability.")
                .foregroundStyle(.secondary)
            TextEditor(text:$input).font(.body.monospaced()).frame(height:120)
                .disabled(job != nil)
                .onChange(of:input) { _,_ in rows = []; status = ""; identity = "" }
            HStack {
                if let job {
                    Button("Stop") { job.cancel() }
                } else {
                    Button("Run prefixes") { run() }.disabled(input.isEmpty)
                }
                Text(status)
                Spacer()
                if !rows.isEmpty {
                    Text("END first  \(rows.filter { $0.frame.selectedEnd }.count)/\(rows.count)").bold()
                }
            }
            Text(identity).font(.caption.monospaced()).textSelection(.enabled)
            List(rows) { row in
                HStack {
                    Text("#\(row.id)").foregroundStyle(.secondary)
                    Text(row.prompt).textSelection(.enabled)
                    Spacer()
                    Text(row.frame.answer).bold()
                    if let id = row.frame.generatedID {
                        Text("ID \(id)")
                        Text(row.frame.predictions[id].p,format:.percent.precision(.fractionLength(2)))
                            .monospacedDigit()
                    }
                }
            }
            Text("Diagnostics stay in this view. Benchmark qualification remains paused.")
                .font(.caption).foregroundStyle(.secondary)
        }.padding(24).onDisappear { job?.cancel() }
    }

    private func run() {
        rows = []
        status = "Starting…"
        job = Task { @MainActor in
            let worker = Worker(DEL4Read.executable)
            do {
                let prompts = try PrefixBatch.prompts(input)
                let info = try await worker.start()
                identity = "Checkpoint \(info.checkpoint_id)\nEngine \(info.engine_revision)"
                for (index,prompt) in prompts.enumerated() {
                    try Task.checkCancellation()
                    status = "Running \(index + 1) of \(prompts.count)"
                    let frame = try await DEL4Read.next(prompt,turn:index,worker:worker)
                    try Task.checkCancellation()
                    rows.append(ResultRow(id:index + 1,prompt:prompt,frame:frame))
                }
                status = "Complete"
            } catch {
                status = Task.isCancelled ? "Stopped" : "Stopped after \(rows.count) prefixes. \(error.localizedDescription)"
            }
            await worker.stop()
            job = nil
        }
    }
}
