import SwiftUI

@main struct Workbench: App {
    @StateObject var hub = MenuHub()
    var body: some Scene {
        Window("QLM Workbench Stable Preview",id:"home") {
            Home().environmentObject(hub)
        }.defaultSize(width:1250,height:820)
        .commands { WorkbenchCommands(hub:hub) }
        MenuBarExtra("QLM Workbench Stable Preview",systemImage:"circle.hexagongrid.fill") {
            TrayMenu(hub:hub)
        }
        DocumentGroup(newDocument: Notebook()) { file in
            ConversationWindow(book:file.$document).environmentObject(hub)
        }.defaultSize(width:1330,height:840)
    }
}

let ice = Color(red:0.37,green:0.82,blue:0.80)
struct Studio: View {
    @Binding var doc: Experiment
    @StateObject var left = Lane(server:EngineServer.shared)
    @ObservedObject var engine = EngineServer.shared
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
    @State var talking = false
    let change: (HistoryItem,ChatCommand) -> Void
    @EnvironmentObject var hub: MenuHub
    @State var query = ""
    @FocusState var searching: Bool
    let history: [HistoryItem]
    let active: Int
    let requestDelete: (HistoryItem) -> Void
    let replayOnSwitch: Bool
    let switchChat: (Int?) -> Void
    @FocusState var composing: Bool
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

    var locked: Bool { busy || syncing || left.inspecting }
    var turns: [Action] { doc.actions + (pending.map { [$0] } ?? []) }
    var inspecting: Bool { page == "Inspect" && inspectorOpen }
    var body: some View {
        Group {
        if talking {
            LocalPlayground { talking = false }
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
                    ProvenanceNote(saved:doc.checkpoint,replies:!doc.replies.isEmpty,served:engine.model)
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
        // A different served model starts from the saved turns again.
        .onChange(of:engine.model) { _,_ in if !busy { cancel() } }
    }

    func perform(_ command: Shortcut) {
        talking = false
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
        case .larger: fontSize = min(22,fontSize + 1)
        case .smaller: fontSize = max(14,fontSize - 1)
        }
    }

    @ViewBuilder var content: some View {
        if inspecting {
            HSplitView {
                conversation(left).frame(minWidth:262,idealWidth:355)
                ResearchPanel(lane:left,tool:$tool)
                    .frame(minWidth:456,idealWidth:620,maxWidth:.infinity,maxHeight:.infinity)
            }
        } else { conversation(left) }
    }

    func conversation(_ lane: Lane) -> some View {
        VStack(spacing:0) {
            Transcript(lane:lane,turns:turns,saved:lane === left ? doc.replies : [:],enabled:ready && !locked,
                       inspecting:page != "Chat",showEvidence:showEvidence,fontSize:fontSize,fork: { command in
                           if !locked, let item = history.first(where:{ $0.index == active }) { change(item,command) }
                       }, canFork:lane === left && !locked) { i in
                lane.inspect(i)
                page = "Inspect"
                inspectorOpen = true
                tool = "Graph"
            }
        }.frame(maxWidth:.infinity,maxHeight:.infinity)
    }

    @State var showingTranscript = false
    @State var snapshot = ""
    @State var copyNotice = false

    func jump(_ lane: Lane, _ index: Int) {
        if let i = lane.frames.lastIndex(where: { $0.turn == index }) { lane.inspect(i) }
    }
    func stopOutput() {
        if var action = pending {
            let count = left.frames.filter { $0.turn == doc.actions.count && $0.generatedID != nil }.count
            if count > 0 {
                action.limit = count
                action.stopped = true
                var copy = doc
                copy.actions.append(action)
                copy.replies = left.answers
                copy.checkpoint = left.profile?.modelID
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
        busy = false
        syncing = false
        ready = false
        pending = nil
        played = []
    }
    func submit(_ a: Action) {
        guard !locked else { return }
        guard doc.actions.count < 128 else { error = "128 turns reached. Start a new conversation."; return }
        execute(a)
    }
    func execute(_ a: Action?, revised: [Action]? = nil) {
        if a == nil || !ready { cancel() }
        error = ""
        busy = true
        pending = a
        let id = generation
        let history = revised ?? doc.actions
        let model = doc.model
        Task { @MainActor in
            do {
                if !ready {
                    try await left.start(model)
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
                    updated.checkpoint = left.profile?.modelID
                    updated.updated = Date()
                    doc = updated
                    composing = true
                    if draft == a.text { draft = "" }
                } else {
                    played = history
                    if revised != nil || doc.replies.isEmpty {
                        var updated = doc
                        updated.actions = history
                        updated.replies = left.answers
                    updated.checkpoint = left.profile?.modelID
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
        try await left.play(a,history:context)
    }
}
