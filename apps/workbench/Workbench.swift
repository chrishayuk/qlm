import SwiftUI

@main struct Workbench: App {
    @StateObject private var hub = MenuHub()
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
    @StateObject private var left = Lane()
    @StateObject private var right = Lane()
    @State private var pending: Action?
    @State private var busy = false
    @State private var error = ""
    @State private var ready = false
    @Binding var draft: String
    @Binding var inspectTarget: UUID?
    @State private var singleExport: Notebook?
    @State private var exportingChat = false
    @State private var afterDismiss: (() -> Void)?
    let local: Bool
    let export: (() -> Void)?
    let temporary: Bool
    let toggleTemporary: (() -> Void)?
    @State private var presenting = false
    @State private var benchmarking = false
    let change: (HistoryItem,ChatCommand) -> Void
    @EnvironmentObject private var hub: MenuHub
    @State private var query = ""
    @FocusState private var searching: Bool
    let history: [HistoryItem]
    let active: Int
    let requestDelete: (HistoryItem) -> Void
    let replayOnSwitch: Bool
    let newModel: (String) -> Void
    let switchChat: (Int?) -> Void
    @FocusState private var composing: Bool
    @AppStorage("qlm.mode") private var mode = modes[0]
    @State private var generation = 0
    @State private var played: [Action] = []

    @State private var page = "Chat"
    @AppStorage("qlm.sidebar") private var sidebarOpen = true
    @AppStorage("qlm.inspector") private var inspectorOpen = true
    @State private var tool = "Graph"
    @State private var sheet: String?
    @State private var parameters = false
    @AppStorage("qlm.font") private var fontSize = 17.0
    @AppStorage("qlm.showEvidence") private var showEvidence = true
    @State private var syncing = false

    var compare: Bool { doc.other != "Off" }
    var locked: Bool { busy || syncing || left.inspecting || right.inspecting }
    var turns: [Action] { doc.actions + (pending.map { [$0] } ?? []) }
    var inspecting: Bool { page == "Inspect" && inspectorOpen }
    var body: some View {
        Group {
        if presenting {
            Playground(lane:left,turns:turns,model:doc.model) { presenting = false }
        } else if benchmarking {
            VStack(spacing:18) {
                Text("Benchmark qualification paused").font(.title2)
                Text("This preview runs predictions through Rust. Benchmark scoring is unavailable until the engine and app pass independent parity checks.")
                    .multilineTextAlignment(.center).frame(maxWidth:460)
                Button("Back to chat") { benchmarking = false }
            }.frame(maxWidth:.infinity,maxHeight:.infinity)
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
        presenting = false; benchmarking = false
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

    @State private var showingTranscript = false
    @State private var snapshot = ""
    @State private var copyNotice = false

    private func conversationText() -> String {
        let both = page == "Compare" && compare
        return ConversationText.render(turns,model:doc.model,saved:doc.replies,live:left.answers,
                                       other:both ? doc.other : nil,secondary:both ? right.answers : [:])
    }
    private func copyChat() {
        copyNotice = ConversationText.copy(conversationText())
        DispatchQueue.main.asyncAfter(deadline:.now()+1.6) { copyNotice = false }
    }
    func topBar(_ narrow: Bool) -> some View {

        ZStack {
            HStack {
                if !narrow {
                    Button { withAnimation { sidebarOpen.toggle() } } label: { Image(systemName:"sidebar.left") }
                        .help("Toggle sidebar")
                } else {
                    Button { switchChat(nil) } label: { Image(systemName:"square.and.pencil") }
                        .disabled(locked).help("New Chat")
                }
                Spacer()
                if temporary { Text("Temporary").foregroundStyle(ice) }
                if syncing || busy { ProgressView().controlSize(.small) }
                if compare && page != "Compare" {
                    Button { page = "Compare"; inspectorOpen = false } label: {
                        Image(systemName:"rectangle.split.2x1.fill").foregroundStyle(ice)
                    }.help("Also running " + doc.other)
                }
                if page != "Chat" {
                    Button { inspectorOpen.toggle() } label: { Image(systemName:"sidebar.right") }
                        .help("Toggle inspector")
                }
                Button(action:copyChat) {
                    Image(systemName:copyNotice ? "checkmark" : "doc.on.doc")
                }.disabled(turns.isEmpty).help("Copy Conversation")
                    .accessibilityLabel("Copy Conversation")
                Menu {
                    Button("Copy Conversation",systemImage:"doc.on.doc",action:copyChat)
                        .disabled(turns.isEmpty).keyboardShortcut("c",modifiers:[.command,.shift])
                    Button("Select Conversation Text…",systemImage:"text.cursor") {
                        snapshot = conversationText()
                        showingTranscript = true
                    }.disabled(turns.isEmpty)
                    Divider()
                    Button("Playground") { present() }.disabled(locked)
                    Button("Benchmarks") { benchmarks() }.disabled(locked)
                    if let toggleTemporary {
                        Button(temporary ? "End temporary session" : "Temporary chat",action:toggleTemporary).disabled(locked)
                    }
                    Button("Replay experiment") { execute(nil) }.disabled(locked || doc.actions.isEmpty)
                    Button("Open saved experiment…") { NSDocumentController.shared.openDocument(nil) }
                    Button("Settings") { sheet = "Settings" }
                } label: { Image(systemName:"ellipsis.circle") }
                    .menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize()
            }.font(.system(size:16)).foregroundStyle(.secondary)
            HStack(spacing:3) {
                tab("Chat","bubble.left")
                tab("Inspect","point.3.connected.trianglepath.dotted")
            }.padding(3).background(.white.opacity(0.045),in:Capsule())
        }.buttonStyle(.plain).padding(.horizontal,20).frame(height:60)
    }

    func tab(_ name: String,_ icon: String) -> some View {
        Button {
            if page != name || name == "Inspect" { inspectorOpen = name == "Inspect" }
            page = name
        } label: {
            Label(name,systemImage:icon).font(.system(size:13,weight:.medium))
                .foregroundStyle(page == name ? Color.white : Color.secondary)
                .padding(.horizontal,13).frame(height:29)
                .background(.white.opacity(page == name ? 0.115 : 0),in:Capsule())
        }
    }

    func present() {
        if let turn = left.frame?.turn, left.frame?.step != "Observed", left.frame?.numeric == nil {
            jump(left,turn)
        }
        presenting = true
    }

    func benchmarks() {
        benchmarking = true
    }

    private func fromHistory(_ action: @escaping () -> Void) {
        if sheet == nil { action() }
        else { afterDismiss = action; sheet = nil }
    }

    private func openHistory(_ item: HistoryItem, inspect: Bool) {
        guard !locked else { return }
        if item.chat.archived { change(item,.archive) }
        if item.index == active {
            if inspect {
                perform(.inspect)
                if !ready && !doc.actions.isEmpty { execute(nil) }
            }
        } else {
            inspectTarget = inspect ? item.id : nil
            switchChat(item.index)
        }
    }

    private func historyRow(_ item: HistoryItem) -> some View {
        ChatRow(item:item,active:item.index == active,
                select:{ fromHistory { openHistory(item,inspect:false) } },
                change:{ command in
                    switch command {
                    case .rename, .duplicate, .replay: fromHistory { change(item,command) }
                    default: change(item,command)
                    }
                },
                remove:{ fromHistory { requestDelete(item) } },
                inspect:{ fromHistory { openHistory(item,inspect:true) } },
                exportChat:temporary ? nil : {
                    fromHistory {
                        singleExport = item.chat.exportedChat
                        exportingChat = true
                    }
                })
    }

    var sidebar: some View {
        VStack(alignment:.leading,spacing:4) {
            Label("QLM",systemImage:"circle.hexagongrid.fill").font(.system(size:18,weight:.bold))
                .foregroundStyle(ice).padding(.horizontal,11).frame(height:55)
            SideRow("New Chat","square.and.pencil") { switchChat(nil) }.disabled(locked)
            SideRow("Search","magnifyingglass") { perform(.search) }
            if let toggleTemporary {
                SideRow(temporary ? "End Temporary" : "Temporary Chat","clock.badge.xmark") { toggleTemporary() }.disabled(locked)
            }
            SideRow("Playground","play.rectangle") { present() }.disabled(locked)
            SideRow("Benchmarks","chart.bar.xaxis") { benchmarks() }.disabled(locked)
            SideRow("Experiments","folder") { sheet = "Experiments" }
            SideRow("Models","cpu") { sheet = "Models" }
            SideRow("Settings","gearshape") { sheet = "Settings" }
            ScrollView {
                LazyVStack(alignment:.leading,spacing:3) {
                    ForEach(["Pinned","Today","Yesterday","Previous 7 Days","Older"],id:\.self) { group in
                        let indices = history.filter { $0.section == group }
                        if !indices.isEmpty {
                            Text(group).font(.system(size:12,weight:.semibold))
                                .foregroundStyle(.secondary).padding(.leading,11).padding(.top,23).padding(.bottom,5)
                            ForEach(indices) { item in
                                historyRow(item)
                                    .disabled(locked)
                            }
                        }
                    }
                }
            }.scrollIndicators(.hidden)
        }.padding(.horizontal,12).padding(.bottom,12).background(Color(white:0.065))
    }

    @ViewBuilder var options: some View {
        VStack(alignment:.leading,spacing:18) {
            HStack {
                Text(sheet ?? "").font(.title2.bold())
                Spacer()
                Button("Done") { sheet = nil }.keyboardShortcut(.defaultAction)
            }
            if sheet == "Search" {
                TextField("Search chats or commands",text:$query).focused($searching)
                    .textFieldStyle(.roundedBorder).onAppear { searching = true }
                let hits = history.filter { $0.chat.matches(query) }
                ScrollView {
                    LazyVStack(spacing:5) {
                        ForEach(["New Chat","Playground","Benchmarks","Inspect","Settings"].filter {
                            query.isEmpty || $0.localizedCaseInsensitiveContains(query)
                        },id:\.self) { name in
                            Button(name) {
                                sheet = nil
                                switch name {
                                case "New Chat": perform(.newChat)
                                case "Playground": present()
                                case "Benchmarks": benchmarks()
                                case "Inspect": perform(.inspect)
                                case "Compare": perform(.compare)
                                default: DispatchQueue.main.async { perform(.settings) }
                                }
                            }.buttonStyle(.link).frame(maxWidth:.infinity,alignment:.leading).disabled(locked)
                        }
                        if hits.isEmpty { Text("No matching chats").foregroundStyle(.secondary).padding() }
                        ForEach(hits) { item in
                            HStack {
                                Image(systemName:item.chat.archived ? "archivebox" : "bubble.left")
                                    .foregroundStyle(.secondary)
                                historyRow(item)
                                .disabled(locked)
                            }
                        }
                    }
                }.frame(height:300)
                Text("Includes archived chats. Opening one restores it.").font(.caption).foregroundStyle(.secondary)
            } else if sheet == "Settings" {
                Slider(value:$fontSize,in:14...22,step:1) { Text("Text size   \(Int(fontSize))") }
                Toggle("Show execution details below answers",isOn:$showEvidence)
            } else if sheet == "Models" {
                ForEach(chatModels,id:\.self) { name in
                    HStack {
                        VStack(alignment:.leading,spacing:4) {
                            Text(name).font(.headline)
                            Text("Rust · one prediction per independent message").foregroundStyle(.secondary)
                            Text("Engineering preview · DEL4 qualification pending").font(.caption).foregroundStyle(.secondary)
                        }
                        Spacer()
                        ModelInfo(name:name, live:name == doc.model ? left.profile : right.profile)
                        if name == doc.model { Image(systemName:"checkmark").foregroundStyle(ice) }
                        else { Button(doc.actions.isEmpty ? "Select" : "New Chat") { choose(name) }.disabled(locked) }
                    }
                }
            } else {
                Button("Open saved experiment…") { sheet = nil; NSDocumentController.shared.openDocument(nil) }
                Button("Replay this conversation") { sheet = nil; execute(nil) }.disabled(locked || doc.actions.isEmpty)
                if let export {
                    Button("Export chats as .qlmpreview…") { sheet = nil; DispatchQueue.main.async { export() } }
                    Text("History and drafts save locally. Exports omit drafts.").foregroundStyle(.secondary)
                } else { Text(temporary ? "Temporary chats are discarded when you end the session." : "⌘S saves this document.").foregroundStyle(.secondary) }
                ScrollView {
                    VStack(alignment:.leading,spacing:10) {
                        ForEach(turns.indices,id:\.self) { i in
                            Button("\(i+1)   " + turns[i].description) {
                                jump(left,i); jump(right,i); page = "Inspect"; inspectorOpen = true; sheet = nil
                            }.lineLimit(2).buttonStyle(.link)
                        }
                    }.frame(maxWidth:.infinity,alignment:.leading)
                }.frame(maxHeight:200)
            }
        }.padding(24).frame(width:430)
    }

    func choose(_ model: String) {
        sheet = nil
        guard doc.model != model else { return }
        if !doc.actions.isEmpty { newModel(model); return }
        cancel()
        doc.other = "Off"
        doc.model = model
    }

    func setComparison(_ name: String) {
        guard name != doc.other else { return }
        right.stop()
        error = ""
        doc.other = name
        guard compare else { return }
        if !ready {
            if !doc.actions.isEmpty { execute(nil) }
            return
        }
        let id = generation
        let actions = doc.actions
        syncing = true
        Task { @MainActor in
            defer { if generation == id { syncing = false } }
            do {
                try await right.start(name)
                for (i,a) in actions.enumerated() {
                    guard generation == id else { return }
                    try await right.play(a,history:Array(actions.prefix(i)))
                }
            } catch {
                guard generation == id else { return }
                right.stop()
                doc.other = "Off"
                self.error = error.localizedDescription
            }
        }
    }

    var canEdit: Bool { false }
    func chip(_ name: String,_ symbol: String) -> some View {
        HStack(spacing:6) {
            Image(systemName:symbol)
            Text(name).lineLimit(1)
            Image(systemName:"chevron.down").font(.system(size:9,weight:.medium))
        }.font(.system(size:13,weight:.medium)).padding(.horizontal,11).frame(height:31)
            .background(.white.opacity(0.075),in:Capsule())
    }

    private func sendDraft() {
        guard !ComposerReturn.blocked(draft, locked:locked) else { return }
        submit(Action(mode:"Continue",text:draft,limit:1))
    }

    var composer: some View {
        let blocked = ComposerReturn.blocked(draft, locked:locked)
        return VStack(alignment:.leading,spacing:16) {
            if draft.utf8.count > 4096 { Text("Use at most 4096 UTF-8 bytes.").foregroundStyle(.orange) }
            TextField("Enter a prefix to predict the next token…",
                      text:$draft,axis:.vertical).focused($composing).lineLimit(1...6)
                .font(.system(size:fontSize)).textFieldStyle(.plain)
                .background(ComposerReturn(focused:composing, send:sendDraft, recall:{
                    if draft.isEmpty && !locked, let last = doc.actions.last(where:{ $0.mode != "Edit" }) {
                        mode = last.mode; draft = last.text
                    }
                }))
                .padding(.horizontal,6).padding(.top,4)
            HStack(spacing:8) {
                Text("Next token · independent turns").font(.caption).foregroundStyle(.secondary)
                Spacer()
                Menu {
                    if !doc.actions.isEmpty { Text("Switching models starts a new chat") }
                    ForEach(chatModels,id:\.self) { name in Button(name) { choose(name) } }
                } label: { chip(doc.model,"cpu") }
                    .menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize().disabled(locked)
                ModelInfo(name:doc.model, live:left.profile)
                if busy {
                    Button { stopOutput() } label: {
                        Image(systemName:"stop.fill").frame(width:34,height:34).background(.white.opacity(0.12),in:Circle())
                    }.keyboardShortcut(.cancelAction).help("Stop")
                } else {
                    Button(action:sendDraft) {
                        Image(systemName:"arrow.up").font(.system(size:17,weight:.semibold))
                            .foregroundStyle(blocked ? Color.secondary : Color.black)
                            .frame(width:34,height:34).background(blocked ? Color.white.opacity(0.10) : ice,in:Circle())
                    }.keyboardShortcut(.return,modifiers:.command).disabled(blocked).help("Return to send · Shift–Return for a new line")
                }
            }.buttonStyle(.plain)
        }.padding(15).background(Color(white:0.155),in:RoundedRectangle(cornerRadius:23,style:.continuous))
        .frame(maxWidth:790).padding(.horizontal,22).padding(.bottom,20).padding(.top,8)
    }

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

struct TimelineBar: View {
    @ObservedObject var lane: Lane
    var body: some View {
        HStack {
            Button { lane.inspect(lane.cursor-1) } label: { Image(systemName:"chevron.left") }.disabled(lane.cursor == 0)
            Slider(value:Binding(get:{ Double(lane.cursor) },set:{ lane.inspect(Int($0)) }),
                   in:0...Double(max(1,lane.frames.count-1)),step:1).disabled(lane.frames.count < 2)
            Button { lane.inspect(lane.cursor+1) } label: { Image(systemName:"chevron.right") }
                .disabled(lane.cursor+1 >= lane.frames.count)
            if let f = lane.frame {
                Text("Turn \(f.turn+1) · \(f.step)").font(.caption.monospacedDigit())
            }
        }.buttonStyle(.plain).padding(10)
    }
}

private struct ModelInfo: View {
    let name: String
    let live: ModelProfile?
    @State private var showing = false

    var body: some View {
        Button { showing.toggle() } label: {
            Image(systemName:"info.circle").font(.body)
                .foregroundStyle(.secondary).frame(width:24,height:28).contentShape(Rectangle())
        }
        .buttonStyle(.plain).accessibilityLabel("Model details for " + name)
        .help("Model details")
        .popover(isPresented:$showing) {
            let loaded = live?.name == name
            VStack(alignment:.leading, spacing:14) {
                HStack {
                    Text(name).font(.title3.bold())
                    Spacer()
                    Button { showing = false } label: { Image(systemName:"xmark.circle.fill") }
                        .buttonStyle(.plain).foregroundStyle(.secondary).accessibilityLabel("Close")
                }
                if !loaded {
                    Text("Load a prompt to verify the worker and checkpoint.")
                    Text("Try “Lily gave Tom the apple. Lily gave Sam the pear. Tom ate the”").textSelection(.enabled)
                } else if let profile = loaded ? live : ModelProfile.catalogue[name] {
                    Label(loaded ? "Loaded in this session" : "Configured at build time",
                          systemImage:loaded ? "checkmark.circle.fill" : "gearshape")
                        .foregroundStyle(loaded ? ice : Color.secondary)
                    Text(profile.weights + (profile.experimental ? " · Experimental engine" : " · Frozen engine"))
                        .fontWeight(.medium)
                    VStack(alignment:.leading,spacing:7) {
                        identifier("Checkpoint",profile.modelID)
                        identifier("Engine",profile.engine)
                        identifier("Manifest",profile.manifest)
                    }.padding(11).background(.primary.opacity(0.05),in:RoundedRectangle(cornerRadius:12))
                    VStack(alignment:.leading,spacing:6) {
                        Text("Checkpoint features").font(.headline)
                        Text(features(profile))
                        Text(profile.sections.contains("capabilities/1") ?
                             "Acquired capability library declared" : "No acquired capability library declared")
                            .foregroundStyle(.secondary)
                        Text("Context limit · \(profile.context) IDs")
                        if let evidence = profile.evidence {
                            Text(evidence ? "Step evidence supported where available" : "Step evidence API unavailable")
                        } else {
                            Text("Session evidence is checked on load.").foregroundStyle(.secondary)
                        }
                    }
                    Divider()
                    Label("Engineering preview · DEL4 qualification pending",systemImage:"flask")
                        .font(.callout).foregroundStyle(.secondary)
                } else {
                    Text("Model metadata unavailable. Check local checkpoint files and reload.")
                }
            }.fixedSize(horizontal:false,vertical:true).padding(20).frame(width:384)
        }
    }

    private func features(_ profile: ModelProfile) -> String {
        let names = [("numeric-read/1","Numeric reads"),("story-read/1","Story reads"),
                     ("slots/1","Slots"),("exact-memory/1","Exact memory"),("spell/1","Spelling")]
        let labels = names.filter { profile.sections.contains($0.0) }.map { $0.1 }
        return labels.isEmpty ? "Feature details unavailable" : labels.joined(separator:" · ")
    }

    private func identifier(_ title: String, _ value: String) -> some View {
        HStack {
            Text(title).foregroundStyle(.secondary)
            Spacer()
            Text(String(value.prefix(12))).monospaced().textSelection(.enabled).help(value)
            Button {
                NSPasteboard.general.clearContents()
                NSPasteboard.general.setString(value,forType:.string)
            } label: { Image(systemName:"doc.on.doc").frame(width:24,height:22) }
                .buttonStyle(.plain).help("Copy full " + title.lowercased() + " ID")
                .accessibilityLabel("Copy full " + title.lowercased() + " ID")
        }
    }
}
