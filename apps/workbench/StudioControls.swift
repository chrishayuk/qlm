import SwiftUI

extension Studio {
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
                Button { talking = true } label: {
                    Label("Models",systemImage:"cpu").font(.system(size:13,weight:.medium))
                        .foregroundStyle(.secondary).padding(.horizontal,13).frame(height:29)
                }.disabled(locked).help("Load a local checkpoint and talk to it")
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
                            Text("Graph experiment · one token per prefix").foregroundStyle(.secondary)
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
            if draft.utf8.count > PreviewLimits.promptBytes { Text("Use at most \(PreviewLimits.promptBytes) UTF-8 bytes.").foregroundStyle(.orange) }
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
                Text("Independent prefixes").font(.caption).foregroundStyle(.secondary)
                if draft.isEmpty {
                    Button("Try example") {
                        draft = "Lily gave Tom the apple. Lily gave Sam the pear. Tom ate the"
                        composing = true
                    }.disabled(locked)
                }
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

struct ModelInfo: View {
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
