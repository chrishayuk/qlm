import SwiftUI

struct WorkbenchSidebar: View {
    @ObservedObject var lab: Lab
    @State private var query = ""
    var matching:[Conversation] {
        lab.threads.filter { item in
            query.isEmpty || item.display.localizedCaseInsensitiveContains(query) || item.text.localizedCaseInsensitiveContains(query)
        }.sorted { $0.pinned != $1.pinned ? $0.pinned : $0.updated > $1.updated }
    }
    var body: some View {
        VStack(alignment:.leading,spacing:8) {
            HStack {
                Image(systemName:"circle.hexagongrid.fill").foregroundStyle(.teal).font(.title)
                Text("QLM").font(.title2.bold())
                Spacer()
                SettingsLink { Image(systemName:"gearshape") }
                    .buttonStyle(.plain).help("Settings").accessibilityLabel("Settings")
                Button { lab.activate(Conversation()) } label: { Image(systemName:"square.and.pencil") }
                    .keyboardShortcut("n").help("New chat").accessibilityLabel("New chat").disabled(lab.temporary)
            }.padding(.bottom,10)
            destination(.chat)
            destination(.play)
            Button {
                lab.page = .models
            } label: { Label("Laboratory",systemImage:"flask").frame(maxWidth:.infinity,alignment:.leading).padding(7) }
                .buttonStyle(.plain).font(.headline)
            #if FOUNDATION2
            destination(.tokenization).padding(.leading,14)
            #endif
            ForEach([Workspace.models,.training,.evaluation,.curves,.learning,.graph,.notebook,.history]) { page in
                destination(page).padding(.leading,14)
            }
            Divider().padding(.vertical,4)
            if lab.temporary {
                Button("End temporary chat",systemImage:"eye.slash") { lab.toggleTemporary() }
            } else {
                TextField("Search chats",text:$query).textFieldStyle(.roundedBorder)
                ScrollView {
                    LazyVStack(alignment:.leading,spacing:5) {
                        ForEach(matching) { chat in
                            Button { lab.activate(chat) } label: {
                                Label(chat.display,systemImage:chat.pinned ? "pin.fill" : "bubble.left")
                                    .lineLimit(1).frame(maxWidth:.infinity,alignment:.leading).padding(7)
                                    .background(lab.page == .chat && lab.conversation.id == chat.id ? Color.primary.opacity(0.08) : .clear,in:RoundedRectangle(cornerRadius:7))
                            }.buttonStyle(.plain).help(chat.display)
                        }
                    }
                }
                if !lab.recentError.isEmpty { Text(lab.recentError).font(.caption).foregroundStyle(.orange) }
            }
            Spacer(minLength:0)
            Button("Open conversation…",systemImage:"folder") { lab.chatImport() }
                .buttonStyle(.plain).foregroundStyle(.secondary).disabled(lab.temporary)
        }.padding(14).navigationSplitViewColumnWidth(min:195,ideal:226,max:310).disabled(lab.busy)
    }
    func destination(_ page:Workspace) -> some View {
        Button { lab.page = page } label: {
            Label(page.rawValue,systemImage:page.symbol)
                .font(page == .chat || page == .play ? .headline : .body)
                .frame(maxWidth:.infinity,alignment:.leading).padding(7)
                .foregroundStyle(lab.page == page ? Color.white : .primary)
                .background(lab.page == page ? Color.accentColor : .clear,in:RoundedRectangle(cornerRadius:7))
        }.buttonStyle(.plain)
    }
}

struct ChatView: View {
    @ObservedObject var lab: Lab
    @State private var rename = false
    @State private var trash = false
    @State private var title = ""
    @FocusState private var writing: Bool
    var empty: Bool { lab.conversation.messages.isEmpty }
    var body: some View {
        VStack(spacing:0) {
            header
            HStack {
                Picker("Input",selection:$lab.conversation.completion) {
                    Text("Complete text").tag(true)
                    Text("Chat").tag(false)
                }.labelsHidden().pickerStyle(.segmented).frame(width:230).disabled(!empty || lab.busy)
                Text(lab.conversation.completion ? "Only the current text goes to QLM." : "Literal transcript · this learner has no instruction training.")
                    .font(.callout).foregroundStyle(.secondary)
                Spacer()
                if !empty { Button("New thread") { lab.activate(Conversation()) }.disabled(lab.temporary || lab.busy) }
            }.padding(.horizontal,18).padding(.bottom,12)
            Divider()
            ScrollViewReader { reader in
                ScrollView {
                    VStack(alignment:.leading,spacing:28) {
                        if empty { welcome }
                        ForEach(lab.conversation.messages.indices,id:\.self) { i in
                            ChatPairView(lab:lab,pair:lab.conversation.messages[i],number:i)
                                .id(lab.conversation.messages[i].id)
                        }
                        if lab.busy { ProgressView(lab.status).controlSize(.small) }
                        Color.clear.frame(height:2).id("bottom")
                    }.frame(maxWidth:770,alignment:.leading).padding(30)
                        .frame(maxWidth:.infinity)
                }
                .onChange(of:lab.conversation.messages.last?.id) { _,_ in
                    reader.scrollTo("bottom",anchor:.bottom)
                }
                .onAppear { reader.scrollTo("bottom",anchor:.bottom); writing = true }
            }
            composer
        }
        .alert("Rename chat",isPresented:$rename) {
            TextField("Title",text:$title)
            Button("Rename") { var value = lab.conversation; value.title = String(title.prefix(160)); lab.updateChat(value) }
            Button("Cancel",role:.cancel) {}
        }
        .confirmationDialog("Move chat to Trash?",isPresented:$trash) {
            Button("Move to Trash",role:.destructive) { lab.trashChat() }
        }
    }
    var header: some View {
        HStack(spacing:12) {
            Text(lab.temporary ? "Temporary chat" : lab.conversation.display).font(.headline).lineLimit(1)
            Spacer()
            if lab.current?.chat == true {
                Picker("Model",selection:$lab.selected) {
                    ForEach(lab.models.filter(\.chat)) { model in Text(model.pin.name).tag(model.id) }
                }.labelsHidden().frame(maxWidth:300).help("Model for the next reply")
            } else {
                Button("Choose model") { lab.page = .models }
            }
            Button(lab.temporary ? "End temporary" : "Temporary",systemImage:"eye.slash") { lab.toggleTemporary() }
                .help("Temporary chats are excluded from saved history.")
            Menu {
                Button("Rename…") { title = lab.conversation.display; rename = true }.disabled(lab.temporary)
                Button(lab.conversation.pinned ? "Unpin" : "Pin") {
                    var value = lab.conversation; value.pinned.toggle(); lab.updateChat(value)
                }.disabled(lab.temporary)
                Button("Duplicate") { let item = lab.conversation.branch(through:lab.conversation.messages.count); lab.activate(item); lab.updateChat(item) }
                    .disabled(lab.temporary || empty)
                Divider()
                Button("Copy conversation") { lab.copyText(lab.conversation.text) }.disabled(empty)
                Button("Export conversation…") { lab.chatExport() }.disabled(empty || lab.temporary)
                Button("Verify replay") { lab.replayChat() }.disabled(empty)
                Divider()
                Button("Move to Trash…",role:.destructive) { trash = true }.disabled(empty || lab.temporary)
            } label: { Image(systemName:"ellipsis.circle").font(.title2) }
                .menuStyle(.borderlessButton).fixedSize().accessibilityLabel("Conversation actions")
        }.padding(16).disabled(lab.busy)
    }
    var welcome: some View {
        VStack(spacing:15) {
            Image(systemName:"circle.hexagongrid.fill").font(.system(size:47)).foregroundStyle(.teal)
            Text(lab.conversation.completion ? "Continue a passage" : "Start a conversation").font(.largeTitle.bold())
            Text(lab.temporary ? "This chat won’t appear in history. End this session to return to your chats." :
                    "Try a story opening, then select a generated word to see its evidence.")
                .foregroundStyle(.secondary).multilineTextAlignment(.center)
            HStack {
                ForEach(["Once upon a time","The little girl","One day, a rabbit"],id:\.self) { prefix in
                    Button(prefix) { lab.draft = prefix; writing = true }.buttonStyle(.bordered)
                }
            }
        }.frame(maxWidth:.infinity).padding(.top, 90)
    }
    var composer: some View {
        VStack(alignment:.leading,spacing:10) {
            if lab.current?.chat != true {
                Button("Select a Foundation model") {
                    if let first = lab.models.first(where:\.chat) { lab.selected = first.id }
                    else { lab.page = .models }
                }
            }
            if let last = lab.conversation.messages.last, last.model.id != lab.selected {
                Text(lab.conversation.completion ? "Only the new text goes to the selected model." : "Previous replies keep their original checkpoints. The next model receives the transcript.").font(.callout)
            }
            TextField("Message QLM",text:$lab.draft,axis:.vertical)
                .textFieldStyle(.plain).font(.title3).lineLimit(2...6)
                .focused($writing).disabled(lab.busy)
                .onSubmit { lab.sendMessage() }
            HStack(spacing:12) {
                Stepper("Up to \(lab.wordBudget) words",value:$lab.wordBudget,in:1...32).fixedSize()
                Toggle("Sample",isOn:$lab.sample)
                Text("Seed")
                TextField("Seed",value:$lab.chatSeed,format:.number.grouping(.never)).frame(width:78)
                Spacer()
                if lab.busy {
                    Button("Stop",systemImage:"stop.fill") { lab.job?.cancel() }
                } else {
                    Button("Send",systemImage:"arrow.up") { lab.sendMessage() }.buttonStyle(.borderedProminent)
                        .keyboardShortcut(.return,modifiers:[])
                        .disabled(lab.current?.chat != true || lab.draft.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty)
                }
            }
        }.padding(17).background(.regularMaterial,in:RoundedRectangle(cornerRadius:18))
            .overlay(RoundedRectangle(cornerRadius:18).stroke(.quaternary))
            .frame(maxWidth:790).padding(.horizontal,24).padding(.bottom,16)
    }
}

struct ChatPairView: View {
    @ObservedObject var lab: Lab
    let pair: MessagePair
    let number: Int
    @State private var expanded = false
    var body: some View {
        let run = pair.result.prediction
        VStack(alignment:.leading,spacing:13) {
            HStack {
                Spacer(minLength:60)
                Text(pair.history.user).font(.title3).textSelection(.enabled).padding(13)
                    .background(.quaternary,in:RoundedRectangle(cornerRadius:16))
            }
            Label(pair.model.name,systemImage:"circle.hexagongrid.fill").foregroundStyle(.secondary).font(.callout)
            if pair.history.assistant.isEmpty {
                Text("No text returned · \(run.stop)").foregroundStyle(.secondary)
            } else {
                Text(pair.history.assistant).font(.title3).lineSpacing(5).textSelection(.enabled)
            }
            HStack(spacing:12) {
                Button("Inspect \(run.steps.count) \(run.steps.count == 1 ? "step" : "steps")",systemImage:"point.3.connected.trianglepath.dotted") { expanded.toggle() }
                    .disabled(run.steps.isEmpty)
                Button("Copy",systemImage:"doc.on.doc") { lab.copyText(pair.history.assistant) }
                if !lab.temporary {
                    Button("Branch",systemImage:"arrow.triangle.branch") {
                        let chat = lab.conversation.branch(through:number+1)
                        lab.activate(chat); lab.updateChat(chat)
                    }
                }
                Spacer()
                Text("Stop · \(run.stop)").foregroundStyle(.secondary)
            }.font(.callout).buttonStyle(.borderless)
            if expanded {
                Text("Select a word to open its prediction in Playground.").font(.callout).foregroundStyle(.secondary)
                LazyVGrid(columns:[GridItem(.adaptive(minimum:110))],alignment:.leading,spacing:8) {
                    ForEach(run.steps.indices,id:\.self) { index in
                        let draw = run.steps[index]
                        Button { lab.inspectWord(pair,index:index) } label: {
                            VStack(alignment:.leading) {
                                Text("\(index+1)  "+draw.form).bold().lineLimit(1)
                                Text(draw.probability,format:.percent.precision(.fractionLength(3))).monospacedDigit()
                                    .foregroundStyle(.secondary)
                            }.frame(maxWidth:.infinity,alignment:.leading).padding(6)
                        }
                    }
                }
            }
        }.disabled(lab.busy)
    }
}
