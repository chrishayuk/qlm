import SwiftUI

@MainActor final class Library: ObservableObject {
    private let history = LocalHistory()
    @Published var book: Notebook?
    @Published var failure: String?

    init() { load() }
    func load() {
        do {
            book = try history.read()
            failure = nil
        } catch { failure = error.localizedDescription }
    }
    func save(_ next: Notebook) {
        book = next
        do { try history.save(next); failure = nil }
        catch { failure = error.localizedDescription }
    }
}

struct Home: View {
    @StateObject private var library = Library()
    @State private var temporary: Notebook?
    @State private var exporting = false
    var body: some View {
        VStack(spacing:0) {
            if let error = library.failure {
                HStack {
                    Label("History unavailable · " + error,systemImage:"exclamationmark.triangle")
                    if let book = library.book {
                        Button("Retry save") { library.save(book) }
                        Button("Export copy") { exporting = true }
                    } else { Button("Retry") { library.load() } }
                }.padding()
            }
            if temporary != nil {
                ConversationWindow(book:Binding(get:{ temporary ?? Notebook() },set:{ if temporary != nil { temporary = $0 } }),
                                   local:true, temporary:true, toggleTemporary:{ temporary = nil }).id("temporary")
            } else if library.book != nil {
                ConversationWindow(book:Binding(get:{ library.book! },set:{ library.save($0) }),
                                   local:true,export:{ exporting = true },toggleTemporary:{
                                       var book = Notebook()
                                       if let original = library.book { book.chats[0].model = original.chats[original.active].model }
                                       temporary = book
                                   })
            }
        }.frame(minWidth:780,minHeight:590)
        .task { await EngineServer.shared.start() }
        .fileExporter(isPresented:$exporting,document:library.book?.portable,
                      contentType:Notebook.readableContentTypes[0],defaultFilename:"QLM Conversations") { result in
            if case .failure(let e) = result { library.failure = e.localizedDescription }
        }
    }
}

struct HistoryItem: Identifiable {
    let index: Int
    let chat: Experiment
    var id: UUID { chat.id }
    var title: String { chat.title }
    var section: String {
        if chat.archived { return "Archived" }
        if chat.pinned { return "Pinned" }
        return chat.section(now:Date(),calendar:.current)
    }
}

struct ConversationWindow: View {
    @Binding var book: Notebook
    var local = false
    var export: (() -> Void)? = nil
    var temporary = false
    var toggleTemporary: (() -> Void)? = nil
    @State private var rename: HistoryItem?
    @State private var title = ""
    @State private var drafts: [UUID:String] = [:]
    @State private var deletion: HistoryItem?
    @State private var replayOnSwitch = false
    @State private var inspectTarget: UUID?

    var body: some View {
        let index = book.active
        let chatID = book.chats[index].id
        let history = book.chats.enumerated().map { i,c in
            HistoryItem(index:i,chat:c)
        }.sorted { ($0.chat.updated ?? .distantPast) > ($1.chat.updated ?? .distantPast) }
        let draft = Binding<String>(get:{
            local ? book.chats.first { $0.id == chatID }?.draft ?? "" : drafts[chatID] ?? ""
        },set:{ value in
            if local && book.chats[book.active].id == chatID {
                book.chats[book.active].draft = value
            } else if !local { drafts[chatID] = value }
        })
        let chat = Binding<Experiment>(get: {
            book.chats.first { $0.id == chatID } ?? Experiment()
        }, set: { value in
            if book.chats[book.active].id == chatID { book.chats[book.active] = value }
        })
        Studio(doc:chat, draft:draft, inspectTarget:$inspectTarget, local:local, export:export, temporary:temporary, toggleTemporary:toggleTemporary,
               change:{ item,command in
                   if case .rename = command { title = item.title; rename = item }
                   else { change(item.id,command) }
               },
               history:history, active:index, requestDelete:{ deletion = $0 }, replayOnSwitch:replayOnSwitch, newModel:{ model in
                   replayOnSwitch = false
                   var copy = book
                   copy.chats.append(Experiment(model:model))
                   copy.active = copy.chats.count - 1
                   book = copy
               }) { destination in
            if let destination {
                guard destination != book.active else { return }
                replayOnSwitch = true
                book.active = destination
            } else {
                replayOnSwitch = false
                var copy = book
                copy.startConversation()
                book = copy
            }
        }
        .id(chatID)
        .alert("Rename chat",isPresented:Binding(get:{ rename != nil },set:{ if !$0 { rename = nil } }),
               presenting:rename) { item in
            TextField("Title",text:$title)
            Button("Rename") { change(item.id,.rename(title)) }
            Button("Cancel",role:.cancel) {}
        }
        .alert(item:$deletion) { item in
            Alert(title:Text("Delete chat?"),
                  message:Text("Remove “" + String(item.title.prefix(90)) + "” and its turns from this document?"),
                  primaryButton:.destructive(Text("Delete Chat")) {
                      var copy = book
                      copy.deleteChat(item.id)
                      drafts[item.id] = nil
                      if item.id == chatID { replayOnSwitch = true }
                      book = copy
                  }, secondaryButton:.cancel())
        }
    }

    func change(_ id: UUID,_ command: ChatCommand) {
        var copy = book
        copy.change(id,command)
        if copy.chats[copy.active].id != book.chats[book.active].id { replayOnSwitch = true }
        book = copy
    }
}

enum Shortcut: Equatable {
    case newChat, search, settings, sidebar, inspector, chat, inspect, compare, larger, smaller
}

final class MenuHub: ObservableObject {
    @Published var request: Shortcut?
}

private struct ChatKey: FocusedValueKey {
    typealias Value = (Shortcut) -> Void
}
extension FocusedValues {
    var chatAction: ((Shortcut) -> Void)? {
        get { self[ChatKey.self] }
        set { self[ChatKey.self] = newValue }
    }
}

@MainActor final class Relaunch: NSObject {
    static let shared = Relaunch()
    private var pending = false

    func request() {
        guard !pending else { return }
        pending = true
        NSApp.activate(ignoringOtherApps:true)
        let alert = NSAlert()
        alert.messageText = "Relaunch QLM Workbench?"
        alert.informativeText = "Saved chats and drafts will remain. Temporary chats, unsaved results and live traces will be cleared. Active runs will stop."
        alert.addButton(withTitle:"Relaunch")
        alert.addButton(withTitle:"Cancel").keyEquivalent = "\u{1b}"
        guard alert.runModal() == .alertFirstButtonReturn else { pending = false; return }
        NSDocumentController.shared.closeAllDocuments(withDelegate:self,
            didCloseAllSelector:#selector(finished(_:didCloseAll:contextInfo:)),contextInfo:nil)
    }

    @objc private func finished(_ controller:NSDocumentController, didCloseAll closed:Bool,
                                contextInfo:UnsafeMutableRawPointer?) {
        guard closed else { pending = false; return }
        // Wait for this PID to exit before asking Launch Services to open the same bundle.
        // Pass the path as an argument so spaces and shell characters are safe.
        let helper = Process()
        helper.executableURL = URL(fileURLWithPath:"/bin/sh")
        helper.arguments = ["-c", """
            count=0
            while kill -0 "$1" 2>/dev/null; do
                count=$((count+1))
                [ "$count" -lt 200 ] || exit 1
                /bin/sleep 0.1
            done
            exec /usr/bin/open "$2"
            """, "workbench-relaunch", String(ProcessInfo.processInfo.processIdentifier), Bundle.main.bundleURL.path]
        helper.standardInput = FileHandle.nullDevice
        do {
            try helper.run()
            NSApp.terminate(nil)
        } catch {
            pending = false
            NSAlert(error:error).runModal()
        }
    }
}

struct TrayMenu: View {
    let hub: MenuHub
    @Environment(\.openWindow) private var openWindow

    private func show(_ action: Shortcut? = nil) {
        hub.request = action
        openWindow(id:"home")
        NSApp.activate(ignoringOtherApps:true)
    }

    var body: some View {
        Button("Open QLM Workbench",systemImage:"macwindow") { show() }
        Divider()
        Button("New Chat",systemImage:"square.and.pencil") { show(.newChat) }
        Button("Search Chats…",systemImage:"magnifyingglass") { show(.search) }
        Button("Open Experiment…",systemImage:"folder") {
            NSApp.activate(ignoringOtherApps:true)
            NSDocumentController.shared.openDocument(nil)
        }
        Divider()
        Button("Settings…",systemImage:"gearshape") { show(.settings) }
        Divider()
        Button("Relaunch QLM Workbench…",systemImage:"arrow.clockwise") { Relaunch.shared.request() }
        Button("Quit QLM Workbench",systemImage:"power") { NSApp.terminate(nil) }
    }
}

struct WorkbenchCommands: Commands {
    let hub: MenuHub
    @FocusedValue(\.chatAction) private var action
    @Environment(\.openWindow) private var openWindow
    func run(_ shortcut: Shortcut) {
        if let action { action(shortcut) }
        else {
            hub.request = shortcut
            openWindow(id:"home")
        }
    }
    var body: some Commands {
        CommandGroup(before:.appTermination) {
            Button("Relaunch QLM Workbench…") { Relaunch.shared.request() }
        }
        CommandGroup(replacing:.newItem) {
            Button("New Chat") { run(.newChat) }.keyboardShortcut("n")
            Button("New Experiment") { NSDocumentController.shared.newDocument(nil) }
                .keyboardShortcut("n",modifiers:[.command,.shift])
            Button("Open Experiment…") { NSDocumentController.shared.openDocument(nil) }
                .keyboardShortcut("o")
        }
        CommandGroup(replacing:.appSettings) {
            Button("Settings…") { run(.settings) }.keyboardShortcut(",")
        }
        CommandMenu("Conversation") {
            Button("Search Chats…") { run(.search) }.keyboardShortcut("k")
            Button("Find Conversation…") { run(.search) }.keyboardShortcut("f")
            Divider()
            Button("Chat") { run(.chat) }.keyboardShortcut("1")
            Button("Inspect") { run(.inspect) }.keyboardShortcut("2")
            Divider()
            Button("Toggle Sidebar") { run(.sidebar) }.keyboardShortcut("b")
            Button("Toggle Inspector") { run(.inspector) }.keyboardShortcut("i")
            Button("Larger Text") { run(.larger) }.keyboardShortcut("+")
            Button("Smaller Text") { run(.smaller) }.keyboardShortcut("-")
        }
    }
}
