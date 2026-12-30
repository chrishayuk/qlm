import SwiftUI
import AppKit

extension Lab {
    func chatURL(_ id:UUID) -> URL { cli.conversations.appendingPathComponent(id.uuidString+".qlmchat") }
    func loadChats() {
        let recent = files(cli.conversations).filter { $0.pathExtension == "qlmchat" }
            .sorted { $0.modified > $1.modified }.prefix(100)
        var failures = 0, bytes = 0
        for file in recent {
            let size = (try? file.resourceValues(forKeys:[.fileSizeKey]).fileSize) ?? 0
            guard bytes + size <= 64_000_000 else { failures += 1; continue }
            do {
                let chat = try Conversation.load(file)
                guard file.lastPathComponent == chatURL(chat.id).lastPathComponent else { throw failure("Unexpected chat ID") }
                threads.append(chat)
                bytes += size
            } catch { failures += 1 }
        }
        if failures > 0 { recentError = "\(failures) chat(s) skipped. Originals preserved." }
    }
    func activate(_ chat:Conversation) {
        guard !busy else { return }
        if !temporary { drafts[conversation.id] = draft }
        temporary = false
        previousChat = nil
        conversation = chat
        draft = drafts[chat.id] ?? ""
        if let pin = chat.messages.last?.model, models.contains(where:{ $0.pin == pin }) { selected = pin.id }
        page = .chat
        problem = ""
        status = ""
    }
    func toggleTemporary() {
        if temporary {
            let restore = previousChat ?? Conversation()
            inspection = nil
            studyPrompt = ""
            activate(restore)
        } else {
            drafts[conversation.id] = draft
            previousChat = conversation
            temporary = true
            conversation = Conversation()
            draft = ""
            page = .chat
            status = ""
        }
    }
    func updateChat(_ value:Conversation) {
        conversation = value
        guard !temporary else { return }
        do {
            try value.save(chatURL(value.id))
            threads.removeAll { $0.id == value.id }
            threads.insert(value,at:0)
            recentError = ""
        } catch { recentError = "Only in memory · \(error.localizedDescription)" }
    }
    func trashChat() {
        do {
            let file = chatURL(conversation.id)
            if FileManager.default.fileExists(atPath:file.path) {
                try FileManager.default.trashItem(at:file,resultingItemURL:nil)
            }
            threads.removeAll { $0.id == conversation.id }
            let id = conversation.id
            activate(Conversation())
            drafts[id] = nil
        } catch { problem = error.localizedDescription }
    }
    func chatExport() {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "Conversation.qlmchat"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do { try conversation.save(url); status = "Exported \(url.lastPathComponent)" }
        catch { problem = error.localizedDescription }
    }
    func chatImport() {
        guard let url = choose("Open conversation") else { return }
        do {
            var chat = try Conversation.load(url)
            chat.id = UUID()
            activate(chat)
            status = "Opened offline · replay requires the original worker and revisions"
        } catch { problem = error.localizedDescription }
    }
    func copyText(_ text:String) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text,forType:.string)
        status = "Copied"
    }
    func sendMessage() {
        guard !busy,let model = current,model.chat,!draft.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty else { return }
        let text = draft, original = conversation, count = wordBudget, valueSeed = chatSeed
        perform("Generating…") { [self] in
            let message = try await cli.turn(model,conversation:original,text:text,count:count,seed:sample ? valueSeed : nil)
            try Task.checkCancellation()
            var next = original
            next.messages.append(message)
            next.updated = Date()
            updateChat(next)
            if draft == text { draft = "" }
            return ""
        }
    }
    func inspectWord(_ message:MessagePair, index:Int) {
        guard !busy else { return }
        inspection = nil; intervention = nil; note = ""
        guard let model = models.first(where:{ $0.pin == message.model }) else {
            problem = "Open the original checkpoint and worker to inspect this message."
            return
        }
        perform("Opening word…") { [self] in
            let record = try await cli.word(model,receipt:message.receipt,index:index)
            try Task.checkCancellation()
            selected = model.id
            studyPrompt = record.prefix
            inspection = record
            page = .play
            return "Verified word \(index+1) · original conversation retained"
        }
    }
    func replayChat() {
        let pairs = conversation.messages
        perform("Replaying conversation…") { [self] in
            for pair in pairs {
                guard let model = models.first(where:{ $0.pin == pair.model }) else {
                    throw failure("Open the original model and worker for \(pair.model.name).")
                }
                try await cli.verify(model,receipt:pair.receipt)
            }
            return "Verified \(pairs.count) turns · exact replay"
        }
    }
}
