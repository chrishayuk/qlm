import Foundation

struct MessagePair: Codable, Identifiable {
    let id: UUID
    let model: ModelPin
    let receipt: TurnReceipt
    let result: TurnResult
    enum CodingKeys: CodingKey { case id, model, receipt }
    init(model: ModelPin, receipt: TurnReceipt, id: UUID = UUID()) throws {
        let value = try receipt.read()
        guard value.model.pin == model.checkpoint, value.model.engine == model.engine else {
            throw failure("Turn belongs to another model or worker.")
        }
        self.model = model
        self.receipt = receipt
        self.result = value
        self.id = id
    }
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy:CodingKeys.self)
        try self.init(model:c.decode(ModelPin.self,forKey:.model),receipt:c.decode(TurnReceipt.self,forKey:.receipt),
                      id:c.decode(UUID.self,forKey:.id))
    }
    var history: TurnHistory {
        TurnHistory(user:result.request.prompt,assistant:result.continuation,checkpoint_id:model.id,sha256:receipt.sha256)
    }
}

struct Conversation: Identifiable,Codable {
    var id = UUID()
    var title = ""
    var completion = true
    var pinned = false
    var updated = Date()
    var messages = [MessagePair]()
    var display: String { title.isEmpty ? String(messages.first?.history.user.prefix(60) ?? "New chat") : title }
    var text: String { messages.map { "You\n"+$0.history.user+"\n\nQLM\n"+$0.history.assistant }.joined(separator:"\n\n") }
    func validate() throws {
        guard messages.count <= 33, title.utf8.count < 2048, Set(messages.map(\.id)).count == messages.count else {
            throw failure("Conversation exceeds limits or repeats a turn.")
        }
        var history = [TurnHistory]()
        for pair in messages {
            guard pair.result.request.history == history else { throw failure("Turn history is incomplete or has changed.") }
            if !completion { history.append(pair.history) }
        }
    }
    func branch(through count:Int) -> Self {
        var value = Conversation()
        value.completion = completion
        value.messages = Array(messages.prefix(count))
        value.title = "Branch · "+String(display.prefix(64))
        return value
    }
    static func load(_ url:URL) throws -> Self {
        let value = try JSONDecoder().decode(Self.self,from:bounded(url,limit:32_000_000))
        try value.validate()
        return value
    }
    func save(_ url:URL) throws {
        try validate()
        let data = try JSONEncoder().encode(self)
        guard data.count <= 32_000_000 else { throw failure("Conversation exceeds 32 MB.") }
        try data.write(to:url,options:.atomic)
    }
}
