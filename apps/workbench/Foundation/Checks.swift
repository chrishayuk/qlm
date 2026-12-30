import Foundation

@main struct FoundationChecks {
    static func main() async throws {
        let args = CommandLine.arguments
        let root = URL(fileURLWithPath:args[2]), data = URL(fileURLWithPath:args[3])
        try FileManager.default.createDirectory(at:root,withIntermediateDirectories:true)
        let client = WorkbenchCLI(cli:URL(fileURLWithPath:args[1]),root:root)
        let a = try await client.fit(data.appendingPathComponent("lesson.txt"))
        let b = try await client.fit(data.appendingPathComponent("append.txt"),parent:a)
        let original = try await client.open(a.url,pin:a.id)
        precondition(original.id == a.id && b.info.stories == 120 && a.info.stories == 100)
        let probe = try await client.inspect(a,prompt:"Jo has a blue kite . Jo has a",offset:100)
        let page = probe.prediction.evidence
        precondition(page.matched == 153 && page.admitted == 152 && page.excluded == 1)
        precondition(page.items.first?.admitted == false && page.items.first?.scope == "prompt")
        precondition(page.items.dropFirst().allSatisfy { $0.admitted })
        var thread = Conversation()
        let text = "Jo has a red"
        let first = try await client.turn(original,conversation:thread,text:text,count:4,seed:nil)
        try await client.verify(original,receipt:first.receipt)
        thread.messages.append(first)
        let second = try await client.turn(b,conversation:thread,text:"Ada has a blue",count:4,seed:7)
        precondition(second.result.request.history.isEmpty)
        thread.completion = false
        let next = try await client.turn(b,conversation:thread,text:"Jo likes",count:4,seed:7)
        precondition(next.result.request.history == [first.history])
        thread.messages.append(next)
        let file = root.appendingPathComponent("thread.qlmchat")
        try thread.save(file)
        let reopened = try Conversation.load(file)
        try await client.verify(b,receipt:reopened.messages[1].receipt)
        let pick = try await client.word(a,receipt:first.receipt,index:1)
        let row = try await client.inspect(a,prompt:pick.prefix)
        precondition(row.prediction.row_pin == pick.prediction.row_pin && row.prediction.mass == pick.prediction.mass)
        let damaged = TurnReceipt(record:first.receipt.record+" ",sha256:first.receipt.sha256)
        precondition((try? damaged.read()) == nil)
        do { try await client.verify(b,receipt:first.receipt); fatalError("Cross-model replay accepted") }
        catch is RPCError {}
        let panel = try await client.evaluate(a,input:data.appendingPathComponent("held.txt"))
        let items = try await client.catalogue(a)
        let noMetric = Data(#"{"id":"frozen","title":"Frozen","executable":false,"reason":"Requires another protocol."}"#.utf8)
        let unavailable = try JSONDecoder().decode(Definition.self,from:noMetric)
        precondition(!unavailable.executable && unavailable.metric == nil)
        guard items.contains(where: { $0.id == panel.0.protocol && $0.executable }) else { throw failure("Executable benchmark absent.") }
        print("Foundation-only PASS",a.id,b.id,pick.prediction.row_pin,panel.0.targets,items.count)
    }
}
