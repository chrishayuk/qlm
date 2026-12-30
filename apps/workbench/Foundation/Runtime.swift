import Foundation

struct WorkbenchCLI {
    let cli,root:URL
    var conversations:URL { root.appendingPathComponent("Conversations") }
    static let operations = ["info","rpc","fit","append","evaluate","authority"]
    static let limits = ["--max-tokens","3000000","--max-stories","10000","--max-steps","32","--max-evidence","32"]
    func call(_ args:[String]) async throws -> Data {
        let data = try await invoke(args+Self.limits,timeout:240,outputLimit:64_000_000)
        guard let result = try object(data)["result"] as? Object else { throw failure("Unexpected Runtime response.") }
        return try jsonData(result)
    }
    enum Method:String {
        case run = "model.run", turn = "experiment.turn", step = "experiment.step"
        case verify = "experiment.verify", catalogue = "benchmark.catalogue"
    }
    func rpc(_ model:OpenModel,_ method:Method,_ params:Object) async throws -> Data {
        let input = try jsonData(["jsonrpc":"2.0","id":1,"method":method.rawValue,"params":params] as Object)
        let data = try await invoke(["rpc",model.reference]+Self.limits,input:input+Data([10]),timeout:120)
        let row = try object(data)
        if let error = row["error"] as? Object { throw failure(error["message"] as? String ?? "Request refused.") }
        guard row["id"] as? Int == 1, row["jsonrpc"] as? String == "2.0",
              let envelope = row["result"] as? Object, let result = envelope["result"] as? Object else {
            throw failure("Expected a versioned public reply.")
        }
        return try jsonData(result)
    }
    func open(_ url:URL,pin:String? = nil) async throws -> OpenModel {
        let data = try await call(["info",url.path + (pin.map { "@"+$0 } ?? "")])
        let info = try JSONDecoder().decode(RuntimeInfo.self,from:data)
        try info.validate()
        guard pin == nil || pin == info.pin else { throw failure("Unexpected checkpoint.") }
        return OpenModel(url:url,info:info)
    }
    func fit(_ source:URL,parent:OpenModel? = nil) async throws -> OpenModel {
        let url = parent?.url ?? root.appendingPathComponent(UUID().uuidString+".db")
        let data = try await call([parent == nil ? "fit":"append",parent?.reference ?? url.path,"--input",source.path])
        let info = try JSONDecoder().decode(RuntimeInfo.self,from:data)
        try info.validate()
        guard info.parent == parent?.id else { throw failure("Wrong parent revision.") }
        return try await open(url,pin:info.pin)
    }
    func turn(_ model:OpenModel,conversation:Conversation,text:String,count:Int,seed:Int?) async throws -> MessagePair {
        try conversation.validate()
        guard model.chat, conversation.messages.count <= 32, (1...32).contains(count), (seed ?? 0) >= 0,
              !text.isEmpty, text.utf8.count <= 65536 else { throw failure("Check conversation, seed and prompt limits.") }
        let req = TurnRequest(history:conversation.completion ? [] : conversation.messages.map(\.history),
                              prompt:text,max_tokens:count,seed:seed,limit:4)
        let raw = try await rpc(model,.turn,object(JSONEncoder().encode(req)))
        let pair = try MessagePair(model:model.pin,receipt:JSONDecoder().decode(TurnReceipt.self,from:raw))
        guard pair.result.request == req, !conversation.completion || pair.result.context.utf8.elementsEqual(text.utf8)
        else { throw failure("Runtime used different context or generation options.") }
        return pair
    }
    func verify(_ model:OpenModel,receipt:TurnReceipt) async throws {
        let reply = try await rpc(model,.verify,object(JSONEncoder().encode(receipt)))
        let value = try object(reply)
        guard value["verified"] as? Bool == true, value["sha256"] as? String == receipt.sha256 else {
            throw failure("Exact replay failed.")
        }
    }
    func word(_ model:OpenModel,receipt:TurnReceipt,index:Int,offset:Int = 0) async throws -> Inspection {
        struct Result:Decodable { let prediction:Prediction; let draw:Prediction.Step; let sha256,prefix:String }
        let turn = try receipt.read()
        let raw = try await rpc(model,.step,["receipt":try object(JSONEncoder().encode(receipt)),"index":index,"offset":offset,"limit":8])
        let row = try JSONDecoder().decode(Result.self,from:raw)
        try row.prediction.check(model.id)
        guard turn.prediction.steps.indices.contains(index), row.draw == turn.prediction.steps[index],
              row.draw.row_pin == row.prediction.row_pin, row.sha256 == receipt.sha256 else {
            throw failure("Selected draw did not replay.")
        }
        return Inspection(prefix:row.prefix,prediction:row.prediction,receipt:receipt,index:index,raw:raw)
    }
    func inspect(_ model:OpenModel,prompt:String,offset:Int = 0) async throws -> Inspection {
        let raw = try await rpc(model,.run,["prompt":prompt,"steps":0,"evidence_offset":offset,"evidence_limit":8])
        let prediction = try JSONDecoder().decode(Prediction.self,from:raw)
        try prediction.check(model.id)
        return Inspection(prefix:prompt,prediction:prediction,receipt:nil,index:nil,raw:raw)
    }
    func evaluate(_ model:OpenModel,input:URL) async throws -> (Evaluation,Data) {
        let raw = try await call(["evaluate",model.reference,"--input",input.path])
        let value = try JSONDecoder().decode(Evaluation.self,from:raw)
        guard value.pin == model.id, value.protocol == model.info.capabilities.benchmark,
              value.vocabulary_pin == model.info.vocabulary_pin, value.engine == model.info.engine,
              value.version == model.info.version, value.targets > 0 else { throw failure("Wrong panel identity.") }
        return (value,raw)
    }
}

extension WorkbenchCLI {
    func catalogue(_ model:OpenModel) async throws -> [Definition] {
        struct Reply:Decodable { let schema:String; let entries:[Definition] }
        let data = try await rpc(model,.catalogue,[:])
        let reply = try JSONDecoder().decode(Reply.self,from:data)
        let items = reply.entries
        guard reply.schema == "qlm.catalogue.v1", (1...2048).contains(items.count),
              Set(items.map(\.id)).count == items.count,
              items.allSatisfy({ $0.executable ? $0.metric != nil : $0.reason != nil }) else {
            throw failure("Unrecognised Runtime catalogue or missing availability metadata.")
        }
        return items
    }
}
