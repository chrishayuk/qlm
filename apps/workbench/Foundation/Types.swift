import Foundation

struct RPCError: LocalizedError {
    let message:String
    var errorDescription:String? { message }
}
struct ModelPin: Codable, Equatable, Identifiable {
    let checkpoint, engine, name:String
    var id:String { checkpoint }
}
struct OpenModel: Identifiable {
    let url:URL
    let info:RuntimeInfo
    var id:String { info.pin }
    var reference:String { url.path + "@" + id }
    var chat:Bool { info.capabilities.experiment_version == 1 }
    var pin:ModelPin {
        ModelPin(checkpoint:id,engine:info.engine,name:"\(info.stories) stories · \(id.prefix(8))")
    }
}
struct RuntimeInfo: Decodable {
    struct Features: Decodable {
        let experiment_version, catalogue_version:Int
        let authority, benchmark:String
    }
    let schema, engine, pin, vocabulary_pin, version:String
    let stories, tokens:Int
    let enabled:Bool
    let capabilities:Features
    let parent:String?
    func validate() throws {
        guard schema == "qlm.runtime.v1", engine == "qlm-foundation/2", pin.count == 64,
              pin.allSatisfy(\.isHexDigit), stories > 0, tokens > 0 else { throw failure("Incompatible public Runtime.") }
    }
}
struct Prediction:Decodable {
    struct Step:Decodable,Equatable {
        let form, row_pin:String
        let index, outcome:Int
        let probability:Double
    }
    struct Evidence:Decodable {
        struct Location:Decodable {
            let story:Int?
            let line, slot:Int
            var label:String { (story.map { "Story \($0)" } ?? "Prompt") + " · line \(line) · slot \(slot)" }
        }
        struct Item:Decodable {
            let admitted:Bool
            struct Use:Decodable { let direction, lag, prompt_slot:Int; let source:Location }
            let definition, index, outcome:Int
            let scope:String
            let target:Location
            let uses:[Use]
        }
        let items:[Item]
        let inspected, offset, total, matched, admitted, excluded:Int
    }
    let pin, row_pin, continuation, stop:String
    let forms:[String], mass:[Double], ranked:[Int]
    let steps:[Step]
    let evidence:Evidence
    func check(_ expected:String) throws {
        guard pin == expected, row_pin.count == 64, !forms.isEmpty, forms.count == mass.count,
              !ranked.isEmpty, ranked.allSatisfy(forms.indices.contains), mass.allSatisfy({(0...1).contains($0)}),
              evidence.total == evidence.matched, evidence.admitted >= 0, evidence.excluded >= 0,
              evidence.matched >= evidence.admitted, evidence.matched - evidence.admitted == evidence.excluded,
              evidence.items.count <= 32, evidence.items.allSatisfy({ forms.indices.contains($0.outcome) }),
              steps.enumerated().allSatisfy({ $0.offset == $0.element.index && forms.indices.contains($0.element.outcome) })
        else { throw failure("Runtime returned an inconsistent prediction.") }
    }
}
struct TurnHistory: Codable,Equatable {
    let user,assistant,checkpoint_id,sha256:String
}
struct TurnRequest:Codable,Equatable {
    let history:[TurnHistory]
    let prompt:String
    let max_tokens:Int
    let seed:Int?
    let limit:Int
}
struct TurnResult:Decodable {
    let schema,context:String
    let request:TurnRequest
    let prediction:Prediction
    let model:RuntimeInfo
    var continuation:String { prediction.continuation }
}
struct TurnReceipt:Codable,Equatable {
    let record,sha256:String
    func read() throws -> TurnResult {
        let data = Data(record.utf8)
        guard data.count <= 4_000_000, digest(data) == sha256 else { throw failure("Damaged turn receipt.") }
        let value = try JSONDecoder().decode(TurnResult.self,from:data)
        try value.model.validate()
        try value.prediction.check(value.model.pin)
        guard value.schema == "qlm.turn.v2", value.prediction.steps.count <= value.request.max_tokens,
              (1...32).contains(value.request.max_tokens) else { throw failure("Unexpected conversation contract.") }
        return value
    }
}
struct Inspection {
    let prefix:String
    let prediction:Prediction
    let receipt:TurnReceipt?
    let index:Int?
    let raw:Data
}
struct Evaluation:Decodable {
    let pin, population_sha256, vocabulary_pin, engine, version, `protocol`:String
    let bits,perplexity,top1,top5,top10:Double
    let targets,unknown:Int
}

struct Definition: Decodable, Identifiable {
    let id,title:String
    let metric,reason:String?
    let executable:Bool
}
