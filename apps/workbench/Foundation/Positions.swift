import Foundation

struct PositionReport:Decodable {
    struct Credit:Decodable { let top1,top5,top10:Double }
    let pin,report_sha256,population_sha256,prompt,target,row_pin,schema:String
    let story,line,slot,outcome,prompt_bytes:Int
    let bits,mass:Double
    let credit:Credit
    let unknown:Bool
    let prediction:Prediction
    func validate(_ point:Measurement,change:Comparison.Change,expected:[Double]) throws {
        try prediction.check(point.model.id)
        guard schema == "qlm.position.v1",pin == point.model.id,population_sha256 == point.score.population_sha256,
              report_sha256 == point.score.report_sha256,story == change.story,line == change.line,slot == change.slot,
              outcome == change.outcome,prompt_bytes == prompt.utf8.count,row_pin == prediction.row_pin,
              prediction.mass.indices.contains(outcome),prediction.mass[outcome] == mass,
              expected == [bits,credit.top1,credit.top5,credit.top10] else {
            throw failure("Runtime did not reproduce the selected position, mass and credits.")
        }
    }
}

struct EvidencePair:Decodable {
    struct Side:Decodable {
        let pin,row_pin:String
        let mass:[Double]
        let target_mass:Double
        let selected:Bool
    }
    struct Use:Decodable {
        let definition:Int
        let scope:String
        let left_admitted,right_admitted:Bool?
        let left_index,right_index:Int?
        let same_prompt_occurrence:Bool
    }
    let schema,prompt,vocabulary_pin,historical_identity:String
    let outcome:Int
    let left,right:Side
    let matched_uses:[Use]?
    let truncated:Bool
}

extension WorkbenchCLI {
    func storage(_ model:OpenModel) async throws -> Int? {
        guard model.info.capabilities.storage_version == 1 else { return nil }
        struct Reply:Decodable {
            struct Size:Decodable { let scope,selected_pin:String; let total_bytes:Int }
            let result:Size
        }
        let data = try await request("model.resources",model:model,params:Data("{}".utf8))
        let size = try JSONDecoder().decode(Reply.self,from:data).result
        guard size.selected_pin == model.id,size.scope == "whole_repository",size.total_bytes > 0 else { throw failure("Invalid repository accounting.") }
        return size.total_bytes
    }
    func position(_ change:Comparison.Change,point:Measurement,held:URL,expected:[Double]) async throws -> PositionReport {
        guard point.model.info.capabilities.position_version == 1 else { throw failure("This Runtime cannot open individual targets.") }
        // Pass the exact stories to Runtime. Swift never computes the prefix or interprets word boundaries.
        let stories = try Panel.verified(held).split(separator:0,omittingEmptySubsequences:false).map { String(decoding:$0,as:UTF8.self) }
        var params = try jsonData(["story":change.story,"line":change.line,"slot":change.slot,
                                   "stories":stories,"limit":8,"offset":0] as Object)
        params.removeLast()
        params += Data(",\"report\":".utf8) + point.original + Data("}".utf8)
        struct Reply:Decodable { let result:PositionReport }
        let data = try await request("benchmark.position",model:point.model,params:params)
        let value = try JSONDecoder().decode(Reply.self,from:data).result
        try value.validate(point,change:change,expected:expected)
        return value
    }
    func evidence(_ pair:RowComparison,id:Int) async throws -> EvidencePair {
        try pair.validate()
        guard pair.firstModel.url.standardizedFileURL == pair.secondModel.url.standardizedFileURL,
              pair.secondModel.info.capabilities.evidence_pair_version == 1,
              pair.first.prediction.forms.indices.contains(id) else {
            throw failure("Matched uses require two revisions in the same repository and Runtime evidence support.")
        }
        let params = try jsonData(["previous_pin":pair.firstModel.id,"prompt":pair.first.prefix,"outcome":id,"limit":4096] as Object)
        struct Reply:Decodable { let result:EvidencePair }
        let raw = try await request("experiment.evidence",model:pair.secondModel,params:params,limit:4096)
        let result = try JSONDecoder().decode(Reply.self,from:raw).result
        guard result.schema == "qlm.evidence_pair.v1", result.truncated == (result.matched_uses == nil), result.outcome == id, result.prompt.utf8.elementsEqual(pair.first.prefix.utf8),
              result.vocabulary_pin == pair.firstModel.info.vocabulary_pin,
              result.left.pin == pair.firstModel.id, result.right.pin == pair.secondModel.id,
              result.left.row_pin == pair.first.prediction.row_pin,result.right.row_pin == pair.second.prediction.row_pin,
              result.left.mass == pair.first.prediction.mass,result.right.mass == pair.second.prediction.mass else {
            throw failure("The paired evidence did not match both original predictions.")
        }
        return result
    }
}

struct Efficiency:Decodable {
    struct Point:Decodable { let pin,report_sha256:String }
    struct Change:Decodable {
        let left,right:String
        let net_bits_saved_per_added_story:Double
        let full_top1_credit_gained,full_top1_credit_lost,full_top1_credit_retained:Int
    }
    let schema,population_sha256,vocabulary_pin:String
    let pairs:[Change],points:[Point]
}
extension WorkbenchCLI {
    func efficiency(_ measurements:[Measurement]) async throws -> Efficiency? {
        guard let last = measurements.last, measurements.count > 1,
              measurements.allSatisfy({ $0.model.info.capabilities.learning_version == 1 &&
                                         $0.model.info.capabilities.curve_version == 1 }) else { return nil }
        var input = Data("{\"points\":[".utf8)
        for (index,point) in measurements.enumerated() {
            try last.match(point)
            let learning = try await request("model.learning",model:point.model,params:Data("{}".utf8))
            let head = Data("{\"result\":".utf8)
            guard learning.starts(with:head),let end = learning.lastIndex(of:125),end > head.count else {
                throw failure("Unexpected learning report.")
            }
            if index != 0 { input.append(44) }
            input += Data("{\"report\":".utf8) + point.original + Data(",\"learning\":".utf8)
            input += learning.subdata(in:head.count..<end)
            input.append(125)
        }
        input += Data("]}".utf8)
        let raw = try await request("benchmark.curve",model:last.model,params:input)
        struct Reply:Decodable { let result:Efficiency }
        let curve = try JSONDecoder().decode(Reply.self,from:raw).result
        let ids = measurements.map(\.model.id)
        guard curve.schema == "qlm.curve.v1",curve.population_sha256 == last.score.population_sha256,
              curve.vocabulary_pin == last.score.vocabulary_pin,curve.points.map(\.pin) == ids,
              curve.pairs.map(\.left) == Array(ids.dropLast()),curve.pairs.map(\.right) == Array(ids.dropFirst()),
              curve.points.map(\.report_sha256) == measurements.map(\.score.report_sha256) else {
            throw failure("Mismatched learning and evaluation reports.")
        }
        return curve
    }
}
