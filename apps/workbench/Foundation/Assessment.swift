import Foundation

extension Definition {
    var embedded:Bool { executable && input == "embedded" && ["foundation.lt.v1","foundation.cap.v1","foundation.arithmetic.v1"].contains(id) }
    var pinned:Bool {
        guard executable, input == "pinned_jsonl", let file else { return false }
        return ["babi","svamp","prontoqa","lambada","arc_easy"].contains { file == $0+".jsonl" && id == "foundation."+$0+".prefix.v1" }
    }
    var runnable:Bool { embedded || pinned }
    func verifyInput(_ url:URL) throws {
        guard pinned,digest(try bounded(url,limit:32_000_000)) == fixture_sha256 else {
            throw failure("The selected file does not match the required dataset fingerprint.")
        }
    }
}

struct SuiteRun {
    let report:SuiteReport
    let envelope:Data
    var result:Data {
        get throws {
            // Preserve compact Runtime result bytes including float representations.
            let head = Data("{\"result\":".utf8)
            var data = envelope
            while data.last == 10 || data.last == 13 { data.removeLast() }
            guard data.starts(with:head), data.last == 125 else { throw failure("Unexpected suite envelope.") }
            return data.subdata(in:head.count..<(data.count-1))
        }
    }
}

struct SuiteContrast {
    struct Pair:Decodable {
        struct Verdict:Decodable {
            let id,change:String
            let same_row:Bool
            let left,right:Bool?
        }
        let improved,degraded,unchanged,unscored:Int
        let left,right,left_report,right_report,`protocol`:String
        let cases:[Verdict]
    }
    let comparison:Pair
    let baseline:SuiteRun
    let changes:[String:Pair.Verdict]
    let originals:[String:SuiteReport.Example]
    init(left:SuiteRun,right:SuiteRun,comparison p:Pair) throws {
        let a = left.report, b = right.report
        guard p.left == a.pin, p.right == b.pin, p.protocol == b.protocol, p.left_report == a.report_sha256,
              p.right_report == b.report_sha256, p.cases.map(\.id) == a.cases.map(\.id),
              p.cases.map(\.id) == b.cases.map(\.id), Set(p.cases.map(\.id)).count == p.cases.count,
              p.cases.map(\.left) == a.cases.map(\.hit), p.cases.map(\.right) == b.cases.map(\.hit)
        else { throw failure("Runtime returned different reports, selections or verdicts.") }
        baseline = left; comparison = p
        changes = Dictionary(uniqueKeysWithValues:p.cases.map { ($0.id,$0) })
        originals = Dictionary(uniqueKeysWithValues:a.cases.map { ($0.id,$0) })
    }
}

enum CaseFilter:String,CaseIterable {
    case all = "All", miss = "Misses", known = "Known misses", absent = "Outside coverage"
    case unknownStop = "Unknown stop", different = "Different output", overBudget = "Over budget"
    case unscored = "Unscored", hit = "Hits", changed = "Changed row", regression = "Regressed", improved = "Improved"
    func includes(_ example:SuiteReport.Example,pair:SuiteContrast.Pair.Verdict?) -> Bool {
        switch self {
        case .all:return true
        case .miss:return example.hit == false
        case .known:return example.known && example.hit == false
        case .absent:return !example.known
        case .unknownStop:return example.reason == "unknown_stop"
        case .different:return example.reason == "different_output"
        case .overBudget:return example.known && example.within_budget == false
        case .unscored:return example.hit == nil
        case .hit:return example.hit == true
        case .changed:return pair?.same_row == false
        case .regression:return pair?.change == "degraded"
        case .improved:return pair?.change == "improved"
        }
    }
}

struct RowComparison {
    let first,second:Inspection
    let firstModel,secondModel:OpenModel
    let label:String
    let target:Int?
    func validate() throws {
        guard firstModel.id != secondModel.id,
              firstModel.info.engine == secondModel.info.engine,
              firstModel.info.version == secondModel.info.version,
              firstModel.info.vocabulary_pin == secondModel.info.vocabulary_pin,
              first.prefix.utf8.elementsEqual(second.prefix.utf8),
              first.prediction.pin == firstModel.id,second.prediction.pin == secondModel.id,
              first.prediction.forms == second.prediction.forms,
              target.map(first.prediction.forms.indices.contains) ?? true else {
            throw failure("This comparison needs two compatible pins, the same prompt and ordered vocabulary.")
        }
    }
}

extension WorkbenchCLI {
    func compareSuites(_ left:SuiteRun,_ right:SuiteRun,model:OpenModel) async throws -> SuiteContrast {
        let a = left.report, b = right.report
        guard a.pin != b.pin,b.pin == model.id,a.engine == b.engine,a.version == b.version,
              a.protocol == b.protocol,a.population_sha256 == b.population_sha256,
              a.fixture_sha256 == b.fixture_sha256,a.vocabulary_pin == b.vocabulary_pin else {
            throw failure("Suite, population, fixture, engine or vocabulary mismatch.")
        }
        struct Reply:Decodable { let result:SuiteContrast.Pair }
        let raw = try await pairedBytes(left.result,right.result,model:model)
        let pair = try JSONDecoder().decode(Reply.self,from:raw).result
        return try SuiteContrast(left:left,right:right,comparison:pair)
    }

    func compareRows(_ a:OpenModel,_ b:OpenModel,prompt:String,label:String,target:Int? = nil,
                     pins:(String,String)? = nil) async throws -> RowComparison {
        let before = try await inspect(a,prompt:prompt)
        let after = try await inspect(b,prompt:prompt)
        let result = RowComparison(first:before,second:after,firstModel:a,secondModel:b,label:label,target:target)
        try result.validate()
        if let pins {
            guard pins.0 == before.prediction.row_pin,pins.1 == after.prediction.row_pin else {
                throw failure("The recorded benchmark rows did not replay.")
            }
        }
        return result
    }
}

extension SuiteReport {
    var coverageTitle:String { self.protocol == "foundation.lt.v1" ? "Key present":"Gold forms present" }
    var coverageDetail:String {
        switch self.protocol {
        case "foundation.lt.v1":return "A key counts as present if it occurs inside a vocabulary form. This does not establish that the answer can be generated in context."
        case "foundation.cap.v1":return "Gold forms outside the vocabulary are unscored. Runtime reports rank only for known forms."
        case "foundation.arithmetic.v1":return "One exact decimal form is required. Missing forms count as misses. This score cannot isolate arithmetic ability."
        default:return "Exact greedy prefix diagnostic. Absent forms count as misses. Scores cannot be compared with the archived harness."
        }
    }
    func coverage(for example:Example) -> String {
        if self.protocol == "foundation.lt.v1" {
            return example.known ? "Key present":"Key absent"
        }
        if let reason = example.reason { return reason.replacingOccurrences(of:"_",with:" ") }
        return example.known ? "Exact form present":"Exact form absent"
    }
}
