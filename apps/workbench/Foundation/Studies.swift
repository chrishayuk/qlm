import Foundation

struct Measurement {
    let score:Evaluation, original:Data, elapsed:Int, model:OpenModel
    let fileBytes:Int?
    func match(_ other:Measurement) throws {
        let l = score, r = other.score
        guard l.engine == r.engine, l.version == r.version, l.protocol == r.protocol,
              l.population_sha256 == r.population_sha256, l.vocabulary_pin == r.vocabulary_pin,
              l.targets == r.targets, l.unknown == r.unknown else {
            throw failure("Different engine, protocol, population, vocabulary or target coverage. Comparison refused.")
        }
    }
}

struct Comparison:Decodable {
    struct Change:Decodable {
        let story,line,slot,outcome:Int
        let delta:Double, before,after:[Double]
        init(from decoder:Decoder) throws {
            var row = try decoder.unkeyedContainer()
            story = try row.decode(Int.self); line = try row.decode(Int.self)
            slot = try row.decode(Int.self); outcome = try row.decode(Int.self)
            delta = try row.decode(Double.self)
            before = try row.decode([Double].self); after = try row.decode([Double].self)
            guard row.isAtEnd, before.count == 4, after.count == 4 else { throw failure("Unexpected score tuple.") }
        }
    }
    let improved,degraded,unchanged:Int
    let left,right:String
    let positions:[Change]
}

enum Panel {
    static let sha = "0cb99f376cd5da73841985085bf5295591ca94b7339840591a0c64094645016b"
    static let pins = [
        "142668c5f4238738a0501108deeaa31a97caa21e8c11e313993f66ff62532cdb",
        "aed76e84dbad4a794e555836c42b2fced300d46d99e93bcd6a60c1183cdb3295",
        "c285c1712bc0f249647d0ccdd521904e80b1539b23e0d842e497d2316e11f181"
    ]
    static func verified(_ url:URL) throws -> Data {
        let raw = try bounded(url,limit:100_000)
        guard digest(raw) == sha else { throw failure("Expected the original TinyStories validation 100–199 NUL file. Digest mismatch.") }
        return raw
    }
    static func prompt(_ url:URL) throws -> String {
        // Frozen public coordinate from scripts/qualify/case133/identity.json.
        let data = try verified(url)
        let stories = data.split(separator:0,omittingEmptySubsequences:false)
        guard stories.count == 100 else { throw failure("Wrong split.") }
        let prefix = Data(stories[33].prefix(457))
        guard digest(prefix) == "3963213e26883a3eac3cbbe17ab33b33df1daef02dcfc1af96de64ec4373276b",
              let text = String(data:prefix,encoding:.utf8) else { throw failure("Unexpected case context.") }
        return text
    }
}

struct Intervention {
    let before,off,restored:Prediction
    let receipts:[Data]
    let prefix:String
    let isCase:Bool
    func export() throws -> Data {
        try jsonData(["prompt":prefix,"scope":"joint_and_dependents","steps":0,"limit":2048,
                      "responses":receipts.map { String(decoding:$0,as:UTF8.self) }] as Object)
    }
}

extension WorkbenchCLI {
    // File metadata and opaque transport only. The public Runtime opens every revision.
    private func artifacts(_ url:URL) throws -> [URL] {
        let fs = FileManager.default
        let sidecars = try fs.contentsOfDirectory(at:url.deletingLastPathComponent(),includingPropertiesForKeys:nil)
            .filter { $0.lastPathComponent.hasPrefix(url.lastPathComponent+".") && $0.pathExtension == "pack" }
        let files = [url] + sidecars
        guard files.count <= 64, try files.allSatisfy({
            let v = try $0.resourceValues(forKeys:[.isRegularFileKey,.isSymbolicLinkKey])
            return v.isRegularFile == true && v.isSymbolicLink != true
        }) else { throw failure("Supply a closed model and its local companion files.") }
        return files
    }
    private func bytes(_ files:[URL]) throws -> Int {
        try files.reduce(0) { total,url in
            guard let n = try url.resourceValues(forKeys:[.fileSizeKey]).fileSize, n <= 1_000_000_000-total else {
                throw failure("Local model copy exceeds 1 GB.")
            }
            return total + n
        }
    }
    func measure(_ model:OpenModel,input:URL,nul:Bool) async throws -> Measurement {
        struct Response:Decodable {
            struct Capture:Decodable { let pin,operation:String; let elapsed_ns:Int }
            let result:Evaluation,telemetry:Capture
        }
        let request = UUID().uuidString
        let capture = #"{"level":"SUMMARY","request":"\#(request)","experiment":"workbench","max_events":32,"max_bytes":16384,"every":1}"#
        let args = ["evaluate",model.reference,"--input",input.path,"--suite","foundation.next.v1","--capture",capture]
        let raw = try await invoke(args + (nul ? ["--format","nul"]:[]) + Self.limits,timeout:240,outputLimit:64_000_000)
        let reply = try JSONDecoder().decode(Response.self,from:raw)
        let score = reply.result
        let header = Data("{\"result\":".utf8)
        guard score.pin == model.id, score.protocol == "foundation.next.v1", score.protocol == model.info.capabilities.benchmark,
              score.engine == model.info.engine, score.version == model.info.version, score.targets > 0,
              score.vocabulary_pin == model.info.vocabulary_pin, reply.telemetry.pin == model.id,
              reply.telemetry.operation == "model.evaluate",raw.starts(with:header),
              let end = raw.range(of:Data(",\"telemetry\":".utf8),options:.backwards) else {
            throw failure("Unrecognised report or different model, protocol or vocabulary.")
        }
        // Keep the exact compact result bytes. Re-encoding through NSNumber can invalidate a fingerprint.
        let result = raw.subdata(in:header.count..<end.lowerBound)
        let size = try await storage(model)
        return Measurement(score:score,original:result,elapsed:reply.telemetry.elapsed_ns,model:model,fileBytes:size)
    }
    func compare(_ l:Measurement,_ r:Measurement) async throws -> Comparison {
        try l.match(r)
        let raw = try await pairedBytes(l.original,r.original,model:r.model)
        struct Reply:Decodable { let result:Comparison }
        let c = try JSONDecoder().decode(Reply.self,from:raw).result
        guard c.left == l.model.id, c.right == r.model.id, c.positions.count == l.score.targets,
              c.improved+c.degraded+c.unchanged == c.positions.count else { throw failure("Pair coverage or identity changed.") }
        return c
    }
    func intervene(_ model:OpenModel,prefix:String,expected:String?,isCase:Bool) async throws -> Intervention {
        let fs = FileManager.default
        let dir = fs.temporaryDirectory.appendingPathComponent(UUID().uuidString,isDirectory:true)
        try fs.createDirectory(at:dir,withIntermediateDirectories:false,attributes:[.posixPermissions:0o700])
        defer { try? fs.removeItem(at:dir) }
        let files = try artifacts(model.url)
        _ = try bytes(files)
        guard model.info.enabled, model.info.capabilities.authority == "joint_and_dependents",
              !["-wal","-shm","-journal"].contains(where:{ fs.fileExists(atPath:model.url.path+$0) }) else {
            throw failure("A closed, enabled model with joint authority is required.")
        }
        for file in files {
            try Task.checkCancellation()
            try fs.copyItem(at:file,to:dir.appendingPathComponent(file.lastPathComponent))
        }
        let copy = dir.appendingPathComponent(model.url.lastPathComponent)
        let base = try await open(copy)
        guard base.id == model.id else { throw failure("Select the latest head. Historical revisions are read-only.") }
        func publish(_ parent:OpenModel,_ enabled:Bool) async throws -> OpenModel {
            let raw = try await call(["authority",parent.reference,"--enabled",enabled ? "true":"false"])
            let info = try JSONDecoder().decode(RuntimeInfo.self,from:raw)
            guard info.parent == parent.id,info.enabled == enabled,info.pin != parent.id else { throw failure("Unexpected transition.") }
            return try await open(copy,pin:info.pin)
        }
        func observe(_ item:OpenModel) async throws -> (Prediction,Data) {
            struct Reply:Decodable { let result:Prediction }
            let args = ["run",item.reference,"--prompt",prefix,"--steps","0","--limit","2048"]
            let data = try await invoke(args+Self.limits.dropLast()+["2048"],timeout:120)
            let row = try JSONDecoder().decode(Reply.self,from:data).result
            try row.check(item.id,limit:2048)
            guard row.evidence.offset == 0,row.evidence.items.count == row.evidence.total else {
                throw failure("More than 2,048 witnesses. Exact whole-row verification requires the complete page.")
            }
            return (row,data)
        }
        let (a,rawA) = try await observe(base)
        guard expected == nil || expected == a.row_pin else { throw failure("The selected prediction changed.") }
        let withdrawn = try await publish(base,false)
        let (b,rawB) = try await observe(withdrawn)
        let restored = try await publish(withdrawn,true)
        let (c,rawC) = try await observe(restored)
        let original = String(decoding:rawA,as:UTF8.self)
        let restoredText = String(decoding:rawC,as:UTF8.self)
        let key = "\"pin\":\"\(c.pin)\""
        guard restoredText.components(separatedBy:key).count == 2,
              restoredText.replacingOccurrences(of:key,with:"\"pin\":\"\(a.pin)\"").utf8.elementsEqual(original.utf8),
              a.row_pin == c.row_pin, a.forms == b.forms else { throw failure("Exact restoration failed.") }
        if isCase {
            guard a.evidence.stages.count == 3, a.evidence.stages.allSatisfy({ $0.top == 177 }),
                  a.pin == Panel.pins.last, a.row_pin == "0c55af82b831ed0fea8815c408e1c18d40dc64c05e22d181aa02d6c6f41f0ba4",
                  a.evidence.total == 1458,a.mass.count == 1593,a.ranked.first == 177,a.forms[177] == "of" else {
                throw failure("Case 133 no longer matches the pinned public qualification.")
            }
        }
        return Intervention(before:a,off:b,restored:c,receipts:[rawA,rawB,rawC],prefix:prefix,isCase:isCase)
    }
}

struct SuiteReport:Decodable {
    struct Totals:Decodable { let total,known,scored,hits:Int; let accuracy:Double?,phrase_hits,within_budget:Int? }
    struct Example:Decodable,Identifiable {
        let id,prompt,actual,expected,row_pin:String
        let gold_id:Int?,reason:String?,within_budget:Bool?
        let known:Bool,hit:Bool?,phrase_hit:Bool?,rank:Int?,gold_mass:Double?,stop:String
    }
    let `protocol`,pin,engine,vocabulary_pin,population_sha256,report_sha256:String
    let fixture_sha256,version:String
    let cases:[Example],summary:Totals

}
extension WorkbenchCLI {
    func suite(_ entry:Definition,model:OpenModel,source:URL? = nil) async throws -> (SuiteReport,Data) {
        guard entry.runnable else { throw failure("Unavailable suite.") }
        struct Reply:Decodable { let result:SuiteReport }
        var args = ["evaluate",model.reference,"--suite",entry.id]
        if entry.pinned {
            guard let source else { throw failure("This diagnostic requires the original pinned JSONL file.") }
            try entry.verifyInput(source)
            args += ["--input",source.path]
        }
        let data = try await invoke(args+Self.limits,timeout:420,outputLimit:64_000_000)
        let report = try JSONDecoder().decode(Reply.self,from:data).result
        guard report.protocol == entry.id, report.pin == model.id, report.engine == model.info.engine,
              report.vocabulary_pin == model.info.vocabulary_pin,report.population_sha256.count == 64,
              report.version == model.info.version, report.fixture_sha256 == entry.fixture_sha256,
              report.summary.total > 0, report.summary.total == entry.count,
              !entry.pinned || (report.summary.within_budget != nil && report.cases.allSatisfy { $0.within_budget != nil && $0.reason != nil }),
               (0...report.summary.total).contains(report.summary.known),
              (0...report.summary.total).contains(report.summary.scored),
              (0...report.summary.scored).contains(report.summary.hits),
              (report.summary.scored == 0) == (report.summary.accuracy == nil),
              report.report_sha256.count == 64,report.summary.total == report.cases.count,
              Set(report.cases.map(\.id)).count == report.cases.count,
              report.cases.allSatisfy({ $0.row_pin.count == 64 }) else { throw failure("Invalid suite report.") }
        return (report,data)
    }
}

extension WorkbenchCLI {
    func pairedBytes(_ l:Data,_ r:Data,model:OpenModel) async throws -> Data {
        guard l.count+r.count < 30_000_000 else { throw failure("Paired reports exceed the 30 MB input budget.") }
        let params = Data("{\"left\":".utf8) + l + Data(",\"right\":".utf8) + r + Data("}".utf8)
        return try await request("benchmark.compare",model:model,params:params)
    }
    func request(_ method:String,model:OpenModel,params:Data,limit:Int = 32) async throws -> Data {
        guard ["benchmark.compare","benchmark.position","model.resources","experiment.evidence","model.learning","benchmark.curve"].contains(method),
              (1...4096).contains(limit), params.count < 32_000_000 else { throw failure("Unsupported request or exceeded budget.") }
        let path = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at:path) }
        guard FileManager.default.createFile(atPath:path.path,contents:params,attributes:[.posixPermissions:0o600]) else {
            throw failure("Could not stage comparison.")
        }
        let args = ["call",model.reference,"--method",method,"--params",path.path]
        return try await invoke(args+Self.limits.dropLast()+[String(limit)],timeout:180,outputLimit:64_000_000)
    }
}
