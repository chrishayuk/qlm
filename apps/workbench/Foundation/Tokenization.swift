import Foundation

struct TokenizationReport: Decodable {
    struct Word: Decodable { let start, end: Int; let identity: String }
    struct Evidence: Decodable { let train, checks: Int; let gain: Double; let contributes: Bool }
    struct Span: Decodable { let start, end: Int; let form: String; let evidence: Evidence }
    struct Score: Decodable { let bits, stop_bits: Double; let bits_per_byte: Double? }
    struct Invention: Decodable {
        struct Proposal: Decodable { let form: String; let probability: Double; let sources: [String] }
        struct Generation: Decodable { let text, stop: String }
        let word, generation_prefix: String
        let proposed, generated: Bool
        let proposals: [Proposal]
        let generation: Generation
        let spelling: Score
    }
    struct Intervention: Decodable {
        let key, status: String
        let before, withdrawn, restored: [Double]?
    }
    struct WordSource: Decodable, Equatable {
        let name: String
        let contributes: Bool
        let checks: Int
        let gain: Double
        let preceding_words: Int?
    }
    struct Audit: Decodable {
        struct Place: Decodable { let story, start, end: Int }
        struct Check: Decodable { let occurrence: Place; let next: Int; let prior, candidate: Double; let context: String }
        struct Matched: Decodable { let improved, degraded: Int; let net: Double }
        let witnesses: [Check]
        let matched: Matched?
    }
    let text, pin: String
    let stories: Int
    let words: [Word]
    let spans: [Span]
    let bytes: [UInt8]
    let score: Score
    let proposals: [Invention.Proposal]
    let invention: Invention
    let intervention: Intervention
    let sources: [WordSource]
    let evidence: String
    let audit: Audit?
}

/// One prompt read three times: as learned, with one word source withdrawn, and after restoring it.
struct SourceTrial {
    struct Reading: Decodable {
        let pin: String
        let proposals: [TokenizationReport.Invention.Proposal]
        let score: TokenizationReport.Score
        let sources: [TokenizationReport.WordSource]
    }
    let name, text: String
    let stories: Int
    let original, withdrawn: Reading
}

extension WorkbenchCLI {
    func tokenize(text: String, word: String, stories: Int, key: String) async throws -> TokenizationReport {
        struct Response: Decodable { let schema: String; let result: TokenizationReport }
        let fs = FileManager.default
        let dir = fs.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        guard text.utf8.count <= 512, (1...96).contains(word.utf8.count), (1...16).contains(key.utf8.count)
        else { throw failure("Check UTF-8 limits for text, invented form and span.") }
        try fs.createDirectory(at:dir,withIntermediateDirectories:false,attributes:[.posixPermissions:0o700])
        defer { try? fs.removeItem(at:dir) }
        let args = ["tokenization","demo",dir.appendingPathComponent("lesson.db").path,
                    "--stories",String(stories),"--input","-"]
        // Foundation.Process may decompose UTF-8 in arguments on macOS.
        let input = try JSONEncoder().encode(["text":text,"word":word,"withdraw":key])
        let data = try await invoke(args, input:input, timeout:120)
        let reply = try JSONDecoder().decode(Response.self, from:data)
        let r = reply.result
        guard reply.schema == "qlm.tokenization.v1", r.bytes.elementsEqual(text.utf8), r.stories == stories,
              r.invention.word.utf8.elementsEqual(word.utf8), r.intervention.key.utf8.elementsEqual(key.utf8),
              r.words.allSatisfy({ $0.start >= 0 && $0.start < $0.end && $0.end <= r.bytes.count }),
              r.intervention.status == "unavailable" ||
              (r.intervention.status == "restored" && r.intervention.before?.count == 257 &&
               r.intervention.withdrawn?.count == 257 && r.intervention.before == r.intervention.restored)
        else { throw failure("Tokenization report does not match this request.") }
        return r
    }

    /// Withdraw one word source from a temporary model, read the prompt again, then restore it and
    /// require every number to return. The repository is removed afterwards.
    func withoutSource(_ name: String, text: String, stories: Int) async throws -> SourceTrial {
        struct Response<T: Decodable>: Decodable { let schema: String; let result: T }
        struct Head: Decodable { let pin: String; let sources: [TokenizationReport.WordSource] }
        let fs = FileManager.default
        let dir = fs.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        guard (1...512).contains(text.utf8.count), name.utf8.count <= 32 else { throw failure("Check the prompt length.") }
        try fs.createDirectory(at:dir,withIntermediateDirectories:false,attributes:[.posixPermissions:0o700])
        defer { try? fs.removeItem(at:dir) }
        let db = dir.appendingPathComponent("lesson.db").path
        let input = try JSONEncoder().encode(["text":text,"word":"flibberwock"])
        func run<T: Decodable>(_ args: [String], stdin: Data = Data()) async throws -> T {
            let data = try await invoke(["tokenization"]+args, input:stdin, timeout:120)
            let reply = try JSONDecoder().decode(Response<T>.self, from:data)
            guard reply.schema == "qlm.tokenization.v1" else { throw failure("Unexpected tokenization reply.") }
            return reply.result
        }
        func read(_ pin: String) async throws -> SourceTrial.Reading {
            let r: SourceTrial.Reading = try await run(["inspect",db,"--pin",pin,"--input","-"], stdin:input)
            guard r.pin == pin else { throw failure("The prompt was read at another revision.") }
            return r
        }
        let first: SourceTrial.Reading = try await run(["demo",db,"--stories",String(stories),"--input","-"], stdin:input)
        let original = try await read(first.pin)
        let off: Head = try await run(["sources",db,"--pin",first.pin,"--withdraw",name])
        let withdrawn = try await read(off.pin)
        let on: Head = try await run(["sources",db,"--pin",off.pin,"--restore",name])
        let restored = try await read(on.pin)
        let same = restored.score.bits == original.score.bits && restored.sources == original.sources &&
            restored.proposals.map(\.form) == original.proposals.map(\.form) &&
            restored.proposals.map(\.probability) == original.proposals.map(\.probability)
        guard original.sources.contains(where:{ $0.name == name && $0.contributes }),
              withdrawn.sources.map(\.name) == original.sources.map(\.name),
              withdrawn.sources.allSatisfy({ $0.contributes == ($0.name != name) }),
              off.pin != first.pin, on.pin != off.pin, same
        else { throw failure("The word source was not withdrawn and restored exactly.") }
        return SourceTrial(name:name, text:text, stories:stories, original:original, withdrawn:withdrawn)
    }
}
