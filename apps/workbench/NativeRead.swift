import Foundation

// UI transport only. Rust loads the frozen model, edits the graph and scores the prefix.
struct DEL4Read: Decodable, Equatable {
    struct Prediction: Decodable, Equatable { let token: String; let prob: Double }
    struct Path: Decodable, Equatable { let rule, query, source, end, distance: Int; let suppressed: Bool; let before, mass: Double }
    struct Failure: Decodable, LocalizedError {
        let error: String
        var errorDescription: String? { error }
    }
    let scores: [Prediction]
    let tokens: [String]
    let handles: [Int]
    let paths: [Path]
    let veto: Int?

    let generated: Int
    let answer: String
    struct Row: Decodable, Equatable {
        let distribution: Distribution
        let interventions: [Distribution]?
        let text: String
        let ids: [Int]
        let error: String?
    }
    struct Distribution: Decodable, Equatable {
        let evidence: Evidence
        let links: [[Int]]
        let vocab: [String]
        let log_probs: [Double]
        let replay_equal: Bool
    }
    struct Evidence: Decodable, Equatable { let tokens: [[Int]]; let decisions: [Decision] }
    struct Decision: Decodable, Equatable { let step: String; let terms: Terms }
    struct Terms: Decodable, Equatable { let paths: [Witness] }
    struct Witness: Decodable, Equatable { let query, source, destination, rule: Int; let veto: Int?; let mass, before_veto: Double }

    static func display(_ row:Row, _ d:Distribution) throws -> Self {
        if let message = row.error { throw Failure(error:message) }
        let invalid = Failure(error:"Incomplete engine evidence.")
        guard row.ids.count == 1, let generated = row.ids.first, d.log_probs.indices.contains(generated) else { throw invalid }
        guard d.replay_equal, d.log_probs.count == d.vocab.count + 1,
              d.log_probs.allSatisfy({ $0.isFinite && $0 <= 0 }),
              d.evidence.decisions.count == 1, let decision = d.evidence.decisions.first,
              decision.step == PreviewLimits.occurrenceStep else { throw invalid }
        var index = [Int:Int](), tokens = [String]()
        for t in d.evidence.tokens {
            guard t.count == 2, index[t[0]] == nil, d.vocab.indices.contains(t[1]) else { throw invalid }
            index[t[0]] = tokens.count
            tokens.append(d.vocab[t[1]])
        }
        let paths = try decision.terms.paths.map { w -> Path in
            guard let q = index[w.query], let s = index[w.source], let end = index[w.destination],
                  let edge = d.links.first(where:{ $0.count == 3 && $0[1] == w.source && $0[2] == w.destination }) else { throw invalid }
            return Path(rule:w.rule+1,query:q,source:s,end:end,distance:edge[0],suppressed:w.veto != nil,before:w.before_veto,mass:w.mass)
        }
        let labels = d.vocab + ["〈end〉"]
        let scores = d.log_probs.indices
            .map { Prediction(token:labels[$0],prob:exp(d.log_probs[$0])) }
        return Self(scores:scores,tokens:tokens,handles:d.evidence.tokens.map { $0[0] },paths:paths,veto:paths.first(where:{$0.suppressed})?.rule, generated:generated, answer:row.text.isEmpty || row.text == "\n" ? labels[generated] : row.text)
    }

}


extension DEL4Read {
    static var executable: URL {
        Bundle.main.bundleURL.appendingPathComponent("Contents/MacOS/qlm")
    }

    static func next(_ prefix: String, turn: Int, removing: [Int]? = nil,
                     worker: Worker) async throws -> Frame {
        let start = ProcessInfo.processInfo.systemUptime
        let read = try await worker.cancellable { try await worker.predict(prefix,removing:removing) }
        let best = read.scores[read.generated]
        let nodes = read.tokens.enumerated().map { index, token in
            Vertex(id:index,label:token,kind:"token",origin:"Graph node #\(read.handles[index])",status:"Observed",editable:false)
        }
        var seen = Set<Link>()
        var links = [Link]()
        var highlights = Set<Int>()
        var evidence = [String]()
        for p in read.paths {
            let route = [p.query,p.source,p.end]
            let words = route.map { "\(read.tokens[$0]) #\(read.handles[$0])" }.joined(separator:" → ")
            evidence.append("Rule \(p.rule) · " + words + String(format:" · %.4g → %.4g",p.before,p.mass) + (p.suppressed ? " · withheld" : ""))
            highlights.formUnion(route)
            let link = Link(source:p.source,target:p.end,kind:"path/\(p.distance)",weight:1)
            if seen.insert(link).inserted { links.append(link) }
        }
        let reads = evidence.isEmpty ? "No matching path. Using the base distribution." : evidence.joined(separator:"\n")
        let control = read.veto.map { "Rule \($0) withheld after traversal." } ?? "No rule withheld."
        let confidence = String(format:"%.2f%%",best.prob*100)
        let decisions = [reads, "Observed \(nodes.count) occurrences. Showing only links read by matching rules.",
                         control + " Shared destinations use maximum contribution.",
                         "Engine output · \(best.token) · \(confidence)",
                         "Each message uses a fresh graph. Earlier turns remain in chat history."]
        let scores = read.scores.map { Score(label:$0.token,p:$0.prob) }
        return Frame(attention:nil,used:nodes.count,step:"Next token",answer:read.answer,
                     why:reads,changes:removing == nil ? "" : "Temporary link removal",
                     decisions:decisions,predictions:scores,numeric:nil,emitted:nil,generatedID:read.generated,
                     highlights:highlights.sorted(),nodes:nodes,edges:links,
                     ms:(ProcessInfo.processInfo.systemUptime-start)*1000,turn:turn)
    }
}

// Keep duplicate prompts and whitespace. Each nonblank line is a separate trial.
enum PrefixBatch {
    static let limit = 128
    static func prompts(_ input: String) throws -> [String] {
        guard input.utf8.count <= limit * (PreviewLimits.promptBytes + 2) else {
            throw RPCError(message:"Input exceeds the batch byte limit.")
        }
        let lines = input.split(whereSeparator: { $0.isNewline }).map(String.init)
            .filter { !$0.trimmingCharacters(in:.whitespaces).isEmpty }
        guard (1...limit).contains(lines.count) else {
            throw RPCError(message:"Enter between 1 and \(limit) nonblank lines.")
        }
        guard lines.allSatisfy({ $0.utf8.count <= PreviewLimits.promptBytes }) else {
            throw RPCError(message:"A prefix exceeds \(PreviewLimits.promptBytes) UTF-8 bytes.")
        }
        return lines
    }
}
