import CryptoKit
import Foundation

// What the engine reported about one prediction. Every word, weight and link comes from
// its evidence. A read it did not report is listed as not available.
// A relationship the engine lists as editable. The client never constructs one.
enum Removal: Equatable {
    case path([Int])   // distance, source, destination
    case use(Int)      // the Token whose link to its word is detached

    var edit: [String:Any] {
        switch self {
        case .path(let link): return ["distance":link[0],"changes":[["source":link[1],"old":link[2],"new":NSNull()] as [String:Any]]]
        case .use(let token): return ["token":token,"attached":false]
        }
    }
    func confirmed(_ row: [String:Any]) -> Bool {
        switch self {
        case .path(let link): return (row["links"] as? [[Int]])?.contains(link) == false
        case .use(let token):
            let links = row["identity_links"] as? [[String:Any]]
            return links?.contains { $0["token"] as? Int == token && $0["attached"] as? Bool == false } == true
        }
    }
}

struct ReadPointer: Identifiable {
    let id: Int
    let node: Int
    let word: String
    let next: (node: Int, word: String)?
    let weight: Double
    let note: String
    let link: Removal?
    var name: String {
        if case .use(let token) = link { return "use #\(token) of \(word)" }
        return "\(word) #\(node)" + (next.map { " → \($0.word) #\($0.node)" } ?? "")
    }
}

struct ReadSummary: Identifiable {
    let id: Int
    let name, measure, note: String
    let pointers: [ReadPointer]
}

struct TurnReads {
    let reads: [ReadSummary]
    let unavailable: [String]
    let removable: Bool

    init(evidence: [String:Any], links: [[Int]]?, identities: [[String:Any]]? = nil, words: [String], end: Int) throws {
        func label(_ id: Int) -> String { id == end ? "〈end〉" : words.indices.contains(id) ? words[id] : "#\(id)" }
        let bad = RPCError(message:"Unreadable engine evidence.")
        guard let tokens = evidence["tokens"] as? [[Int]], tokens.allSatisfy({ $0.count == 2 }),
              let decisions = evidence["decisions"] as? [[String:Any]],
              let values = evidence["reads"] as? [[String:Any]],
              let refused = evidence["refused"] as? [[String:Any]],
              let gaps = evidence["uncovered_steps"] as? [[String:Any]] else { throw bad }
        let spelled = Dictionary(tokens.map { ($0[0],label($0[1])) },uniquingKeysWith:{ first,_ in first })
        func word(_ node: Int) throws -> String {
            guard let text = spelled[node] else { throw bad }
            return text
        }
        var found = [ReadSummary]()
        func add(_ name: String, _ measure: String, _ note: String = "", _ rows: [ReadPointer]) {
            let ordered = rows.sorted { (abs($0.weight),$1.id) > (abs($1.weight),$0.id) }
            found.append(ReadSummary(id:found.count,name:name,measure:measure,note:note,pointers:ordered))
        }
        for value in values {
            guard let source = value["source"] as? String, let candidates = value["candidates"] as? [[String:Any]],
                  let terms = value["terms"] as? [[String:Any]] else { throw bad }
            let rows = try terms.enumerated().map { i, term -> ReadPointer in
                guard let c = term["candidate"] as? Int, candidates.indices.contains(c), let weight = term["weight"] as? Double,
                      let node = candidates[c]["node"] as? Int else { throw bad }
                return ReadPointer(id:i,node:node,word:try word(node),next:nil,weight:weight,note:"",link:nil)
            }
            add(source == "story" ? "Story read" : "Block read (\(source))","weight","",rows)
        }
        for decision in decisions {
            guard let family = decision["family"] as? String, let step = decision["step"] as? String,
                  let terms = decision["terms"] as? [String:Any] else { throw bad }
            if let paths = terms["paths"] as? [[String:Any]] {
                let rows = try paths.enumerated().map { i, path -> ReadPointer in
                    guard let from = path["source"] as? Int, let to = path["destination"] as? Int, let query = path["query"] as? Int,
                          let mass = path["mass"] as? Double, let rule = path["rule"] as? Int else { throw bad }
                    let matches = (links ?? []).filter { $0.count == 3 && $0[1] == from && $0[2] == to }
                    let held = path["veto"] is NSNull || path["veto"] == nil ? "" : ", withheld"
                    return ReadPointer(id:i,node:from,word:try word(from),next:(to,try word(to)),weight:mass,
                                       note:"rule \(rule + 1) from \(try word(query)) #\(query)\(held)",link:matches.count == 1 ? .path(matches[0]) : nil)
                }
                add("Occurrence read","mass",rows.isEmpty ? "No path matched." : "",rows)
            } else if terms["form"] as? String == "new_words" {
                // It weighs words the document has not used by those it has. The engine gives no amount for each earlier word.
                func listed(_ key: String) throws -> [String] {
                    guard let rows = terms[key] as? [[String:Any]] else { throw bad }
                    return try rows.map { row in
                        guard let id = row["word"] as? Int, let uses = row["witnesses"] as? [Int], !uses.isEmpty,
                              uses.allSatisfy({ spelled[$0] != nil }) else { throw bad }
                        return label(id) + " " + uses.map { "#\($0)" }.joined(separator:" ")
                    }
                }
                let here = try listed("this_sentence"), before = try listed("earlier")
                let raised = (terms["candidates"] as? [[String:Any]] ?? []).compactMap { ($0["word"] as? Int).map(label) }
                let used = [here.isEmpty ? "" : "In this sentence: " + here.joined(separator:", ") + ".",
                            before.isEmpty ? "" : "In earlier sentences: " + before.joined(separator:", ") + "."].filter { !$0.isEmpty }
                add("New-word read","",used.isEmpty ? "No earlier word counted, so it changed nothing." :
                    "Earlier words that counted. " + used.joined(separator:" ") + " The engine does not say how much each one counted."
                    + (raised.isEmpty ? "" : " Likeliest words not used before: " + raised.joined(separator:", ") + "."),[])
            } else if terms["form"] == nil || terms["form"] as? String == "count_and_recency",
                      let candidates = terms["candidates"] as? [[String:Any]] {
                // Words the document has used, each with the uses that witness it. Highest score first.
                let rows = try candidates.map { candidate -> (score: Double, id: Int, uses: [Int]) in
                    guard let id = candidate["word"] as? Int, let uses = candidate["witnesses"] as? [Int], !uses.isEmpty,
                          uses.allSatisfy({ spelled[$0] != nil }), let score = candidate["score"] as? Double else { throw bad }
                    return (score,id,uses)
                }.sorted { ($0.score,$1.id) > ($1.score,$0.id) }
                let attached = Set((identities ?? []).filter { $0["attached"] as? Bool == true }.compactMap { $0["token"] as? Int })
                let unknown = (terms["unresolved"] as? [Int])?.count ?? 0
                found.append(ReadSummary(id:found.count,name:"Reuse read",measure:"score",
                    note:"Words already used, and where." + (unknown > 0 ? " Unknown words it could not use: \(unknown)." : ""),
                    pointers:rows.enumerated().map { i, row in
                        ReadPointer(id:i,node:row.uses[0],word:label(row.id),next:nil,weight:row.score,
                                    note:row.uses.count > 1 ? "also used at " + row.uses.dropFirst().map { "#\($0)" }.joined(separator:" ") : "",
                                    link:row.uses.last.flatMap { attached.contains($0) ? .use($0) : nil })
                    }))
            } else if family == "copy", let places = terms["places"] as? [[String:Any]] {
                let rows = try places.enumerated().map { i, place -> ReadPointer in
                    guard let node = place["node"] as? Int, let next = place["successor"] as? Int,
                          let weight = place["weight"] as? Double else { throw bad }
                    return ReadPointer(id:i,node:node,word:try word(node),next:(next,try word(next)),weight:weight,note:"",link:nil)
                }
                add("Copy read","weight","The word after the arrow is the one proposed for copying.",rows)
            } else if family == "evidence", let uses = terms["uses"] as? [[String:Any]] {
                let rows = try uses.enumerated().map { i, use -> ReadPointer in
                    guard let node = use["node"] as? Int, let value = use["value"] as? Double else { throw bad }
                    return ReadPointer(id:i,node:node,word:try word(node),next:nil,weight:value,note:"",link:nil)
                }
                add("Evidence read","score","",rows)
            } else if family == "exact", let context = terms["context"] as? [Int], let hits = terms["hits"] as? [[Any]] {
                let order = hits.compactMap { $0.first as? Int }.max()
                add("Exact memory","","Looked up by word sequence, not by occurrence: " + context.map(label).joined(separator:" ") +
                    (order.map { ". Highest matching order \($0)." } ?? ". No match."),[])
            } else {
                add(step,"","The engine reported this step in a form this app does not itemise.",[])
            }
        }
        // Reads that can be tested by removing a link come first. The engine's order is kept otherwise.
        let testable = found.filter { $0.pointers.contains { $0.link != nil } }
        reads = testable + found.filter { read in !testable.contains { $0.id == read.id } }
        var missing = [String]()
        for gap in gaps { missing.append("\(gap["step"] as? String ?? "A step") ran, but the engine does not itemise it.") }
        for (family,name) in [("block","Block read"),("story","Story read"),("copy","Copy read")]
        where refused.contains(where:{ $0["family"] as? String == family && $0["reason"] as? String == "not_at_position" }) {
            missing.append("\(name): not available for this prediction.")
        }
        if !decisions.contains(where:{ ($0["terms"] as? [String:Any])?["paths"] != nil || ($0["terms"] as? [String:Any])?["candidates"] != nil || ($0["terms"] as? [String:Any])?["form"] != nil }) {
            missing.append("Occurrence read: not available for this prediction.")
        }
        if refused.contains(where:{ $0["family"] as? String == "base_readout" }) {
            missing.append("The base distribution is not broken down by word.")
        }
        unavailable = missing
        removable = found.contains { $0.pointers.contains { $0.link != nil } }
    }
}

// One link removed on a fresh graph with the same input. The saved turn is unchanged.
struct LinkEffect {
    struct Change: Identifiable { let id: Int; let label: String; let before, after: Double }
    let turn: UUID
    let pointer: ReadPointer
    let changes: [Change]
    let ids: [Int]
    let text: String

    init(turn: LocalTurn, pointer: ReadPointer, words: [String], end: Int, answer: [String:Any]) throws {
        if let error = answer["error"] as? String { throw RPCError(message:error) }
        guard let link = pointer.link, let intact = answer["distribution"] as? [String:Any],
              let before = intact["log_probs"] as? [Double],
              let rows = answer["interventions"] as? [[String:Any]], rows.count == 1,
              let after = rows[0]["log_probs"] as? [Double], after.count == before.count,
              rows[0]["replay_equal"] as? Bool == true,
              link.confirmed(rows[0]),
              let ids = answer["ids"] as? [Int], let text = answer["text"] as? String else {
            throw RPCError(message:"The engine did not confirm the removal.")
        }
        guard Data(SHA256.hash(data:try LocalTurn.canonical(before))) == turn.distributionDigest else {
            throw RPCError(message:"The original prediction was not reproduced, so the comparison is not shown.")
        }
        func top(_ logs: [Double]) -> [Int] { Array(logs.indices.sorted { (logs[$0],$1) > (logs[$1],$0) }.prefix(5)) }
        var shown = top(before)
        for id in top(after) + turn.ids.prefix(1) where !shown.contains(id) { shown.append(id) }
        self.turn = turn.id
        self.pointer = pointer
        self.ids = ids
        self.text = text
        changes = shown.map { id in
            Change(id:id,label:id == end ? "〈end〉" : words.indices.contains(id) ? words[id] : "#\(id)",before:exp(before[id]),after:exp(after[id]))
        }
    }
}

// One generated token. Its reads come from the reopened session. Probabilities need a second
// run with the earlier tokens given as input, used only if every engine record matches.
struct TurnStep: Identifiable {
    let id: Int
    let label: String
    let reads: TurnReads
    let basis: LocalTurn?
}

extension Worker {
    func step(_ index: Int, of turn: LocalTurn) throws -> TurnStep {
        guard let local, turn.ids.indices.contains(index) else { throw RPCError(message:"No such token in this reply.") }
        func label(_ id: Int) -> String { id == turn.end ? "〈end〉" : turn.words.indices.contains(id) ? turn.words[id] : "#\(id)" }
        func object(_ method: String, _ params: [String:Any]) throws -> [String:Any] {
            guard let reply = try JSONSerialization.jsonObject(with:try exchange(method,params)) as? [String:Any],
                  let result = reply["result"] as? [String:Any] else { throw RPCError(message:"Missing engine result.") }
            return result
        }
        let name = label(turn.ids[index])
        if index == 0 { return TurnStep(id:0,label:name,reads:turn.reads,basis:turn) }
        _ = try start()
        let opened = try object("session.open",Sampling.request(turn.prompt,limit:turn.limit,ends:turn.ends,sampling:turn.sampling))
        guard let session = opened["session"] as? Int, let answer = opened["answer"] as? [String:Any] else {
            throw RPCError(message:"Unexpected session response.")
        }
        let again = try LocalTurn(input:turn.input,prompt:turn.prompt,limit:turn.limit,ends:turn.ends,sampling:turn.sampling,model:local,answer:answer)
        guard again.digest == turn.digest else { throw RPCError(message:"The turn was not reproduced, so its later tokens are not shown.") }
        let evidence = try object("graph.explain",["session":session,"position":turn.promptIDs.count + index])
        _ = try exchange("session.close",["session":session])
        let reads = try TurnReads(evidence:evidence,links:nil,words:turn.words,end:turn.end)

        let earlier = Array(turn.ids[..<index])
        let prefix = ([turn.prompt] + earlier.map { $0 == turn.end ? "\n" : label($0) }).joined(separator:" ")
        let left = turn.ends - earlier.filter { $0 == turn.end }.count
        guard prefix.utf8.count <= PreviewLimits.promptBytes else { return TurnStep(id:index,label:name,reads:reads,basis:nil) }
        // Each token uses one random number, so the rest of the reply starts at its own.
        let rest = turn.sampling.map { Sampling(temperature:$0.temperature,seed:$0.seed,skip:$0.skip + index) }
        let rerun = try object("model.run",Sampling.request(prefix,limit:turn.limit - index,ends:left,sampling:rest))
        let basis = try LocalTurn(input:turn.input,prompt:prefix,limit:turn.limit - index,ends:left,sampling:rest,model:local,answer:rerun)
        let same = basis.promptIDs == turn.promptIDs + earlier && basis.ids == Array(turn.ids[index...])
            && basis.end == turn.end && basis.words == turn.words
        guard same, try LocalTurn.canonical(evidence) == basis.evidence else {
            return TurnStep(id:index,label:name,reads:reads,basis:nil)
        }
        return TurnStep(id:index,label:name,reads:basis.reads,basis:basis)
    }

    func removing(_ pointer: ReadPointer, from turn: LocalTurn) throws -> LinkEffect {
        guard let link = pointer.link else { throw RPCError(message:"This read has no removable link.") }
        _ = try start()
        var params = Sampling.request(turn.prompt,limit:turn.limit,ends:turn.ends,sampling:turn.sampling)
        params["edits"] = [link.edit]
        let data = try exchange("model.run",params)
        guard let envelope = try JSONSerialization.jsonObject(with:data) as? [String:Any],
              let answer = envelope["result"] as? [String:Any] else { throw RPCError(message:"Missing engine result.") }
        return try LinkEffect(turn:turn,pointer:pointer,words:turn.words,end:turn.end,answer:answer)
    }
}
