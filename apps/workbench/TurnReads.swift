import CryptoKit
import Foundation

// What the engine reported about one prediction. Every word, weight and link comes from
// its evidence. A read it did not report is listed as not available.
struct ReadPointer: Identifiable {
    let id: Int
    let node: Int
    let word: String
    let next: (node: Int, word: String)?
    let weight: Double
    let note: String
    let link: [Int]?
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

    init(evidence: [String:Any], links: [[Int]]?, words: [String], end: Int) throws {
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
                                       note:"rule \(rule + 1) from \(try word(query)) #\(query)\(held)",link:matches.count == 1 ? matches[0] : nil)
                }
                add("Occurrence read","mass",rows.isEmpty ? "No path matched." : "",rows)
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
                add(step,"","The engine reported this step without word positions.",[])
            }
        }
        reads = found
        var missing = [String]()
        for gap in gaps { missing.append("\(gap["step"] as? String ?? "A step") ran, but the engine does not itemise it.") }
        for (family,name) in [("block","Block read"),("story","Story read"),("copy","Copy read")]
        where refused.contains(where:{ $0["family"] as? String == family && $0["reason"] as? String == "not_at_position" }) {
            missing.append("\(name): not available for this prediction.")
        }
        if !decisions.contains(where:{ ($0["terms"] as? [String:Any])?["paths"] != nil }) {
            missing.append("Occurrence read: not available for this prediction.")
        }
        if refused.contains(where:{ $0["family"] as? String == "base_readout" }) {
            missing.append("The base distribution is not broken down by word.")
        }
        unavailable = missing
        removable = links != nil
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
              let links = rows[0]["links"] as? [[Int]], !links.contains(link),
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
        let opened = try object("session.open",["prompt":turn.prompt,"max_tokens":turn.limit,"ends":turn.ends,"distribution":true])
        guard let session = opened["session"] as? Int, let answer = opened["answer"] as? [String:Any] else {
            throw RPCError(message:"Unexpected session response.")
        }
        let again = try LocalTurn(input:turn.input,prompt:turn.prompt,limit:turn.limit,ends:turn.ends,model:local,answer:answer)
        guard again.digest == turn.digest else { throw RPCError(message:"The turn was not reproduced, so its later tokens are not shown.") }
        let evidence = try object("graph.explain",["session":session,"position":turn.promptIDs.count + index])
        _ = try exchange("session.close",["session":session])
        let links = (answer["distribution"] as? [String:Any])?["links"] as? [[Int]]
        let reads = try TurnReads(evidence:evidence,links:links,words:turn.words,end:turn.end)

        let earlier = Array(turn.ids[..<index])
        let prefix = ([turn.prompt] + earlier.map { $0 == turn.end ? "\n" : label($0) }).joined(separator:" ")
        let left = turn.ends - earlier.filter { $0 == turn.end }.count
        guard prefix.utf8.count <= PreviewLimits.promptBytes else { return TurnStep(id:index,label:name,reads:reads,basis:nil) }
        let rerun = try object("model.run",["prompt":prefix,"max_tokens":turn.limit - index,"ends":left,"distribution":true])
        let basis = try LocalTurn(input:turn.input,prompt:prefix,limit:turn.limit - index,ends:left,model:local,answer:rerun)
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
        let change: [String:Any] = ["source":link[1],"old":link[2],"new":NSNull()]
        let data = try exchange("model.run",["prompt":turn.prompt,"max_tokens":turn.limit,"ends":turn.ends,"distribution":true,
                                             "edits":[["distance":link[0],"changes":[change]]]])
        guard let envelope = try JSONSerialization.jsonObject(with:data) as? [String:Any],
              let answer = envelope["result"] as? [String:Any] else { throw RPCError(message:"Missing engine result.") }
        return try LinkEffect(turn:turn,pointer:pointer,words:turn.words,end:turn.end,answer:answer)
    }
}
