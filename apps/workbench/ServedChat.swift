import Foundation

// Turns one /qlm/v1/run row into what Chat shows. Every word, probability and read comes from
// the row. A label the engine did not send and the app cannot read locally is shown as #ID.
enum ServedReply {
    static func frame(_ row: [String:Any], turn: Int, words local: [String]?, ms: Double) throws -> Frame {
        guard let ids = row["ids"] as? [Int], let text = row["text"] as? String,
              let dist = row["distribution"] as? [String:Any], let logs = dist["log_probs"] as? [Double],
              ids.allSatisfy({ logs.indices.contains($0) }) else {
            throw RPCError(message:"The engine's reply has no generation or distribution.")
        }
        let words = dist["vocab"] as? [String] ?? local
        let end = words?.count
        func label(_ id: Int) -> String {
            if id == end { return "〈end〉" }
            if let words, words.indices.contains(id) { return words[id] }
            return "#\(id)"
        }
        let keep = end.map { e in ids.allSatisfy { $0 <= e } && logs.indices.contains(e) ? e + 1 : logs.count } ?? logs.count
        let predictions = logs.prefix(keep).enumerated().map { Score(label:label($0.offset),p:exp($0.element)) }
        // The engine writes each END as a line break.
        let shown = text.components(separatedBy:"\n").joined(separator:end == nil ? "\n" : "〈end〉\n")
            .trimmingCharacters(in:.newlines)
        let answer = shown.isEmpty ? (ids.first.map(label) ?? "") : shown
        var nodes = [Vertex](), highlights = Set<Int>(), lines = [String]()
        if let graph = dist["evidence"] as? [String:Any] {
            for (i,t) in ((graph["tokens"] as? [[Int]]) ?? []).enumerated() where t.count == 2 {
                nodes.append(Vertex(id:i,label:label(t[1]),kind:"token",origin:"Graph node #\(t[0])",status:"Observed",editable:false))
            }
            if let words, let reads = try? TurnReads(evidence:graph,links:dist["links"] as? [[Int]],
                                                       identities:dist["identity_links"] as? [[String:Any]],words:words,end:words.count) {
                let index = Dictionary(((graph["tokens"] as? [[Int]]) ?? []).enumerated().map { ($0.element[0],$0.offset) },uniquingKeysWith:{ a,_ in a })
                for read in reads.reads {
                    lines.append(read.name + " · " + read.measure + (read.note.isEmpty ? "" : " · " + read.note))
                    for p in read.pointers.prefix(8) {
                        lines.append("   " + p.name + String(format:" · %.4g",p.weight))
                        if let i = index[p.node] { highlights.insert(i) }
                    }
                }
                lines += reads.unavailable.map { "Not available · " + $0 }
            }
        }
        let first = ids.first.map { "First word · " + label($0) + String(format:" · %.2f%%",exp(logs[$0])*100) } ?? "No word"
        let reads = lines.isEmpty ? (words == nil ? "Reads need word labels, which this engine does not send yet." : "No reads reported.") : lines.joined(separator:"\n")
        let decisions = [reads, "The engine read \(nodes.count) tokens of this conversation.",
                         "The engine chose every word. Most likely word unless sampling was asked for.",
                         first, "Each message is sent with the earlier turns as one text."]
        return Frame(attention:nil,used:nodes.count,step:"Reply",answer:answer,why:reads,changes:"",
                     decisions:decisions,predictions:predictions,numeric:nil,emitted:nil,generatedID:ids.first,
                     highlights:highlights.sorted(),nodes:nodes,edges:[],ms:ms,turn:turn)
    }
}
