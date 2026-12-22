import Foundation

// Turns one /qlm/v1/run row into what Chat shows. Every word, probability and read comes from
// the row. A label the engine did not send and the app cannot read locally is shown as #ID.
enum ServedReply {
    static func frame(_ row: RunRow, turn: Int, words local: [String]?, ms: Double) throws -> Frame {
        let ids = row.ids, logs = row.logProbs
        let vocabulary = row.vocabulary(local:local)
        let words = vocabulary.words, end = vocabulary.end
        let label = vocabulary.label
        let keep = end.map { e in ids.allSatisfy { $0 <= e } && logs.indices.contains(e) ? e + 1 : logs.count } ?? logs.count
        let predictions = logs.prefix(keep).enumerated().map { Score(label:label($0.offset),p:exp($0.element)) }
        // The engine writes each END as a line break.
        let shown = end == nil ? row.text.trimmingCharacters(in:.newlines) : vocabulary.marked(row.text)
        let answer = shown.isEmpty ? (ids.first.map(label) ?? "") : shown
        var nodes = [Vertex](), highlights = Set<Int>(), lines = [String]()
        if let graph = row.evidence {
            for (i,t) in ((graph["tokens"] as? [[Int]]) ?? []).enumerated() where t.count == 2 {
                nodes.append(Vertex(id:i,label:label(t[1]),kind:"token",origin:"Graph node #\(t[0])",status:"Observed",editable:false))
            }
            if words != nil, let reads = try? TurnReads(evidence:graph,links:row.links,identities:row.identityLinks,vocabulary:vocabulary) {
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
        return Frame(used:nodes.count,step:"Reply",answer:answer,why:reads,changes:"",
                     decisions:decisions,predictions:predictions,generatedID:ids.first,endID:end,
                     highlights:highlights.sorted(),nodes:nodes,edges:[],ms:ms,turn:turn)
    }
}
