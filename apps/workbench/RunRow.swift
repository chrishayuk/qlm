import Foundation

// Word labels for the IDs in one row. END is the ID one past the vocabulary, and the engine
// writes each END as a line break. A label neither the row nor the checkpoint supplies is #ID.
struct Vocabulary: Equatable {
    static let endLabel = "〈end〉"
    let words: [String]?
    let end: Int?

    // The words the row sent, else the checkpoint's own, else none.
    init(sent: [String]?, local: [String]?, localEnd: Int? = nil) {
        words = sent ?? local
        end = sent?.count ?? localEnd ?? local?.count
    }

    func label(_ id: Int) -> String {
        if id == end { return Self.endLabel }
        if let words, words.indices.contains(id) { return words[id] }
        return "#\(id)"
    }

    // The reply text with each END named, so an early or empty ending stays visible.
    func marked(_ text: String) -> String {
        guard end != nil else { return text }
        return text.components(separatedBy:"\n").joined(separator:Self.endLabel + "\n").trimmingCharacters(in:.newlines)
    }
}

// One engine row (`qlm run`, `model.run`, `session.open` or `/qlm/v1/run`), checked once. Every
// view reads rows through this type. raw keeps the row exactly as the engine sent it.
struct RunRow {
    let raw: [String:Any]
    let ids: [Int]
    let text: String
    let promptIDs: [Int]?
    let logProbs: [Double]
    let vocab: [String]?
    let links: [[Int]]?
    let identityLinks: [[String:Any]]?
    let evidence: [String:Any]?
    let interventions: [[String:Any]]?

    init(_ row: [String:Any]) throws {
        if let message = row["error"] as? String { throw RPCError(message:message) }
        guard let ids = row["ids"] as? [Int], let text = row["text"] as? String,
              let distribution = row["distribution"] as? [String:Any],
              let logs = distribution["log_probs"] as? [Double],
              ids.allSatisfy({ logs.indices.contains($0) }) else {
            throw RPCError(message:"The engine's reply has no generation or distribution.")
        }
        raw = row
        self.ids = ids
        self.text = text
        promptIDs = row["prompt_ids"] as? [Int]
        logProbs = logs
        vocab = distribution["vocab"] as? [String]
        links = distribution["links"] as? [[Int]]
        identityLinks = distribution["identity_links"] as? [[String:Any]]
        evidence = distribution["evidence"] as? [String:Any]
        interventions = row["interventions"] as? [[String:Any]]
    }

    func vocabulary(local: [String]?, localEnd: Int? = nil) -> Vocabulary {
        Vocabulary(sent:vocab,local:local,localEnd:localEnd)
    }
}

// How a conversation becomes the next prompt: the previous prompt, the engine's reply text
// and the new input, joined by line breaks (DB-40). Chat and the Models page both use it.
enum TranscriptPrompt {
    static func next(previousPrompt: String?, previousReply: String?, input: String) -> String {
        [previousPrompt ?? "", previousReply ?? "", input].filter { !$0.isEmpty }.joined(separator:"\n")
    }
}
