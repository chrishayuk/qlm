import SwiftUI

struct TokenizationView: View {
    @ObservedObject var lab: Lab
    @State private var text = "The little girl found a flibberwock in the garden."
    @State private var word = "flibberwock"
    @State private var stories = 100
    @State private var key = "un"
    @State private var report: TokenizationReport?
    @State private var retainedOnly = true

    var body: some View {
        VStack(alignment:.leading,spacing:14) {
            Text("Foundation 2  /  Lexical experiment").font(.headline).foregroundStyle(.teal)
            Text("Run a fresh synthetic lesson. Ten lines repeat in order. Your text is a probe and the selected chat model stays untouched.")
            HStack {
                Button("Invent a word") { text = "The little girl found a flibberwock in the garden."; word = "flibberwock"; key = "un" }
                Button("Repeated forms") { text = "Café\tCafé\n茶 🐦" }
                Button("Next word") { text = "In the garden the little"; key = "the" }
                Button("Overlapping spans") { text = "unhappiness in the little garden"; key = "un" }
            }
            TextEditor(text:$text).font(.body.monospaced()).frame(height:58)
                .overlay(RoundedRectangle(cornerRadius:5).stroke(.secondary.opacity(0.4)))
            HStack {
                Picker("Stories",selection:$stories) {
                    ForEach([1,10,100,1000,10000,100000],id:\.self) { n in Text(n.formatted()).tag(n) }
                }.frame(width:165)
                Text("Invent").foregroundStyle(.secondary)
                TextField("Word", text:$word)
                Text("Withdraw").foregroundStyle(.secondary)
                TextField("Span",text:$key).frame(width:90)
                Button("Run demo") { runDemo() }.buttonStyle(.borderedProminent)
            }
            Text("Up to 512 UTF-8 bytes of text, 96 for one word, 16 for a span. The temporary graph is removed after each run.").font(.caption)
            if let r = report, r.text.utf8.elementsEqual(text.utf8), r.stories == stories,
               r.invention.word.utf8.elementsEqual(word.utf8), r.intervention.key.utf8.elementsEqual(key.utf8) {
                observations(r)
                authority(r.intervention)
                invention(r.invention)
            }
        }
    }

    private func runDemo() {
        report = nil
        lab.perform("Fitting and reopening the lexical lesson…") {
            report = try await lab.cli.tokenize(text:text,word:word,stories:stories,key:key)
            return "Read the evidence and try a different span."
        }
    }

    @ViewBuilder private func observations(_ r: TokenizationReport) -> some View {
        Divider()
        Text("One observation, several views").font(.title2.bold())
        Text("Revision " + r.pin).font(.caption.monospaced()).textSelection(.enabled)
        Text("\(r.bytes.count) bytes  ·  \(r.words.count) word occurrences  ·  \(r.score.bits, specifier:"%.2f") bits including the story stop")
        DisclosureGroup("Raw UTF-8 and word addresses") {
            VStack(alignment:.leading, spacing:6) {
                Text(r.bytes.map { String(format:"%02X",$0) }.joined(separator:" ")).textSelection(.enabled)
                ForEach(r.words,id:\.start) { w in
                    Text("[\(w.start), \(w.end))   \(w.identity.prefix(10))   " + String(decoding:r.bytes[w.start..<w.end],as:UTF8.self))
                }
            }.font(.caption.monospaced()).frame(maxWidth:.infinity,alignment:.leading)
        }
        if !r.proposals.isEmpty {
            DisclosureGroup("Next word after this text · \(r.proposals.count) proposals") {
                ForEach(r.proposals.indices,id:\.self) { i in
                    let p = r.proposals[i]
                    HStack { Text(p.form).bold(); Spacer(); Text(p.sources.joined(separator:", ")); Text("\(100*p.probability, specifier:"%.4f")%") }
                }
            }
        }
        Toggle("Show retained spans only",isOn:$retainedOnly)
        let rows = r.spans.filter { !retainedOnly || $0.evidence.enabled }
        Text("\(rows.count) matches  ·  choose any span to test its effect").foregroundStyle(.secondary)
        ScrollView {
            LazyVStack(alignment:.leading) {
                ForEach(Array(rows.enumerated()),id:\.offset) { _, s in
                    HStack {
                        Button(String(reflecting:s.form)) { key = s.form; runDemo() }
                        Text("[\(s.start), \(s.end))").monospacedDigit()
                        Spacer()
                        Text("\(s.evidence.train) fit  ·  \(s.evidence.checks) check")
                        Text("\(s.evidence.gain, specifier:"%+.4f") bits").monospacedDigit()
                        Text(s.evidence.enabled ? "Retained" : "Rejected").foregroundStyle(s.evidence.enabled ? Color.teal : Color.secondary)
                    }
                }
            }
        }.frame(height:rows.isEmpty ? 0 : 146)
    }

    @ViewBuilder private func authority(_ x: TokenizationReport.Intervention) -> some View {
        Text("Withdraw and restore “\(x.key)”").font(.headline)
        if let before = x.before, let off = x.withdrawn {
            Text("All 257 probabilities restored exactly. Largest changes after this prefix during withdrawal")
            let changed = before.indices.filter { before[$0] != off[$0] }
                .sorted { abs(before[$0]-off[$0]) > abs(before[$1]-off[$1]) }
            if changed.isEmpty { Text("No probability changed.") }
            ForEach(Array(changed.prefix(3)),id:\.self) { i in
                Text("\(i == 256 ? "End of story" : String(format:"Byte %02X",i))   \(100*before[i], specifier:"%.3f")% → \(100*off[i], specifier:"%.3f")%").monospacedDigit()
            }
        } else { Text("This span did not qualify at this scale. Choose a retained span.") }
    }

    @ViewBuilder private func invention(_ x: TokenizationReport.Invention) -> some View {
        Divider()
        Text("Can it say “\(x.word)”?").font(.title2.bold())
        Text("\(Text(x.generation_prefix).foregroundColor(.secondary))\(Text(x.generation.text).bold().foregroundColor(.teal))")
        Text("Spelling cost including stop  \(x.spelling.bits, specifier:"%.2f") bits   ·   Proposed \(x.proposed ? "yes" : "no")   ·   Generated first \(x.generated ? "yes" : "no")   ·   \(x.generation.stop)")
        DisclosureGroup("Candidate sources and conditional probabilities") {
            if x.proposals.isEmpty { Text("No complete form was proposed for this prompt.") }
            ForEach(x.proposals.indices,id:\.self) { i in
                let p = x.proposals[i]
                HStack { Text(p.form).bold(); Spacer(); Text(p.sources.joined(separator:", ")); Text("\(100*p.probability, specifier:"%.4f")%") }
            }
        }
        Text("The shortlist can omit possible spellings. Copying an invented word does not demonstrate understanding.").foregroundStyle(.secondary)
    }
}
