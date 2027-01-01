import SwiftUI

private enum Lesson: String, CaseIterable {
    case words = "1   Words & bytes", spans = "2   Overlap", next = "3   Prediction", invent = "4   New words"

    var question: String {
        switch self {
        case .words: "Why does Café take five bytes?"
        case .spans: "Can two useful pieces share letters?"
        case .next: "What could come next?"
        case .invent: "Can QLM use a word you just made up?"
        }
    }
    var explanation: String {
        switch self {
        case .words: "Tokenization is how a model divides text into pieces it can use. QLM keeps the original text as bytes, the numbers a computer stores. It can also look at whole words and smaller pieces at the same time."
        case .spans: "A span is a stretch of text. In “unhappiness”, “un” and “nh” share the letter n. QLM checks whether each stretch helps predict the next byte. Both can contribute."
        case .next: "Enter the beginning of a sentence without a final space. QLM looks for familiar words, repeated text and useful spans. Several of these clues can suggest the same next word."
        case .invent: "QLM can spell unfamiliar words one byte at a time. Here it sees your word twice in a short story. Will it suggest the word, and will it actually write it?"
        }
    }
    var example: String {
        switch self {
        case .words: "Café\tCafé\n茶 🐦"
        case .spans: "unhappiness"
        case .next: "In the garden the little"
        case .invent: "The little girl found a flibberwock in the garden."
        }
    }
    var tip: String {
        switch self {
        case .words: "Replace é with e in just one copy of Café, then run again. Compare the lengths and spelling IDs."
        case .spans: "Try 1 story, then 100. With one story there are too few examples for spans to contribute."
        case .next: "Switch off one source of evidence at a time. Which one was holding “girl” back? Then change “little” to “happy” and run again."
        case .invent: "Try “happy”, then “girl”. Both are in the lesson. What does QLM write each time? Copying a word alone cannot show that QLM knows what it means."
        }
    }
}

struct TokenizationView: View {
    @ObservedObject var lab: Lab
    @State private var lesson = Lesson.words
    @State private var text = Lesson.words.example
    @State private var word = "flibberwock"
    @State private var stories = 100
    @State private var key = "un"
    @State private var report: TokenizationReport?
    @State private var initial = true
    @State private var contributingOnly = false
    @State private var trial: SourceTrial?

    var body: some View {
        VStack(alignment:.leading,spacing:14) {
            Picker("Explore tokenization",selection:$lesson) {
                ForEach(Lesson.allCases,id:\.self) { item in Text(item.rawValue).tag(item) }
            }.labelsHidden().pickerStyle(.segmented).controlSize(.large)
                .onChange(of:lesson) { _, _ in reset() }
            Text(lesson.question).font(.title2.bold())
            Text(lesson.explanation).fixedSize(horizontal:false,vertical:true)
            controls
            if let r = report, r.text.utf8.elementsEqual(probe.utf8), r.stories == stories,
               r.invention.word.utf8.elementsEqual(word.utf8), r.intervention.key.utf8.elementsEqual(key.utf8) {
                Divider()
                switch lesson {
                case .words: words(r)
                case .spans: spans(r)
                case .next: proposals(r.proposals); sources(r)
                case .invent: invention(r.invention)
                }
                Label(lesson.tip,systemImage:"lightbulb").foregroundStyle(.secondary)
                    .fixedSize(horizontal:false,vertical:true)
                details(r)
            } else if !lab.busy {
                Label("Choose Run demo to see how QLM reads your example.",systemImage:"play.circle")
            }
            Divider()
            Text("qlm-lexical candidate  ·  A temporary model learns from ten repeating lines. Your edits only test it. The chat model stays unchanged.")
                .font(.callout).foregroundStyle(.secondary)
        }
        .onAppear { startIfReady() }
        .onChange(of:lab.busy) { _, _ in startIfReady() }
    }

    private func startIfReady() {
        guard initial && !lab.busy else { return }
        initial = false
        runDemo()
    }
    private func reset() {
        word = "flibberwock"
        text = lesson.example
        key = "un"
        contributingOnly = false
        runDemo()
    }

    @ViewBuilder private var controls: some View {
        if lesson == .invent {
            TextField("Invent a word",text:$word).textFieldStyle(.roundedBorder)
                .accessibilityLabel("Word to put in the story")
            Text("Use one word of up to 96 UTF-8 bytes.").font(.caption).foregroundStyle(.secondary)
        } else {
            TextEditor(text:$text).font(.body.monospaced()).frame(height:46)
                .accessibilityLabel("Text to explore")
                .overlay(RoundedRectangle(cornerRadius:5).stroke(.secondary.opacity(0.4)))
        }
        HStack {
            Picker("Training stories",selection:$stories) {
                ForEach([1,10,100,1000,10000,100000],id:\.self) { n in Text(n.formatted()).tag(n) }
            }.frame(width:216)
            if lesson != .invent {
                Text("\(text.utf8.count) / 512 bytes").foregroundStyle(.secondary)
            }
            Spacer()
            Button("Reset example") { reset() }
            Button("Run demo") { runDemo() }.buttonStyle(.borderedProminent)
                .disabled(text.utf8.count > 512 || !(1...96).contains(word.utf8.count) || word.contains(where:\.isWhitespace))
        }
    }
    private var probe: String { lesson == .invent ? word : text }
    private func runDemo() {
        report = nil
        trial = nil
        lab.perform("Learning from the example stories…") {
            report = try await lab.cli.tokenize(text:probe,word:word,stories:stories,key:key)
            return "Example complete. Try editing the text or choosing another lesson."
        }
    }

    @ViewBuilder private func words(_ r: TokenizationReport) -> some View {
        Text("\(r.words.count) word occurrences  ·  \(r.bytes.count) bytes").font(.headline)
        if r.text.utf8.elementsEqual(Lesson.words.example.utf8) {
            Text("C, a and f each take one byte. In UTF-8, é takes two. Both copies of Café have the same spelling ID, but they start at different places. The tab and the line break take one byte each.")
        } else if r.words.isEmpty {
            Text("No words here. Spaces, tabs and line breaks still take up bytes.")
        } else {
            Text("The word view splits on ASCII whitespace. The byte offsets start at zero. Equal spellings have the same ID wherever they occur.")
        }
        if !r.words.isEmpty {
            Grid(alignment:.leading,horizontalSpacing:26,verticalSpacing:9) {
                GridRow {
                    Text("Word"); Text("Starts at"); Text("Length"); Text("Spelling ID"); Text("UTF-8 bytes in hex")
                }.font(.caption.bold()).foregroundStyle(.secondary)
                ForEach(r.words.prefix(8),id:\.start) { w in
                    let bytes = r.bytes[w.start..<w.end]
                    GridRow {
                        Text(String(decoding:bytes,as:UTF8.self)).bold().foregroundStyle(.teal)
                        Text("\(w.start)")
                        Text("\(bytes.count) bytes")
                        Text(w.identity.prefix(10)).monospaced()
                        Text(hex(bytes)).font(.callout.monospaced()).lineLimit(2)
                    }
                }
            }.padding(12).frame(maxWidth:.infinity,alignment:.leading)
                .background(.quaternary.opacity(0.45),in:RoundedRectangle(cornerRadius:10))
            if r.words.count > 8 { Text("Showing the first eight occurrences.").font(.caption) }
        }
    }

    @ViewBuilder private func spans(_ r: TokenizationReport) -> some View {
        let rows = r.spans.filter { !contributingOnly || $0.evidence.contributes }
        HStack {
            Text("Which pieces can affect the next byte?").font(.headline)
            Spacer()
            Toggle("Contributing only",isOn:$contributingOnly)
        }
        Text("QLM first looks for pieces it saw at least four times. A piece can contribute when it saves more than one bit across at least two later checks. A bit saved means the next byte was easier to predict on those checks. Even random text can pass this test by chance.")
        if rows.isEmpty {
            Text("No matching spans in this view. Try more training stories or show all spans.").foregroundStyle(.secondary)
        } else {
            Text("Select a piece to see what changes when QLM stops using it. Quotes make spaces visible.").foregroundStyle(.secondary)
            ScrollView {
                LazyVStack(alignment:.leading,spacing:6) {
                    ForEach(Array(rows.enumerated()),id:\.offset) { _, s in
                        HStack {
                            Button(String(reflecting:s.form)) { key = s.form; runDemo() }
                                .tint(s.form.utf8.elementsEqual(key.utf8) ? Color.accentColor : .secondary)
                            Text("byte \(s.start)").foregroundStyle(.secondary)
                            Spacer()
                            Text("\(s.evidence.train) seen  ·  \(s.evidence.checks) checks")
                            Text("\(s.evidence.gain, specifier:"%+.3f") bits").monospacedDigit()
                            Text(s.evidence.contributes ? "Contributes" : "Recorded only").frame(width:115)
                                .foregroundStyle(s.evidence.contributes ? Color.teal : Color.secondary)
                        }
                    }
                }
            }.frame(height: min(146,CGFloat(rows.count)*30))
        }
        if r.spans.contains(where:{ $0.form.utf8.elementsEqual(key.utf8) }) {
            authority(r.intervention)
            if let a = r.audit, !a.witnesses.isEmpty { checks(r.intervention.key, a) }
        }
    }

    @ViewBuilder private func authority(_ x: TokenizationReport.Intervention) -> some View {
        Text("What changes after \(String(reflecting:x.key))?").font(.headline)
        if let before = x.before, let off = x.withdrawn {
            Text("We use just this piece as the prompt. The left number includes its evidence. The right number shows what happens when we turn it off.")
            let changed = before.indices.filter { before[$0] != off[$0] }
                .sorted { abs(before[$0]-off[$0]) > abs(before[$1]-off[$1]) }
            if changed.isEmpty { Text("No probability changed.") }
            ForEach(Array(changed.prefix(3)),id:\.self) { i in
                HStack {
                    Text(symbol(i)).frame(width:105,alignment:.leading)
                    Text("\(100*before[i], specifier:"%.3f")% → \(100*off[i], specifier:"%.3f")%").monospacedDigit()
                }
            }
            Label("Restoring the piece brought back all 257 probabilities for this prompt.",systemImage:"checkmark.circle")
                .foregroundStyle(.teal)
        } else { Text("This piece has no contribution to withdraw from the joint predictor.") }
    }

    @ViewBuilder private func checks(_ key: String, _ a: TokenizationReport.Audit) -> some View {
        DisclosureGroup("See the \(a.witnesses.count) checks behind \(String(reflecting:key))") {
            VStack(alignment:.leading,spacing:6) {
                Text("Each row is one later place where this piece was followed by a byte. The left number is the chance QLM gave that byte from the shorter pieces that passed. The right number adds this piece. These are the pieces alone, before whole words are blended in.")
                    .fixedSize(horizontal:false,vertical:true)
                ForEach(Array(a.witnesses.enumerated()),id:\.offset) { _, w in
                    HStack {
                        Text(w.context).bold().frame(width:150,alignment:.leading).lineLimit(1).help(w.context)
                        Text("story \(w.occurrence.story+1)").foregroundStyle(.secondary).frame(width:80,alignment:.leading)
                        Text("next \(symbol(w.next))").frame(width:130,alignment:.leading)
                        Text("\(100*w.prior, specifier:"%.1f")% → \(100*w.candidate, specifier:"%.1f")%").monospacedDigit()
                        Spacer()
                        Text(w.candidate > w.prior ? "Better" : w.candidate < w.prior ? "Worse" : "Same")
                            .foregroundStyle(w.candidate > w.prior ? Color.teal : Color.orange)
                    }
                }
                if let m = a.matched {
                    Text("\(m.improved) better, \(m.degraded) worse. Net gain \(m.net, specifier:"%+.3f") bits. The ten lines repeat, so a check can appear twice.")
                        .foregroundStyle(.secondary)
                }
            }.frame(maxWidth:.infinity,alignment:.leading).padding(.top,6)
        }
    }

    private func plain(_ s: TokenizationReport.WordSource) -> String {
        switch s.preceding_words {
        case .some(0): "The word so far"
        case .some(1): "One word back"
        case .some(let n): "\(n) words back"
        case .none: "Your own prompt"
        }
    }
    @ViewBuilder private func sources(_ r: TokenizationReport) -> some View {
        Text("Where does the word evidence come from?").font(.headline)
        Text("QLM looks up earlier places that match the word so far and up to three words before it, and also looks inside your own prompt. Each source is a record in the graph. Switch one off to work out the prediction again without it. The source is restored afterwards.")
            .fixedSize(horizontal:false,vertical:true)
        ForEach(r.sources,id:\.name) { s in
            HStack {
                Text(plain(s)).bold().frame(width:150,alignment:.leading)
                Text(s.name).monospaced().foregroundStyle(.secondary).frame(width:90,alignment:.leading)
                Text("\(s.checks) checks").frame(width:100,alignment:.trailing)
                Text("\(s.gain, specifier:"%+.1f") bits").monospacedDigit().frame(width:120,alignment:.trailing)
                Spacer()
                Button(trial?.name == s.name ? "Switched off below" : "Switch off") { withdraw(s.name) }
                    .disabled(lab.busy || !s.contributes || r.text.isEmpty)
            }
        }
        Text("Bits are the stated saving in the word estimate alone, over the checks in the later stories. A negative number means the source cost bits there.")
            .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal:false,vertical:true)
        if let t = trial, t.text.utf8.elementsEqual(r.text.utf8), t.stories == r.stories,
           let source = r.sources.first(where:{ $0.name == t.name }) {
            Text("Without “\(plain(source).lowercased())”").font(.headline)
            let forms = Array(Set(t.original.proposals.map(\.form)).union(t.withdrawn.proposals.map(\.form))).sorted {
                chance($0,t.original) > chance($1,t.original)
            }
            ForEach(forms,id:\.self) { form in
                HStack {
                    Text(form).bold().frame(width:155,alignment:.leading).lineLimit(1).help(form)
                    Text("\(100*chance(form,t.original), specifier:"%.3f")% → \(100*chance(form,t.withdrawn), specifier:"%.3f")%").monospacedDigit()
                }
            }
            Text("Reading the prompt cost \(t.original.score.bits, specifier:"%.2f") bits with every source on and \(t.withdrawn.score.bits, specifier:"%.2f") without this one.")
            Label("Restoring the source brought back every number for this prompt.",systemImage:"checkmark.circle")
                .foregroundStyle(.teal)
        }
    }
    private func chance(_ form: String, _ r: SourceTrial.Reading) -> Double {
        r.proposals.first(where:{ $0.form == form })?.probability ?? 0
    }
    private func withdraw(_ name: String) {
        let prompt = text, count = stories
        lab.perform("Reading the prompt without one word source…") {
            trial = try await lab.cli.withoutSource(name, text:prompt, stories:count)
            return "Source withdrawn, measured and restored."
        }
    }

    @ViewBuilder private func proposals(_ ps:[TokenizationReport.Invention.Proposal]) -> some View {
        Text("Possible next words").font(.headline)
        if ps.isEmpty {
            Text("No route proposed a complete word here. Try ending just after a whole word. QLM can still predict individual bytes.")
        } else {
            Text("The bars show the chance of each spelling given that a word starts after one space. Other spellings remain possible, so the percentages can add up to less than 100%.")
            ForEach(ps.indices.sorted { ps[$0].probability > ps[$1].probability },id:\.self) { i in
                let p = ps[i]
                HStack {
                    Text(p.form).bold().frame(width:155,alignment:.leading).lineLimit(1).help(p.form)
                    ProgressView(value:p.probability).tint(.teal)
                    Text("\(100*p.probability, specifier:"%.3f")%").monospacedDigit().frame(width:90,alignment:.trailing)
                }
            }
            DisclosureGroup("Where did these guesses come from?") {
                Text("Word patterns, earlier text, frequent or useful spans, the longest useful span, combined evidence and spelling alternatives can all suggest a word. Multiple routes share one probability.")
                ForEach(ps.indices,id:\.self) { i in
                    HStack { Text(ps[i].form).bold(); Spacer(); Text(ps[i].sources.joined(separator:", ")) }
                }
            }
        }
    }

    @ViewBuilder private func invention(_ x: TokenizationReport.Invention) -> some View {
        Text("What QLM wrote").font(.headline)
        Text("\(Text(x.generation_prefix).foregroundColor(.secondary))\(Text(x.generation.text.isEmpty ? "〈no text〉" : x.generation.text).bold().foregroundColor(.teal))")
            .font(.title3).textSelection(.enabled)
        Text("The grey text is the prompt. Teal shows the continuation, built one byte at a time by choosing the most likely next byte.")
        Label("QLM can spell “\(x.word)”. Every valid UTF-8 spelling has a chance.",systemImage:"textformat")
        Label(x.proposed ? "The word appeared on the shortlist." : "The word was absent from the shortlist.",systemImage:"list.bullet")
        Label(x.generated ? "QLM wrote your word first." : "QLM didn’t write your word first.",systemImage:"pencil")
        Text(x.generation.stop == "EndStory" ? "QLM chose to end the story." : "The demo reached its byte limit.")
            .foregroundStyle(.secondary)
        DisclosureGroup("Explore the shortlist") { proposals(x.proposals) }
    }

    @ViewBuilder private func details(_ r: TokenizationReport) -> some View {
        DisclosureGroup("Under the hood · bytes, scoring and revision") {
            VStack(alignment:.leading,spacing:8) {
                Text("UTF-8 encodes characters as numbers. Below, each pair of hexadecimal digits stands for one byte. QLM can choose among 256 byte values or stop the story. Only legal continuations receive probability.")
                Text(hex(r.bytes[...])).font(.caption.monospaced())
                Text("Scoring the input, including one story stop, costs \(r.score.bits, specifier:"%.2f") bits. More surprising text costs more bits to describe.")
                Text("The ten training lines repeat in order. The check portion can contain exact copies. This shows how the mechanism works, without testing fresh stories.")
                Text(r.evidence == "replayed" ? "The stored evidence was checked against a refit of the stories." : "The evidence shown is as the graph states it. The command line tool’s verify command refits the stories and checks it.")
                Text("Graph revision  " + r.pin).font(.caption.monospaced())
            }.frame(maxWidth:.infinity,alignment:.leading).textSelection(.enabled).padding(.top,6)
        }
    }

    private func hex(_ bytes:ArraySlice<UInt8>) -> String {
        bytes.map { String(format:"%02X",$0) }.joined(separator:" ")
    }
    private func symbol(_ i:Int) -> String {
        switch i {
        case 256: "End of story"
        case 32: "Space"
        case 10: "Line break"
        case 33...126: "“\(UnicodeScalar(i)!)”"
        default: String(format:"Byte %02X",i)
        }
    }
}
