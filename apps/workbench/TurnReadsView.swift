import SwiftUI

struct TurnReadsView: View {
    let turn: LocalTurn
    let worker: any TokenInspector
    private var chat: Bool { worker is ChatInspector }
    let busy: Bool
    @State private var steps: [Int:TurnStep] = [:]
    @State private var selected = 0
    @State private var retry = 0
    @State private var effect: LinkEffect?
    @State private var failure = ""
    @State private var removal: Task<Void,Never>?
    private let shown = 24

    var body: some View {
        VStack(alignment:.leading,spacing:10) {
            Text(chat ? "Choose a token for alternatives and graph reads. ↻ marks a prefix replay." : "Choose a generated token. The figure is the probability the model gave it" + (turn.sampling == nil ? "." : ", before the temperature and the limit to the \(Sampling.top) most likely words.")).foregroundStyle(.secondary)
            LazyVGrid(columns:[GridItem(.adaptive(minimum:92),spacing:6)],alignment:.leading,spacing:6) {
                ForEach(turn.ids.indices,id:\.self) { chip($0) }
            }
            if !failure.isEmpty {
                Text(failure).foregroundStyle(.orange)
                if steps[selected] == nil { Button("Try again") { failure = ""; retry += 1 }.disabled(busy) }
            }
            if let step = steps[selected] { detail(step) }
            else if turn.ids.isEmpty { Text("This turn generated nothing.").foregroundStyle(.secondary) }
            else if failure.isEmpty { Text("Reading the engine's evidence…").foregroundStyle(.secondary) }
        }
        // Requests are not interrupted here, because that would also end a turn being generated.
        .task(id:"\(turn.id) \(busy) \(chat ? selected : 0) \(retry)") { await load() }
        .onChange(of:turn.id) { _,_ in removal?.cancel(); steps = [:]; selected = 0; effect = nil; failure = "" }
        .onDisappear { removal?.cancel() }
    }

    private func load() async {
        guard !busy else { return }
        let indices = chat ? [selected] : Array(turn.ids.indices)
        for index in indices where turn.ids.indices.contains(index) && steps[index] == nil {
            do {
                let step = try await worker.step(index,of:turn)
                if Task.isCancelled { return }
                steps[index] = step
            } catch is CancellationError { return }
            catch { if !Task.isCancelled { failure = "Token \(index + 1): " + error.localizedDescription }; return }
        }
    }

    private func percent(_ x: Double) -> String { (x * 100).formatted(.number.precision(.significantDigits(3))) + "%" }

    private func chip(_ index: Int) -> some View {
        let step = steps[index]
        let name = turn.vocabulary.label(turn.ids[index])
        return Button {
            if selected != index {
                removal?.cancel()
                if chat { failure = "" }
                selected = index
                effect = nil
            }
        } label: {
            VStack(alignment:.leading,spacing:1) {
                Text(verbatim:name).lineLimit(1)
                Text(verbatim:step.map { $0.basis?.chosen.map { (chat && index > 0 ? "↻ " : "") + percent($0.p) } ?? "not available" } ?? "Token \(index + 1)")
                    .font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
            }.frame(maxWidth:.infinity,alignment:.leading).padding(5)
                .background(index == selected ? ice.opacity(0.25) : .white.opacity(0.05),in:RoundedRectangle(cornerRadius:6))
        }.buttonStyle(.plain).accessibilityLabel("Token \(index + 1), \(name)")
    }

    @ViewBuilder private func detail(_ step: TurnStep) -> some View {
        Text(verbatim:"Token \(step.id + 1) of \(turn.ids.count): \(step.label)").bold()
        if chat {
            Text(step.id == 0 ? "Original prediction · from the reply" :
                 "Prefix replay · the engine read earlier output as input. IDs and continuation match. Original graph state is unavailable.")
                .font(.callout).foregroundStyle(step.id == 0 ? Color.secondary : Color.orange)
        }
        if let basis = step.basis {
            Bars(scores:basis.top.map { Score(label:$0.label,p:$0.p) })
            DisclosureGroup("Input and token IDs") {
                VStack(alignment:.leading,spacing:4) {
                    Text(verbatim:basis.prompt)
                    Text(verbatim:"Input IDs " + String(describing:basis.promptIDs))
                    if let chosen = basis.chosen { Text(verbatim:"Generated ID " + String(chosen.id)) }
                }.font(.caption.monospaced()).textSelection(.enabled)
            }
        } else {
            Text("Probabilities: not available. The engine reports them only for the first token after an input, and giving it these words as input did not reproduce this step exactly. The first word of a new sentence is always such a step.")
                .foregroundStyle(.secondary)
        }
        if let effect, effect.turn == step.basis?.id { result(effect,end:turn.end) }
        ForEach(step.reads.reads) { read in
            Text(read.name).bold()
            if !read.note.isEmpty { Text(verbatim:read.note).foregroundStyle(.secondary) }
            ForEach(read.pointers.prefix(shown)) { row($0,read.measure,step.basis) }
            if read.pointers.count > shown {
                Text("\(read.pointers.count - shown) more, not listed.").foregroundStyle(.secondary)
            }
        }
        if !step.reads.unavailable.isEmpty { Text("Not available").bold() }
        ForEach(step.reads.unavailable,id:\.self) { Text(verbatim:$0).foregroundStyle(.secondary) }
        if !step.reads.removable {
            Text("Link removal: not available. The engine lists no removable link for this prediction.").foregroundStyle(.secondary)
        }
        Text("A weight shows what a read used. Only a removal shows whether it changed the prediction.")
            .font(.caption).foregroundStyle(.secondary)
    }

    private func row(_ p: ReadPointer, _ measure: String, _ basis: LocalTurn?) -> some View {
        HStack {
            Text(verbatim:"\(p.word) #\(p.node)" + (p.next.map { " → \($0.word) #\($0.node)" } ?? "")).help(p.name)
            Text(verbatim:"\(measure) \(p.weight.formatted(.number.precision(.significantDigits(3))))").monospacedDigit().foregroundStyle(ice)
            if !p.note.isEmpty { Text(verbatim:p.note).foregroundStyle(.secondary) }
            Spacer()
            if p.link != nil, let basis { Button("Remove link") { remove(p,basis) }.disabled(busy || removal != nil) }
        }
    }

    private func result(_ e: LinkEffect, end: Int) -> some View {
        VStack(alignment:.leading,spacing:6) {
            HStack {
                Text(verbatim:"Without \(e.pointer.name)").bold()
                Spacer()
                Button("Restore") { effect = nil }
            }
            Grid(alignment:.leading,horizontalSpacing:18,verticalSpacing:3) {
                GridRow { Text("Outcome"); Text("With link"); Text("Without") }.foregroundStyle(.secondary)
                ForEach(e.changes) { c in
                    GridRow { Text(verbatim:c.label); Text(verbatim:percent(c.before)); Text(verbatim:percent(c.after)) }
                        .foregroundStyle(c.before == c.after ? .primary : ice)
                }
            }.monospacedDigit()
            Text(verbatim:"Rest of the reply without the link: " + (e.ids.first == end ? Vocabulary.endLabel : e.text.debugDescription))
            Text("A temporary run on a fresh graph. The turn is unchanged.").font(.caption).foregroundStyle(.secondary)
        }.padding(10).background(.white.opacity(0.05),in:RoundedRectangle(cornerRadius:8))
    }

    private func remove(_ p: ReadPointer, _ basis: LocalTurn) {
        failure = ""
        removal = Task { @MainActor in
            defer { removal = nil }
            do {
                let found = try await worker.removing(p,from:basis)
                try Task.checkCancellation()
                effect = found
            } catch is CancellationError {
            } catch { if !Task.isCancelled { effect = nil; failure = error.localizedDescription } }
        }
    }
}
