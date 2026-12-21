import SwiftUI

struct TurnReadsView: View {
    let turn: LocalTurn
    let worker: Worker
    let busy: Bool
    @State private var effect: LinkEffect?
    @State private var failure = ""
    @State private var job: Task<Void,Never>?
    private let shown = 24

    var body: some View {
        VStack(alignment:.leading,spacing:10) {
            Text("Evidence for the first prediction of this turn, as the engine reported it.").foregroundStyle(.secondary)
            if let effect, effect.turn == turn.id { result(effect) }
            if !failure.isEmpty { Text(failure).foregroundStyle(.orange) }
            ForEach(turn.reads.reads) { read in
                Text(read.name).bold()
                if !read.note.isEmpty { Text(verbatim:read.note).foregroundStyle(.secondary) }
                ForEach(read.pointers.prefix(shown)) { row($0,read.measure) }
                if read.pointers.count > shown {
                    Text("\(read.pointers.count - shown) more in the Evidence tab.").foregroundStyle(.secondary)
                }
            }
            Text("Not available").bold()
            ForEach(turn.reads.unavailable,id:\.self) { Text(verbatim:$0).foregroundStyle(.secondary) }
            if !turn.reads.removable {
                Text("Link removal: not available. This checkpoint has no occurrence read.").foregroundStyle(.secondary)
            }
            Text("A weight shows what a read used. Only a removal shows whether it changed the prediction.")
                .font(.caption).foregroundStyle(.secondary)
        }
        .onChange(of:turn.id) { _,_ in job?.cancel(); effect = nil; failure = "" }
        .onDisappear { job?.cancel() }
    }

    private func row(_ p: ReadPointer, _ measure: String) -> some View {
        HStack {
            Text(verbatim:"\(p.word) #\(p.node)" + (p.next.map { " → \($0.word) #\($0.node)" } ?? ""))
            Text(verbatim:"\(measure) \(p.weight.formatted(.number.precision(.significantDigits(3))))").monospacedDigit().foregroundStyle(ice)
            if !p.note.isEmpty { Text(verbatim:p.note).foregroundStyle(.secondary) }
            Spacer()
            if p.link != nil { Button("Remove link") { remove(p) }.disabled(busy || job != nil) }
        }
    }

    private func result(_ e: LinkEffect) -> some View {
        func percent(_ x: Double) -> String { (x * 100).formatted(.number.precision(.significantDigits(3))) + "%" }
        return VStack(alignment:.leading,spacing:6) {
            HStack {
                Text(verbatim:"Without \(e.pointer.word) #\(e.pointer.node) → \(e.pointer.next?.word ?? "") #\(e.pointer.next?.node ?? 0)").bold()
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
            Text(verbatim:"Reply without the link: " + (e.ids.first == turn.end ? "〈end〉" : e.text.debugDescription))
            Text("A temporary run on a fresh graph. The turn above is unchanged.").font(.caption).foregroundStyle(.secondary)
        }.padding(10).background(.white.opacity(0.05),in:RoundedRectangle(cornerRadius:8))
    }

    private func remove(_ p: ReadPointer) {
        failure = ""
        let subject = turn
        job = Task { @MainActor in
            defer { job = nil }
            do {
                let found = try await worker.cancellable { try await worker.removing(p,from:subject) }
                try Task.checkCancellation()
                effect = found
            } catch is CancellationError {
            } catch { effect = nil; failure = error.localizedDescription }
        }
    }
}
