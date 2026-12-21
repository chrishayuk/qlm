import SwiftUI

// A temporary intervention changes only the displayed frame, never the saved reply.
struct LinkExperiment: View {
    let worker: Worker
    let original: Frame
    let prefix: String
    @Binding var preview: Frame?
    @State private var failure = ""
    @State private var working = false

    var body: some View {
        VStack(alignment:.leading,spacing:8) {
            if preview != nil {
                Text("Original prediction · \(original.answer)")
                Button("Restore links") { preview=nil }
            } else if !original.edges.isEmpty {
                Menu("Remove link") {
                    ForEach(original.edges,id:\.self) { e in
                        Button("#\(e.source) \(original.nodes[e.source].label) → #\(e.target) \(original.nodes[e.target].label)") {
                            working=true
                            failure=""
                            Task { @MainActor in
                                defer { working=false }
                                do {
                                    preview = try await DEL4Read.next(prefix,turn:original.turn,
                                        removing:[e.source,e.target],worker:worker)
                                } catch is CancellationError {
                                } catch { failure=error.localizedDescription }
                            }
                        }
                    }
                }.disabled(working)
            }
            if !failure.isEmpty { Text(failure).foregroundStyle(.orange) }
        }
    }
}
