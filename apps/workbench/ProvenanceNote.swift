import SwiftUI

// Says which checkpoint produced a chat's saved replies when Chat now serves another one,
// and when the served engine is not this app's pinned revision. A replay on another
// checkpoint is a new run, not a replay.
struct ProvenanceNote: View {
    let saved: String?
    let replies: Bool
    let served: ServedModel?

    var lines: [String] {
        guard let served else { return [] }
        var out = [String]()
        if replies, let saved, saved != served.checkpoint {
            out.append("Saved replies came from model \(saved.prefix(12)). Chat now serves \(served.checkpoint.prefix(12)). Replaying or sending runs on \(served.checkpoint.prefix(12)), as a new run.")
        } else if replies && saved == nil {
            out.append("These saved replies do not record their model. Chat now serves \(served.checkpoint.prefix(12)). Replaying or sending runs on it, as a new run.")
        }
        if served.engine != served.pinned {
            out.append("The running engine is revision \(served.engine.prefix(8)), not this app's \(served.pinned.prefix(8)). Results describe that engine.")
        }
        return out
    }

    var body: some View {
        if !lines.isEmpty {
            VStack(alignment:.leading,spacing:4) {
                ForEach(lines,id:\.self) { Text($0) }
            }.font(.caption).foregroundStyle(.orange).textSelection(.enabled)
                .frame(maxWidth:740,alignment:.leading).padding(.horizontal,26).padding(.bottom,6)
        }
    }
}
