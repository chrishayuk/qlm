import SwiftUI

// Every checkpoint in the remembered folder, newest first, with the two things the app can do
// with one: serve it to Chat, or inspect it here token by token.
struct CheckpointList: View {
    let entries: [CheckpointEntry]
    let served: String?
    let inspected: CheckpointEntry?
    let canServe: Bool
    let serve: (CheckpointEntry) -> Void
    let inspect: (CheckpointEntry) -> Void

    var body: some View {
        if entries.isEmpty {
            Text("No checkpoints found. Choose the folder that holds them.").foregroundStyle(.secondary)
        } else {
            ScrollView {
                VStack(alignment:.leading,spacing:0) {
                    ForEach(entries) { entry in
                        row(entry).padding(.vertical,7)
                        Divider()
                    }
                }
            }.frame(maxHeight:220)
        }
    }

    func row(_ entry: CheckpointEntry) -> some View {
        HStack(alignment:.firstTextBaseline,spacing:12) {
            VStack(alignment:.leading,spacing:2) {
                HStack(spacing:6) {
                    Text(entry.name).font(.body.weight(.medium))
                    if entry == entries.first { Text("newest").font(.caption2).foregroundStyle(.secondary) }
                }
                Text(entry.checkpoint.prefix(12) + " · " + entry.modified.formatted(date:.abbreviated,time:.shortened))
                    .font(.caption.monospaced()).foregroundStyle(.secondary)
                Text(verbatim:entry.fitLabel).font(.caption).foregroundStyle(entry.converged ? Color.secondary : Color.orange)
            }
            Spacer()
            if served == entry.checkpoint {
                Label("In Chat",systemImage:"checkmark").foregroundStyle(ice)
            } else {
                Button("Serve in Chat") { serve(entry) }.disabled(!canServe)
                    .help(canServe ? "Restart Chat's engine with this checkpoint." : "Chat uses a running engine, which serves its own model.")
            }
            Button(inspected == entry ? "Inspecting" : "Inspect token by token") { inspect(entry) }
                .disabled(inspected == entry)
        }
    }
}
