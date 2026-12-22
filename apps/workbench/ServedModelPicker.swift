import SwiftUI

// Chooses the checkpoint Chat's engine serves, from the folder the Models page remembers.
// Choosing one restarts only Chat's engine. Nothing else is loaded.
struct ServedModelPicker: View {
    @ObservedObject var engine: EngineServer
    let inspect: () -> Void
    @AppStorage(EngineSettings.checkpointFolder) private var folder = ""
    @State private var entries: [CheckpointEntry] = []

    var body: some View {
        VStack(alignment:.leading,spacing:10) {
            Text(engine.summary).font(.headline).textSelection(.enabled)
            if engine.source == .remote {
                Text("A running engine serves its own model. Change it where that engine runs.").foregroundStyle(.secondary)
            } else if folder.isEmpty {
                Text("Choose a checkpoint folder on the Models page first.").foregroundStyle(.secondary)
            } else {
                Text("Serve in Chat").font(.subheadline.bold())
                ScrollView {
                    VStack(alignment:.leading,spacing:6) {
                        ForEach(entries) { entry in
                            HStack {
                                VStack(alignment:.leading) {
                                    Text(entry.name)
                                    Text(entry.checkpoint.prefix(12) + " · " + entry.fitLabel).font(.caption).foregroundStyle(.secondary)
                                }
                                Spacer()
                                if engine.model?.checkpoint == entry.checkpoint { Image(systemName:"checkmark").foregroundStyle(ice) }
                                else { Button("Serve") { engine.serve(entry.url) } }
                            }
                        }
                    }
                }.frame(maxHeight:260)
            }
            Button("Inspect a checkpoint token by token…",action:inspect)
        }
        .task(id:folder) {
            let root = folder
            entries = root.isEmpty ? [] : await Task.detached { CheckpointFolder.scan(URL(fileURLWithPath:root)) }.value
        }
    }
}
