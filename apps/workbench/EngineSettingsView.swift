import SwiftUI

// Where Chat's model comes from. Changes apply when the owner presses the button.
struct EngineSettingsView: View {
    @ObservedObject var engine = EngineServer.shared
    @AppStorage(EngineSettings.source) private var source = EngineSource.own.rawValue
    @AppStorage(EngineSettings.address) private var address = EngineSettings.defaultAddress
    @AppStorage(EngineSettings.port) private var port = EngineSettings.defaultPort

    var body: some View {
        VStack(alignment:.leading,spacing:10) {
            Text("Engine").font(.headline)
            Picker("Engine",selection:$source) {
                ForEach(EngineSource.allCases) { Text($0.label).tag($0.rawValue) }
            }.pickerStyle(.radioGroup).labelsHidden()
            if source == EngineSource.own.rawValue {
                HStack {
                    Text("Port")
                    TextField("Port",value:$port,format:.number.grouping(.never)).frame(width:80)
                }
                Text("The app starts the bundled engine at launch with the checkpoint last chosen under Models, or the built-in test model. It stops it when the app quits.")
                    .font(.caption).foregroundStyle(.secondary)
            } else {
                TextField("Address",text:$address).textFieldStyle(.roundedBorder)
                Text("Only an engine on this Mac is accepted until the engine authenticates clients. For an engine on another Mac, open an SSH tunnel on the same port, for example ssh -N -L \(EngineSettings.defaultPort):127.0.0.1:\(EngineSettings.defaultPort) HOST, and use http://127.0.0.1:\(EngineSettings.defaultPort).")
                    .font(.caption).foregroundStyle(.secondary).textSelection(.enabled)
            }
            HStack {
                Button(source == EngineSource.own.rawValue ? "Restart engine" : "Connect") { engine.restart() }
                if case .starting = engine.state { ProgressView().controlSize(.small) }
            }
            Text(engine.summary).font(.caption.monospaced()).textSelection(.enabled)
        }
    }
}
