import SwiftUI

// Local sessions never enter the bundled model's notebook or replay queue.
struct LocalPlayground: View {
    let close: () -> Void
    @AppStorage(EngineSettings.checkpointFolder) private var folder = ""
    @State private var entries: [CheckpointEntry] = []
    @State private var loaded: CheckpointEntry?
    @FocusState private var composing: Bool
    @State private var worker: Worker?
    @State private var info: WorkerInfo?
    @State private var turns: [LocalTurn] = []
    @State private var selected: UUID?
    @State private var draft = ""
    @State private var status = ""
    @State private var limit = 40
    @State private var ends = 1
    @State private var sampled = false
    @State private var tenths = 8
    @State private var seed = 1
    @State private var budget = 1024
    @State private var history = true
    @State private var job: Task<Void,Never>?
    @State private var detail = "Output"
    @State private var picking = false
    @State private var began: Date?

    private var active: LocalTurn? { turns.first { $0.id == selected } ?? turns.last }
    private var busy: Bool { job != nil }
    private var prompt: String { LocalTurn.prompt(history:history ? turns : [],input:draft) }

    var body: some View {
        VStack(alignment:.leading,spacing:12) {
            HStack {
                Button("Back",systemImage:"chevron.left",action:close).disabled(busy)
                Text("Talk to a checkpoint").font(.title2.bold())
                Spacer()
                Text(folder.isEmpty ? "No folder chosen" : folder).font(.caption).foregroundStyle(.secondary)
                    .lineLimit(1).truncationMode(.head).help(folder)
                Button("Choose folder…") { picking = true }.disabled(busy)
            }
            HStack {
                Picker("Context limit",selection:$budget) {
                    ForEach([64,256,1024,4096],id:\.self) { Text("\($0)").tag($0) }
                }.fixedSize().help("Applies the next time a checkpoint loads.")
                Menu {
                    ForEach(entries) { entry in
                        Button(menuTitle(entry)) { load(entry) }
                    }
                } label: { Text(loaded?.name ?? (entries.isEmpty ? "No checkpoints found" : "Choose checkpoint")) }
                    .fixedSize().disabled(entries.isEmpty)
                Button("Load newest") { if let entry = entries.first { load(entry) } }
                    .disabled(entries.isEmpty || entries.first == loaded)
                if let worker {
                    if let loaded { Button("Use in Chat") { EngineServer.shared.serve(loaded.url) }
                        .help("Restart Chat's engine with this checkpoint. Chat and this page then run one engine each.") }
                    Button("Cold reload") { reload(worker) }
                    Button("Unload") { unload(worker) }
                }
                Spacer()
            }.disabled(busy)
            if busy {
                HStack {
                    ProgressView().controlSize(.small)
                    if let began {
                        TimelineView(.periodic(from:began,by:1)) { now in
                            Text("Reading the checkpoint, \(max(0,Int(now.date.timeIntervalSince(began)))) s. A large one can take a minute.").monospacedDigit()
                        }
                    }
                    Button("Stop") { job?.cancel() }
                }
            }
            if let info, let loaded {
                VStack(alignment:.leading,spacing:4) {
                    Text("""
                    Checkpoint       \(info.checkpoint_id)
                    Training engine  \(loaded.engine ?? "not recorded")
                    Configuration    \(loaded.config ?? "not recorded")
                    Population       \(loaded.population ?? "not recorded")
                    Running engine   \(info.engine_revision)
                    """).font(.caption.monospaced()).textSelection(.enabled)
                    Text(verbatim:"Fit: " + loaded.fitLabel).font(.callout.bold())
                        .foregroundStyle(loaded.converged ? ice : .orange)
                    if let note = (entries.first { $0.url == loaded.url } ?? loaded).note {
                        Text(verbatim:note).font(.callout).textSelection(.enabled)
                    }
                }
                if let newest = entries.first, newest != loaded, newest.modified > loaded.modified {
                    Text("A newer checkpoint is available: \(newest.name)").foregroundStyle(ice)
                }
            }
            if !status.isEmpty { Text(status).textSelection(.enabled).foregroundStyle(ice) }
            Divider()
            if let worker {
                HStack {
                    Toggle("Include conversation history",isOn:$history).disabled(!turns.isEmpty || busy)
                    Spacer()
                    Button("Clear turns") { turns = []; selected = nil; status = "" }.disabled(busy)
                }
                Text(history ? "Each turn starts a new session. Rust re-encodes earlier replies as observed text. Graph edits and generated-token origins are lost." :
                     "Each input starts a fresh document. Each result is compared with the previous input IDs.")
                    .font(.callout).foregroundStyle(.secondary)
                HSplitView {
                    List(turns,selection:$selected) { turn in
                        VStack(alignment:.leading,spacing:5) {
                            Text(turn.input).lineLimit(3)
                            Text(turn.limit == 0 ? "Context only" : turn.marked)
                                .foregroundStyle(ice).lineLimit(8)
                            if let sampling = turn.sampling { Text(verbatim:sampling.label).font(.caption).foregroundStyle(.secondary) }
                            if turn.closedInput {
                                Text("The model ended your sentence and stopped. Choose 2 sentences to let it go on.")
                                    .font(.caption).foregroundStyle(.secondary)
                            }
                        }.padding(.vertical,4).tag(turn.id)
                    }.frame(minWidth:235,idealWidth:300)
                    if let active {
                        inspector(active).frame(minWidth:400,maxWidth:.infinity,alignment:.leading).padding(.leading,10)
                    } else {
                        ContentUnavailableView("No turns yet",systemImage:"text.bubble",
                            description:Text("Add context without generating or send a prompt to the local Rust worker."))
                            .frame(minWidth:400,maxWidth:.infinity,maxHeight:.infinity)
                    }
                }
                HStack {
                    Picker("Next word",selection:$sampled) {
                        Text("Most likely word").tag(false)
                        Text("Sampled").tag(true)
                    }.fixedSize().help("The engine chooses every word in both cases.")
                    if sampled {
                        Stepper("Temperature \((Double(tenths) / 10).formatted(.number.precision(.fractionLength(1))))",value:$tenths,in:1...15).fixedSize()
                        Stepper("Seed \(seed)",value:$seed,in:1...9999).fixedSize()
                        Text("The same input, temperature and seed give the same reply. Change the seed for another.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    Spacer()
                }.disabled(busy)
                HStack {
                    TextField("Say something…",text:$draft,axis:.vertical).lineLimit(1...4).focused($composing)
                        .textFieldStyle(.roundedBorder).disabled(busy)
                        .background(ComposerReturn(focused:composing,send:{ if !busy, turns.count < 128 { send(worker,limit) } }))
                    Stepper("Up to \(limit) tokens",value:$limit,in:1...64).fixedSize()
                    Picker("Stop after",selection:$ends) {
                        ForEach(1...3,id:\.self) { Text($0 == 1 ? "1 sentence" : "\($0) sentences").tag($0) }
                    }.fixedSize().help("The number of ENDs the engine generates before it stops. Closing your own sentence counts as one.")
                    Button("Add context") { send(worker,0) }.disabled(!history)
                    Button("Generate") { send(worker,limit) }.keyboardShortcut(.defaultAction)
                }.disabled(busy || turns.count >= 128)
                HStack {
                    Text("\(prompt.utf8.count) / \(PreviewLimits.promptBytes) bytes · \(turns.count) / 128 turns")
                    Spacer()
                    let generated = turns.filter { $0.limit > 0 }
                    let measured = turns.compactMap(\.unknownPositions)
                    if !measured.isEmpty {
                        Text("Inputs with 〈unk〉  \(measured.filter { !$0.isEmpty }.count)/\(measured.count)")
                    } else { Text("〈unk〉 coverage unmeasured") }
                    Text("END first  \(generated.filter(\.firstEnd).count)/\(generated.count)   ·   Accuracy unscored")
                }.font(.caption).foregroundStyle(.secondary)
            } else {
                ContentUnavailableView("Load a checkpoint to start",systemImage:"cpu",
                    description:Text("Choose a trusted folder that holds one or more checkpoints. New ones appear here without a rebuild. The bundled Rust engine verifies each one when it loads and may refuse a newer format."))
                    .frame(maxWidth:.infinity,maxHeight:.infinity)
            }
            Text("Temporary session. Loading another checkpoint, unloading or going back discards these turns. Saved conversations are unchanged.")
                .font(.caption).foregroundStyle(.secondary)
        }.padding(22).frame(maxWidth:.infinity,maxHeight:.infinity,alignment:.topLeading).background(Color(white:0.085))
        .fileImporter(isPresented:$picking,allowedContentTypes:[.folder]) { result in
            switch result {
            case .success(let url):
                folder = url.path
                entries = []
            case .failure(let error): status = error.localizedDescription
            }
        }
        .task(id:folder) {
            // Look again while the page is open, so a finished run appears by itself.
            while !Task.isCancelled, !folder.isEmpty {
                let root = URL(fileURLWithPath:folder)
                let found = await Task.detached { CheckpointFolder.scan(root) }.value
                guard !Task.isCancelled else { return }
                if found != entries { entries = found }
                do { try await Task.sleep(for:.seconds(10)) } catch { return }
            }
        }
        .onDisappear {
            job?.cancel()
            if let worker { Task { await worker.stop() } }
        }
    }

    private func inspector(_ turn: LocalTurn) -> some View {
        VStack(alignment:.leading,spacing:8) {
            Picker("Inspect",selection:$detail) {
                ForEach(["Input","Output","Reads","Evidence","Scores"],id:\.self) { Text($0) }
            }.pickerStyle(.segmented)
            if let index = turns.firstIndex(where:{ $0.id == turn.id }), index > 0 {
                let previous = turns[index - 1]
                if previous.prompt.utf8.elementsEqual(turn.prompt.utf8) == false && previous.promptIDs == turn.promptIDs {
                    Text(previous.distributionDigest == turn.distributionDigest ?
                         "Different prompts produced identical input IDs and first distributions." :
                         "Different prompts produced identical input IDs.").foregroundStyle(.orange)
                }
            }
            ScrollView {
                VStack(alignment:.leading,spacing:10) {
                    switch detail {
                    case "Input":
                        Text(turn.prompt)
                        Text("Input IDs  \(String(describing:turn.promptIDs))")
                        if let unknown = turn.unknownPositions {
                            Text("〈unk〉 positions (zero-based)  \(String(describing:unknown))")
                        } else { Text("No 〈unk〉 row. Coverage unknown.") }
                    case "Output":
                        Text(turn.text.debugDescription)
                        Text("Generated IDs  \(String(describing:turn.ids))")
                        Text("Most probable first predictions").bold()
                        ForEach(turn.top,id:\.id) { row in
                            Text(verbatim:"\(row.label)   \((row.p * 100).formatted(.number.precision(.significantDigits(3))))%   ID \(row.id)")
                                .monospacedDigit()
                        }
                        Text(turn.limit == 0 ? "Context only" : turn.stopped ? "Stopped at END \(turn.ends) of \(turn.ends)" : "Generation budget reached")
                    case "Reads":
                        if let worker { TurnReadsView(turn:turn,worker:worker,busy:busy) }
                    case "Scores":
                        Text("First prediction · log probabilities in token ID order")
                        Text(String(decoding:turn.distribution,as:UTF8.self)).font(.caption.monospaced())
                    default:
                        Text("Graph evidence before generation")
                        Text(String(decoding:turn.evidence,as:UTF8.self)).font(.caption.monospaced())
                    }
                }.frame(maxWidth:.infinity,alignment:.leading).textSelection(.enabled)
            }
        }
    }

    private func menuTitle(_ entry: CheckpointEntry) -> String {
        let date = entry.modified.formatted(date:.abbreviated,time:.shortened)
        return "\(entry.name) · \(entry.checkpoint.prefix(8)) · \(date) · \(entry.fitLabel)"
    }

    // The current checkpoint and its turns stay until the next one has loaded and been verified.
    private func load(_ entry: CheckpointEntry) {
        status = "Loading \(entry.name)…"
        let bound = budget, previous = worker
        began = .now
        job = Task { @MainActor in
            defer { job = nil; began = nil }
            do {
                let model = try await Task.detached { try LocalCheckpoint(entry.url,budget:bound) }.value
                guard model.id == entry.checkpoint else { throw RPCError(message:"The checkpoint changed while loading. Try again.") }
                let candidate = Worker(BundledEngine.executable,local:model)
                let verified = try await candidate.cancellable { try await candidate.start() }
                try Task.checkCancellation()
                if let previous { await previous.stop() }
                info = verified; worker = candidate; loaded = entry
                turns = []; selected = nil
                status = "Loaded \(entry.name)."
                DispatchQueue.main.async { composing = true }
            } catch is CancellationError { status = "Loading stopped."
            } catch { status = "\(entry.name) was not loaded. \(error.localizedDescription)" }
        }
    }

    private func unload(_ current: Worker) {
        Task { await current.stop() }
        worker = nil; info = nil; loaded = nil; turns = []; selected = nil; status = ""; draft = ""
    }

    private func send(_ current: Worker, _ count: Int) {
        guard !draft.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty else {
            status = "Enter a prompt."
            return
        }
        let input = draft, request = prompt, sentences = ends
        let sampling = sampled && count > 0 ? Sampling(temperature:Double(tenths) / 10,seed:seed) : nil
        status = "Running…"
        job = Task { @MainActor in
            defer {
                job = nil
                // The field is disabled during a request and drops focus.
                DispatchQueue.main.async { composing = true }
            }
            do {
                let turn = try await current.cancellable {
                    try await current.generate(input:input,prompt:request,limit:count,ends:sentences,sampling:sampling)
                }
                try Task.checkCancellation()
                let retained = turns.reduce(0) { $0 + $1.evidence.count + $1.distribution.count }
                guard retained + turn.evidence.count + turn.distribution.count <= 64 * 1024 * 1024 else {
                    throw RPCError(message:"64 MiB evidence limit reached. Clear turns to start a new conversation.")
                }
                turns.append(turn)
                selected = turn.id
                draft = ""
                status = "Session replay matched."
            } catch is CancellationError { status = "Stopped. No turn was added."
            } catch { status = error.localizedDescription }
        }
    }

    private func reload(_ current: Worker) {
        status = "Reopening checkpoint…"
        began = .now
        job = Task { @MainActor in
            defer { job = nil; began = nil }
            await current.stop()
            do {
                info = try await current.start()
                for (index,turn) in turns.enumerated() {
                    try Task.checkCancellation()
                    let replay = try await current.cancellable {
                        try await current.generate(input:turn.input,prompt:turn.prompt,limit:turn.limit,ends:turn.ends,sampling:turn.sampling)
                    }
                    guard turn.digest == replay.digest else {
                        throw RPCError(message:"Cold replay differs at turn \(index+1).")
                    }
                }
                status = "Cold reload matched \(turns.count) turns."
            } catch is CancellationError { status = "Stopped before every turn was compared."
            } catch { status = error.localizedDescription }
        }
    }
}
