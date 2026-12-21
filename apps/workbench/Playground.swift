import SwiftUI

struct Playground: View {
    @ObservedObject var lane: Lane
    let turns: [Action]
    let model: String
    let close: () -> Void
    @State private var local = false
    @State private var panel = "Graph"
    @State private var preview: Frame?
    @State private var zoom: CGFloat = 1
    @State private var playing = false
    @State private var delay = 1.0
    @State private var details = true
    @State private var stage = 0
    @State private var isolate = false
    @State private var source = "story"

    var body: some View {
        VStack(spacing:16) {
            HStack {
                Button("Back",systemImage:"chevron.left",action:close).keyboardShortcut(.cancelAction)
                Text(model).foregroundStyle(ice).lineLimit(1)
                Spacer()
                Picker("View",selection:$panel) {
                    ForEach(["Graph","Attention","Decisions"],id:\.self) { Text($0) }
                }.labelsHidden().pickerStyle(.segmented).fixedSize()
                Spacer()
                Button("Local checkpoint…") { playing = false; local = true }
                Button { details.toggle() } label: { Image(systemName:"sidebar.right") }.help("Toggle evidence")
                Button { NSApp.keyWindow?.toggleFullScreen(nil) } label: {
                    Image(systemName:"arrow.up.left.and.arrow.down.right")
                }.help("Toggle full screen")
            }
            if let original = lane.frame {
                let f = preview?.turn == original.turn ? (preview ?? original) : original
                HStack(alignment:.center,spacing:25) {
                    if turns.indices.contains(f.turn) {
                        Text(turns[f.turn].description).font(.title2).lineLimit(3).help(turns[f.turn].description)
                    }
                    Spacer()
                    Text(f.answer.replacingOccurrences(of:"\n",with:"↵")).lineLimit(2)
                        .font(.system(size:30,weight:.semibold)).foregroundStyle(ice)
                }.textSelection(.enabled)
                HStack(spacing:18) {
                    VStack {
                        if panel == "Graph" {
                            HStack {
                                Text("\(f.nodes.count) nodes · \(f.edges.count) links in snapshot").foregroundStyle(.secondary)
                                Spacer()
                                Toggle("Focus",isOn:$isolate).disabled(lane.selected == nil)
                                Slider(value:$zoom,in:0.65...2.75).frame(width:96)
                                Button("Fit width") { zoom = 1 }
                            }
                            Network(frame:f,selected:$lane.selected,stage:stage,zoom:zoom,
                                    isolated:isolate && lane.selected != nil)
                                .clipShape(RoundedRectangle(cornerRadius:16))
                        } else if panel == "Attention" {
                            attention(f)
                        } else {
                            Picker("Decision",selection:$stage) {
                                ForEach(stages.indices,id:\.self) { Text(stages[$0]).tag($0) }
                            }.labelsHidden().pickerStyle(.segmented)
                            ScrollView {
                                Text(f.decisions[stage]).font(.title2.monospaced()).lineSpacing(9)
                                    .frame(maxWidth:.infinity,alignment:.leading).textSelection(.enabled).padding()
                            }
                        }
                    }.frame(maxWidth:.infinity,maxHeight:.infinity)
                    if details {
                        ScrollView {
                            VStack(alignment:.leading,spacing:16) {
                                if lane.predictsOneToken, turns.indices.contains(original.turn) {
                                    LinkExperiment(worker:lane.worker,original:original,prefix:turns[original.turn].text,preview:$preview).id(original.turn)
                                    Text(f.why).font(.callout).textSelection(.enabled)
                                }
                                if let n = f.nodes.first(where: { $0.id == lane.selected }) {
                                    Text("#\(n.id)   \(n.label)").font(.title2.bold()).foregroundStyle(ice)
                                    Text([n.kind,n.status,n.origin].filter { !$0.isEmpty }.joined(separator:" · "))
                                    ForEach(f.edges.filter { $0.touches(n.id) },id:\.self) { edge in
                                        Button("#\(edge.source)  \(edge.kind) → #\(edge.target)") {
                                            lane.selected = edge.source == n.id ? edge.target : edge.source
                                        }.buttonStyle(.link)
                                    }
                                }
                                if let numeric = f.numeric { NumericDetail(read:numeric,frame:f.why) }
                                if !f.predictions.isEmpty {
                                    Text(lane.predictsOneToken ? "Next token" : "Next ID · before generation").font(.headline)
                                    Bars(scores:f.predictions)
                                }
                                Text(lane.identity).font(.caption.monospaced()).foregroundStyle(.secondary)
                            }.frame(maxWidth:.infinity,alignment:.leading).padding()
                        }.frame(width:258).background(.white.opacity(0.045),in:RoundedRectangle(cornerRadius:16))
                    }
                }
                HStack {
                    Button {
                        if !playing && lane.cursor == lane.frames.count-1 { lane.inspect(0) }
                        playing.toggle()
                    } label: { Image(systemName:playing ? "pause.fill" : "play.fill") }
                    Picker("Speed",selection:$delay) {
                        Text("½×").tag(2.0)
                        Text("1×").tag(1.0)
                        Text("2×").tag(0.5)
                    }.labelsHidden().fixedSize()
                    TimelineBar(lane:lane)
                }
            } else {
                ContentUnavailableView("No execution recorded",systemImage:"point.3.connected.trianglepath.dotted",
                                       description:Text("Send a prompt in Chat or replay a saved conversation first."))
            }
        }.padding(20).background(Color(white:0.085))
        .sheet(isPresented:$local) { LocalPlayground() }
        .onChange(of:lane.cursor) { _,_ in preview=nil }
        .task(id:playing) {
            while playing && lane.cursor+1 < lane.frames.count {
                do { try await Task.sleep(for:.seconds(delay)) } catch { return }
                lane.inspect(lane.cursor+1)
            }
            if !Task.isCancelled { playing = false }
        }
    }

    @ViewBuilder func attention(_ f: Frame) -> some View {
        if let reads = f.attention, let read = reads.first(where:{ $0.source == source }) ?? reads.first {
            HStack {
                Picker("Read",selection:Binding(get:{ read.source },set:{ source = $0 })) {
                    ForEach(Array(Set(reads.map(\.source))).sorted(),id:\.self) { Text($0) }
                }.fixedSize()
                Spacer()
                Text("\(read.terms.count) of \(read.total) terms")
            }
            Text("Pre-generation read weights · brighter tiles carry more weight within this read.")
                .foregroundStyle(.secondary)
            let peak = max(1e-12,read.terms.map(\.weight).max() ?? 0)
            ScrollView {
                LazyVGrid(columns:[GridItem(.adaptive(minimum:126))],spacing:10) {
                    ForEach(read.terms.indices,id:\.self) { i in
                        let term = read.terms[i]
                        Button {
                            lane.selected = term.node
                            if f.nodes.contains(where:{ $0.id == term.node }) { panel = "Graph" }
                        } label: {
                            VStack(spacing:7) {
                                Text(term.label).font(.title2.bold()).lineLimit(1)
                                Text(term.weight.formatted(.percent.precision(.significantDigits(3)))).monospacedDigit()
                                Text("#\(term.node)").font(.caption.monospaced())
                            }.frame(maxWidth:.infinity).padding(.vertical,15)
                                .background(ice.opacity(0.07+0.56*min(1,max(0,term.weight/peak))),in:RoundedRectangle(cornerRadius:12))
                        }.buttonStyle(.plain).help("Score \(term.score) · weight \(term.weight)")
                    }
                }
            }
            Text("A read weight alone does not establish causal influence.").foregroundStyle(.secondary)
        } else {
            if let i = lane.frames.indices.first(where:{
                lane.frames[$0].turn == f.turn && lane.frames[$0].attention?.isEmpty == false
            }) { Button("Go to recorded weights · " + lane.frames[i].step) { lane.inspect(i) } }
            ContentUnavailableView("No read weights at this step",systemImage:"square.grid.3x3",
                description:Text("This checkpoint exposes occurrence paths. Use Inspect to examine them."))
        }
    }
}

// Local sessions never enter the bundled model's notebook or replay queue.
private struct LocalPlayground: View {
    @Environment(\.dismiss) private var dismiss
    @State private var worker: Worker?
    @State private var info: WorkerInfo?
    @State private var turns: [LocalTurn] = []
    @State private var selected: UUID?
    @State private var draft = ""
    @State private var status = ""
    @State private var limit = 12
    @State private var budget = 256
    @State private var history = true
    @State private var job: Task<Void,Never>?
    @State private var detail = "Input"
    @State private var picking = false

    private var active: LocalTurn? { turns.first { $0.id == selected } ?? turns.last }
    private var busy: Bool { job != nil }
    private var prompt: String { LocalTurn.prompt(history:history ? turns : [],input:draft) }

    var body: some View {
        VStack(alignment:.leading,spacing:12) {
            HStack {
                Text("Local Playground").font(.title2.bold())
                Spacer()
                Button("Done") { dismiss() }.keyboardShortcut(.cancelAction)
            }
            HStack {
                Picker("Context limit",selection:$budget) {
                    ForEach([64,256,1024,4096],id:\.self) { Text("\($0)").tag($0) }
                }.fixedSize().disabled(worker != nil)
                Button("Choose folder…") { picking = true }.disabled(worker != nil)
                if let worker {
                    Button("Cold reload") { reload(worker) }
                    Button("Unload") { unload(worker) }
                }
                Spacer()
            }.disabled(busy)
            if busy {
                HStack {
                    ProgressView().controlSize(.small)
                    Button("Stop") { job?.cancel() }
                }
            }
            if let info {
                Text("Checkpoint  \(info.checkpoint_id)\nEngine      \(info.engine_revision)")
                    .font(.caption.monospaced()).textSelection(.enabled)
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
                            Text(turn.limit == 0 ? "Context only" : turn.firstEnd ? "〈end〉" : turn.text)
                                .foregroundStyle(ice).lineLimit(5)
                        }.padding(.vertical,4).tag(turn.id)
                    }.frame(minWidth:235,idealWidth:300)
                    if let active {
                        inspector(active).frame(minWidth:400,maxWidth:.infinity,alignment:.leading).padding(.leading,10)
                    } else {
                        ContentUnavailableView("No turns yet",systemImage:"text.bubble",
                            description:Text("Add context without generating or send a prompt to the local Rust worker."))
                    }
                }
                HStack {
                    TextField("Enter a prompt…",text:$draft,axis:.vertical).lineLimit(1...4)
                        .textFieldStyle(.roundedBorder).disabled(busy)
                    Stepper("Up to \(limit) tokens",value:$limit,in:1...64).fixedSize()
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
                ContentUnavailableView("Choose a trusted checkpoint directory",systemImage:"folder",
                    description:Text("Select the folder containing manifest.json and vocab.txt. The bundled Rust engine verifies compatibility."))
            }
            Text("Temporary session. Unloading or closing discards these turns and leaves saved conversations unchanged.")
                .font(.caption).foregroundStyle(.secondary)
        }.padding(22).frame(minWidth:820,idealWidth:960,minHeight:600,idealHeight:710)
        .fileImporter(isPresented:$picking,allowedContentTypes:[.folder]) { result in
            switch result {
            case .success(let url): load(url)
            case .failure(let error): status = error.localizedDescription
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
                ForEach(["Input","Output","Evidence","Scores"],id:\.self) { Text($0) }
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
                        Text(turn.limit == 0 ? "Context only" : turn.stopped ? "END selected" : "Generation budget reached")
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

    private func load(_ url: URL) {
        status = "Checking checkpoint…"
        let bound = budget
        job = Task { @MainActor in
            defer { job = nil }
            do {
                let model = try await Task.detached { try LocalCheckpoint(url,budget:bound) }.value
                let candidate = Worker(DEL4Read.executable,local:model)
                let verified = try await candidate.start()
                try Task.checkCancellation()
                info = verified
                worker = candidate
                status = url.lastPathComponent
            } catch { status = error.localizedDescription }
        }
    }

    private func unload(_ current: Worker) {
        Task { await current.stop() }
        worker = nil; info = nil; turns = []; selected = nil; status = ""; draft = ""
    }

    private func send(_ current: Worker, _ count: Int) {
        guard !draft.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty else {
            status = "Enter a prompt."
            return
        }
        let input = draft, request = prompt
        status = "Running…"
        job = Task { @MainActor in
            defer { job = nil }
            do {
                let turn = try await current.cancellable {
                    try await current.generate(input:input,prompt:request,limit:count)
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
        job = Task { @MainActor in
            defer { job = nil }
            await current.stop()
            do {
                info = try await current.start()
                for (index,turn) in turns.enumerated() {
                    try Task.checkCancellation()
                    let replay = try await current.cancellable {
                        try await current.generate(input:turn.input,prompt:turn.prompt,limit:turn.limit)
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
