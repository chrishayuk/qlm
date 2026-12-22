import SwiftUI

struct Playground: View {
    @ObservedObject var lane: Lane
    let turns: [Action]
    let model: String
    let close: () -> Void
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
                                Text(f.decisions.indices.contains(stage) ? f.decisions[stage] : "Not reported").font(.title2.monospaced()).lineSpacing(9)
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
