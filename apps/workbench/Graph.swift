import SwiftUI

// What each frame reports, in order. These are not the engine's five decisions:
// the engine names its own steps inside the reads.
let stages = ["Reads", "Graph", "Choice", "Output", "Context"]
private let kinds = ["token", "entity", "quantity", "result", "goal"]
private let palette: [Color] = [.secondary, .teal, .orange, .indigo, .pink]

struct Network: View {
    let frame: Frame
    @Binding var selected: Int?
    let stage: Int
    let zoom: CGFloat
    var isolated = false
    var body: some View {
        let columns = kinds.filter { k in frame.nodes.contains { $0.kind == k } }
        let width = CGFloat(max(1,columns.count)) * 113
        let positions = layout(columns)
        let height = (positions.values.map(\.y).max() ?? 0) + 34
        let focus = emphasis()
        GeometryReader { proxy in
            let scale = zoom * min(1.2,proxy.size.width / width)
            ScrollView([.horizontal,.vertical]) {
            Canvas { context, _ in
                context.scaleBy(x:scale,y:scale)
                for (i,k) in columns.enumerated() {
                    context.draw(Text(k.uppercased()).font(.system(size: 10, weight: .semibold))
                        .foregroundColor(.secondary), at: CGPoint(x: 56 + i * 113, y: 15))
                }
                for e in frame.edges {
                    guard let a = positions[e.source], let b = positions[e.target] else { continue }
                    let on = (focus.contains(e.source) && focus.contains(e.target)) ||
                        (stage == 1 && e.kind == "derived_from") || (stage == 3 && e.kind == "asked")
                    let dx: CGFloat = a.x == b.x ? 52 : (b.x > a.x ? 43 : -43)
                    let start = CGPoint(x:a.x + dx,y:a.y)
                    let end = CGPoint(x:b.x + (a.x == b.x ? dx : -dx),y:b.y)
                    var path = Path()
                    path.move(to:start)
                    path.addCurve(to:end, control1:CGPoint(x:start.x + dx * 0.45,y:a.y),
                                  control2:CGPoint(x:end.x + (a.x == b.x ? dx : -dx) * 0.45,y:b.y))
                    context.stroke(path, with:.color(on ? .orange : .secondary.opacity(0.3)), lineWidth:on ? 2 : 0.8)
                    context.fill(Path(ellipseIn:CGRect(x:end.x-2,y:end.y-2,width:4,height:4)),
                                 with:.color(on ? .orange : .secondary))
                }
                for n in frame.nodes {
                    guard let p = positions[n.id] else { continue }
                    let rect = CGRect(x:p.x-43,y:p.y-15,width:86,height:30)
                    let box = Path(roundedRect:rect,cornerRadius:7)
                    let color = palette[kinds.firstIndex(of:n.kind)!]
                    context.fill(box, with:.color(Color(nsColor:.controlBackgroundColor)))
                    context.fill(box, with:.color(color.opacity(n.id == selected ? 0.28 : 0.09)))
                    context.stroke(box, with:.color(focus.contains(n.id) ? .orange : color.opacity(0.6)),
                                   lineWidth:n.id == selected ? 2.8 : 1)
                    let mark = n.status.contains("committed") ? "✓" : ""
                    context.draw(Text("\(mark)\(n.label.prefix(10))").font(.system(size:11,weight:.medium)),
                                 at:CGPoint(x:p.x,y:p.y-5))
                    context.draw(Text("#\(n.id)").font(.system(size:9,design:.monospaced)).foregroundColor(.secondary),
                                 at:CGPoint(x:p.x,y:p.y+7))
                }
            }
            .frame(width:width * scale,height:max(height,120) * scale)
            .contentShape(Rectangle())
            .onTapGesture { p in
                selected = positions.first { abs($0.value.x-p.x/scale)<44 && abs($0.value.y-p.y/scale)<16 }?.key
            }
        }
        .frame(maxWidth:.infinity,maxHeight:.infinity)
        .background(Color(nsColor:.textBackgroundColor))
        }
    }

    func layout(_ columns: [String]) -> [Int:CGPoint] {
        var pos = [Int:CGPoint]()
        for (i,k) in columns.enumerated() {
            let focus = emphasis()
            let group = frame.nodes.filter { $0.kind == k && (!isolated || focus.contains($0.id)) }.sorted { a,b in
                if a.status.contains("committed") != b.status.contains("committed") {
                    return a.status.contains("committed")
                }
                return a.id > b.id
            }
            for (j,n) in group.enumerated() { pos[n.id] = CGPoint(x:56+i*113,y:48+j*40) }
        }
        return pos
    }

    func emphasis() -> Set<Int> {
        var ids = Set(stage == 0 && selected == nil ? frame.highlights : [])
        guard let selected else { return ids }
        ids.insert(selected)
        for e in frame.edges where e.touches(selected) {
            ids.insert(e.source)
            ids.insert(e.target)
        }
        var ancestors: Set<Int> = [selected]
        while true {
            let old = ancestors
            for e in frame.edges where old.contains(e.source) &&
                ["derived_from","expresses","responds_to","asked"].contains(e.kind) {
                ancestors.insert(e.target)
            }
            if old == ancestors { break }
        }
        ids.formUnion(ancestors)
        for e in frame.edges where e.kind == "numeric.mentions" && ancestors.contains(e.target) {
            ids.insert(e.source)
        }
        var downstream: Set<Int> = [selected]
        while true {
            let old = downstream
            for e in frame.edges where e.kind == "derived_from" && old.contains(e.target) {
                downstream.insert(e.source)
            }
            if old == downstream { return ids.union(downstream) }
        }
    }
}

struct Inspector: View {
    @ObservedObject var lane: Lane
    let editable: Bool
    let submit: (Action) -> Void
    @State var zoom: CGFloat = 1
    @State var selectedSlot: Link?
    @State var replacement = ""
    @State var stage = 0
    @State var value = ""
    var body: some View {
        VStack(alignment:.leading,spacing:10) {
            HStack {
                Label("Working graph",systemImage:"point.3.connected.trianglepath.dotted").font(.headline)
                Spacer()
                if let f = lane.frame { Text("\(f.nodes.count) nodes · \(f.edges.count) links").font(.caption) }
                Button { zoom = max(0.55,zoom-0.15) } label: { Image(systemName:"minus.magnifyingglass") }
                Button("Fit") { zoom = 1 }
                Button { zoom = min(3,zoom+0.15) } label: { Image(systemName:"plus.magnifyingglass") }
            }
            if let f = lane.frame {
                Network(frame:f,selected:$lane.selected,stage:stage,zoom:zoom)
                    .id("\(f.turn)-\(f.step)").transition(.opacity)
                    .animation(.easeInOut(duration:0.16), value:lane.cursor)
                    .frame(minHeight:90,maxHeight:.infinity)
                    .clipShape(RoundedRectangle(cornerRadius:10))
                Picker("Decision",selection:$stage) {
                    ForEach(stages.indices,id:\.self) { i in Text(stages[i]).tag(i) }
                }.labelsHidden().pickerStyle(.segmented)
                ScrollView {
                    VStack(alignment:.leading,spacing:9) {
                        if let read = f.numeric, lane.selected == f.emitted {
                            NumericDetail(read:read,frame:f.why)
                            Divider()
                        }
                        if let n = f.nodes.first(where: { $0.id == lane.selected }) {
                            Text("#\(n.id)   \(n.kind)   \(n.label)   \(n.status)").font(.headline)
                            Text(n.origin.isEmpty ? "Provenance unavailable" : n.origin)
                            if n.editable && editable {
                                HStack {
                                    TextField("New integer",text:$value).frame(width:95)
                                    Button(lane.cursor == lane.frames.count-1 ? "Apply edit" : "Edit and replay later turns") { submit(Action(mode:"Edit",text:value,node:n.id)) }
                                        .disabled(Int(value) == nil)
                                }
                            }
                            ForEach(Array(f.edges.filter { $0.touches(n.id) }.enumerated()),id:\.offset) { _,e in
                                Button("#\(e.source) → #\(e.target)   \(e.kind)   \(e.weight.formatted(.number.precision(.significantDigits(1...5))))") {
                                    lane.selected = e.source == n.id ? e.target : e.source
                                }.buttonStyle(.link)
                            }
                            if editable && n.kind == "entity" {
                                ForEach(f.edges.filter { $0.source == n.id && $0.kind.hasPrefix("slot/") },id:\.self) { e in
                                    Button("Edit \(e.kind) → #\(e.target)") {
                                        replacement = ""
                                        selectedSlot = e
                                    }
                                }
                                if let e = selectedSlot, f.edges.contains(e), e.source == n.id,
                                   let cls = Int(e.kind.dropFirst(5)) {
                                    Text("Change \(e.kind) · replay all later turns").font(.caption)
                                    HStack {
                                        TextField("Replacement word",text:$replacement)
                                        Button("Redirect") { submit(Action(mode:"Edit",text:replacement,node:n.id,slot:cls,target:e.target)) }
                                            .disabled(replacement.isEmpty)
                                        Button("Clear") { submit(Action(mode:"Edit",text:"",node:n.id,slot:cls,target:e.target)) }
                                    }
                                }
                            }
                            Text("Occurrence in this prompt only").foregroundStyle(.secondary)
                            Divider()
                        }
                        if !f.changes.isEmpty {
                            Text("Next-token change · replay").font(.headline)
                            Text(f.changes)
                            Text("Orange paths show dependencies. Invalidation evidence unavailable.").foregroundStyle(.secondary)
                        }
                        Text(stages[stage]).font(.headline)
                        Text(f.decisions.indices.contains(stage) ? f.decisions[stage] : "Not reported").monospacedDigit()
                        if let read = f.numeric, lane.selected != f.emitted {
                            Divider()
                            NumericDetail(read:read,frame:f.why)
                        }
                    }.frame(maxWidth:.infinity,alignment:.leading).textSelection(.enabled)
                }.id("\(lane.cursor)-\(lane.selected ?? -1)-\(stage)")
                .frame(minHeight:85,idealHeight:160,maxHeight:185)
            } else {
                Spacer()
                Text("Select a graph node after observing text.").foregroundStyle(.secondary)
                Spacer()
            }
        }.padding(12).frame(maxWidth:.infinity,maxHeight:.infinity)
        .onChange(of:lane.selected) { _,_ in selectedSlot = nil; value = "" }
    }
}

struct ResearchPanel: View {
    @ObservedObject var lane: Lane
    @Binding var tool: String
    let editable: Bool
    let submit: (Action) -> Void
    let names = ["Graph","Tokens","Execution","Memory","Performance"]
    var body: some View {
        VStack(spacing:0) {
            Picker("Inspector",selection:$tool) {
                ForEach(names,id:\.self) { Text($0) }
            }.labelsHidden().pickerStyle(.segmented).padding(12)
            if tool == "Graph" {
                Inspector(lane:lane,editable:editable,submit:submit)
            } else if let f = lane.frame {
                ScrollView {
                    VStack(alignment:.leading,spacing:15) {
                        switch tool {
                        case "Tokens":
                            Text(f.generatedID.map { "Generated ID  \($0)" } ?? f.step).font(.headline)
                            if f.predictions.isEmpty { Text("No prediction at this step") }
                            Bars(scores:f.predictions)
                            if let read = f.numeric { NumericDetail(read:read,frame:f.why) }
                        case "Execution":
                            ForEach(stages.indices,id:\.self) { i in
                                Text(stages[i]).font(.headline)
                                Text(f.decisions.indices.contains(i) ? f.decisions[i] : "Not reported").foregroundStyle(.secondary)
                            }
                        case "Memory":
                            memory(f)
                        default:
                            performance(f)
                        }
                    }.frame(maxWidth:.infinity,alignment:.leading).textSelection(.enabled).padding(18)
                }.frame(maxHeight:.infinity)
            } else {
                Spacer()
                Text("Waiting for a response").foregroundStyle(.secondary)
                Spacer()
            }
            if lane.frame != nil { TimelineBar(lane:lane) }
        }.frame(maxWidth:.infinity,maxHeight:.infinity)
            .background(Color(white:0.11),in:RoundedRectangle(cornerRadius:16)).padding(8)
    }

    func memory(_ f: Frame) -> some View {
        let links = f.edges.filter { $0.kind.hasPrefix("slot/") }
        let records = f.nodes.filter { $0.kind == "quantity" || $0.status.contains("committed") }
        return VStack(alignment:.leading,spacing:12) {
            Text("Visible slot relationships").font(.headline)
            if links.isEmpty { Text("No visible slots").foregroundStyle(.secondary) }
            ForEach(links,id:\.self) { e in
                let source = f.nodes.first { $0.id == e.source }?.label ?? "?"
                let target = f.nodes.first { $0.id == e.target }?.label ?? "?"
                Button("\(source)   →   \(target)     ·     \(e.kind)") { lane.selected = e.source; tool = "Graph" }
                    .buttonStyle(.link)
            }
            Text("Quantities and committed results").font(.headline)
            ForEach(records) { n in
                Button("#\(n.id)   \(n.kind)   \(n.label)") { lane.selected = n.id; tool = "Graph" }.buttonStyle(.link)
            }
            Text("Snapshot only. Future availability is unknown.").foregroundStyle(.secondary)
        }
    }

    func performance(_ f: Frame) -> some View {
        return VStack(alignment:.leading,spacing:15) {
            Text("Turn \(f.turn+1) · \(f.step)").font(.headline)
            LabeledContent("Round trip",value:String(format:"%.1f ms",f.ms))
            LabeledContent("Peak worker memory",value:"Unavailable")
            Text(lane.identity).font(.caption.monospaced())
            Text("Time includes the local request, inference and evidence decoding.").foregroundStyle(.secondary)
        }
    }
}
