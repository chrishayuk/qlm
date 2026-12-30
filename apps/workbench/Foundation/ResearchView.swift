import SwiftUI
import Charts

private func number(_ x:Double)->String { x.formatted(.number.precision(.fractionLength(4))) }
private func percent(_ x:Double)->String { x.formatted(.percent.precision(.fractionLength(2))) }

struct LearningView:View {
    @ObservedObject var lab:Lab
    @State private var search = ""
    @State private var stage = -1
    var body:some View {
        HStack {
            Button("Investigate case 133") { stage = -1; search = ""; lab.investigate(sample:true) }.buttonStyle(.borderedProminent)
            Button("Test current prompt") { stage = -1; search = ""; lab.investigate(sample:false) }
                .disabled(lab.current == nil || lab.studyPrompt.isEmpty)
            if lab.intervention != nil {
                Button("Export evidence…") { lab.exportTrial() }.disabled(lab.temporary)
            }
        }
        Text("Withdraw the joint rule and its dependent extension together, then restore both on a disposable copy. Individual witness removal is unavailable.")
            .font(.callout).foregroundStyle(.secondary)
        if let trial = lab.intervention, trial.before.pin == lab.selected {
            let row = trial.before
            let target = row.ranked[0]
            HStack {
                VStack(alignment:.leading) {
                    Text(trial.isCase ? "Case 133   /   …she felt proud" : String(trial.prefix.suffix(65))).font(.title2.bold())
                    Text("Leader “\(row.forms[target])” · \(row.mass.count) outcomes · \(row.evidence.total) witnesses")
                }
                Spacer()
                Label("Exact restoration",systemImage:"checkmark.seal.fill").foregroundStyle(.teal).bold()
            }
            if trial.isCase {
                Text("“of” stays first at every stage. The loss comes from lower confidence. This example was selected after scoring.")
            }
            HStack(spacing:12) {
                value("Original",row.mass[target],.primary)
                value("Withdrawn",trial.off.mass[target],.orange)
                value("Restored",trial.restored.mass[target],.teal)
            }
            HStack {
                Text("Computation").font(.title3.bold())
                Spacer()
                Button("All witnesses") { stage = 0 }
            }
            let selected = stage < 0 ? row.evidence.stages.last?.definition ?? 0 : stage
            HStack(spacing:10) {
                ForEach(row.evidence.stages,id:\.definition) { s in
                    Button { stage = s.definition } label: {
                        VStack(alignment:.leading,spacing:5) {
                            Text("D\(s.definition)  ·  Q\(s.qualification) \(s.active ? "" : "inactive")").font(.caption)
                            Text("\(row.forms[s.top])   \(percent(s.probability))").font(.headline)
                            Text("\(s.admitted) admitted   \(s.excluded) excluded").font(.callout)
                        }.frame(maxWidth:.infinity,alignment:.leading).padding(12)
                            .background(Color.teal.opacity(selected == s.definition ? 0.18:0.045),in:RoundedRectangle(cornerRadius:10))
                    }.buttonStyle(.plain)
                }
            }
            let matches = row.evidence.items.filter { (selected == 0 || $0.definition == selected) &&
                (search.isEmpty || row.forms[$0.outcome].localizedCaseInsensitiveContains(search) ||
                 ($0.target.story.map(String.init) == search && $0.scope == "historical")) }
            HStack {
                Text("Sources · \(matches.count)").font(.title3.bold())
                Spacer()
                TextField("Outcome or story number",text:$search).textFieldStyle(.roundedBorder).frame(width:230)
            }
            ForEach(Array(matches.prefix(12)),id:\.index) { item in
                HStack {
                    VStack(alignment:.leading,spacing:5) {
                        Text("\(item.target.label(item.scope))  →  \(row.forms[item.outcome]) · \(item.admitted ? "Admitted":"Excluded")").font(.headline)
                        Text(item.uses.map { "Prompt \($0.prompt_slot) → slot \($0.source.slot)" }.joined(separator:"    ")).font(.callout)
                    }
                    Spacer()
                    Button("Open in Graph") { lab.openEvidence(item) }
                }.padding(10).background(.quaternary,in:RoundedRectangle(cornerRadius:10))
            }
            if matches.count > 12 { Text("First 12 matches. Narrow by outcome or source story.") }
            DisclosureGroup("All outcome probabilities and exact context") {
                Text(trial.prefix).textSelection(.enabled)
                Distribution(trial:trial)
            }
        } else {
            ContentUnavailableView("Trace a prediction",systemImage:"point.3.connected.trianglepath.dotted",
                description:Text("Use a generated word from Playground or explore why the model lost confidence in “of” on TinyStories. Case 133 requires checkpoint c285c171 and validation stories 100–199."))
            Text("Current prompt").font(.headline)
            Text(lab.studyPrompt).textSelection(.enabled)
        }
    }
    func value(_ name:String,_ value:Double,_ tint:Color) -> some View {
        VStack(alignment:.leading,spacing:4) {
            Text(name).foregroundStyle(.secondary)
            Text(percent(value)).font(.title.bold()).monospacedDigit().foregroundStyle(tint)
        }.frame(maxWidth:.infinity,alignment:.leading).padding(12).background(.quaternary,in:RoundedRectangle(cornerRadius:12))
    }
}

struct Distribution:View {
    let trial:Intervention
    @State private var query = ""
    var body:some View {
        TextField("Filter forms",text:$query).textFieldStyle(.roundedBorder)
        ScrollView {
            LazyVStack {
                ForEach(trial.before.forms.indices.filter { query.isEmpty || trial.before.forms[$0].contains(query) },id:\.self) { i in
                    HStack {
                        Text("#\(i)   \(trial.before.forms[i])")
                        Spacer()
                        Text([trial.before,trial.off,trial.restored].map { String($0.mass[i]) }.joined(separator:"   "))
                    }.font(.caption.monospaced()).textSelection(.enabled)
                }
            }
        }.frame(height:260)
    }
}

struct CurvesView:View {
    @ObservedObject var lab:Lab
    @State private var metric = "Bits"

    func y(_ point:Measurement) -> Double {
        switch metric {
        case "PPL":return point.score.perplexity
        case "Top 1":return point.score.top1
        case "Top 5":return point.score.top5
        case "Top 10":return point.score.top10
        case "Inspected":return Double(point.score.inspected)
        case "Seconds":return Double(point.elapsed)/1e9
        case "Tokens":return Double(point.model.info.tokens)
        default:return point.score.bits
        }
    }
    var body:some View {
        HStack {
            Button("Compare three checkpoints") { lab.runPanel(all:true) }.buttonStyle(.borderedProminent)
            Text("TinyStories validation 100–199 · frozen vocabulary").foregroundStyle(.secondary)
        }
        if lab.measurements.count == 3,lab.pairs.indices.contains(lab.curvePair) {
            let series = lab.measurements
            let contrast = lab.pairs[lab.curvePair]
            Picker("Metric",selection:$metric) {
                ForEach(["Bits","PPL","Top 1","Top 5","Top 10","Inspected","Seconds","Tokens"],id:\.self) { Text($0) }
            }.pickerStyle(.segmented).labelsHidden()
            Chart(series,id:\.score.pin) { item in
                LineMark(x:.value("Stories",String(item.model.info.stories)),y:.value(metric,y(item)))
                    .foregroundStyle(.teal).lineStyle(StrokeStyle(lineWidth:3))
                PointMark(x:.value("Stories",String(item.model.info.stories)),y:.value(metric,y(item)))
                    .foregroundStyle(.teal).symbolSize(60)
                    .annotation(position:.top) { Text(y(item),format:.number.precision(.fractionLength(0...4))).font(.caption.bold()) }
            }.chartXScale(range:.plotDimension(padding:64)).chartYScale(range:.plotDimension(endPadding:26)).frame(height:158)
            Grid(alignment:.leading,horizontalSpacing:16,verticalSpacing:8) {
                GridRow { Text("Stories");Text("Bits");Text("PPL");Text("Top 1");Text("Top 5");Text("Inspected");Text("Time");Text("Files") }
                ForEach(series,id:\.score.pin) { p in
                    GridRow {
                        Text("\(p.model.info.stories)"); Text(number(p.score.bits)); Text(number(p.score.perplexity))
                        Text(percent(p.score.top1)); Text(percent(p.score.top5)); Text("\(p.score.inspected)")
                        Text("\(number(Double(p.elapsed)/1e9)) s")
                        Text(p.fileBytes.map { ByteCountFormatter.string(fromByteCount:Int64($0),countStyle:.file) } ?? "—")
                    }
                }
            }.monospacedDigit().font(.callout)
            Text("\(series[0].score.targets) paired targets · \(series[0].score.unknown) unknown · bucketed loss · time measures one evaluation · whole repository including packs").font(.callout).foregroundStyle(.secondary)
            DisclosureGroup("Acquisition work and revisions") {
                ForEach(series,id:\.score.pin) { m in
                    Text("\(m.model.pin.name) · \(m.model.info.tokens) tokens").bold()
                    ForEach(m.model.info.learner.policy.rules.indices,id:\.self) { i in
                        let r = m.model.info.learner.policy.rules[i]
                        Text("Rule \(i+1) · \(r.candidates) candidates · \(r.scans) scans · \(r.active ? "active":"inactive")")
                    }
                }
                if let curve = lab.efficiency {
                    ForEach(curve.pairs,id:\.right) { p in
                        Text("\(p.left.prefix(8)) → \(p.right.prefix(8))  ·  \(number(p.net_bits_saved_per_added_story)) net held bits saved per added story").bold()
                        Text("Full top-1 hits   \(p.full_top1_credit_retained) retained   ·   \(p.full_top1_credit_gained) gained   ·   \(p.full_top1_credit_lost) lost")
                    }
                }
                Text("Separate fits. Reuse and training durations are unavailable. A larger loss alone does not establish forgetting.")
            }
            Divider()
            HStack {
                Text("Target changes").font(.title3.bold())
                Picker("Compare",selection:$lab.curvePair) {
                    Text("100 → 1k").tag(0);Text("1k → 10k").tag(1);Text("100 → 10k").tag(2)
                }.labelsHidden().frame(width:160)
                Spacer()
                Button("Case 133") { lab.investigate(sample:true) }
            }
            Text("\(contrast.improved) improved   ·   \(contrast.degraded) degraded   ·   \(contrast.unchanged) unchanged").font(.headline)
            ChangesView(lab:lab,comparison:contrast).id(lab.curvePair).onChange(of:lab.curvePair) { _,_ in lab.curvePage = 0 }
        } else {
            ForEach(Panel.pins,id:\.self) { pin in
                let model = lab.models.first { $0.id == pin }
                Label(model?.pin.name ?? "Open \(pin.prefix(8)) in Models",systemImage:model == nil ? "circle":"checkmark.circle.fill")
            }
            Text("Runs three fresh evaluations and all three pairs. Runtime checks each target, the score protocol, population and ordered vocabulary before showing a curve.")
        }
    }
}

struct ChangesView:View {
    @ObservedObject var lab:Lab
    let comparison:Comparison
    var page:Int { lab.curvePage }
    var filter:String { lab.curveSearch }
    var reversed:Bool { lab.curveGains }
    var body:some View {
        if lab.measurements.contains(where:{ $0.model.info.capabilities.position_version != 1 }) {
            Text("The worker does not expose target contexts. Case 133 has a separate verified prefix.").font(.caption)
        }
        let changes = comparison.positions.filter { filter.isEmpty || String($0.story+100) == filter }
            .sorted { reversed ? $0.delta < $1.delta : $0.delta > $1.delta }
        HStack {
            TextField("Story 100–199",text:$lab.curveSearch).frame(width:140).onChange(of:filter) { _,_ in lab.curvePage = 0 }
            Toggle("Improvements first",isOn:$lab.curveGains).onChange(of:reversed) { _,_ in lab.curvePage = 0 }
            Spacer()
            Button("Previous") { lab.curvePage -= 1 }.disabled(page == 0)
            Button("Next") { lab.curvePage += 1 }.disabled((page+1)*10 >= changes.count)
        }
        Grid(alignment:.leading,horizontalSpacing:12,verticalSpacing:6) {
            GridRow { Text("Story");Text("Line");Text("Position");Text("ID");Text("Before");Text("After");Text("Δ bits");Text("Top 1 credit");Text("") }
            ForEach(Array(changes.indices.dropFirst(page*10).prefix(10)),id:\.self) { i in
                let c = changes[i]
                GridRow {
                    Text("\(100+c.story)");Text("\(c.line)");Text("\(c.slot)");Text("\(c.outcome)")
                    Text(number(c.before[0])); Text(number(c.after[0]));Text(number(c.delta)).foregroundStyle(c.delta > 0 ? Color.orange:Color.teal)
                    Text("\(percent(c.before[1])) → \(percent(c.after[1]))")
                    Button("Inspect") { lab.inspectChange(c,comparison:comparison) }
                        .disabled(lab.measurements.contains { $0.model.info.capabilities.position_version != 1 })
                }
            }
        }.monospacedDigit().font(.callout)
    }
}
