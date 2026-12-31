import SwiftUI
import Charts

private enum Appearance: String, CaseIterable {
    case system = "System", light = "Light", dark = "Dark"

    var scheme: ColorScheme? {
        switch self {
        case .system: nil
        case .light: .light
        case .dark: .dark
        }
    }
}

@main struct FoundationApp: App {
    @AppStorage("workbench.appearance") private var appearance = Appearance.system

    var body: some Scene {
        Window("QLM Workbench", id: "home") {
            Home().preferredColorScheme(appearance.scheme)
        }.defaultSize(width:1180,height:780)

        Settings {
            Form {
                Picker("Appearance", selection: $appearance) {
                    ForEach(Appearance.allCases, id: \.self) { option in
                        Text(option.rawValue).tag(option)
                    }
                }.pickerStyle(.segmented)
                Text("System follows the appearance set in macOS.")
                    .font(.callout).foregroundStyle(.secondary)
            }
            .padding(24)
            .frame(width: 430)
            .preferredColorScheme(appearance.scheme)
        }
    }
}

struct Home:View {
    @StateObject private var lab = Lab()
    var body:some View {
        NavigationSplitView {
            WorkbenchSidebar(lab:lab)
        } detail: {
            VStack(spacing:0) {
                if lab.page == .chat { ChatView(lab:lab) }
                else {
                    ScrollView {
                        VStack(alignment:.leading,spacing:18) {
                            HStack {
                                Text(lab.page.rawValue).font(.largeTitle.bold())
                                Spacer()
                                if lab.current != nil && lab.page != .tokenization {
                                    Picker("Model",selection:$lab.selected) {
                                        ForEach(lab.models) { Text($0.pin.name).tag($0.id) }
                                    }.frame(maxWidth:350)
                                }
                            }
                            switch lab.page {
                            case .models: models
                            case .training: training
                            case .tokenization: TokenizationView(lab:lab)
                            case .curves: CurvesView(lab:lab)
                            case .learning: InspectorWorkspace(lab:lab)
                            case .evaluation: evaluation
                            case .play,.graph,.notebook: inspector
                            case .history: history
                            case .chat: EmptyView()
                            }
                        }.padding(28).frame(maxWidth:1000,alignment:.leading).disabled(lab.busy)
                    }
                }
                if lab.busy || !lab.problem.isEmpty || !lab.status.isEmpty {
                    Divider()
                    HStack {
                        if lab.busy { ProgressView().controlSize(.small) }
                        Text(lab.status)
                        Text(lab.problem).foregroundStyle(.red).lineLimit(4).textSelection(.enabled)
                        Spacer()
                        if lab.busy && lab.page != .chat { Button("Stop") { lab.job?.cancel() } }
                    }.padding(12).background(.bar)
                }
            }
        }.frame(minWidth:980,minHeight:660).task { lab.start() }
    }
    @ViewBuilder var models:some View {
        HStack {
            Button("Open model…") {
                if let url = lab.choose("Open model") {
                    lab.perform("Checking revision…") {
                        try lab.remember(await lab.cli.open(url))
                        return "Opened verified checkpoint"
                    }
                }
            }
            Button("Train a model") { lab.page = .training }
        }
        ForEach(lab.models) { model in
            GroupBox {
                VStack(alignment:.leading,spacing:8) {
                    HStack {
                        Label(model.pin.name,systemImage:"cube").font(.headline)
                        Spacer()
                        Button("Use in Chat") { lab.selected = model.id; lab.page = .chat }
                        Button("Inspect") { lab.selected = model.id; lab.page = .play }
                    }
                    Text("\(model.info.engine) · \(model.info.tokens) tokens · \(model.info.enabled ? "Enabled":"Withdrawn")")
                    Text(model.id).font(.caption.monospaced()).textSelection(.enabled)
                }.padding(10)
            }
        }
    }
    @ViewBuilder var training:some View {
        Text("Learn from local text").font(.title2.bold())
        Text("One UTF-8 story per line. Each new model is saved locally and reopened at its published revision.")
        HStack {
            Button("Train synthetic lesson · 100 stories") { lab.train(nil) }.buttonStyle(.borderedProminent)
            Button("Choose training file…") { if let source = lab.choose("Train") { lab.train(source) } }
        }
        Text("Up to 10,000 stories and 3,000,000 tokens.").foregroundStyle(.secondary)
        if let current = lab.current {
            Divider()
            Text(current.pin.name).font(.headline)
            Text("\(current.info.tokens) tokens · \(current.info.version)")
            if current.url.deletingLastPathComponent().standardizedFileURL.path == lab.cli.root.standardizedFileURL.path {
                Button("Append 20 synthetic stories as a new revision") { lab.train(nil,append:true) }
            } else { Text("Append is limited to models trained locally in this app.").foregroundStyle(.secondary) }
            Button("Evaluate checkpoint") { lab.page = .evaluation }
        }
    }
    @ViewBuilder var inspector:some View {
        TextField("Exact prompt",text:$lab.studyPrompt,axis:.vertical).lineLimit(2...5).textFieldStyle(.roundedBorder).font(.title3)
        HStack {
            Button("Predict next word") { lab.inspect() }.disabled(lab.current == nil).buttonStyle(.borderedProminent)
            if lab.suite != nil { Button("Return to results") { lab.page = .evaluation } }
            Button("Return to Chat") { lab.page = .chat }
        }
        if let item = lab.inspection, let current = lab.current, item.prediction.pin == current.id {
            let p = item.prediction
            if let i = item.index, let turn = try? item.receipt?.read(), turn.prediction.steps.indices.contains(i) {
                let step = turn.prediction.steps[i]
                Label("Word \(i+1) · \(step.form) · \(step.probability,format:.percent.precision(.fractionLength(4)))",systemImage:"bubble.left.fill").font(.headline)
            }
            Text("Row \(p.row_pin)").font(.caption.monospaced()).textSelection(.enabled)
            HStack {
                Button("Graph") { lab.page = .graph }
                Button("Learning Inspector") { lab.page = .learning }
                Button("Experiment") { lab.page = .notebook }
                Button("Save observation") { lab.save(item) }.disabled(lab.temporary)
            }
            if lab.page == .notebook { TextField("Experiment notes",text:$lab.note,axis:.vertical).textFieldStyle(.roundedBorder) }
            if lab.page == .play {
                Text("Ranked predictions").font(.title2.bold())
                ForEach(Array(p.ranked.prefix(16)),id:\.self) { id in
                    HStack {
                        Text(p.forms[id]).bold().frame(width:135,alignment:.leading)
                        Text("#\(id)").foregroundStyle(.secondary).frame(width:55)
                        ProgressView(value:p.mass[id]).tint(.teal)
                        Text(p.mass[id],format:.percent.precision(.fractionLength(4))).monospacedDigit().frame(width:110,alignment:.trailing)
                    }
                }
            } else {
                let page = p.evidence
                Text("Computational evidence").font(.title2.bold())
                Text("\(page.inspected) inspected · \(page.matched) matched · \(page.admitted) admitted · \(page.excluded) excluded · offset \(page.offset)").foregroundStyle(.secondary)
                ForEach(page.items.indices,id:\.self) { i in
                    let witness = page.items[i]
                    GroupBox {
                        VStack(alignment:.leading,spacing:6) {
                            Text("Definition \(witness.definition) · \(witness.scope) · \(p.forms[witness.outcome])").font(.headline)
                            Text(witness.admitted ? "Admitted by allocation" : "Excluded by allocation").font(.caption)
                            ForEach(witness.uses.indices,id:\.self) { j in
                                let use = witness.uses[j]
                                Text("Prompt slot \(use.prompt_slot) · \(use.source.label(witness.scope)) → \(witness.target.label(witness.scope)) · lag \(use.lag) · direction \(use.direction)")
                            }
                        }.frame(maxWidth:.infinity,alignment:.leading).padding(6)
                    }
                }
                HStack {
                    Button("First page") { lab.inspect(offset:0,next:true) }.disabled(page.offset == 0)
                    Button("Next page") { lab.inspect(offset:page.offset+page.items.count,next:true) }
                        .disabled(page.items.isEmpty || page.offset+page.items.count >= page.total)
                }
            }
            DisclosureGroup("Public response") { Text(String(decoding:item.raw,as:UTF8.self)).font(.caption.monospaced()).textSelection(.enabled) }
        }
    }
    @ViewBuilder var evaluation:some View {
        if let report = lab.suite {
            ResultView(lab:lab,report:report).id(report.report_sha256)
        } else {
        Text("Next word by target and story").font(.title2.bold())
        HStack {
            Button("Run lesson checks") { lab.score(nil) }
            Button("Evaluate text…") { if let url = lab.choose("Evaluate") { lab.score(url) } }
            Button("TinyStories · 100") { lab.runPanel(all:false) }
            Button("Benchmark catalogue") { lab.catalogue() }.buttonStyle(.borderedProminent)
        }.disabled(lab.current == nil)
        Text("The five example stories overlap the synthetic lesson. Use independent data to assess generalisation.").foregroundStyle(.secondary)
        if !lab.panels.isEmpty {
            DisclosureGroup("Recent scorecards · \(lab.panels.count)") {
            Grid(alignment:.leading,horizontalSpacing:15,verticalSpacing:9) {
                GridRow { Text("Revision"); Text("Panel"); Text("Targets"); Text("Bits"); Text("PPL"); Text("Top 1"); Text("Top 5"); Text("Top 10") }
                ForEach(lab.panels.indices,id:\.self) { i in
                    let panel = lab.panels[i]
                    GridRow {
                        Text(panel.pin.prefix(8)); Text(panel.population_sha256.prefix(8)); Text("\(panel.targets)")
                        Text(panel.bits,format:.number.precision(.fractionLength(4))); Text(panel.perplexity,format:.number.precision(.fractionLength(3)))
                        Text(panel.top1,format:.percent.precision(.fractionLength(2))); Text(panel.top5,format:.percent.precision(.fractionLength(2))); Text(panel.top10,format:.percent.precision(.fractionLength(2)))
                    }
                }
            }.monospacedDigit()
            Text("Individual Runtime reports. Compare only with matched vocabulary, protocol and population.").font(.callout)
            }
        }
        if !lab.definitions.isEmpty { CatalogueView(lab:lab) }
        }
    }
    @ViewBuilder var history:some View {
        if !lab.suiteFiles.isEmpty {
            Text("Benchmark runs").font(.title2.bold())
            ForEach(lab.suiteFiles,id:\.self) { file in
                HStack {
                    Text(file.modified.formatted())
                    Text(String(file.deletingPathExtension().lastPathComponent.dropLast(37))).font(.callout.monospaced())
                    Spacer()
                    Button("Verify run") { lab.replaySuite(file) }
                }
            }
        }
        Text("Saved experiments").font(.title2.bold())
        if lab.saved.isEmpty { Text("Choose a generated word or run a prediction in Playground, then save the observation.") }
        ForEach(lab.saved,id:\.self) { file in
            HStack {
                Text(file.modified.formatted())
                Text(file.lastPathComponent.prefix(8)).monospaced()
                Spacer()
                Button("Replay and inspect") { lab.replay(file) }
            }
        }
    }
}
