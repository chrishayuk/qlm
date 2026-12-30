import SwiftUI

struct InspectorWorkspace:View {
    @ObservedObject var lab:Lab
    var body:some View {
        if let pair = lab.dual {
            PredictionPairView(lab:lab,pair:pair)
        } else {
            if lab.intervention == nil {
                HStack {
                    BaselinePicker(lab:lab)
                    if lab.baseline != nil {
                        Button("Compare current prompt") { lab.comparePrompt() }.disabled(lab.studyPrompt.isEmpty)
                    }
                }
            }
            LearningView(lab:lab)
        }
    }
}

struct PredictionPairView:View {
    @ObservedObject var lab:Lab
    let pair:RowComparison
    @State private var query = ""
    @State private var page = 0
    var body:some View {
        let prior = pair.first.prediction, current = pair.second.prediction
        let id = lab.focusOutcome ?? current.ranked[0]
        HStack {
            Text(pair.label).font(.title2.bold()).lineLimit(2)
            Spacer()
            if !lab.positionDetails.isEmpty { Button("Back to curves") { lab.page = .curves } }
            if lab.suite != nil { Button("Return to results") { lab.page = .evaluation } }
            Button("Close comparison") { lab.dual = nil }
        }
        if lab.positionDetails.count == 2 {
            let a = lab.positionDetails[0], b = lab.positionDetails[1]
            Text("\(a.unknown ? "Unknown bucket":"Known target")   ·   Loss \(a.bits,format:.number) → \(b.bits,format:.number) bits   ·   Top 1 credit \(a.credit.top1,format:.percent) → \(b.credit.top1,format:.percent)").font(.headline)
        }
        Text(pair.first.prefix).textSelection(.enabled).lineLimit(5).font(.title3)
        HStack {
            rowCard(pair.first,pair.firstModel,id)
            Image(systemName:"arrow.right").foregroundStyle(.secondary)
            rowCard(pair.second,pair.secondModel,id)
        }
        if pair.firstModel.url == pair.secondModel.url && pair.secondModel.info.capabilities.evidence_pair_version == 1 {
            Button("Match evidence for this outcome") { lab.align(pair,id:id) }
            if let result = lab.matchedUses, result.outcome == id { MatchedView(pair:result) }
        }
        Button("Test joint withdrawal on selected revision") { lab.dual = nil; lab.investigate(sample:false) }
        let ids = query.isEmpty ? current.ranked : current.forms.indices.filter {
            current.forms[$0].localizedCaseInsensitiveContains(query) || query == String($0)
        }
        HStack {
            Text("First distribution").font(.headline)
            TextField("Search all forms or IDs",text:$query).textFieldStyle(.roundedBorder).onChange(of:query) { _,_ in page = 0 }
            Button("Previous") { page -= 1 }.disabled(page == 0)
            Button("Next") { page += 1 }.disabled((page+1)*8 >= ids.count)
        }
        Grid(alignment:.leading,horizontalSpacing:22,verticalSpacing:7) {
            GridRow {
                Text("Outcome"); Text("Baseline"); Text("Selected"); Text("Direction")
            }.foregroundStyle(.secondary)
            ForEach(Array(ids.dropFirst(page*8).prefix(8)),id:\.self) { i in
                GridRow {
                    Button { lab.focusOutcome = i; lab.matchedUses = nil } label: {
                        Text("#\(i)   \(current.forms[i])").fontWeight(i == id ? .bold:.regular)
                    }.buttonStyle(.link)
                    Text(String(prior.mass[i])); Text(String(current.mass[i]))
                    let same = prior.mass[i] == current.mass[i]
                    Text(same ? "Equal" : (current.mass[i] > prior.mass[i] ? "Higher":"Lower"))
                }
            }
        }.monospacedDigit().textSelection(.enabled)
        Text("Select an outcome to see its probability on both checkpoints. The graph lists matches across all outcomes. A changed probability alone does not establish a change in knowledge.").foregroundStyle(.secondary)
    }
    func rowCard(_ item:Inspection,_ model:OpenModel,_ id:Int)->some View {
        let p = item.prediction
        return VStack(alignment:.leading,spacing:7) {
            Text(model.pin.name).font(.headline)
            Text("\(p.forms[id])   \(p.mass[id],format:.percent.precision(.fractionLength(4)))")
                .font(.title2.bold()).foregroundStyle(.teal).monospacedDigit()
            Text("First · \(p.forms[p.ranked[0]])")
            Text("\(p.evidence.admitted) admitted · \(p.evidence.excluded) excluded")
            Text("Row \(p.row_pin.prefix(16))").font(.caption.monospaced())
            Button("Inspect graph") {
                lab.selected = model.id; lab.studyPrompt = item.prefix
                lab.inspection = item; lab.note = pair.label; lab.page = .graph
            }
        }.frame(maxWidth:.infinity,alignment:.leading).padding(14)
            .background(.quaternary,in:RoundedRectangle(cornerRadius:12))
    }
}

struct MatchedView:View {
    let pair:EvidencePair
    func state(_ status:Bool?) -> String { status.map { $0 ? "admitted":"excluded" } ?? "absent" }
    var body:some View {
        Text("Selected   \(pair.left.selected ? "yes":"no") → \(pair.right.selected ? "yes":"no")").bold()
        if let uses = pair.matched_uses,!pair.truncated {
            Text("\(uses.count) returned uses · Historical identity · \(pair.historical_identity). Admission alone cannot establish cause.").font(.callout)
            ForEach(Array(uses.indices.prefix(12)),id:\.self) { i in
                let u = uses[i]
                Text("D\(u.definition) · \(u.scope) · \(state(u.left_admitted)) → \(state(u.right_admitted))\(u.same_prompt_occurrence ? " · same prompt occurrence":"")")
            }
        } else {
            Text("Matching unavailable. At least one row exceeds the 4,096-witness limit. Inspect its pages in Graph.").foregroundStyle(.orange)
        }
    }
}
