import SwiftUI

struct Bars: View {
    let scores: [Score]
    var body: some View {
        ForEach(0..<scores.count,id:\.self) { i in
            let s = scores[i]
            HStack(spacing:6) {
                Text(s.label).lineLimit(1).help(s.label)
                GeometryReader { box in
                    Capsule().fill(.secondary.opacity(0.12))
                    Capsule().fill(Color.teal)
                        .frame(width:box.size.width * CGFloat(Swift.min(Swift.max(s.p,0.0),1.0)))
                }.frame(minWidth:34).frame(height:6)
                Text(s.p < 0.0001 ? String(format:"%.3g%%",s.p*100) : String(format:"%.3f%%",s.p*100))
                    .monospacedDigit().help(String(s.p))
            }.font(.caption)
        }
    }
}

struct Answer: View {
    @ObservedObject var lane: Lane
    let index: Int
    let answer: String
    let fontSize: Double
    let open: (Int) -> Void

    var body: some View {
        Text(content).textSelection(.enabled).font(.system(size:fontSize)).lineSpacing(5).tint(.primary)
            .environment(\.openURL,OpenURLAction { url in
                if let i = Int(url.lastPathComponent), lane.frames.indices.contains(i),
                   lane.frames[i].turn == index { open(i) }
                return .handled
            })
    }

    var content: AttributedString {
        var text = AttributedString()
        var previous = ""
        for (i,f) in lane.frames.enumerated() where f.turn == index && f.emitted != nil {
            guard f.answer.hasPrefix(previous), answer.hasPrefix(f.answer) else { continue }
            let part = String(f.answer.dropFirst(previous.count))
            var run = AttributedString(part == "\n" ? (answer == "\n" ? "↵" : "") : part)
            run.link = URL(string:"qlm://step/\(i)")
            run.underlineStyle = nil
            if i == lane.cursor && lane.selected != nil { run.backgroundColor = .teal.opacity(0.24) }
            text += run
            previous = f.answer
        }
        text += AttributedString(String(answer.dropFirst(previous.count)).replacingOccurrences(of:"\n",with:" ↵"))
        return text
    }
}

struct Difference: View {
    @ObservedObject var left: Lane
    @ObservedObject var right: Lane
    var first: Int? {
        left.answers.keys.sorted().first { i in
            guard let other = right.answers[i] else { return false }
            return other != left.answers[i]
        }
    }
    var body: some View {
        HStack {
            if let i = first {
                let a = left.answers[i] ?? "", b = right.answers[i] ?? ""
                let offset = zip(a,b).prefix { $0.0 == $0.1 }.count
                Button("First output difference · turn \(i+1) · character \(offset+1)") {
                    for lane in [left,right] {
                        if let j = lane.frames.firstIndex(where: {
                            $0.turn == i && $0.emitted != nil && $0.answer.count > offset
                        }) ?? lane.frames.lastIndex(where: { $0.turn == i }) { lane.inspect(j) }
                    }
                }.buttonStyle(.link)
                Text("\(a.dropFirst(offset).prefix(14).debugDescription)  /  \(b.dropFirst(offset).prefix(14).debugDescription)")
            } else { Text("No decoded output difference so far").foregroundStyle(.secondary) }
        }.font(.callout).padding(6)
    }
}

struct NumericDetail: View {
    let read: Computation
    let frame: String
    var body: some View {
        VStack(alignment:.leading,spacing:6) {
            Text(read.expression).font(.title3.monospacedDigit().bold())
            Text(frame).foregroundStyle(.secondary)
            Text("Operands   " + read.inputs).font(.callout)
            Text("Numeric values · gate \(read.gate.formatted(.percent.precision(.fractionLength(2))))").font(.headline)
            Bars(scores:read.values)
            Text("Derivation weights · \(read.paths.count) of \(read.count)").font(.headline)
            Bars(scores:read.paths)
        }
    }
}

struct SideRow: View {
    let title: String
    let icon: String?
    let active: Bool
    let action: () -> Void
    @State private var hover = false
    init(_ title: String,_ icon: String?,_ active: Bool = false,action:@escaping () -> Void) {
        self.title = title
        self.icon = icon
        self.active = active
        self.action = action
    }
    var body: some View {
        Button(action:action) {
            HStack(spacing:12) {
                if let icon { Image(systemName:icon).font(.system(size:16)).frame(width:20) }
                Text(title).font(.system(size:14,weight: icon == nil ? .regular : .medium))
                    .lineLimit(1).truncationMode(.tail)
                Spacer(minLength:0)
            }.padding(.horizontal,11).frame(height:36).contentShape(Rectangle())
                .foregroundStyle(icon != nil || active ? Color.primary : Color(white:0.70))
                .background(.white.opacity(active ? 0.095 : hover ? 0.052 : 0),in:RoundedRectangle(cornerRadius:9))
        }.buttonStyle(.plain).onHover { hover = $0 }
    }
}

struct Transcript: View {
    @ObservedObject var lane: Lane
    let turns: [Action]
    let saved: [Int:String]
    let enabled, inspecting, showEvidence: Bool
    let fontSize: Double
    let fork: (ChatCommand) -> Void
    let canFork: Bool
    let open: (Int) -> Void
    @StateObject private var messageSelection = MessageSelection()
    @State private var editing: Int?
    @State private var replacement = ""
    @State private var following = true
    @State private var copied: Int?
    var body: some View {
        Group {
            if turns.isEmpty {
                VStack(spacing:16) {
                    Image(systemName:"circle.hexagongrid.fill").font(.system(size:36)).foregroundStyle(ice)
                    Text("What’s on your mind?").font(.system(size:26,weight:.medium))
                }.padding(20)
            } else {
                ScrollViewReader { proxy in
                    ScrollView {
                        VStack(alignment:.leading,spacing:34) {
                            ForEach(turns.indices,id:\.self) { i in
                                VStack(alignment:.leading,spacing:23) {
                                    SelectableMessage(text:turns[i].description,size:fontSize,spacing:4,group:messageSelection,order:2*i)
                                        .padding(.horizontal,17).padding(.vertical,12)
                                        .background(Color(white:0.215),in:RoundedRectangle(cornerRadius:21,style:.continuous))
                                        .padding(.leading,30).frame(maxWidth:.infinity,alignment:.trailing)
                                        .background(DragMargin(group:messageSelection,order:2*i))
                                        .contextMenu { actions(i) }
                                    if turns[i].stopped == true { Text("Stopped · partial reply").foregroundStyle(.secondary) }
                                    if let reply = lane.answers[i] ?? saved[i], !reply.isEmpty {
                                        response(reply,i)
                                    } else if turns[i].mode == "Observe" && lane.answers[i] != nil {
                                        Label("Context added",systemImage:"checkmark").foregroundStyle(.secondary)
                                    } else if turns[i].mode == "Edit", let j = lane.frames.lastIndex(where:{ $0.turn == i }) {
                                        Button("Inspect changes") { open(j) }.buttonStyle(.link)
                                    }
                                }
                            }
                            Color.clear.frame(height:1).id("tail")
                        }.padding(.vertical,22).frame(maxWidth:740).padding(.horizontal,26)
                            .frame(maxWidth:.infinity)
                    }
                    .modifier(TrackScroll(following:$following))
                    .overlay(alignment:.bottomTrailing) {
                        if !following {
                            Button { following = true; proxy.scrollTo("tail",anchor:.bottom) } label: {
                                Image(systemName:"arrow.down.circle.fill").font(.title)
                            }.buttonStyle(.plain).padding().help("Jump to latest")
                        }
                    }
                    .onChange(of:lane.answers) { _,_ in if following { proxy.scrollTo("tail",anchor:.bottom) } }
                    .onAppear { proxy.scrollTo("tail",anchor:.bottom) }
                }
            }
        }.frame(maxWidth:.infinity,maxHeight:.infinity)
        .sheet(isPresented:Binding(get:{ editing != nil },set:{ if !$0 { editing = nil } })) {
            VStack(alignment:.leading,spacing:16) {
                Text("Edit in new branch").font(.title2)
                Text("The original conversation keeps all later turns.")
                TextField("Prompt",text:$replacement,axis:.vertical).lineLimit(3...10)
                HStack {
                    Button("Cancel") { editing = nil }.keyboardShortcut(.cancelAction)
                    Spacer()
                    Button("Replay branch") {
                        if let i = editing { editing = nil; fork(.fork(i,replacement,false)) }
                    }.disabled(ComposerReturn.blocked(replacement,locked:!canFork)).keyboardShortcut(.defaultAction)
                }
            }.padding(24).frame(width:460)
        }
    }

    @ViewBuilder func actions(_ i: Int) -> some View {
        Button("Copy Prompt",systemImage:"doc.on.doc") { ConversationText.copy(turns[i].description) }
        if canFork {
            if turns[i].mode != "Edit" {
                Button("Edit in new branch…") { replacement = turns[i].text; editing = i }
                if turns[i].mode != "Observe" {
                    Button("Regenerate in new branch") { fork(.fork(i,nil,true)) }
                    Text("Greedy retries can repeat the same answer.")
                }
            }
            Button("Branch through this turn") { fork(.fork(i,nil,false)) }
        }
    }

    func response(_ reply: String,_ i: Int) -> some View {
        let step = lane.frames.lastIndex { $0.turn == i && $0.numeric != nil }
            ?? lane.frames.lastIndex { $0.turn == i && $0.emitted != nil && !$0.answer.hasSuffix("\n") }
            ?? lane.frames.lastIndex { $0.turn == i }
        return VStack(alignment:.leading,spacing:12) {
            if inspecting { Answer(lane:lane,index:i,answer:reply,fontSize:fontSize,open:open) }
            else {
                SelectableMessage(text:reply == "\n" ? "↵" : reply.trimmingCharacters(in:.newlines),size:fontSize,spacing:5,group:messageSelection,order:2*i+1)
                    .frame(maxWidth:.infinity,alignment:.leading)
                    .background(DragMargin(group:messageSelection,order:2*i+1))
            }
            HStack(spacing:14) {
                if showEvidence, let j = step {
                    if let id = lane.frames[j].generatedID, lane.frames[j].predictions.indices.contains(id) {
                        let first = lane.frames[j].predictions[id]
                        Text(first.p,format:.percent.precision(.fractionLength(2))).monospacedDigit()
                    }
                    let f = lane.frames[j]
                    Button { open(j) } label: {
                        HStack(spacing:6) {
                            Image(systemName:"command")
                            Text(f.numeric?.caption ?? "Inspect response").lineLimit(2)
                            Image(systemName:"chevron.right").font(.caption2)
                        }
                    }.help("Inspect this step")
                }
                if showEvidence && step == nil {
                    Text(lane.identity.isEmpty ? "Saved reply" : "Step outside timeline").font(.caption)
                }
                Button {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(reply,forType:.string)
                    copied = i
                } label: { Image(systemName:copied == i ? "checkmark" : "doc.on.doc") }.help("Copy answer")
                if canFork {
                    Menu { actions(i) } label: { Image(systemName:"ellipsis.circle") }
                        .menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize()
                }
            }.buttonStyle(.plain).font(.system(size:13)).foregroundStyle(.secondary)
        }
    }
}

struct ChatRow: View {
    let item: HistoryItem
    let active: Bool
    let select: () -> Void
    let change: (ChatCommand) -> Void
    let remove: () -> Void
    let inspect: () -> Void
    let exportChat: (() -> Void)?
    @State private var hover = false

    @ViewBuilder private var chatMenu: some View {
        Button("Rename…",systemImage:"pencil") { change(.rename("")) }
        if !item.chat.archived {
            Button(item.chat.pinned ? "Unpin" : "Pin",systemImage:item.chat.pinned ? "pin.slash" : "pin") { change(.pin) }
        }
        Divider()
        Button("Copy Conversation",systemImage:"doc.on.doc") {
            ConversationText.copy(ConversationText.render(item.chat.actions,model:item.chat.model,saved:item.chat.replies))
        }.disabled(item.chat.actions.isEmpty)
        Button("Open in Inspect",systemImage:"point.3.connected.trianglepath.dotted",action:inspect)
            .disabled(item.chat.actions.isEmpty)
        if item.chat.canReplayElsewhere {
            Menu("Replay on Another Model",systemImage:"arrow.triangle.2.circlepath") {
                Text("Creates a new chat")
                ForEach(chatModels.filter { $0 != item.chat.model },id:\.self) { model in
                    Button(model) { change(.replay(model)) }
                }
            }
        } else if !item.chat.actions.isEmpty {
            Text("Graph edits require the original model")
        }
        if let exportChat {
            Button("Export Chat…",systemImage:"square.and.arrow.up",action:exportChat)
                .disabled(item.chat.actions.isEmpty)
        }
        Divider()
        Button("Duplicate",systemImage:"doc.on.doc") { change(.duplicate) }
        Button(item.chat.archived ? "Restore" : "Archive",systemImage:"archivebox") { change(.archive) }
        Divider()
        Button(role:.destructive, action:remove) {
            Label("Delete Chat…",systemImage:"trash")
        }
    }

    var body: some View {
        HStack(spacing:0) {
            Button(action:select) {
                Text(item.title).font(.system(size:14)).lineLimit(1)
                    .frame(maxWidth:.infinity,minHeight:36,alignment:.leading)
                    .contentShape(Rectangle())
            }.buttonStyle(.plain).help(item.title)
            Menu { chatMenu } label: {
                Image(systemName:"ellipsis").frame(width:26,height:28).contentShape(Rectangle())
            }
            .menuIndicator(.hidden).menuStyle(.borderlessButton).fixedSize()
            .tint(Color.secondary).opacity(active || hover ? 1 : 0.45)
            .accessibilityLabel("Chat options").help("Chat options")
        }
        .padding(.leading,11).padding(.trailing,6)
        .foregroundStyle(active ? Color.primary : Color(white:0.70))
        .background(.white.opacity(active ? 0.095 : hover ? 0.052 : 0),in:RoundedRectangle(cornerRadius:9))
        .contentShape(Rectangle()).contextMenu { chatMenu }
        .onHover { hover = $0 }
    }
}

private struct TrackScroll: ViewModifier {
    @Binding var following: Bool
    @State private var userScrolling = false
    @ViewBuilder func body(content: Content) -> some View {
        if #available(macOS 15.0, *) {
            content.onScrollPhaseChange { _,phase,context in
                if phase == .interacting || phase == .decelerating { userScrolling = true }
                if phase == .idle && userScrolling {
                    following = context.geometry.visibleRect.maxY >= context.geometry.contentSize.height-32
                    userScrolling = false
                }
            }.onScrollGeometryChange(for:Bool.self) { g in
                g.visibleRect.maxY >= g.contentSize.height-32
            } action: { _,atEnd in
                if userScrolling { following = atEnd }
            }
        } else { content }
    }
}

// Share the plain-text format between the live transcript and saved chats.
enum ConversationText {
    static func render(_ turns: [Action], model: String, saved: [Int:String],
                       live: [Int:String] = [:], other: String? = nil,
                       secondary: [Int:String] = [:]) -> String {
        turns.enumerated().map { i, action in
            var blocks = ["You\n" + action.description]
            if let answer = live[i] ?? saved[i], !answer.isEmpty {
                blocks.append(model + "\n" + answer)
            }
            if let other, let answer = secondary[i], !answer.isEmpty {
                blocks.append(other + "\n" + answer)
            }
            return blocks.joined(separator:"\n\n")
        }.joined(separator:"\n\n")
    }

    @MainActor @discardableResult static func copy(_ text: String, to board: NSPasteboard = .general) -> Bool {
        guard !text.isEmpty else { return false }
        board.clearContents()
        return board.setString(text,forType:.string)
    }
}

struct SelectableMessage: NSViewRepresentable {
    let text: String
    let size: CGFloat
    let spacing: CGFloat
    let group: MessageSelection
    let order: Int

    @MainActor static func configure(_ view: NSTextView) {
        view.isEditable = false
        view.isSelectable = true
        view.isRichText = false
        view.drawsBackground = false
        view.textContainerInset = .zero
        view.textContainer?.lineFragmentPadding = 0
        view.isHorizontallyResizable = false
        view.isVerticallyResizable = false
        view.textContainer?.widthTracksTextView = true
        view.textContainer?.heightTracksTextView = false
        view.maxSize = NSSize(width:CGFloat.greatestFiniteMagnitude,height:CGFloat.greatestFiniteMagnitude)
        view.setContentCompressionResistancePriority(.defaultLow,for:.horizontal)
    }
    func makeNSView(context:Context) -> MessageTextView {
        let view = MessageTextView(frame:.zero)
        Self.configure(view)
        return view
    }
    @MainActor func display(_ view:NSTextView) {
        if view.string == text && view.font?.pointSize == size { return }
        let style = NSMutableParagraphStyle()
        style.lineSpacing = spacing
        let attributes: [NSAttributedString.Key:Any] = [
            .font:NSFont.systemFont(ofSize:size),.foregroundColor:NSColor.labelColor,.paragraphStyle:style
        ]
        view.textStorage?.setAttributedString(NSAttributedString(string:text,attributes:attributes))
    }
    func updateNSView(_ view:MessageTextView,context:Context) {
        view.order=order
        view.selectionGroup=group
        group.register(view)
        if view.string != text && view.selectedRange().length > 0 { group.clear() }
        display(view)
    }

    @MainActor func measure(_ width: CGFloat, view: NSTextView) -> CGSize {
        let limit = max(1,min(width,4096))
        let storage = NSTextStorage(attributedString:view.attributedString())
        let manager = NSLayoutManager()
        let box = NSTextContainer(size:NSSize(width:limit,height:CGFloat.greatestFiniteMagnitude))
        box.lineFragmentPadding = 0
        manager.addTextContainer(box)
        storage.addLayoutManager(manager)
        manager.ensureLayout(for:box)
        let bounds = manager.usedRect(for:box)
        return CGSize(width:min(limit,ceil(bounds.width)+1),height:max(ceil(size*1.3),ceil(bounds.height)+2))
    }
    func sizeThatFits(_ proposal:ProposedViewSize,nsView:MessageTextView,context:Context) -> CGSize? {
        measure(proposal.width ?? 740, view:nsView)
    }
}

struct TranscriptSelection: NSViewRepresentable {
    let text: String
    let size: CGFloat
    func makeNSView(context:Context) -> NSScrollView {
        let scroll = NSTextView.scrollableTextView()
        let view = scroll.documentView as! NSTextView
        SelectableMessage.configure(view)
        view.isVerticallyResizable = true
        view.autoresizingMask = [.width]
        view.textContainerInset = NSSize(width:12,height:12)
        view.string = text
        view.font = .systemFont(ofSize:size)
        view.textColor = .labelColor
        DispatchQueue.main.async { view.window?.makeFirstResponder(view) }
        return scroll
    }
    func updateNSView(_ scroll:NSScrollView,context:Context) {}
}


// One selection per transcript. Compare lanes never share a drag or clipboard.
@MainActor final class MessageSelection: ObservableObject {
    private let views = NSHashTable<MessageTextView>.weakObjects()
    func register(_ view: MessageTextView) { views.add(view) }
    var ordered: [MessageTextView] {
        views.allObjects.filter { $0.selectionGroup === self && $0.superview != nil }
            .sorted { $0.order < $1.order }
    }
    var selectedText: String {
        ordered.compactMap { view -> String? in
            let range = view.selectedRange()
            return range.length > 0 ? (view.string as NSString).substring(with:range) : nil
        }.joined(separator:"\n\n")
    }
    func select(from start: (Int,Int), to end: (Int,Int)) {
        let (low,high) = start < end ? (start,end) : (end,start)
        for view in ordered {
            let count = (view.string as NSString).length
            let first = view.order == low.0 ? min(low.1,count) : 0
            let last = view.order == high.0 ? min(high.1,count) : count
            let range = (low.0...high.0).contains(view.order)
                ? NSRange(location:first,length:max(0,last-first)) : NSRange(location:0,length:0)
            if view.selectedRange() != range { view.setSelectedRange(range) }
        }
    }
    func clear() { select(from:(-1,0),to:(-1,0)) }
}

final class MessageTextView: NSTextView {
    weak var selectionGroup: MessageSelection?
    var order = 0
    private var anchor: Int?
    private var point = NSPoint.zero
    private var ticker: Timer?
    private func finishDrag() {
        ticker?.invalidate()
        ticker=nil
        anchor=nil
    }
    override func viewWillMove(toWindow next:NSWindow?) {
        if next == nil { finishDrag() }
        super.viewWillMove(toWindow:next)
    }

    override var acceptsFirstResponder: Bool { true }

    func insertion(_ point: NSPoint) -> Int {
        if point.y < bounds.minY { return isFlipped ? 0 : (string as NSString).length }
        if point.y > bounds.maxY { return isFlipped ? (string as NSString).length : 0 }
        return min(characterIndexForInsertion(at:point),(string as NSString).length)
    }
    override func mouseDown(with event: NSEvent) {
        finishDrag()
        selectionGroup?.clear()
        guard event.clickCount == 1, let group=selectionGroup else {
            super.mouseDown(with:event)
            return
        }
        window?.makeFirstResponder(self)
        let position=insertion(convert(event.locationInWindow,from:nil))
        anchor=position
        group.select(from:(order,position),to:(order,position))
    }
    override func mouseDragged(with event: NSEvent) {
        guard anchor != nil, selectionGroup != nil else { super.mouseDragged(with:event); return }
        point=event.locationInWindow
        extendSelection()
        if ticker == nil {
            let tick = Timer(timeInterval:1.0/40,repeats:true) { [weak self] t in
                MainActor.assumeIsolated {
                    guard let self, self.window != nil, NSEvent.pressedMouseButtons & 1 != 0 else {
                        t.invalidate()
                        self?.finishDrag()
                        return
                    }
                    self.edgeStep()
                }
            }
            ticker=tick
            RunLoop.main.add(tick,forMode:.common)
        }
    }
    func edgeStep() {
        guard anchor != nil, let scroll=enclosingScrollView else { return }
        let clip=scroll.contentView
        let rect=clip.convert(clip.bounds,to:nil)
        let edge:CGFloat=min(36,rect.height/4)
        let top=point.y-(rect.maxY-edge)
        let bottom=(rect.minY+edge)-point.y
        guard max(top,bottom)>0 else { return }
        let delta=min(22,2+max(top,bottom)*0.5)*(top>0 ? -1 : 1)
        var next=clip.bounds
        next.origin.y += clip.isFlipped ? delta : -delta
        let origin=clip.constrainBoundsRect(next).origin
        guard origin != clip.bounds.origin else { return }
        clip.scroll(to:origin)
        scroll.reflectScrolledClipView(clip)
        extendSelection()
    }
    private func extendSelection() {
        guard let anchor, let group=selectionGroup else { return }

        // Vertical proximity handles the whitespace between left and right aligned bubbles.
        let target=group.ordered.min { a,b in
            func distance(_ view:MessageTextView)->CGFloat {
                let rect=view.convert(view.bounds,to:nil)
                return max(0,rect.minY-point.y,point.y-rect.maxY)
            }
            return distance(a)<distance(b)
        } ?? self
        let position=target.insertion(target.convert(point,from:nil))
        group.select(from:(order,anchor),to:(target.order,position))
    }
    override func mouseUp(with event:NSEvent) {
        if anchor == nil { super.mouseUp(with:event) }
        if anchor != nil { point=event.locationInWindow; extendSelection() }
        finishDrag()
    }
    override func selectAll(_ sender:Any?) {
        guard let group=selectionGroup else { super.selectAll(sender); return }
        group.select(from:(-1,0),to:(Int.max,0))
    }
    override func copy(_ sender:Any?) {
        if let text=selectionGroup?.selectedText, !text.isEmpty { ConversationText.copy(text) }
        else { super.copy(sender) }
    }
    override func performKeyEquivalent(with event:NSEvent) -> Bool {
        if window?.firstResponder === self, event.modifierFlags.intersection([.command,.shift,.option,.control]) == .command {
            switch event.charactersIgnoringModifiers {
            case "c": copy(nil); return true
            case "a": selectAll(nil); return true
            default: break
            }
        }
        return super.performKeyEquivalent(with:event)
    }
}


struct DragMargin: NSViewRepresentable {
    let group: MessageSelection
    let order: Int
    final class Margin: NSView {
        weak var group: MessageSelection?
        var order=0
        weak var start: MessageTextView?
        override func resetCursorRects() { addCursorRect(bounds,cursor:.iBeam) }
        override func mouseDown(with event:NSEvent) {
            start=group?.ordered.first { $0.order == order }
            start?.mouseDown(with:event)
        }
        override func mouseDragged(with event:NSEvent) { start?.mouseDragged(with:event) }
        override func mouseUp(with event:NSEvent) { start?.mouseUp(with:event); start=nil }
    }
    func makeNSView(context:Context) -> Margin { Margin(frame:.zero) }
    func updateNSView(_ view:Margin,context:Context) { view.group=group; view.order=order }
}
