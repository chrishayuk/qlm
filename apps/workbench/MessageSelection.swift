import SwiftUI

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
