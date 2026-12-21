// QLM's seven-node mark as a vector drawing at each native icon size.
import AppKit

func rgb(_ hex: Int) -> NSColor {
    NSColor(srgbRed:Double(hex >> 16)/255,green:Double((hex >> 8) & 255)/255,blue:Double(hex & 255)/255,alpha:1)
}

func render(_ size: Int,url:URL) throws {
    let bitmap = NSBitmapImageRep(bitmapDataPlanes:nil,pixelsWide:size,pixelsHigh:size,bitsPerSample:8,
                                  samplesPerPixel:4,hasAlpha:true,isPlanar:false,colorSpaceName:.deviceRGB,
                                  bytesPerRow:0,bitsPerPixel:0)!
    NSGraphicsContext.saveGraphicsState()
    let context = NSGraphicsContext(bitmapImageRep:bitmap)!
    NSGraphicsContext.current = context
    let scale = CGFloat(size)/1024
    context.cgContext.scaleBy(x:scale,y:scale)
    let tile = NSBezierPath(roundedRect:NSRect(x:100,y:100,width:824,height:824),xRadius:188,yRadius:188)
    NSGraphicsContext.saveGraphicsState()
    let shadow = NSShadow()
    shadow.shadowColor = NSColor.black.withAlphaComponent(0.34)
    shadow.shadowOffset = CGSize(width:0,height:-14*scale)
    shadow.shadowBlurRadius = 25*scale
    shadow.set()
    rgb(0x0D171D).setFill()
    tile.fill()
    NSGraphicsContext.restoreGraphicsState()
    NSGradient(colors:[rgb(0x324751),rgb(0x13242C),rgb(0x08121B)])!.draw(in:tile,angle:-65)
    NSColor.white.withAlphaComponent(0.14).setStroke()
    tile.lineWidth = 5
    tile.stroke()
    for index in 0...6 {
        let angle = CGFloat(index) * .pi/3
        let distance: CGFloat = index == 6 ? 0 : 203
        let x = 512 + cos(angle)*distance, y = 512 + sin(angle)*distance
        let radius: CGFloat = size < 64 ? 81 : 89
        let disk = NSBezierPath(ovalIn:NSRect(x:x-radius,y:y-radius,width:radius*2,height:radius*2))
        let colors = index == 6 ? [rgb(0xD0FFF7),rgb(0x75EADB)] : [rgb(0x83F4DA),rgb(0x30BDC9)]
        NSGradient(colors:colors)!.draw(in:disk,angle:-70)
    }
    NSGraphicsContext.restoreGraphicsState()
    try bitmap.representation(using:.png,properties:[:])!.write(to:url)
}
let dir = URL(fileURLWithPath:CommandLine.arguments[1])
try FileManager.default.createDirectory(at:dir,withIntermediateDirectories:true)
for size in [16,32,128,256,512] {
    for density in [1,2] {
        let suffix = density == 2 ? "@2x" : ""
        try render(size*density,url:dir.appendingPathComponent("icon_\(size)x\(size)\(suffix).png"))
    }
}
