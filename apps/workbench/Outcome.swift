import SwiftUI

// Two different things that can leave a reply empty, shown so they cannot be confused.

// The model chose END as its first word: a model output, with the engine's probability.
struct ModelEnded: View {
    let p: Double?
    var body: some View {
        HStack(spacing:6) {
            Image(systemName:"stop.circle")
            Text(Vocabulary.endLabel).font(.body.monospaced())
            Text("The model ended its reply before any word.")
            if let p { Text(p,format:.percent.precision(.fractionLength(2))).monospacedDigit() }
        }
        .font(.callout).foregroundStyle(.secondary)
        .padding(.horizontal,10).padding(.vertical,5)
        .background(.white.opacity(0.06),in:Capsule())
        .help("A model output: END was the word the engine chose. It is not an error.")
    }
}

// Workbench could not get a reply: the engine was unreachable, refused or failed. Not a model output.
struct AppError: View {
    let message: String
    var body: some View {
        HStack(alignment:.top,spacing:8) {
            Image(systemName:"exclamationmark.triangle.fill").foregroundStyle(.red)
            VStack(alignment:.leading,spacing:2) {
                Text("Workbench error · not a model output").font(.callout.bold())
                Text(message).font(.callout).textSelection(.enabled)
            }
            Spacer(minLength:0)
        }
        .padding(10).frame(maxWidth:740,alignment:.leading)
        .background(.red.opacity(0.12),in:RoundedRectangle(cornerRadius:10))
        .padding(.horizontal,26).padding(.bottom,6)
    }
}
