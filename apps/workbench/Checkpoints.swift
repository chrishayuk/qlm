import Foundation

// What a checkpoint directory says about itself. The Rust worker verifies the arrays on load.
struct CheckpointEntry: Identifiable, Hashable, Sendable {
    struct Stage: Hashable, Sendable { let name: String; let converged: Bool }
    let url: URL
    let name, checkpoint: String
    let modified: Date
    let engine, config, population: String?
    let stages: [Stage]
    let note: String?

    var id: URL { url }
    // The readout must say so itself. Another stage's success cannot stand in for it.
    var readout: Stage? { stages.first { $0.name.split(separator:".").contains("readout") } }
    var converged: Bool { readout?.converged == true && stages.allSatisfy(\.converged) }
    var fitLabel: String {
        let recorded = stages.map { $0.name + ($0.converged ? " converged" : " NOT CONVERGED") }
        return (recorded + (readout == nil ? ["readout convergence not recorded"] : [])).joined(separator:" · ")
    }

    init?(_ directory: URL, name: String) {
        let file = directory.appendingPathComponent("manifest.json")
        guard let data = try? Data(contentsOf:file),
              let object = try? JSONSerialization.jsonObject(with:data) as? [String:Any],
              let checkpoint = object["checkpoint_id"] as? String, object["vocab"] is [String:Any] else { return nil }
        let provenance = object["provenance"] as? [String:Any] ?? [:]
        let hashes = provenance["hashes"] as? [String:Any] ?? [:]
        url = directory
        self.name = name
        self.checkpoint = checkpoint
        modified = (try? FileManager.default.attributesOfItem(atPath:file.path)[.modificationDate] as? Date) ?? .distantPast
        engine = hashes["engine"] as? String
        config = hashes["config"] as? String
        population = hashes["population"] as? String
        stages = Self.stages(provenance)
        note = Self.note(directory)
    }

    // Written beside the checkpoint as NAME.note.txt. Shown as it is, never interpreted.
    static let noteBytes = 4096
    static func note(_ directory: URL) -> String? {
        let file = directory.deletingLastPathComponent().appendingPathComponent(directory.lastPathComponent + ".note.txt")
        guard let kind = try? file.resourceValues(forKeys:[.isRegularFileKey,.fileSizeKey]), kind.isRegularFile == true,
              let handle = try? FileHandle(forReadingFrom:file) else { return nil }
        defer { try? handle.close() }
        guard (kind.fileSize ?? 0) <= noteBytes, let data = try? handle.read(upToCount:noteBytes + 1), data.count <= noteBytes,
              let text = String(data:data,encoding:.utf8) else { return "The note beside this checkpoint is not plain text of up to \(noteBytes) bytes." }
        return text.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty ? nil : text
    }

    // A `converged` flag names its stage by its path. A text label counts only as a failure.
    static func stages(_ provenance: Any) -> [Stage] {
        var found = [Stage]()
        func visit(_ value: Any, _ path: String) {
            if let object = value as? [String:Any] {
                for key in object.keys.sorted() {
                    if key == "converged", let flag = object[key] as? Bool { found.append(Stage(name:path.isEmpty ? key : path,converged:flag)) }
                    else { visit(object[key]!,path.isEmpty ? key : path + "." + key) }
                }
            } else if let list = value as? [Any] {
                for item in list { visit(item,path) }
            } else if let text = value as? String,
                      text.lowercased().replacingOccurrences(of:"_",with:" ").contains("not converged") {
                found.append(Stage(name:path,converged:false))
            }
        }
        visit(provenance,"")
        return found.sorted { ($0.converged ? 1 : 0,$0.name) < ($1.converged ? 1 : 0,$1.name) }
    }
}

enum CheckpointFolder {
    static let depth = 3
    static let limit = 200

    // Newest manifest first. A directory with a manifest is a checkpoint and is not searched further.
    static func scan(_ root: URL) -> [CheckpointEntry] {
        var found = [CheckpointEntry]()
        func visit(_ directory: URL, _ name: String, _ level: Int) {
            guard found.count < limit else { return }
            if let entry = CheckpointEntry(directory,name:name.isEmpty ? directory.lastPathComponent : name) {
                found.append(entry)
                return
            }
            guard level < depth else { return }
            let keys: [URLResourceKey] = [.isDirectoryKey,.isSymbolicLinkKey]
            let children = (try? FileManager.default.contentsOfDirectory(at:directory,includingPropertiesForKeys:keys,
                                                                       options:.skipsHiddenFiles)) ?? []
            for child in children.sorted(by:{ $0.lastPathComponent < $1.lastPathComponent }) {
                guard let kind = try? child.resourceValues(forKeys:Set(keys)),
                      kind.isDirectory == true, kind.isSymbolicLink != true else { continue }
                visit(child,name.isEmpty ? child.lastPathComponent : name + "/" + child.lastPathComponent,level + 1)
            }
        }
        visit(root,"",0)
        return found.sorted { ($0.modified,$1.name) > ($1.modified,$0.name) }
    }
}
