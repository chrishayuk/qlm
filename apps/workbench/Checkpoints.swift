import Foundation

// What a checkpoint directory says about itself. The Rust worker verifies the arrays on load.
struct CheckpointEntry: Identifiable, Hashable, Sendable {
    enum Fit: Hashable, Sendable { case converged, notConverged(String), unrecorded }
    let url: URL
    let name, checkpoint: String
    let modified: Date
    let engine, config, population: String?
    let fit: Fit

    var id: URL { url }
    var fitLabel: String {
        switch fit {
        case .converged: return "converged"
        case .notConverged(let source): return "NOT CONVERGED (\(source))"
        case .unrecorded: return "convergence not recorded"
        }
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
        fit = Self.fit(provenance)
    }

    // Any recorded failure wins. Absence is reported as absence.
    static func fit(_ provenance: Any) -> Fit {
        var passed = false, failed: String?
        func visit(_ value: Any, _ path: String) {
            if let object = value as? [String:Any] {
                for key in object.keys.sorted() {
                    let place = path.isEmpty ? key : path + "." + key
                    if key == "converged", let flag = object[key] as? Bool {
                        if flag { passed = true } else { failed = failed ?? (path.isEmpty ? key : path) }
                    } else { visit(object[key]!,place) }
                }
            } else if let list = value as? [Any] {
                for item in list { visit(item,path) }
            } else if let text = value as? String,
                      text.lowercased().replacingOccurrences(of:"_",with:" ").contains("not converged") {
                failed = failed ?? path
            }
        }
        visit(provenance,"")
        if let failed { return .notConverged(failed) }
        return passed ? .converged : .unrecorded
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
