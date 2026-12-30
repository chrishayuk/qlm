import Foundation
import CryptoKit

typealias Object = [String:Any]
func failure(_ why: String) -> RPCError { RPCError(message:why) }
func jsonData(_ object: Any) throws -> Data {
    try JSONSerialization.data(withJSONObject:object,options:[.sortedKeys,.withoutEscapingSlashes])
}
func object(_ data: Data) throws -> Object {
    guard let row = try JSONSerialization.jsonObject(with:data) as? Object else { throw failure("Expected a JSON object.") }
    return row
}
func digest(_ data: Data) -> String {
    SHA256.hash(data:data).map { String(format:"%02x",$0) }.joined()
}
func bounded(_ url: URL, limit: Int) throws -> Data {
    let handle = try FileHandle(forReadingFrom:url)
    defer { try? handle.close() }
    let data = try handle.read(upToCount:limit+1) ?? Data()
    guard data.count <= limit else { throw failure("File exceeds the \(limit) byte limit.") }
    return data
}

extension WorkbenchCLI {
    // Separate, bounded CLI jobs. File-backed pipes prevent child/parent buffer deadlocks.
    func invoke(_ args: [String], input: Data = Data(), timeout: Double = 20, outputLimit: Int = 16_777_216,
                event: (@Sendable (String) -> Void)? = nil, poll: () -> Void = {}) async throws -> Data {
        guard let operation = args.first,
              Self.operations.contains(operation) else {
            throw failure("Unsupported Runtime command.")
        }
        try Task.checkCancellation()
        let fs = FileManager.default
        let scratch = fs.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try fs.createDirectory(at:scratch,withIntermediateDirectories:false,attributes:[.posixPermissions:0o700])
        defer { try? fs.removeItem(at:scratch) }
        let files = ["in","out","error"].map { scratch.appendingPathComponent($0) }
        for file in files { try Data().write(to:file) }
        try input.write(to:files[0])
        let job = Process()
        job.executableURL = cli
        job.arguments = args
        let stdin = try FileHandle(forReadingFrom:files[0])
        let stdout = try FileHandle(forWritingTo:files[1])
        let stderr = try FileHandle(forWritingTo:files[2])
        defer { try? stdin.close(); try? stdout.close(); try? stderr.close() }
        job.standardInput = stdin
        job.standardOutput = stdout
        job.standardError = stderr
        let clock = ProcessInfo.processInfo
        let deadline = clock.systemUptime + timeout
        var emitted = 0
        try job.run()
        do {
            while job.isRunning {
                try Task.checkCancellation()
                guard clock.systemUptime < deadline else { throw failure("Engine exceeded \(Int(timeout)) seconds.") }
                guard try stdout.offset() <= UInt64(outputLimit), try stderr.offset() <= 65536 else {
                    throw failure("Engine output exceeded its limit.")
                }
                if let event, let lines = try? String(contentsOf:files[2],encoding:.utf8).split(separator:"\n") {
                    for line in lines.dropFirst(emitted) {
                        guard let obj = try? object(Data(line.utf8)), let info = obj["event"] as? Object else { break }
                        emitted += 1
                        let stage = info["stage"] as? String ?? info["event"] as? String ?? "Working"
                        let stories = info["stories"] as? Int
                        event(stage + (stories.map { " · \($0) stories" } ?? ""))
                    }
                }
                poll()
                try await Task.sleep(nanoseconds:timeout > 60 ? 100_000_000 : 15_000_000)
            }
        } catch {
            if job.isRunning { job.terminate() }
            job.waitUntilExit()
            throw error
        }
        try Task.checkCancellation()
        guard job.terminationStatus == 0 else {
            throw failure(String(decoding:try bounded(files[2],limit:65536),as:UTF8.self))
        }
        return try bounded(files[1],limit:outputLimit)
    }

}
