import Foundation

// One way to ask an engine for a run. Every client sends the engine's own request and gets
// back its row, read by RunRow. Chat uses HTTP (`qlm serve`). The token-by-token Models page
// uses standard I/O (`qlm rpc`) only because its session checks (session.open, session.replay,
// graph.explain) have no HTTP route yet (#299, item 1). Both give the same row for the same request.
protocol EngineClient {
    func run(_ request: [String:Any]) async throws -> RunRow
}

// An engine served over HTTP at an address on this Mac.
struct HTTPEngine: EngineClient {
    let base: URL

    func run(_ request: [String:Any]) async throws -> RunRow {
        try RunRow(await Self.call(base.appendingPathComponent("qlm/v1/run"),body:request,timeout:PreviewLimits.responseTimeout))
    }

    func info(timeout: TimeInterval) async throws -> EngineInfo {
        let data = try await Self.fetch(base.appendingPathComponent("qlm/v1/capabilities"),body:nil,timeout:timeout)
        return try JSONDecoder().decode(EngineInfo.self,from:data)
    }

    static func call(_ url: URL, body: [String:Any], timeout: TimeInterval) async throws -> [String:Any] {
        let data = try await Self.fetch(url,body:body,timeout:timeout)
        guard let row = try JSONSerialization.jsonObject(with:data) as? [String:Any] else {
            throw RPCError(message:"The engine's reply is not a JSON object.")
        }
        return row
    }

    static func fetch(_ url: URL, body: [String:Any]?, timeout: TimeInterval) async throws -> Data {
        var request = URLRequest(url:url,timeoutInterval:timeout)
        if let body {
            request.httpMethod = "POST"
            request.setValue("application/json",forHTTPHeaderField:"Content-Type")
            request.httpBody = try JSONSerialization.data(withJSONObject:body)
        }
        let (data,response) = try await EngineHTTP.session.data(for:request)
        guard data.count <= PreviewLimits.responseBytes else { throw RPCError(message:"The engine's reply exceeds \(PreviewLimits.responseMiB) MiB.") }
        guard let http = response as? HTTPURLResponse else { throw RPCError(message:"No HTTP response.") }
        guard http.statusCode == 200 else {
            struct Failure: Decodable { struct Body: Decodable { let code, message: String }; let error: Body }
            if let failure = try? JSONDecoder().decode(Failure.self,from:data) {
                throw RPCError(message:"The engine refused (\(failure.error.code)): " + failure.error.message)
            }
            if (300..<400).contains(http.statusCode) {
                throw RPCError(message:"The engine answered with a redirect (HTTP \(http.statusCode)). Prompts are not passed on to another address.")
            }
            throw RPCError(message:"The engine answered HTTP \(http.statusCode).")
        }
        return data
    }
}

extension Worker: EngineClient {
    // model.run over standard I/O: the same request and row as /qlm/v1/run.
    func run(_ request: [String:Any]) async throws -> RunRow {
        _ = try start()
        guard let reply = try JSONSerialization.jsonObject(with:try exchange("model.run",request)) as? [String:Any],
              let result = reply["result"] as? [String:Any] else { throw RPCError(message:"Missing engine result.") }
        return try RunRow(result)
    }
}

// Requests go only to the address the user chose: a redirect is never followed, so an
// answer at this address cannot pass prompts on to another host.
final class EngineHTTP: NSObject, URLSessionTaskDelegate, Sendable {
    static let session = URLSession(configuration:.ephemeral,delegate:EngineHTTP(),delegateQueue:nil)
    func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest) async -> URLRequest? { nil }
}


// Inspection stays on the endpoint that produced the reply. Check its identity
// before sending a transcript again, even if the port has been reused.
protocol TokenInspector: EngineClient {
    func step(_ index: Int, of turn: LocalTurn) async throws -> TurnStep
}

extension Worker: TokenInspector {}

struct ChatInspector: TokenInspector {
    let client: HTTPEngine
    let model: ServedModel
    let local: [String]?

    func run(_ request: [String:Any]) async throws -> RunRow {
        let info = try await client.info(timeout:EngineSettings.probeTimeout)
        guard client.base.absoluteString == model.address, info.api == EngineSettings.api,
              info.checkpoint_id == model.checkpoint, info.engine_revision == model.engine else {
            throw RPCError(message:"This engine or checkpoint changed. Replay the conversation to inspect it.")
        }
        return try await client.run(request)
    }

    func step(_ index: Int, of turn: LocalTurn) async throws -> TurnStep {
        if index == 0, let chosen = turn.chosen {
            return TurnStep(id:0,label:chosen.label,reads:turn.reads,basis:turn)
        }
        guard let replay = try await replayPrefix(index,of:turn,local:local), let chosen = replay.chosen else {
            throw RPCError(message:"The engine could not reproduce this prefix and continuation. No probabilities or reads are shown.")
        }
        return TurnStep(id:index,label:chosen.label,reads:replay.reads,basis:replay)
    }
}
