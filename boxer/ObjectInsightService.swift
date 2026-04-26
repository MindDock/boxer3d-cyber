import Foundation

/// Fetches short factual blurbs (Wikipedia) and optional richer copy (OpenAI) for detected class labels.
enum ObjectInsightService {
    private static let wikiSearchURL = "https://en.wikipedia.org/w/api.php"
    private static let openAIURL = URL(string: "https://api.openai.com/v1/chat/completions")!

    /// Set from Settings UI, or Xcode scheme environment variable `OPENAI_API_KEY` for local runs.
    private static var openAIKey: String? {
        if let k = UserDefaults.standard.string(forKey: "boxer3d_openai_api_key"), !k.isEmpty { return k }
        return ProcessInfo.processInfo.environment["OPENAI_API_KEY"]
    }

    static func fetchInsight(forLabel label: String) async -> (text: String, source: String) {
        let q = label.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty else { return ("", "none") }

        if let key = openAIKey {
            if let ai = await fetchOpenAI(query: q, apiKey: key) {
                return (ai, "OpenAI")
            }
        }

        if let wiki = await fetchWikipediaSummary(query: q) {
            return (wiki, "Wikipedia")
        }

        return ("No public summary found for “\(q)”. Add an OpenAI key in Settings for AI blurbs.", "offline")
    }

    // MARK: - OpenAI

    private static func fetchOpenAI(query: String, apiKey: String) async -> String? {
        struct ChatRequest: Encodable {
            let model: String
            let messages: [Message]
            let max_tokens: Int
            struct Message: Encodable { let role: String; let content: String }
        }

        let body = ChatRequest(
            model: "gpt-4o-mini",
            messages: [
                .init(role: "system", content: """
                    You are a museum docent in a neon cyber-exhibit. Reply in English only. \
                    2–4 short sentences: concrete facts (materials, typical use, origin or history). \
                    No markdown, no bullet list, max 120 words. If unsure, say you are unsure briefly.
                    """),
                .init(role: "user", content: "Detected object class (COCO-style): \(query). What should a visitor know?"),
            ],
            max_tokens: 220
        )

        var req = URLRequest(url: openAIURL)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        req.setValue("Boxer3D-Cyber/1.0", forHTTPHeaderField: "User-Agent")

        do {
            req.httpBody = try JSONEncoder().encode(body)
            let (data, resp) = try await URLSession.shared.data(for: req)
            guard let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode) else { return nil }
            let json = try JSONSerialization.jsonObject(with: data) as? [String: Any]
            let choices = json?["choices"] as? [[String: Any]]
            let msg = (choices?.first?["message"] as? [String: Any])?["content"] as? String
            return msg?.trimmingCharacters(in: .whitespacesAndNewlines)
        } catch {
            return nil
        }
    }

    // MARK: - Wikipedia

    private static func fetchWikipediaSummary(query: String) async -> String? {
        guard var c = URLComponents(string: wikiSearchURL) else { return nil }
        c.queryItems = [
            URLQueryItem(name: "action", value: "query"),
            URLQueryItem(name: "list", value: "search"),
            URLQueryItem(name: "format", value: "json"),
            URLQueryItem(name: "srlimit", value: "1"),
            URLQueryItem(name: "srsearch", value: query),
        ]
        guard let searchURL = c.url else { return nil }

        var sReq = URLRequest(url: searchURL)
        sReq.setValue("Boxer3D-Cyber/1.0 (https://github.com/Barath19/Boxer3D)", forHTTPHeaderField: "User-Agent")

        do {
            let (sData, _) = try await URLSession.shared.data(for: sReq)
            let sJson = try JSONSerialization.jsonObject(with: sData) as? [String: Any]
            let queryBlock = sJson?["query"] as? [String: Any]
            let results = queryBlock?["search"] as? [[String: Any]]
            guard let title = results?.first?["title"] as? String else { return nil }

            let enc = title.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? title
            let sumURL = URL(string: "https://en.wikipedia.org/api/rest_v1/page/summary/\(enc)")!
            var uReq = URLRequest(url: sumURL)
            uReq.setValue("Boxer3D-Cyber/1.0 (https://github.com/Barath19/Boxer3D)", forHTTPHeaderField: "User-Agent")
            let (uData, uResp) = try await URLSession.shared.data(for: uReq)
            guard let http = uResp as? HTTPURLResponse, (200..<300).contains(http.statusCode) else { return nil }
            let uJson = try JSONSerialization.jsonObject(with: uData) as? [String: Any]
            let extract = uJson?["extract"] as? String
            return extract?.trimmingCharacters(in: .whitespacesAndNewlines)
        } catch {
            return nil
        }
    }
}
