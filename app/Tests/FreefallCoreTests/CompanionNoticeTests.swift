import Foundation
import Testing
@testable import FreefallCore

@Suite struct CompanionNoticeTests {
    @Test func shortLinesFitTheOverlayAndNeverCutAWord() {
        let long = "Task failed: ProviderError: HTTP 429 from generativelanguage.googleapis.com: RESOURCE_EXHAUSTED"
        let fit = CompanionNotice.fit(long)
        #expect(fit.count <= 40)
        #expect(fit == "Task failed: ProviderError: HTTP 429…")
        #expect(CompanionNotice.fit("Blocked for safety") == "Blocked for safety")  // short text is kept
        #expect(CompanionNotice.fit("two\nlines   and  spaces") == "two lines and spaces")
        #expect(CompanionNotice.fit(String(repeating: "x", count: 60)).count == 40)  // one long word
        #expect(CompanionNotice.fit("Stopped because the window closed, and then something else") == "Stopped because the window closed, and…")
        #expect(CompanionNotice.fit("Stopped because the window had closed, then more") == "Stopped because the window had closed…")  // no dangling comma
    }

    @Test func everyErrorSaysWhatHappenedInFortyCharacters() {
        let long = String(repeating: "detail ", count: 30)
        for code in ["timeout", "stuck", "max_turns", "unverified", "instant", "insert", "agent_acting", "acting_lock", "audio", "audio_busy",
                     "audio_empty", "capture_start", "task", "error", "something_new"] {
            let n = CompanionNotice.error(code: code, message: long)
            #expect(n.short.count <= CompanionNotice.limit, "\(code): \(n.short)")
            #expect(!n.short.isEmpty && n.full == long.trimmingCharacters(in: .whitespaces))
        }
    }

    @Test func aLongModelErrorGetsAPlainLineAndTheCardKeepsTheReason() {
        let quota = "Task failed: ProviderError: HTTP 429 from api.example.com: rate limit reached for requests"
        #expect(CompanionNotice.error(code: "task", message: quota).short == "The model is busy or out of quota")
        let key = "Task failed: ProviderError: HTTP 401 from api.example.com: invalid api key provided [redacted]"
        let n = CompanionNotice.error(code: "task", message: key)
        #expect(n.short == "The model refused the key" && n.full == key + ". Re-enter the key in Settings > Models.")
        let slow = "Task failed: ProviderError: the Codex turn took longer than 120 s, so it was stopped by Freefall"
        #expect(CompanionNotice.error(code: "task", message: slow).short == "The model took too long")
    }

    /// A model failure says what to do next.
    @Test func aModelFailureSaysWhatToDoNext() {
        let quota = "Task failed: ProviderError: HTTP 429 from api.example.com: rate limit reached"
        #expect(CompanionNotice.error(code: "task", message: quota).full == quota + ". Wait a minute or pick another model.")
        let net = "Task failed: ConnectError: could not connect to api.example.com"
        #expect(CompanionNotice.error(code: "task", message: net).full.hasSuffix("Check your connection or proxy, then try again."))
        // The brain already leads with the step: not said twice.
        let brain = "Model call failed (gemini): Wait a minute or pick another model. (the model call failed after one retry: HTTP 429)"
        #expect(CompanionNotice.error(code: "task", message: brain).full == brain)
        // A short message gets the step too.
        #expect(CompanionNotice.error(code: "task", message: "HTTP 401").full == "HTTP 401. Re-enter the key in Settings > Models.")
        // Errors that are not about the model keep their words.
        let stopped = "Task exceeded its time limit"
        #expect(CompanionNotice.error(code: "timeout", message: stopped).full == stopped)
        #expect(CompanionNotice.error(code: "task", message: "Blocked for safety").full == "Blocked for safety")
    }

    /// protocol/pi-error-cases.json: each Pi failure as the brain reports it
    /// ("Model call failed (pi:...): ..."), and its short label (null: none of
    /// its own). tests/test_pi_provider.py checks that src/freefall/providers/pi.py
    /// writes exactly these texts, so a reworded error cannot lose its label.
    struct PiErrorCases: Decodable {
        struct Case: Decodable {
            let message: String
            let short: String?
            let source: String
        }
        let cases: [Case]
    }

    static let piErrors: [PiErrorCases.Case] = {
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("protocol/pi-error-cases.json")
        guard let data = try? Data(contentsOf: url), let file = try? JSONDecoder().decode(PiErrorCases.self, from: data)
        else { return [] }
        return file.cases
    }()

    /// Every case gets its label, a Pi failure never says "Re-enter the key"
    /// (Pi keeps its own sign-in), another provider's never gets Pi's advice,
    /// and a step is never said twice.
    @Test func everySharedPiFailureGetsItsLabel() {
        #expect(Self.piErrors.count >= 26, "protocol/pi-error-cases.json was not read")
        #expect(Self.piErrors.contains { $0.short == nil } && Self.piErrors.contains { !$0.message.contains("(pi:") })
        let steps = [CompanionNotice.keyStep, CompanionNotice.quotaStep, CompanionNotice.retryStep, CompanionNotice.slowStep,
                     CompanionNotice.networkStep, PiAgent.signInHint]
        for c in Self.piErrors {
            #expect(CompanionNotice.modelProblem(c.message)?.short == c.short, "\(c.source)")
            let n = CompanionNotice.error(code: "task", message: c.message)
            #expect(n.short == (c.short ?? "That did not work"), "\(c.source)")
            #expect(n.full.hasPrefix(c.message), "\(c.source)")
            if c.message.contains("(pi:") {
                #expect(!n.full.contains("Re-enter the key"), "\(c.source): \(n.full)")
            } else {
                #expect(!n.short.contains("Pi") && !n.full.contains(PiAgent.signInHint), "\(c.source): \(n.full)")
            }
            for step in steps { #expect(n.full.components(separatedBy: step).count <= 2, "\(c.source): \(n.full)") }
        }
    }

    /// Pi's rules apply only to a failed Pi model, which the brain always
    /// names: a host or model id that only contains the word "pi" keeps the
    /// key advice (#F7, PD-10).
    @Test func theWordPiAloneIsNotPi() {
        // A host named pi, a model id ending in -pi: another provider's key was refused.
        for message in ["Model call failed (openai-compatible:qwen3-vl): HTTP 401 from pi.local: unauthorized",
                        "Model call failed (openrouter:inflection/inflection-3-pi): HTTP 401: unauthorized"] {
            let n = CompanionNotice.error(code: "task", message: message)
            #expect(n.short == "The model refused the key" && n.full == message + ". " + CompanionNotice.keyStep, "\(n.full)")
        }
        // Pi's words without a failed Pi model (the brain never reports one so): no Pi label either.
        #expect(CompanionNotice.modelProblem("Task failed: Pi is not signed in to openai-codex. In Terminal run pi and type /login.")
                == nil)
    }

    /// The shared case the brain writes for `source`.
    static func piError(_ source: String) -> String {
        Self.piErrors.first { $0.source.hasPrefix(source) }?.message ?? "no case for \(source)"
    }

    /// A refused Pi sign-in, as the brain reports it (a 401 in any of Pi's
    /// forms becomes Freefall's own sentence), is fixed in Pi, never with a
    /// key in Settings, and the step the sentence already gives is not added.
    @Test func aRefusedPiSignInIsFixedInPi() {
        for source in ["pi_error('openrouter', '401:", "pi_error('azure',", "pi_error('github-copilot',",
                       "handshake: (openai-codex, gpt-nope)"] {
            let refused = Self.piError(source)
            let n = CompanionNotice.error(code: "task", message: refused)
            #expect(n.short == "Pi is not signed in" && n.full == refused, "\(source): \(n.full)")
            #expect(n.full.components(separatedBy: "In Terminal run pi and type /login").count == 2 && !n.full.contains("Re-enter"))
        }
        let slow = Self.piError("turn timeout")
        #expect(CompanionNotice.error(code: "task", message: slow).full == slow + ". Try again, or pick a faster model.")
        // A refused request is not a sign-in: no key advice, no /login.
        let moderation = Self.piError("pi_error('openrouter', '403:")
        let m = CompanionNotice.error(code: "task", message: moderation)
        #expect(m.short == "The model refused the request" && m.full == moderation)
        // "api" is not Pi: other providers keep their key advice.
        let key = "Task failed: ProviderError: HTTP 401 from api.example.com: invalid api key provided"
        #expect(CompanionNotice.error(code: "task", message: key).short == "The model refused the key")
    }

    /// Pi's labels come from Freefall's own sentences where the reason
    /// starts, never from the words of what Pi or its provider wrote, which
    /// the brain passes on: a crash's last lines always end with Node.js's
    /// version, and a provider's own text can say "not installed", "not
    /// signed in", "401" or "API key". None of that is a Pi label or key
    /// advice; a busy model is busy (#swift2-1, parity-docs2/F2).
    @Test func wordsInPisOwnOutputNeverPickAPiLabel() {
        let pi = "Model call failed (pi:openai-codex/gpt-6-luna): "
        for (reason, short) in [
            // An uncaught error on a supported Node.js: Node.js always prints its version last.
            ("Pi stopped: at process.processTicksAndRejections (node:internal/process/task_queues:105:5) | | Node.js v22.22.2",
             nil),
            ("Pi stopped: Error: Pi is not installed | Node.js v22.22.2", nil),
            ("Pi: 500: Pi is not signed in to the upstream; Node.js worker crashed", nil),
            ("Pi: Too many requests for this API key (401 upstream, unauthorized)", nil),
            ("Pi: 429: Rate limit reached for requests. Requested 1401. Please try again in 403ms.",
             "The model is busy or out of quota"),
            ("Try again in a minute or pick another model. (the model call failed after one retry: Pi: 503: model qwen3 "
             + "is not installed on this server, Pi did not answer within 15 s)", "The model is busy or out of quota"),
            ("Wait a minute or pick another model. (the model call failed: Pi: 429: Your plan's usage limit is reached "
             + "(from Pi) upstream)", "The model is busy or out of quota"),
        ] as [(String, String?)] {
            let n = CompanionNotice.error(code: "task", message: pi + reason)
            #expect(CompanionNotice.modelProblem(pi + reason)?.short == short, "\(reason)")
            #expect(!n.short.hasPrefix("Pi") && !n.short.contains("key") && !n.full.contains("Re-enter"), "\(n.short): \(n.full)")
            #expect(!n.full.contains(PiAgent.signInHint), "\(n.full)")
        }
        // The brain's step for a busy or failing model is said once, and Freefall's sentence only where it starts.
        let busy = Self.piError("brain loop: next_step(502)")
        #expect(CompanionNotice.error(code: "task", message: busy).full == busy)
        #expect(CompanionNotice.modelProblem(pi + "Pi: 503: Pi needs Node.js 22.19 or later") == nil)
        #expect(CompanionNotice.modelProblem(pi + "Pi needs Node.js 22.19 or later on this computer.")?.short
                == "Pi needs Node.js 22.19 or later")
        // Without our own sentence a Pi message gets no key step, whatever it says.
        for raw in ["Pi: HTTP 401: unauthorized", "Pi: invalid api key", "Pi: 403: Forbidden"] {
            #expect(CompanionNotice.error(code: "task", message: pi + raw).full == pi + raw, "\(raw)")
        }
    }

    /// A status counts only as a whole number, for every provider: a rate
    /// limit that requested 1401 tokens is busy, not a refused key.
    @Test func aStatusIsAWholeNumber() {
        let busy = "Model call failed (openai:gpt-6-luna): Wait a minute or pick another model. (the model call failed after "
            + "one retry: HTTP 429 from api.openai.com: Rate limit reached for requests. Requested 1401. Please try again in 403ms.)"
        let n = CompanionNotice.error(code: "task", message: busy)
        #expect(n.short == "The model is busy or out of quota" && n.full == busy)
        #expect(CompanionNotice.modelProblem("Task failed: ProviderError: request gen-1740312403 failed") == nil)
        #expect(CompanionNotice.hasStatus("http 401: unauthorized", 401) && CompanionNotice.hasStatus("api error (403)", 403))
        #expect(!CompanionNotice.hasStatus("requested 1401", 401) && !CompanionNotice.hasStatus("in 403ms", 403))
    }

    @Test func aShortErrorIsShownAsItIs() {
        let n = CompanionNotice.error(code: "audio_empty", message: "No audio: hold the talk keys")
        #expect(n.short == "No audio: hold the talk keys" && n.full == n.short)
    }

    @Test func theConnectionNoticesFitAndExplain() {
        let r = CompanionNotice.reconnecting(reason: "The network connection was lost.", attempt: 2, of: 5)
        #expect(r.short == "Lost the brain. Reconnecting" && r.short.count <= 40)
        #expect(r.full.contains("The network connection was lost.") && r.full.contains("try 2 of 5"))
        let g = CompanionNotice.gaveUp(reason: "Could not connect to the server.", tries: 5)
        #expect(g.short == "Can't reach the brain" && g.full.contains("after 5 tries") && g.full.contains("Settings > Brain"))
        #expect(CompanionNotice.reconnected.short == "Back online")
    }

    /// #1237: the label says which setting keeps Live off, whole, for every model.
    @Test func liveRefusedFitsTheLabelForEveryCause() {
        for model in LocalSpeechModel.all.map(Optional.some) + [nil] {
            for whisperServer in [true, false] {
                let n = CompanionNotice.liveRefused(model: model, whisperServer: whisperServer)
                #expect(n.short.hasSuffix(": Live is off"), "\(n.short)")  // not cut
                #expect(n.short.count <= CompanionNotice.limit)
                // The bubble shows 4 lines and the card 6: what to do comes first, and it stays short.
                #expect(n.full.hasPrefix("To use Live, ") && n.full.count <= 200, "\(n.full.count): \(n.full)")
                if let model { #expect(n.short.hasPrefix(model.name) && n.full.contains("choose Cloud")) }
            }
        }
    }

    @Test func retriesBackOffThenStop() {
        let p = ReconnectPolicy()
        #expect((1...5).compactMap { p.delay(before: $0) } == [0.5, 1, 2, 4, 8])
        #expect(p.delay(before: 6) == nil && p.delay(before: 0) == nil && p.tries == 5)
    }
}
