import Foundation

/// What the companion says when something goes wrong, in two sizes: a plain
/// line that fits the 40-character overlay label, and the full reason for the
/// answer card. Pure, so every message is testable without a window.
public struct CompanionNotice: Equatable, Sendable {
    /// The overlay label's limit, in characters.
    public static let limit = 40

    /// At most `limit` characters, plain words, never cut mid-word.
    public let short: String
    /// Everything we know, for the answer card.
    public let full: String

    public init(short: String, full: String) {
        self.short = Self.fit(short)
        self.full = full
    }

    /// `text` on one line within `limit` characters: whole words, then "…".
    public static func fit(_ text: String, limit: Int = limit) -> String {
        let one = text.split(whereSeparator: \.isNewline).joined(separator: " ")
            .split(separator: " ", omittingEmptySubsequences: true).joined(separator: " ")
        guard one.count > limit else { return one }
        var out = ""
        for word in one.split(separator: " ") {
            let next = out.isEmpty ? String(word) : out + " " + word
            if next.count > limit - 1 { break }
            out = next
        }
        if out.isEmpty { out = String(one.prefix(limit - 1)) }  // one long word
        while let last = out.last, ",;:-".contains(last) { out.removeLast() }
        return out + "…"
    }

    // MARK: - Errors from the brain (`error` events)

    /// A plain line for an `error` event. Short messages pass as they are;
    /// long ones get a plain summary by code, and the card keeps the message.
    public static func error(code: String, message: String) -> CompanionNotice {
        let msg = message.trimmingCharacters(in: .whitespacesAndNewlines)
        if msg.count <= limit, !msg.isEmpty { return CompanionNotice(short: msg, full: withNextStep(msg, code: code)) }
        let short: String
        switch code {
        case "timeout":
            short = "Took too long, so I stopped"
        case "stuck":
            short = "Stuck on the same step, so I stopped"
        case "max_turns":
            short = "Ran out of steps before finishing"
        case "unverified":
            short = "Done, but I could not confirm it"
        case "instant":
            short = "That command did not run"
        case "insert":
            short = "Insert did not run"
        case "agent_acting":
            short = "Another agent is acting"
        case "acting_lock":
            short = "Cannot create the acting lock"
        case "audio", "audio_busy", "audio_empty":
            short = "I could not hear that"
        case "capture_start":
            short = "Screen capture stopped"
        default:
            short = modelProblem(msg)?.short ?? "That did not work"
        }
        return CompanionNotice(short: short, full: withNextStep(msg.isEmpty ? short : msg, code: code))
    }

    /// The next step for each model failure, in the words the brain uses
    /// (providers/base.py `next_step`).
    static let keyStep = "Re-enter the key in Settings > Models."
    static let quotaStep = "Wait a minute or pick another model."
    static let retryStep = "Try again in a minute or pick another model."  // a 5xx
    static let slowStep = "Try again, or pick a faster model."
    static let networkStep = "Check your connection or proxy, then try again."

    /// What went wrong with the model call `message` reports, and what to do.
    static func modelProblem(_ message: String) -> (short: String, step: String)? {
        // Pi's rules only for a failed Pi model, which the brain names in every
        // model failure ("Model call failed (pi:openai-codex/gpt-6-luna): ...").
        // The word "pi" alone (a host pi.local, a model inflection-3-pi) is not Pi.
        if message.contains("(pi:") { return piProblem(message) }
        let lower = message.lowercased()
        if hasStatus(lower, 401) || hasStatus(lower, 403) || lower.contains("api key") || lower.contains("unauthorized") {
            return ("The model refused the key", keyStep)
        }
        return busySlowOrUnreachable(lower)
    }

    /// The rules for every provider after its own: a busy model, a slow one,
    /// no connection.
    static func busySlowOrUnreachable(_ lower: String) -> (short: String, step: String)? {
        if hasStatus(lower, 429) || lower.contains("quota") || lower.contains("rate limit") {
            return ("The model is busy or out of quota", quotaStep)
        } else if lower.contains("timed out") || lower.contains("took longer") || lower.contains("timeout") {
            return ("The model took too long", slowStep)
        } else if lower.contains("connect") || lower.contains("network") || lower.contains("offline") {
            return ("Could not reach the model", networkStep)
        }
        return nil
    }

    /// An HTTP status as a whole number: "HTTP 429" and "(401)" count,
    /// "Requested 1401", "403ms" and "gen-1740312403" do not.
    static func hasStatus(_ lower: String, _ status: Int) -> Bool {
        lower.range(of: "\\b\(status)\\b", options: .regularExpression) != nil
    }

    /// Pi's failures (protocol/pi-error-cases.json holds each one and its
    /// label). A Pi label comes only from Freefall's own sentences
    /// (src/freefall/providers/pi.py), where the reason starts: the text Pi
    /// and its provider wrote ("Pi: 502: ...", "Pi stopped: <the last lines
    /// Node.js printed>") is passed on as it is and can hold any word, such
    /// as "Node.js", "not installed" or "API key". Pi keeps its own sign-in,
    /// so no Pi failure is ever fixed with a key in Settings: after its own
    /// sentences and the brain's step for a busy model only the busy, slow
    /// and connection rules apply. Most own sentences already say what to
    /// do, so their step is empty and nothing is added.
    static func piProblem(_ message: String) -> (short: String, step: String)? {
        let reason = piReason(message)
        func starts(_ sentence: String, then more: String? = nil) -> Bool {
            reason.hasPrefix(sentence) && (more.map { reason.contains($0) } ?? true)
        }
        if starts("Freefall does not use a Claude plan through Pi") {
            return ("Freefall never uses a Claude plan", "")
        } else if starts("Pi needs a model written as") {
            return ("Pi needs a model", "")
        } else if starts("Pi is not installed") {
            return ("Pi is not installed", "")
        } else if starts("Pi needs Node.js") {
            return ("Pi needs Node.js 22.19 or later", "")
        } else if starts("Pi is not signed in to") {
            return ("Pi is not signed in", "")
        } else if starts("Your ", then: "plan's usage limit is reached (from Pi)") {
            return ("Your plan's usage limit is reached", "")
        } else if reason.range(of: #"^Pi: \S+ refused the request \(\d{3}\)"#, options: .regularExpression) != nil {
            // A provider that refused one request (moderation, a model the
            // plan lacks): not a sign-in problem.
            return ("The model refused the request", "")
        } else if starts("Pi tried to use a tool") {
            return ("Pi tried to use a tool", "")
        } else if starts("The Pi model ", then: "does not take images") {
            return ("This Pi model cannot see the screen", "")
        } else if starts("Pi did not answer within") {
            return ("Pi did not answer in time", slowStep)
        } else if starts("Pi picked ", then: " instead of ") {
            return ("Pi picked another model", "")
        } else if starts("Pi ran out of room") {
            return ("Pi ran out of room for this turn", "")
        }
        // The brain leads a busy (429) or failing (5xx) model with the step.
        if starts(quotaStep) { return ("The model is busy or out of quota", quotaStep) }
        if starts(retryStep) { return ("The model is busy or out of quota", retryStep) }
        return busySlowOrUnreachable(message.lowercased())
    }

    /// What follows "(pi:<model>): " in a failed Pi model's message: the
    /// reason, as the brain wrote it.
    static func piReason(_ message: String) -> String {
        guard let pi = message.range(of: "(pi:"),
              let colon = message.range(of: "): ", range: pi.upperBound..<message.endIndex) else { return "" }
        return String(message[colon.upperBound...])
    }

    /// The card says what to do next for a model failure, unless the message
    /// already does (the brain leads with the step, Pi's own sentences end
    /// with one). Never the key step for Pi, which keeps its own sign-in.
    static func withNextStep(_ full: String, code: String) -> String {
        let named = ["timeout", "stuck", "max_turns", "unverified", "instant", "insert", "agent_acting", "acting_lock",
                     "audio", "audio_busy", "audio_empty", "capture_start"]
        guard !named.contains(code), let step = modelProblem(full)?.step, !step.isEmpty else { return full }
        if step == keyStep && full.contains("(pi:") { return full }
        let known = [step, keyStep, quotaStep, retryStep, slowStep, networkStep, PiAgent.signInHint, "Re-enter the key",
                     "Wait a minute", "Try again in a minute", "Check your connection"]
        if known.contains(where: { full.contains($0) }) { return full }
        return full + (full.hasSuffix(".") ? " " : ". ") + step
    }

    // MARK: - The connection to the brain

    /// Lost the connection; Freefall is trying again by itself.
    public static func reconnecting(reason: String, attempt: Int, of total: Int) -> CompanionNotice {
        let why = reason.trimmingCharacters(in: .whitespacesAndNewlines)
        return CompanionNotice(
            short: "Lost the brain. Reconnecting",
            full: "Freefall lost its connection to the brain" + (why.isEmpty ? "" : " (\(why))")
                + ". It is reconnecting by itself (try \(attempt) of \(total)). Nothing runs until it is back.")
    }

    /// Back after a lost connection.
    public static let reconnected = CompanionNotice(
        short: "Back online",
        full: "Freefall is connected to the brain again. A task that was running when the connection dropped was stopped; ask again to run it.")

    /// Every try failed: the user decides what next.
    public static func gaveUp(reason: String, tries: Int) -> CompanionNotice {
        let why = reason.trimmingCharacters(in: .whitespacesAndNewlines)
        return CompanionNotice(
            short: "Can't reach the brain",
            full: "Freefall could not reach the brain after \(tries) tries" + (why.isEmpty ? "" : " (\(why))")
                + ". Check Settings > Brain, or ask again to try once more.")
    }

    // MARK: - Live

    /// Live was refused because the voice stays on this Mac. Names what keeps
    /// Live off: the speech `model` picked, the "Voice stays on this Mac"
    /// switch (`whisperServer`), or, with neither set in the app, the
    /// connected brain's own choice. Both settings are named when both are
    /// on: changing only one would leave Live refused. What to do comes
    /// first, because the bubble cuts long text. For a setting it never says
    /// the voice stays here: a brain someone else started can ignore it.
    public static func liveRefused(model: LocalSpeechModel?, whisperServer: Bool) -> CompanionNotice {
        let why = " Live streams your voice to its model."
        if let model {
            return CompanionNotice(
                short: "\(model.name) is picked: Live is off",
                full: (whisperServer
                    ? "To use Live, in Settings > Voice choose Cloud for Speech recognition and turn off Voice stays on this Mac."
                    : "To use Live, choose Cloud instead of \(model.name) in Settings > Voice > Speech recognition.") + why)
        }
        if whisperServer {
            return CompanionNotice(
                short: "Voice stays on this Mac: Live is off",
                full: "To use Live, turn off Voice stays on this Mac in Settings > Voice." + why)
        }
        return CompanionNotice(
            short: "The brain keeps voice local: Live is off",
            full: "To use Live, start the brain with a cloud --stt, or set stt in ~/.config/freefall/config.toml. "
                + "If you just changed Settings > Voice, try again in a moment.")
    }
}

/// When to try the brain again after the connection drops: a few quick tries
/// that back off, then stop and say so. Pure, so the schedule is testable.
public struct ReconnectPolicy: Equatable, Sendable {
    public let delays: [Double]

    public init(delays: [Double] = [0.5, 1, 2, 4, 8]) { self.delays = delays }

    public var tries: Int { delays.count }

    /// Seconds before try `attempt` (1-based), or nil when every try is used.
    public func delay(before attempt: Int) -> Double? {
        attempt >= 1 && attempt <= delays.count ? delays[attempt - 1] : nil
    }
}
