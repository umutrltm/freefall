import Foundation

/// What Freefall tells people about the data it sends, and to whom. Pure, so
/// the wording is tested and the same in onboarding, the popover and the
/// menu bar.
public enum Disclosure {
    /// The company that receives data for a brain vendor prefix; nil when
    /// nothing leaves the Mac (a local model, the scripted Demo).
    public static func company(vendor: String) -> String? {
        switch vendor.lowercased() {
        case "openrouter": return "OpenRouter"
        case "openai", "openai-responses", "openai-realtime", "realtime": return "OpenAI"
        case "openai-decisions", "decisions": return "OpenAI"  // the safety check's Decisions API
        case "chatgpt", "codex": return "OpenAI"  // ChatGPT plan: screenshots go to OpenAI through the Codex CLI
        case "anthropic", "claude": return "Anthropic"
        case "gemini", "google", "gemini-live", "gemini-duplex", "gemini-computer-use": return "Google"
        case "deepseek": return "DeepSeek"
        case "dashscope", "qwen", "qwen-omni": return "Alibaba Cloud"
        case "vercel": return "Vercel"
        case "groq": return "Groq"  // speech-to-text
        case "jev", "typesafe": return "TypeSafe"  // the Jev safety check
        // Pi sends to the company behind the Pi model's provider (`piCompany`),
        // which the vendor alone cannot tell; never "stays on this Mac".
        case PiAgent.vendor: return unknownPiCompany
        default: return nil
        }
    }

    /// A Pi model with no provider or no model id: the brain refuses it, but
    /// a Pi planner is never taken to stay on this Mac.
    public static let unknownPiCompany = "the company your Pi model uses"

    /// Who receives the screen for a Pi model (`provider/id`, what follows
    /// `pi:`; a pasted `pi:` is dropped once): the company behind Pi's
    /// provider, plus the model's company for a provider that serves other
    /// companies' models, as for OpenRouter ("OpenRouter (Google model)").
    /// That company comes from the model id's first segment
    /// (`openrouter/google/...`), else from its family for a gateway whose ids
    /// carry no vendor (`github-copilot/claude-sonnet-4.5` -> "GitHub
    /// (Anthropic model)"). Never "Pi", which only runs on this Mac, and never
    /// nil: an unknown provider is named by its id. A thinking level (`:low`)
    /// never changes the name. protocol/pi-disclosure-cases.json holds the
    /// cases the brain and the Linux client name the same way.
    public static func piCompany(model: String) -> String {
        guard let (provider, id) = PiAgent.providerAndModel(model) else { return unknownPiCompany }
        guard let known = PiAgent.companies[provider] else { return provider }
        guard known.routes, let routed = modelCompany(id) ?? familyCompany(id), routed != known.name else { return known.name }
        return "\(known.name) (\(routed) model)"
    }

    /// The company behind a routed model id: its first segment, before the
    /// first "/" (`google/gemini-3.1-flash-lite` on OpenRouter -> Google), with
    /// OpenRouter's latest-alias `~` dropped (`~anthropic/...` -> Anthropic).
    /// Nil without a "/" or for a segment this table does not know.
    public static func modelCompany(_ model: String) -> String? {
        guard let slash = model.unicodeScalars.firstIndex(of: "/") else { return nil }
        return modelCompanies[String(Substring(model.unicodeScalars[..<slash])).drop { $0 == "~" }.lowercased()]
    }

    /// The first segments of routed model ids, and the company each names.
    static let modelCompanies: [String: String] = [
        "google": "Google", "openai": "OpenAI", "anthropic": "Anthropic", "meta-llama": "Meta", "meta": "Meta",
        "mistralai": "Mistral", "mistral": "Mistral", "qwen": "Alibaba Cloud", "x-ai": "xAI", "xai": "xAI",
        "deepseek": "DeepSeek", "moonshotai": "Moonshot AI", "z-ai": "Zhipu AI", "amazon": "Amazon",
        "microsoft": "Microsoft", "cohere": "Cohere",
        // Vercel AI Gateway's own prefixes for Qwen, GLM and Grok.
        "alibaba": "Alibaba Cloud", "zai": "Zhipu AI", "spacexai": "xAI",
    ]

    /// The maker a model id's family names, for a gateway whose ids carry no
    /// vendor (GitHub Copilot's `claude-sonnet-4.5`, Cloudflare's `gpt-4.1`,
    /// Bedrock's `anthropic.claude-...`). The first rule that matches wins;
    /// nil when none does, and then only the gateway is named.
    public static func familyCompany(_ model: String) -> String? {
        let s = model.lowercased()
        func has(_ part: String) -> Bool { s.range(of: part, options: .literal) != nil }
        // The id's words: what lies between "/", ".", ":", "_" and "-".
        let words = s.unicodeScalars.split { "/.:_-".unicodeScalars.contains($0) }.map { String(Substring($0)) }
        func openAIWord(_ w: String) -> Bool {
            let c = Array(w.unicodeScalars)  // o1 to o9: OpenAI's reasoning models
            return ["gpt", "chatgpt", "codex"].contains(w) || (c.count == 2 && c[0] == "o" && ("1"..."9").contains(c[1]))
        }
        if has("claude") { return "Anthropic" }
        if has("gemini") || has("gemma") { return "Google" }
        if has("grok") { return "xAI" }
        if words.contains(where: openAIWord) { return "OpenAI" }
        if has("llama") { return "Meta" }
        if ["mistral", "mixtral", "codestral", "devstral", "magistral", "pixtral", "ministral"].contains(where: has) {
            return "Mistral"
        }
        if has("deepseek") { return "DeepSeek" }
        if has("qwen") { return "Alibaba Cloud" }
        if has("kimi") { return "Moonshot AI" }
        if words.contains("glm") { return "Zhipu AI" }
        return nil
    }

    /// The planner's recipient as people read it: "OpenAI", or for a router
    /// that passes the request on, "OpenRouter (Google model)". It is the name
    /// `recipient(spec:)` gives the spec the brain the app starts gets
    /// (`BrainLaunch.spec`: an empty model is the provider's default model,
    /// and a Pi model loses a pasted `pi:`), so a brain the app started never
    /// looks like a new company and never makes the app ask again.
    public static func plannerName(provider: String, model: String?) -> String? {
        recipient(spec: BrainLaunch.spec(provider: provider, model: model ?? ""))
    }

    /// Brain specs that send nothing anywhere: the offline safety checks, the
    /// scripted fakes, push to talk turned off, the loopback Whisper server and
    /// the speech models the brain runs itself (audio/local_speech.py).
    private static let offlineSpecs: Set<String> = [
        "local", "heuristic", "none", "fake", "off", "whisper-local", "parakeet", "canary", "whisper",
    ]
    /// Servers the user runs: named only when their address is not loopback.
    private static let selfHosted: [String: String] = [
        "ollama": "Ollama", "lmstudio": "LM Studio", "vllm": "vLLM", "nemotron": "Nemotron", "openai-compatible": "model",
    ]

    /// Stands in for the speech-to-text of an older brain that reports its
    /// planner and checker but not `stt`: named, since it may leave the Mac.
    public static let unknownSpeechSpec = "unknown-speech-to-text"

    /// Who a brain spec sends data to (`session.created.provider`, `decider`
    /// or `stt`): "OpenAI", "OpenRouter (Google model)", "the vLLM server at
    /// gpu-box.lan". nil when it runs on this Mac (an offline check, a speech
    /// model the brain runs, a server at a loopback address). A vendor this
    /// list does not know is named by its own id, never left out.
    /// `baseURL`: a self-hosted vendor's address as the brain reads it.
    public static func recipient(spec: String?, baseURL: (String) -> String? = { _ in nil }) -> String? {
        guard let spec, !spec.trimmingCharacters(in: specBlanks).isEmpty else { return nil }
        if spec.trimmingCharacters(in: specBlanks) == unknownSpeechSpec { return "an unknown speech-to-text service" }
        let (vendor, raw) = vendorAndRest(spec)
        // pi:<provider>/<model id>[:<thinking>]: the text after the ":" as the
        // brain hands it to Pi, untrimmed; piCompany trims only ASCII blanks.
        if vendor == PiAgent.vendor { return piCompany(model: raw) }
        // structured:<provider spec>: that spec, split the same way.
        if vendor == "structured" { return recipient(spec: raw, baseURL: baseURL) }
        let rest = raw.trimmingCharacters(in: specBlanks)
        if offlineSpecs.contains(vendor) { return nil }
        if vendor == "jev" || vendor == "typesafe", rest.lowercased().hasPrefix("openrouter:") { return "OpenRouter" }
        if let label = selfHosted[vendor] { return remoteServer(baseURL: baseURL(vendor), label: label) }
        guard let company = company(vendor: vendor) else { return vendor }
        if let routed = modelCompany(rest), routed != company { return "\(company) (\(routed) model)" }
        return company
    }

    /// `openrouter:google/x` -> ("openrouter", "google/x"), as the brain's
    /// `split_spec` reads a spec: split at the first ":" code point (a ":"
    /// and a combining mark after it are one Character, but still two code
    /// points), the vendor lowercased without the blanks around it, and the
    /// rest as written (each vendor trims it as the brain does). No ":":
    /// all of it is the vendor.
    static func vendorAndRest(_ spec: String) -> (vendor: String, rest: String) {
        let scalars = spec.unicodeScalars
        guard let colon = scalars.firstIndex(of: ":") else {
            return (spec.trimmingCharacters(in: specBlanks).lowercased(), "")
        }
        return (String(Substring(scalars[..<colon])).trimmingCharacters(in: specBlanks).lowercased(),
                String(Substring(scalars[scalars.index(after: colon)...])))
    }

    /// The blanks the brain strips around a spec's vendor and rest (Python's
    /// `str.strip()`: Unicode White_Space and U+001C to U+001F). Not U+200B,
    /// which Foundation's whitespace sets hold and the brain keeps.
    static let specBlanks = CharacterSet(charactersIn: "\u{1C}"..."\u{20}")
        .union(CharacterSet(charactersIn: "\u{9}"..."\u{D}"))
        .union(CharacterSet(charactersIn: "\u{2000}"..."\u{200A}"))
        .union(CharacterSet(charactersIn: "\u{85}\u{A0}\u{1680}\u{2028}\u{2029}\u{202F}\u{205F}\u{3000}"))

    /// Who receives data while Freefall runs: the planner's company (with the
    /// model's company when a router forwards it), the Live model's (pass it
    /// only while Live is on), and OpenAI when its key is saved
    /// (push-to-talk speech-to-text and the safety check).
    /// `localBaseURL`: where the Local (Ollama) model runs. Only a loopback
    /// address keeps frames on this Mac; any other host is named.
    /// `voiceLocal`: the connected brain reported that speech-to-text runs on
    /// this Mac (`session.created.voice_local`). It refuses Live, so no voice
    /// goes to the Live model's company and it is not named. OpenAI stays
    /// named with its key saved: the safety check still uses it.
    /// `decider`: the brain's safety checker spec (`gemini-decision:...`),
    /// named by its company (`deciderCompany`).
    /// `brainSpecs`: the planner, safety check and speech-to-text the
    /// connected brain reported (`session.created`), named with `recipient`.
    /// A brain the app did not start can use other companies than the app's
    /// settings say (a key in the shell it was started from).
    public static func recipients(provider: String, model: String? = nil, liveProvider: String?, openAIKey: Bool,
                                  localBaseURL: String? = nil, voiceLocal: Bool = false,
                                  decider: String? = nil,
                                  brainSpecs: [String] = [], baseURL: (String) -> String? = { _ in nil }) -> [String] {
        var out: [String] = []
        func add(_ name: String?) { if let name, !out.contains(name) { out.append(name) } }
        add(plannerName(provider: provider, model: model))
        if BrainLaunch.provider(named: provider).vendor == "ollama" { add(localServer(baseURL: localBaseURL)) }
        if !voiceLocal, let live = liveProvider, let vendor = live.split(separator: ":").first {
            add(company(vendor: String(vendor)))
        }
        add(deciderCompany(decider))
        if openAIKey { add("OpenAI") }
        brainSpecs.forEach { add(recipient(spec: $0, baseURL: baseURL)) }
        return out
    }

    /// A self-hosted server off this Mac ("the vLLM server at gpu-box.lan");
    /// nil for no address (the brain's default, on this Mac) or a loopback one.
    static func remoteServer(baseURL: String?, label: String) -> String? {
        guard let raw = baseURL?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else { return nil }
        guard let host = URL(string: raw)?.host, !host.isEmpty else { return "the \(label) server at \(raw)" }
        return isLoopback(host: host) ? nil : "the \(label) server at \(host)"
    }

    /// The company a decider (the safety check, `decider` in the brain's
    /// config) sends the proposed action, the task and the newest frame to.
    /// nil for the offline and self-hosted checkers, and for OpenAI Decisions
    /// (the default): it runs only with the OpenAI key, which already names
    /// OpenAI. `structured:<provider>` is named by that provider's company
    /// (`structured:pi:<model>` by the Pi model's, as `piCompany` names it).
    public static func deciderCompany(_ spec: String?) -> String? {
        guard let spec, !spec.trimmingCharacters(in: specBlanks).isEmpty else { return nil }
        let (vendor, rest) = vendorAndRest(spec)  // split as `recipient(spec:)` splits it
        switch vendor {
        case "gemini-decision", "gemini": return "Google"  // gemini:gemini-decision-2 too
        case "jev", "typesafe": return rest.trimmingCharacters(in: specBlanks).hasPrefix("openrouter:") ? "OpenRouter" : "TypeSafe"
        case "structured":
            let (inner, model) = vendorAndRest(rest)
            if inner == PiAgent.vendor { return piCompany(model: model) }  // untrimmed, as for `pi:` itself
            return inner == "openai" ? nil : company(vendor: inner)
        default: return nil  // local, heuristic, none, fake, nemotron, openai and its aliases
        }
    }

    /// The decider the brain the app starts will use: FREEFALL_DECIDER,
    /// else the top-level `decider` in the brain's config file. nil when
    /// neither is set (the brain's default, OpenAI Decisions).
    public static func deciderSpec(env: [String: String], configText: String?) -> String? {
        if let v = env["FREEFALL_DECIDER"], !v.isEmpty { return v }
        return configValue(section: "", key: "decider", configText: configText)
    }

    /// One `key = "value"` of the brain's TOML config, in `section` ("" is the
    /// top level); a dotted `section.key` at the top level counts too.
    static func configValue(section wanted: String, key wantedKey: String, configText: String?) -> String? {
        guard let text = configText else { return nil }
        var section = ""
        for raw in text.split(separator: "\n", omittingEmptySubsequences: false) {
            let line = raw.split(separator: "#", maxSplits: 1, omittingEmptySubsequences: false).first.map(String.init) ?? ""
            let t = line.trimmingCharacters(in: .whitespaces)
            if t.hasPrefix("[") { section = t.trimmingCharacters(in: CharacterSet(charactersIn: "[] ")); continue }
            guard let eq = t.firstIndex(of: "=") else { continue }
            let key = t[..<eq].trimmingCharacters(in: .whitespaces).replacingOccurrences(of: "\"", with: "")
            let value = t[t.index(after: eq)...].trimmingCharacters(in: .whitespaces)
                .trimmingCharacters(in: CharacterSet(charactersIn: "\"'"))
            let dotted = wanted.isEmpty ? wantedKey : "\(wanted).\(wantedKey)"
            if (section == wanted && key == wantedKey) || (section.isEmpty && key == dotted) {
                return value.isEmpty ? nil : value
            }
        }
        return nil
    }

    /// True for localhost and loopback addresses (127.0.0.0/8, ::1), the same
    /// rule the brain uses; any other name may resolve off this Mac.
    public static func isLoopback(host: String) -> Bool {
        let h = host.lowercased().trimmingCharacters(in: CharacterSet(charactersIn: "[]"))
        if h == "localhost" || h == "::1" || h == "0:0:0:0:0:0:0:1" { return true }
        let parts = h.split(separator: ".", omittingEmptySubsequences: false)
        return parts.count == 4 && parts[0] == "127" && parts.allSatisfy { UInt8($0) != nil }
    }

    /// The Local model's server when it is not on this Mac ("the Ollama
    /// server at gpu-box.lan"); nil for the default or a loopback address.
    public static func localServer(baseURL: String?) -> String? {
        remoteServer(baseURL: baseURL, label: "Ollama")
    }

    /// The Ollama base URL the brain the app starts will use: the
    /// FREEFALL_OLLAMA_BASE_URL variable, else `ollama` under
    /// `[base_urls]` (or `base_urls.ollama`) in the brain's config file.
    public static func ollamaBaseURL(env: [String: String], configText: String?) -> String? {
        baseURL(vendor: "ollama", env: env, configText: configText)
    }

    /// A vendor's base URL as the brain the app starts will read it
    /// (`Config.base_url_unchecked`): FREEFALL_<VENDOR>_BASE_URL, else
    /// `<vendor>` under `[base_urls]` (or `base_urls.<vendor>`) in the config
    /// file. nil when neither is set (the brain's default).
    public static func baseURL(vendor: String, env: [String: String], configText: String?) -> String? {
        let name = "FREEFALL_\(vendor.uppercased().replacingOccurrences(of: "-", with: "_"))_BASE_URL"
        if let v = env[name], !v.isEmpty { return v }
        return configValue(section: "base_urls", key: vendor, configText: configText)
    }

    /// "OpenAI", "OpenAI and Google", "OpenRouter, Google and OpenAI".
    public static func list(_ names: [String]) -> String {
        switch names.count {
        case 0: return ""
        case 1: return names[0]
        default: return names.dropLast().joined(separator: ", ") + " and " + names[names.count - 1]
        }
    }

    /// The first-run screen, shown once before any frame is sent. With
    /// `voiceLocal`, speech becomes text on this Mac and the voice is not sent.
    /// With memory on (the default) it also says what memory sends.
    public static func firstRun(recipients: [String], voiceLocal: Bool = false, memoryOn: Bool = false) -> String {
        guard !recipients.isEmpty else {
            let base = "Freefall reads your screen, your voice and the text of the app you are using on this Mac only, while it is running."
            return memoryOn ? base + " " + memoryLocal : base
        }
        let base = voiceLocal
            ? "Freefall sends your screen and the text of the app you are using to \(list(recipients)), while it is running. Your voice stays on this Mac."
            : "Freefall sends your screen, your voice and the text of the app you are using to \(list(recipients)), while it is running."
        return memoryOn ? base + " " + memorySent : base
    }

    static let voiceStays = "; your voice stays on this Mac"

    /// Push to talk's last speech path (FreefallClient/OnDeviceSpeech.swift),
    /// shown under the first-run text: it sends nothing, so it adds no company.
    public static let onDeviceSpeech =
        "If your speech setting cannot turn a push to talk into text, Apple's speech recognition does it on this Mac. Nothing is sent for that."

    /// Who receives per-app notes: the planner only (they go into its prompt),
    /// named as in `recipients`; for the Local model, its server when that is
    /// not on this Mac. nil: they stay on this Mac.
    public static func notesRecipient(provider: String, model: String?, localBaseURL: String?) -> String? {
        if BrainLaunch.provider(named: provider).vendor == "ollama" { return localServer(baseURL: localBaseURL) }
        return plannerName(provider: provider, model: model)
    }

    /// Per-app notes (Settings > Privacy), in "What leaves your Mac" and the notes section.
    public static func appNotesLine(recipient: String?) -> String {
        guard let recipient else {
            return "Notes for one app stay on this Mac: the model you picked runs here."
        }
        return "Notes for one app go to \(recipient) with requests while that app is the one Freefall works in or the one in front."
    }

    /// Memory (Settings > Privacy), when the model is remote.
    public static let memorySent = "Memory is on: your requests also carry a short list of your recent tasks and stated preferences, kept only on this Mac in ~/.freefall."
    /// Memory with a model on this Mac: nothing leaves it.
    public static let memoryLocal = "Memory is on: your recent tasks and stated preferences stay on this Mac in ~/.freefall."

    /// The first-run screen for the current setup. The Live model's company
    /// is named only while Live is on: with Live off nothing goes to it, so
    /// the Demo model with Live off and no OpenAI key stays on this Mac.
    /// Turning Live on later asks again with it named (`Consent`).
    public static func firstRun(provider: String, model: String?, liveProvider: String, liveOn: Bool,
                                openAIKey: Bool, localBaseURL: String? = nil, voiceLocal: Bool = false,
                                memoryOn: Bool = false, decider: String? = nil) -> String {
        firstRun(recipients: recipients(provider: provider, model: model, liveProvider: liveOn ? liveProvider : nil,
                                        openAIKey: openAIKey, localBaseURL: localBaseURL, voiceLocal: voiceLocal,
                                        decider: decider),
                 voiceLocal: voiceLocal, memoryOn: memoryOn)
    }

    /// What the user agreed to: the set of companies named in the disclosure
    /// they accepted (nil before the first acceptance). Turning Live on or
    /// switching the model can add a company; nothing goes to it until the
    /// user accepts a disclosure that names it.
    public struct Consent: Equatable, Sendable {
        public private(set) var accepted: Set<String>?

        public init(accepted: Set<String>? = nil) { self.accepted = accepted }

        /// Companies in `recipients` not accepted yet (all of them before the
        /// first acceptance), in the order given.
        public func unaccepted(_ recipients: [String]) -> [String] {
            recipients.filter { !(accepted ?? []).contains($0) }
        }

        /// True when the disclosure was accepted once and covers everyone in
        /// `recipients`. An empty list (everything stays on this Mac) still
        /// needs the first acceptance.
        public func covers(_ recipients: [String]) -> Bool {
            accepted != nil && unaccepted(recipients).isEmpty
        }

        /// "I understand": the accepted set grows to include `recipients`.
        public mutating func accept(_ recipients: [String]) {
            accepted = (accepted ?? []).union(recipients)
        }

        /// The stored form (sorted names), nil before the first acceptance.
        public var stored: [String]? { accepted.map { $0.sorted() } }

        /// From UserDefaults. `legacyAccepted` is the old plain flag: an
        /// install that accepted before the set existed agreed to what that
        /// screen named, `legacyRecipients`.
        public static func load(stored: [String]?, legacyAccepted: Bool, legacyRecipients: () -> [String]) -> Consent {
            if let stored { return Consent(accepted: Set(stored)) }
            return legacyAccepted ? Consent(accepted: Set(legacyRecipients())) : Consent()
        }
    }

    /// The extra line when the disclosure is shown again: who is new.
    public static func newRecipientsLine(_ new: [String]) -> String? {
        new.isEmpty ? nil : "New since you last agreed: \(list(new))."
    }

    /// The line under it, next to the Private mode link.
    public static let privateModeHint = "Private mode sends only the windows of one app you pick."

    /// The menu-bar line. While Freefall works on something (a task, push to
    /// talk, Live): "Screen → OpenAI", "Safari → OpenAI, Google". While idle
    /// frames stay with the brain on this Mac until you ask: "Shared with
    /// OpenAI when you ask".
    public static func menuBarTitle(capture: CaptureMode, targetApp: String?, recipients: [String], active: Bool = true) -> String {
        let app = targetApp.flatMap { $0.isEmpty ? nil : $0 }
        if capture == .app && app == nil { return "Private: no app picked" }
        if recipients.isEmpty { return "Stays on this Mac" }
        guard active else { return "Shared with \(list(recipients)) when you ask" }
        return "\(capture == .screen ? "Screen" : app ?? "") → \(recipients.joined(separator: ", "))"
    }

    /// The indicator sentence (tooltip, popover, Settings): what is sent, and
    /// to whom; while idle, that it is shared only when you ask.
    public static func indicator(capture: CaptureMode, targetApp: String?, recipients: [String], active: Bool = true,
                                 voiceLocal: Bool = false) -> String {
        let stays = voiceLocal ? voiceStays : ""
        switch capture {
        case .screen:
            if recipients.isEmpty { return "Your screen, voice and app text stay on this Mac" }
            if voiceLocal {
                return active ? "Sending your screen and app text to \(list(recipients))\(stays)"
                    : "Shared with \(list(recipients)) when you ask: your screen and app text\(stays)"
            }
            return active ? "Sending your screen, voice and app text to \(list(recipients))"
                : "Shared with \(list(recipients)) when you ask: your screen, voice and app text"
        case .app:
            guard let app = targetApp, !app.isEmpty else { return "Private mode: pick an app to share in Settings" }
            if recipients.isEmpty { return "Private: only \(app), and it stays on this Mac" }
            return active ? "Private: sending only \(app) to \(list(recipients))\(stays)"
                : "Private: \(app) only, shared with \(list(recipients)) when you ask\(stays)"
        }
    }
}
