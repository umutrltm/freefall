import Foundation

/// "Use Pi": the brain plans through the Pi coding agent (pi.dev) the user
/// installed and signed in to, so any model Pi is signed in to (a ChatGPT
/// plan through `openai-codex`, GitHub Copilot, an OpenRouter key kept in Pi)
/// can drive Freefall with no API key saved in Freefall. Pure logic here, so
/// it is testable: which models Pi lists, which of them Freefall may use, and
/// which company receives the screen for each.
///
/// Same boundary as `ChatGPTPlan`: Freefall never installs or downloads Pi,
/// never opens its sign-in files and never runs `pi auth`. It only runs `pi
/// --list-models`, a table of the models whose provider has a sign-in or a
/// key (never the sign-in itself), keeps the usable model names and drops the
/// rest. The brain runs Pi with no tools, extensions or session
/// (src/freefall/providers/pi.py), and every line it plans still goes through
/// the parser and the safety gate.
public enum PiAgent {
    /// The name in the provider list (BrainLaunch.providers) and in UserDefaults.
    public static let providerName = "Pi"
    /// The brain spec prefix: `pi:<provider>/<model id>`.
    public static let vendor = "pi"
    /// The model to start on before Pi's own list is known.
    public static let defaultModel = "openai-codex/gpt-6-luna"

    /// The one line shown next to the option.
    public static let explainer =
        "Any model your Pi is signed in to, through the Pi CLI. No API key. Freefall only runs Pi and never reads its sign-in files. Not a Claude plan: Anthropic lets only its own apps use one."

    /// Pi signs in only in a terminal (`/login` is interactive), so the app
    /// names the steps instead of running them.
    public static let signInHint = "In Terminal run pi and type /login."

    /// Why Pi can work in Terminal and still not be signed in for Freefall:
    /// Pi also takes a key from the shell (OPENROUTER_API_KEY and the like),
    /// and Freefall runs Pi with no key in its environment.
    public static let shellKeyNote = "A key exported only in your shell does not reach Pi when Freefall runs it."

    /// The models to start on, best first, when Pi can use them.
    public static let preferred = [
        "openai-codex/gpt-6-luna", "openai/gpt-6-luna", "google/gemini-3.1-flash-lite",
        "openrouter/anthropic/claude-haiku-5.5", "openrouter/openai/gpt-6-luna", "openrouter/google/gemini-3.1-flash-lite",
    ]

    /// One plain sentence for Settings: what `pi --list-models` answered.
    public static func summary(_ account: AgentAccount) -> String {
        switch account {
        case .checking: return "Checking for Pi"
        case .missing: return "Pi not found. Install it from pi.dev, then run pi in Terminal and type /login."
        case .signedIn: return "Pi found, signed in."
        case .signedOut, .apiKeyOnly: return "Pi found but not signed in to a model Freefall can use."
        case .unknown: return "Pi found; could not tell if it is signed in. Pi needs Node.js 22.19 or later."
        case .timedOut: return "Pi did not answer in time."
        }
    }

    /// Pi providers Freefall never uses: `anthropic` is a Claude Free, Pro,
    /// Max or Ultra sign-in in Pi, and a `claude*` provider (an extension
    /// such as claude-bridge) runs Claude Code. Anthropic's terms let only its
    /// own apps use a Claude plan. Claude models billed by another company
    /// (OpenRouter, GitHub Copilot) are not a Claude plan and are allowed.
    /// Same rule as the brain (src/freefall/providers/pi.py).
    public static func refusedProvider(_ provider: String) -> Bool {
        let p = provider.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return p == "anthropic" || p.hasPrefix("claude")
    }

    /// `openrouter/google/gemini-3.1-flash-lite` -> ("openrouter",
    /// "google/gemini-3.1-flash-lite"): the Pi provider id (ASCII lowercased)
    /// and everything after the first "/", each without the spaces around it.
    /// A model written as the brain spec (`pi:openai-codex/gpt-6-luna`) is the
    /// same model. Nil when either part is empty. The same rule as
    /// `pi_recipient` in src/freefall/config.py and clients/core/src/disclosure.rs
    /// (protocol/pi-disclosure-cases.json).
    public static func providerAndModel(_ model: String) -> (provider: String, id: String)? {
        let m = withoutSpecPrefix(model.trimmingCharacters(in: spaces)).unicodeScalars
        guard let slash = m.firstIndex(of: "/") else { return nil }
        let provider = asciiLowercased(String(Substring(m[..<slash])).trimmingCharacters(in: spaces))
        let id = String(Substring(m[m.index(after: slash)...])).trimmingCharacters(in: spaces)
        return provider.isEmpty || id.isEmpty ? nil : (provider, id)
    }

    /// `pi:openai-codex/gpt-6-luna` -> `openai-codex/gpt-6-luna`: one leading
    /// `pi:` (any case) and the spaces after it are dropped. The README and the
    /// brain's own errors write models as brain specs, so one pasted into the
    /// model field still means that model. Anything else comes back as it is.
    public static func withoutSpecPrefix(_ model: String) -> String {
        let head = Array(model.unicodeScalars.prefix(3))
        guard head.count == 3, head[0] == "p" || head[0] == "P", head[1] == "i" || head[1] == "I", head[2] == ":"
        else { return model }
        return String(Substring(model.unicodeScalars.dropFirst(3))).trimmingCharacters(in: spaces)
    }

    /// The only spaces trimmed around a Pi model, as the brain trims them:
    /// ASCII space, tab and line ends.
    static let spaces = CharacterSet(charactersIn: " \t\r\n")

    /// A-Z to a-z and nothing else, so a provider id is never matched through
    /// a look-alike letter (the brain accepts only ASCII provider ids).
    static func asciiLowercased(_ s: String) -> String {
        var out = String.UnicodeScalarView()
        for c in s.unicodeScalars { out.append(("A"..."Z").contains(c) ? Unicode.Scalar(c.value + 32)! : c) }
        return String(out)
    }

    // MARK: - `pi --list-models`

    /// One row of Pi's model table.
    struct Row: Equatable {
        let provider: String
        let id: String
        /// The model takes images: it can see the screen.
        let images: Bool

        var usable: Bool { images && !PiAgent.refusedProvider(provider) }
    }

    /// Each line of the output, split into its space-aligned columns.
    static func columns(_ output: String) -> [[String]] {
        output.split(whereSeparator: \.isNewline).map { $0.split(whereSeparator: \.isWhitespace).map(String.init) }
    }

    /// The rows of `pi --list-models`: six columns (provider, model, context,
    /// max-out, thinking, images), the last two yes or no. The header,
    /// warnings and "No models available" are not rows. A provider id is
    /// kept as Pi prints it: a custom one in models.json can have capitals
    /// (`MockUpper`), and Pi matches it in any case.
    static func rows(_ output: String) -> [Row] {
        columns(output).compactMap { f in
            guard f.count == 6, ["yes", "no"].contains(f[4]), ["yes", "no"].contains(f[5]),
                  f[0].range(of: #"^[A-Za-z0-9][A-Za-z0-9._-]*$"#, options: .regularExpression) != nil
            else { return nil }
            return Row(provider: f[0], id: f[1], images: f[5] == "yes")
        }
    }

    /// The table's header line is there (a table with no rows is still Pi's answer).
    static func hasHeader(_ output: String) -> Bool {
        columns(output).contains(["provider", "model", "context", "max-out", "thinking", "images"])
    }

    /// The models Freefall may use, as `provider/id` in Pi's order and as Pi
    /// prints them: rows that take images (the planner must see the screen)
    /// and whose provider is not refused, in any case.
    public static func usableModels(output: String) -> [String] {
        rows(output).filter(\.usable).map { "\($0.provider)/\($0.id)" }
    }

    /// The model to start on: the first of `preferred` that Pi can use, else
    /// the first it lists. Nil when it lists none Freefall may use.
    public static func preferredModel(from models: [String]) -> String? {
        let allowed = models.filter { providerAndModel($0).map { !refusedProvider($0.provider) } ?? false }
        return preferred.first(where: allowed.contains) ?? allowed.first
    }

    /// `pi --list-models` -> a category. The table holds model names only,
    /// never a sign-in; it is still dropped after this. Same rules as
    /// `_classify_pi` in src/freefall/accounts.py.
    public static func classify(exitCode: Int32, output: String) -> AgentAccount {
        // Exit 127 or "env: node": the launcher found no Node.js, so Pi never ran.
        if exitCode != 0 || output.contains("env: node") { return .unknown }
        let rows = rows(output)
        if rows.contains(where: \.usable) { return .signedIn }
        // Signed in only to refused or text-only models, or to none at all.
        if !rows.isEmpty || hasHeader(output) || output.contains("No models available") { return .signedOut }
        return .unknown
    }

    // MARK: - Who receives the screen

    /// The company behind each Pi provider id, and whether that provider
    /// also serves other companies' models: then the model's company is named
    /// too, as for OpenRouter ("OpenRouter (Google model)"). Read through
    /// `Disclosure.piCompany`; the brain (src/freefall/config.py) and the
    /// Linux client (clients/core/src/disclosure.rs) name every case of
    /// protocol/pi-disclosure-cases.json the same way.
    static let companies: [String: (name: String, routes: Bool)] = [
        "openai": ("OpenAI", false), "openai-codex": ("OpenAI", false),
        "anthropic": ("Anthropic", false),
        "google": ("Google", false), "google-ai-ultra": ("Google", false),
        "xai": ("xAI", false),
        "mistral": ("Mistral", false),
        "deepseek": ("DeepSeek", false),
        "meta": ("Meta", false),
        "moonshotai": ("Moonshot AI", false), "moonshotai-cn": ("Moonshot AI", false), "kimi-coding": ("Moonshot AI", false),
        "zai": ("Zhipu AI", false), "zai-coding-cn": ("Zhipu AI", false),
        "minimax": ("MiniMax", false), "minimax-cn": ("MiniMax", false),
        "qwen-token-plan": ("Alibaba Cloud", false), "qwen-token-plan-cn": ("Alibaba Cloud", false),
        "qwen-token-plan-individual": ("Alibaba Cloud", false), "qwen-token-plan-individual-cn": ("Alibaba Cloud", false),
        "xiaomi": ("Xiaomi", false), "xiaomi-token-plan-ams": ("Xiaomi", false), "xiaomi-token-plan-cn": ("Xiaomi", false),
        "xiaomi-token-plan-sgp": ("Xiaomi", false),
        "ant-ling": ("Ant Group", false),
        "groq": ("Groq", false),
        "cerebras": ("Cerebras", false),
        "openrouter": ("OpenRouter", true),
        "vercel-ai-gateway": ("Vercel", true),
        "cloudflare-ai-gateway": ("Cloudflare", true), "cloudflare-workers-ai": ("Cloudflare", true),
        "github-copilot": ("GitHub", true),
        "opencode": ("OpenCode", true), "opencode-go": ("OpenCode", true),
        "huggingface": ("Hugging Face", true),
        "together": ("Together AI", true),
        "fireworks": ("Fireworks AI", true),
        "nvidia": ("NVIDIA", true),
        "baseten": ("Baseten", true),
        "amazon-bedrock": ("Amazon", true),
        "azure": ("Microsoft", true),
        "google-vertex": ("Google", true),
        "radius": ("Radius", true),
        "typesafe": ("TypeSafe", true),
    ]
}
