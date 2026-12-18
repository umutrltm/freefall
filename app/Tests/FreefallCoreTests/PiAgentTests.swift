import Foundation
import Testing
@testable import FreefallCore

/// Pi as a model route and a sign-in on this Mac, with no Pi process: what its
/// model list means, which models Freefall may use, and the provider entry.
@Suite struct PiAgentTests {
    /// `pi --list-models` the way Pi prints it (list-models.js): each column
    /// padded to its widest cell and joined by two spaces, so rows end in spaces.
    static func table(_ rows: [[String]]) -> String {
        let all = [["provider", "model", "context", "max-out", "thinking", "images"]] + rows
        let widths = (0..<6).map { c in all.map { $0[c].count }.max() ?? 0 }
        return all.map { row in
            row.enumerated().map { $1.padding(toLength: widths[$0], withPad: " ", startingAt: 0) }.joined(separator: "  ")
        }.joined(separator: "\n") + "\n"
    }

    /// Signed in to a Claude plan, a ChatGPT plan and an OpenRouter key.
    static let signedIn = table([
        ["anthropic", "claude-haiku-5-5", "1M", "128K", "yes", "yes"],
        ["anthropic", "claude-opus-5-5", "1M", "128K", "yes", "yes"],
        ["claude-bridge", "claude-opus-5-5", "1M", "128K", "yes", "yes"],
        ["openai-codex", "gpt-6-luna", "272K", "128K", "yes", "yes"],
        ["openai-codex", "gpt-6.1-terra", "272K", "128K", "yes", "yes"],
        ["openrouter", "~recursive/flint-latest:free", "262.1K", "235.9K", "yes", "no"],
        ["openrouter", "anthropic/claude-haiku-5.5", "1M", "128K", "yes", "yes"],
        ["openrouter", "google/gemini-3.1-flash-lite", "1.0M", "65.5K", "yes", "yes"],
        ["openrouter", "google/gemma-4-26b-a4b-it:free", "262.1K", "32.8K", "yes", "yes"],
        ["openrouter", "liquid/lfm-3-1.7b:free", "262.1K", "8.2K", "no", "no"],
    ])

    @Test func usableModelsSeeTheScreenAndAreNeverAClaudePlan() {
        #expect(Self.signedIn.contains("yes   \n"), "rows end in spaces, as Pi pads them")
        let usable = ["openai-codex/gpt-6-luna", "openai-codex/gpt-6.1-terra", "openrouter/anthropic/claude-haiku-5.5",
                      "openrouter/google/gemini-3.1-flash-lite", "openrouter/google/gemma-4-26b-a4b-it:free"]
        #expect(PiAgent.usableModels(output: Self.signedIn) == usable)
        // The probe reads stdout and stderr together: warnings around the table change nothing.
        let noisy = "(node:4242) [DEP0040] DeprecationWarning: The `punycode` module is deprecated.\n" + Self.signedIn
            + "Warning: models.json could not be read\n"
        #expect(PiAgent.usableModels(output: noisy) == usable)
        #expect(PiAgent.usableModels(output: "No models available. Use /login or set an API key environment variable.\n").isEmpty)
        #expect(PiAgent.usableModels(output: "").isEmpty)
    }

    @Test func piAnswersBecomeACategory() {
        let codex = Self.table([["openai-codex", "gpt-6-luna", "272K", "128K", "yes", "yes"]])
        let claudeOnly = Self.table([["anthropic", "claude-haiku-5-5", "1M", "128K", "yes", "yes"],
                                     ["claude-bridge", "claude-opus-5-5", "1M", "128K", "yes", "yes"]])
        let textOnly = Self.table([["openrouter", "liquid/lfm-3-1.7b:free", "262.1K", "8.2K", "no", "no"]])
        #expect(PiAgent.classify(exitCode: 0, output: Self.signedIn) == .signedIn)
        #expect(PiAgent.classify(exitCode: 0, output: codex) == .signedIn)
        #expect(PiAgent.classify(exitCode: 0, output: claudeOnly) == .signedOut, "a Claude plan alone is not usable")
        #expect(PiAgent.classify(exitCode: 0, output: textOnly) == .signedOut, "the planner must see the screen")
        #expect(PiAgent.classify(exitCode: 0, output: Self.table([])) == .signedOut)
        #expect(PiAgent.classify(exitCode: 0, output: "No models available. Use /login or set an API key environment variable.\n")
                == .signedOut)
        // Node.js missing: Pi never ran, so nothing is known about its sign-in.
        #expect(PiAgent.classify(exitCode: 127, output: "env: node: No such file or directory\n") == .unknown)
        #expect(PiAgent.classify(exitCode: 0, output: "env: node: No such file or directory\n") == .unknown)
        #expect(PiAgent.classify(exitCode: 1, output: codex) == .unknown)
        #expect(PiAgent.classify(exitCode: 0, output: "") == .unknown)
        #expect(PiAgent.classify(exitCode: 0, output: "Usage: pi [options]\n") == .unknown)
    }

    @Test func aClaudePlanIsRefusedAndClaudeFromAnotherCompanyIsNot() {
        for p in ["anthropic", "Anthropic", " anthropic ", "claude-bridge", "claude"] { #expect(PiAgent.refusedProvider(p), "\(p)") }
        for p in ["openai-codex", "openrouter", "github-copilot", "amazon-bedrock", "google-vertex", "my-anthropic-proxy"] {
            #expect(!PiAgent.refusedProvider(p), "\(p)")
        }
    }

    @Test func theModelToStartOnIsTheBestOnePiCanUse() {
        #expect(PiAgent.preferredModel(from: PiAgent.usableModels(output: Self.signedIn)) == "openai-codex/gpt-6-luna")
        #expect(PiAgent.preferredModel(from: ["openrouter/google/gemini-3.1-flash-lite", "openrouter/openai/gpt-6-luna",
                                              "openrouter/anthropic/claude-haiku-5.5"]) == "openrouter/anthropic/claude-haiku-5.5")
        #expect(PiAgent.preferredModel(from: ["google/gemini-3.1-flash-lite", "openai/gpt-6-luna"]) == "openai/gpt-6-luna")
        #expect(PiAgent.preferredModel(from: ["xai/grok-5", "github-copilot/gpt-5"]) == "xai/grok-5", "none preferred: Pi's first")
        #expect(PiAgent.preferredModel(from: []) == nil)
        #expect(PiAgent.preferredModel(from: ["anthropic/claude-haiku-5-5", "gpt-6-luna"]) == nil, "never a Claude plan or a bare id")
        #expect(PiAgent.preferred.first == PiAgent.defaultModel)
        for m in PiAgent.preferred + [PiAgent.defaultModel] {
            #expect(PiAgent.providerAndModel(m).map { !PiAgent.refusedProvider($0.provider) } == true, "\(m)")
        }
    }

    @Test func aModelSplitsAtItsFirstSlash() {
        func split(_ m: String) -> String? { PiAgent.providerAndModel(m).map { "\($0.provider) | \($0.id)" } }
        #expect(split("openrouter/google/gemini-3.1-flash-lite:low") == "openrouter | google/gemini-3.1-flash-lite:low")
        #expect(split(" OpenAI-Codex/gpt-6-luna\n") == "openai-codex | gpt-6-luna")
        // Written as the brain spec: the same model (one `pi:`, any case, spaces around each part).
        #expect(split("pi:openai-codex/gpt-6-luna") == "openai-codex | gpt-6-luna")
        #expect(split(" PI: openrouter / google/x ") == "openrouter | google/x")
        #expect(split("pi:pi:openai-codex/x") == "pi:openai-codex | x", "one prefix only, as the brain drops one")
        // Only the provider is lowercased, and only A-Z; only ASCII spaces are trimmed, as the brain does.
        #expect(split("OPENAI-CODEX/GPT-X") == "openai-codex | GPT-X")
        #expect(split("\u{00A0}openai-codex/x") == "\u{00A0}openai-codex | x")
        for bad in ["", "gpt-6-luna", "/gpt-6-luna", "openai-codex/", "  ", "openai-codex/  ", "pi:", "pi:openai-codex"] {
            #expect(split(bad) == nil, "\(bad)")
        }
    }

    /// A custom provider in Pi's models.json can have capitals (`MockUpper`):
    /// Pi lists it as written and accepts it in any case, so it is offered as
    /// written. A Claude plan is refused in any case.
    @Test func aProviderWithCapitalsIsOfferedAsPiPrintsIt() {
        let out = Self.table([["MockUpper", "mock-vision", "128K", "16K", "no", "yes"],
                              ["Anthropic", "claude-haiku-5-5", "1M", "128K", "yes", "yes"],
                              ["Claude-Bridge", "claude-opus-5-5", "1M", "128K", "yes", "yes"]])
        #expect(PiAgent.usableModels(output: out) == ["MockUpper/mock-vision"])
        #expect(PiAgent.classify(exitCode: 0, output: out) == .signedIn)
        #expect(PiAgent.classify(exitCode: 0, output: Self.table([["ANTHROPIC", "claude-haiku-5-5", "1M", "128K", "yes", "yes"]]))
                == .signedOut)
        #expect(PiAgent.preferredModel(from: PiAgent.usableModels(output: out)) == "MockUpper/mock-vision")
        #expect(BrainLaunch.spec(provider: PiAgent.providerName, model: "MockUpper/mock-vision") == "pi:MockUpper/mock-vision")
        #expect(Disclosure.piCompany(model: "MockUpper/mock-vision") == "mockupper")
    }

    /// A route with no key: off unless picked, never scripted, and no Pi
    /// credential reaches the brain (the brain runs Pi, which keeps its own).
    @Test func providerIsKeyFreeNotScriptedAndNotTheDefault() {
        let p = BrainLaunch.provider(named: PiAgent.providerName)
        #expect(p.name == "Pi" && p.vendor == "pi" && p.keyAccount == nil && !p.scripted)
        #expect(BrainLaunch.spec(provider: p.name, model: "") == "pi:openai-codex/gpt-6-luna")
        #expect(BrainLaunch.spec(provider: p.name, model: " openrouter/google/gemini-3.1-flash-lite:low ")
                == "pi:openrouter/google/gemini-3.1-flash-lite:low")
        #expect(BrainLaunch.providers[0].name != PiAgent.providerName)
        let names = BrainLaunch.providers.map(\.name)
        #expect(names.firstIndex(of: PiAgent.providerName) == names.firstIndex(of: ChatGPTPlan.providerName).map { $0 + 1 })
        #expect(names.last == "Demo")
        #expect(!BrainLaunch.keyAccounts.contains { $0.hasPrefix("PI_") })
        #expect(BrainLaunch.brainKeyAccounts(provider: p.name, liveProvider: "gemini-live:x") == ["GEMINI_API_KEY", "OPENAI_API_KEY"])
        #expect(BrainLaunch.effectiveMode(requested: .background, provider: p.name, driveConsent: false) == .background)
        #expect(!ModelChoice.needsRealModel(provider: p.name, keySaved: { _ in false }))
        #expect(ModelChoice.offer(provider: p.name, chatgpt: .missing, keySaved: { _ in false }) == nil)
    }

    @Test func theWordsNameTheBoundary() {
        #expect(PiAgent.explainer.contains("never reads its sign-in files") && PiAgent.explainer.contains("Not a Claude plan"))
        #expect(PiAgent.signInHint == "In Terminal run pi and type /login.")
        // Pi in Terminal also takes a key from the shell, which never reaches the Pi Freefall runs.
        #expect(PiAgent.shellKeyNote.contains("only in your shell") && !PiAgent.shellKeyNote.lowercased().contains("api key"))
        for a in [AgentAccount.checking, .missing, .signedIn, .apiKeyOnly, .signedOut, .unknown, .timedOut] {
            #expect(!PiAgent.summary(a).isEmpty && !PiAgent.summary(a).contains("sk-"))
        }
        #expect(PiAgent.summary(.missing).contains("pi.dev") && PiAgent.summary(.unknown).contains("Node.js 22.19"))
    }
}
