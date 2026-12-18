import AppKit
import Foundation
import FreefallClient
import FreefallCore
import SwiftUI
import Testing
@testable import FreefallApp

/// "Use Pi" in Settings and onboarding, with Pi's answer stubbed: no Pi process runs.

@MainActor
private func piState(suite: String = "ai.freefall.app.pi-tests") -> AppState {
    KeychainStore.service = "ai.freefall.pi-tests"  // never the real keys
    let store = UserDefaults(suiteName: suite)!  // never the real settings
    store.removePersistentDomain(forName: suite)
    let s = AppState(store: store)
    s.keyIsSaved = { _ in false }
    s.checkPi = { (.missing, []) }  // no `pi` process in tests
    s.provider = "Anthropic"
    s.model = "claude-haiku-5-5"
    return s
}

/// What a Pi signed in to a ChatGPT plan and an OpenRouter key can use, in Pi's order.
private let signedInModels = ["openai-codex/gpt-6.1-terra", "openai-codex/gpt-6-luna", "openrouter/google/gemini-3.1-flash-lite"]

/// Waits, letting the main actor run, until `done` or two seconds pass.
@MainActor
private func settle(_ done: () -> Bool) async {
    let deadline = Date().addingTimeInterval(2)
    while !done(), Date() < deadline { try? await Task.sleep(nanoseconds: 5_000_000) }
}

@MainActor @Test func usePiStartsOnTheBestModelPiCanUseAndOffGoesBack() {
    let s = piState()
    s.usePiAnswer(.signedIn, models: signedInModels)
    s.setUsePi(true)
    #expect(s.usePi && s.model == "openai-codex/gpt-6-luna")
    #expect(s.providerSpec == "pi:openai-codex/gpt-6-luna")
    s.model = "openrouter/google/gemini-3.1-flash-lite"
    s.setUsePi(false)
    #expect(s.provider == "Anthropic" && s.model == "claude-haiku-5-5", "the provider and model from before")
    // From the Demo model, turning Pi off never goes back to Demo.
    s.useDemoModel()
    s.setUsePi(true)
    s.setUsePi(false)
    #expect(s.provider == ModelChoice.defaultProvider)
}

@MainActor @Test func choosingPiInOnboardingTurnsItOn() {
    let s = piState()
    s.usePiAnswer(.signedIn, models: ["openrouter/google/gemini-3.1-flash-lite"])
    s.chooseModel(PiAgent.providerName)
    #expect(s.provider == PiAgent.providerName && s.model == "openrouter/google/gemini-3.1-flash-lite")
    #expect(!s.providerPickedForMe)
    s.model = "openrouter/anthropic/claude-haiku-5.5"
    s.chooseModel(PiAgent.providerName)  // already on: nothing changes
    #expect(s.model == "openrouter/anthropic/claude-haiku-5.5")
    s.setUsePi(false)
    #expect(s.provider == "Anthropic")
}

@MainActor @Test func piKeepsTheModelInUseWhilePiStillListsIt() {
    let s = piState()
    #expect(s.piModel == PiAgent.defaultModel, "Pi not asked yet")
    s.usePiAnswer(.signedIn, models: signedInModels)
    #expect(s.startingModel(PiAgent.providerName) == "openai-codex/gpt-6-luna")
    #expect(s.startingModel("Gemini") == ModelChoice.preselectedModel(provider: "Gemini"))
    s.setUsePi(true)
    s.model = "openai-codex/gpt-6.1-terra"
    #expect(s.piModel == "openai-codex/gpt-6.1-terra")
    s.model = "openai-codex/typed-by-hand"
    #expect(s.piModel == "openai-codex/gpt-6-luna", "no longer listed: the best one Pi can use")
}

/// The agent card names who receives the screen with the model Pi would start on.
@MainActor @Test func thePiCardNamesTheCompanyOfItsModel() {
    let s = piState()
    s.usePiAnswer(.signedIn, models: ["openrouter/google/gemini-3.1-flash-lite"])
    #expect(OnboardingView(state: s).dataLine(PiAgent.providerName) == "Data goes to OpenRouter (Google model)")
    s.usePiAnswer(.signedIn, models: signedInModels)
    #expect(OnboardingView(state: s).dataLine(PiAgent.providerName) == "Data goes to OpenAI")
}

@MainActor @Test func piAnswersReachSettingsAndOnboardingsList() async {
    let s = piState()
    s.checkPi = { (.signedIn, ["openai-codex/gpt-6-luna"]) }
    s.agentAccounts = [.codex: .missing, .claude: .missing, .antigravity: .missing, .pi: .missing]
    s.checkPiAgent()
    #expect(s.piAccount == .checking && s.piAsked == 1)
    await settle { s.piAccount != .checking }
    #expect(s.piAccount == .signedIn && s.piModels == ["openai-codex/gpt-6-luna"])
    #expect(s.agentAccounts[.pi] == .signedIn)
    // Signed out later: the list empties, so the toggle cannot turn on.
    s.checkPi = { (.signedOut, []) }
    s.checkPiAgent()
    await settle { s.piAccount != .checking }
    #expect(s.piAccount == .signedOut && s.piModels.isEmpty && s.agentAccounts[.pi] == .signedOut)
}

/// "Check again" twice: an answer that comes after a newer check is dropped.
@MainActor @Test func onlyTheNewestPiAnswerCounts() async {
    let s = piState()
    s.checkPi = {
        try? await Task.sleep(nanoseconds: 300_000_000)
        return (.timedOut, [])
    }
    s.checkPiAgent()
    s.checkPi = { (.signedIn, ["openai-codex/gpt-6-luna"]) }
    s.checkPiAgent()
    await settle { s.piAccount != .checking }
    #expect(s.piAccount == .signedIn)
    try? await Task.sleep(nanoseconds: 500_000_000)  // the first answer has come back by now
    #expect(s.piAccount == .signedIn && s.piModels == ["openai-codex/gpt-6-luna"])
}

/// Both sign-in toggles used in turn never send each other back and forth:
/// each remembers what came before either of them, so turning the one in
/// use off goes back to the provider from before (#F6).
@MainActor @Test func theTwoSignInTogglesNeverBounceBetweenEachOther() {
    let s = piState()
    s.usePiAnswer(.signedIn, models: signedInModels)
    s.chatgptSignIn = .chatgpt
    s.setUsePi(true)  // Pi remembers Anthropic
    s.setUseChatGPTPlan(true)  // from Pi: the plan remembers Anthropic, not Pi
    s.setUsePi(true)  // from the plan: Pi remembers Anthropic, not the plan
    s.setUsePi(false)
    #expect(s.provider == "Anthropic" && s.model == "claude-haiku-5-5")
    s.setUseChatGPTPlan(false)  // not in use: nothing changes
    #expect(s.provider == "Anthropic")
    // The other way round.
    s.setUseChatGPTPlan(true)
    s.setUsePi(true)
    s.setUseChatGPTPlan(true)
    s.setUseChatGPTPlan(false)
    #expect(s.provider == "Anthropic" && s.model == "claude-haiku-5-5")
    s.setUsePi(false)
    #expect(s.provider == "Anthropic")
}

/// A ChatGPT plan picked for a new user (not through its toggle) remembers
/// nothing: turning Pi on and off goes back to that working plan, never to
/// the default provider with no key.
@MainActor @Test func turningPiOffGoesBackToAPlanPickedForANewUser() {
    let s = piState()
    s.usePiAnswer(.signedIn, models: signedInModels)
    s.provider = ChatGPTPlan.providerName  // as ModelChoice.firstWorking picks it
    s.model = "default"
    s.setUsePi(true)
    s.setUsePi(false)
    #expect(s.useChatGPTPlan && s.model == "default")
    s.setUseChatGPTPlan(false)  // the plan remembers nothing either: the default, never Pi again
    #expect(s.provider == ModelChoice.defaultProvider)
}

/// A toggle's memory counts only while its own marker says it turned the
/// provider in use on. Older versions wrote the ChatGPT toggle's memory
/// without the marker and never removed it, so a plan picked later from the
/// old provider list still had it: turning Pi on and off goes back to that
/// plan, and turning the plan off goes to the default, never to the stale
/// provider (#swift2-2).
@MainActor @Test func aToggleNeverTrustsAMemoryWithoutItsMarker() {
    let s = piState()
    s.usePiAnswer(.signedIn, models: signedInModels)
    s.provider = ChatGPTPlan.providerName  // picked in the old provider list
    s.model = "default"
    func legacy() {  // left by a turn-on long ago, with no marker
        s.defaults.set("Gemini", forKey: "providerBeforeChatGPT")
        s.defaults.set("gemini-3.1-flash-lite", forKey: "modelBeforeChatGPT")
    }
    legacy()
    s.setUsePi(true)
    #expect(s.defaults.string(forKey: "providerBeforePi") == ChatGPTPlan.providerName)
    s.setUsePi(false)
    #expect(s.useChatGPTPlan && s.model == "default", "the plan in use, not \(s.provider)")
    legacy()
    s.setUseChatGPTPlan(false)
    #expect(s.provider == ModelChoice.defaultProvider && s.provider != "Gemini")
}

/// A toggle sets its marker when it turns its provider on and forgets with
/// it once that provider is left, by its switch or any other way (the
/// provider list, the model offer), so a later turn-on never goes back to
/// an old provider.
@MainActor @Test func aToggleForgetsOnceItsProviderIsLeft() {
    let s = piState()
    s.usePiAnswer(.signedIn, models: signedInModels)
    let keys = ["piToggleOn", "providerBeforePi", "modelBeforePi", "chatgptToggleOn", "providerBeforeChatGPT", "modelBeforeChatGPT"]
    s.setUseChatGPTPlan(true)
    #expect(s.defaults.bool(forKey: "chatgptToggleOn") && s.defaults.string(forKey: "providerBeforeChatGPT") == "Anthropic")
    s.setUsePi(true)  // from the plan: Pi takes what the plan remembered, and the plan is off
    #expect(s.defaults.bool(forKey: "piToggleOn") && s.defaults.string(forKey: "providerBeforePi") == "Anthropic")
    #expect(keys.suffix(3).allSatisfy { s.defaults.object(forKey: $0) == nil })
    s.pickProvider("Gemini")  // Pi is off through the list, not its switch
    #expect(keys.allSatisfy { s.defaults.object(forKey: $0) == nil })
    s.setUseChatGPTPlan(true)
    s.setUseChatGPTPlan(false)
    #expect(s.provider == "Gemini" && keys.allSatisfy { s.defaults.object(forKey: $0) == nil })
}

/// Picking Pi or the ChatGPT plan in Settings' provider list goes through
/// the toggle, so turning it off goes back to the provider picked before (#F8).
@MainActor @Test func pickingASignInProviderInTheListRemembersTheOneBefore() {
    let s = piState()
    s.usePiAnswer(.signedIn, models: signedInModels)
    s.pickProvider("Gemini")
    s.setUsePi(true)
    s.setUsePi(false)  // remembers Gemini
    #expect(s.provider == "Gemini")
    s.pickProvider("OpenRouter")
    let openRouterModel = s.model
    #expect(openRouterModel == ModelChoice.preselectedModel(provider: "OpenRouter"))
    s.pickProvider(PiAgent.providerName)
    #expect(s.usePi && s.model == "openai-codex/gpt-6-luna")
    s.setUsePi(false)
    #expect(s.provider == "OpenRouter" && s.model == openRouterModel)
    s.pickProvider(ChatGPTPlan.providerName)
    #expect(s.useChatGPTPlan)
    s.setUseChatGPTPlan(false)
    #expect(s.provider == "OpenRouter" && s.model == openRouterModel)
}

/// Settings > Models has two "Check again" links: VoiceOver says which tool
/// each one asks (#F9).
@MainActor @Test func theTwoCheckAgainLinksSayWhichToolTheyAsk() {
    let s = piState()
    s.chatgptSignIn = .chatgpt  // no `codex` process in tests
    s.piAsked = 1  // the row does not ask Pi as it shows
    _ = NSApplication.shared
    OBAccessibilityLog.entries = []
    OBAccessibilityLog.recording = true
    defer { OBAccessibilityLog.recording = false }
    let r = ImageRenderer(content: VStack { ChatGPTPlanRow(state: s); PiAgentRow(state: s) }.frame(width: 520))
    r.scale = 0.25  // only the view bodies matter here, not the pixels
    #expect(r.cgImage != nil)
    let checks = OBAccessibilityLog.entries.filter { $0.label.hasPrefix("Check") }
    #expect(checks.map(\.label).sorted() == ["Check Pi again", "Check the ChatGPT plan again"])  // SwiftUI's order
    #expect(checks.allSatisfy { $0.control && ($0.hint ?? "").contains("command line tool again") })
}

/// Signed out: the row names the step in Terminal, and why Pi can work there
/// and still not here (a key only in the shell never reaches it).
@MainActor @Test func aSignedOutPiSaysWhyAShellKeyDoesNotCount() {
    #expect(OnboardingView.piSignInLine.contains(PiAgent.signInHint) && OnboardingView.piSignInLine.contains(PiAgent.shellKeyNote))
    let s = piState()
    s.model = "pi:openai-codex/gpt-6-luna"  // pasted as the brain spec
    s.provider = PiAgent.providerName
    #expect(PiAgentRow(state: s).modelInUse == "openai-codex/gpt-6-luna")
    #expect(s.providerSpec == "pi:openai-codex/gpt-6-luna")
    s.model = ""
    #expect(PiAgentRow(state: s).modelInUse == PiAgent.defaultModel)
}
