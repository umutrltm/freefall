import Foundation
import FreefallClient
import FreefallCore
import SwiftUI

/// "Use Pi" for Settings and onboarding. Off by default: it is on only while
/// the provider is Pi, which the user picks. The app only asks Pi for its
/// model list; the brain runs Pi itself (src/freefall/providers/pi.py).
extension AppState {
    var usePi: Bool { provider == PiAgent.providerName }

    func setUsePi(_ on: Bool) {
        guard on != usePi else { return }
        if on {
            let start = piModel
            rememberBefore(turningOn: .pi)
            provider = PiAgent.providerName
            model = start
        } else {
            // Never back to the Demo model: the user already chose a real one.
            let before = remembered(.pi)
            provider = ModelChoice.providerAfterPiOff(previous: before?.provider)
            model = (provider == before?.provider ? before?.model : nil) ?? ModelChoice.preselectedModel(provider: provider)
        }
        brainSettingsChanged()
    }

    /// Turning a sign-in toggle (Use Pi, Use my ChatGPT plan) on: it
    /// remembers the provider and model in use, or, while the other toggle's
    /// provider is in use because that toggle turned it on, what that toggle
    /// remembers. So turning one off never turns the other back on, and the
    /// two can never send each other back and forth. A plan picked for a new
    /// user, or by an older version, remembers nothing: then it is the one to
    /// go back to.
    func rememberBefore(turningOn toggle: SignInToggle) {
        let other = SignInToggle.all.first { $0.provider != toggle.provider }
        let earlier: (provider: String, model: String?) =
            other.flatMap { provider == $0.provider ? remembered($0) : nil } ?? (provider, model)
        defaults.set(earlier.provider, forKey: toggle.providerKey)
        defaults.set(earlier.model, forKey: toggle.modelKey)
        defaults.set(true, forKey: toggle.marker)
    }

    /// What `toggle` remembers to go back to, only while the provider in use
    /// is the one it turned on: its marker is set from its turn-on until its
    /// provider is left (`signInTogglesLeft`). Older versions wrote the
    /// memory without a marker and never removed it, so it may be left from
    /// an earlier turn-on and is never used.
    func remembered(_ toggle: SignInToggle) -> (provider: String, model: String?)? {
        guard defaults.bool(forKey: toggle.marker), let before = defaults.string(forKey: toggle.providerKey) else { return nil }
        return (before, defaults.string(forKey: toggle.modelKey))
    }

    /// The provider in use is now `inUse`: every sign-in toggle whose
    /// provider it is not is off, however that happened (its switch, the
    /// provider list, the model offer), and forgets what it remembered.
    func signInTogglesLeft(for inUse: String) {
        for toggle in SignInToggle.all where toggle.provider != inUse {
            for key in [toggle.marker, toggle.providerKey, toggle.modelKey] { defaults.removeObject(forKey: key) }
        }
    }

    /// The Pi model to use: the one in use while Pi is on and Pi still lists
    /// it, else the first preferred model Pi can use, else the first it lists,
    /// else `PiAgent.defaultModel` (Pi not asked yet). Never a Claude plan.
    var piModel: String {
        let inUse = BrainLaunch.launchModel(provider: PiAgent.providerName, model: model)
        if usePi, piModels.contains(inUse) { return inUse }
        return PiAgent.preferredModel(from: piModels) ?? PiAgent.defaultModel
    }

    /// The model a provider starts on when the user switches to it: for Pi
    /// one Pi can use, for the others the benchmark's pick.
    func startingModel(_ name: String) -> String {
        name == PiAgent.providerName ? piModel : ModelChoice.preselectedModel(provider: name)
    }

    /// Ask Pi which models it can use: Settings' "Check again", the Pi row
    /// the first time it shows, and onboarding's agent page. Only the newest
    /// answer is used.
    func checkPiAgent() {
        piAsked += 1
        let asked = piAsked, check = checkPi
        piAccount = .checking
        Task { @MainActor [weak self] in
            let (account, models) = await check()
            guard let self, self.piAsked == asked else { return }  // a newer check answers instead
            self.usePiAnswer(account, models: models)
        }
    }

    /// Pi's answer, also on onboarding's list while it shows one.
    func usePiAnswer(_ account: AgentAccount, models: [String]) {
        piAccount = account
        piModels = models
        if !agentAccounts.isEmpty { agentAccounts[.pi] = account }
    }

    /// `pi --list-models` off the main thread, as `AgentAccounts.checkPi` runs
    /// it: trimmed environment, the home folder, a 5 s deadline, and the Pi
    /// the brain the app starts runs (FREEFALL_PI_BIN, else `pi_bin` in its
    /// config file). Only the category and the usable model names come back;
    /// Pi's sign-in files are never opened.
    static func askPi() async -> (AgentAccount, [String]) {
        let env = ProcessInfo.processInfo.environment
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        return await withCheckedContinuation { answer in
            DispatchQueue.global(qos: .userInitiated).async {
                answer.resume(returning: AgentAccounts.checkPi(env: env, configText: Self.brainConfigText(), home: home,
                                                               nvmBins: Self.nvmBins(home: home)))
            }
        }
    }
}

/// A sign-in toggle (Use Pi, Use my ChatGPT plan) and its settings keys:
/// the marker it sets when it turns its provider on, and the provider and
/// model to go back to when it turns off.
struct SignInToggle {
    let provider: String
    let marker: String
    let providerKey: String
    let modelKey: String

    static let pi = SignInToggle(provider: PiAgent.providerName, marker: "piToggleOn",
                                 providerKey: "providerBeforePi", modelKey: "modelBeforePi")
    static let chatGPT = SignInToggle(provider: ChatGPTPlan.providerName, marker: "chatgptToggleOn",
                                      providerKey: "providerBeforeChatGPT", modelKey: "modelBeforeChatGPT")
    static let all = [pi, chatGPT]
}

/// The Pi row in Settings > Models: toggle, one-line explanation, what Pi
/// answered, and while Pi is on, the model to use from Pi's own list.
struct PiAgentRow: View {
    @ObservedObject var state: AppState

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Toggle(isOn: Binding(get: { state.usePi }, set: { state.setUsePi($0) })) {
                Text("Use Pi")
            }
            .disabled(!state.usePi && !state.piAccount.signedIn)
            .accessibilityHint(PiAgent.explainer)
            Text(PiAgent.explainer).font(T.callout).foregroundStyle(P.ink2)
                .fixedSize(horizontal: false, vertical: true)
            HStack(spacing: 6) {
                Image(systemName: state.piAccount.signedIn ? "checkmark.circle.fill" : "info.circle")
                    .foregroundStyle(state.piAccount.signedIn ? P.landed : P.ink3).font(.system(size: 11))
                Text(PiAgent.summary(state.piAccount)).font(T.caption).foregroundStyle(P.ink3)
                // The ChatGPT row has a "Check again" too: VoiceOver says which one this is.
                Button("Check again") { state.checkPiAgent() }.buttonStyle(LinkButton())
                    .obControl("Check Pi again", hint: "Asks the Pi command line tool again which models it can use")
            }
            if state.piAccount == .signedOut {
                Text(PiAgent.signInHint + " " + PiAgent.shellKeyNote).font(T.callout).foregroundStyle(P.ink2)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if state.usePi && !state.piModels.isEmpty {
                Picker("Pi model", selection: Binding(get: { modelInUse }, set: { use($0) })) {
                    ForEach(choices, id: \.self) { Text($0).font(T.mono).tag($0) }
                }
            }
        }
        .onAppear { if state.piAsked == 0 { state.checkPiAgent() } }
    }

    /// The model the brain gets, as `BrainLaunch.spec` gives it: the default
    /// when the model field is empty, and without a pasted `pi:`.
    var modelInUse: String { BrainLaunch.launchModel(provider: PiAgent.providerName, model: state.model) }

    /// Pi's list, plus the model in use when Pi does not list it (typed by
    /// hand, or no longer signed in), so the picker always shows it.
    var choices: [String] {
        state.piModels.contains(modelInUse) ? state.piModels : [modelInUse] + state.piModels
    }

    func use(_ model: String) {
        guard model != modelInUse else { return }
        state.model = model
        state.brainSettingsChanged()
    }
}
