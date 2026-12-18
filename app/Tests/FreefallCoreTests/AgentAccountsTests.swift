import Foundation
import Testing
@testable import FreefallCore

/// "Signed in on this Mac" with fake CLIs in a throwaway home folder. No real
/// codex, claude, agy or pi is ever run: only executables under that folder are trusted.
@Suite struct AgentAccountsTests {
    let root: String
    let bin: String

    init() throws {
        root = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent("ffagents-\(UUID().uuidString)")
            .resolvingSymlinksInPath().path
        bin = root + "/.local/bin"
        try FileManager.default.createDirectory(atPath: bin, withIntermediateDirectories: true)
    }

    /// A fake CLI. It is run once first (`--ff-warm`, which exits at once): the
    /// first run of a new file can take seconds while macOS checks it on a busy
    /// machine, which must not count against the deadlines under test.
    func fake(_ name: String, _ script: String, in folder: String? = nil) throws {
        let dir = folder ?? bin
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        let path = dir + "/" + name
        try ("#!/bin/sh\n[ \"$1\" = --ff-warm ] && exit 0\n" + script + "\n").write(toFile: path, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: path)
        _ = CLIProbe.run(path, ["--ff-warm"], environment: [:], directory: root, timeout: 30)
    }

    /// Only the fake folder: a real CLI in /opt/homebrew/bin is never found.
    var onlyFakes: @Sendable (String) -> Bool {
        let root = self.root
        return { $0.hasPrefix(root) && ChatGPTPlan.trustedExecutable($0) }
    }

    func detect(timeout: TimeInterval = 3, env extra: [String: String] = [:]) -> [AgentCLI: AgentAccount] {
        var env = ["HOME": root, "PATH": ""]
        env.merge(extra) { $1 }
        return AgentAccounts.detect(env: env, home: root, timeout: timeout, isTrusted: onlyFakes)
    }

    /// Pi's model list (`pi --list-models`), answered only to the exact status command.
    func fakePi(_ rows: [String]) throws {
        let table = ["provider      model                         context  max-out  thinking  images"] + rows
        try fake("pi", "[ \"$*\" = \"--list-models --offline --no-extensions --no-approve\" ] || exit 9\n"
                 + table.map { "echo '\($0)'" }.joined(separator: "\n"))
    }

    @Test func signedInSignedOutAndMissing() throws {
        try fake("codex", #"[ "$1 $2" = "login status" ] && echo "Logged in using ChatGPT" && exit 0; exit 9"#)
        try fake("claude", #"[ "$1 $2" = "auth status" ] || exit 9; echo '{"loggedIn": false, "authMethod": "none"}'"#)
        // agy missing: no file. Pi has only a text model, which cannot see the screen.
        try fakePi(["openrouter    liquid/lfm-3-1.7b:free        262.1K   8.2K     no        no    "])
        let found = detect()
        #expect(found[.codex] == .signedIn)
        #expect(found[.claude] == .signedOut)
        #expect(found[.antigravity] == .missing)
        #expect(found[.pi] == .signedOut)
        #expect(AgentAccounts.signedIn(found) == [.codex])
    }

    @Test func everyStatusCommandAndItsAnswer() throws {
        try fake("codex", #"echo "Logged in using an API key - sk-***"; exit 0"#)
        try fake("claude", #"[ "$1 $2" = "auth status" ] || exit 9; echo '{"loggedIn": true, "subscriptionType": "max"}'"#)
        try fake("agy", #"[ "$1 $2" = "login --status" ] && exit 0; exit 1"#)
        try fakePi(["openai-codex  gpt-6-luna                    272K     128K     yes       yes   "])
        let found = detect()
        #expect(found[.codex] == .apiKeyOnly)
        #expect(found[.claude] == .signedIn)
        #expect(found[.antigravity] == .signedIn)
        #expect(found[.pi] == .signedIn)
        #expect(AgentAccounts.signedIn(found) == [.claude, .antigravity, .pi])
    }

    @Test func aHangingCLITimesOutAndDoesNotHoldUpTheOthers() throws {
        try fake("codex", "exec sleep 30")
        // A child that keeps the output pipe open after its parent is stopped.
        try fake("claude", "sleep 30 &\nwait")
        try fake("agy", "exit 0")
        try fake("pi", "exec sleep 30")
        let start = Date()
        let found = detect(timeout: 2)
        let took = Date().timeIntervalSince(start)
        #expect(found[.codex] == .timedOut)
        #expect(found[.claude] == .timedOut)
        #expect(found[.antigravity] == .signedIn)
        #expect(found[.pi] == .timedOut)
        #expect(took < 5, "probes ran one after another or waited past the deadline: \(took) s")
    }

    /// Pi lists its models offline, with no key and no sign-in token, and only
    /// the models Freefall may use come back: none without images.
    @Test func piListsItsModelsOfflineWithNoKeys() throws {
        // NODE_EXTRA_CA_CERTS (a certificate file's path) is kept, as the brain
        // keeps it for Pi behind a proxy that re-signs TLS; NODE_OPTIONS never is.
        try fake("pi", """
            [ "$*" = "--list-models --offline --no-extensions --no-approve" ] || exit 9
            [ "$PI_OFFLINE:$PI_SKIP_VERSION_CHECK" = "1:1" ] || exit 8
            [ -z "$ANTHROPIC_API_KEY$OPENAI_API_KEY$CLAUDE_CODE_OAUTH_TOKEN$FREEFALL_APP_KEYS$NODE_OPTIONS" ] || exit 3
            [ "$PI_CODING_AGENT_DIR" = "$HOME/agent" ] || exit 7
            [ "$NODE_EXTRA_CA_CERTS" = "$HOME/corp-ca.pem" ] || exit 6
            echo 'provider    model                         context  max-out  thinking  images'
            echo 'anthropic   claude-haiku-5-5              1M       128K     yes       yes   '
            echo 'openrouter  google/gemini-3.1-flash-lite  1.0M     65.5K    yes       yes   '
            echo 'openrouter  liquid/lfm-3-1.7b:free        262.1K   8.2K     no        no    '
            """)
        let env = ["HOME": root, "PATH": "", "ANTHROPIC_API_KEY": "sk-test", "OPENAI_API_KEY": "sk-test",
                   "CLAUDE_CODE_OAUTH_TOKEN": "token-test", "FREEFALL_APP_KEYS": "OPENAI_API_KEY",
                   "PI_CODING_AGENT_DIR": root + "/agent", "NODE_EXTRA_CA_CERTS": root + "/corp-ca.pem",
                   "NODE_OPTIONS": "--require " + root + "/hook.js"]
        let (account, models) = AgentAccounts.checkPi(env: env, home: root, timeout: 3, isTrusted: onlyFakes)
        #expect(account == .signedIn)
        #expect(models == ["anthropic/claude-haiku-5-5", "openrouter/google/gemini-3.1-flash-lite"])
        #expect(detect(env: env)[.pi] == .signedIn)  // the same answer, as a category only
        // Not signed in, not installed: no models at all.
        try fake("pi", "echo 'No models available. Use /login or set an API key environment variable.'")
        #expect(AgentAccounts.checkPi(env: env, home: root, timeout: 3, isTrusted: onlyFakes) == (.signedOut, []))
        #expect(AgentAccounts.checkPi(env: env, home: root, timeout: 3, isTrusted: { _ in false }) == (.missing, []))
    }

    /// The claude-bridge extension is the only one the probe loads, when Pi has it.
    @Test func theBridgesModelsAreListedToo() throws {
        let agent = root + "/agent", bridge = agent + "/npm/node_modules/pi-claude-bridge"
        let env = ["HOME": root, "PATH": "", "PI_CODING_AGENT_DIR": agent]
        #expect(PiAgent.bridgeArguments(env: env, home: root).isEmpty)
        try FileManager.default.createDirectory(atPath: bridge, withIntermediateDirectories: true)
        try "{}".write(toFile: bridge + "/package.json", atomically: true, encoding: .utf8)
        #expect(PiAgent.bridgeArguments(env: env, home: root) == ["-e", bridge])
        try fake("pi", """
            [ "$*" = "--list-models --offline --no-extensions --no-approve -e \(bridge)" ] || exit 9
            echo 'provider       model            context  max-out  thinking  images'
            echo 'claude-bridge  claude-opus-5-5  1M       128K     yes       yes   '
            """)
        #expect(AgentAccounts.checkPi(env: env, home: root, timeout: 3, isTrusted: onlyFakes)
                == (.signedIn, ["claude-bridge/claude-opus-5-5"]))
        try FileManager.default.setAttributes([.posixPermissions: 0o777], ofItemAtPath: bridge)
        #expect(PiAgent.bridgeArguments(env: env, home: root).isEmpty, "others may write to it: never loaded")
    }

    /// FREEFALL_PI_BIN, as the brain reads it: absolute and trusted, and nothing else is tried.
    @Test func anExplicitPiIsTheOnlyOneTried() throws {
        try fake("pi", "exit 0")
        #expect(AgentCLI.pi.explicitVariable == "FREEFALL_PI_BIN")
        #expect(detect(env: ["FREEFALL_PI_BIN": root + "/nowhere/pi"])[.pi] == .missing)
        #expect(detect(env: ["FREEFALL_PI_BIN": "pi"])[.pi] == .missing)
        #expect(detect(env: ["FREEFALL_PI_BIN": bin + "/pi"])[.pi] == .unknown)  // run: it answered no table
    }

    /// `pi_bin` in the brain's config file, as the brain and `freefall doctor`
    /// read it without FREEFALL_PI_BIN: the same absolute and trusted path,
    /// and nothing else is tried. So the app asks the Pi the brain runs, even
    /// one outside every searched folder, never another one it finds (#swift2-4).
    @Test func piBinInTheBrainsConfigIsThePiAsked() throws {
        let tools = root + "/opt/tools"  // not a searched folder
        try fake("pi", """
            [ "$*" = "--list-models --offline --no-extensions --no-approve" ] || exit 9
            echo 'provider      model       context  max-out  thinking  images'
            echo 'openai-codex  gpt-6-luna  272K     128K     yes       yes   '
            """, in: tools)
        try fake("pi", "echo 'No models available. Use /login or set an API key environment variable.'")  // ~/.local/bin
        let env = ["HOME": root, "PATH": ""]
        func ask(_ config: String?, _ extra: [String: String] = [:]) -> (AgentAccount, [String]) {
            AgentAccounts.checkPi(env: env.merging(extra) { $1 }, configText: config, home: root, timeout: 3, isTrusted: onlyFakes)
        }
        let config = "provider = \"pi:openai-codex/gpt-6-luna\"\npi_bin = \"\(tools)/pi\"  # Pi outside the usual folders\n"
        #expect(ask(config) == (.signedIn, ["openai-codex/gpt-6-luna"]))
        #expect(ask(nil).0 == .signedOut, "without it: the Pi in ~/.local/bin")
        #expect(ask("[base_urls]\npi_bin = \"\(tools)/pi\"\n").0 == .signedOut, "only the top level counts")
        // The variable wins over the file, as in the brain; an empty one means none, and the folders are searched.
        #expect(ask(config, ["FREEFALL_PI_BIN": bin + "/pi"]).0 == .signedOut)
        #expect(ask(config, ["FREEFALL_PI_BIN": ""]).0 == .signedOut)
        // The same rule as the variable: a relative or untrusted path finds nothing, and nothing else is tried.
        #expect(ask("pi_bin = \"pi\"\n") == (.missing, []))
        #expect(ask("pi_bin = '\(root)/nowhere/pi'\n") == (.missing, []))
        #expect(AgentCLI.codex.explicitPath(env: [:], configText: config) == nil, "pi_bin is Pi's only")
        // Without the blanks around it, as the brain reads it.
        #expect(AgentAccounts.find(.pi, path: "", home: root, explicit: " \(tools)/pi\t", isTrusted: onlyFakes) == tools + "/pi")
    }

    /// Never a command that prints or refreshes a credential, for any CLI.
    @Test func noStatusCommandTouchesACredential() {
        for cli in AgentCLI.allCases {
            #expect(!cli.statusArguments.contains { $0 == "--credentials" || $0.hasPrefix("print-") }, "\(cli)")
        }
        #expect(AgentCLI.pi.statusArguments == ["--list-models", "--offline", "--no-extensions", "--no-approve"])
        #expect(!AgentCLI.pi.statusArguments.contains("auth"))
    }

    /// Pi keeps off the network, and finds the Node.js its installer put in its
    /// data folder; Pi's own folders are on its PATH, as on the brain's.
    @Test func piGetsItsOwnEnvironment() {
        #expect(AgentCLI.pi.fixedEnvironment == ["PI_OFFLINE": "1", "PI_SKIP_VERSION_CHECK": "1"])
        #expect(AgentCLI.allCases.filter { !$0.fixedEnvironment.isEmpty } == [.pi])
        #expect(AgentCLI.pi.pathFolders(env: [:], home: "/h")
                == ["/h/.local/bin", "/h/.pi/agent/bin", "/h/.local/share/pi-node/current/bin"])
        #expect(AgentCLI.pi.pathFolders(env: ["XDG_DATA_HOME": "/d"], home: "/h")
                == ["/h/.local/bin", "/h/.pi/agent/bin", "/d/pi-node/current/bin"])
        #expect(AgentCLI.codex.pathFolders(env: [:], home: "/h").isEmpty)
        let env = ChatGPTPlan.childEnvironment(["HOME": "/h", "XDG_DATA_HOME": "/d"], codex: "/usr/local/bin/pi", home: "/h",
                                               extraFolders: AgentCLI.pi.pathFolders(env: ["XDG_DATA_HOME": "/d"], home: "/h"),
                                               isSafeFolder: { $0 != "/h/.bun/bin" })
        let path = (env["PATH"] ?? "").split(separator: ":").map(String.init)
        let system = path.firstIndex(of: "/usr/bin") ?? 0
        #expect(path.firstIndex(of: "/d/pi-node/current/bin").map { $0 < system } == true)
        #expect(path.firstIndex(of: "/h/.pi/agent/bin").map { $0 < system } == true)
        #expect(Set(path).count == path.count, "each folder once")
        #expect(env["XDG_DATA_HOME"] == nil, "kept only through configVariables")
        #expect(AgentAccounts.configVariables.contains("PI_CODING_AGENT_DIR") && AgentAccounts.configVariables.contains("XDG_DATA_HOME"))
        #expect(AgentAccounts.configVariables.contains("NODE_EXTRA_CA_CERTS") && !AgentAccounts.configVariables.contains("NODE_OPTIONS"))
    }

    /// The app looks for Pi where the brain does: Pi's installer keeps its
    /// launcher in ~/.pi/agent/bin, and the ~/.local/bin link can be missing.
    /// Then the app and the brain still agree that Pi is there (#F4, PD-2).
    @Test func aPiOnlyInItsOwnFolderIsFound() throws {
        let own = root + "/.pi/agent/bin"
        try fake("pi", """
            [ "$*" = "--list-models --offline --no-extensions --no-approve" ] || exit 9
            echo 'provider      model       context  max-out  thinking  images'
            echo 'openai-codex  gpt-6-luna  272K     128K     yes       yes   '
            """, in: own)
        #expect(!FileManager.default.fileExists(atPath: bin + "/pi"))
        #expect(AgentAccounts.find(.pi, path: "/usr/bin:/bin", home: root, isTrusted: onlyFakes) == own + "/pi")
        let env = ["HOME": root, "PATH": "/usr/bin:/bin:/usr/sbin:/sbin"]  // what an app opened from the Finder gets
        #expect(AgentAccounts.checkPi(env: env, home: root, timeout: 3, isTrusted: onlyFakes) == (.signedIn, ["openai-codex/gpt-6-luna"]))
        #expect(detect(env: env)[.pi] == .signedIn)
    }

    /// The brain's order (`_candidate_dirs` in src/freefall/providers/pi.py):
    /// ~/.local/bin, ~/.pi/agent/bin, the usual install folders, then PATH,
    /// each folder once. The other CLIs never look in Pi's folder.
    @Test func piIsLookedForInTheBrainsOrder() {
        var asked: [String] = []
        _ = AgentAccounts.find(.pi, path: "/somewhere:/opt/homebrew/bin", home: "/h", cwd: "/",
                               isTrusted: { asked.append($0); return false })
        #expect(Array(asked.prefix(3)) == ["/h/.local/bin/pi", "/h/.pi/agent/bin/pi", "/opt/homebrew/bin/pi"])
        #expect(asked.last == "/somewhere/pi" && Set(asked).count == asked.count)
        asked = []
        _ = AgentAccounts.find(.codex, path: nil, home: "/h", cwd: "/", isTrusted: { asked.append($0); return false })
        #expect(asked.first == "/h/.local/bin/codex" && !asked.contains { $0.contains("/.pi/") })
    }

    /// Pi's model list is the picker's list: with a few big providers signed
    /// in it runs past 64 KiB, sorted by provider, so the probe reads up to
    /// 1 MiB for Pi and the last provider's models are still offered (#F5).
    @Test func aModelListPast64KiBKeepsTheLastProvider() throws {
        let pad = String(repeating: "x", count: 60)
        try fake("pi", """
            echo 'provider    model  context  max-out  thinking  images'
            i=0
            while [ $i -lt 1000 ]; do echo "openrouter  vendor/model-$i-\(pad)  262.1K  8.2K  yes  yes"; i=$((i+1)); done
            echo 'zai  glm-4.6v  128K  16K  yes  yes'
            """)
        let (account, models) = AgentAccounts.checkPi(env: ["HOME": root, "PATH": ""], home: root, timeout: 5, isTrusted: onlyFakes)
        #expect(account == .signedIn)
        #expect(models.count == 1001 && models.last == "zai/glm-4.6v", "\(models.count) models, last \(models.last ?? "")")
        #expect(AgentCLI.pi.outputLimit == 1 << 20)
        #expect(AgentCLI.allCases.filter { $0 != .pi }.allSatisfy { $0.outputLimit == 64 * 1024 })
    }

    /// True once no process has this id (a stopped child is reaped by launchd soon after).
    func gone(_ pidFile: String, within seconds: Double = 8) -> Bool {
        guard let text = try? String(contentsOfFile: pidFile, encoding: .utf8),
              let pid = pid_t(text.trimmingCharacters(in: .whitespacesAndNewlines)) else { return false }
        let end = Date().addingTimeInterval(seconds)
        while Date() < end {
            if kill(pid, 0) != 0 && errno == ESRCH { return true }
            Thread.sleep(forTimeInterval: 0.05)
        }
        return false
    }

    @Test func aTimeoutStopsTheWholeProcessGroup() throws {
        let pidFile = root + "/child.pid"
        try fake("claude", "sleep 30 &\necho $! > \(pidFile)\nwait")
        var leader: pid_t = 0
        let r = CLIProbe.run(bin + "/claude", [], environment: ["PATH": "/usr/bin:/bin"], directory: root, timeout: 1,
                             onStart: { leader = $0 })
        #expect(r == nil)
        #expect(leader > 0 && getpgid(leader) == -1)  // the CLI itself is gone
        #expect(gone(pidFile), "the child the CLI left behind is still running")
    }

    @Test func aChildLeftBehindAfterANormalExitIsStoppedToo() throws {
        let pidFile = root + "/child.pid"
        try fake("codex", "sleep 30 &\necho $! > \(pidFile)\necho 'Logged in using ChatGPT'\nexit 0")
        let start = Date()
        let r = CLIProbe.run(bin + "/codex", ["login", "status"], environment: ["PATH": "/usr/bin:/bin"],
                             directory: root, timeout: 5)
        #expect(r?.exitCode == 0)
        #expect(r?.output.contains("Logged in using ChatGPT") == true)
        #expect(Date().timeIntervalSince(start) < 3)
        #expect(gone(pidFile))
    }

    @Test func exitCodesAndOutputComeBack() throws {
        try fake("agy", "echo out; echo err >&2; exit 7")
        let r = CLIProbe.run(bin + "/agy", [], environment: [:], directory: root, timeout: 5)
        #expect(r?.exitCode == 7)
        #expect(r?.output.contains("out") == true && r?.output.contains("err") == true)
        #expect(CLIProbe.run(root + "/missing", [], environment: [:], directory: root, timeout: 1) == nil)
    }

    @Test func theChildGetsNoKeysAndATrustedPath() throws {
        // Signed in only when no API key reached it and PATH has no relative folder.
        try fake("claude", #"[ -z "$ANTHROPIC_API_KEY$OPENAI_API_KEY" ] || exit 3; case ":$PATH:" in *:.:*) exit 4;; esac; echo '{"loggedIn":true}'"#)
        let found = detect(env: ["ANTHROPIC_API_KEY": "sk-test", "OPENAI_API_KEY": "sk-test", "PATH": ".:/usr/bin"])
        #expect(found[.claude] == .signedIn)
    }

    @Test func untrustedOrRelativeCandidatesAreNeverRun() throws {
        try fake("agy", "exit 0")
        try FileManager.default.setAttributes([.posixPermissions: 0o757], ofItemAtPath: bin)  // world-writable folder
        defer { try? FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: bin) }
        #expect(detect()[.antigravity] == .missing)
        // Relative and current-folder PATH entries are never even asked about.
        var asked: [String] = []
        _ = AgentAccounts.find(.antigravity, path: ".:bin:\(root)", home: "/nonexistent", cwd: root,
                               isTrusted: { asked.append($0); return false })
        #expect(asked.allSatisfy { $0.hasPrefix("/") })
        #expect(!asked.contains(root + "/agy"))
        // The usual install folders come before PATH.
        #expect(AgentAccounts.find(.antigravity, path: "/somewhere", home: "/nonexistent",
                                   isTrusted: { _ in true }) == "/nonexistent/.local/bin/agy")
    }

    @Test func classifyKeepsOnlyACategory() {
        #expect(AgentCLI.codex.classify(exitCode: 0, output: "Logged in using ChatGPT") == .signedIn)
        #expect(AgentCLI.codex.classify(exitCode: 1, output: "Not logged in") == .signedOut)
        #expect(AgentCLI.claude.classify(exitCode: 0, output: "warning\n{\"loggedIn\": true}\n") == .signedIn)
        #expect(AgentCLI.claude.classify(exitCode: 0, output: "not json") == .unknown)
        #expect(AgentCLI.claude.classify(exitCode: 1, output: "{\"loggedIn\": true}") == .signedOut)
        #expect(AgentCLI.antigravity.classify(exitCode: 2, output: "") == .signedOut)
        // Pi: its model list. A
        // missing Node.js (exit 127) says nothing about the sign-in.
        let header = "provider      model             context  max-out  thinking  images\n"
        #expect(AgentCLI.pi.classify(exitCode: 0, output: header + "openai-codex  gpt-6-luna        272K     128K     yes       yes\n")
                == .signedIn)
        #expect(AgentCLI.pi.classify(exitCode: 0, output: header + "anthropic     claude-haiku-5-5  1M       128K     yes       yes\n")
                == .signedIn)
        #expect(AgentCLI.pi.classify(exitCode: 0, output: "No models available. Use /login or set an API key environment variable.\n")
                == .signedOut)
        #expect(AgentCLI.pi.classify(exitCode: 127, output: "env: node: No such file or directory\n") == .unknown)
        #expect(AgentCLI.pi.classify(exitCode: 0, output: "env: node: No such file or directory\n") == .unknown)
        #expect(AgentCLI.pi.classify(exitCode: 1, output: header + "openai-codex  gpt-6-luna  272K  128K  yes  yes\n") == .unknown)
        #expect(AgentCLI.pi.classify(exitCode: 0, output: "Unknown option: --list-models\n") == .unknown)
    }

    @Test func claudeLeadsToAnAPIKeyNotItsPlan() {
        // Anthropic does not let other apps route requests through a Claude plan.
        #expect(AgentCLI.claude.route == .manual("Anthropic"))
        #expect(AgentCLI.codex.route == .provider(ChatGPTPlan.providerName))
        #expect(AgentCLI.antigravity.route == .manual("Gemini"))
        // Pi leads to any model it is signed in to.
        #expect(AgentCLI.pi.route == .provider(PiAgent.providerName))
        #expect(AgentCLI.pi.buttonTitle == "Use Pi")
        for cli in AgentCLI.allCases {
            if case .provider(let p) = cli.route { #expect(BrainLaunch.providers.contains { $0.name == p }) }
            if case .manual(let p) = cli.route { #expect(BrainLaunch.provider(named: p).keyAccount != nil) }
        }
    }
}
