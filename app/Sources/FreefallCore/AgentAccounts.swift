import Foundation

/// "Signed in on this Mac": which agent CLIs are installed and signed in,
/// found by running each CLI's own status command (for Pi, its model list,
/// which names only the models Pi has a sign-in or key for). Onboarding shows
/// these first, so a user with a plan already set up does not paste a key.
///
/// Same boundary as `ChatGPTPlan`: Freefall finds the CLI in the usual
/// install folders and absolute PATH folders, runs it only if `trustedExecutable`
/// passes, with a trimmed environment (no keys) and the home folder as working
/// folder. It never reads, copies or opens another tool's credential files or
/// tokens; the CLI keeps its own state. The status output is reduced to a
/// category and thrown away (it can hold an email address or a masked key);
/// from Pi's only the names of the models Freefall may use are kept.
/// The probes run at the same time, each with its own deadline.
public enum AgentCLI: String, CaseIterable, Sendable {
    case codex, claude, antigravity, pi

    /// The executable's file name.
    public var binary: String {
        switch self {
        case .codex: return "codex"
        case .claude: return "claude"
        case .antigravity: return "agy"
        case .pi: return "pi"
        }
    }

    /// The CLI's own sign-in check. Never a login, never an interactive prompt.
    public var statusArguments: [String] {
        switch self {
        case .codex: return ["login", "status"]
        case .claude: return ["auth", "status"]
        case .antigravity: return ["login", "--status"]
        // Pi's model list: only models whose provider has a sign-in or key,
        // never the sign-in itself. No network call, no extension, and no
        // project file from the working folder.
        case .pi: return ["--list-models", "--offline", "--no-extensions", "--no-approve"]
        }
    }

    /// What the account is called on the card.
    public var accountName: String {
        switch self {
        case .codex: return "ChatGPT"
        case .claude: return "Claude"
        case .antigravity: return "Antigravity"
        case .pi: return "Pi"
        }
    }

    /// An explicit path for this CLI (absolute; nothing else is tried).
    public var explicitVariable: String? {
        switch self {
        case .codex: return "FREEFALL_CODEX_BIN"
        case .pi: return "FREEFALL_PI_BIN"
        case .claude, .antigravity: return nil
        }
    }

    /// The explicit path the brain the app starts uses for this CLI, as
    /// src/freefall/config.py reads it: the variable when it is set (an empty
    /// one means none), else for Pi `pi_bin` at the top level of the brain's
    /// config file (`configText`). So the app asks the Pi the brain and
    /// `freefall doctor` run, even one outside every searched folder.
    public func explicitPath(env: [String: String], configText: String?) -> String? {
        guard let variable = explicitVariable else { return nil }
        if let set = env[variable] { return set }
        return self == .pi ? Disclosure.configValue(section: "", key: "pi_bin", configText: configText) : nil
    }

    /// Set for this CLI's status command. Pi's keep it off the network: no
    /// model catalog refresh and no version check when it starts.
    public var fixedEnvironment: [String: String] {
        self == .pi ? ["PI_OFFLINE": "1", "PI_SKIP_VERSION_CHECK": "1"] : [:]
    }

    /// Where this CLI's own installer puts it, searched before the usual
    /// install folders, in the brain's order (`_candidate_dirs` in
    /// src/freefall/providers/pi.py): Pi's installer keeps its launcher in
    /// ~/.pi/agent/bin and links it from ~/.local/bin, and a user may have
    /// only the first on PATH. So the app and the brain find the same Pi.
    public func ownFolders(home: String) -> [String] {
        self == .pi ? ["\(home)/.local/bin", "\(home)/.pi/agent/bin"] : []
    }

    /// PATH folders this CLI needs besides the usual install folders: its own
    /// install folders, as on the brain's Pi PATH, and for Pi a Node.js. Pi is
    /// a Node.js program (`#!/usr/bin/env node`) and a GUI app's PATH has no
    /// node: Pi's installer can put its own in the data folder. Each is used
    /// only when it exists and passes the trust rule.
    public func pathFolders(env: [String: String], home: String) -> [String] {
        guard self == .pi else { return [] }
        let data = env["XDG_DATA_HOME"].flatMap { $0.isEmpty ? nil : $0 } ?? "\(home)/.local/share"
        return ownFolders(home: home) + ["\(data)/pi-node/current/bin"]
    }

    /// How much of the status command's output is read. Pi's model list is
    /// the picker's list: hundreds of rows of about 100 bytes, sorted by
    /// provider, so a 64 KiB cut would drop every provider after it.
    public var outputLimit: Int { self == .pi ? 1 << 20 : 64 * 1024 }

    /// What the card's button does.
    public var route: AgentRoute {
        switch self {
        case .codex: return .provider(ChatGPTPlan.providerName)
        // Anthropic's terms do not let other apps route requests through a
        // Claude Free, Pro, Max or Ultra plan, so a signed-in Claude Code
        // leads to the Anthropic API key instead (docs/onboarding.md).
        case .claude: return .manual("Anthropic")
        // No Antigravity route yet; Gemini with a key is the nearest one.
        case .antigravity: return .manual("Gemini")
        // Any model Pi is signed in to except a Claude plan, for the same
        // reason: Pi's `anthropic` sign-in is never used (PiAgent.refusedProvider).
        case .pi: return .provider(PiAgent.providerName)
        }
    }

    /// The card's one line under "Signed in on this Mac".
    public var cardLine: String {
        switch self {
        case .codex: return "Your ChatGPT plan through the Codex CLI. No API key."
        case .claude: return "Anthropic lets only its own apps use a Claude plan. Add an Anthropic API key instead."
        case .antigravity: return "Freefall cannot use Antigravity yet. A Gemini API key works today."
        case .pi: return "Your Pi sign-ins, through the Pi CLI. No API key. Never a Claude plan."
        }
    }

    /// The card's button.
    public var buttonTitle: String {
        switch self {
        case .codex: return "Use ChatGPT"
        case .claude: return "Add Anthropic key"
        case .antigravity: return "Add Gemini key"
        case .pi: return "Use Pi"
        }
    }

    /// Status output -> a category. The text itself is never kept.
    public func classify(exitCode: Int32, output: String) -> AgentAccount {
        switch self {
        case .codex:
            switch ChatGPTPlan.classify(exitCode: exitCode, output: output) {
            case .chatgpt: return .signedIn
            case .apiKey: return .apiKeyOnly
            case .signedOut: return .signedOut
            default: return .unknown
            }
        case .claude:
            guard exitCode == 0 else { return .signedOut }
            // `claude auth status` prints JSON with a boolean loggedIn. Only that is read.
            guard let start = output.firstIndex(of: "{"), let end = output.lastIndex(of: "}"),
                  let data = String(output[start...end]).data(using: .utf8),
                  let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let loggedIn = obj["loggedIn"] as? Bool
            else { return .unknown }
            return loggedIn ? .signedIn : .signedOut
        case .antigravity:
            return exitCode == 0 ? .signedIn : .signedOut
        case .pi:
            return PiAgent.classify(exitCode: exitCode, output: output)
        }
    }
}

/// What the card's button does.
public enum AgentRoute: Equatable, Sendable {
    /// Switch to this provider now (no key needed).
    case provider(String)
    /// Open Configure manually with this provider's key field.
    case manual(String)
}

public enum AgentAccount: Equatable, Sendable {
    case checking, missing, signedIn, apiKeyOnly, signedOut, unknown, timedOut

    /// Shown under "Signed in on this Mac".
    public var signedIn: Bool { self == .signedIn }
}

/// Runs a short status command and keeps at most `limit` bytes of its output.
///
/// The CLI starts in a process group of its own (posix_spawn with
/// POSIX_SPAWN_SETPGROUP), so a timeout stops the whole group: a child it
/// left behind is stopped too, as `run_status` does in src/freefall/accounts.py.
/// No other descriptor of this app reaches it (POSIX_SPAWN_CLOEXEC_DEFAULT).
public enum CLIProbe {
    public struct Result: Equatable, Sendable {
        public var exitCode: Int32
        public var output: String
    }

    /// nil when it could not start or ran past `timeout` (its whole process
    /// group is then stopped). `onStart` gets the process id (tests).
    public static func run(_ executable: String, _ arguments: [String], environment: [String: String],
                           directory: String, timeout: TimeInterval, limit: Int = 64 * 1024,
                           onStart: (pid_t) -> Void = { _ in }) -> Result? {
        var fds: [Int32] = [-1, -1]
        guard pipe(&fds) == 0 else { return nil }
        let (readEnd, writeEnd) = (fds[0], fds[1])

        var actions: posix_spawn_file_actions_t?
        posix_spawn_file_actions_init(&actions)
        defer { posix_spawn_file_actions_destroy(&actions) }
        posix_spawn_file_actions_addopen(&actions, 0, "/dev/null", O_RDONLY, 0)
        posix_spawn_file_actions_adddup2(&actions, writeEnd, 1)
        posix_spawn_file_actions_adddup2(&actions, writeEnd, 2)
        posix_spawn_file_actions_addchdir_np(&actions, directory)

        var attr: posix_spawnattr_t?
        posix_spawnattr_init(&attr)
        defer { posix_spawnattr_destroy(&attr) }
        posix_spawnattr_setpgroup(&attr, 0)  // a new group led by the CLI
        var none = sigset_t(), all = sigset_t()
        sigemptyset(&none)
        sigfillset(&all)
        posix_spawnattr_setsigmask(&attr, &none)
        posix_spawnattr_setsigdefault(&attr, &all)
        posix_spawnattr_setflags(&attr, Int16(POSIX_SPAWN_SETPGROUP | POSIX_SPAWN_SETSIGMASK
                                                | POSIX_SPAWN_SETSIGDEF | POSIX_SPAWN_CLOEXEC_DEFAULT))

        let argv = ([executable] + arguments).map { strdup($0) } + [nil]
        let envp = environment.map { strdup("\($0.key)=\($0.value)") } + [nil]
        defer { (argv + envp).forEach { free($0) } }
        var pid: pid_t = 0
        let spawned = posix_spawn(&pid, executable, &actions, &attr, argv, envp)
        close(writeEnd)
        guard spawned == 0 else {
            close(readEnd)
            return nil
        }
        onStart(pid)

        // Read until EOF (every holder of the pipe gone), and wait for the exit, on their own threads.
        let lock = NSLock()
        var buffer = Data()
        let eof = DispatchSemaphore(value: 0), ended = DispatchSemaphore(value: 0)
        var status: Int32 = 0
        Thread.detachNewThread {
            var chunk = [UInt8](repeating: 0, count: 4096)
            while true {
                let n = read(readEnd, &chunk, chunk.count)
                if n > 0 {
                    lock.lock()
                    if buffer.count < limit { buffer.append(contentsOf: chunk[0..<min(n, limit - buffer.count)]) }
                    lock.unlock()
                } else if n < 0 && errno == EINTR {
                    continue
                } else {
                    break
                }
            }
            close(readEnd)
            eof.signal()
        }
        Thread.detachNewThread {
            var s: Int32 = 0
            while waitpid(pid, &s, 0) == -1 && errno == EINTR {}
            lock.lock()
            status = s
            lock.unlock()
            ended.signal()
        }

        if ended.wait(timeout: .now() + timeout) == .timedOut {
            stopGroup(pid, waitingFor: ended)
            _ = eof.wait(timeout: .now() + 1)
            return nil
        }
        // Exited. A child it left behind may still hold the pipe: give it a
        // moment, then stop the group so nothing stays running.
        if eof.wait(timeout: .now() + 0.3) == .timedOut {
            killpg(pid, SIGKILL)
            _ = eof.wait(timeout: .now() + 1)
        }
        lock.lock()
        defer { lock.unlock() }
        let exited = status & 0x7f == 0
        return Result(exitCode: exited ? (status >> 8) & 0xff : 128 + (status & 0x7f),
                      output: String(decoding: buffer, as: UTF8.self))
    }

    /// SIGKILL to the whole group while its leader is not reaped yet (so the
    /// group id cannot belong to anything else), then wait for the leader.
    static func stopGroup(_ pid: pid_t, waitingFor ended: DispatchSemaphore) {
        if killpg(pid, SIGKILL) != 0 { kill(pid, SIGKILL) }
        _ = ended.wait(timeout: .now() + 1)
    }
}

public enum AgentAccounts {
    /// Seconds each status command may take. A CLI that hangs (a network
    /// check, a prompt) becomes `.timedOut` and never holds up the others.
    public static let timeout: TimeInterval = 5

    /// The first trusted executable for `cli`, as `ChatGPTPlan.find` does for
    /// Codex: the CLI's own install folders first (Pi's), then the usual ones,
    /// then absolute PATH folders, each folder once.
    public static func find(_ cli: AgentCLI, path: String?, home: String, explicit: String? = nil,
                            nvmBins: [String] = [], cwd: String? = FileManager.default.currentDirectoryPath,
                            isTrusted: (String) -> Bool) -> String? {
        // Without the blanks around it, as the brain's `find_pi` reads it.
        if let explicit = explicit?.trimmingCharacters(in: Disclosure.specBlanks), !explicit.isEmpty {
            let p = (explicit as NSString).expandingTildeInPath
            return p.hasPrefix("/") && isTrusted(p) ? p : nil
        }
        var seen = Set<String>()
        for dir in cli.ownFolders(home: home) + ChatGPTPlan.candidateDirectories(home: home, nvmBins: nvmBins)
            + ChatGPTPlan.pathDirectories(path, cwd: cwd)
        where dir.hasPrefix("/") && seen.insert(dir).inserted {
            let candidate = (dir as NSString).appendingPathComponent(cli.binary)
            if isTrusted(candidate) { return candidate }
        }
        return nil
    }

    /// Environment variables a CLI keeps besides `ChatGPTPlan.childEnvironment`'s:
    /// where it keeps its own settings (Pi's launcher also finds its own
    /// Node.js through XDG_DATA_HOME), and the extra certificate file a
    /// Node.js CLI such as Pi trusts behind a proxy that re-signs TLS (a path,
    /// as `_CONFIG_VARS` in src/freefall/accounts.py keeps it). Never a key.
    static let configVariables = ["CLAUDE_CONFIG_DIR", "PI_CODING_AGENT_DIR", "XDG_DATA_HOME", "NODE_EXTRA_CA_CERTS"]

    /// What one status command gave.
    enum Reply: Equatable {
        case missing, timedOut
        case answered(CLIProbe.Result)
    }

    /// Find `cli` and run its status command with the trimmed environment.
    /// `configText`: the brain's config file, for an explicit `pi_bin`.
    static func ask(_ cli: AgentCLI, env: [String: String], configText: String?, home: String, nvmBins: [String],
                    timeout: TimeInterval, isTrusted: (String) -> Bool) -> Reply {
        let explicit = cli.explicitPath(env: env, configText: configText)
        guard let exe = find(cli, path: env["PATH"], home: home, explicit: explicit, nvmBins: nvmBins, isTrusted: isTrusted)
        else { return .missing }
        var child = ChatGPTPlan.childEnvironment(env, codex: exe, home: home, nvmBins: nvmBins,
                                                 extraFolders: cli.pathFolders(env: env, home: home))
        for k in configVariables { if let v = env[k] { child[k] = v } }
        child.merge(cli.fixedEnvironment) { $1 }
        guard let r = CLIProbe.run(exe, cli.statusArguments, environment: child, directory: home, timeout: timeout,
                                   limit: cli.outputLimit)
        else { return .timedOut }
        return .answered(r)
    }

    /// The status of one CLI: find it, run its status command, classify.
    public static func check(_ cli: AgentCLI, env: [String: String], configText: String? = nil, home: String,
                             nvmBins: [String] = [], timeout: TimeInterval = timeout,
                             isTrusted: (String) -> Bool = { ChatGPTPlan.trustedExecutable($0) }) -> AgentAccount {
        switch ask(cli, env: env, configText: configText, home: home, nvmBins: nvmBins, timeout: timeout,
                   isTrusted: isTrusted) {
        case .missing: return .missing
        case .timedOut: return .timedOut
        case .answered(let r): return cli.classify(exitCode: r.exitCode, output: r.output)
        }
    }

    /// Pi's status, and from the same answer the models Freefall may use
    /// through it (`provider/id`, for the model picker): empty unless signed in.
    /// `configText`: the brain's config file, whose `pi_bin` names the Pi to ask.
    public static func checkPi(env: [String: String], configText: String? = nil, home: String, nvmBins: [String] = [],
                               timeout: TimeInterval = timeout,
                               isTrusted: (String) -> Bool = { ChatGPTPlan.trustedExecutable($0) })
        -> (AgentAccount, [String]) {
        switch ask(.pi, env: env, configText: configText, home: home, nvmBins: nvmBins, timeout: timeout,
                   isTrusted: isTrusted) {
        case .missing: return (.missing, [])
        case .timedOut: return (.timedOut, [])
        case .answered(let r):
            let account = AgentCLI.pi.classify(exitCode: r.exitCode, output: r.output)
            return (account, account == .signedIn ? PiAgent.usableModels(output: r.output) : [])
        }
    }

    /// Every CLI at once; returns when all answered or ran out of time.
    public static func detect(_ clis: [AgentCLI] = AgentCLI.allCases, env: [String: String], configText: String? = nil,
                              home: String, nvmBins: [String] = [], timeout: TimeInterval = timeout,
                              isTrusted: @escaping @Sendable (String) -> Bool = { ChatGPTPlan.trustedExecutable($0) })
        -> [AgentCLI: AgentAccount] {
        let lock = NSLock()
        let group = DispatchGroup()
        var out: [AgentCLI: AgentAccount] = [:]
        // One thread each, so a busy queue never runs them one after another.
        for cli in clis {
            group.enter()
            Thread.detachNewThread {
                let r = check(cli, env: env, configText: configText, home: home, nvmBins: nvmBins, timeout: timeout,
                              isTrusted: isTrusted)
                lock.lock()
                out[cli] = r
                lock.unlock()
                group.leave()
            }
        }
        group.wait()
        return out
    }

    /// The cards under "Signed in on this Mac", in a fixed order.
    public static func signedIn(_ found: [AgentCLI: AgentAccount]) -> [AgentCLI] {
        AgentCLI.allCases.filter { found[$0]?.signedIn == true }
    }
}
