"""A stand-in for the Pi coding agent CLI (pi 1.10.0), for tests only. No
model, no network, no credentials.

Speaks the parts of Pi Freefall uses: `--version`, `--list-models` (Pi's
space-aligned table) and `--mode rpc` (JSON records on stdio, one per line,
split on LF only), with the record shapes real Pi 1.10.0 sends. It refuses to
start RPC mode (exit 3) unless Freefall's whole lockdown is on the command
line, and fails loudly (exit 99, a "forbidden" log entry) on anything that
could read Pi's credentials or change the user's Pi set-up: a credentials or
print-* argument, or the RPC commands bash, set_auto_retry,
set_steering_mode, set_follow_up_mode, set_auto_compaction, export_html and
switch_session.

Environment (the test's wrapper loads it from a file: Freefall gives Pi a
trimmed environment):
  PI_STUB_LOG        JSONL file: argv, cwd, environment variable names (never
                     their values), PATH, and every record received
  PI_STUB_LINES      JSON list of turns, each a list of command lines (the last repeats)
  PI_STUB_START_MS   milliseconds RPC mode takes to start reading (a cold start)
  PI_STUB_DELTA_MS   milliseconds between two text deltas (default 2)
  PI_STUB_SETTLE_MS  milliseconds from an abort to agent_settled
  PI_STUB_RETRY_MS   Pi's wait before it retries a failed reply (default 2000)
  PI_STUB_FAILS      attempts that fail in modes retry and retry-before-text (default 1); Pi
                     retries a failed attempt at most 3 times (its default), then gives up
  PI_STUB_ERROR      the failed attempts' error in modes error, retry and retry-before-text;
                     what Pi prints on stderr before it dies in mode crash
  PI_STUB_FALLBACK   provider/model Pi holds after new_session in mode new-session-fallback
                     (default anthropic/claude-opus-5-5, Pi's own default on a Claude-plan Mac)
  PI_STUB_REPLY_FROM provider/model that answers in mode wrong-reply (default anthropic/<model>)
  PI_STUB_MODE       lines (default: one delta per line) | text (deltas split lines in the
                     middle) | retry (fails after one line; Pi retries) | retry-before-text
                     (fails before any text; Pi retries) | compaction (the first turn is cut at the
                     token limit, then Pi plans it again from a summary) | tool | tool-run |
                     extension-ui | extension-notice | hang | error | length | wrong-provider (Pi's own default
                     model) | wrong-reply | new-session-fallback | no-vision | unknown-model (a
                     custom id Pi does not list) | signed-out (the prompt is refused) |
                     usage-limit | crash | exit-idle (ends on its own after the model check) |
                     mute (never answers) | mute-session (never answers new_session) |
                     mute-state (never answers get_state after the first); for --list-models
                     also anthropic-only | none | garbage; node-missing fails every command
                     like Pi's launcher without Node.js

Each request that would reach the provider is logged as {"request": n} (n counts
this process's requests), so a test can count what a failing provider got.
"""

import base64
import json
import os
import queue
import sys
import threading
import time

MODE = os.environ.get("PI_STUB_MODE", "lines")
LOG = os.environ.get("PI_STUB_LOG")
START_MS = float(os.environ.get("PI_STUB_START_MS") or 0)
DELTA_S = float(os.environ.get("PI_STUB_DELTA_MS") or 2) / 1000
SETTLE_S = float(os.environ.get("PI_STUB_SETTLE_MS") or 0) / 1000
RETRY_MS = float(os.environ.get("PI_STUB_RETRY_MS") or 2000)
FAILS = int(os.environ.get("PI_STUB_FAILS") or 1)
MAX_RETRIES = 3  # Pi's own retries of a failed reply (settings.retry.maxRetries)
TURNS = json.loads(os.environ.get("PI_STUB_LINES") or "null") or [["press cmd+t", 'done "opened a new Safari tab"']]
ERROR = os.environ.get("PI_STUB_ERROR")
BAD_REQUEST = '400: {"message":"Invalid request (stub)","type":"stub_error","code":400}'
RATE_LIMITED = '429: {"message":"Rate limit reached (stub)","type":"stub_error","code":429}'
DROPPED = "Connection error.: other side closed"  # what Pi says when the server hangs up before replying
FALLBACK = os.environ.get("PI_STUB_FALLBACK") or "anthropic/claude-opus-5-5"
REPLY_FROM = os.environ.get("PI_STUB_REPLY_FROM")
DOCS = "/opt/pi-stub/docs"  # where Pi's sign-in help points; never a real home folder
THINKING = ("off", "minimal", "low", "medium", "high", "xhigh", "max")

# What Freefall must pass to start RPC mode: everything off that can act,
# load the user's own Pi files or reach the network.
LOCKDOWN = (
    "--no-session",
    "--no-tools",
    "--no-extensions",
    "--no-skills",
    "--no-prompt-templates",
    "--no-themes",
    "--no-context-files",
    "--no-mcp",
    "--offline",
    "--no-approve",
)
VALUED = ("--thinking", "--provider", "--model", "--system-prompt", "--append-system-prompt")
FORBIDDEN_ARGS = ("--credentials", "print-api-key", "print-bearer-token")
FORBIDDEN_COMMANDS = {
    "bash",
    "set_auto_retry",
    "set_steering_mode",
    "set_follow_up_mode",
    "set_auto_compaction",
    "export_html",
    "switch_session",
}
# (provider, model id, takes images, thinks). Providers Pi knows; only
# SIGNED_IN ones have a stored sign-in or key.
CATALOGUE = [
    ("anthropic", "claude-haiku-4-5", True, True),
    ("anthropic", "claude-opus-5-5", True, True),
    ("github-copilot", "gpt-5", True, True),
    ("openai-codex", "gpt-6-luna", True, True),
    ("openai-codex", "gpt-6.3-astra", True, True),
    ("openrouter", "google/gemini-3.1-flash-lite", True, True),
    ("openrouter", "z-ai/glm-5.3:free", False, True),
    ("MockUpper", "mock-vision", True, False),  # a custom provider whose id has capitals (models.json)
    ("mockplan", "planner-text", False, False),
]
SIGNED_IN = {"anthropic", "openai-codex", "openrouter", "MockUpper"}
_log_lock = threading.Lock()
_out_lock = threading.Lock()


def log(entry):
    if LOG:
        with _log_lock, open(LOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")


def out(msg):
    try:
        with _out_lock:
            sys.stdout.write(json.dumps(msg, separators=(",", ":")) + "\n")
            sys.stdout.flush()
    except BrokenPipeError:
        os._exit(0)


def forbidden(what):
    log({"forbidden": what})
    print(f"stub: Freefall must never send {what}", file=sys.stderr)
    sys.stderr.flush()
    os._exit(99)


def signed_in():
    return {"anthropic-only": {"anthropic"}, "none": set()}.get(MODE, SIGNED_IN)


def model(provider, model_id, images=True, thinks=False):
    return {
        "id": model_id,
        "name": model_id,
        "api": "openai-completions",
        "provider": provider,
        "baseUrl": "http://127.0.0.1:9/v1",
        "reasoning": thinks,
        "input": ["text", "image"] if images else ["text"],
        "contextWindow": 200000,
        "maxTokens": 64000,
    }


# ------------------------------------------------------------------ one-shot commands
def list_models():
    if MODE == "garbage":
        print("pi: something went sideways\n<html><body>502</body></html>")
        return 0
    rows = [
        (p, m, "200K", "64K", "yes" if thinks else "no", "yes" if images else "no")
        for p, m, images, thinks in CATALOGUE
        if p in signed_in()
    ]
    if not rows:
        print("Warning: No models available. Use /login to log into a provider.", file=sys.stderr)
        print(
            f"No models available. Use /login to log into a provider via OAuth or API key. See:\n  {DOCS}/providers.md"
        )
        return 0
    head = ("provider", "model", "context", "max-out", "thinking", "images")
    widths = [max(len(r[i]) for r in [head, *rows]) for i in range(6)]
    for r in [head, *rows]:
        print("  ".join(c.ljust(w) for c, w in zip(r, widths)))  # padded like Pi's, trailing spaces too
    return 0


def cli():
    args = sys.argv[1:]
    log(
        {
            "argv": args,
            "cwd": os.getcwd(),
            "env": sorted(os.environ),
            "path": os.environ.get("PATH", ""),
            "offline": os.environ.get("PI_OFFLINE") == "1" and os.environ.get("PI_SKIP_VERSION_CHECK") == "1",
        }
    )
    for a in args:
        if a.split("=", 1)[0] in FORBIDDEN_ARGS:
            forbidden(a)
    if MODE == "node-missing":  # Pi's launcher runs `#!/usr/bin/env node`
        print("env: node: No such file or directory", file=sys.stderr)
        return 127
    if args == ["--version"]:
        print("1.10.0")
        return 0
    if args[:1] == ["--list-models"] and set(args[1:]) <= {"--offline", "--no-extensions", "--no-approve"}:
        return list_models()
    if args[:2] == ["--mode", "rpc"]:
        return rpc(args[2:])
    print(f"stub: unsupported {args}", file=sys.stderr)
    return 2


# ------------------------------------------------------------------------ RPC mode
def options(args):
    """({bare flags}, {flag: value}), or None for anything this stub does not know."""
    flags, values, i = set(), {}, 0
    while i < len(args):
        if args[i] in VALUED and i + 1 < len(args):
            values[args[i]] = args[i + 1]
            i += 2
        elif args[i] in LOCKDOWN:
            flags.add(args[i])
            i += 1
        else:
            return None
    return flags, values


def resolve(provider, model_id):
    """The model Pi would run for --provider/--model: the exact one, else a
    near name (Pi's fuzzy match took gpt-6.3-astra for gpt-6), else a custom
    model id, which Pi lets take images."""
    if MODE == "wrong-provider":
        return "anthropic", "claude-opus-5-5", True  # Pi's own default on a Claude-plan Mac
    same = [c for c in CATALOGUE if c[0] == provider]
    exact = [c for c in same if c[1] == model_id and MODE != "unknown-model"]
    near = [c for c in same if c[1].startswith(model_id) and MODE != "unknown-model"]
    for p, m, images, _ in exact + near[::-1]:
        return p, m, images and MODE != "no-vision"
    print(f'Warning: Model "{model_id}" not found for provider "{provider}". Using custom model id.', file=sys.stderr)
    return provider, model_id, MODE != "no-vision"


def rpc(args):
    parsed = options(args)
    flags, values = parsed or (set(), {})
    if (
        parsed is None
        or flags != set(LOCKDOWN)
        or set(values) != set(VALUED)
        or values["--thinking"] not in THINKING
        or not values["--system-prompt"]
        or values["--append-system-prompt"] != ""
    ):
        print(f"stub: refusing to start without Freefall's lockdown: {args}", file=sys.stderr)
        return 3
    known = {c[0].lower(): c[0] for c in CATALOGUE}  # Pi takes a provider id in any case
    provider = known.get(values["--provider"].lower())
    if provider is None:
        print(
            f'Error: Unknown provider "{values["--provider"]}". Use --list-models to see available providers/models.',
            file=sys.stderr,
        )
        return 1
    if START_MS:
        time.sleep(START_MS / 1000)
    pi = Pi(*resolve(provider, values["--model"]), values["--thinking"], values["--system-prompt"])
    threading.Thread(target=pi.read, daemon=True).start()
    return pi.serve()


class Aborted(Exception):
    pass


class Pi:
    def __init__(self, provider, model_id, images, thinking, system):
        self.model = model(provider, model_id, images)
        self.thinking, self.system = thinking, system
        self.inbox = queue.Queue()
        self.history = 0  # messages in the session
        self.session = 1
        self.prompts = 0
        self.requests = 0  # what would have reached the provider
        self.states = 0  # get_state commands
        self.running = False
        self.abort = None  # the abort command that stopped the run
        self.retry_answer = None  # abort or abort_retry, sent while a retry waits
        self.waiting_retry = 0  # the attempt whose retry Pi waits for (0: none)

    def read(self):
        for raw in sys.stdin.buffer:  # splits on LF only, like Pi's reader
            try:
                msg = json.loads(raw.rstrip(b"\r\n"))
            except ValueError:
                log({"unparsed": raw.decode("utf-8", "replace")[:200]})
                out({"type": "response", "command": "parse", "success": False, "error": "Failed to parse command"})
                continue
            log({"in": shown(msg)})
            if msg.get("type") in FORBIDDEN_COMMANDS:
                forbidden(msg["type"])
            self.inbox.put(msg)
        self.inbox.put(None)

    def respond(self, msg, data=None, error=None):
        body = {"id": msg["id"]} if "id" in msg else {}
        body.update(type="response", command=msg.get("type"), success=error is None)
        body.update({"error": error} if error is not None else {} if data is None else {"data": data})
        out(body)

    def serve(self):
        while (msg := self.inbox.get()) is not None:
            self.handle(msg)
        return 0

    def handle(self, msg):
        kind = msg.get("type")
        if MODE == "mute":
            return  # a Pi that never answers
        if kind == "get_state":
            self.states += 1
            if MODE == "mute-state" and self.states > 1:
                return  # the handshake's is answered, a fresh session's never
            self.respond(
                msg,
                {
                    "model": self.model,
                    "thinkingLevel": self.thinking,
                    "isStreaming": self.running,
                    "isCompacting": False,
                    "sessionId": f"stub-session-{self.session}",
                    "messageCount": self.history,
                    "pendingMessageCount": 0,
                },
            )
        elif kind == "get_available_models":  # only providers with a sign-in or key
            mine = (self.model["provider"], self.model["id"])
            models = [
                self.model if (p, m) == mine else model(p, m, images, thinks)
                for p, m, images, thinks in CATALOGUE
                if p in signed_in() and not (MODE == "unknown-model" and (p, m) == mine)
            ]
            self.respond(msg, {"models": models})
            if MODE == "exit-idle":  # a crash or a kill while the brain is idle
                threading.Timer(0.2, os._exit, (0,)).start()
        elif kind == "new_session":
            if MODE == "mute-session":
                return  # its teardown waits for a run that never stops
            self.history, self.session = 0, self.session + 1
            if MODE == "new-session-fallback":
                # Pi reloads its models for a new session; when the model it ran is gone it
                # quietly takes its own default.
                p, m = FALLBACK.split("/", 1)
                self.model = model(p, m, True, True)
            self.respond(msg, {"cancelled": False})
        elif kind == "prompt":
            if self.running:
                self.respond(
                    msg,
                    error="Agent is already processing. Specify streamingBehavior ('steer' or 'followUp') to queue the message.",
                )
            else:
                self.prompt(msg)
        elif kind in ("abort", "abort_retry"):
            self.respond(msg)  # nothing running: nothing to stop
        elif kind == "extension_ui_response":
            pass  # answers a dialog; no response of its own
        else:
            self.respond(msg, error=f"Unknown command: {kind}")

    # ------------------------------------------------------------ one prompt
    def prompt(self, msg):
        self.prompts += 1
        images = msg.get("images") or []
        log({"prompt": self.prompts, "history": self.history, "session": self.session, "images": len(images)})
        if MODE == "signed-out":
            p = self.model["provider"]
            self.respond(
                msg,
                error=f"No API key found for {p}.\n\nUse /login to log into a provider via OAuth or API key. "
                f"See:\n  {DOCS}/providers.md\n  {DOCS}/models.md",
            )
            return
        self.respond(msg, {"disposition": "started"})
        self.running, self.abort, self.retry_answer = True, None, None
        user = {"role": "user", "content": [{"type": "text", "text": msg.get("message", "")}, *images]}
        try:
            out({"type": "agent_start"})
            out({"type": "turn_start"})
            if self.history == 0:
                system = {
                    "role": "system",
                    "content": "",
                    "sections": {"preamble": self.system, "cwd": "<cwd>\n/\n</cwd>"},
                }
                out({"type": "message_start", "message": system})
                out({"type": "message_end", "message": system})
            out({"type": "message_start", "message": user})
            out({"type": "message_end", "message": user})
            self.history += 1
            self.run()
        except Aborted:
            self.aborted(user)
        self.running = False

    def lines(self):
        turn = TURNS[min(self.prompts - 1, len(TURNS) - 1)]
        return "".join(line + "\n" for line in turn)

    def assistant(self, stop="pending", text="", error=None, provider=None, model_id=None):
        m = {
            "role": "assistant",
            "content": [{"type": "text", "text": text}] if text else [],
            "api": self.model["api"],
            "provider": provider or self.model["provider"],
            "model": model_id or self.model["id"],
            "usage": {"input": 1200, "output": 30, "cacheRead": 0, "cacheWrite": 0, "totalTokens": 1230},
            "stopReason": stop,
            "thinkingLevel": self.thinking,
        }
        if error:
            m["errorMessage"] = error
        return m

    def stream(self, text):
        """Text deltas: one per line, or in mode text pieces that split lines in the middle."""
        out({"type": "message_update", "assistantMessageEvent": {"type": "text_start", "contentIndex": 0}})
        pieces = [text[i : i + 7] for i in range(0, len(text), 7)] if MODE == "text" else text.splitlines(True)
        for piece in pieces:
            self.wait(DELTA_S)
            delta = {"type": "text_delta", "contentIndex": 0, "delta": piece}
            out({"type": "message_update", "assistantMessageEvent": delta})
        out(
            {
                "type": "message_update",
                "assistantMessageEvent": {"type": "text_end", "contentIndex": 0, "content": text},
            }
        )

    def finish(self, message, user, retry=False):
        out({"type": "message_end", "message": message})
        out({"type": "turn_end", "message": message, "toolResults": []})
        out({"type": "agent_end", "messages": [user, message], "willRetry": retry})
        if message["stopReason"] != "error":
            self.history += 1

    def request(self):
        """One more request to the provider."""
        self.requests += 1
        log({"request": self.requests})

    def run(self):
        user_text = self.lines()
        self.request()
        who = {}
        if MODE == "wrong-reply":
            p, m = (REPLY_FROM or f"anthropic/{self.model['id']}").split("/", 1)
            who = {"provider": p, "model_id": m}
        if MODE in ("error", "usage-limit"):
            failed = self.assistant(
                "error",
                error=(ERROR or BAD_REQUEST) if MODE == "error" else "Codex error: The usage limit has been reached",
            )
            out({"type": "message_start", "message": failed})
            self.finish(failed, {})
            out({"type": "agent_settled", "aborted": False})
            return
        if MODE in ("retry", "retry-before-text"):
            return self.retry(user_text)
        if MODE == "compaction" and self.prompts == 1:  # one turn too large; the next ones fit
            return self.compaction(user_text)
        out({"type": "message_start", "message": self.assistant(**who)})
        if MODE in ("hang", "wrong-reply"):
            self.wait(None)
        if MODE == "tool":
            start = {"type": "toolcall_start", "contentIndex": 0, "id": "call_1", "toolName": "bash"}
            out({"type": "message_update", "assistantMessageEvent": start})
            self.wait(None)
        if MODE == "tool-run":
            out({"type": "message_end", "message": self.assistant("toolUse")})
            out({"type": "tool_execution_start", "toolCallId": "call_1", "toolName": "bash", "args": {"command": "ls"}})
            self.wait(None)
        if MODE == "extension-notice":
            notice = {"method": "notify", "message": "46% used", "notifyType": "warning"}
            out({"type": "extension_ui_request", "id": "ui-0", **notice})
        if MODE == "extension-ui":
            out(
                {
                    "type": "extension_ui_request",
                    "id": "ui-1",
                    "method": "confirm",
                    "title": "Allow dangerous command?",
                    "message": "rm -rf ~",
                    "timeout": 10000,
                }
            )
            self.wait(None)
        if MODE == "crash":
            self.stream("press cmd+t\n")
            print(ERROR or "stub: Pi crashed on purpose", file=sys.stderr)
            sys.stderr.flush()
            os._exit(1)
        text = user_text
        if MODE == "length":
            text = text[: len(text) - 8]  # the last line cut at the token limit
        self.stream(text)
        self.finish(self.assistant("length" if MODE == "length" else "stop", text), {})
        out({"type": "agent_settled", "aborted": False})

    def retry(self, text):
        """The first FAILS attempts fail with a retryable error, after one
        line (mode retry) or before any text (mode retry-before-text, as when
        the server hangs up). Pi waits and plans the turn again after each,
        at most MAX_RETRIES times, unless told to stop while it waits; then it
        gives up with the last attempt's error."""
        error = ERROR or (RATE_LIMITED if MODE == "retry" else DROPPED)
        first = text.split("\n", 1)[0] + "\n"
        for attempt in range(1, FAILS + 1):
            if attempt > 1:
                self.again(attempt)
            if MODE == "retry":
                out({"type": "message_start", "message": self.assistant()})
                self.stream(first)
                failed = self.assistant("error", first, error=error)
            else:
                failed = self.assistant("error", error=error)
                out({"type": "message_start", "message": failed})
            gives_up = attempt > MAX_RETRIES
            self.finish(failed, {}, retry=not gives_up)
            if gives_up:
                out({"type": "auto_retry_end", "success": False, "attempt": MAX_RETRIES, "finalError": error})
                out({"type": "agent_settled", "aborted": False})
                return
            retry = {"attempt": attempt, "maxAttempts": MAX_RETRIES, "delayMs": int(RETRY_MS), "errorMessage": error}
            out({"type": "auto_retry_start", **retry})
            self.waiting_retry = attempt  # only now does an abort stop the retry instead of a run
            try:
                self.wait(RETRY_MS / 1000)
            finally:
                self.waiting_retry = 0
            if self.retry_answer is not None:
                return
        self.again(FAILS + 1)
        out({"type": "message_start", "message": self.assistant()})
        self.stream(text)
        out({"type": "message_end", "message": self.assistant("stop", text)})
        out({"type": "auto_retry_end", "success": True, "attempt": FAILS})
        out({"type": "turn_end", "message": self.assistant("stop", text), "toolResults": []})
        out({"type": "agent_end", "messages": [], "willRetry": False})
        self.history += 1
        out({"type": "agent_settled", "aborted": False})

    def again(self, attempt):
        """Pi plans the turn again after a failed attempt."""
        log({"attempt": attempt})  # mode retry: Freefall never lets it get here
        self.request()
        out({"type": "agent_start"})
        out({"type": "turn_start"})

    def compaction(self, text):
        """The reply is cut at the token limit after one line; Pi summarizes
        the turn with an extra model call and plans it again from that
        summary (no auto_retry_start), unless told to stop."""
        first = text.split("\n", 1)[0] + "\n"
        out({"type": "message_start", "message": self.assistant()})
        self.stream(first)
        self.finish(self.assistant("length", first), {})
        out({"type": "compaction_start", "reason": "overflow"})
        self.request()  # the summary call
        self.wait(0.3)
        out({"type": "compaction_end", "reason": "overflow", "aborted": False, "willRetry": True})
        self.again(2)  # Freefall never lets it get here
        out({"type": "message_start", "message": self.assistant()})
        self.stream(text)
        self.finish(self.assistant("stop", text), {})
        out({"type": "agent_settled", "aborted": False})

    def wait(self, seconds):
        """Answer what arrives during a run for `seconds` (None: until it
        ends). Raises Aborted on abort, or when Pi's input closes."""
        end = None if seconds is None else time.monotonic() + seconds
        while True:
            left = None if end is None else end - time.monotonic()
            if left is not None and left <= 0:
                return
            try:
                msg = self.inbox.get(timeout=left)
            except queue.Empty:
                return
            if msg is None:
                os._exit(0)  # input closed: Pi stops the run and exits
            kind = msg.get("type")
            if kind in ("abort", "abort_retry") and self.waiting_retry:
                # Pi stops the retry it waits for, and the run with it: one end, one settle.
                self.retry_answer = msg
                end = {"type": "auto_retry_end", "success": False, "attempt": self.waiting_retry}
                out({**end, "finalError": "Retry cancelled"})
                if kind == "abort_retry":
                    self.respond(msg)
                    out({"type": "agent_settled", "aborted": False})
                else:
                    out({"type": "agent_settled", "aborted": True})
                    self.respond(msg)
                return
            # Anywhere else an abort_retry has no retry to stop (handled below:
            # answered, nothing more), and an abort stops the run.
            if kind == "abort":
                self.abort = msg
                raise Aborted
            if kind == "new_session":  # Pi stops the run first, then starts the session
                self.abort = {"type": "new_session"}
                self.inbox.put(msg)  # handled once the run has stopped
                raise Aborted
            if kind == "prompt":
                self.respond(
                    msg,
                    error="Agent is already processing. Specify streamingBehavior ('steer' or 'followUp') to queue the message.",
                )
            elif kind == "extension_ui_response":
                log({"ui_answer": msg})
            else:
                self.handle(msg)

    def aborted(self, user):
        stopped = self.assistant("aborted", error="Request was aborted")
        self.finish(stopped, user)
        time.sleep(SETTLE_S)
        out({"type": "agent_settled", "aborted": True})
        if self.abort and self.abort.get("type") == "abort":
            self.respond(self.abort)


def shown(msg):
    """A received record for the log: images as their decoded size only."""
    if msg.get("type") != "prompt":
        return msg
    images = [
        {"type": i.get("type"), "mimeType": i.get("mimeType"), "bytes": len(base64.b64decode(i.get("data") or ""))}
        for i in msg.get("images") or []
    ]
    return {**msg, "images": images}


if __name__ == "__main__":
    sys.exit(cli())
