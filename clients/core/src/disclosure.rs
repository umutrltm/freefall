//! Which hosted services the brain sends the screen, text or audio to, read
//! from its `session.created` (provider, decider, stt), so the client says it
//! at the start of every run, as the Mac app's disclosure does. A brain can
//! use a company because its key is in the shell it was started from; this
//! line is where the user sees that.
//!
//! Same rule as the app (`Disclosure.recipient`): offline checks, push to
//! talk turned off and speech-to-text on this computer send nothing; a
//! self-hosted server (Ollama, LM Studio, vLLM, Nemotron, OpenAI-compatible)
//! is named only when its address is not loopback; a Pi spec
//! (`pi:<provider>/<model id>`) is named by the company behind Pi's
//! provider, never "Pi", which only runs on this computer, and a gateway
//! adds the maker its model id shows ("GitHub (Anthropic model)").
//! `protocol/pi-disclosure-cases.json` holds the names the app, the brain and
//! this client all give for Pi specs. Unlike the app, a vendor this list does
//! not know is named by its own id rather than left out.

use std::net::IpAddr;

use crate::protocol::SessionCreated;

/// Specs that send nothing anywhere, including the speech models the brain
/// runs itself (audio/local_speech.py).
const OFFLINE: &[&str] = &[
    "local",
    "heuristic",
    "none",
    "fake",
    "off",
    "whisper-local",
    "parakeet",
    "canary",
    "whisper",
];

fn company(vendor: &str) -> Option<&'static str> {
    Some(match vendor {
        "openrouter" => "OpenRouter",
        "openai" | "openai-responses" | "openai-realtime" | "realtime" | "openai-decisions" | "decisions"
        | "chatgpt" | "codex" => "OpenAI",
        "anthropic" | "claude" => "Anthropic",
        "gemini" | "google" | "gemini-live" | "gemini-computer-use" => "Google",
        "deepseek" => "DeepSeek",
        "dashscope" | "qwen" | "qwen-omni" => "Alibaba Cloud",
        "vercel" => "Vercel",
        "groq" => "Groq",
        "jev" | "typesafe" => "TypeSafe",
        _ => return None,
    })
}

/// The company a routed model id names in its first part, the text before
/// its first "/" (`google/gemini-3.1-flash-lite`). OpenRouter's newest-model
/// aliases start with "~" (`~anthropic/claude-sonnet-latest`), which does not
/// change the company. None without a "/", or for a maker this list does not
/// know.
fn model_company(model: &str) -> Option<&'static str> {
    let (prefix, _) = model.split_once('/')?;
    Some(match prefix.trim_start_matches('~').to_lowercase().as_str() {
        "google" => "Google",
        "openai" => "OpenAI",
        "anthropic" => "Anthropic",
        "meta-llama" | "meta" => "Meta",
        "mistralai" | "mistral" => "Mistral",
        "qwen" | "alibaba" => "Alibaba Cloud",
        "x-ai" | "xai" | "spacexai" => "xAI",
        "deepseek" => "DeepSeek",
        "moonshotai" => "Moonshot AI",
        "z-ai" | "zai" => "Zhipu AI",
        "amazon" => "Amazon",
        "microsoft" => "Microsoft",
        "cohere" => "Cohere",
        _ => return None,
    })
}

/// Mistral's model families (`devstral-medium`, `pixtral-large`).
const MISTRAL_FAMILIES: &[&str] = &[
    "mistral",
    "mixtral",
    "codestral",
    "devstral",
    "magistral",
    "pixtral",
    "ministral",
];

/// The maker a model id's family names, for a gateway whose ids carry no
/// maker in front (GitHub Copilot's `claude-sonnet-4.5`, Cloudflare's
/// `gpt-4.1`, Bedrock's `anthropic.claude-sonnet-4-5`). The first rule that
/// fits wins, so `claude` beats a `gpt` word in the same id. Words are the
/// parts between "/", ".", ":", "_" and "-".
fn family_company(model: &str) -> Option<&'static str> {
    let id = model.to_lowercase();
    let words: Vec<&str> = id.split(['/', '.', ':', '_', '-']).filter(|w| !w.is_empty()).collect();
    let named = |families: &[&str]| families.iter().any(|f| id.contains(f));
    Some(if named(&["claude"]) {
        "Anthropic"
    } else if named(&["gemini", "gemma"]) {
        "Google"
    } else if named(&["grok"]) {
        "xAI"
    } else if words.iter().any(|w| openai_word(w)) {
        "OpenAI"
    } else if named(&["llama"]) {
        "Meta"
    } else if named(MISTRAL_FAMILIES) {
        "Mistral"
    } else if named(&["deepseek"]) {
        "DeepSeek"
    } else if named(&["qwen"]) {
        "Alibaba Cloud"
    } else if named(&["kimi"]) {
        "Moonshot AI"
    } else if words.contains(&"glm") {
        "Zhipu AI"
    } else {
        return None;
    })
}

/// A whole word that names OpenAI's models: `gpt`, `chatgpt`, `codex`, or
/// `o1` to `o9`. Only whole words: `gpt4o` and `o10` name no one.
fn openai_word(word: &str) -> bool {
    matches!(word, "gpt" | "chatgpt" | "codex") || matches!(word.as_bytes(), [b'o', b'1'..=b'9'])
}

/// What a Pi spec without both a provider and a model id is called: the
/// brain refuses it, but a Pi planner is never taken to stay on this computer.
const PI_UNKNOWN: &str = "the company your Pi model uses";

/// The company behind a Pi provider id (`openai-codex`). The second value is
/// true for a gateway, a provider that also serves other companies' models,
/// as OpenRouter does: the model's maker is then named after it. Kept in step
/// with the app's table (`PiAgent.companies`) by the shared cases in
/// `protocol/pi-disclosure-cases.json`.
fn pi_company(provider: &str) -> Option<(&'static str, bool)> {
    Some(match provider {
        "openai" | "openai-codex" => ("OpenAI", false),
        "anthropic" | "claude-bridge" => ("Anthropic", false),
        "google" | "google-ai-ultra" => ("Google", false),
        "xai" => ("xAI", false),
        "mistral" => ("Mistral", false),
        "deepseek" => ("DeepSeek", false),
        "meta" => ("Meta", false),
        "moonshotai" | "moonshotai-cn" | "kimi-coding" => ("Moonshot AI", false),
        "zai" | "zai-coding-cn" => ("Zhipu AI", false),
        "minimax" | "minimax-cn" => ("MiniMax", false),
        "qwen-token-plan" | "qwen-token-plan-cn" | "qwen-token-plan-individual" | "qwen-token-plan-individual-cn" => {
            ("Alibaba Cloud", false)
        }
        "xiaomi" | "xiaomi-token-plan-ams" | "xiaomi-token-plan-cn" | "xiaomi-token-plan-sgp" => ("Xiaomi", false),
        "ant-ling" => ("Ant Group", false),
        "groq" => ("Groq", false),
        "cerebras" => ("Cerebras", false),
        "openrouter" => ("OpenRouter", true),
        "vercel-ai-gateway" => ("Vercel", true),
        "cloudflare-ai-gateway" | "cloudflare-workers-ai" => ("Cloudflare", true),
        "github-copilot" => ("GitHub", true),
        "opencode" | "opencode-go" => ("OpenCode", true),
        "huggingface" => ("Hugging Face", true),
        "together" => ("Together AI", true),
        "fireworks" => ("Fireworks AI", true),
        "nvidia" => ("NVIDIA", true),
        "baseten" => ("Baseten", true),
        "amazon-bedrock" => ("Amazon", true),
        "azure" => ("Microsoft", true),
        "google-vertex" => ("Google", true),
        "radius" => ("Radius", true),
        "typesafe" => ("TypeSafe", true),
        _ => return None,
    })
}

/// `s` without the white space the brain's `split_spec` strips from a spec's
/// vendor and from the rest it hands every provider but Pi (Python's
/// `str.strip()`): what `trim` strips, and also U+001C to U+001F, which
/// Python counts as space. Never a Pi model: the brain hands Pi the text
/// after `pi:` as written (`pi_recipient`).
fn trim_spec(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

/// `s` without the spaces, tabs and line ends around the parts of a Pi model
/// (only those, as the brain's Pi model parser strips them).
fn trim_pi(s: &str) -> &str {
    s.trim_matches([' ', '\t', '\r', '\n'])
}

/// Who a Pi spec sends to, from what follows `pi:`
/// (`<provider>/<model id>[:<thinking>]`; a model typed as the whole spec,
/// `pi:openai-codex/gpt-6-luna`, counts once). `model` is that text as
/// written: like the brain's Pi model parser, this trims only spaces, tabs
/// and line ends, around it and around the provider and the id, and any
/// other blank stays part of the name. A provider this table does not know
/// is named by its id, lowercased in ASCII only, as the brain reads provider
/// ids. A gateway adds the maker its model id shows, by the id's first part
/// (`google/...`) or else by its family (`claude-...`). The thinking level
/// never changes the name.
fn pi_recipient(model: &str) -> String {
    let model = trim_pi(model);
    let model = match model.get(..3) {
        Some(head) if head.eq_ignore_ascii_case("pi:") => trim_pi(&model[3..]),
        _ => model,
    };
    let Some((provider, id)) = model.split_once('/') else {
        return PI_UNKNOWN.into();
    };
    let (provider, id) = (trim_pi(provider).to_ascii_lowercase(), trim_pi(id));
    if provider.is_empty() || id.is_empty() {
        return PI_UNKNOWN.into();
    }
    match pi_company(&provider) {
        None => provider, // unknown here: named by its id, never left out
        Some((company, false)) => company.into(),
        Some((company, true)) => match model_company(id).or_else(|| family_company(id)) {
            Some(maker) if maker != company => format!("{company} ({maker} model)"),
            _ => company.into(),
        },
    }
}

fn self_hosted(vendor: &str) -> Option<&'static str> {
    Some(match vendor {
        "ollama" => "Ollama",
        "lmstudio" => "LM Studio",
        "vllm" => "vLLM",
        "nemotron" => "Nemotron",
        "openai-compatible" => "OpenAI-compatible",
        _ => return None,
    })
}

/// The host of `url`, without scheme, credentials, port or IPv6 brackets.
fn host(url: &str) -> &str {
    let rest = url.split_once("://").map_or(url, |(_, r)| r);
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let authority = authority.rsplit_once('@').map_or(authority, |(_, a)| a);
    if let Some(v6) = authority.strip_prefix('[') {
        return v6.split(']').next().unwrap_or("");
    }
    authority.split(':').next().unwrap_or("")
}

fn is_loopback(host: &str) -> bool {
    host.eq_ignore_ascii_case("localhost") || host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// Who `spec` sends data to; None when it stays on this computer.
/// `base_url`: a self-hosted vendor's address as the brain reads it (None:
/// not known here).
pub fn recipient(spec: &str, base_url: &dyn Fn(&str) -> Option<String>) -> Option<String> {
    if trim_spec(spec).is_empty() {
        return None;
    }
    // Split where the brain does, at the first ':' of the spec as written.
    let (vendor, written) = spec.split_once(':').unwrap_or((spec, ""));
    let vendor = trim_spec(vendor).to_ascii_lowercase();
    let rest = trim_spec(written);
    if OFFLINE.contains(&vendor.as_str()) {
        return None;
    }
    if vendor == "structured" {
        // structured:<provider spec>, named as that spec: trimmed there, and
        // a Pi model in it as written, like a planner's.
        return recipient(written, base_url);
    }
    if (vendor == "jev" || vendor == "typesafe") && rest.to_ascii_lowercase().starts_with("openrouter:") {
        return Some("OpenRouter".into());
    }
    if vendor == "pi" {
        // pi:<provider>/<model id>[:<thinking>], untrimmed: the brain hands
        // Pi this text as written (pi_recipient trims what Pi's parser trims).
        return Some(pi_recipient(written));
    }
    if let Some(label) = self_hosted(&vendor) {
        return match base_url(&vendor).filter(|u| !u.trim().is_empty()) {
            Some(url) if is_loopback(host(url.trim())) => None,
            Some(url) => Some(format!("the {label} server at {}", host(url.trim()))),
            // Ollama, LM Studio, vLLM and Nemotron default to this computer.
            None if vendor != "openai-compatible" => None,
            None => Some(format!("the {label} server set in the brain's config")),
        };
    }
    let Some(company) = company(&vendor) else {
        return Some(vendor); // unknown here: say what the brain said
    };
    match model_company(rest) {
        Some(routed) if routed != company => Some(format!("{company} ({routed} model)")),
        _ => Some(company.into()),
    }
}

/// The brain itself, when `brain_url` is not on this computer: the screen
/// goes to that machine before any model sees it.
pub fn brain_recipient(brain_url: &str) -> Option<String> {
    let host = host(brain_url.trim());
    (!host.is_empty() && !is_loopback(host)).then(|| format!("the brain at {host}"))
}

/// `FREEFALL_<VENDOR>_BASE_URL` from this environment: what a brain
/// started from the same shell reads first.
pub fn env_base_url(vendor: &str) -> Option<String> {
    // Short lines: the public export renames the prefix, and rustfmt must lay
    // this out the same before and after.
    let upper = vendor.to_ascii_uppercase().replace('-', "_");
    let name = format!("FREEFALL_{upper}_BASE_URL");
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

/// Who receives what: each hosted service with the brain's jobs that send
/// to it, in the order planner, safety check, speech-to-text.
fn recipients_with_jobs(
    created: &SessionCreated,
    base_url: &dyn Fn(&str) -> Option<String>,
) -> Vec<(String, Vec<&'static str>)> {
    // A job the brain did not report (an older brain) may leave the computer:
    // it is named as unknown. Speech-to-text the brain keeps here is not a job.
    let stt = if created.voice_local == Some(true) {
        Some(None)
    } else {
        created.stt.as_deref().map(Some)
    };
    let jobs = [
        ("planner", created.provider.as_deref().map(Some)),
        ("safety check", created.decider.as_deref().map(Some)),
        ("speech-to-text", stt),
    ];
    let mut to: Vec<(String, Vec<&'static str>)> = Vec::new();
    for (job, spec) in jobs {
        let name = match spec {
            None => "an unknown service".to_string(),
            Some(spec) => match spec.and_then(|s| recipient(s, base_url)) {
                Some(name) => name,
                None => continue,
            },
        };
        match to.iter_mut().find(|(n, _)| *n == name) {
            Some((_, js)) => js.push(job),
            None => to.push((name, vec![job])),
        }
    }
    to
}

/// The hosted services the brain sends to, as the consent step names them.
/// Empty when everything stays on this computer.
pub fn recipients(created: &SessionCreated, base_url: &dyn Fn(&str) -> Option<String>) -> Vec<String> {
    recipients_with_jobs(created, base_url)
        .into_iter()
        .map(|(name, _)| name)
        .collect()
}

/// One line for the start of a run: who receives what.
pub fn line(created: &SessionCreated, base_url: &dyn Fn(&str) -> Option<String>) -> String {
    let to = recipients_with_jobs(created, base_url);
    if to.is_empty() {
        return "hosted services: none, the brain's planner, safety check and speech-to-text stay on this computer"
            .into();
    }
    let parts: Vec<String> = to.iter().map(|(n, js)| format!("{n} ({})", js.join(", "))).collect();
    format!(
        "hosted services the brain sends screen, text or audio to: {}",
        parts.join("; ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn none(_: &str) -> Option<String> {
        None
    }

    fn created(provider: &str, decider: &str, stt: &str, voice_local: bool) -> SessionCreated {
        SessionCreated {
            session: "s".into(),
            brain: "freefall/0.2".into(),
            provider: Some(provider.into()),
            decider: Some(decider.into()),
            stt: Some(stt.into()),
            voice_local: Some(voice_local),
            owner_proof: None,
        }
    }

    #[test]
    fn a_key_in_the_shell_shows_up_as_a_named_company() {
        let c = created(
            "anthropic:claude-sonnet-5",
            "openai:gpt-6-luna",
            "openai:gpt-4o-mini-transcribe",
            false,
        );
        assert_eq!(
            line(&c, &none),
            "hosted services the brain sends screen, text or audio to: Anthropic (planner); \
             OpenAI (safety check, speech-to-text)"
        );
    }

    #[test]
    fn recipients_are_the_companies_the_line_names() {
        let c = created(
            "anthropic:claude-sonnet-5",
            "openai:gpt-6-luna",
            "openai:gpt-4o-mini-transcribe",
            false,
        );
        assert_eq!(recipients(&c, &none), ["Anthropic", "OpenAI"]);
        let local = created("ollama:qwen2.5vl:7b", "local", "off", false);
        assert!(recipients(&local, &none).is_empty());
    }

    #[test]
    fn an_older_brain_that_does_not_say_is_named_as_unknown() {
        let mut old = created("ollama:qwen2.5vl:7b", "local", "", false);
        old.stt = None;
        old.voice_local = None;
        assert_eq!(
            line(&old, &none),
            "hosted services the brain sends screen, text or audio to: an unknown service (speech-to-text)"
        );
        old.voice_local = Some(true);
        assert!(line(&old, &none).starts_with("hosted services: none"));
    }

    #[test]
    fn offline_jobs_and_local_voice_are_not_named() {
        let c = created("ollama:qwen2.5vl:7b", "local", "openai:gpt-4o-mini-transcribe", true);
        assert_eq!(
            line(&c, &none),
            "hosted services: none, the brain's planner, safety check and speech-to-text stay on this computer"
        );
        let off = created("openrouter:google/gemini-3.1-flash-lite", "local", "off", false);
        assert_eq!(
            line(&off, &none),
            "hosted services the brain sends screen, text or audio to: OpenRouter (Google model) (planner)"
        );
    }

    #[test]
    fn specs_name_their_company_like_the_app() {
        assert_eq!(recipient("openai:gpt-6-luna", &none).as_deref(), Some("OpenAI"));
        assert_eq!(
            recipient("structured:openrouter:google/gemini-2.5-flash", &none).as_deref(),
            Some("OpenRouter (Google model)")
        );
        assert_eq!(
            recipient("jev:openrouter:typesafe/jev-1.14", &none).as_deref(),
            Some("OpenRouter")
        );
        assert_eq!(recipient("jev", &none).as_deref(), Some("TypeSafe"));
        assert_eq!(recipient("groq:whisper-large-v3", &none).as_deref(), Some("Groq"));
        assert_eq!(recipient("whisper-local", &none), None);
        for local in ["parakeet:v3", "canary:180m-flash", "whisper:small", "off"] {
            assert_eq!(recipient(local, &none), None, "{local}");
        }
        assert_eq!(recipient("someco:model", &none).as_deref(), Some("someco"));
    }

    #[test]
    fn a_routed_model_names_its_maker_by_the_first_part_of_its_id() {
        for (spec, name) in [
            // OpenRouter's newest-model aliases start with "~".
            ("openrouter:~anthropic/claude-x", "OpenRouter (Anthropic model)"),
            ("openrouter:~google/gemini-pro-latest", "OpenRouter (Google model)"),
            ("openrouter:~recursive/x", "OpenRouter"),
            ("openrouter:~/x", "OpenRouter"),
            // Vercel's own prefixes for Qwen, GLM and Grok.
            ("vercel:alibaba/qwen3-vl", "Vercel (Alibaba Cloud model)"),
            ("vercel:zai/glm-4.6", "Vercel (Zhipu AI model)"),
            ("vercel:spacexai/grok-4.20-non-reasoning", "Vercel (xAI model)"),
            // Only the text before the first "/" counts, even when it is empty.
            ("openrouter:/google/x", "OpenRouter"),
        ] {
            assert_eq!(recipient(spec, &none).as_deref(), Some(name), "{spec}");
        }
    }

    #[test]
    fn blanks_the_brain_strips_around_a_spec_change_no_name() {
        // Every provider but Pi gets its model as the brain's split_spec strips it
        // (Python's str.strip(), which also counts U+001C to U+001F as space).
        let google = "OpenRouter (Google model)";
        for (spec, name) in [
            (" openrouter : google/x ", google),
            ("\u{1c}openrouter:\u{a0}google/x\u{1f}", google),
            ("structured:\u{2028}openrouter:google/x\u{a0}", google),
            ("jev:\u{a0}openrouter:typesafe/jev-1.14", "OpenRouter"),
        ] {
            assert_eq!(recipient(spec, &none).as_deref(), Some(name), "{spec:?}");
        }
    }

    /// Every case of protocol/pi-disclosure-cases.json, the names the app and
    /// the brain give too: as the planner (`pi:<model>`) and as the safety
    /// check (`structured:pi:<model>`).
    #[test]
    fn pi_specs_name_who_the_shared_cases_name() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../protocol/pi-disclosure-cases.json");
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let file: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(file["unknown"], PI_UNKNOWN);
        let cases = file["cases"].as_array().expect("a list of cases");
        assert!(!cases.is_empty());
        let mut wrong = Vec::new();
        for case in cases {
            let (model, name) = (case["model"].as_str().unwrap(), case["name"].as_str().unwrap());
            for spec in [format!("pi:{model}"), format!("structured:pi:{model}")] {
                let got = recipient(&spec, &none);
                if got.as_deref() != Some(name) {
                    wrong.push(format!("{spec:?} is named {got:?}, not {name:?}"));
                }
            }
        }
        let report = format!("{} of {} names:\n{}", wrong.len(), 2 * cases.len(), wrong.join("\n"));
        assert!(wrong.is_empty(), "{report}");
    }

    #[test]
    fn a_pi_spec_written_any_way_is_named_by_the_model_the_brain_runs() {
        for (spec, name) in [
            ("PI:openai-codex/gpt-6-luna", "OpenAI"),
            (" pi : openai-codex/gpt-6-luna ", "OpenAI"),
            ("pi", PI_UNKNOWN),
            // The brain hands Pi the text after "pi:" untrimmed, and Pi's parser trims
            // only ASCII blanks: a U+001C, space to Python's str.strip(), stays in the
            // provider id, which the brain refuses. The name is that id.
            ("pi:\u{1c}openai-codex/gpt-6-luna", "\u{1c}openai-codex"),
            ("structured:pi:\u{1c}openai-codex/gpt-6-luna", "\u{1c}openai-codex"),
            // Around the vendor, the brain's split_spec strips it as here; after the
            // provider, a blank only lengthens the model id.
            ("\u{1f}pi:openai-codex/gpt-6-luna\u{1d}", "OpenAI"),
            ("pi:openrouter/google/gemini\u{a0}", "OpenRouter (Google model)"),
            // A safety check's spec, with blanks around the Pi vendor inside it.
            ("structured: pi:openai-codex/gpt-6-luna", "OpenAI"),
            ("structured:\u{2028}pi :openai-codex/gpt-6-luna", "OpenAI"),
            // Only ASCII letters are lowercased in a provider id, as in the app: a
            // Kelvin sign stays one, and the brain refuses an id that is not ASCII.
            ("pi:\u{212a}imi-Coding/kimi-for-coding", "\u{212a}imi-coding"),
        ] {
            assert_eq!(recipient(spec, &none).as_deref(), Some(name), "{spec:?}");
        }
        let gateway = created("pi:github-copilot/claude-sonnet-4.5", "local", "off", false);
        assert_eq!(
            line(&gateway, &none),
            "hosted services the brain sends screen, text or audio to: GitHub (Anthropic model) (planner)"
        );
        // Never "stays on this computer": a Pi planner is always named and asked about.
        assert_eq!(recipients(&created("pi:", "local", "off", false), &none), [PI_UNKNOWN]);
    }

    #[test]
    fn self_hosted_servers_are_named_only_off_this_computer() {
        let lan = |_: &str| Some("http://gpu-box.lan:8000/v1".to_string());
        let lo = |_: &str| Some("http://127.0.0.1:11434".to_string());
        let v6 = |_: &str| Some("http://[::1]:8000/v1".to_string());
        assert_eq!(recipient("nemotron", &none), None);
        assert_eq!(recipient("ollama:qwen2.5vl:7b", &lo), None);
        assert_eq!(recipient("vllm:x", &v6), None);
        assert_eq!(
            recipient("nemotron", &lan).as_deref(),
            Some("the Nemotron server at gpu-box.lan")
        );
        assert_eq!(
            recipient("openai-compatible:x", &none).as_deref(),
            Some("the OpenAI-compatible server set in the brain's config")
        );
    }

    #[test]
    fn a_brain_on_another_machine_is_a_recipient() {
        assert_eq!(
            brain_recipient("ws://gpu-box.lan:8765/v1/session").as_deref(),
            Some("the brain at gpu-box.lan")
        );
        assert_eq!(brain_recipient("ws://127.0.0.1:8765/v1/session"), None);
        assert_eq!(brain_recipient("ws://[::1]:8765/v1/session"), None);
        assert_eq!(brain_recipient("ws://localhost:8765/v1/session"), None);
    }
}
