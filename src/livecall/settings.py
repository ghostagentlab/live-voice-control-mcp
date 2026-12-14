"""The Settings file: ~/.livecall/settings.json, readable only by the user. The call page's Settings panel shows and
changes it through public() and update(); the API key goes in but is never given back out."""
import json
import os
import pathlib

HOME = pathlib.Path(os.environ.get("LIVECALL_HOME", pathlib.Path.home() / ".livecall"))
FILE = HOME / "settings.json"
OPENROUTER_URL = "https://openrouter.ai/api"
DEFAULT_VOICE = "af_heart"
# the Kokoro voices (the dashboard's voice.py list): US, UK, and the Japanese ones reading English
VOICES = ["af_alloy", "af_aoede", "af_bella", "af_heart", "af_jessica", "af_kore", "af_nicole",
          "af_nova", "af_river", "af_sarah", "af_sky", "am_adam", "am_echo", "am_eric",
          "am_fenrir", "am_liam", "am_michael", "am_onyx", "am_puck", "am_santa",
          "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
          "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
          "jf_alpha", "jf_gongitsune", "jf_nezumi", "jf_tebukuro", "jm_kumo"]
# the original engine's named voices: blends picked from samples, and the Indian English one (a Hindi
# Kokoro voice reading English, with an accent rewrite, a bit faster, and it says "sir")
PRESETS = {"mx_alpha50": [("jf_alpha", 0.5), ("bf_isabella", 0.5)],
           "mx_alpha30": [("jf_alpha", 0.3), ("bf_isabella", 0.7)],
           "mx_alpha70": [("jf_alpha", 0.7), ("bf_isabella", 0.3)],
           "oz_daniel70": [("bm_daniel", 0.7), ("bm_fable", 0.3)],
           "in_omega": "in_omega"}
CHOICES = VOICES + list(PRESETS)                       # what Voice A can be (Voice B: the single voices)
SAMPLE = "Hi, this is how I sound. Okay, got it, let me have a think."     # (chat.html SAY.preview)


def load():
    try:
        d = json.loads(FILE.read_text())
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def save(d):
    HOME.mkdir(parents=True, exist_ok=True)
    tmp = FILE.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)     # the key is in it: the user only
    with os.fdopen(fd, "w") as f:
        json.dump(d, f, indent=1)
    os.chmod(tmp, 0o600)
    os.replace(tmp, FILE)


def provider(s):
    """"anthropic" (no address), "openrouter", or "other" (an Anthropic-compatible service at base_url)."""
    url = s.get("base_url") or ""
    return "openrouter" if "openrouter.ai" in url else "other" if url else "anthropic"


def voice_of(s):
    """The voice to speak with: one Kokoro voice name, "in_omega", or a blend [(a, weight), (b, weight)] (voice.py).
    A named voice (PRESETS) is used as it is: Voice B and the mix don't apply to it."""
    a = s.get("voice") if s.get("voice") in CHOICES else DEFAULT_VOICE
    if a in PRESETS:
        p = PRESETS[a]
        return p if isinstance(p, str) else list(p)
    b = s.get("voice_b") if s.get("voice_b") in VOICES else None
    mix = min(100, max(0, int(s.get("mix", 100))))              # how much of voice A, in percent
    if not b or b == a or mix == 100:
        return a
    if mix == 0:
        return b
    return [(a, mix / 100), (b, 1 - mix / 100)]


def word_list(s):
    """The user's own words (names, projects), from one per line."""
    return [w.strip() for w in str(s.get("words") or "").splitlines() if w.strip()]


def public(s):
    """What the Settings page is shown. Never the key: only whether one is set."""
    return {"provider": provider(s), "base_url": s.get("base_url") or "" if provider(s) == "other" else "",
            "has_key": bool(s.get("api_key")), "name": s.get("name") or "",
            "listening": s.get("listening") if s.get("listening") in ("parakeet", "apple") else "parakeet",
            "voice": s.get("voice") if s.get("voice") in CHOICES else DEFAULT_VOICE,
            "voice_b": s.get("voice_b") if s.get("voice_b") in VOICES else "",
            "mix": min(100, max(0, int(s.get("mix", 100)))), "words": "\n".join(word_list(s)),
            "voice_check": s.get("voice_check", True) is not False, "hold_music": s.get("hold_music", True) is not False}


def update(changes):
    """Apply what the Settings page sent and save. Unknown fields are ignored; an empty key leaves the saved one."""
    s = load()
    c = changes if isinstance(changes, dict) else {}
    if c.get("provider") in ("anthropic", "openrouter", "other"):
        url = str(c.get("base_url") or "").strip() if c["provider"] == "other" else ""
        if c["provider"] == "other" and not url.startswith(("https://", "http://")):
            raise ValueError("The other address must start with https:// or http://")
        if c["provider"] != provider(s) or url != (s.get("base_url") or "" if provider(s) == "other" else ""):
            s.pop("model", None)                                # a model name belongs to the service it was set for
        s.pop("base_url", None)
        if c["provider"] == "openrouter":
            s["base_url"] = OPENROUTER_URL
        elif c["provider"] == "other":
            s["base_url"] = url
    if c.get("clear_key"):
        s.pop("api_key", None)
    elif isinstance(c.get("api_key"), str) and c["api_key"].strip():
        s["api_key"] = c["api_key"].strip()
    if "name" in c:
        s["name"] = " ".join(str(c["name"]).split())[:40]
    if c.get("listening") in ("parakeet", "apple"):
        s["listening"] = c["listening"]
    if c.get("voice") in CHOICES:
        s["voice"] = c["voice"]
    if "voice_b" in c:
        s["voice_b"] = c["voice_b"] if c["voice_b"] in VOICES else ""
    if "mix" in c:
        s["mix"] = min(100, max(0, int(c["mix"])))
    if "words" in c:
        s["words"] = "\n".join(w.strip()[:60] for w in str(c["words"]).splitlines() if w.strip())[:2000]
    for k in ("voice_check", "hold_music"):
        if k in c:
            s[k] = bool(c[k])
    save(s)
    return s
