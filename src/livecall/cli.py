"""`livecall setup` and `livecall doctor`, run by the user in a terminal. (`livecall` with nothing after it is the
server Claude Code starts: main.py.)

setup: downloads the models (with the downloader's own progress bars), adds the plugin to Claude Code, and, after
showing the change and asking, lets Claude use the `reply` tool without a prompt each time.
doctor: checks the same things and changes nothing."""
import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys

from . import settings as cfg

HERE = pathlib.Path(__file__).parent
REPLY_TOOL = "mcp__plugin_livecall_livecall__reply"
START = "claude --dangerously-load-development-channels plugin:livecall@livecall"
ECAPA = HERE / "models" / "ecapa_voice.pt"          # the voice check's model, in the package (voiceid.MODEL)


def marketplace():
    """The folder Claude Code adds the plugin from: inside the installed package, or the repo when run from source."""
    for d in (HERE / "market", HERE.parent.parent):
        if (d / ".claude-plugin" / "marketplace.json").is_file():
            return d
    return None


def claude_settings():
    """Claude Code's own user settings file."""
    return pathlib.Path(os.environ.get("CLAUDE_CONFIG_DIR") or pathlib.Path.home() / ".claude") / "settings.json"


def claude(*args):
    exe = shutil.which("claude")
    if not exe:
        return None
    try:
        # (stdin closed: it must not swallow what the user types for our own question)
        return subprocess.run([exe, *args], capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return None


def plugin_installed():
    r = claude("plugin", "list", "--json")
    try:
        return any(p.get("id") == "livecall@livecall" and p.get("enabled") for p in json.loads(r.stdout))
    except (AttributeError, ValueError, TypeError):
        return False


def reply_allowed():
    """Is the reply tool allowed in the user's Claude Code settings? None: the file can't be read as JSON."""
    f = claude_settings()
    if not f.exists():
        return False
    try:
        return REPLY_TOOL in ((json.loads(f.read_text()).get("permissions") or {}).get("allow") or [])
    except (OSError, ValueError, AttributeError):
        return None


def downloaded(repo):
    """Is the model on this Mac already? (Only the files a model needs are fetched, so one of them is looked for.)"""
    from huggingface_hub import try_to_load_from_cache
    return isinstance(try_to_load_from_cache(repo, "config.json"), str)


def models_for(s):
    """(what it's for, model) for the settings as they are: the voice, and what listens."""
    from .hearing import PARAKEET, WHISPER
    from .voice import KOKORO
    listens = cfg.public(s)["listening"]
    out = [("Claude's voice", KOKORO),
           ("listening (Parakeet)", PARAKEET) if listens == "parakeet" else ("the talk-over check (Whisper)", WHISPER)]
    if listens == "parakeet" and cfg.word_list(s):
        out.append(("the name check (Whisper)", WHISPER))
    return out


# -- doctor -----------------------------------------------------------------------------------------------------------
def checks():
    """[(ok, name, what to do when it isn't ok)]; ok None = worth knowing, not a fault."""
    s = cfg.load()
    shown = cfg.public(s)
    out = [(platform.system() == "Darwin" and platform.machine() == "arm64", "A Mac with Apple silicon",
            "livecall only runs on a Mac with an M-series chip."),
           (sys.version_info >= (3, 12), f"Python {platform.python_version()}", "Python 3.12 or newer is needed.")]
    v = claude("--version")
    out.append((bool(v and v.returncode == 0), "Claude Code" + (f" {v.stdout.split()[0]}" if v and v.stdout.split() else ""),
                "Install Claude Code and make sure `claude` works in this terminal."))
    for cmd in ("livecall", "livecall-hook"):
        out.append((bool(shutil.which(cmd)), f"`{cmd}` is on your PATH",
                    "Claude Code starts it by that name. Install with `uv tool install live-voice-control-mcp`, then run "
                    "`uv tool update-shell` and open a new terminal."))
    out.append((plugin_installed(), "The livecall plugin is in Claude Code", "Run `livecall setup`."))
    allowed = reply_allowed()
    out.append((True if allowed else None, "Claude may speak on the call without asking each time" if allowed else
                "Claude Code will ask before it speaks on the call (the reply tool isn't pre-allowed)",
                "Run `livecall setup` to allow it, or pick \"always allow\" the first time it asks."))
    for what, repo in models_for(s):
        out.append((downloaded(repo), f"Model for {what} is downloaded", "Run `livecall setup`."))
    out.append(((HERE / "models" / "silero_vad.onnx").is_file(), "The voice detector is in place", "Reinstall livecall."))
    if shown["listening"] == "apple":
        out.append(((HERE / "apple" / "apple_stt").is_file(), "Apple listening's helper is in place",
                    "Reinstall livecall, or switch Listening to Parakeet in Settings."))
    hold = sorted(f.name for f in (HERE / "web" / "hold").glob("*.wav"))
    out.append((bool(hold) or None, f"Hold music: {len(hold)} piece(s)", "Reinstall livecall."))
    out.append((True if s.get("api_key") else None,
                f"Quick voice: a key is saved ({shown['provider']})" if s.get("api_key") else
                "Quick voice: no API key yet, so everything goes straight to Claude Code (slower)",
                "Add a key in the call page's Settings."))
    out.append((True if ECAPA.exists() else None, "The voice check's model is installed" if ECAPA.exists() else
                "The voice check's model isn't installed, so every voice is answered", "Reinstall livecall."))
    if ECAPA.exists():
        learned = (cfg.HOME / "voiceprint.npy").exists()
        out.append((True if learned else None, "Your voice is learned" if learned else
                    "Your voice isn't learned yet, so every voice is answered",
                    "Call page → Settings → Learn my voice."))
    return out


def doctor():
    bad = 0
    for ok, name, fix in checks():
        print(f"  {'✓' if ok else '·' if ok is None else '✗'} {name}")
        if not ok:
            print(f"      {fix}")
        bad += ok is False
    print(f"\nSettings: {cfg.FILE}\nStart a call: {START}\n   then say or type: start a call")
    print("\nAll good." if not bad else f"\n{bad} thing(s) to fix, marked ✗.")
    return 1 if bad else 0


# -- setup ------------------------------------------------------------------------------------------------------------
def allow_reply(ask=input):
    """Let Claude use the reply tool without a prompt: one line in Claude Code's user settings, shown first."""
    f = claude_settings()
    state = reply_allowed()
    if state:
        print("  Already allowed.")
        return True
    if state is None:
        print(f"  {f} couldn't be read, so it's left alone. To allow it yourself, add \"{REPLY_TOOL}\" to "
              "permissions.allow there.")
        return False
    print(f"  This adds one line to {f}:\n      \"permissions\": {{\"allow\": [… \"{REPLY_TOOL}\"]}}\n"
          "  Without it Claude Code asks for your OK each time Claude wants to speak.")
    if not sys.stdin.isatty() and ask is input:
        print("  (Not asked: this isn't a terminal. Run `livecall setup` in a terminal to add it.)")
        return False
    if ask("  Add it? [y/N] ").strip().lower() not in ("y", "yes"):
        print("  Left as it is.")
        return False
    d = json.loads(f.read_text()) if f.exists() else {}
    if f.exists():
        shutil.copy2(f, f.with_name(f.name + ".before-livecall"))       # the file as it was
    d.setdefault("permissions", {}).setdefault("allow", []).append(REPLY_TOOL)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + ".tmp")
    tmp.write_text(json.dumps(d, indent=2) + "\n")
    if f.exists():
        shutil.copymode(f, tmp)
    os.replace(tmp, f)
    print("  Added." + (f" (The file as it was: {f.name}.before-livecall)" if f.with_name(f.name + ".before-livecall").exists() else ""))
    return True


def add_plugin():
    if plugin_installed():
        print("  Already there.")
        return True
    m = marketplace()
    if not shutil.which("claude") or m is None:
        print("  `claude` wasn't found in this terminal." if m else "  The plugin files are missing: reinstall livecall.")
        return False
    for args in (("plugin", "marketplace", "add", str(m)), ("plugin", "install", "livecall@livecall")):
        r = claude(*args)
        said = (r.stdout + r.stderr).strip() if r else "no answer"
        known = args[1] == "marketplace" and "already" in said.lower()      # (added by an earlier setup)
        if (r is None or r.returncode != 0) and not known:
            print(f"  `claude {' '.join(args)}` didn't work:\n  {said[:400]}")
            return False
    print("  Added.")
    return True


def get_models(s):
    """Load each model once: the first time that downloads it, with the downloader's progress bars."""
    import numpy as np
    from . import hearing, voice
    ok = True
    for what, repo in models_for(s):
        print(f"  {what}: {repo}" + ("" if downloaded(repo) else "  (downloading…)"))
        try:
            if repo == voice.KOKORO:
                voice._synth("Ready.", cfg.voice_of(s))
            else:
                hearing.stt(np.zeros(hearing.SR_IN, np.float32), repo)
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"  That didn't work: {e}")
    return ok


def setup(ask=input):
    s = cfg.load()
    if not (platform.system() == "Darwin" and platform.machine() == "arm64"):
        print("livecall only runs on a Mac with Apple silicon (an M-series chip).")
        return 1
    print("1. Models (a few GB the first time; they stay on this Mac)")
    models = get_models(s)
    print("\n2. The plugin in Claude Code (the call's tools and its progress and stop signals)")
    plugin = add_plugin()
    print("\n3. Letting Claude speak on the call without asking each time")
    allow_reply(ask)
    print("\n4. Check")
    missing = [c for c in ("livecall", "livecall-hook") if not shutil.which(c)]
    if missing:
        print(f"  {' and '.join(missing)} not on your PATH: run `uv tool update-shell`, open a new terminal, and "
              "run `livecall doctor`.")
    if models and plugin and not missing:
        print(f"  Ready.\n\nStart Claude Code like this:\n  {START}\nthen say or type: start a call\n"
              "The call page opens in your browser. Its Settings has the API key, your name, the voice and the rest.")
        return 0
    print("  Not everything worked; see above. `livecall doctor` shows what's left.")
    return 1


def run(argv):
    if argv[0] == "setup":
        return setup()
    if argv[0] == "doctor":
        return doctor()
    print("livecall: started by Claude Code with nothing after it.\n  livecall setup    get the models and add the "
          "plugin to Claude Code\n  livecall doctor   check that everything is in place")
    return 0 if argv[0] in ("-h", "--help", "help") else 2
