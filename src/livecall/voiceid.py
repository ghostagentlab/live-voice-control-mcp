"""Whose voice is it? The voice check: each sound on the call is scored against the user's voiceprint, so a faint
voice that isn't theirs (the TV across the room) is ignored. Ported from the original call engine's voiceid.py: SpeechBrain's
ECAPA speaker model (VoxCeleb) packed into one TorchScript file (ecapa_voice.pt), ~10 ms per second of sound on two
CPU threads. Only the frames Silero calls a voice are looked at (a clip is often more silence than voice).

The user's voiceprint is made by "Learn my voice" on the call page (learn, below): they read aloud for half a minute.
Without a voiceprint, or without the model file, there is no voice check and the call works as before.
Claude's own voice has a print too (claude_voice: made once from a few lines in that voice), so its echo can be told
from the user even when the words come out garbled."""
import os
import pathlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .hearing import SR_IN, SpeechProb

HOME = pathlib.Path(os.environ.get("LIVECALL_HOME", pathlib.Path.home() / ".livecall"))
MODEL = pathlib.Path(__file__).parent / "models" / "ecapa_voice.pt"   # (in the package: models/NOTICE.md)
PRINT = HOME / "voiceprint.npy"
LEARN_CLIP_S = 3.0                                           # the reading is cut into clips this long, one print each
LEARN_MIN_S = 8.0                                            # this much voice is needed to make a voiceprint
POOL = ThreadPoolExecutor(1, thread_name_prefix="voiceid")   # one at a time, beside the GPU queues
_M = {}                                                      # net, torch, user, voices — once loaded
# typical call lines, spoken once in Claude's voice to make its print (make_voices.py did this for her voice)
CLAUDE_LINES = ["Sure, let me have a look at that for you.", "Okay.", "Got it.", "One moment.",
                "Still checking, almost there.", "That's done, the tests pass now.",
                "I found three files that use it, and I've updated each of them.", "Would you like me to go ahead?",
                "Yes, I can hear you loud and clear.", "Not sure about that one, let me look.",
                "The build finished about two minutes ago, with no errors.", "Shall I stop it?"]
_loading = threading.Lock()
ENABLED = True                                               # Settings -> "Only answer my voice" (set at call start)


def load():
    """Load the model and the user's voiceprint (~1 s, in the background at start-up). False: no model file."""
    with _loading:
        if "net" not in _M:
            if not MODEL.exists():
                return False
            import torch
            torch.set_num_threads(2)
            net = torch.jit.load(str(MODEL)).eval()
            with torch.no_grad():
                net(torch.zeros(1, 16000))                      # (the first run is the slow one)
            _M.update(net=net, torch=torch, voices={})
        _M["user"] = np.load(PRINT) if PRINT.exists() else None
    return True


def on():
    """Is there a voice check (the model and the user's voiceprint are loaded, and Settings hasn't switched it off)?"""
    return ENABLED and _M.get("user") is not None


def voiced_part(x):
    """The frames Silero calls a voice (≥ 0.35), each with its neighbours; and how many seconds of it are ≥ 0.5."""
    v, keep = SpeechProb(), []
    frames = [x[i:i + 512] for i in range(0, len(x) - 511, 512)]
    ps = [v(f) for f in frames]
    for i, p in enumerate(ps):
        if p >= 0.35 or (i and ps[i - 1] >= 0.35) or (i + 1 < len(ps) and ps[i + 1] >= 0.35):
            keep.append(frames[i])
    return (np.concatenate(keep) if keep else x[:0]), round(sum(p >= 0.5 for p in ps) * 0.032, 2)


def _print_of(x):
    with _M["torch"].no_grad():
        e = _M["net"](_M["torch"].from_numpy(np.ascontiguousarray(x))[None])[0].numpy()
    return e / np.linalg.norm(e)


def claude_voice(name, synth):
    """The print of Claude's own voice `name`, made the first time from CLAUDE_LINES (synth(text) -> that line at
    16 kHz) and kept in HOME/voice_<name>.npy. Nothing without the model file."""
    if not load() or name in _M["voices"]:
        return
    p = HOME / f"voice_{name}.npy"
    if not p.exists():
        es = []
        for line in CLAUDE_LINES:
            x = np.asarray(synth(line), np.float32)
            xv, _ = voiced_part(x)
            es.append(_print_of(xv if len(xv) >= 8000 else x))
        e = np.mean(es, 0)
        HOME.mkdir(parents=True, exist_ok=True)
        np.save(p, (e / np.linalg.norm(e)).astype(np.float32))
    _M["voices"][name] = np.load(p)


def score(audio, voice=None):
    """How close this sound is to the user's voiceprint and to Claude's own voice `voice` (cosine, −1…1), with how
    much voice is in it and how loud — or None when there's no voice check."""
    if not on():
        return None
    t0 = time.perf_counter()
    x, voiced = voiced_part(np.asarray(audio, np.float32))
    level = float(np.sqrt(np.mean(x * x))) if len(x) else 0.0
    if len(x) < 8000:                                           # under half a second of voice: the whole sound
        x = np.asarray(audio, np.float32)
    e = _print_of(x)
    claude = _M["voices"].get(voice)
    return {"user": round(float(e @ _M["user"]), 3),
            "claude": round(float(e @ claude), 3) if claude is not None else None, "voiced": voiced,
            "level": round(level, 4),
            "ms": round((time.perf_counter() - t0) * 1000), "at": time.time()}


def learn(audio):
    """Make the user's voiceprint from them reading aloud: the average of its clips' prints (as
    the original engine's make_prints.py averaged real call clips), voice frames only. Returns (seconds of
    voice heard, saved?) — under LEARN_MIN_S of voice nothing is saved. None: no model file."""
    if not load():
        return None
    x, _ = voiced_part(np.asarray(audio, np.float32))
    secs = round(len(x) / SR_IN, 1)
    if secs < LEARN_MIN_S:
        return secs, False
    n = int(LEARN_CLIP_S * SR_IN)
    p = np.mean([_print_of(x[i:i + n]) for i in range(0, len(x) - n + 1, n)], 0)
    p = (p / np.linalg.norm(p)).astype(np.float32)
    HOME.mkdir(parents=True, exist_ok=True)
    np.save(PRINT, p)
    os.chmod(PRINT, 0o600)
    _M["user"] = p
    return secs, True
