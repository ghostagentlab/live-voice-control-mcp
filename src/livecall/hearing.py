"""Hearing the user: is a mic frame a voice (Silero), their words (Apple / Whisper / Parakeet), and the text rules
the call uses on them — fillers, "okay", and telling Claude's own voice coming back through the speakers from the user.
Ported from the original call engine's core.py; the rules and their thresholds are unchanged (each was tuned on real
calls — the notes say when and why)."""
import asyncio
import collections
import json
import os
import pathlib
import re
import struct
import difflib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
SR_IN = 16000
WHISPER = "mlx-community/whisper-small.en-mlx"
PARAKEET = "mlx-community/parakeet-tdt-0.6b-v2"

# Whisper's classic inventions on noise or silence (it learned them from video subtitles)
JUNK = re.compile(r"thanks? (you )?for watching|please subscribe|like and subscribe|subtitles by|"
                  r"see you in the next (video|one)", re.I)

# a lone "uh", "um", "mm": thinking, not talking to Claude — ignored. Judged word by word (a whole-line pattern
# dropped "Mum." and could take minutes on a long "hmmm").
FILLER_WORD = re.compile(r"uh+|um+|uhm+|er+m*|ah+|a+h+|e+h*m+|h?m+", re.I)
# "mm-hmm" / "mhm" / "uh-huh" mean yes, "uh-uh" / "mm-mm" mean no: never just a filler
YES_NO = re.compile(r"\b(m+-?\s?h+m+|mhm+|uh-?\s?huh|uh-uh|m+-m+)\b", re.I)


def unspell(text: str) -> str:
    """Parakeet sometimes spells a sound out letter by letter: "U-H-H." -> "UHH."."""
    return re.sub(r"\b(?:[A-Za-z]-)+[A-Za-z]\b", lambda m: m.group(0).replace("-", ""), text)


def just_filler(text: str) -> bool:
    t = unspell(text)
    words = re.findall(r"[A-Za-z']+", t)
    return bool(words) and not YES_NO.search(t) and all(FILLER_WORD.fullmatch(w) for w in words)


def real_words(text: str) -> list:
    """Words that mean something: not fillers, not a "mm-hmm" / "uh-huh" (a nod while Claude talks)."""
    return [w for w in re.findall(r"[A-Za-z']+", YES_NO.sub(" ", unspell(text))) if not FILLER_WORD.fullmatch(w)]


# Just agreeing — "Okay.", "Yeah, thanks." — while Claude is on it. Not "no" (that's a cancel's shape).
ACKS = ["ok", "okay", "okey", "yeah", "yep", "yup", "yes", "ya", "right", "alright", "all right", "sure", "fine",
        "cool", "great", "nice", "perfect", "lovely", "got it", "thanks", "thank you", "cheers", "oh"]
_ACK = "(?:" + "|".join(ACKS) + ")"
ACK = re.compile(_ACK + "(?: " + _ACK + ")*")


def just_ack(text: str) -> bool:
    words = [w.lower() for w in real_words(text)]
    return bool(words) and bool(ACK.fullmatch(" ".join(words)))


# Words too common to tell the user's voice from Claude's: they turn up in almost anything either says. (27 Oct audit:
# of 21 sounds thrown away as Claude's echo, 17 were the user — "How about the…", "Okay, but I…" — matched on these.)
SMALL = set("""a an the this that these those some any all each every no not i i'm i've i'd i'll me my mine you
you're you've you'd you'll your yours we we're we've we'll our us he he's him his she she's her it it's its they
they're they've them their there there's here is isn't are aren't was wasn't were weren't be been being am do does
did don't doesn't didn't done have has had haven't hasn't can can't could couldn't would wouldn't should shouldn't
will won't shall may might must let let's to of in on at by for with from about as into onto out up down over off
through than then and but or so if because cos what what's how how's why when where who which yes yeah yep yup nope
ok okay oh ah eh um uh er hmm mm hey hi hello well right just like really actually please thanks thank sure alright
fine cool know mean think get got go going gonna want wanna very too also now still even only more much""".split())


def _words(s: str) -> list:
    return re.findall(r"[a-z']+", s.lower().replace("’", "'"))


def _echo_words(heard: str, played: str):
    """The heard words lined up, in order, against what Claude was playing (gaps allowed): (heard words, the ones that
    line up, the ones left over)."""
    h, p = _words(heard), _words(played)
    n, m = len(h), len(p)
    best = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            best[i][j] = best[i + 1][j + 1] + 1 if h[i] == p[j] else max(best[i + 1][j], best[i][j + 1])
    same, left, i, j = [], [], 0, 0
    while i < n and j < m:
        if h[i] == p[j]:
            same.append(h[i])
            i, j = i + 1, j + 1
        elif best[i + 1][j] >= best[i][j + 1]:
            left.append(h[i])
            i += 1
        else:
            j += 1
    return h, same, left + h[i:]


def _back_to_back(h: list, p: list) -> int:
    """The longest stretch of heard words that Claude played exactly so, word after word."""
    best = 0
    for i in range(len(h)):
        for j in range(len(p)):
            k = 0
            while i + k < len(h) and j + k < len(p) and h[i + k] == p[j + k]:
                k += 1
            best = max(best, k)
    return best


def is_echo(heard: str, played: str) -> bool:
    """Claude's own voice coming back through the mic: most of the heard words are, in the same order, words it was
    playing just then — and not only small words, unless three or more come back word after word exactly (27 Oct:
    "…Or we could just chat about…" came back as "Or we could just"; two in a row would have thrown away "Okay, but I")."""
    h, same, _ = _echo_words(heard, played)
    if not h:
        return True                                   # nothing intelligible: not the user talking
    if len(same) >= 2 and any(w not in SMALL for w in same) and len(same) >= 0.6 * len(h):
        return True
    run = _back_to_back(h, _words(played))
    return run >= 3 and run >= 0.6 * len(h)


def his_words_too(heard: str, played: str) -> bool:
    """A sound that began as Claude's echo, heard again with more of it: has the user started talking in it? Words that
    aren't Claude's: three, or two with more than a small word ("Hey, how's it going?" is all small words)."""
    _, _, left = _echo_words(heard, played)
    return len(left) >= 3 or (len(left) >= 2 and any(w not in SMALL for w in left))


def drop_echo_start(heard: str, echo: str, played: str) -> str:
    """A sound that began as Claude's echo, then the user talked: their words are what's left once its opening words are
    taken off — only words the last look heard as echo, and Claude's, in the order it played them."""
    e, p = _words(echo), _words(played)
    j, cut = 0, 0
    for i, m in enumerate(re.finditer(r"[A-Za-z'’]+", heard)):
        w = m.group(0).lower().replace("’", "'")
        if i >= len(e) or w != e[i]:
            break
        try:
            j = p.index(w, j) + 1
        except ValueError:
            break
        cut = m.end()
    return heard[cut:].lstrip(" ,.!?;:-—") or heard


# ---- speech to text on the GPU (Whisper / Parakeet) -----------------------------------------------------------------
_M = {}


def stt(audio: np.ndarray, repo: str = WHISPER, words: str = "", one_pass: bool = False) -> str:
    """Their words in `audio` (16 kHz float). Runs on the GPU queue's thread (GPU_HEAR / GPU_TALKOVER)."""
    import mlx.core as mx
    if "cache_cap" not in _M:          # MLX keeps freed GPU buffers and never hands them back: cap it (grew to 11 GB)
        mx.set_cache_limit(256 * 1024 * 1024)
        _M["cache_cap"] = True
    if repo == PARAKEET:
        if "parakeet" not in _M:                        # loaded the first time a call picks it (~2.5 GB download)
            from parakeet_mlx import from_pretrained
            _M["parakeet"] = from_pretrained(PARAKEET)
        from parakeet_mlx.audio import get_logmel
        m = _M["parakeet"]
        if len(audio) < m.preprocessor_config.hop_length:
            return ""
        # one greedy pass. The mel needs float32 audio (bf16 in breaks get_logmel's shapes); the model runs in bf16.
        mel = get_logmel(mx.array(audio.astype(np.float32)), m.preprocessor_config).astype(mx.bfloat16)
        text = m.generate(mel)[0].text
        mx.clear_cache()
        return text.strip()
    import mlx_whisper
    r = mlx_whisper.transcribe(audio, path_or_hf_repo=repo, language="en", initial_prompt=words or None,
                               condition_on_previous_text=False, **({"temperature": 0.0} if one_pass else {}))
    mx.clear_cache()
    return (r.get("text") or "").strip()


# ---- is it a voice? (Silero VAD, ONNX on the CPU, ~0.2 ms a frame) -------------------------------------------------
# Loudness alone took typing, coughs and bumps for talking (23 Oct). Model file from the silero-vad 6.2.3 wheel (MIT).
VAD_ON, VAD_OFF = 0.5, 0.35                      # a voice starts above ON and carries on above OFF (Silero's pair)
_VAD = {}


def _vad_session():
    if "s" not in _VAD:                          # loaded on first use, not at import (the server starts in every
        import onnxruntime as ort               # Claude Code session; only a call needs it)
        o = ort.SessionOptions()
        o.intra_op_num_threads = o.inter_op_num_threads = 1
        _VAD["s"] = ort.InferenceSession(str(HERE / "models" / "silero_vad.onnx"), sess_options=o,
                                         providers=["CPUExecutionProvider"])
    return _VAD["s"]


class SpeechProb:
    """Silero's score (0–1) that a 512-sample mic frame is a human voice. It carries a little memory from frame to
    frame, so each call has its own."""

    def __init__(self):
        self.state = np.zeros((2, 1, 128), np.float32)
        self.ctx = np.zeros((1, 64), np.float32)
        self.p = 0.0

    def __call__(self, x: np.ndarray) -> float:
        if len(x) != 512:                                # Silero takes exactly 512 samples at 16 kHz
            return self.p
        inp = np.concatenate([self.ctx, x[None, :]], axis=1)
        out, self.state = _vad_session().run(None, {"input": inp, "state": self.state,
                                                    "sr": np.array(SR_IN, np.int64)})
        self.ctx = inp[:, -64:]
        self.p = float(out[0][0])
        return self.p


# ---- Apple's on-device recognizer (macOS 26+) -------------------------------------------------------------------------
APPLE = HERE / "apple" / "apple_stt"     # built from apple/apple_stt.swift (build line at its top)


class AppleSTT:
    """Apple's recognizer in a helper process. The mic audio goes in while the user talks, so their words are written
    as they speak; when they stop, one flush returns them (~0.05–0.2 s)."""

    def __init__(self, locale="en-GB", words=""):
        self.locale, self.words = locale, words

    async def start(self):
        self.p = await asyncio.create_subprocess_exec(
            str(APPLE), self.locale, self.words, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL, env=dict(os.environ))
        line = await asyncio.wait_for(self.p.stdout.readline(), 120)   # (first run on a Mac: downloads the model)
        if b'"ready"' not in line:
            raise RuntimeError(f"apple_stt didn't start: {line[:200]!r}")
        self.waiting = collections.deque()             # flushes not answered yet, in order
        self.dead = False
        self.reader = asyncio.create_task(self._read())

    def _send(self, kind: bytes, payload: bytes = b""):
        if self.dead:
            return
        try:
            self.p.stdin.write(kind + struct.pack("<I", len(payload)) + payload)
        except (BrokenPipeError, ConnectionResetError, RuntimeError):
            self.dead = True

    def begin(self, frames):                         # they started talking: a fresh utterance, with the lead-in
        self._send(b"B")
        for f in frames:
            self.audio((np.clip(f, -1, 1) * 32767).astype(np.int16).tobytes())

    def audio(self, pcm: bytes):
        self._send(b"A", pcm)

    def flush(self) -> asyncio.Future:               # they stopped: their words for this utterance
        fut = asyncio.get_running_loop().create_future()
        if self.dead:
            fut.set_exception(RuntimeError("apple_stt stopped"))
            return fut
        self.waiting.append(fut)
        self._send(b"F")
        return fut

    async def _read(self):
        async for line in self.p.stdout:
            try:
                m = json.loads(line)
            except ValueError:
                continue
            if "flush" in m and self.waiting:
                fut = self.waiting.popleft()
                if not fut.done():
                    fut.set_result(m.get("text") or "")
        self.dead = True                             # the helper ended: fail whatever is still waiting
        while self.waiting:
            fut = self.waiting.popleft()
            if not fut.done():
                fut.set_exception(RuntimeError("apple_stt stopped"))

    async def close(self):
        self.dead = True
        if self.p.returncode is None:
            self.p.kill()
            await self.p.wait()
        self.reader.cancel()


# ---- the name check (core.py name_fix / stt_name), for every word on the user's list instead of the one name -----
def list_words(entries):
    """The words of the user's list the name check looks for (lower case -> as the user wrote it): each one-word entry,
    as core.py's check looks for its one name. Entries of several words still go to Whisper as
    hints, but aren't swapped in; words under 3 letters are left out (too easily heard by chance)."""
    return {e.strip().lower(): e.strip() for e in entries
            if re.fullmatch(r"[A-Za-z0-9']{3,}", e.strip())}


def check_names(audio: np.ndarray, own: str, words: str, names: dict):
    """The name check: Whisper with the word list, ONE pass, on the same clip (its default retries up to 6 passes on
    unclear sound and held the GPU: 3.57 s on a "Mm-hmm.", core.py stt_name). Returns (what Whisper heard, the main
    engine's sentence with the list's words put in where Whisper heard them)."""
    heard = stt(audio, WHISPER, words, one_pass=True)
    return heard, name_fix(own, heard, names)


def name_fix(text: str, whisper: str, names: dict) -> str:
    """Put a word from the list into the main engine's sentence where Whisper (with the word list) heard it; every
    other word stays the main engine's. Only the list's words are taken from Whisper — any other difference is ignored.
    (core.py name_fix, line for line, with "a word on the list the sentence doesn't have" for the one name.)"""
    a, b = re.findall(r"[A-Za-z0-9']+|[^A-Za-z0-9'\s]+", text), re.findall(r"[A-Za-z0-9']+", whisper)
    have = {w.lower() for w in a}
    new = lambda w: w.lower() in names and w.lower() not in have      # noqa: E731
    if not any(new(w) for w in b):
        return text
    idx = [i for i, w in enumerate(a) if re.match(r"[A-Za-z0-9']", w)]   # word positions (punctuation kept)
    words = [a[i].lower() for i in idx]
    out = list(a)
    for op, i1, i2, j1, j2 in reversed(difflib.SequenceMatcher(None, words, [w.lower() for w in b]).get_opcodes()):
        blk = [w.lower() for w in b[j1:j2]]
        hit = next((w for w in blk if new(w)), None)
        if op == "equal" or hit is None:
            continue
        name = names[hit]
        if op == "insert":                              # Whisper heard a word the main engine left out
            pos = idx[i1] if i1 < len(idx) else len(a)
            out[pos:pos] = [name]
        elif blk == [hit] or i2 - i1 <= 1:              # the block IS the name ("tail scale" -> Tailscale)
            out[idx[i1]:idx[i2 - 1] + 1] = [name]
        else:                                           # keep the other words, swap only the one at the name's place
            k = idx[i1 + min(blk.index(hit), i2 - i1 - 1)]
            out[k:k + 1] = [name]
    return re.sub(r"\s+([^\w\s'])", r"\1", " ".join(out))     # no space before punctuation
