"""Claude's voice: Kokoro-82M on the Mac's GPU (MLX). Loaded the first time it's needed, on the shared GPU queue
(behind hearing the user). Ported from the original call engine's core.py synth()."""
import re

import numpy as np

from .gpu import GPU_VOICE
from .settings import DEFAULT_VOICE

KOKORO = "mlx-community/Kokoro-82M-bf16"
SR_OUT = 24000

_M = {}


def _load():
    import mlx.core as mx
    from kokoro_onnx.tokenizer import Tokenizer
    from mlx_audio.tts.utils import load_model
    # MLX keeps freed GPU buffers for reuse and never hands them back; cap it (it grew to 11 GB on 22 Oct)
    mx.set_cache_limit(256 * 1024 * 1024)
    _M["kokoro"] = load_model(KOKORO)
    _M["tok"] = Tokenizer()
    _M["packs"] = {}


INDIAN = {"in_omega": "hm_omega"}     # Indian English: a Hindi voice reading en-us phonemes rewritten by _indianise
SPEED = {"in_omega": 1.2}             # talking speed per voice (the Indian one a bit faster); others 1.0


def _indianise(ph: str) -> str:
    """en-us phonemes -> a strong Indian-English accent (the dashboard's voice.py, unchanged)."""
    ph = ph.replace("ɾ", "ʈ")                     # en-us flapped t ("better") -> hard retroflex t
    ph = re.sub(r"t(?!ʃ)", "ʈ", ph)               # retroflex t, but keep "ch"
    ph = re.sub(r"d(?!ʒ)", "ɖ", ph)               # retroflex d, but keep "j"
    ph = ph.replace("θ", "tʰ").replace("ð", "d")  # th -> t / d
    ph = ph.replace("ɚ", "əɾ").replace("ɹ", "ɾ")  # tapped, pronounced r
    ph = ph.replace("w", "ʋ").replace("v", "ʋ")   # w = v
    ph = ph.replace("eɪ", "eː").replace("oʊ", "oː")   # flat vowels ("came", "go")
    return ph.replace("ɜː", "əɾ").replace("ʌ", "ə").replace("æ", "ɛ")


def _pack(voice):
    """A voice: one Kokoro voice name ("in_omega" included), or a blend [(name, weight), ...]."""
    key = voice if isinstance(voice, str) else tuple(map(tuple, voice))
    if key not in _M["packs"]:
        import mlx.core as mx
        from huggingface_hub import snapshot_download
        blend = [(INDIAN.get(voice, voice), 1.0)] if isinstance(voice, str) else voice
        d = snapshot_download(KOKORO, allow_patterns=[f"voices/{n}.safetensors" for n, _ in blend])
        pack = None
        for n, w in blend:
            v = mx.load(f"{d}/voices/{n}.safetensors")["voice"] * w
            pack = v if pack is None else pack + v
        _M["packs"][key] = pack
    return _M["packs"][key]


def lang_of(voice):
    """The pronunciation rules a voice reads with. core.py synth(): "en-us" for a* (American) and j* (Japanese voices
    reading English), else "en-gb" — which is also what all four of the dashboard's blends get, by their names
    (mx_…, oz_…). So here a blend is "en-us" only when every voice in it is an a* or j* one."""
    names = [voice] if isinstance(voice, str) else [n for n, _ in voice]
    return "en-us" if all(n[0] in "aj" or n in INDIAN for n in names) else "en-gb"


def _synth(text, voice):
    if "kokoro" not in _M:
        _load()
    pack = _pack(voice)
    if isinstance(voice, str) and voice in INDIAN:          # its accent rewrite (core.py synth)
        ps = _indianise(_M["tok"].phonemize(text, "en-us"))[:500]
    else:
        ps = _M["tok"].phonemize(text, lang_of(voice))[:500]
    if not ps.strip():
        return np.zeros(0, np.float32)
    speed = SPEED.get(voice, 1.0) if isinstance(voice, str) else 1.0
    out = _M["kokoro"](ps, pack[len(ps) - 1], speed, return_output=True)
    a = np.array(out.audio, dtype=np.float32).ravel()
    loud = np.flatnonzero(np.abs(a) > 0.01)
    if not len(loud):
        return a[:0]
    # MLX Kokoro pads ~0.27 s of silence in front and ~0.7 s behind: cut both, keep a natural gap
    return a[max(0, loud[0] - int(0.03 * SR_OUT)):loud[-1] + int(0.12 * SR_OUT)]


def key(voice):
    """A short name for a voice or a blend ("af_heart", "jf_alpha30+bf_isabella70"): what its voiceprint is kept under."""
    return voice if isinstance(voice, str) else "+".join(f"{n}{round(w * 100)}" for n, w in voice)


def synth(text, voice=DEFAULT_VOICE):
    """Text -> float32 audio at 24 kHz, on the GPU queue (a Future)."""
    return GPU_VOICE.submit(_synth, text, voice)


def warm(voice=DEFAULT_VOICE):
    """Load the model and the voice now, so the first real line isn't slow."""
    return synth("Ready.", voice)


def speakable(s):
    """What the voice should say for a piece of text: no links, no markdown symbols."""
    s = re.sub(r"https?://\S+", "a link", s)
    s = re.sub(r"`([^`]*)`", r"\1", s)
    s = re.sub(r"[*_#>|]+", " ", s)
    return " ".join(s.split())


def sentences(text):
    """Split into sentences, so the first one can play while the next is made."""
    parts = re.split(r"(?<=[.!?])\s+", speakable(text))
    return [p for p in parts if p.strip()]


REACT = {"yeah", "yep", "yes", "sure", "right", "well", "oh", "ah", "alright", "great", "nice", "hey"}


class Chunker:
    """Streamed text -> phrases to voice. The first phrase goes as early as it sounds natural (an opening "Yeah," the
    moment it lands); after that whole sentences, so the voice keeps its flow. (core.py Chunker, unchanged.)"""

    def __init__(self):
        self.buf, self.first = "", True

    def feed(self, s):
        self.buf += s
        out = []
        while True:
            words = self.buf.split()
            cut = None
            if self.first:
                m = re.search(r"[,.!?;:—](\s|$)", self.buf)
                if m and self.buf[:m.end()].split():
                    cut = m.end()
                elif len(words) == 1 and words[0].lower() in REACT:
                    cut = len(self.buf)
                if cut is None and len(words) >= 12:
                    cut = self._after_words(10)
            else:
                for m in re.finditer(r"[.!?](\s|$)", self.buf):
                    if len(self.buf[:m.end()].split()) >= 2:
                        cut = m.end()
                        break
                if cut is None and len(words) >= 30:
                    cut = self._after_words(25)
            if cut is None:
                return out
            out.append(self.buf[:cut].strip())
            self.buf, self.first = self.buf[cut:], False

    def _after_words(self, n):
        return list(re.finditer(r"\S+", self.buf))[n - 1].end()

    def flush(self):
        rest, self.buf = self.buf.strip(), ""
        return [rest] if rest else []
