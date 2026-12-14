"""The audio join (core.py's `carry`): the user started talking again before their last words had been read, so that
audio is kept and read again as one clip with what they say next. No models: the speech-to-text is a stand-in."""
import asyncio
import time

import numpy as np

from livecall import hearing, voiceid
from livecall.listener import SR_IN, Listener


async def test_words_they_carried_on_from_are_read_again_as_one_clip(monkeypatch):
    clips = []

    def stt(audio, repo, words=""):
        clips.append(len(audio))
        time.sleep(0.3)                                 # slow enough for them to start talking again meanwhile
        return "can you check" if len(clips) == 1 else "can you check why the tests are failing"

    monkeypatch.setattr(hearing, "stt", stt)
    monkeypatch.setattr(voiceid, "on", lambda: False)
    heard, log = [], []

    async def on_heard(tid, text, t):
        heard.append((text, t["start"]))

    ears = Listener(lambda m: None, on_heard, log=lambda kind, **kw: log.append(kind))

    def they_say(secs, started):
        ears.speech, ears.buf = True, [np.zeros(int(secs * SR_IN), np.float32)]
        ears.t_start, ears.t_last = started, started + secs
        ears.endpoint(started + secs + 0.1, "pause", None)

    t0 = time.time()
    they_say(1.0, t0)                                   # "can you check" — a short pause — and it's being read...
    await asyncio.sleep(0.1)
    ears.barge.set()                                    # ...when they carry on (listener.barge_in)
    await ears.task
    assert heard == [] and "carried" in log             # not passed on: kept for what comes next
    assert ears.carry is not None and len(ears.carry) == SR_IN and ears.carry_start == t0
    they_say(2.0, t0 + 1.2)                             # "…why the tests are failing"
    await ears.task
    assert clips == [SR_IN, 3 * SR_IN]                  # read again whole: the kept audio + the new
    assert heard == [("can you check why the tests are failing", t0)]   # one sentence, begun when they first spoke
    assert ears.carry is None
