"""The voice check (voiceid.py), with Kokoro voices standing in for people: one "user" who does Learn my voice, and
another voice for the TV. Needs the voice model (in the package); skipped without it."""

import numpy as np
import pytest
from test_listening import speech

from livecall import listener, voiceid

MODEL = voiceid.MODEL
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="no voice model")
USER, TV = "bm_george", "af_bella"
READING = ("I'm teaching this call what my voice sounds like. When I talk, it should listen, and when the television "
           "or someone else in the room talks, it should leave them alone. I'll keep reading at my usual pace until "
           "the timer runs out. The weather this week has been mixed, with some sun, some rain, and a cold wind.")


@pytest.fixture
def vid(tmp_path, monkeypatch):
    monkeypatch.setattr(voiceid, "MODEL", MODEL)
    monkeypatch.setattr(voiceid, "HOME", tmp_path)
    monkeypatch.setattr(voiceid, "PRINT", tmp_path / "voiceprint.npy")
    voiceid._M.pop("user", None)
    yield voiceid
    voiceid._M.pop("user", None)


def faint(a, level=0.004):
    return (a * level / np.sqrt(np.mean(a * a))).astype(np.float32)


def not_user(r):
    return r["user"] < listener.NOT_USER_VOICE and 0 < r["level"] < listener.NOT_USER_LEVEL


def test_no_voiceprint_no_check(vid):
    assert vid.load() and not vid.on()
    assert vid.score(speech("Can you check the tests for me?", USER)) is None


def test_too_little_voice_is_not_learned(vid):
    secs, saved = vid.learn(speech("Hello there.", USER))
    assert not saved and secs < vid.LEARN_MIN_S and not vid.PRINT.exists() and not vid.on()


def test_learn_my_voice_then_tell_me_from_the_tv(vid):
    secs, saved = vid.learn(speech(READING, USER))
    assert saved and secs >= vid.LEARN_MIN_S and vid.PRINT.exists() and vid.on()
    me = vid.score(speech("Okay, can you run the tests again and tell me what fails?", USER))
    tv = vid.score(speech("And now the news at ten. The markets fell sharply today.", TV))
    far_tv = vid.score(faint(speech("And now the news at ten. The markets fell sharply today.", TV)))
    quiet_me = vid.score(faint(speech("Okay, can you run the tests again and tell me what fails?", USER)))
    print(me, tv, far_tv, quiet_me)
    assert me["user"] > 0.5 > tv["user"]
    assert not not_user(me) and not not_user(tv)        # a loud voice is never ignored, whoever it is
    assert not_user(far_tv)                             # faint and not the user: ignored
    assert not not_user(quiet_me)                       # the user speaking quietly: still heard
    vid._M.pop("user")                                  # a new call reads the saved print back
    assert vid.load() and vid.on()


def test_claudes_own_voice_has_a_print_too(vid):
    vid.learn(speech(READING, USER))
    vid._M["voices"].pop("af_heart", None)
    vid.claude_voice("af_heart", lambda text: speech(text, "af_heart"))
    assert (vid.HOME / "voice_af_heart.npy").exists()
    claude = vid.score(speech("The fixture was renamed last week, so the import broke.", "af_heart"), "af_heart")
    me = vid.score(speech("Okay, can you run the tests again and tell me what fails?", USER), "af_heart")
    assert claude["claude"] >= listener.CLAUDE_TAIL > me["claude"], (claude, me)
    assert me["user"] >= listener.USER_OVER_CLAUDE > claude["user"], (claude, me)


async def test_on_a_call_learn_my_voice_then_a_faint_other_voice_is_ignored():
    """Through the real server and a pretend page: Learn my voice, then the TV (another voice, faint or loud) is
    neither answered nor allowed to stop Claude — and the user still is."""
    import asyncio
    import json
    import os
    import time

    from test_listening import next_push, open_call, wait_for, words

    async for srv, page in open_call(LIVECALL_DEBUG="1"):
        reading = speech(READING, USER)
        await page.ws.send_str(json.dumps({"type": "learn", "on": True}))
        await wait_for(lambda: any(m.get("type") == "learn" and m.get("s") == "go" for m in page.msgs))
        page.say_q.append(reading)                                # (the timer runs out while they're still reading
        await wait_for(lambda: page.say_q and len(page.say_q[0]) < 1.5 * 16000, timeout=60)   # the last words)
        await page.ws.send_str(json.dumps({"type": "learn", "on": False}))
        await wait_for(lambda: any(m.get("type") == "learn" and m.get("s") == "done" for m in page.msgs))
        assert os.path.exists(os.path.join(srv.home, "voiceprint.npy"))
        assert not any(m.get("type") == "you" for m in page.msgs), "the reading was taken for talking to Claude"

        tv = faint(speech("And now the news at ten. The markets fell sharply today.", TV), 0.0045)   # (its louder words stay under the bar)
        page.say_q.append(tv)                                     # the TV while nobody is talking: not answered
        with pytest.raises(asyncio.TimeoutError):                 # (nor was the reading taken for a question)
            await next_push(srv, timeout=10)
        assert "(ignored: a faint voice that isn't yours)" in page.notes(), page.notes()

        await srv.call("tools/call", {"name": "reply", "arguments": {
            "text": "Here is the long version. The fixture was renamed, the import broke, three files use it, and I "
                    "updated each of them, then ran the whole suite twice to be sure nothing else depended on it."}})
        await wait_for(lambda: page.audio_turns)
        await asyncio.sleep(1.5)                                  # Claude is mid-sentence: the TV again
        page.say_q.append(tv)
        await wait_for(lambda: not page.say_q)
        await asyncio.sleep(2)
        events = [json.loads(x) for x in open(os.path.join(srv.home, "events.jsonl"))]
        assert not any(m.get("type") == "stop" for m in page.msgs), "the TV stopped Claude"
        assert any(e["kind"].startswith("a faint voice") for e in events), [e["kind"] for e in events]

        loud_tv = speech("We will be right back after the break. Stay with us.", TV)
        page.say_q.append(loud_tv)                                # the TV turned up, Claude still talking: only the
        await wait_for(lambda: not page.say_q)                    # user's voice talks over it
        await asyncio.sleep(2)
        events = [json.loads(x) for x in open(os.path.join(srv.home, "events.jsonl"))]
        assert not any(m.get("type") == "stop" for m in page.msgs), "the loud TV stopped Claude"
        assert any(e["kind"] == "Claude's own voice" and e.get("by") == "voice" for e in events), events[-8:]

        n = len(page.audio_turns)                                 # (that answer may be over by now: another)
        await srv.call("tools/call", {"name": "reply", "arguments": {
            "text": "And one more thing. The old name is still in the notes, in two of the scripts, and in the test "
                    "data, so I'll go through those next and change each of them to match the new one."}})
        await wait_for(lambda: len(page.audio_turns) > n)
        await asyncio.sleep(1.5)
        page.says("Hold on, which three files?")                  # the user (their learned voice): stops it, is heard
        got = await next_push(srv, timeout=25)
        assert "which three files" in words(got), got
        assert any(m.get("type") == "stop" for m in page.msgs)

        await wait_for(lambda: srv and page.play_until < time.time(), timeout=30)
        await asyncio.sleep(1)
        page.say_q.append(loud_tv)                                # the loud TV with Claude quiet: not answered
        with pytest.raises(asyncio.TimeoutError):
            await next_push(srv, timeout=10)
        assert "(ignored: not your voice)" in page.notes(), page.notes()
