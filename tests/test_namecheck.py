"""The name check (core.py name_fix / name_watch / _fix_record), for the user's whole word list: Whisper, given the
list, hears the same clip; only the list's words are taken from it. Offline: Whisper's answer is faked."""
import asyncio
import concurrent.futures
import time
import types

from livecall import cli, main
from livecall.hearing import list_words, name_fix

from test_quickvoice import FakeCall, qv, settle, t_at  # noqa: F401 (qv is a fixture)

NAMES = list_words(["Tailscale", "Zoe", "Kokoro voices"])


def test_list_words():
    assert NAMES == {"tailscale": "Tailscale", "zoe": "Zoe"}    # "Kokoro voices": two words, a hint only
    assert list_words(["Al", "OK go"]) == {}                      # under 3 letters: too easily heard by chance


def test_a_list_word_heard_as_two_words():
    assert name_fix("Is tail scale up?", "Is Tailscale up?", NAMES) == "Is Tailscale up?"


def test_only_the_list_word_is_taken_from_whisper():
    assert name_fix("Ask me or about the new flat", "Ask Zoe about the knew flat.", NAMES) == \
        "Ask Zoe about the new flat"


def test_a_list_word_the_engine_left_out():
    assert name_fix("Ask about the flat", "Ask Zoe about the flat", NAMES) == "Ask Zoe about the flat"


def test_nothing_from_the_list_changes_nothing():
    assert name_fix("Is the server up?", "Is the service up?", NAMES) == "Is the server up?"
    assert name_fix("Is Tailscale up?", "Is Tailscale up?", NAMES) == "Is Tailscale up?"   # already right


def test_setup_fetches_whisper_for_the_name_check():
    kinds = [k for k, _ in cli.models_for({"listening": "parakeet", "words": "Tailscale"})]
    assert "the name check (Whisper)" in kinds
    assert "the name check (Whisper)" not in [k for k, _ in cli.models_for({"listening": "parakeet"})]


def checked(text, fixed, after):
    """A turn whose name check lands `after` seconds from now with Whisper's `fixed` words."""
    f = concurrent.futures.Future()
    asyncio.get_running_loop().call_later(after, f.set_result, (fixed, fixed))
    t = t_at()
    t.update(name_check=f, own=text)
    return t


async def test_a_fix_before_its_first_word_redoes_the_reply(qv):  # noqa: F811
    q, call = qv
    await q.heard(q.ears.next_turn(), "I love tail scale", checked("I love tail scale", "I love Tailscale", 0.05))
    await settle(0.9)
    asked = [m["content"] for m in q.history.m if m["role"] == "user"]
    assert any("I love Tailscale" in str(c) for c in asked) and not any("tail scale" in str(c) for c in asked)
    assert " ".join(c for _, c in call.said) == "Sure, sounds good."                     # said once, not twice
    assert {"type": "note", "text": "(name check: I love tail scale → I love Tailscale)"} in call.sent
    assert "User: I love Tailscale" in q.transcript


async def test_a_late_fix_only_fixes_the_record(qv):  # noqa: F811
    q, call = qv
    await q.heard(q.ears.next_turn(), "I love tail scale", checked("I love tail scale", "I love Tailscale", 0.6))
    await settle(1.0)
    assert {"type": "note", "text": "(name check: I love tail scale → I love Tailscale"
                                    " — too late to redo this reply)"} in call.sent
    assert "User: I love Tailscale" in q.transcript
    assert sum(1 for m in q.history.m if m["role"] == "user") == 1                       # not asked again


async def test_words_joining_a_question_wait_for_their_check(qv):  # noqa: F811
    q, call = qv
    await q.heard(q.ears.next_turn(), "Can you check the tests", t_at())
    q.ears.unread = 1                                  # (the listener counts a piece as unread until heard() returns:
    await q.heard(q.ears.next_turn(), "on tail scale", checked("on tail scale", "on Tailscale", 0.5))
    q.ears.unread = 0                                  # nothing is sent meanwhile)
    await settle(0.9)
    assert [p[0] for p in call.pushes] == ["Can you check the tests … on Tailscale"]
    assert {"type": "note", "text": "(name check: on tail scale → on Tailscale)"} in call.sent


async def test_without_a_key_the_words_wait_for_their_check():
    call = types.SimpleNamespace(log=lambda *a, **k: None, sent=[])
    call.send = call.sent.append
    t = checked("is tail scale up", "is Tailscale up", 0.05)
    assert await main.Call._name_checked(call, "is tail scale up", 1, t) == "is Tailscale up"
    assert call.sent == [{"type": "note", "text": "(name check: is tail scale up → is Tailscale up)"}]


async def test_the_listener_starts_the_check_on_the_same_clip(monkeypatch):
    from livecall import hearing, voiceid
    from livecall.listener import SR_IN, Listener
    import numpy as np
    clips = []

    def stt(audio, repo, words="", one_pass=False):
        clips.append((repo, words, one_pass, len(audio)))
        return "Is Tailscale up?" if one_pass else "is tail scale up"

    monkeypatch.setattr(hearing, "stt", stt)
    monkeypatch.setattr(voiceid, "on", lambda: False)
    got = []

    async def on_heard(tid, text, t):
        got.append((text, await asyncio.wrap_future(t["name_check"]), t["own"]))

    ears = Listener(lambda m: None, on_heard, log=lambda kind, **kw: None, words="Tailscale.", names=["Tailscale"])
    now = time.time()
    ears.speech, ears.buf = True, [np.zeros(SR_IN, np.float32)]
    ears.t_start, ears.t_last = now, now + 1.0
    ears.endpoint(now + 1.1, "pause", None)
    await ears.task
    assert got == [("is tail scale up", ("Is Tailscale up?", "is Tailscale up"), "is tail scale up")]
    assert clips[-1] == (hearing.WHISPER, "Tailscale.", True, SR_IN)        # Whisper, the list, one pass, same clip
