"""A sound while Claude is playing stops it only if the voice check puts the user clearly ahead of Claude's voice
(USER_VOICE_CLEAR, core.py HIS_VOICE_CLEAR: "your own voice should keep continuing, not stop"). The real
Listener's check_barge / endpoint / read_turn, with the speech-to-text and the voice scores faked (the cases of the
dashboard chat's tie_check.py)."""
import concurrent.futures

import numpy as np
import pytest

from livecall import hearing, voiceid
from livecall.listener import Listener

PLAYED = "Hey there, good to hear from you!"


def V(user, claude, level=0.02):
    return {"user": user, "claude": claude, "level": level, "voiced": 0.4}


@pytest.fixture
def make(monkeypatch):
    monkeypatch.setattr(voiceid, "on", lambda: True)

    def build(text, scores, playing=True):
        monkeypatch.setattr(hearing, "stt", lambda audio, repo=None, words="", one_pass=False: text)
        logs, heard = [], []

        async def on_heard(tid, words, t):
            heard.append((words, t))

        ears = Listener(lambda m: None, on_heard, log=lambda kind, **kw: logs.append(kind), busy=lambda: True)
        ears.logs, ears.heard, ears.barged, ears.looks = logs, heard, [], 0

        def vjob(audio):
            f = concurrent.futures.Future()
            f.set_result(scores[min(ears.looks, len(scores) - 1)])
            ears.looks += 1
            return f
        ears._voice_job = vjob
        ears.played_text = lambda t0, t1: PLAYED
        ears.barge_in = lambda: (ears.barged.append(text), setattr(ears, "speaking", None))
        ears.dropped = lambda why, words="": logs.append("dropped: " + why)
        ears.speaking = 1 if playing else None
        ears.speech, ears.pending_barge, ears.echo_risk = True, True, playing
        ears.t_start, ears.t_last, ears.utt_n = 0.0, 0.42, 1
        ears.buf = [np.zeros(6720, np.float32)]
        return ears
    return build


async def look(ears, n=6720):
    await ears.check_barge(np.zeros(n, np.float32), 1)


async def test_a_tie_doesnt_stop_claude_and_its_words_are_dropped_at_the_end(make):
    ears = make("Hey there.", [V(0.259, 0.271), V(0.10, 0.28)])   # a real 10 Dec call: Claude's own greeting, a tie,
                                                                   # then clearly not him
    await look(ears)
    assert not ears.barged and ears.doubt_seg and ears.pending_barge
    ears.t_last = 0.74
    ears.endpoint(1.0, "pause")                             # its end: one more look at all of it first
    assert ears.echo_check is not None and not ears.heard
    await ears.echo_check
    ears.endpoint(1.0, "pause")
    if ears.task:
        await ears.task
    assert not ears.barged                                   # Claude was never stopped
    assert "dropped: Claude's own voice" in ears.logs and not ears.heard   # ...and its own words aren't answered
                                                             # (the last look: not their voice, so Claude's echo)


async def test_a_tie_that_is_claudes_words_is_dropped_as_its_voice(make, monkeypatch):
    ears = make("", [V(0.30, 0.31)])                         # unclear all the way; read whole, Claude's own words
    said = iter(["Good", "Good", "Good to hear from you."])
    monkeypatch.setattr(hearing, "stt", lambda audio, repo=None, words="", one_pass=False: next(said))
    await look(ears)
    ears.t_last = 0.9
    ears.endpoint(1.0, "pause")
    await ears.echo_check
    ears.endpoint(1.0, "pause")
    await ears.task
    assert not ears.barged and "dropped: Claude's own voice" in ears.logs and not ears.heard
    assert ears.looks == 3                                   # (a turn: its voice, read whole, decided by words)


async def test_clearly_them_stops_claude_at_once(make):
    ears = make("Wait.", [V(0.293, 0.037)])
    await look(ears)
    assert ears.barged == ["Wait."] and not ears.doubt_seg


async def test_a_tie_then_clearly_them_stops_claude_on_the_next_look(make):
    ears = make("Um guarded.", [V(0.332, 0.34), V(0.47, 0.10)])
    await look(ears)
    assert not ears.barged and ears.doubt_seg
    await look(ears, 12000)
    assert ears.barged == ["Um guarded."] and not ears.doubt_seg


async def test_a_word_heard_on_silence_doesnt_stop_claude(make):
    ears = make("I've had", [V(0.10, -0.02, level=0.0)])    # a real 14 Dec call: level 0, ahead by score
    await look(ears)
    assert not ears.barged and ears.doubt_seg


async def test_no_score_for_claudes_voice_never_holds_them_back(make):
    ears = make("Hold on.", [{"user": 0.3, "claude": None, "level": 0.02}])
    await look(ears)
    assert ears.barged == ["Hold on."]


async def test_while_claude_only_thinks_as_before(make):
    ears = make("Hold on.", [V(0.1, 0.3)], playing=False)
    await look(ears)
    assert ears.barged == ["Hold on."]


async def test_voice_rules_off_as_before(make, monkeypatch):
    ears = make("Hey there.", [V(0.259, 0.271)])
    monkeypatch.setattr(voiceid, "on", lambda: False)
    await look(ears)
    assert ears.barged == ["Hey there."]


async def test_a_tie_clear_at_its_end_stops_claude_and_is_their_turn(make):
    ears = make("Hold on, hold on.", [V(0.30, 0.31), V(0.45, 0.10)])
    await look(ears)
    ears.t_last = 0.9
    ears.endpoint(1.0, "pause")
    await ears.echo_check
    assert ears.barged == ["Hold on, hold on."]
    ears.endpoint(1.0, "pause")
    await ears.task
    assert [w for w, _ in ears.heard] == ["Hold on, hold on."] and not ears.heard[0][1]["doubt"]


def test_a_new_sound_starts_without_doubt():
    import inspect
    assert "self.ack_seg = self.echo_was = self.doubt_seg = False" in inspect.getsource(Listener.on_frame)


# CLAUDE_VOICE_MIN (core.py her_voice_min): their sounds are Claude's echo "by voice" only if they also
# sound like Claude; a sound already called Claude's echo lets them in once their voice is clearly ahead.
# Cases from the dashboard chat's rule_test.py, with the scores of real calls.
@pytest.mark.parametrize("user, claude, theirs, clearly", [
    (0.19, -0.04, True, False),     # "Antenna": was thrown away as Claude's voice, now theirs
    (0.10, 0.10, True, False),      # "Good steam" (Claude's echo): the one known miss in the replay
    (0.04, 0.85, False, False),     # Claude's "Echo cancelling": still Claude's
    (0.13, 0.20, False, False),     # Claude's "Ah, yes.": still Claude's
    (0.28, 0.06, True, True),       # their "Okay." over a sound called Claude's: let in
    (0.26, 0.19, True, True),       # 0.26 >= 0.19 + 0.05
    (0.48, 0.28, True, True),
    (0.25, 0.22, True, False),      # too close: not clearly them
])
async def test_claudes_voice_only_when_it_sounds_like_claude(make, user, claude, theirs, clearly):
    ears = make("x", [V(user, claude)])
    assert await ears._in_user_voice(ears._voice_job(None)) is theirs
    assert await ears._clearly_user(ears._voice_job(None)) is clearly


async def test_their_okay_after_claudes_echo_gets_through(make, monkeypatch):
    ears = make("", [V(0.04, 0.6), V(0.28, 0.06)])          # Claude's "Okay, I'll talk for a bit", then their "Okay"
    said = iter(["Okay, I'll talk", "Okay, I'll talk for a bit. Okay."])
    monkeypatch.setattr(hearing, "stt", lambda audio, repo=None, words="", one_pass=False: next(said))
    ears.played_text = lambda t0, t1: "Okay, I'll talk for a bit"
    await look(ears)
    assert ears.echo_seg and not ears.barged                 # Claude's echo
    ears.t_last = 1.2
    await look(ears, 16000)
    assert ears.barged and not ears.echo_seg                 # its words match Claude's, but it's clearly them


# 🎧 a Bluetooth headset mic (core.py bt_mic): their voice there scores 0.06–0.19 against their voiceprint,
# so "only your voice" and "Claude's voice unless theirs" would drop everything they say. Both off for such a call.
async def test_a_bluetooth_mic_answers_their_low_scoring_voice(make):
    from livecall.listener import USER_VOICE_ONLY
    ears = make("Hello, can you hear me?", [V(0.12, 0.0)], playing=False)
    ears.bt_mic, ears.pending_barge, ears.echo_risk = True, False, False
    ears.t_last = 1.2
    ears.endpoint(1.3, "pause")
    await ears.task
    assert 0.12 < USER_VOICE_ONLY and [w for w, _ in ears.heard] == ["Hello, can you hear me?"]


async def test_without_a_bluetooth_mic_the_same_voice_is_dropped(make):
    ears = make("Hello, can you hear me?", [V(0.12, 0.0)], playing=False)
    ears.pending_barge, ears.echo_risk = False, False
    ears.t_last = 1.2
    ears.endpoint(1.3, "pause")
    await ears.task
    assert not ears.heard and "dropped: not your voice" in ears.logs


def test_a_bluetooth_mic_has_no_echo_by_voice():
    import inspect
    assert "voiceid.on() and not self.bt_mic and" in inspect.getsource(Listener.on_frame)
