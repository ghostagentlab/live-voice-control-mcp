"""The call's ears: mic frames in -> the user's finished words out (on_heard). Also keeps track of what Claude's voice
has played and when, so its own voice coming back through the speakers isn't taken for the user, and so the user can
talk over it. Ported from the original call engine's core.py Call (on_frame, check_barge, endpoint, _run_turn, the
"played" bookkeeping, the voice check); thresholds and rules unchanged. Left out here: the quick voice's joins and
holds (step 3), the one-name check, watch-only echo modes, saving clips.

Seams for later steps (callables the call passes in):
  busy()              Claude is talking (or, from step 3, the quick voice is answering) — talking now is a talk-over
  holding_line(tid)   turn tid only says Claude is on it (a "let me check" line), it isn't an answer
  continues(start)    words starting at `start` carry on a question already handed over (joined, never dropped)
"""
import asyncio
import collections
import json
import re
import time

import numpy as np

from . import hearing, voiceid
from .gpu import GPU_HEAR, GPU_NAME, GPU_TALKOVER
from .hearing import (PARAKEET, SR_IN, WHISPER, AppleSTT, SpeechProb, drop_echo_start, his_words_too, is_echo,
                      just_ack, just_filler, real_words)

FRAME_MS = 32                                  # the page sends 512 samples per frame
SPEC_MS = 192                                  # start transcribing after ~0.2 s of quiet, before the pause is confirmed
LONG_MS = 1000                                 # safety net only: no text after 1 s of quiet -> send anyway
BARGE_S = 0.3                                  # this much real speech is needed to talk over Claude (not a cough)
ECHO_TAIL_S = 0.5                              # Claude's voice can still reach the mic this long after it stops
PAGE_LAT_S = 0.15                              # audio sent to the page is heard about this much later
ECHO_GAP_MS = 250                              # an echo sound ends at its first pause this long (user's words after
ECHO_LEAD_S = 0.25                             # ...it are a sound of their own); a 2nd look starts this much earlier
DEFAULT_PAUSE_MS = 350                         # quiet that ends a piece of speech (the engine's own default: Apple)
PARAKEET_MS = 100                              # ...with Parakeet: pause 100 ms, transcribe after 100 ms — what the
                                               # dashboard's live call sends (chat.html: silence_ms, spec_ms)
# The voice check (voiceid; on once the user has done "Learn my voice"): a sound is ignored — not a talk-over, not
# answered — only when it is BOTH unlike the user's voice AND faint: the TV across the room. Their own short words
# ("Up.", "Um", "Any") score as low as the TV, so the voiceprint alone would ignore them. (core.py NOT_HIS_*)
NOT_USER_VOICE = 0.2                           # closeness to the user's voiceprint under this...
NOT_USER_LEVEL = 0.008                         # ...and the voice part's loudness under this (above 0: has a voice part)
# Only the user's voice talks over Claude (core.py's call setting raw_echo, on in every dashboard live call): a sound
# that begins while Claude is audible (or ECHO_TAIL_S after) talks over it only if the voice check hears THE USER in
# it — not the TV, a cough, or Claude's own voice coming back. (Claude's echo never scored above 0.20 as the user; their real
# "Hey, hold on, hold on" over it 0.45.)
USER_OVER_CLAUDE = 0.25                        # (core.py RAW_ECHO_HIM)
CLAUDE_TAIL = 0.3                              # a sound just after Claude stopped: Claude's if it isn't in the user's
                                               # voice and is its words, or its voice (core.py RAW_ECHO_HER)
# Only the user's voice is answered (core.py's call setting his_voice_only, on in every dashboard live call): a whole
# sentence that isn't in their voice gets no answer (a YouTube video close to the mic scored −0.06–0.14 as the user, their
# own sentences 0.37–0.69). A check not back in time never drops them.
USER_VOICE_ONLY = 0.2                          # (core.py HIS_VOICE_ONLY)
# A sound while Claude is playing stops it only if the voice check puts the user clearly ahead of Claude's voice
# (core.py HIS_VOICE_CLEAR: "your own voice should keep continuing, not stop"). One call: Claude's "Hey
# there." through the speakers scored the user 0.26, Claude 0.27; that tie stopped the greeting, and the next look dropped
# it as not their voice, too late. Not clearly the user: Claude carries on, it's looked at again (all of it) with more
# sound and once more at its end; still unclear then, it's read as a turn without stopping Claude (their words are
# never thrown away for it). An audit of 121 talk-overs: the user's real ones ahead by 0.05–0.55 except one mixed with
# Claude's voice (−0.01); Claude's echoes −0.37 to −0.01.
USER_VOICE_CLEAR = 0.05
# A talk-over is Claude's echo "by voice" only if it also scores as Claude's voice at least this much; and a sound
# already called Claude's echo lets the user in once their voice is clearly ahead (USER_OVER_CLAUDE and
# USER_VOICE_CLEAR), whatever its words (core.py her_voice_min, which the original call sends as 0.15 — on real calls
# the user's "Okay", "Yeah", "Antenna" scored them 0.15–0.21 and Claude about 0, and were thrown away as Claude's voice). A
# replay of 27 Oct–11 Dec calls at 0.15: ~54 of the user's sounds no longer thrown away, 1 of Claude's let in.
CLAUDE_VOICE_MIN = 0.15


class Listener:
    def __init__(self, send, on_heard, log=None, busy=None, holding_line=None, continues=None,
                 listening="parakeet", words="", locale="en-GB", pause_ms=None, voice=None, names=(), bt_mic=False):
        """send(obj): a message to the page. on_heard(turn, text, t): the user's finished words (a coroutine).
        listening: "parakeet" (the default, as the dashboard's live call) | "apple" (Apple listens; Whisper does
        the talk-over check) | "whisper"."""
        self.send, self.on_heard = send, on_heard
        self.log = log or (lambda kind, **kw: None)
        self.busy = busy or (lambda: self.speaking is not None)
        self.holding_line = holding_line or (lambda tid: False)
        self.continues = continues or (lambda start: False)
        self.listening, self.words, self.locale = listening, words, locale
        self.names = hearing.list_words(names)         # the word list, for the name check (empty: no check)
        # 🎧 the mic is a Bluetooth headset (the page knows it by the mic's name): the user's voice there scores 0.06–0.19
        # against a voiceprint made on the Mac's mic, under USER_VOICE_ONLY / USER_OVER_CLAUDE, so every sentence was
        # dropped as "not your voice" (core.py bt_mic). Both rules off for it: the earbuds' mic is at their
        # mouth, so the TV and Claude's echo barely reach it. The faint-voice check stays.
        self.bt_mic = bt_mic
        self.voice = voice                             # Claude's voice on this call (the voice check knows its print)
        self.repo = PARAKEET if listening == "parakeet" else WHISPER
        quick = listening == "parakeet"
        self.sil_ms = pause_ms if pause_ms is not None else PARAKEET_MS if quick else DEFAULT_PAUSE_MS
        self.spec_ms = PARAKEET_MS if quick else SPEC_MS
        self.apple = None
        # end-of-speech detector
        self.floor, self.speech, self.run, self.quiet_ms = 0.002, False, 0, 0
        self.pre = collections.deque(maxlen=10)        # 320 ms kept from before speech starts
        self.buf, self.carry, self.carry_start = [], None, 0.0   # carry: audio of words they carried on from
        self.carry_text = None                         # Apple: the words of that audio (not listened to again)
        self.utt_apple = False
        self.t_start = self.t_last = 0.0
        self.spec, self.spec_t, self.spec_cf = None, 0.0, None   # early transcript, when, and its GPU job
        self.vcheck = None                             # whose voice (voice check), started beside the early transcript
        self.echo_risk = False                         # this sound began while Claude was audible, or just after
        self.tail_seg = False                          # ...just after, and isn't a talk-over (its turn decides)
        self.pending_barge = False                     # talking over Claude; not yet 0.3 s of words
        self.echo_floor = 0.0                          # mic level of Claude's own voice leaking back
        self.echo_check = None                         # transcribing a talk-over to see if it's Claude's echo
        self.echo_seg, self.echo_text, self.echo_was = False, "", False
        self.checked_upto = 0.0
        self.echo_len = 0
        self.noise_seg = self.ack_seg = False
        self.doubt_seg = False                         # ...or not clearly their voice over Claude's (USER_VOICE_CLEAR)
        self.check_at = BARGE_S
        self.utt_n = 0
        self.last_audible = 0.0
        self.vad = SpeechProb()
        # what Claude's voice has played: [start, end, text] per phrase, when it's heard (audio queues behind what
        # the page is still playing)
        self.played = collections.deque(maxlen=80)
        self.play_end = 0.0
        self.page_min_turn = 0
        self.cuts = []                                 # (when, turn): the page was told to drop up to `turn`
        self.speaking = None                           # turn whose audio may still be playing in the page
        self.spk_done = set()
        self.last_sent, self.drained_at = {}, {}
        self.turn = 0                                  # turn ids, shared with Claude's replies (one counter)
        self.task = None                               # the latest turn being read
        self.unread = 0                                # finished pieces not read yet
        self.barge = asyncio.Event()
        self.on_barge = None                           # called when the user talks over Claude

    def next_turn(self):
        self.turn += 1
        return self.turn

    async def start(self):
        """Warm up: the talk-over check's model, and Apple's recognizer if it's the one listening."""
        loop = asyncio.get_running_loop()
        warm = loop.run_in_executor(GPU_HEAR, hearing.stt, np.zeros(SR_IN, np.float32), self.repo)
        if self.names and self.repo != WHISPER:         # the name check's Whisper, warm before their first words
            GPU_NAME.submit(hearing.stt, np.zeros(SR_IN, np.float32), WHISPER, "", True)
        voiceid.POOL.submit(voiceid.load)               # the voice check, in the background (no print: no check)
        voiceid.POOL.submit(voiceid.score, np.zeros(SR_IN, np.float32))
        if self.listening == "apple":
            a = AppleSTT(self.locale, self.words)
            try:
                await a.start()
                self.apple = a
            except Exception as e:  # noqa: BLE001 — no Apple recognizer (older macOS): Whisper listens instead
                self.log("apple failed", err=repr(e)[:200])
                self.send({"type": "note", "text": "(Apple listening didn't start, using Whisper)"})
        await warm

    async def close(self):
        if self.apple:
            await self.apple.close()

    # -- what Claude's voice has played (for the echo check) ------------------------------------------------------
    def mark_played(self, tid, text, secs):
        """This phrase is on its way to the page: when it will be heard (behind whatever is still playing there)."""
        if tid < self.page_min_turn:                    # the page throws it away
            return
        start = max(time.time() + PAGE_LAT_S, self.play_end)
        self.play_end = start + secs
        self.played.append([start, self.play_end, text])
        self.last_sent[tid] = time.time()

    def cut_played(self, turn):
        """The page was told to stop: nothing from `turn` or before is heard any more."""
        now = time.time() + PAGE_LAT_S
        self.cuts.append((now, turn))
        self.page_min_turn = turn + 1
        while self.played and self.played[-1][0] >= now:
            self.played.pop()
        if self.played and self.played[-1][1] > now:
            self.played[-1][1] = now
        self.play_end = min(self.play_end, now)

    def played_text(self, t0, t1):
        """What Claude played between t0 and t1 (whole phrases)."""
        return " ".join(w[2] for w in self.played if w[0] <= t1 and w[1] >= t0)

    def on_page(self, j):
        """The page's 'played' / 'drained' messages about Claude's voice."""
        tid = j.get("turn")
        if j.get("type") == "drained":
            now = time.time()
            self.drained_at[tid] = now
            for w in self.played:                        # it played everything it had: nothing is still to come
                if w[0] < now < w[1]:
                    w[1] = now
            self.play_end = max((w[1] for w in self.played), default=now)
            if tid == self.speaking and tid in self.spk_done and self.drained_at[tid] > self.last_sent.get(tid, 0):
                self.speaking = None
                self.send({"type": "state", "s": "listening"})

    def speaking_started(self, tid):
        self.speaking = tid
        self.send({"type": "state", "s": "speaking"})

    def speaking_done(self, tid):
        """All of turn tid's audio has been sent (it may still be playing)."""
        self.spk_done.add(tid)
        if self.speaking == tid and self.drained_at.get(tid, 0) > self.last_sent.get(tid, 0):
            self.speaking = None
        if self.speaking is None:
            self.send({"type": "state", "s": "listening"})

    def stop_page(self, turn):
        """Tell the page to drop everything up to `turn` (it stops playing at once)."""
        self.cut_played(turn)
        self.send({"type": "stop", "turn": turn})
        self.speaking = None

    # -- mic frames ------------------------------------------------------------------------------------------------
    def on_frame(self, data: bytes):
        x = np.frombuffer(data, np.int16).astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(x * x)) + 1e-9)
        now = time.time()
        if self.speaking is not None:
            self.last_audible = now
        p = self.vad(x)                                 # is it a human voice? (typing, coughs, bumps score low)
        thr = max(self.floor * 3.0, 0.006)
        if self.speaking is not None:                   # Claude is audible: whatever leaks back sets the bar
            thr = max(thr, self.echo_floor * 2.0)
        if not self.speech:
            self.pre.append(x)
            if rms > thr and p >= hearing.VAD_ON:       # loud AND a voice (loudness alone took typing for talking)
                self.run += 1
            else:
                self.run = 0
                if rms <= thr:                          # a quiet frame: learn the room / Claude's echo level
                    if self.speaking is not None:
                        self.echo_floor = 0.9 * self.echo_floor + 0.1 * rms
                    else:
                        self.floor = 0.95 * self.floor + 0.05 * rms
            if self.run >= 3:                           # ~100 ms of voice: speech has started
                self.speech, self.quiet_ms = True, 0
                self.send({"type": "hear", "on": True})  # (the page fades its hold music while the user talks)
                self.buf = list(self.pre)
                self.t_start = self.t_last = now
                self.pending_barge = self.busy()        # interrupt Claude only if it lasts (not a cough)
                self.echo_risk = voiceid.on() and not self.bt_mic and (self.speaking is not None
                                                                       or now - self.last_audible < ECHO_TAIL_S)
                self.tail_seg = self.echo_risk and not self.pending_barge
                self.echo_check, self.echo_seg, self.noise_seg, self.check_at = None, False, False, BARGE_S
                self.ack_seg = self.echo_was = self.doubt_seg = False
                self.utt_n += 1
                self.utt_apple = self.apple is not None and not self.apple.dead
                if self.utt_apple:                      # Apple writes the words while they talk, from the lead-in on
                    self.apple.begin(self.buf)
        else:
            self.buf.append(x)
            if self.utt_apple:
                self.apple.audio(data)
            if rms > thr * 0.7 and p >= hearing.VAD_OFF:    # still a voice
                self.quiet_ms, self.t_last = 0, now
                if (self.pending_barge and self.echo_check is None
                        and self.t_last - self.t_start >= self.check_at):
                    # only words stop Claude (a cough or "mm" doesn't), and not its own words from the speakers
                    self.echo_check = asyncio.ensure_future(self.check_barge(np.concatenate(self.buf), self.utt_n))
                if self.spec is not None:               # they carried on: the early transcript is stale
                    self.spec_cf.cancel()               # drops it if the GPU hasn't started it yet
                    self.spec = self.vcheck = None
            else:
                self.quiet_ms += FRAME_MS
                if self.echo_seg and self.quiet_ms >= ECHO_GAP_MS:   # the echo has paused: it ends here, so words
                    self.endpoint(now, "echo paused", None)          # after it are a sound of their own
                    return
                if self.utt_apple:                      # Apple has the words already: no early drafts
                    if self.quiet_ms >= self.sil_ms and (not self.pending_barge or self.quiet_ms >= LONG_MS):
                        self.endpoint(now, "pause" if not self.pending_barge else "no text after 1 s", None)
                    return
                if (self.spec is None and self.quiet_ms >= self.spec_ms and not self.pending_barge
                        and (self.spec_cf is None or self.spec_cf.done())):
                    audio = np.concatenate(([self.carry] if self.carry is not None else []) + self.buf)
                    self.spec_cf = GPU_HEAR.submit(hearing.stt, audio, self.repo, self.words)
                    self.spec = asyncio.wrap_future(self.spec_cf)
                    self.spec_t = now
                    self.vcheck = self._voice_job(audio)    # whose voice, at the same moment (its own thread)
                if self.quiet_ms >= self.sil_ms:
                    ready = self.spec is not None and self.spec.done() and not self.spec.cancelled()
                    if ready:
                        early = self.spec.result() if self.spec.exception() is None else None
                        self.endpoint(now, "pause", early)
                    elif self.quiet_ms >= LONG_MS:
                        self.endpoint(now, "no text after 1 s", None)

    async def check_barge(self, audio, utt_n):
        """They seem to be talking over Claude: it counts only if there are real words in it, and — while Claude is
        audible — only if they aren't Claude's own words coming back through the speakers."""
        t1, upto, whole = time.time(), self.t_last - self.t_start, len(audio)
        if self.echo_seg:                               # only what came after the part already judged echo
            audio = audio[max(0, self.echo_len - int(ECHO_LEAD_S * SR_IN)):]
        voice = self._voice_job(audio)                  # whose voice, beside the words
        text = await asyncio.get_running_loop().run_in_executor(GPU_TALKOVER, hearing.stt, audio, self.repo,
                                                                self.words)
        self._voice_seen(voice, path="talk-over", heard=text, playing=self.speaking is not None)
        faint = await self._not_user(voice)             # (the TV across the room, not the user)
        user = await self._in_user_voice(voice) if self.echo_risk else None   # (the user's voice, or not)
        clear = await self._clearly_user(voice) if self.echo_seg else False   # (CLAUDE_VOICE_MIN)
        if utt_n != self.utt_n:                         # that sound is over and another has begun: not about it
            return
        self.checked_upto = upto
        words = real_words(text)
        if words and faint:                             # ...is dropped as a sound without words is (looked at again
            self.noise_seg = True                       # after more sound: they may start talking over it)
            self.check_at = self.t_last - self.t_start + 0.4
            self.echo_check = None
            self.log("a faint voice that isn't the user's, not a talk-over", heard=text)
            return
        if not words:                                   # a cough, typing, "mm": not taking their turn (yet)
            self.noise_seg = True                       # dropped at the end unless words follow:
            self.check_at = self.t_last - self.t_start + 0.4   # look again after more sound ("um… wait")
            self.echo_check = None
            self.log("no words, not a talk-over", heard=text)
            return
        self.noise_seg = self.ack_seg = False
        # Claude's own words through the speakers? Compared with what it was playing while this was said
        played = self.played_text(t1 - len(audio) / SR_IN - ECHO_TAIL_S, t1)
        echo = ((not his_words_too(text, played) and not clear) if self.echo_seg   # (their voice clearly ahead)
                else bool(played) and is_echo(text, played))
        by_voice = user is False and not echo           # words that aren't Claude's, but not in the user's voice
        echo = echo or by_voice
        if echo:
            if not self.echo_seg:
                self.log("Claude's own voice", heard=text, played=played[-120:], **({"by": "voice"} if by_voice else {}))
            self.echo_seg, self.echo_text, self.echo_len = True, text, whole
            self.check_at = self.t_last - self.t_start + 0.5      # looked at again after more sound
            self.echo_check = None
            return
        if self.echo_seg:
            self.echo_seg, self.echo_was = False, True
            self.log("words after the echo")
            cut = max(0, self.echo_len - int(ECHO_LEAD_S * SR_IN))
            if cut and not self.utt_apple:              # from here the sound is their words only
                self.buf = [np.concatenate(self.buf)[cut:]]
                self.t_start += cut / SR_IN
        if self.speaking is not None and self.holding_line(self.speaking) and just_ack(text):
            # a lone "okay" while Claude only says it's on it: not a talk-over (read whole at its end)
            self.noise_seg = self.ack_seg = True
            self.check_at = self.t_last - self.t_start + 0.4
            self.echo_check = None
            self.log("just agreeing, not a talk-over")
        elif self.pending_barge and not self.echo_was and await self._not_clearly_user(voice):
            # their voice and Claude's too close to call: Claude keeps talking (USER_VOICE_CLEAR) — looked at again
            # after more sound, and once more at its end (endpoint)
            self.doubt_seg = True
            self.check_at = self.t_last - self.t_start + 0.4
            self.echo_check = None
            self.log("not clearly the user's voice, Claude carries on", heard=text)
        elif self.pending_barge:
            self.pending_barge = self.doubt_seg = False
            self.log("talk-over words", heard=text, played=played[-120:])
            self.barge_in()

    def barge_in(self):
        self.log("talked over Claude", turn=self.turn, speaking=self.speaking)
        self.barge.set()
        self.stop_page(self.turn)
        if self.on_barge:
            self.on_barge()

    def _voice_job(self, audio):
        """The voice check: whose voice this sound is (voiceid.score), on its own thread beside the speech-to-text.
        None when there's no voice check (no "Learn my voice" yet)."""
        return voiceid.POOL.submit(voiceid.score, audio, self.voice) if voiceid.on() else None

    async def _voice_result(self, job, wait=0.3):
        """The voice check's scores for a sound if they're back within `wait` (normally before the words), else None."""
        if job is None:
            return None
        end = time.time() + wait
        while not job.done() and time.time() < end:
            await asyncio.sleep(0.01)
        if not job.done() or job.cancelled() or job.exception() is not None:
            return None
        return job.result()

    async def _not_user(self, job, wait=0.3):
        """Is this sound a faint voice that isn't the user's (NOT_USER_*)? No check in time: no — a missing check
        never ignores them."""
        r = await self._voice_result(job, wait)
        return r is not None and r["user"] < NOT_USER_VOICE and 0 < r["level"] < NOT_USER_LEVEL

    async def _not_clearly_user(self, job):
        """Voice rules on, while Claude is playing: the voice check doesn't put the user clearly ahead of Claude's
        voice (USER_VOICE_CLEAR). No check in time, or no score for Claude's voice: no — a missing check never holds
        them back. (core.py _not_clearly_his)"""
        if not voiceid.on() or self.speaking is None:
            return False
        r = await self._voice_result(job)
        if r is None or r.get("claude") is None:
            return False
        # a check of a SILENT bit of sound (level 0) can't put the user ahead: a word was "heard" on nothing (voiced
        # 0, level 0) and stopped Claude mid-answer. The user's real talk-overs always have sound. (core.py, 14 Dec)
        if r.get("level") is not None and r["level"] <= 0:
            return True
        return r["user"] < r["claude"] + USER_VOICE_CLEAR

    async def _in_user_voice(self, job):
        """Does the voice check hear THE USER in this sound (USER_OVER_CLAUDE)? No check in time: no — while Claude
        is audible their words can't be told from other sounds without it."""
        r = await self._voice_result(job)
        if r is not None and r.get("claude") is not None and r["claude"] < CLAUDE_VOICE_MIN:
            return True                                 # not clearly theirs, but not Claude's either: theirs
        return r is not None and r["user"] >= USER_OVER_CLAUDE

    async def _clearly_user(self, job):
        """Their voice clearly ahead of Claude's (USER_OVER_CLAUDE, and USER_VOICE_CLEAR over Claude's). (core.py
        _clearly_him)"""
        r = await self._voice_result(job)
        return (r is not None and r.get("claude") is not None
                and r["user"] >= USER_OVER_CLAUDE and r["user"] >= r["claude"] + USER_VOICE_CLEAR)

    async def _claude_tail(self, t, text):
        """A sound that began just after Claude stopped is its voice's tail if it isn't in the user's voice and it's
        Claude's words or Claude's voice — so their quick "Up." to its "up or down?" still counts."""
        r = await self._voice_result(t.get("voice"))
        if r is not None and r["user"] >= USER_OVER_CLAUDE:
            return False
        last = self.played_text(t["start"] - 3.0, t["start"])
        words = bool(last) and is_echo(text, last)
        return words or (r is not None and (r.get("claude") or 0) >= CLAUDE_TAIL)

    def _voice_seen(self, job, **kw):
        """Log whose voice it was beside what the call did with the sound (debug log only)."""
        if job is None:
            return
        loop = asyncio.get_running_loop()

        def seen(f):
            r = None if f.cancelled() or f.exception() else f.result()
            if r is not None:
                self.log("voice check", **kw, **{k: v for k, v in r.items() if k != "at"})
        job.add_done_callback(lambda f: loop.call_soon_threadsafe(seen, f))

    def dropped(self, why, text=""):
        self.log("dropped", why=why, text=text, speaking=self.speaking)
        self.send({"type": "note", "text": f"(ignored: {why})"})

    def endpoint(self, now, why="", early=None):
        if (self.echo_seg and self.t_last - self.t_start > self.checked_upto + 0.15
                and not (self.echo_check is not None and self.echo_check.done())):
            # echo so far — but they may have started talking at its very end, after the last look: hear it all once more
            if self.echo_check is None:
                self.echo_check = asyncio.ensure_future(self.check_barge(np.concatenate(self.buf), self.utt_n))
            return
        if (self.doubt_seg and self.pending_barge and self.t_last - self.t_start > self.checked_upto + 0.15
                and not (self.echo_check is not None and self.echo_check.done())):
            # not clearly their voice so far (USER_VOICE_CLEAR): all of it is heard once more before deciding
            if self.echo_check is None:
                self.echo_check = asyncio.ensure_future(self.check_barge(np.concatenate(self.buf), self.utt_n))
            return
        if (self.pending_barge and self.echo_check is not None and not self.echo_check.done()
                and self.quiet_ms < 30000):
            return                                      # the talk-over check isn't back yet: wait for it (30 s cap)
        self.speech, self.run = False, 0
        self.send({"type": "hear", "on": False})
        audio = np.concatenate(self.buf)
        self.buf = []
        voiced = self.t_last - self.t_start
        self.log("endpoint", why=why, voiced=round(voiced, 2), quiet_ms=self.quiet_ms,
                 talked_over=self.pending_barge, echo=self.echo_seg)
        voice, self.vcheck = self.vcheck, None          # whose voice: started with the early transcript
        if voice is None:
            voice = self._voice_job(audio)
        if self.echo_seg:                               # it was Claude, through the speakers
            self.pending_barge, self.echo_seg, self.spec = False, False, None
            self.dropped("Claude's own voice")
            self._voice_seen(voice, path="dropped", why="Claude's own voice", heard=self.echo_text)
            return
        agreeing = False
        if self.noise_seg:                              # sound without words while Claude was busy
            agreeing, self.ack_seg = self.ack_seg, False
            self.pending_barge, self.noise_seg, self.spec = False, False, None
            if not agreeing:
                self.dropped("a sound without words")
                self._voice_seen(voice, path="dropped", why="a sound without words")
                return
        doubt = self.doubt_seg and self.pending_barge   # still not clearly them at its end: read as a turn, Claude
        if doubt:                                       # wasn't stopped (read_turn's voice and echo rules decide)
            self.pending_barge = self.doubt_seg = False
        if self.pending_barge:
            self.pending_barge = False
            # a short sound while Claude was talking: not for it (their words began with any carried-over part)
            if not self.continues(self.carry_start if self.carry is not None else self.t_start):
                self.spec = None
                self.dropped("a short sound while Claude was talking")
                self._voice_seen(voice, path="dropped", why="a short sound while Claude was talking")
                return
        if voiced < 0.1 and not re.search(r"[A-Za-z]", early or ""):
            self.spec = None                            # barely any voice: listened to again whole in the turn
        carry_text = None
        start = self.t_start
        if self.carry is not None:                      # they kept talking before we answered: join up
            audio, self.carry = np.concatenate([self.carry, audio]), None
            carry_text, self.carry_text = self.carry_text, None
            start = self.carry_start                    # their words began with the carried part
        if self.utt_apple:                              # Apple: finish the words now (before any new "B")
            self.spec, self.spec_t = self.apple.flush(), now
        spec, self.spec = self.spec, None
        prev = self.task
        tid = self.next_turn()
        t = {"last_speech": self.t_last, "endpoint": now, "voiced": voiced, "start": start,
             "apple": self.utt_apple, "carry_text": carry_text, "agreeing": agreeing,
             "after_echo": self.echo_text if self.echo_was else None,
             "voice": voice, "tail": self.tail_seg, "doubt": doubt}
        self.unread += 1
        self.task = asyncio.ensure_future(self._turn(tid, audio, t, prev, spec))

    async def _turn(self, tid, audio, t, prev, spec):
        try:
            await self.read_turn(tid, audio, t, prev, spec)
        except Exception as e:  # noqa: BLE001 — one bad turn must not end the call
            self.log("turn error", err=repr(e)[:200])
        finally:
            self.unread -= 1

    async def read_turn(self, tid, audio, t, prev, spec):
        if prev is not None and not prev.done():        # pieces are read in order
            try:
                await prev
            except BaseException:  # noqa: BLE001
                pass
        self.barge.clear()
        text, src = None, None
        if spec is not None:                            # usually finished already, during the pause
            try:
                text = await spec
                src = "apple" if t.get("apple") else None
                if t.get("apple") and t.get("carry_text"):   # Apple heard only the new words: carried ones first
                    text = f"{t['carry_text']} {text}".strip()
            except Exception:  # noqa: BLE001 — early run failed: transcribe again below
                text = None
        if text is None:
            t["stt_start"] = time.time()
            text = await asyncio.get_running_loop().run_in_executor(GPU_HEAR, hearing.stt, audio, self.repo,
                                                                    self.words)
        src = src or ("parakeet" if self.repo == PARAKEET else "whisper")
        t["stt"] = time.time()
        self._voice_seen(t.get("voice"), path="turn", turn=tid, heard=text)
        if await self._not_user(t.get("voice")):        # the TV across the room, not the user: not answered
            self.dropped("a faint voice that isn't yours", text)
            return
        if t.get("tail") and await self._claude_tail(t, text):   # begun just as Claude stopped: its voice's tail
            self.dropped("Claude's own voice", text)
            return
        if voiceid.on() and not self.bt_mic:            # a sentence in another voice: a video, the TV, someone else
            r = await self._voice_result(t.get("voice"))
            if r is not None and r["user"] < USER_VOICE_ONLY:
                self.dropped("not your voice", text)
                return
        if self.barge.is_set():                         # they carried on: keep this audio for the next turn
            self.carry, self.carry_start = audio, t["start"]
            self.carry_text = text if t.get("apple") else None
            self.log("carried", turn=tid, text=text)
            return
        if t.get("doubt") and is_echo(text, self.played_text(
                t["last_speech"] - len(audio) / SR_IN - ECHO_TAIL_S, t["last_speech"])):
            self.dropped("Claude's own voice", text)    # (not clearly their voice, and Claude's words: USER_VOICE_CLEAR)
            return
        if t.get("after_echo"):                         # it began as Claude's echo, then they talked: their words only
            text = drop_echo_start(text, t["after_echo"], self.played_text(
                t["last_speech"] - len(audio) / SR_IN - ECHO_TAIL_S, t["last_speech"]))
        if t.get("agreeing"):                           # "okay…" said over a "let me check" line
            if just_ack(text) or not real_words(text):
                self.dropped("just agreeing")
                return
            if is_echo(text, self.played_text(t["last_speech"] - len(audio) / SR_IN - ECHO_TAIL_S,
                                              t["last_speech"])):
                self.dropped("Claude's own voice")
                return
        holding = self.continues(t["start"])
        if just_filler(text) or (holding and not real_words(text)):
            self.dropped("just a filler", text)
            return
        if not re.sub(r"[\W_]", "", text):
            self.dropped("silence or noise", text)
            return
        # Whisper's own inventions on noise; Apple and Parakeet don't make these up
        if src == "whisper" and (hearing.JUNK.search(text) or
                                 (t["voiced"] < 0.5 and re.fullmatch(r"\W*(you|thank you)\W*", text, re.I))):
            self.dropped("noise Whisper turned into words")
            return
        t["text"], t["src"] = text, src
        if self.names and src != "whisper":             # the name check (core.py): Whisper with the word list listens
            t["own"] = text                             # to the same clip in the background; only the list's words
            t["name_check_start"] = time.time()         # are taken from it
            t["name_check"] = GPU_NAME.submit(hearing.check_names, audio, text, self.words, self.names)
        await self.on_heard(tid, text, t)


def debug_logger(path):
    """A log function writing one JSON line per event (only when LIVECALL_DEBUG is set: it says what was heard)."""
    def log(kind, **kw):
        with open(path, "a") as f:
            f.write(json.dumps({"t": round(time.time(), 3), "kind": kind, **kw}) + "\n")
    return log
