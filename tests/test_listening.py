"""The ears, through the real server: a pretend page streams a fake mic (Kokoro speech at 16 kHz, real pace, quiet
room noise between) and plays Claude's voice back into that mic when a test wants echo. Uses the default listening
(Parakeet); LIVECALL_LISTENING=apple runs the same tests on Apple listening (macOS 26+)."""
import asyncio
import json
import time

import aiohttp
import numpy as np
import pytest
from test_server import Server

from livecall import voice

SR_IN, SR_OUT = 16000, 24000
rng = np.random.default_rng(0)
import os
ECHO_GAIN = float(os.environ.get("ECHO_GAIN", "0.03"))  # leftover echo after the browser's echo cancelling (the guard is for that; it doesn't replace it)


def speech(text, v="bm_george"):
    """Text -> 16 kHz float audio, like a mic would hear a person (a different voice from Claude's)."""
    a = voice.synth(text, v).result()
    n = int(len(a) * SR_IN / SR_OUT)
    return np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a).astype(np.float32)


def to16(a24):
    n = int(len(a24) * SR_IN / SR_OUT)
    return np.interp(np.linspace(0, len(a24) - 1, n), np.arange(len(a24)), a24).astype(np.float32)


class Page:
    """Pretend call page: mic frames out at real pace; Claude's audio in (played, then 'drained'); messages logged."""

    def __init__(self, srv, ws):
        self.srv, self.ws = srv, ws
        self.say_q = []                    # audio waiting to go into the mic
        self.echo = np.zeros(0, np.float32)   # Claude's voice coming back into the mic (when echo is on)
        self.echo_on = False
        self.msgs, self.audio_turns = [], set()
        self.play_until = 0.0

    async def mic(self):
        while True:
            frame = (rng.standard_normal(512) * 0.0015).astype(np.float32)        # quiet room
            if self.say_q:
                a = self.say_q[0]
                n = min(512, len(a))
                frame[:n] += a[:n]
                self.say_q[0] = a[n:]
                if not len(self.say_q[0]):
                    self.say_q.pop(0)
            if self.echo_on and len(self.echo):
                n = min(512, len(self.echo))
                frame[:n] += self.echo[:n] * ECHO_GAIN
                self.echo = self.echo[n:]
            await self.ws.send_bytes((np.clip(frame, -1, 1) * 32767).astype("<i2").tobytes())
            await asyncio.sleep(0.032)

    async def receive(self):
        async for m in self.ws:
            if m.type == aiohttp.WSMsgType.BINARY:
                turn = int.from_bytes(m.data[:4], "little")
                a = np.frombuffer(m.data[4:], "<i2").astype(np.float32) / 32768
                self.audio_turns.add(turn)
                self.echo = np.concatenate([self.echo, np.zeros(int(0.15 * SR_IN), np.float32), to16(a)])
                start = max(time.time(), self.play_until)
                self.play_until = start + len(a) / SR_OUT
                asyncio.get_running_loop().call_later(self.play_until - time.time() + 0.05, self._drained, turn)
            else:
                j = json.loads(m.data)
                self.msgs.append(j)
                if j.get("type") == "stop":                 # the page drops what it was playing
                    self.echo = np.zeros(0, np.float32)
                    self.play_until = time.time()

    def _drained(self, turn):
        if time.time() >= self.play_until - 0.01 and not self.ws.closed:
            asyncio.ensure_future(self.ws.send_str(json.dumps({"type": "drained", "turn": turn})))

    def says(self, *texts, gap=0.0):
        for i, t in enumerate(texts):
            if i:
                self.say_q.append(np.zeros(int(gap * SR_IN), np.float32))
            self.say_q.append(speech(t))

    def notes(self):
        return [m["text"] for m in self.msgs if m.get("type") == "note"]


async def open_call(**env):
    srv = await Server().start(**env)
    await srv.call("initialize", {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "t"}})
    async with aiohttp.ClientSession() as s:
        ws = await s.ws_connect(f"ws://127.0.0.1:{srv.port}/ws?t={srv.token}", origin=f"http://127.0.0.1:{srv.port}")
        page = Page(srv, ws)
        tasks = [asyncio.ensure_future(page.receive()), asyncio.ensure_future(page.mic())]
        t0 = time.time()
        while not any(m.get("s") == "listening" for m in page.msgs):
            assert time.time() - t0 < 180, page.msgs
            await asyncio.sleep(0.2)
        try:
            yield srv, page
        finally:
            for t in tasks:
                t.cancel()
            await ws.close()
            await srv.stop()


@pytest.fixture
async def call():
    async for c in open_call():
        yield c


@pytest.fixture
async def quick_call():
    """With the quick voice on (the offline fake brain: no key, no network)."""
    async for c in open_call(LIVECALL_BRAIN="fake"):
        yield c


async def next_push(srv, timeout=20, whole=False):
    while True:
        m = await srv.read(timeout)
        if m.get("method") == "notifications/claude/channel":
            return m["params"] if whole else m["params"]["content"]


def words(s):
    return " ".join("".join(c for c in s.lower() if c.isalnum() or c == " ").split())


async def test_a_sentence_is_heard(call):
    srv, page = call
    page.says("Can you check why the tests are failing?")
    got = await next_push(srv)
    # (with the 100 ms pause the sentence can arrive in two pieces, joined: "Can you check? Can why the tests…")
    assert words(got).startswith("can you check") and words(got).endswith("the tests are failing"), got


async def test_two_pieces_go_as_one_message(call):
    srv, page = call
    page.says("Can you look at the dashboard", "and tell me what changed today?", gap=0.6)
    got = await next_push(srv)
    assert "dashboard" in words(got) and "what changed to" in words(got), got   # (Parakeet: "to day")
    with pytest.raises(asyncio.TimeoutError):                 # ...and nothing else follows
        await next_push(srv, timeout=3)


async def test_claudes_own_voice_is_not_taken_for_the_user(call):
    srv, page = call
    page.echo_on = True                                       # speakers, no echo cancelling: its voice comes back
    await srv.call("tools/call", {"name": "reply", "arguments": {
        "text": "The tests fail because the database fixture was renamed last week. I fixed the import."}})
    with pytest.raises(asyncio.TimeoutError):
        await next_push(srv, timeout=12)
    assert page.audio_turns, "Claude's voice never played"
    assert not any(m.get("type") == "stop" for m in page.msgs), "it cut itself off"


async def test_talking_over_claude_stops_it_and_is_heard(call):
    srv, page = call
    page.echo_on = True
    await srv.call("tools/call", {"name": "reply", "arguments": {
        "text": "Here is the long version. The fixture was renamed, the import broke, three files use it, and I "
                "updated each of them, then ran the whole suite twice to be sure nothing else depended on it."}})
    t0 = time.time()
    while not page.audio_turns:
        assert time.time() - t0 < 20
        await asyncio.sleep(0.1)
    await asyncio.sleep(1.5)                                  # Claude is mid-sentence
    page.says("Hold on, which three files?")
    got = await next_push(srv, timeout=25)
    assert "which three files" in words(got), got
    assert any(m.get("type") == "stop" for m in page.msgs), "Claude's voice wasn't stopped"


async def wait_for(pred, timeout=20):
    t0 = time.time()
    while not pred():
        assert time.time() - t0 < timeout
        await asyncio.sleep(0.1)


async def test_quick_voice_says_hello_then_hands_work_over(quick_call):
    srv, page = quick_call
    bots = lambda who: [m for m in page.msgs if m.get("type") == "bot" and m.get("who") == who]   # noqa: E731
    await wait_for(lambda: bots("haiku") and page.audio_turns)              # its hello, spoken
    page.says("Can you check why the tests are failing?")
    got = await next_push(srv, timeout=25, whole=True)
    # (with the 100 ms pause the sentence can arrive in two pieces, joined: "Can you check? … Can why the tests…")
    heard = words(got["content"])
    assert heard.startswith("can you check") and heard.endswith("the tests are failing"), got
    assert got["meta"]["kind"] == "job" and "one sec" in got["meta"]["you_already_said"].lower()
    assert any("one sec" in m["text"].lower() for m in bots("haiku"))      # its line came first, on the call
    # Claude's answer is spoken; nothing more is pushed for it
    await srv.call("tools/call", {"name": "reply", "arguments": {"text": "Two tests fail, both in the listener."}})
    await wait_for(lambda: bots("claude"))
    n = len(page.audio_turns)
    await wait_for(lambda: len(page.audio_turns) > n or bots("claude")[-1]["turn"] in page.audio_turns)
    page.says("Great, thanks.")                                             # small talk: the quick voice answers
    await wait_for(lambda: len(bots("haiku")) >= 3, 25)
    with pytest.raises(asyncio.TimeoutError):
        await next_push(srv, timeout=3)
