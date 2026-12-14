"""Runs the real server the way Claude Code does (stdio) and checks the protocol, the page's guards, and the whole
pipe: typed text -> channel message; reply -> spoken audio in the page."""
import asyncio
import json
import re
import os
import sys
import tempfile

import aiohttp
import pytest


class Server:
    async def start(self, **extra_env):
        self.home = tempfile.mkdtemp()
        url_file = os.path.join(self.home, "url")
        env = {**os.environ, "LIVECALL_HOME": self.home, "LIVECALL_URL_FILE": url_file, **extra_env}
        self.p = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "livecall.main", stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            env=env)
        for _ in range(300):
            if os.path.exists(url_file) and open(url_file).read():
                break
            await asyncio.sleep(0.1)
        self.url = open(url_file).read().strip()
        self.port = int(re.search(r":(\d+)/", self.url).group(1))
        self.token = self.url.split("t=")[1]
        self.n = 0
        return self

    async def send(self, obj):
        self.p.stdin.write((json.dumps(obj) + "\n").encode())
        await self.p.stdin.drain()

    async def read(self, timeout=60):
        return json.loads(await asyncio.wait_for(self.p.stdout.readline(), timeout))

    async def call(self, method, params=None):
        self.n += 1
        await self.send({"jsonrpc": "2.0", "id": self.n, "method": method, **({"params": params} if params else {})})
        while True:
            m = await self.read()
            if m.get("id") == self.n:
                return m

    async def stop(self):
        self.p.stdin.close()
        try:
            await asyncio.wait_for(self.p.wait(), 10)
        except asyncio.TimeoutError:
            self.p.kill()


@pytest.fixture
async def srv():
    s = await Server().start()
    yield s
    await s.stop()


async def test_handshake_like_claude_code(srv):
    # Claude Code probes the new protocol first; we must refuse it so it falls back to initialize
    r = await srv.call("server/discover", {"_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28"}})
    assert r["error"]["code"] == -32601
    r = await srv.call("initialize", {"protocolVersion": "2025-11-25", "capabilities": {},
                                      "clientInfo": {"name": "claude-code", "version": "x"}})
    res = r["result"]
    assert res["protocolVersion"] == "2025-11-25"
    assert res["capabilities"]["experimental"] == {"claude/channel": {}}
    assert "reply" in res["instructions"] and "VOICE" in res["instructions"]
    await srv.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
    tools = {t["name"] for t in (await srv.call("tools/list"))["result"]["tools"]}
    assert tools == {"reply", "start_call"}


async def test_reply_without_a_call_says_so(srv):
    r = await srv.call("tools/call", {"name": "reply", "arguments": {"text": "hello"}})
    assert "No call is open" in r["result"]["content"][0]["text"]
    r = await srv.call("tools/call", {"name": "nope", "arguments": {}})
    assert "error" in r


async def test_nothing_but_protocol_on_stdout(srv):
    """Library chatter goes to the log file, never into the protocol pipe."""
    r = await srv.call("ping")
    assert r == {"jsonrpc": "2.0", "id": srv.n, "result": {}}
    assert "started" in open(os.path.join(srv.home, "livecall.log")).read()


async def test_page_guards(srv):
    base = f"http://127.0.0.1:{srv.port}"
    async with aiohttp.ClientSession() as s:
        assert (await s.get(base + "/")).status == 403                                  # no token
        assert (await s.get(base + "/?t=wrong")).status == 403                          # wrong token
        assert (await s.get(srv.url)).status == 200
        assert (await s.get(srv.url, headers={"Host": f"evil.example:{srv.port}"})).status == 403   # DNS rebinding
        with pytest.raises(aiohttp.WSServerHandshakeError):                             # another web page
            await s.ws_connect(f"ws://127.0.0.1:{srv.port}/ws?t={srv.token}", origin="https://evil.example")
        with pytest.raises(aiohttp.WSServerHandshakeError):
            await s.ws_connect(f"ws://127.0.0.1:{srv.port}/ws?t=wrong", origin=base)


async def test_the_whole_pipe(srv):
    """Typed text becomes a channel message; a reply comes back as the page's text and audio."""
    base = f"http://127.0.0.1:{srv.port}"
    async with aiohttp.ClientSession() as s:
        ws = await s.ws_connect(f"ws://127.0.0.1:{srv.port}/ws?t={srv.token}", origin=base)
        states = []
        while "listening" not in states:                 # the voice and the ears load first
            m = await ws.receive(timeout=120)
            states.append(json.loads(m.data).get("s"))
        await ws.send_str(json.dumps({"type": "say", "text": "  what's the   time? "}))
        push = await srv.read()
        assert push["method"] == "notifications/claude/channel"
        assert push["params"]["content"] == "what's the time?"
        assert push["params"]["meta"] == {"via": "voice_call", "answer_with": "the reply tool, spoken aloud"}

        r = await srv.call("tools/call", {"name": "reply", "arguments": {"text": "It's noon. Details are on screen."}})
        assert r["result"]["content"][0]["text"] == "Spoken on the call."
        got_text, audio = None, 0
        while audio < 24000 * 0.5:                       # at least half a second of voice
            m = await ws.receive(timeout=60)
            if m.type == aiohttp.WSMsgType.BINARY:
                audio += (len(m.data) - 4) // 2
            elif json.loads(m.data).get("type") == "bot":
                got_text = json.loads(m.data)["text"]
        assert got_text == "It's noon. Details are on screen."
        await ws.close()
