"""End-to-end, by hand (not part of pytest): a job Claude Code puts in the background. Asked on the call to run a
30-second job in the background; Claude ends its turn while it runs; when it finishes Claude Code wakes by itself.
Is the result spoken on the call? Real interactive Claude Code with the livecall plugin, the offline fake quick
voice, this script as the call page. About 3 minutes.

  CLAUDE_CONFIG_DIR=<a login with channels allowed> python tests/e2e_background.py <folder with the plugin installed>"""
import asyncio
import json
import os
import pty
import re
import select
import shutil
import sys
import tempfile
import threading
import time

import aiohttp

FOLDER = sys.argv[1]
HOME = tempfile.mkdtemp()
URL_FILE = os.path.join(HOME, "url")
BIN = os.environ.get("LIVECALL_BIN") or os.path.dirname(sys.executable)
ANSI = re.compile(rb"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07]*\x07|\x1b[()][0-9A-B]")
ASK = ("Can you check something for me: run the command sleep 30 && echo BGDONE-42 in the background, don't wait "
       "for it, and tell me what it printed when it finishes.")

pid, fd = pty.fork()
if pid == 0:
    os.chdir(FOLDER)
    os.environ.update({"TERM": "xterm-256color", "PATH": BIN + ":" + os.environ["PATH"], "LIVECALL_HOME": HOME,
                       "LIVECALL_URL_FILE": URL_FILE, "LIVECALL_BRAIN": "fake", "LIVECALL_DEBUG": "1"})
    os.execvp(shutil.which("claude") or "/opt/homebrew/bin/claude",
              ["claude", "--model", os.environ.get("M", "sonnet"), "--permission-mode", "default",
               "--dangerously-load-development-channels", "plugin:livecall@livecall"])

screen, mark, done, RESULTS = b"", 0, threading.Event(), []


def terminal():
    global screen, mark
    while not done.is_set():
        r, _, _ = select.select([fd], [], [], 0.3)
        if not r:
            continue
        try:
            screen += os.read(fd, 65536)
        except OSError:
            return
        t = ANSI.sub(b"", screen[mark:]).decode(errors="replace").replace(" ", "")
        if "entertoconfirm" in t.lower() or "entertocontinue" in t.lower():
            time.sleep(0.5)
            os.write(fd, b"\x1b[B\r" if "❯No,exit" in t else b"\r")
            mark = len(screen)


def check(name, ok, extra=""):
    RESULTS.append(bool(ok))
    print(f"  {'PASS' if ok else 'FAIL'}: {name} {extra}")


def events(kind=None):
    try:
        return [j for j in map(json.loads, open(os.path.join(HOME, "events.jsonl")))
                if kind is None or j.get("kind") == kind]
    except OSError:
        return []


async def main():
    threading.Thread(target=terminal, daemon=True).start()
    t0 = time.time()
    while not (os.path.exists(URL_FILE) and open(URL_FILE).read()):
        if time.time() - t0 > 90:
            raise SystemExit("livecall never started")
        await asyncio.sleep(0.3)
    url = open(URL_FILE).read().strip()
    port, token = re.search(r":(\d+)/", url).group(1), url.split("t=")[1]
    await asyncio.sleep(5)
    s = aiohttp.ClientSession()
    ws = await s.ws_connect(f"ws://127.0.0.1:{port}/ws?t={token}", origin=f"http://127.0.0.1:{port}")
    msgs = []

    async def rx():
        async for m in ws:
            if m.type == aiohttp.WSMsgType.TEXT:
                j = json.loads(m.data)
                j["at"] = time.time()
                msgs.append(j)
            elif m.type == aiohttp.WSMsgType.BINARY:       # its voice: "played", so it counts as heard
                turn = int.from_bytes(m.data[:4], "little")
                asyncio.get_running_loop().call_later((len(m.data) - 4) / 48000 + 0.1, lambda t=turn: asyncio.ensure_future(
                    ws.send_str(json.dumps({"type": "drained", "turn": t}))) if not ws.closed else None)
    task = asyncio.ensure_future(rx())
    while not any(m.get("s") == "listening" for m in msgs) and time.time() - t0 < 120:
        await asyncio.sleep(0.3)
    await asyncio.sleep(6)                                  # (its hello)
    asked = time.time()
    await ws.send_str(json.dumps({"type": "say", "text": ASK}))
    await asyncio.sleep(150)                                # the job, the turn ending, the 30 s, the wake-up
    spoken = [(round(m["at"] - asked), m.get("who"), m.get("text", "")) for m in msgs if m.get("type") == "bot"]
    claude_said = "".join(t for _, who, t in spoken if who != "haiku")
    print("  on the call (seconds after asking, who, words):")
    line = None
    for at, who, txt in spoken:
        if line and line[1] == who and at - line[0] < 3:
            line = (line[0], who, line[2] + txt)
        else:
            if line:
                print(f"    {line[0]:>4}s {line[1]}: {line[2].strip()[:160]}")
            line = (at, who, txt)
    if line:
        print(f"    {line[0]:>4}s {line[1]}: {line[2].strip()[:160]}")
    work = [(round(e["t"] - asked), e.get("replied"), e.get("foreign")) for e in events("work done")]
    print("  work done (s, replied, foreign):", work)
    check("the result was spoken on the call", "BGDONE-42" in claude_said.replace(" ", "")
          or "bgdone" in claude_said.lower().replace(" ", "").replace("-", ""), repr(claude_said[-160:]))
    await ws.close()
    task.cancel()
    await s.close()
    os.write(fd, b"/exit")
    time.sleep(0.8)
    os.write(fd, b"\r")
    await asyncio.sleep(3)
    done.set()
    print(f"\n{sum(RESULTS)} of {len(RESULTS)} passed")


asyncio.run(main())
