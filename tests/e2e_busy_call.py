"""End-to-end, by hand (not part of pytest): Call pressed while Claude Code is already working on something typed in
the chat before the call. Does the hello know about it, do progress lines and the hold music come, and is anything
said when it ends? Real interactive Claude Code with the livecall plugin, the offline fake quick voice, this script
as the call page. About 2 minutes.

  CLAUDE_CONFIG_DIR=<a login with channels allowed> SHAPE=long|steps python tests/e2e_busy_call.py <folder>"""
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
TASKS = {"long": "Run the command python3 -c \"import time; time.sleep(25); print('BUSYDONE-7')\" (not in the background) "
                 "and tell me what it printed.",
         "steps": "Run these as separate commands, one at a time, not in the background: sleep 6, then sleep 6, "
                  "then sleep 6, then echo STEPS-9. Then tell me what the last one printed."}
TASK = TASKS[os.environ.get("SHAPE", "long")]

pid, fd = pty.fork()
if pid == 0:
    os.chdir(FOLDER)
    os.environ.update({"TERM": "xterm-256color", "PATH": BIN + ":" + os.environ["PATH"], "LIVECALL_HOME": HOME,
                       "LIVECALL_URL_FILE": URL_FILE, "LIVECALL_BRAIN": "fake", "LIVECALL_DEBUG": "1"})
    os.execvp(shutil.which("claude") or "/opt/homebrew/bin/claude",
              ["claude", "--model", os.environ.get("M", "sonnet"), "--permission-mode", "default", "--allowedTools=Bash",
               "--dangerously-load-development-channels", "plugin:livecall@livecall"])

screen, mark, done = b"", 0, threading.Event()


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


def events():
    try:
        return [json.loads(x) for x in open(os.path.join(HOME, "events.jsonl"))]
    except OSError:
        return []


async def main():
    threading.Thread(target=terminal, daemon=True).start()
    t0 = time.time()
    while not (os.path.exists(URL_FILE) and open(URL_FILE).read()):
        if time.time() - t0 > 90:
            print(ANSI.sub(b"", screen).decode(errors="replace")[-1500:])
            raise SystemExit("livecall never started")
        await asyncio.sleep(0.3)
    url = open(URL_FILE).read().strip()
    port, token = re.search(r":(\d+)/", url).group(1), url.split("t=")[1]
    await asyncio.sleep(5)
    for ch in TASK:                                         # typed in the chat, before any call
        os.write(fd, ch.encode())
        await asyncio.sleep(0.005)
    await asyncio.sleep(0.5)
    os.write(fd, b"\r")
    typed = time.time()
    note = os.path.join(os.environ.get("CLAUDE_CONFIG_DIR", os.path.expanduser("~/.claude")), "sessions", f"{pid}.json")
    for i in range(10):
        await asyncio.sleep(1)
        try:
            print(f"  {i + 1}s: Claude Code's note says", json.load(open(note)).get("status"))
        except (OSError, ValueError) as e:
            print(f"  {i + 1}s: no note", e)
    s = aiohttp.ClientSession()
    ws = await s.ws_connect(f"ws://127.0.0.1:{port}/ws?t={token}", origin=f"http://127.0.0.1:{port}")
    msgs = []

    async def rx():
        async for m in ws:
            if m.type == aiohttp.WSMsgType.TEXT:
                j = json.loads(m.data)
                j["at"] = time.time()
                msgs.append(j)
            elif m.type == aiohttp.WSMsgType.BINARY:
                turn = int.from_bytes(m.data[:4], "little")
                asyncio.get_running_loop().call_later((len(m.data) - 4) / 48000 + 0.1, lambda t=turn: asyncio.ensure_future(
                    ws.send_str(json.dumps({"type": "drained", "turn": t}))) if not ws.closed else None)
    task = asyncio.ensure_future(rx())
    await asyncio.sleep(70)
    print(f"  task: {TASK}\n  call opened 10 s after typing it")
    print("  to the page (s after typing, what, words):")
    rows = []
    for m in msgs:
        if m.get("type") == "bot":
            who = "says (" + str(m.get("who")) + ")"
            if rows and rows[-1][1] == who and m["at"] - rows[-1][3] < 3:
                rows[-1][2] += m.get("text", "")
                rows[-1][3] = m["at"]
                continue
            rows.append([m["at"], who, m.get("text", ""), m["at"]])
        elif m.get("type") in ("work", "note"):
            rows.append([m["at"], m["type"] + " " + str(m.get("state") or ""),
                         str(m.get("text") or m.get("request") or m.get("secs") or ""), m["at"]])
    for at, what, words, _ in rows:
        print(f"    {round(at - typed):>4}s {what}: {words.strip()[:200]}")
    print("  events:")
    for e in events():
        if e.get("kind") in ("call start", "call joined busy work", "hook", "work done", "work dropped"):
            print(f"    {round(e['t'] - typed):>4}s {e.get('kind')} {e.get('event') or ''} {e.get('tool') or ''}"
                  f" {e.get('request') or ''}")
    if os.environ.get("SCREEN"):
        print(ANSI.sub(b"", screen).decode(errors="replace")[-1200:])
    await ws.close()
    task.cancel()
    await s.close()
    os.write(fd, b"/exit")
    time.sleep(0.8)
    os.write(fd, b"\r")
    await asyncio.sleep(3)
    done.set()


asyncio.run(main())
