"""End-to-end, by hand (not part of pytest): what's said on the call and never reached Claude goes with the next message
typed in Claude Code (chat.html callSince / callUntold; here the UserPromptSubmit hook). Real interactive Claude Code
with the livecall plugin, the offline fake quick voice, this script as the call page. About 2 minutes.

  CLAUDE_CONFIG_DIR=<a login with channels allowed> python tests/e2e_carry.py <folder with the plugin installed>

1. During a call: small talk the quick voice answers itself, then a message typed in the terminal asks about it.
2. After hanging up: the same, with the words kept from the call."""
import asyncio
import glob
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
CFG = os.environ["CLAUDE_CONFIG_DIR"]
HOME = tempfile.mkdtemp()
URL_FILE = os.path.join(HOME, "url")
BIN = os.environ.get("LIVECALL_BIN") or os.path.dirname(sys.executable)
ANSI = re.compile(rb"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07]*\x07|\x1b[()][0-9A-B]")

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


def type_line(text):
    os.write(fd, text.encode())
    time.sleep(0.8)
    os.write(fd, b"\r")


def check(name, ok, extra=""):
    RESULTS.append(bool(ok))
    print(f"  {'PASS' if ok else 'FAIL'}: {name} {extra}")


def last_answer():
    """Claude's last written answer in this session's transcript."""
    sid = json.load(open(os.path.join(CFG, "sessions", f"{pid}.json")))["sessionId"]
    f = glob.glob(os.path.join(CFG, "projects", "*", sid + ".jsonl"))[0]
    out = ""
    for line in open(f):
        j = json.loads(line)
        if j.get("type") == "assistant":
            for b in (j.get("message") or {}).get("content") or []:
                if b.get("type") == "text":
                    out = b["text"]
    return out


def events(kind):
    try:
        return [j for j in map(json.loads, open(os.path.join(HOME, "events.jsonl"))) if j.get("kind") == kind]
    except OSError:
        return []


async def small_talk(port, token, words, hang_up):
    """Open the call page's connection, type small talk the quick voice answers itself, let it be heard."""
    s = aiohttp.ClientSession()
    ws = await s.ws_connect(f"ws://127.0.0.1:{port}/ws?t={token}", origin=f"http://127.0.0.1:{port}")
    msgs = []

    async def rx():
        async for m in ws:
            if m.type == aiohttp.WSMsgType.TEXT:
                msgs.append(json.loads(m.data))
            elif m.type == aiohttp.WSMsgType.BINARY:       # its voice: "played", so it counts as heard
                turn = int.from_bytes(m.data[:4], "little")
                asyncio.get_running_loop().call_later((len(m.data) - 4) / 48000 + 0.1, lambda t=turn: asyncio.ensure_future(
                    ws.send_str(json.dumps({"type": "drained", "turn": t}))) if not ws.closed else None)
    task = asyncio.ensure_future(rx())
    t0 = time.time()
    while not any(m.get("s") == "listening" for m in msgs) and time.time() - t0 < 120:
        await asyncio.sleep(0.3)
    await asyncio.sleep(6)                                  # (its hello)
    await ws.send_str(json.dumps({"type": "say", "text": words}))
    await asyncio.sleep(6)
    said = "".join(m.get("text", "") for m in msgs if m.get("type") == "bot")
    sent = [m for m in msgs if m.get("type") == "sent"]
    if hang_up:
        await ws.close()
        task.cancel()
        await s.close()
        return said, sent, None
    return said, sent, (s, ws, task)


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

    # 1. typed during the call
    said, sent, keep = await small_talk(port, token, "My cat is called Biscuit, by the way.", hang_up=False)
    check("small talk stays on the call (nothing sent to Claude Code)", not sent and said, said[-80:])
    type_line("Without using any tools: what is my cat called? If you don't know, say UNKNOWN. One line.")
    await asyncio.sleep(30)
    a = last_answer()
    check("typed during the call: Claude Code knows what was said on the call", "biscuit" in a.lower(), repr(a[:120]))
    s, ws, task = keep
    await ws.close()
    task.cancel()
    await s.close()
    await asyncio.sleep(2)

    # 2. typed after hanging up
    said, sent, _ = await small_talk(port, token, "And my dog is called Pepper.", hang_up=True)
    await asyncio.sleep(2)
    kept = os.path.join(HOME, "run", f"{pid}.untold.json")
    check("hung up: the call's words are kept", os.path.exists(kept) and "Pepper" in open(kept).read())
    type_line("Without using any tools: what is my dog called? If you don't know, say UNKNOWN. One line.")
    await asyncio.sleep(30)
    a = last_answer()
    check("the next typed message: Claude Code knows", "pepper" in a.lower(), repr(a[:120]))
    check("...and they're given once", not os.path.exists(kept))
    type_line("/exit")
    await asyncio.sleep(3)
    done.set()
    print(f"\n{sum(RESULTS)} of {len(RESULTS)} passed")


asyncio.run(main())
