"""End-to-end, by hand (not part of pytest): does a call started in a real Claude Code session get that chat's last
messages (context.py)? Real interactive Claude Code with the livecall plugin, the offline fake quick voice, this
script as the call page. Also checks the server is Claude Code's own child (the hooks and the session lookup both
need that) and that a /clear is followed. About 2 minutes.

  CLAUDE_CONFIG_DIR=<a login with channels allowed> python tests/e2e_context.py <folder with the plugin installed>

LIVECALL_BIN=<folder> runs the `livecall` found there (an installed copy) instead of this Python's own."""
import asyncio
import json
import os
import pty
import re
import select
import shutil
import subprocess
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

pid, fd = pty.fork()
if pid == 0:
    os.chdir(FOLDER)
    os.environ.update({"TERM": "xterm-256color", "PATH": BIN + ":" + os.environ["PATH"], "LIVECALL_HOME": HOME,
                       "LIVECALL_URL_FILE": URL_FILE, "LIVECALL_BRAIN": "fake", "LIVECALL_DEBUG": "1"})
    os.execvp(shutil.which("claude") or "/opt/homebrew/bin/claude",
              ["claude", "--model", os.environ.get("M", "haiku"), "--permission-mode", "default",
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


def starts():
    try:
        return [j for j in map(json.loads, open(os.path.join(HOME, "events.jsonl"))) if j.get("kind") == "call start"]
    except OSError:
        return []


async def call_note(port, token):
    """Open the call page's connection, return its chat-context note, hang up."""
    async with aiohttp.ClientSession() as s:
        ws = await s.ws_connect(f"ws://127.0.0.1:{port}/ws?t={token}", origin=f"http://127.0.0.1:{port}")
        t0 = time.time()
        while time.time() - t0 < 30:
            m = await ws.receive(timeout=30)
            if m.type == aiohttp.WSMsgType.TEXT and "chat context" in m.data:
                await ws.close()
                return json.loads(m.data)["text"]
        await ws.close()
    return ""


async def main():
    threading.Thread(target=terminal, daemon=True).start()
    t0 = time.time()
    while not (os.path.exists(URL_FILE) and open(URL_FILE).read()):
        if time.time() - t0 > 90:
            raise SystemExit("livecall never started")
        await asyncio.sleep(0.3)
    url = open(URL_FILE).read().strip()
    port, token = re.search(r":(\d+)/", url).group(1), url.split("t=")[1]
    spid = re.search(r"pid (\d+)", open(os.path.join(HOME, "livecall.log")).read()).group(1)
    ps = lambda what, p: subprocess.run(["ps", "-o", what + "=", "-p", str(p)], capture_output=True, text=True).stdout.strip()  # noqa: E731
    check("the server is Claude Code's own child", ps("ppid", spid) == str(pid), f"(server: {ps('command', spid)[:90]})")
    await asyncio.sleep(6)

    note = await call_note(port, token)
    check("a call before anything is typed: no chat context", "none" in note, note)

    type_line("Remember this word: pineapple. Answer with just: noted.")
    await asyncio.sleep(25)
    note = await call_note(port, token)
    s = starts()[-1]
    check("a call after one typed turn has that chat", "last 2 messages" in note and s["context_messages"] == 2, f"{note} {s}")

    type_line("/clear")
    await asyncio.sleep(6)
    type_line("Answer with just the word: fresh.")
    await asyncio.sleep(25)
    note = await call_note(port, token)
    s = starts()[-1]
    check("after /clear the call has only the new chat", "last 2 messages" in note and s["context_messages"] == 2
          and s["context_chars"] < 80, f"{note} {s}")
    type_line("/exit")
    await asyncio.sleep(3)
    done.set()
    print(f"\n{sum(RESULTS)} of {len(RESULTS)} passed")


asyncio.run(main())
