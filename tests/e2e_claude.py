"""End-to-end, by hand (not part of pytest): real interactive Claude Code with livecall loaded as a dev channel.
Plays the call page over the WebSocket: says things, waits for Claude's spoken reply, times it.

  CLAUDE_CONFIG_DIR=<a login with channels allowed> python tests/e2e_claude.py <folder with livecall added>

The folder needs `claude mcp add -s local livecall -e LIVECALL_URL_FILE=/tmp/livecall_url -- <python> -m
livecall.main` and `mcp__livecall__reply` allowed in its .claude/settings.local.json."""
import asyncio
import json
import os
import pty
import re
import select
import sys
import threading
import time

import aiohttp

FOLDER = sys.argv[1]
URL_FILE = "/tmp/livecall_url"
ANSI = re.compile(rb"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07]*\x07|\x1b[()][0-9A-B]")
SAYS = sys.argv[2:] or ["Hi Claude, quick test: what's two plus two?",
                        "And how many files are in this folder?"]

if os.path.exists(URL_FILE):
    os.remove(URL_FILE)
pid, fd = pty.fork()
if pid == 0:
    os.chdir(FOLDER)
    os.environ["TERM"] = "xterm-256color"
    os.execvp("/opt/homebrew/bin/claude", ["claude", "--model", os.environ.get("M", "sonnet"),
                                           "--dangerously-load-development-channels", "server:livecall"])

screen, mark = b"", 0
done = threading.Event()


def terminal():
    """Read Claude Code's screen; press Enter on start-up dialogs (Yes on folder trust)."""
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
        if ("entertoconfirm" in t.lower() or "entertocontinue" in t.lower()) and "Doyouwanttoproceed" not in t:
            time.sleep(0.5)
            os.write(fd, b"\x1b[B\r" if "❯No,exit" in t else b"\r")
            mark = len(screen)


async def main():
    threading.Thread(target=terminal, daemon=True).start()
    t0 = time.time()
    while not os.path.exists(URL_FILE):
        if time.time() - t0 > 90:
            raise SystemExit("livecall never started")
        await asyncio.sleep(0.5)
    url = open(URL_FILE).read().strip()
    port = re.search(r":(\d+)/", url).group(1)
    token = url.split("t=")[1]
    await asyncio.sleep(6)                     # let the session settle after the dialogs
    async with aiohttp.ClientSession() as s:
        ws = await s.ws_connect(f"ws://127.0.0.1:{port}/ws?t={token}", origin=f"http://127.0.0.1:{port}")
        while True:
            m = json.loads((await ws.receive(timeout=120)).data)
            if m.get("s") == "listening":
                break
        for said in SAYS:
            print(f"\nYOU: {said}")
            t = time.time()
            await ws.send_str(json.dumps({"type": "say", "text": said}))
            text, audio, first_audio, claude_at = None, 0, None, None
            while time.time() - t < 90:
                try:
                    m = await ws.receive(timeout=10)
                except (asyncio.TimeoutError, TimeoutError):
                    continue
                if m.type == aiohttp.WSMsgType.BINARY:
                    first_audio = first_audio or time.time() - t
                    audio += (len(m.data) - 4) // 2
                    continue
                j = json.loads(m.data)
                if j.get("type") == "bot":
                    text = j["text"]
                    who = j.get("who", "claude")
                    print(f"  {who.upper()} ({time.time() - t:.1f} s): {text}")
                    if who == "claude":
                        claude_at = time.time()
                elif j.get("type") == "sent":
                    print(f"  -> to Claude [{j.get('kind', '')}] ({time.time() - t:.1f} s): {j['text']}")
                elif j.get("type") == "note":
                    print("  note:", j["text"])
                if claude_at and time.time() - claude_at > 3:    # Claude's answer, and the rest of its sentences
                    break
                if text and audio and os.environ.get("QUICK_ONLY"):
                    await asyncio.sleep(3)
                    break
            if first_audio:
                print(f"  first sound after {first_audio:.1f} s")
            await asyncio.sleep(2)
        await ws.close()


try:
    asyncio.run(main())
finally:
    done.set()
    for k in (b"\x03", b"\x03"):
        try:
            os.write(fd, k)
            time.sleep(0.6)
        except OSError:
            pass
    try:
        os.kill(pid, 2)
    except ProcessLookupError:
        pass
    with open("/tmp/livecall_e2e_screen.txt", "wb") as f:
        f.write(ANSI.sub(b"", screen))
