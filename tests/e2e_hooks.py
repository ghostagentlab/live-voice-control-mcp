"""End-to-end, by hand (not part of pytest): real interactive Claude Code with the livecall PLUGIN (channel + hooks),
the offline fake quick voice, and this script as the call page (typed words). Checks what step 4 is for: the hooks
report Claude's tools, an approval prompt is said, its turn ending ends the job, Stop blocks its next step, a new
question works after a stop (also one asked while a long stopped step is still running), and Esc in the terminal
after a Stop doesn't leave the next typed request blocked, Esc alone ends the job on the call, a question Claude asks on
the screen is said once, two replies in one turn are both spoken, and a second session stays out of it. Takes
about 8 minutes.

  CLAUDE_CONFIG_DIR=<a login with channels allowed> python tests/e2e_hooks.py <folder with the plugin installed>

The folder needs `claude plugin marketplace add <this repo>`, `claude plugin install livecall@livecall --scope local`
and `mcp__plugin_livecall_livecall__reply` allowed in its .claude/settings.local.json."""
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
BIN = os.environ.get("LIVECALL_BIN") or os.path.dirname(sys.executable)   # (an installed copy's folder)
ANSI = re.compile(rb"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07]*\x07|\x1b[()][0-9A-B]")
ENV = {"TERM": "xterm-256color", "PATH": BIN + ":" + os.environ["PATH"], "LIVECALL_HOME": HOME,
       "LIVECALL_URL_FILE": URL_FILE, "LIVECALL_BRAIN": "fake", "LIVECALL_DEBUG": "1"}

pid, fd = pty.fork()
if pid == 0:
    os.chdir(FOLDER)
    os.environ.update(ENV)
    os.execvp(shutil.which("claude") or "/opt/homebrew/bin/claude", ["claude", "--model", os.environ.get("M", "sonnet"),
                                           "--permission-mode", "default",      # so approval prompts do appear
                                           "--dangerously-load-development-channels", "plugin:livecall@livecall"])

screen, mark = b"", 0
done = threading.Event()
approve = threading.Event()                 # set: permission prompts get Enter too
approve.set()


def terminal():
    """Read Claude Code's screen; Enter on start-up dialogs, and on permission prompts once `approve` is set."""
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
        perm = "Doyouwanttoproceed" in t
        if (perm and approve.is_set()) or (not perm and ("entertoconfirm" in t.lower() or "entertocontinue" in t.lower())):
            time.sleep(0.5)
            os.write(fd, b"\x1b[B\r" if "❯No,exit" in t else b"\r")
            mark = len(screen)


def events():
    try:
        return [json.loads(x) for x in open(os.path.join(HOME, "events.jsonl"))]
    except OSError:
        return []


def kinds(since=0, **match):
    return [e for e in events()[since:] if all(e.get(k) == v for k, v in match.items())]


async def until(pred, secs, what):
    t0 = time.time()
    while time.time() - t0 < secs:
        if pred():
            return True
        await asyncio.sleep(0.3)
    print(f"  !! timed out waiting for {what}")
    return False


RESULTS = []


def check(name, ok):
    RESULTS.append((name, bool(ok)))
    print(f"  {'PASS' if ok else 'FAIL'}: {name}")


async def main():
    threading.Thread(target=terminal, daemon=True).start()
    if not await until(lambda: os.path.exists(URL_FILE) and open(URL_FILE).read(), 90, "the server"):
        raise SystemExit("livecall never started")
    url = open(URL_FILE).read().strip()
    port, token = re.search(r":(\d+)/", url).group(1), url.split("t=")[1]
    await asyncio.sleep(6)
    msgs = []
    async with aiohttp.ClientSession() as s:
        ws = await s.ws_connect(f"ws://127.0.0.1:{port}/ws?t={token}", origin=f"http://127.0.0.1:{port}")

        playing = [0.0]                                 # Claude's voice "plays" at real pace, then the page says so

        def drained(turn):
            if time.time() >= playing[0] - 0.01 and not ws.closed:
                asyncio.ensure_future(ws.send_str(json.dumps({"type": "drained", "turn": turn})))

        async def receive():
            async for m in ws:
                if m.type == aiohttp.WSMsgType.BINARY:
                    turn = int.from_bytes(m.data[:4], "little")
                    playing[0] = max(time.time(), playing[0]) + (len(m.data) - 4) / 2 / 24000
                    asyncio.get_running_loop().call_later(playing[0] - time.time() + 0.05, drained, turn)
                if m.type == aiohttp.WSMsgType.TEXT:
                    j = json.loads(m.data)
                    msgs.append(j)
                    if j.get("type") in ("bot", "sent", "work", "note"):
                        print("   ", {k: v for k, v in j.items() if k != "turn"})
        rx = asyncio.ensure_future(receive())
        await until(lambda: any(m.get("s") == "listening" for m in msgs), 120, "listening")
        await asyncio.sleep(3)

        def say(text):
            print(f"\nYOU: {text}")
            return ws.send_str(json.dumps({"type": "say", "text": text}))
        bots = lambda who, n=0: [m for m in msgs[n:] if m.get("type") == "bot" and m.get("who") == who]   # noqa: E731
        works = lambda state, n=0: [m for m in msgs[n:] if m.get("type") == "work" and m.get("state") == state]  # noqa

        # A: a job with a tool -> the hooks report it, Claude replies, its turn ending ends the job
        e0, m0 = len(events()), len(msgs)
        await say("Can you check how many files are in this folder? Use ls to look.")
        await until(lambda: works("done", m0), 120, "job A done")
        check("A the hooks are on", kinds(e0, kind="hooks on") or kinds(0, kind="hooks on"))
        check("A a tool was reported", [e for e in kinds(e0, kind="hook", event="PreToolUse") if "livecall" not in e["tool"]])
        check("A Claude's answer was spoken", bots("claude", m0))
        check("A the job ended at the end of its turn", kinds(e0, kind="work done", replied=True))

        # a hook run from outside this Claude Code session must not reach the call
        e1 = len(events())
        subprocess.run([os.path.join(BIN, "livecall-hook")], env={**os.environ, **ENV}, text=True, capture_output=True,
                       input=json.dumps({"hook_event_name": "PreToolUse", "tool_name": "Bash",
                                         "tool_input": {"command": "from-another-session"}}))
        await asyncio.sleep(1)
        check("another session's hook doesn't reach this call", not kinds(e1, kind="hook"))

        # B: a command that needs approval -> said once on the call; approved -> answer
        e0, m0 = len(events()), len(msgs)
        approve.clear()
        await say('Please check this for me: run this exact Bash command: python3 -c "print(40+2)" and tell me its '
                  "output.")
        asked = await until(lambda: kinds(e0, kind="hook", event="PermissionRequest"), 90, "approval prompt")
        await until(lambda: bots("status", m0), 15, "the line about the prompt")
        await asyncio.sleep(4)                      # (left up a moment: it must be said once, not again)
        approve.set()
        await until(lambda: works("done", m0), 120, "job B done")
        said = [m["text"] for m in bots("status", m0)]
        check("B the approval prompt was said, once", asked and said == ["I need you on the screen for that."])
        check("B answered after the OK", bots("claude", m0) and kinds(e0, kind="work done", replied=True))

        # C: stop in the middle -> its next step is blocked, nothing of it is spoken
        e0, m0 = len(events()), len(msgs)
        await say("Check this: run these as three separate Bash commands, one after another: sleep 5, then sleep 5, "
                  "then sleep 5. Then tell me you finished.")
        await until(lambda: [e for e in kinds(e0, kind="hook", event="PreToolUse") if e["tool"] == "Bash"], 90,
                    "the first sleep")
        await asyncio.sleep(1)
        print("\nYOU: (press Stop)")
        await ws.send_str(json.dumps({"type": "hush"}))
        await until(lambda: kinds(e0, kind="work dropped"), 90, "the stopped turn ending")
        check("C its next step was blocked", kinds(e0, kind="step blocked"))
        check("C the stopped turn ended", kinds(e0, kind="work dropped"))
        check("C nothing of it was spoken", not bots("claude", m0))

        # D: a new question after the stop works
        e0, m0 = len(events()), len(msgs)
        await say("Now check something else for me: what is two plus two?")
        await until(lambda: works("done", m0), 120, "job D done")
        check("D a new question after a stop is answered", bots("claude", m0) and not kinds(e0, kind="step blocked"))

        # E: a turn typed in the terminal, not from the call -> tracked as work, ends with its turn
        e0, m0 = len(events()), len(msgs)
        print("\n(typed in the terminal: run ls)")
        os.write(fd, b"Run ls with Bash and tell me here in the terminal what you see.")
        await asyncio.sleep(0.5)
        os.write(fd, b"\r")
        await until(lambda: kinds(e0, kind="work done", foreign=True), 120, "the typed turn ending")
        check("E a turn typed in the terminal is tracked and ends", kinds(e0, kind="work done", foreign=True))
        print("   spoken during it:", [m["text"] for m in msgs[m0:] if m.get("type") == "bot"])

        long = ('python3 -c "import time; time.sleep(40)" . Run each one in the foreground, never in the background, '
                "and wait for it. Then tell me you finished.")
        ran = lambda e0: [e for e in kinds(e0, kind="hook", event="PreToolUse", denied=False)   # noqa: E731
                          if e["tool"] == "Bash"]

        # F: Stop during a long step, and a new question straight away -> the stopped job does not carry on
        e0, m0 = len(events()), len(msgs)
        await say("Check this: run this exact Bash command three times, as three separate commands one after "
                  "another: " + long)
        await until(lambda: ran(e0), 90, "the first long step")
        await asyncio.sleep(6)
        check("F the OK given on the screen was noticed while the step ran", kinds(e0, kind="OK given"))
        print("\nYOU: (press Stop)")
        t_stop = time.time()
        await ws.send_str(json.dumps({"type": "hush"}))
        await asyncio.sleep(2)
        await say("Now check something else for me: what is two plus two?")
        await until(lambda: kinds(e0, kind="work done"), 120, "the new question's answer")
        ended = kinds(e0, kind="work dropped")
        took = round(ended[0]["t"] - t_stop, 1) if ended else None
        print("   Stop -> the stopped turn ended:", took, "s;  -> the new answer:",
              round(kinds(e0, kind="work done")[0]["t"] - t_stop, 1) if kinds(e0, kind="work done") else None, "s")
        check("F Stop ended the running 40 s command at once", kinds(e0, kind="step ended") and took and took < 15)
        check("F the stopped job's other steps did not run", len(ran(e0)) == 1)
        check("F the new question was answered", bots("claude", m0))
        left = subprocess.run(["pgrep", "-f", "time.sleep\\(40\\)"], capture_output=True, text=True).stdout.split()
        check("F the stopped command is no longer running", not left)

        # G: Stop on the call, then Esc in the terminal (no end-of-turn hook then) -> a typed request still runs
        e0, m0 = len(events()), len(msgs)
        await say("Check this: run this exact Bash command twice, as two separate commands: " + long)
        await until(lambda: ran(e0), 90, "the long step")
        await asyncio.sleep(6)
        print("\nYOU: (press Stop), then Esc in the terminal")
        await ws.send_str(json.dumps({"type": "hush"}))
        await asyncio.sleep(2)
        os.write(fd, b"\x1b")
        await asyncio.sleep(12)
        e1 = len(events())
        os.write(fd, b"Run ls with Bash and tell me here in the terminal what you see.")
        await asyncio.sleep(0.5)
        os.write(fd, b"\r")
        await until(lambda: kinds(e1, kind="work done", foreign=True), 90, "the typed turn ending")
        check("G a typed request after Stop + Esc is not blocked",
              ran(e1) and not kinds(e1, kind="step blocked") and kinds(e1, kind="work done", foreign=True))

        # H: Esc in the terminal while a step runs (no end-of-turn hook follows) -> the job ends, the next is a new job
        e0, m0 = len(events()), len(msgs)
        await say("Check this: run this exact Bash command: " + long)
        await until(lambda: ran(e0), 90, "the long step")
        await asyncio.sleep(6)
        print("\n(Esc in the terminal)")
        os.write(fd, b"\x1b")
        await until(lambda: kinds(e0, kind="work stopped", why="Esc"), 15, "the call noticing Esc")
        check("H Esc in the terminal ends the job on the call", kinds(e0, kind="work stopped", why="Esc")
              and works("stopped", m0))
        e1, m1 = len(events()), len(msgs)
        await say("Now check something else for me: what is three plus three?")
        await until(lambda: kinds(e1, kind="work done"), 90, "the answer after Esc")
        check("H the next question is a new job and is answered",
              kinds(e1, kind="handover") and bots("claude", m1) and not kinds(e1, kind="step blocked"))

        # I: Claude asks a question on the screen -> said once on the call; answered on screen -> it carries on
        e0, m0 = len(events()), len(msgs)
        await say("Check this: ask me which colour I prefer, red or blue, with your AskUserQuestion tool, then tell "
                  "me which one I picked.")
        q = await until(lambda: [e for e in kinds(e0, kind="hook", event="PreToolUse") if e["tool"] == "AskUserQuestion"],
                        90, "its question")
        await until(lambda: bots("status", m0), 15, "the line about the question")
        check("I a question on the screen is said on the call, once",
              q and [m["text"] for m in bots("status", m0)] == ["I need you on the screen for that."])
        for _ in range(3):                              # answered on the screen (first option, then submit)
            if kinds(e0, kind="work done"):
                break
            os.write(fd, b"\r")
            await asyncio.sleep(2.5)
        await until(lambda: kinds(e0, kind="work done"), 90, "job I done")
        check("I answered on the screen, it carried on and answered", bots("claude", m0))

        # J: two replies in one turn -> both spoken, one job, ended once
        e0, m0 = len(events()), len(msgs)
        await say("Check this: first tell me on the call that you are starting, then run ls with Bash, then tell me "
                  "on the call how many entries there are. Two separate spoken replies.")
        await until(lambda: kinds(e0, kind="work done"), 120, "job J done")
        await asyncio.sleep(2)
        print("   replies:", [m["text"] for m in bots("claude", m0)])
        check("J two replies in one turn are both spoken, and the job ends once",
              len(bots("claude", m0)) >= 2 and len(kinds(e0, kind="work done")) == 1)

        # K: a second real Claude Code session in the same folder, no call of its own -> nothing reaches this call
        e0 = len(events())
        other = await asyncio.to_thread(
            subprocess.run, [shutil.which("claude") or "/opt/homebrew/bin/claude", "-p", "--model", "sonnet",
                             "Run ls -a with Bash and tell me what it printed."],
            cwd=FOLDER, env={**os.environ, **ENV}, capture_output=True, text=True, timeout=180)
        print("   the other session said:", other.stdout.strip()[:160].replace("\n", " "))
        check("K another real session's tools don't reach this call, and it works normally",
              other.returncode == 0 and other.stdout.strip() and not kinds(e0, kind="hook"))
        rx.cancel()
        await ws.close()
    print("\nRESULT:", f"{sum(ok for _, ok in RESULTS)}/{len(RESULTS)} passed")
    for e in events():
        if e["kind"] in ("hook", "hooks on", "work done", "work dropped", "step blocked", "handover", "work stopped"):
            print("   log:", {k: v for k, v in e.items() if k != "t"})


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
