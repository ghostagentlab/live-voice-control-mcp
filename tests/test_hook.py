"""The Claude Code hook (hook.py): it finds the call its own Claude Code session opened, reports to it, and passes a
stop on. Here pytest stands in for Claude Code: it starts the server and runs the hook, as Claude Code does."""
import asyncio
import json
import os
import subprocess
import sys
import time

from test_listening import next_push, open_call, wait_for

from livecall import hook


def run_hook(home, event, tool="", **tool_input):
    ev = {"hook_event_name": event, "tool_name": tool, "tool_input": tool_input, "session_id": "s1"}
    t0 = time.time()
    p = subprocess.run([sys.executable, "-m", "livecall.hook"], input=json.dumps(ev), capture_output=True, text=True,
                       env={**os.environ, "LIVECALL_HOME": home}, timeout=20)
    return p.stdout.strip(), time.time() - t0


def test_only_the_call_this_session_opened(tmp_path):
    (tmp_path / "500.json").write_text(json.dumps({"port": 1, "token": "a"}))
    (tmp_path / "700.json").write_text(json.dumps({"port": 2, "token": "b"}))
    assert hook.call_for(["900", "700", "500", "1"], tmp_path)["port"] == 2      # the nearest parent's call
    assert hook.call_for(["901", "1"], tmp_path) is None                         # another session's hook: not its call
    assert str(os.getppid()) == hook.ancestors()[0]


def test_no_call_open_does_nothing_fast(tmp_path):
    out, secs = run_hook(str(tmp_path), "PreToolUse", "Bash", command="ls")
    assert out == "" and secs < 1.0


async def test_hook_reports_to_the_call_and_passes_a_stop_on():
    async for srv, page in open_call(LIVECALL_BRAIN="fake", LIVECALL_DEBUG="1"):
        note = os.path.join(srv.home, "run", f"{os.getpid()}.json")              # (pytest is "Claude Code" here)
        assert os.path.exists(note)
        loop = asyncio.get_running_loop()
        hooked = lambda *a, **kw: loop.run_in_executor(None, lambda: run_hook(srv.home, *a, **kw))   # noqa: E731
        bots = lambda: [m for m in page.msgs if m.get("type") == "bot"]          # noqa: E731
        await wait_for(lambda: bots() and page.audio_turns)                      # the hello
        page.says("Can you check why the tests are failing?")
        await next_push(srv, timeout=25)
        out, _ = await hooked("PreToolUse", "Bash", command="npm test")
        assert out == ""                                                         # allowed
        events = lambda: [json.loads(x) for x in open(os.path.join(srv.home, "events.jsonl"))]   # noqa: E731
        assert any(e["kind"] == "hook" and e["tool"] == "Bash" for e in events())
        await page.ws.send_str(json.dumps({"type": "hush"}))                     # the Stop button
        await wait_for(lambda: any(m.get("type") == "work" and m.get("state") == "stopped" for m in page.msgs))
        out, _ = await hooked("PreToolUse", "Bash", command="npm test")
        deny = json.loads(out)["hookSpecificOutput"]
        assert deny["permissionDecision"] == "deny" and "STOP" in deny["permissionDecisionReason"]
        await hooked("Stop")                                                     # its turn ends: nothing is blocked now
        out, _ = await hooked("PreToolUse", "Bash", command="ls")
        assert out == ""
    assert not os.path.exists(note)                                              # the call closed: hooks do nothing


def test_kept_call_words_go_once_with_a_typed_message_only(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    me = str(os.getppid())                                                       # (the test is the hook's parent)
    (run / f"{me}.untold.json").write_text(json.dumps(["Sam: book the train", "Claude: Sure, which day?"]))
    (run / "99999.untold.json").write_text(json.dumps(["Sam: someone else's call"]))
    out, _ = run_hook(str(tmp_path), "PreToolUse", "Bash", command="ls")         # not a typed message: kept
    assert out == "" and (run / f"{me}.untold.json").exists()
    ev = {"hook_event_name": "UserPromptSubmit", "prompt": '<channel source="plugin:livecall:livecall">hi</channel>'}
    p = subprocess.run([sys.executable, "-m", "livecall.hook"], input=json.dumps(ev), capture_output=True, text=True,
                       env={**os.environ, "LIVECALL_HOME": str(tmp_path)}, timeout=20)
    assert p.stdout == "" and (run / f"{me}.untold.json").exists()               # the call's own message: kept
    ev["prompt"] = "and make it a return"
    p = subprocess.run([sys.executable, "-m", "livecall.hook"], input=json.dumps(ev), capture_output=True, text=True,
                       env={**os.environ, "LIVECALL_HOME": str(tmp_path)}, timeout=20)
    added = json.loads(p.stdout)["hookSpecificOutput"]
    assert added["hookEventName"] == "UserPromptSubmit"
    assert added["additionalContext"] == (hook.UNTOLD_HEAD + "\nSam: book the train\nClaude: Sure, which day?)")
    assert not (run / f"{me}.untold.json").exists() and (run / "99999.untold.json").exists()
    p = subprocess.run([sys.executable, "-m", "livecall.hook"], input=json.dumps(ev), capture_output=True, text=True,
                       env={**os.environ, "LIVECALL_HOME": str(tmp_path)}, timeout=20)
    assert p.stdout == ""                                                        # given once


async def test_hanging_up_keeps_what_the_call_said_for_the_next_typed_message():
    async for srv, page in open_call(LIVECALL_BRAIN="fake", LIVECALL_DEBUG="1"):
        kept = os.path.join(srv.home, "run", f"{os.getpid()}.untold.json")
        await wait_for(lambda: [m for m in page.msgs if m.get("type") == "bot"] and page.audio_turns)   # the hello
        typed = lambda t: page.ws.send_str(json.dumps({"type": "say", "text": t}))   # noqa: E731 (the page's text box)
        await typed("Nice day today")
        said = lambda: "".join(m.get("text", "") for m in page.msgs if m.get("type") == "bot")   # noqa: E731 (in pieces)
        await wait_for(lambda: "sounds good" in said())
        await asyncio.sleep(3)                           # (a quick-voice line counts once it has been heard)
        loop = asyncio.get_running_loop()
        ev = {"hook_event_name": "UserPromptSubmit", "prompt": "typed during the call"}
        p = await loop.run_in_executor(None, lambda: subprocess.run(
            [sys.executable, "-m", "livecall.hook"], input=json.dumps(ev), capture_output=True, text=True,
            env={**os.environ, "LIVECALL_HOME": srv.home}, timeout=20))
        ctx = json.loads(p.stdout)["hookSpecificOutput"]["additionalContext"]    # typed during the call: carried now
        assert "User: Nice day today" in ctx and "Claude: Sure, sounds good." in ctx
        await typed("Nice day today")
        await wait_for(lambda: said().count("sounds good") >= 2)
        await asyncio.sleep(3)
        await page.ws.close()                                                    # hung up: kept for the next one
        await wait_for(lambda: os.path.exists(kept))
        assert json.load(open(kept)) == ["User: Nice day today", "Claude: Sure, sounds good."]
    assert not os.path.exists(kept)                      # Claude Code closed: its chat is over, nothing to add it to
