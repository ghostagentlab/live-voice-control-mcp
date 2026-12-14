"""The quick voice's logic, in-process and offline (FakeBrain): what goes to Claude and when, and that the
conversation it keeps stays one the API would accept (FakeBrain checks it on every request)."""
import asyncio
import time

import pytest

from livecall import quickvoice
from livecall.quickvoice import FakeBrain, QuickVoice, check_history


class Ears:
    def __init__(self):
        self.speech, self.unread, self.t_last, self.t_start, self.speaking, self.turn = False, 0, 0.0, 0.0, None, 0
        self.dropped_why = []

    def next_turn(self):
        self.turn += 1
        return self.turn

    def dropped(self, why):
        self.dropped_why.append(why)

    def stop_page(self, turn):
        self.stopped_at = turn


class FakeCall:
    def __init__(self):
        self.ears = Ears()
        self.sent, self.pushes, self.said = [], [], []
        self.chunk_s = 0.0                     # how long each phrase takes to "play"
        self.by_turn = {}

    def log(self, kind, **kw):
        pass

    def send(self, obj):
        self.sent.append(obj)

    async def speak(self, tid, q, who, t):
        while (c := await q.get()) is not None:
            t.setdefault("played", time.time())
            self.said.append((who, c))
            self.by_turn.setdefault(tid, []).append(c)
            await asyncio.sleep(self.chunk_s)

    async def push(self, text, **meta):
        self.pushes.append((text, meta))

    def heard_of(self, tid):
        return " ".join(self.by_turn.get(tid, []))

    def answer_audible(self):
        return False


@pytest.fixture
def qv(monkeypatch):
    monkeypatch.setattr(quickvoice, "ADD_WAIT_S", 0.2)
    monkeypatch.setattr(quickvoice, "STATUS_FIRST_S", 100)
    call = FakeCall()
    q = QuickVoice(call, FakeBrain(), "Sam")
    return q, call


def t_at(start=None):
    now = time.time()
    return {"start": start or now, "last_speech": now}


async def say(q, text, start=None):
    tid = q.ears.next_turn()
    await q.heard(tid, text, t_at(start))
    return tid


async def settle(s=0.5):
    await asyncio.sleep(s)


async def test_small_talk_stays_with_the_quick_voice(qv):
    q, call = qv
    await say(q, "Nice day today")
    await settle()
    assert call.pushes == []
    assert " ".join(c for _, c in call.said) == "Sure, sounds good."
    check_history(q.history.m + [{"role": "user", "content": [{"type": "text", "text": "x"}]}])


async def test_work_is_handed_over_once_they_finish(qv):
    q, call = qv
    await say(q, "Can you check the tests")
    assert " ".join(c for _, c in call.said) == "Ooh, one sec."          # its line, said at once
    assert call.pushes == []                                              # ...the words wait for them to finish
    await settle()
    assert len(call.pushes) == 1
    text, meta = call.pushes[0]
    assert text == "Can you check the tests" and meta["kind"] == "job"
    assert "Ooh, one sec." in meta["you_already_said"]
    assert q.work.busy


async def test_more_words_join_the_question(qv):
    q, call = qv
    await say(q, "Can you check the tests")
    await say(q, "the listening ones")                                    # straight after: carries it on
    await settle(0.8)
    assert [p[0] for p in call.pushes] == ["Can you check the tests … the listening ones"]


async def test_words_while_it_works_go_as_a_note_and_answer_comes_back(qv):
    q, call = qv
    await say(q, "Can you check the tests")
    await settle()
    q.oq = None                                                           # (they've moved on)
    await say(q, "also look at the docs")
    await settle()
    assert call.pushes[-1][1]["kind"] == "addition"
    assert q.work.busy                                                    # talking never stops the work
    await q.told("Two tests fail, both in the listener.")
    q.answer_done()
    assert not q.work.busy
    assert q.history.m[-1] == {"role": "assistant", "content": [{"type": "text",
                                                                 "text": "Two tests fail, both in the listener."}]}
    await say(q, "great thanks")                                          # the next request is still valid
    await settle()


async def test_check_work_answers_from_the_work(qv):
    q, call = qv
    await say(q, "Can you check the tests")
    await settle()
    q.oq = None
    await say(q, "how's it going with the work")
    await settle()
    said = " ".join(c for _, c in call.said)
    assert "Let me peek." in said and "still on it" in said


async def test_talked_over_while_handing_over(qv):
    q, call = qv
    q.brain.delay = 0.05
    tid = q.ears.next_turn()
    task = asyncio.ensure_future(q.heard(tid, "Can you check the tests", t_at()))
    while not (q.reply_turn and q.reply_turn["handed"]):
        await asyncio.sleep(0.005)
    q.on_barge()                                                          # it finishes quietly, words still go
    await task
    await settle()
    assert [p[0] for p in call.pushes] == ["Can you check the tests"]
    await say(q, "and the docs too please")
    await settle()


async def test_talked_over_before_heard_joins_their_next_words(qv):
    q, call = qv
    q.brain.delay = 0.3
    tid = q.ears.next_turn()
    task = asyncio.ensure_future(q.heard(tid, "So I was thinking", t_at()))
    await asyncio.sleep(0.1)
    q.on_barge()
    await task
    assert q.lead_text == "So I was thinking"
    await say(q, "about lunch")
    await settle()
    user_texts = [b["text"] for m in q.history.m if m["role"] == "user" for b in m["content"] if b["type"] == "text"]
    assert "So I was thinking about lunch" in user_texts and "So I was thinking" not in user_texts


async def test_stop_needs_a_question_first(qv):
    q, call = qv
    await say(q, "Can you check the tests")
    await settle()
    q.haiku_last = "Sure, sounds good."
    assert "Not stopped yet" in await q._run_tool("stop_work", {}, {"muted": False}, {})
    q.haiku_last = "Want me to stop it?"
    assert await q._run_tool("stop_work", {}, {"muted": False}, {}) == "Stopped."
    await asyncio.sleep(0.01)
    assert call.pushes[-1][1]["kind"] == "stop" and not q.answer_allowed()


async def _reply_written_then_barge(q, call, barge_after_played):
    q.brain.delay, call.chunk_s = 0.05, 0.4
    tid = q.ears.next_turn()
    t = t_at()
    task = asyncio.ensure_future(q.heard(tid, "So I was thinking", t))
    while not (q.reply_turn and not q.reply_turn["streaming"]):        # written, still being spoken
        await asyncio.sleep(0.01)
    q.ears.t_start = t["played"] + barge_after_played
    q.on_barge()
    await task


async def test_talked_over_right_after_it_started_joins_their_next_words(qv):
    q, call = qv
    await _reply_written_then_barge(q, call, 0.2)
    assert q.lead_text == "So I was thinking"
    assert q.history.m == []


async def test_talked_over_later_keeps_what_they_heard(qv):
    q, call = qv
    await _reply_written_then_barge(q, call, 2.0)
    assert q.lead_text is None
    assert q.history.m[-1]["role"] == "assistant" and q.history.m[-1]["content"][0]["text"].endswith(" —")
    await say(q, "anyway")
    await settle()


async def test_hanging_up_stops_everything(qv, monkeypatch):
    q, call = qv
    await say(q, "Can you check the tests")
    q.close()                                                           # before the words were sent
    await settle()
    assert call.pushes == [] and not q.work.busy
    assert q.status_task is None or q.status_task.done()


# -- what Claude Code's hooks report (step 4) --------------------------------------------------------------------------
def hook(q, event, tool="", **tool_input):
    return q.on_hook({"hook_event_name": event, "tool_name": tool, "tool_input": tool_input})


async def handed_over(q, call, lines=None):
    """A job is with Claude and the hooks are reporting. lines: collects what Haiku #2 is asked to write."""
    if lines is not None:
        line = q.brain.line

        async def spy(system, prompt):
            lines.append(prompt)
            return await line(system, prompt)
        q.brain.line = spy
    await say(q, "Can you check the tests")
    await settle()
    assert q.work.busy and len(call.pushes) == 1


async def test_hooks_say_what_claude_is_doing(qv):
    q, call = qv
    await handed_over(q, call)
    assert hook(q, "PreToolUse", "Bash", command="npm test") is None
    assert q.work.activity == "running a command (npm test)" and "running a command" in q.work.status()
    hook(q, "PostToolUse", "Bash", command="npm test")
    assert q.work.activity == "thinking it through"
    hook(q, "PreToolUse", "Read", file_path="/x/y/listener.py")
    assert q.work.activity == "reading listener.py"
    hook(q, "PreToolUse", "mcp__plugin_livecall_livecall__reply", text="Two fail.")   # its own reply: not work
    assert q.work.activity == "reading listener.py"


async def test_with_hooks_the_turn_ending_ends_the_job_not_the_reply(qv):
    q, call = qv
    await handed_over(q, call)
    hook(q, "PreToolUse", "Bash", command="npm test")
    said = len(call.said)
    q.answer_done()                                                       # Claude replied on the call...
    assert q.work.busy                                                    # ...and may say or do more
    hook(q, "Stop")
    await settle(0.3)
    assert not q.work.busy and {"type": "work", "state": "done"}.items() <= call.sent[-1].items()
    assert len(call.said) == said                                         # nothing more said about it


async def test_a_job_left_running_in_the_background_says_the_music_stops(qv):
    q, call = qv                                                          # (chat_work _say_bg_wait)
    await handed_over(q, call)
    await q.hooked({"hook_event_name": "PreToolUse", "tool_name": "Bash",
                    "tool_input": {"command": "./build_android.sh", "run_in_background": True}})
    q.answer_done()                                                       # "I've started it, it'll take a while"
    hook(q, "Stop")
    await settle(0.3)
    assert not q.work.busy and call.said[-1] == ("status", q.BG_WAIT_LINE)
    await say(q, "Can you check the tests")                               # the next job: no line at its end
    await settle()
    hook(q, "PreToolUse", "Bash", command="npm test")
    q.answer_done()
    said = len(call.said)
    hook(q, "Stop")
    await settle(0.3)
    assert len(call.said) == said


async def test_a_turn_that_ends_without_a_reply_says_its_on_the_screen(qv):
    q, call = qv
    lines = []
    await handed_over(q, call, lines)
    hook(q, "PreToolUse", "Edit", file_path="/x/main.py")
    hook(q, "Stop")
    await settle(0.5)
    assert not q.work.busy and "on the screen" in lines[-1]
    assert call.said[-1] == ("haiku", "Still working on it.")            # (the fake's line, spoken)


async def test_call_pressed_while_the_chat_is_working_joins_that_job(qv):
    q, call = qv                                              # (chat_work.py: w_busy at call start)
    prompts, lines = [], []
    stream, line = q.brain.stream, q.brain.line

    def spy_stream(system, messages, tools):
        prompts.append(str(messages[-1]["content"]))
        return stream(system, messages, tools)

    async def spy_line(system, prompt):
        lines.append(prompt)
        return await line(system, prompt)
    q.brain.stream, q.brain.line = spy_stream, spy_line
    q.joined_busy("Run the build and tell me if it passes")
    assert q.work.busy and q.work.request == "Run the build and tell me if it passes"
    assert {"type": "work", "state": "start", "request": q.work.request} in call.sent   # the page's hold music
    await q.hello()
    assert "still working on what they asked before the call" in prompts[0] and "Run the build" in prompts[0]
    hook(q, "PreToolUse", "Bash", command="make")             # its next step: still this job, not a new one
    assert not q.work.foreign
    q.on_hook({"hook_event_name": "Stop", "last_assistant_message": "The build passed: 214 tests, no errors."})
    await settle(0.5)
    assert not q.work.busy and "214 tests" in lines[-1]       # its answer is told on the call
    assert any(m.get("type") == "work" and m.get("state") == "done" for m in call.sent)   # (the music stops)
    assert call.said[-1][0] == "haiku"                                    # ...and the line is spoken


async def test_a_call_with_nothing_running_says_the_plain_hello(qv):
    q, call = qv
    prompts = []
    stream = q.brain.stream

    def spy_stream(system, messages, tools):
        prompts.append(str(messages[-1]["content"]))
        return stream(system, messages, tools)
    q.brain.stream = spy_stream
    await q.hello()
    assert "still working" not in prompts[0] and not q.work.busy


async def test_an_approval_prompt_is_said_once(qv):
    q, call = qv
    lines = []
    await handed_over(q, call, lines)
    hook(q, "PreToolUse", "Bash", command="rm -rf build")
    hook(q, "PermissionRequest", "Bash", command="rm -rf build")
    await settle(0.4)
    assert q.work.waiting and "their OK" in lines[-1] and "Bash rm -rf build" in lines[-1]
    assert "waiting for their OK" in q.work.status()
    assert call.said[-1][0] == "status"
    hook(q, "PostToolUse", "Bash", command="rm -rf build")                # they OK'd it: it ran
    assert not q.work.waiting


async def test_stop_blocks_claudes_next_step_until_its_turn_ends(qv):
    q, call = qv
    await handed_over(q, call)
    hook(q, "PreToolUse", "Bash", command="sleep 4")
    q.haiku_last = "Want me to stop it?"
    assert await q._run_tool("stop_work", {}, {"muted": False}, {}) == "Stopped."
    await asyncio.sleep(0.01)
    assert len(call.pushes) == 2 and call.pushes[-1][1]["kind"] == "stop"  # Claude is told...
    assert "STOP" in hook(q, "PreToolUse", "Bash", command="sleep 4")     # ...and its next step is blocked
    assert not q.answer_allowed()                                         # and its leftovers aren't spoken
    await say(q, "Can you look at the docs instead")                      # a new question before that turn ended
    await settle()
    assert len(call.pushes) == 2 and q.nxt is not None                    # ...waits for it
    hook(q, "Stop")
    await settle(0.2)
    assert len(call.pushes) == 3 and call.pushes[-1][1]["kind"] == "job" and q.work.busy
    assert hook(q, "PreToolUse", "Read", file_path="/x/docs.md") is None  # the new job runs freely
    assert q.answer_allowed()


async def test_the_stop_button_stops_at_once(qv):
    q, call = qv
    await handed_over(q, call)
    hook(q, "PreToolUse", "Bash", command="sleep 4")
    q.hush()
    await settle(0.2)
    assert not q.work.busy and q.work.stopping and q.ears.stopped_at == q.ears.turn
    assert "STOP" in hook(q, "PreToolUse", "Bash", command="sleep 4")
    assert "pressed Stop" in str(q.history.m[-2]) and q.history.m[-1]["role"] == "assistant"   # the quick voice
    # knows, without having said anything
    check_history(q.history.m + [{"role": "user", "content": [{"type": "text", "text": "x"}]}])


async def test_claudes_question_on_the_screen_is_said_once(qv):
    q, call = qv
    lines = []
    await handed_over(q, call, lines)
    n = len(lines)
    hook(q, "PreToolUse", "AskUserQuestion")
    hook(q, "PermissionRequest", "AskUserQuestion")                       # Claude Code sends both for one question
    await settle(0.4)
    assert len(lines) == n + 1 and "an answer from them" in lines[-1]
    hook(q, "PostToolUse", "AskUserQuestion")                             # answered on the screen
    assert not q.work.waiting


async def test_the_ok_on_a_command_is_noticed_when_the_command_starts(qv, monkeypatch):
    q, call = qv
    running = {}
    monkeypatch.setattr(quickvoice, "claude_shells", lambda: dict(running))
    monkeypatch.setattr(quickvoice, "OK_LOOK_S", 0.05)
    await handed_over(q, call)
    running[111] = 111                                                    # (a background command from before)
    hook(q, "PreToolUse", "Bash", command="pytest -q")
    hook(q, "PermissionRequest", "Bash", command="pytest -q")            # the prompt is up
    await settle(0.3)
    assert q.work.waiting and "waiting for their OK" in q.work.status()
    running[222] = 222                                                    # they OK'd it: the command starts
    await settle(0.3)
    assert not q.work.waiting and "waiting for their OK" not in q.work.status()
    assert "running pytest" in q.work.status() or "pytest" in q.work.status()   # ...and it says what's running
    hook(q, "PostToolUse", "Bash", command="pytest -q")
    assert q.ok_task.done()


async def test_a_stop_ends_the_command_claude_is_running(qv, monkeypatch):
    q, call = qv
    running, ended = {111: 111}, []                                       # 111: a background task from before
    monkeypatch.setattr(quickvoice, "claude_shells", lambda: dict(running))
    monkeypatch.setattr(quickvoice, "OK_LOOK_S", 0.05)
    monkeypatch.setattr(quickvoice.os, "killpg", lambda group, sig: (ended.append(group), running.pop(group, None)))
    await handed_over(q, call)
    assert await q.hooked({"hook_event_name": "PreToolUse", "tool_name": "Bash",
                           "tool_input": {"command": "pytest -q"}}) is None
    running[222] = 222                                                    # the step's command is running
    q.hush()                                                              # Stop
    await settle(0.3)
    assert ended == [222] and 111 in running                              # ended at once; the background task is not
    assert q.work.stopping                                                # (its next step stays blocked)
    hook(q, "Stop")
    await settle(0.2)
    running[333] = 333                                                    # a later command, typed in the terminal
    await settle(0.2)
    assert ended == [222]                                                 # ...is none of the stop's business


async def test_a_stop_while_the_ok_prompt_is_up_ends_the_command_if_it_is_then_started(qv, monkeypatch):
    q, call = qv
    running, ended = {}, []
    monkeypatch.setattr(quickvoice, "claude_shells", lambda: dict(running))
    monkeypatch.setattr(quickvoice, "OK_LOOK_S", 0.05)
    monkeypatch.setattr(quickvoice.os, "killpg", lambda group, sig: (ended.append(group), running.pop(group, None)))
    await handed_over(q, call)
    await q.hooked({"hook_event_name": "PreToolUse", "tool_name": "Bash", "tool_input": {"command": "make all"}})
    await q.hooked({"hook_event_name": "PermissionRequest", "tool_name": "Bash", "tool_input": {"command": "make all"}})
    q.hush()                                                              # Stop, with the prompt still up
    await settle(0.2)
    assert ended == []
    running[222] = 222                                                    # they click yes anyway: it starts...
    await settle(0.3)
    assert ended == [222]                                                 # ...and is ended


async def test_esc_in_claude_code_ends_the_job_and_the_talk(qv):
    q, call = qv
    await handed_over(q, call)
    hook(q, "PreToolUse", "Bash", command="sleep 40")
    hook(q, "Interrupt", source="user", reason="stop", via="terminal")    # Esc: no end-of-turn hook follows
    await settle(0.2)
    assert not q.work.busy and not q.work.stopping                        # the job is over, and nothing is blocked
    assert q.ears.stopped_at == q.ears.turn                               # the call went quiet
    assert not q.answer_allowed()                                         # nothing more of it is said
    assert "pressed Stop" in str(q.history.m[-2])                         # the quick voice knows, without saying so
    n = len(call.pushes)
    await say(q, "Can you look at the docs instead")                      # and their next question is a new job
    await settle()
    assert len(call.pushes) == n + 1 and call.pushes[-1][1]["kind"] == "job"


async def test_a_turn_the_call_didnt_start(qv):
    q, call = qv
    q.work.hooked = True
    hook(q, "PreToolUse", "Bash", command="ls")                           # typed in the chat, not said on the call
    assert q.work.busy and q.work.foreign
    await say(q, "also look at the docs")                                 # more from them goes to it as a note
    await settle()
    assert call.pushes[-1][1]["kind"] == "addition"
    hook(q, "Stop")
    await settle(0.3)
    assert not q.work.busy and not any(who == "haiku" and "Still working" in c for who, c in call.said)


async def test_what_the_call_said_is_kept_for_the_next_typed_message(qv):
    # (chat.html callSince) the call since the last hand-off, the user's name on their lines; not the progress lines,
    # not Claude Code's own answer; once taken it isn't given again
    q, call = qv
    await say(q, "Nice day today")
    await settle()
    assert q.untold() == ["Sam: Nice day today", "Claude: Sure, sounds good."]
    assert q.untold() == []
    await say(q, "We were talking about lunch")
    await settle()
    await say(q, "Can you check the tests")                               # a hand-off: the job carries what came before
    await settle()
    assert call.pushes and q.untold() == []
    await q._say_line("Still running the tests.")                         # a progress line: not carried
    await q.told("Two tests fail.")                                       # Claude Code's own answer: it has it
    q.answer_done()
    await say(q, "Okay thanks")
    await settle()
    assert q.untold() == ["Sam: Okay thanks", "Claude: Sure, sounds good."]
