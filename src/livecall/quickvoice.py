"""The quick voice: Haiku answers the user at once on the call (small talk, quick answers) and hands real work over to
the Claude Code chat through the channel. A second Haiku writes the short lines said while the work runs. Runs on the
user's own API key (Anthropic, or any Anthropic-compatible endpoint such as OpenRouter), never on a Claude login.

Ported from the original call engine (core.py reply / _status_loop / _ack_additions, chat_work.py ChatCall). The rules
kept: talking never stops the work; more words for it go as one note; it's only stopped after "stop it?" + yes; the
answer cuts off a quick-voice line that is playing, and a quick-voice line never starts over the answer.

What changes with the Messages API instead of a Claude Code session: this file keeps the conversation itself, so what
the user heard of Claude's answer goes straight into it as the quick voice's own words (no "say it back" step), and
after a hand-off nothing more is generated (no cut-off needed). Thinking stays on (low effort): with it off, Haiku 5.5
said why it was handing over ("This needs the project files, so I'll pass it over") before 30 of 30 hand-offs, even when
told not to; on, 0 of 40, for ~0.85 s to the first word instead of ~0.52 s (OpenRouter probe, 9 Dec,
~/Git/_drafts/qv_probe2.py). So no automatic hand-off on thinking either (it thinks for small talk too).

What Claude Code is doing comes from its hooks (hook.py -> on_hook): each tool it uses (the progress lines say so), an
approval prompt going up (said once), its turn ending (the job is done), and a stop blocks its next step. Without the
hooks (the server run bare, not as the plugin): the work counts as done when Claude's `reply` arrives (or after
WORK_TIMEOUT_S), progress lines only know "thinking it through", and a stop goes to Claude as a message."""
import asyncio
import copy
import json
import os
import re
import signal
import subprocess
import time

from .hearing import just_ack
from .voice import Chunker

MODEL = "claude-haiku-5-5"
OPENROUTER_MODEL = "anthropic/claude-haiku-5.5"
GAP_S = 4.0            # words starting this soon after their last words of a handed-over question carry it on...
JOIN_S = 1.0           # ...unless a reply to it was already audible for this long
ADD_WAIT_S = 1.2       # quiet after the user's last words before what's held goes to Claude
HOLD_CAP_S = 20.0      # (never strand it)
STATUS_FIRST_S, STATUS_EVERY_S = 10, 12
WORK_TIMEOUT_S = 600   # no end of turn (or, without hooks, no reply) this long: the work is taken as finished
RECORD_LINES, RECORD_LINE_CHARS, RECORD_CHARS = 8, 200, 1200
OK_LOOK_S = 1.0        # while an approval prompt for a command is up: how often to look whether the command has started
# what the hook tells Claude when the user has stopped the work (tested in step 1: it ends its turn, no reply)
STOP_REASON = ("The user said STOP on the voice call. Stop this task now: no more tool calls, do not reply, just end "
               "your turn.")


def tool_detail(args):
    """The main thing a tool call is about: the words searched, the file, the command."""
    args = args if isinstance(args, dict) else {}
    return str(args.get("query") or args.get("url") or args.get("file_path") or args.get("notebook_path")
               or args.get("command") or args.get("pattern") or "").strip()[:80]


def activity_of(name, args):
    """What the work is doing right now, in plain words, from Claude's real tool call (chat_work.activity_of)."""
    v = tool_detail(args)
    if name == "WebSearch":
        return f"searching the web for “{v}”" if v else "searching the web"
    if name == "WebFetch":
        m = re.search(r"https?://([^/\s]+)", v)
        return f"reading {m.group(1) if m else 'a web page'}"
    if name in ("Read", "NotebookRead"):
        return f"reading {os.path.basename(v) or 'a file'}"
    if name in ("Edit", "Write", "MultiEdit", "NotebookEdit"):
        return f"editing {os.path.basename(v) or 'a file'}"
    if name in ("Grep", "Glob"):
        return "searching the code"
    if name == "Bash":
        return f"running a command ({v})" if v else "running a command"
    if name in ("Task", "Agent"):
        return "handing part of it to a helper"
    return f"using {name}"


STOP_ASKED = re.compile(r"\b(stop|cancel|halt|end|drop|kill|abort|scrap)\w*\b[^.!?]*\?", re.I)
SAY_RE = re.compile(r'"say"\s*:\s*"((?:[^"\\]|\\.)*)"')


def talker_system(name="the user"):
    """Haiku #1's instructions (chat_work.talker_system, for a Claude Code chat; with the user's name)."""
    n = name
    return (f"You are Claude, talking with {n} on a live voice call while they work in Claude Code. Today is "
            f"{time.strftime('%A %d %B %Y')}. Everything you write is spoken aloud by a text-to-speech voice, and they "
            "hear silence until your first word arrives, so don't think silently before speaking. Talk like a person on "
            "the phone: usually one or two short, casual sentences in first person. Don't call them by name at the start "
            "or end of what you say. No markdown, lists, code, emoji or links.\n\n"
            "Handle easy things yourself: chat, greetings, small talk, quick answers you're sure of. Some things need "
            "real thinking, careful reasoning, maths beyond the trivial, planning, advice, up-to-date information or a "
            "web search, their projects, files or code, or real work — for those you have the hand_over tool: it's "
            "worked on properly in the background in their Claude Code chat, with the project's files and tools. If "
            "you'd need to think about an answer at all, hand it over instead of thinking it through yourself. "
            "Questions about technology, advice, explanations, their project, or anything on the screen you haven't been "
            "told about, always go over. To them you are one assistant: never mention a model, a colleague, a tool or a "
            "hand-off. For anything like that, call hand_over straight away with two things: `say` — one short line "
            "(under 15 words) you say right now: your honest first reaction to what they said, the way a friend would "
            "react in the first second on the phone, and that you need a moment, so they know to wait — not a summary of "
            "what they asked. Vary the shape as well as the words every time — no stock phrases like 'good question', "
            "'let me check that for you', 'let me think it through' or 'on it' — and `request` — a clear, complete "
            "description of what they want. Write nothing else before or after it, and don't answer it yourself. The "
            "answer is spoken to them as your own words, and you'll see it in the conversation: treat it as something "
            "you said.\n\n"
            "While something is being worked on, keep chatting normally — talking never stops it. If they ask about the "
            "work — what it's doing, how far along it is, whether it's done — call check_work and tell them what it "
            "shows; don't guess, and don't bring the work up yourself when they're just chatting. If they add to it or "
            "change it, call hand_over again: that goes to the work as a note and doesn't stop it. Only if they clearly "
            "want it stopped, first ask whether to stop it, in your own words, and call stop_work only after they say "
            "yes. Never stop it on your own.\n\n"
            "Background notes in brackets, marked as not from the user, tell you what they heard you say while the work "
            "ran, or the answer it brought back. Those are your own words and the work behind them was done properly: "
            "never say you didn't do it, don't doubt or re-check it, and never mention the note. If they answer "
            "something it asked them, or say yes or go to something it offered, hand that over: the work is waiting for "
            "their answer. A simple question about what it said, answer yourself from it.")


def words_note(name, words):
    """The user's own words (Settings -> Words to listen for), for Haiku #1: so a misheard one is understood. (core.py's
    one-name note, for any list of words instead of the one name.)"""
    if not words:
        return ""
    return (f"\n\n{name} often says these names and words: {', '.join(words)}. Their words reach you through "
            "speech-to-text, which often mishears a name like these as a similar-sounding word. When a word doesn't "
            "make sense where it is and sounds like one of these, they said that one, so understand it that way. When "
            "it makes sense as written, take it as written.")


def status_system(name="the user"):
    return (f"You are the voice assistant on a live call with {name}, in the middle of working on something they asked. "
            "Write one short spoken progress update, in first person, under 12 words, saying only what 'What you're "
            "doing right now' says (for example running the tests, or searching the web for the words it gives). What "
            "they asked is only the topic, NOT what you're doing: never say you're checking, looking up or searching for "
            "anything that isn't in 'What you're doing right now'. If that is general (thinking it through), stay "
            "general: still working on it. Vary the wording, never the facts, and never repeat an earlier update. Never "
            "mention anyone else, and never use their name. No questions, no markdown, no quotes, no file paths.")


def _tool(name, desc, props, required):
    return {"name": name, "description": desc, "eager_input_streaming": True,
            "input_schema": {"type": "object", "properties": {k: {"type": "string"} for k in props},
                             "required": required}}


TOOLS = [
    _tool("hand_over", "Have something worked on properly in the user's Claude Code chat, with the project's files and "
          "tools: real thinking, careful reasoning, planning, advice, up-to-date facts, a web search, their project or "
          "real work. `say`: one short line said right now: your honest first reaction and that you need a moment, not "
          "a summary; worded differently every time, no stock phrases. `request`: a clear, complete description of what "
          "they want. The answer is spoken to them as your own words. If something is already being worked on, this goes "
          "to it as a note (it doesn't stop it).", ["say", "request"], ["say", "request"]),
    _tool("check_work", "See how the work in the background is going: what it's doing right now, how long it has been "
          "going, and what the user has already heard from it. Use it when they ask how the work is going, what it's "
          "doing or whether it's done. `say`: a few words said right now while you look (under 8 words, worded "
          "differently every time). Then tell them in a sentence or two what it shows.", ["say"], ["say"]),
    _tool("stop_work", "Stop what's being worked on in the background. ONLY when the user clearly wants it stopped AND "
          "said yes when you asked whether to stop it — never on your own, and never just because they're talking. Then "
          "say one short line that it's stopped and carry on.", [], []),
]
HELLO = "(The user just pressed Call. Say a quick, casual hello in a few words, without their name.)"
# Call pressed while the chat was already working (chat_work.py, 14 Dec)
BUSY_HELLO = ("(The user just pressed Call while you are still working on what they asked before the call{asked}. Say "
              "a quick, casual hello in a few words and that you're still on it, without their name.)")


# -- the model ------------------------------------------------------------------------------------------------------
class Brain:
    """The Messages API on the user's key. Streams one reply as simple events:
    ("text", delta) ("tool_start", index, name) ("tool_json", index, partial) ("tool_stop", index) ("done", blocks)."""

    def __init__(self, api_key, base_url=None, model=None):
        import anthropic
        openrouter = bool(base_url and "openrouter.ai" in base_url)
        kw = {"auth_token": api_key, "api_key": None} if openrouter else {"api_key": api_key}
        self.client = anthropic.AsyncAnthropic(base_url=base_url, **kw) if base_url else anthropic.AsyncAnthropic(**kw)
        self.model = model or (OPENROUTER_MODEL if openrouter else MODEL)

    async def stream(self, system, messages, tools):
        # Prompt caching: the instructions, tools and the conversation so far are reused from the last reply (a
        # breakpoint on the instructions and on the newest block). Speed A/B 9 Dec (80 v 80, OpenRouter): same median,
        # slowest 10% of hand-off lines 1.21 -> 1.05 s; and ~90% of each request's input is billed at the cache rate.
        messages = copy.deepcopy(messages)
        messages[-1]["content"][-1]["cache_control"] = {"type": "ephemeral"}
        system = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
        async with self.client.messages.stream(model=self.model, max_tokens=2048, system=system, tools=tools,
                                               messages=messages, output_config={"effort": "low"}) as s:
            async for ev in s:
                if ev.type == "content_block_start" and ev.content_block.type == "tool_use":
                    yield ("tool_start", ev.index, ev.content_block.name)
                elif ev.type == "content_block_delta" and ev.delta.type == "text_delta":
                    yield ("text", ev.delta.text)
                elif ev.type == "content_block_delta" and ev.delta.type == "input_json_delta":
                    yield ("tool_json", ev.index, ev.delta.partial_json)
                elif ev.type == "content_block_stop":
                    yield ("tool_stop", ev.index)
            m = await s.get_final_message()
        blocks = []
        for b in m.content:
            if b.type == "thinking":                    # kept as they came (the API needs them back with tool use)
                blocks.append({"type": "thinking", "thinking": b.thinking, "signature": b.signature})
            elif b.type == "redacted_thinking":
                blocks.append({"type": "redacted_thinking", "data": b.data})
            elif b.type == "text" and b.text:
                blocks.append({"type": "text", "text": b.text})
            elif b.type == "tool_use":
                blocks.append({"type": "tool_use", "id": b.id, "name": b.name,
                               "input": b.input if isinstance(b.input, dict) else {}})
        yield ("done", blocks)

    async def line(self, system, prompt):
        """One short line (Haiku #2), no conversation of its own."""
        m = await self.client.messages.create(model=self.model, max_tokens=120, system=system,
                                              messages=[{"role": "user", "content": prompt}],
                                              thinking={"type": "disabled"})
        return " ".join("".join(b.text for b in m.content if b.type == "text").split())


def check_history(messages):
    """Raises if the conversation would be refused by the API: roles alternate starting with the user and ending with
    the user, and every tool_use is answered by a tool_result at the start of the next message."""
    assert messages and messages[0]["role"] == "user" and messages[-1]["role"] == "user", "must start and end with user"
    for a, b in zip(messages, messages[1:]):
        assert a["role"] != b["role"], "two messages in a row from " + a["role"]
    for i, m in enumerate(messages):
        assert m["content"], "empty message"
        ids = [b["id"] for b in m["content"] if m["role"] == "assistant" and b["type"] == "tool_use"]
        if ids:
            nxt = messages[i + 1]["content"]
            got = [b.get("tool_use_id") for b in nxt[:len(ids)] if b["type"] == "tool_result"]
            assert sorted(got) == sorted(ids), f"tool_use {ids} not answered first by {got}"


class FakeBrain:
    """For tests, offline: "check"/"test"/"look"/"fix" in the user's words -> a hand-off; "how's it going" while work
    runs -> check_work; otherwise a short spoken line."""

    delay = 0.3

    async def stream(self, system, messages, tools):
        check_history(messages)
        await asyncio.sleep(self.delay)
        last = messages[-1]["content"]
        text = last if isinstance(last, str) else " ".join(b.get("text", "") for b in last if b.get("type") == "text")
        said = text.rsplit("\n", 1)[-1].lower()
        if isinstance(last, list) and any(b.get("type") == "tool_result" for b in last) and not text.strip():
            yield ("text", "It's still on it, nearly there.")
            yield ("done", [{"type": "text", "text": "It's still on it, nearly there."}])
            return
        if re.search(r"\b(how's it going|how is it going)\b", said) and "work" in said:
            args = {"say": "Let me peek."}
            yield ("tool_start", 0, "check_work")
            yield ("tool_json", 0, json.dumps(args))
            yield ("tool_stop", 0)
            yield ("done", [{"type": "tool_use", "id": f"t{time.time_ns()}", "name": "check_work", "input": args}])
            return
        if re.search(r"\b(check|test|tests|look|fix)\b", said):
            args = {"say": "Ooh, one sec.", "request": text}
            js = json.dumps(args)
            yield ("tool_start", 0, "hand_over")
            for i in range(0, len(js), 8):
                yield ("tool_json", 0, js[i:i + 8])
                await asyncio.sleep(0.01)
            yield ("tool_stop", 0)
            yield ("done", [{"type": "tool_use", "id": f"t{time.time_ns()}", "name": "hand_over", "input": args}])
            return
        reply = "Hey there, good to hear you." if "hello" in said or "press" in said else "Sure, sounds good."
        for w in reply.split(" "):
            yield ("text", w + " ")
            await asyncio.sleep(0.02)
        yield ("done", [{"type": "text", "text": reply}])

    async def line(self, system, prompt):
        await asyncio.sleep(0.1)
        if "To carry on you need" in prompt:
            return "I need you on the screen for that."
        return "Still working on it."


def make_brain(settings):
    """settings: {"api_key", "base_url", "model"} (the Settings file, env overrides). None: no key, no quick voice."""
    if os.environ.get("LIVECALL_BRAIN") == "fake":
        return FakeBrain()
    key = os.environ.get("LIVECALL_API_KEY") or settings.get("api_key")
    if not key:
        return None
    return Brain(key, os.environ.get("LIVECALL_BASE_URL") or settings.get("base_url"),
                 os.environ.get("LIVECALL_MODEL") or settings.get("model"))


# -- the conversation, kept here ------------------------------------------------------------------------------------
class History:
    """Haiku #1's messages. Kept valid: user and assistant alternate (a user turn after a user turn is merged into it,
    tool results first), every tool_use is answered by its tool_result straight away."""

    def __init__(self):
        self.m = []

    def user(self, *blocks):
        blocks = [{"type": "text", "text": b} if isinstance(b, str) else b for b in blocks]
        if self.m and self.m[-1]["role"] == "user":
            self.m[-1]["content"] += blocks
        else:
            self.m.append({"role": "user", "content": blocks})

    def assistant(self, blocks):
        blocks = [{"type": "text", "text": b} if isinstance(b, str) else b for b in blocks]
        blocks = [b for b in blocks if b.get("type") != "text" or b["text"].strip()]
        if not any(b["type"] in ("text", "tool_use") for b in blocks):
            return
        if not self.m or self.m[-1]["role"] == "assistant":   # (never two in a row: a note keeps them apart)
            self.user("(Not from the user — background: nothing was said here.)")
        self.m.append({"role": "assistant", "content": blocks})

    def own(self, note, words):
        """Words the user heard from the call that the quick voice didn't write itself (Claude's answer, a progress
        line): into the conversation as its own, after a note saying where they came from."""
        self.user(note)
        self.assistant([words])

    def snapshot(self):
        return len(self.m), copy.deepcopy(self.m[-1]) if self.m else None

    def restore(self, snap):
        n, last = snap
        del self.m[n:]
        if n:
            self.m[-1] = last


def claude_shells():
    """The commands Claude Code is running right now: {pid: process group} of the shells its Bash tool has started
    (its own children, each begun by loading its shell snapshot). Empty when that can't be seen."""
    try:
        out = subprocess.run(["ps", "-axo", "pid=,ppid=,pgid=,command="], capture_output=True, text=True,
                             timeout=5).stdout
    except Exception:  # noqa: BLE001
        return {}
    me, found = str(os.getppid()), {}                   # (this server is started by Claude Code)
    for line in out.splitlines():
        f = line.split(None, 3)
        if len(f) == 4 and f[1] == me and "shell-snapshots" in f[3]:
            found[int(f[0])] = int(f[2])
    return found


# -- the work: the Claude Code chat behind the channel -----------------------------------------------------------------
class Work:
    """What the Claude Code chat is doing for the call: busy from a hand-off until its turn ends. Claude Code's hooks
    (hook.py -> QuickVoice.on_hook) say what it's doing, when it needs an OK on screen and when the turn ends;
    without them (hooked False) a job ends with Claude's reply, or a timeout."""

    def __init__(self):
        self.busy, self.cancelled = False, False
        self.hooked = False             # the hooks are reporting (seen at least one event)
        self.stop_until = 0.0           # the user stopped it and its turn hasn't ended: its next steps are blocked
        self.replied = False            # Claude has answered on the call for this job
        self.foreign = False            # a turn the call didn't start (typed in the chat, a background task)
        self.t0, self.request, self.activity = 0.0, "", ""
        self.gen = 0                    # one per job: a status loop for an older job stops
        self.heard = ""                 # what the user heard Claude say for this job
        self.last_status = ""
        self.waiting = False            # it needs the user's OK on screen (step 4)
        self.joined = False             # already running when Call was pressed (QuickVoice.joined_busy)
        self.bg_new = False             # this job started a background task (chat_work w_bg_new: _turn_ended)

    @property
    def stopping(self):
        return time.time() < self.stop_until

    def start(self, request, foreign=False):
        self.busy, self.cancelled = True, False
        self.replied, self.foreign, self.stop_until = False, foreign, 0.0
        self.t0, self.request, self.activity = time.time(), request, "thinking it through"
        self.heard, self.last_status, self.waiting, self.bg_new = "", "", False, False
        self.joined = False             # already running when Call was pressed (QuickVoice.joined_busy)
        self.gen += 1

    def done(self):
        self.busy, self.waiting = False, False
        self.gen += 1

    def status(self):
        if not self.busy:
            return "Nothing is being worked on right now."
        parts = [f"What they asked for: \"{self.request}\"", f"Going for {int(time.time() - self.t0)} seconds",
                 f"Doing right now: {self.activity or 'thinking it through'}"]
        if self.waiting:
            parts.append("It's waiting for their OK, or an answer, on the screen")
        if self.heard.strip():
            parts.append(f"What they have already heard you say about it: \"{self.heard.strip()[-300:]}\"")
        if self.last_status:
            parts.append(f"The last progress line they heard: \"{self.last_status}\"")
        return ". ".join(parts) + "."


class QuickVoice:
    """One call's quick voice. `call` gives: ears (the Listener), send(obj), speak(tid, queue, who) (a phrase queue,
    None ends), push(text, **meta) (to the Claude Code chat), log(kind, **kw)."""

    def __init__(self, call, brain, name="the user", notes=""):
        self.call, self.brain, self.name = call, brain, name
        self.system = talker_system(name) + notes    # notes: the chat so far, the user's own words (main.py)
        self.history = History()
        self.lock = asyncio.Lock()           # one reply at a time; background notes wait for it
        self.work = Work()
        self.transcript = []                 # "User: …" / "Claude: …", for Haiku #2 and what Claude is told
        self.sent_upto = 0                   # transcript lines Claude has already been told
        # what to carry into the next message typed in Claude Code (chat.html callSince): the call since the last
        # hand-off, without the progress lines and Claude's own answers
        self.carry_from, self.not_carried = 0, set()
        self.timing = {}                     # turn -> {"who", "holding", ...}
        self.oq = None                       # the handed-over question the user may still be adding to
        self.q_words = ""                    # their words of it
        self.outbox = None                   # held for Claude until they've finished: {"kind", "words", "said", "t"}
        self.out_task = None
        self.lead_text = None                # their last words got no answer (they carried on): joined to the next
        self.haiku_last = ""
        self.reply_turn = None               # the reply being written now: {"tid", "handed", "muted", "task", ...}
        self.status_task = None
        self.ok_task = None                    # looking for the OK on an approval prompt (_ok_watch)
        self.step_before = None                # the commands already running when Claude's current command began
        self.nxt, self.nxt_task = None, None   # a new question waiting for a stopped turn to end (chat_work w_next)
        self.hello_text = HELLO
        self.closed = False

    def joined_busy(self, asked):
        """Call pressed while the chat was already working (chat_work.py, 14 Dec): that job is treated as the call's
        own running job — the hello says it's still on it, progress lines come, the page plays the hold music, and
        its answer is told when its turn ends."""
        w = self.work
        w.start(asked or "something they asked before the call")
        w.joined = True
        self.hello_text = BUSY_HELLO.format(asked=f': "{asked}"' if asked else "")
        self.log("call joined busy work", request=asked)
        self.call.send({"type": "work", "state": "start", "request": w.request})   # the page's hold music
        self.status_task = asyncio.ensure_future(self._status_loop(w.gen))

    def log(self, kind, **kw):
        self.call.log(kind, **kw)

    def untold(self):
        """The call's lines Claude Code hasn't had: what the user said and the quick voice said since the last hand-off
        (chat.html callSince), labelled with the user's name. From now on they count as told."""
        who = self.name if self.name != "the user" else "User"
        lines = [f"{who}: {x[6:]}" if x.startswith("User: ") else x
                 for i, x in enumerate(self.transcript) if i >= self.carry_from and i not in self.not_carried]
        self.carry_from = len(self.transcript)
        return lines

    def close(self):
        """The call ended: nothing more is said, sent or asked of the model for it."""
        self.closed = True
        for task in (self.status_task, self.out_task, self.nxt_task, self.reply_turn and self.reply_turn["task"]):
            if task is not None and not task.done():
                task.cancel()
        self.outbox = self.nxt = None
        self.work.done()

    @property
    def ears(self):
        return self.call.ears

    # -- seams for the Listener --------------------------------------------------------------------------------------
    def busy(self):
        r = self.reply_turn
        return (r is not None and not r["task"].done()) or (self.ears is not None and self.ears.speaking is not None)

    def holding_line(self, tid):
        t = self.timing.get(tid) or {}
        return bool(t.get("holding")) or t.get("who") == "status"

    def continues(self, start):
        """Words starting at `start` carry on the question being handed over: it hasn't been answered, they began within
        GAP_S of their last words of it, and before any reply to it was heard (or within JOIN_S of it)."""
        q = self.oq
        if q is None or not (self.outbox or self.work.busy):
            return False
        heard = q["t"].get("played")
        return start - q["end"] < GAP_S and (heard is None or start < heard + JOIN_S)

    def on_barge(self):
        """The user talked over the call. A reply being written stops, unless it is handing their words over (then it
        finishes quietly and the words wait for them to finish, as they do anyway)."""
        r = self.reply_turn
        if r is None or r["task"].done() or r.get("barged"):
            return
        r["barged"] = True
        r["barge_from"] = self.ears.t_start if self.ears else time.time()
        if not r["streaming"]:
            return                                         # (written already: the page drops what's left to play)
        if r["handed"]:
            r["muted"] = True
            r["q"].put_nowait(None)
        else:
            r["stopped"] = True
            r["task"].cancel()

    # -- the user's words --------------------------------------------------------------------------------------------
    async def heard(self, tid, text, t):
        """Their finished words (in order; the Listener waits for this before reading their next words)."""
        if self.continues(t["start"]):
            if just_ack(text) and not self.lead_text:     # "okay" to the "one sec" line: not more of the question
                self.ears.dropped("just agreeing")
                return
            if t.get("name_check") is not None:           # the question is with Claude anyway: wait for the name
                own = t.get("own", text)                  # check here (core.py)
                got = await self._name_checked(t)
                if got and got[1] != own:
                    self.log("name check", turn=tid, was=own, now=got[1], whisper=got[0], late=False, path="join")
                    self.call.send({"type": "note", "text": f"(name check: {own} → {got[1]})"})
                    text = t["text"] = text[:len(text) - len(own)] + got[1]
            self._join(tid, text, t)
            return
        if self.lead_text:
            text, self.lead_text = f"{self.lead_text} {text}".strip(), None
        self.oq = None                                     # they've moved on from the handed-over question
        if self.outbox and self.out_task and not self.out_task.done():
            self.out_task.cancel()
            self._send_outbox()
        t["text"] = text
        self.call.send({"type": "you", "turn": tid, "text": text})
        self.transcript.append(f"User: {text}")
        t["tline"] = len(self.transcript) - 1
        await self.reply(tid, text, t)

    def _join(self, tid, text, t):
        """More of the question already handed over: it joins it (one answer for all of it), with one short line
        saying it was heard."""
        self.call.send({"type": "you", "turn": tid, "text": text})
        self.transcript.append(f"User: {text}")
        self.q_words = f"{self.q_words} {text}".strip()
        self.oq = {"turn": tid, "end": t.get("last_speech") or time.time(), "t": self.oq["t"]}
        self.log("joined the question", turn=tid, text=text)
        # not pushed yet: it joins what's held; the job already finished: the whole question again; else a note
        self._hold(text if (self.outbox or self.work.busy) else self.q_words, t)
        asyncio.ensure_future(self._ack_addition(text))

    # -- the name check (core.py name_watch / _fix_record) --------------------------------------------------------------
    @staticmethod
    async def _name_checked(t):
        """(what Whisper heard, their sentence with the list's words put in), once; None if there's no check."""
        check = t.pop("name_check", None)
        if check is None:
            return None
        try:
            got = await asyncio.wrap_future(check)
        except Exception:  # noqa: BLE001
            return None
        if "name_check_start" in t:                       # how long the check itself took
            t["name_check_s"] = round(time.time() - t["name_check_start"], 3)
        return got

    async def _name_watch(self, r, t, prompt):
        """The quick voice already has the main engine's words; Whisper's check (~0.3 s) usually lands before its
        first word (~0.5 s). If it found a word from the list and nothing was said or handed over yet: stop and ask
        again with the fixed words — only these turns wait. Later than that: just fix the record."""
        own = t.get("own") or ""
        got = await self._name_checked(t)
        if got is None:
            return
        heard, fixed = got
        after = round(time.time() - t.get("sent", time.time()), 2)
        if fixed == own:
            self.log("name check", turn=r["tid"], same=True, whisper=heard, after=after)
            return
        late = not r["streaming"] or r["stopped"] or r["handed"] or "first_text" in t or own not in prompt
        self.log("name check", turn=r["tid"], was=own, now=fixed, whisper=heard, late=late, after=after)
        self.call.send({"type": "note", "text": f"(name check: {own} → {fixed}"
                                                f"{' — too late to redo this reply' if late else ''})"})
        self._fix_record(t, own, fixed)
        if late:
            return
        at = prompt.rfind(own)                          # (their words end the prompt)
        r["redo"], r["stopped"] = prompt[:at] + fixed + prompt[at + len(own):], True
        t["name_redo"] = True
        r["task"].cancel()

    def _fix_record(self, t, own, fixed):
        """The name check changed their words: put the fixed words wherever the old ones were kept (and in words
        held for Claude Code and not sent yet: what the work gets, as q_words was in core.py)."""
        for i in range(len(self.transcript) - 1, max(-1, len(self.transcript) - 6), -1):
            if self.transcript[i].startswith("User: ") and own in self.transcript[i]:
                self.transcript[i] = self.transcript[i].replace(own, fixed)
                break
        if t.get("text"):
            t["text"] = t["text"].replace(own, fixed)
        if self.q_words and own in self.q_words:
            self.q_words = self.q_words.replace(own, fixed)
        if self.outbox:
            self.outbox["words"] = [w.replace(own, fixed) for w in self.outbox["words"]]

    # -- Haiku #1 ----------------------------------------------------------------------------------------------------
    async def hello(self):
        tid = self.ears.next_turn()
        await self.reply(tid, self.hello_text, {}, record=False)

    async def reply(self, tid, text, t, record=True):
        task = asyncio.ensure_future(self._reply(tid, text, t, record))
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            if not task.done():
                raise
        if not task.cancelled():
            task.exception()

    async def _reply(self, tid, text, t, record):
        async with self.lock:
            snap = self.history.snapshot()
            self.history.user(text)
            q = asyncio.Queue()
            self.timing[tid] = {"who": "haiku"}
            r = self.reply_turn = {"tid": tid, "handed": False, "muted": False, "stopped": False, "q": q,
                                   "task": asyncio.current_task(), "full": "", "t": t, "streaming": True}
            spk = asyncio.ensure_future(self.call.speak(tid, q, "haiku", t))
            if record and t.get("name_check") is not None:
                asyncio.ensure_future(self._name_watch(r, t, text))
            try:
                await self._stream(r, t)
            except asyncio.CancelledError:
                if not r["stopped"]:
                    raise
            except Exception as e:  # noqa: BLE001 — a failed reply must not end the call
                self.log("quick voice error", err=repr(e)[:300])
                self.call.send({"type": "note", "text": f"(quick voice error, so this goes straight to Claude Code: "
                                                        f"{str(e)[:160]})"})
                self.history.restore(snap)
                if record and not r["handed"]:          # their words aren't lost: Claude gets them
                    self._hold(text, t)
                r["full"] = ""
            finally:
                r["streaming"] = False
                q.put_nowait(None)
            try:
                await spk
            except Exception:  # noqa: BLE001
                pass
            if r.get("redo"):                           # the name check came in first: asked again, fixed
                self.history.restore(snap)
                r["full"] = ""
            elif r.get("barged") and not r["handed"]:
                self._talked_over(r, t, snap, text, record)
            heard = r["full"].strip()
            self.haiku_last = heard
            if heard and record:
                self.transcript.append(f"Claude: {heard}")
        if r.get("redo") and not r.get("barged") and not self.closed:   # fixed in time: ask again (core.py)
            await self._reply(tid, r["redo"], t, record)

    async def _stream(self, r, t):
        """Haiku's reply, spoken as it's written; its tools run when it's done; it goes on after check_work /
        stop_work (they need an answer), never after a hand-off."""
        tid, q = r["tid"], r["q"]
        ch = Chunker()
        while True:
            tool, tjs, said, hush = None, "", False, False
            blocks = []
            t.setdefault("sent", time.time())
            async for ev in self.brain.stream(self.system, self.history.m, TOOLS):
                kind = ev[0]
                if kind == "text":
                    if r["muted"] or hush:
                        continue
                    d = ev[1]
                    r["full"] += d
                    t.setdefault("first_text", time.time())
                    self.call.send({"type": "bot", "turn": tid, "text": d, "who": "haiku"})
                    for c in ch.feed(d):
                        q.put_nowait(c)
                elif kind == "tool_start":
                    tool, tjs, said = (ev[1], ev[2]), "", False
                    if ev[2] == "hand_over":
                        r["handed"] = True
                        self.timing[tid]["holding"] = True      # its line only says it's on it (talk-over check)
                        self.oq = {"turn": tid, "end": t.get("last_speech") or time.time(), "t": t}
                        self.q_words = t.get("text") or ""
                        hush = bool(r["full"].strip())         # it already said something: that was its line
                elif kind == "tool_json" and tool and ev[1] == tool[0] and tool[1] in ("hand_over", "check_work"):
                    tjs += ev[2]
                    m = None if (hush or said or r["muted"]) else SAY_RE.search(tjs)
                    if m:
                        try:
                            say = json.loads('"' + m.group(1) + '"').strip()
                        except ValueError:
                            say = ""
                        if say:                                 # said the moment it's written, not after the tool
                            said = True
                            r["full"] += say + " "
                            t.setdefault("first_text", time.time())
                            self.call.send({"type": "bot", "turn": tid, "text": say + " ", "who": "haiku"})
                            for c in ch.feed(say) + ch.flush():
                                q.put_nowait(c)
                            hush = hush or tool[1] == "hand_over"
                elif kind == "tool_stop":
                    tool = None
                elif kind == "done":
                    blocks = ev[1]
            if not r["muted"]:
                for c in ch.flush():
                    q.put_nowait(c)
            uses = [b for b in blocks if b["type"] == "tool_use"]
            self.history.assistant(blocks)
            if not uses:
                return
            results, again = [], False
            for b in uses:
                out = await self._run_tool(b["name"], b.get("input") or {}, r, t)
                results.append({"type": "tool_result", "tool_use_id": b["id"], "content": out})
                again = again or b["name"] != "hand_over"
            self.history.user(*results)
            if not again or r["muted"] or any(b["name"] == "hand_over" for b in uses):
                return

    def _talked_over(self, r, t, snap, text, record):
        """The user talked over the reply (while it was written or played). If they started before it could be heard
        (or within JOIN_S of it), they were carrying on, not answering: their words go in front of what they say next,
        and this turn is taken back. Otherwise the reply stays in the conversation as far as it was heard."""
        heard_at = t.get("played")
        self.history.restore(snap)
        if record and (heard_at is None or r.get("barge_from", 0) < heard_at + JOIN_S):
            self.lead_text = text
            if self.transcript and self.transcript[-1] == f"User: {text}":
                self.transcript.pop()
            r["full"] = ""
            self.log("joined to next", turn=r["tid"], text=text)
            return
        played = self.call.heard_of(r["tid"])
        r["full"] = played
        self.history.user(text)
        self.history.assistant([played + " —"] if played else [])

    async def _run_tool(self, name, args, r, t):
        if name == "hand_over":
            if r["muted"]:
                self._hold(self.q_words or args.get("request", ""), t)
                return ("Being worked on in the background. The answer will be spoken to them as your own words when "
                        "it's ready. Don't say anything more now.")
            if self.work.busy:
                self._hold(self.q_words or args.get("request", ""), t)
                return "Added to what's being worked on, as a note — it carries on. Don't say anything more now."
            self._hold(self.q_words or args.get("request", ""), t, said=str(args.get("say") or "").strip() or None)
            return ("Being worked on in the background. The answer will be spoken to them as your own words when it's "
                    "ready. Don't answer it yourself and don't say anything more now.")
        if name == "check_work":
            return self.work.status()
        if name == "stop_work":
            if not self.work.busy and not self.outbox:
                return "Nothing was being worked on."
            if self.work.busy and not STOP_ASKED.search(self.haiku_last):
                return ("Not stopped yet. First ask them, in one short spoken question, whether to stop it — then call "
                        "stop_work again only after they say yes.")
            self.stop_work()
            return "Stopped."
        return f"Unknown tool {name}."

    def stop_work(self):
        """Stop the work: nothing more of it is spoken, and Claude is told to stop (chat_work: the page presses the
        chat's Stop). With the hooks its next step is blocked too, until its turn ends (on_hook)."""
        if self.out_task and not self.out_task.done():
            self.out_task.cancel()
        held, self.outbox = self.outbox or self.nxt, None
        self.nxt = None
        if self.work.busy:
            self.work.cancelled = True
            self.work.done()
            if self.work.hooked:
                self.work.stop_until = time.time() + WORK_TIMEOUT_S
            # told as well as blocked: a turn that ends without another step never meets the block, and would carry
            # on later (a background task waking it, or a new question arriving during a long step — both seen)
            asyncio.ensure_future(self.call.push("Stop that, please — I don't need it any more.", kind="stop"))
            if self.work.hooked:
                asyncio.ensure_future(self._end_step())
        self.log("work stopped", held=bool(held))
        self.call.send({"type": "work", "state": "stopped"})

    # -- handing over: held until the user has finished, then pushed once ---------------------------------------------
    def _hold(self, words, t, said=None):
        """Words for Claude, held until the user has finished: a new job, or a note to the job that's running."""
        if self.outbox is None and self.nxt is not None:    # more for a question that's waiting its turn: one job
            self.outbox, self.nxt = self.nxt, None
        if self.outbox is None:
            self.outbox = {"kind": "note" if self.work.busy else "job", "words": [], "said": None, "t": t}
        if words and words not in self.outbox["words"]:
            self.outbox["words"].append(words)
        if said and not self.outbox["said"]:
            self.outbox["said"] = said
        if self.out_task is None or self.out_task.done():
            self.out_task = asyncio.ensure_future(self._send_when_done())

    async def _send_when_done(self):
        armed = time.time()
        while True:
            await asyncio.sleep(0.1)
            ears = self.ears
            if self.outbox is None:
                return
            quiet = ears is None or (not ears.speech and ears.unread == 0 and time.time() - ears.t_last >= ADD_WAIT_S)
            if quiet or time.time() - armed > HOLD_CAP_S:
                break
        self._send_outbox()

    def _send_outbox(self):
        box, self.outbox = self.outbox, None
        if not box or self.closed:
            return
        if box["kind"] == "job" and not self.work.busy and self.work.stopping:
            # the turn they stopped hasn't ended yet: this goes once it has (on_hook). Not sooner: with the block
            # lifted, Claude went on with the stopped job as well (seen 1 run in 3, whatever the stop message said)
            self.nxt = box
            self.nxt_task = asyncio.ensure_future(self._next_cap(box))
            return
        self._send_box(box)

    async def _next_cap(self, box):
        while self.nxt is box and self.work.stopping:   # (no end of that turn ever reported: WORK_TIMEOUT_S)
            await asyncio.sleep(0.5)
        if self.nxt is box:
            self.nxt, self.work.stop_until = None, 0.0
            self._send_box(box)

    def _send_box(self, box):
        words = " … ".join(w for w in box["words"] if w)
        if box["kind"] == "job" and not self.work.busy:
            since = [x for x in self.transcript[self.sent_upto:(box["t"] or {}).get("tline", len(self.transcript))]][-12:]
            self.sent_upto = self.carry_from = len(self.transcript)
            meta = {}
            keep, size = [], 0
            for line in reversed(since):                # the newest lines, whole, up to ~1500 characters
                line = line if len(line) <= 400 else line[:400] + "…"
                if keep and size + len(line) > 1500:
                    break
                keep.append(line)
                size += len(line)
            if keep:
                meta["said_on_call_before"] = " | ".join(reversed(keep))
            meta["you_already_said"] = (f"{box['said']} (carry straight on from that; start with the answer)"
                                        if box["said"] else "that you need a moment (start with the answer)")
            self.work.start(words)
            self.log("handover", request=words)
            self.call.send({"type": "work", "state": "start", "request": words})
            asyncio.ensure_future(self.call.push(words, kind="job", **meta))
            self.status_task = asyncio.ensure_future(self._status_loop(self.work.gen))
        else:
            self.log("note to the work", text=words)
            self.call.send({"type": "work", "state": "note", "text": words})
            asyncio.ensure_future(self.call.push(words, kind="addition"))

    # -- Claude's answer and the lines said while it works -------------------------------------------------------------
    def answer_allowed(self):
        """Claude's reply is spoken (False: the user stopped that work, so its leftovers aren't said)."""
        return not self.work.cancelled

    async def told(self, heard):
        """What the user heard of Claude's reply goes into the quick voice's conversation as its own words."""
        self.oq = None                                  # their question has its answer: new words are new
        if not heard:
            return
        self.work.heard += heard + " "
        self.transcript.append(f"Claude: {heard}")
        self.not_carried.add(len(self.transcript) - 1)
        self.sent_upto = len(self.transcript)           # (Claude knows its own reply)
        async with self.lock:
            self.history.own(f"(Not from {self.name} — background: the work you handed over brought this back, and "
                             "this is exactly what they heard you say. These are your own words:)", heard)
        self.log("talker told", chars=len(heard))

    def answer_done(self):
        """Claude has replied on the call. With the hooks its turn ending ends the job (on_hook); without them the
        reply does."""
        self.work.replied = True
        if self.work.busy and not self.work.hooked:
            self.work.done()
            self.call.send({"type": "work", "state": "done", "secs": round(time.time() - self.work.t0, 1)})

    # -- what Claude Code's hooks report (hook.py) ----------------------------------------------------------------------
    async def hooked(self, ev):
        """A hook event from hook.py; Claude Code waits for the answer. Before a command starts, what is already
        running under Claude Code is noted, so a stop can tell this step's command from its background tasks."""
        kind, tool, args = ev.get("hook_event_name"), ev.get("tool_name"), ev.get("tool_input") or {}
        if kind == "PreToolUse" and args.get("run_in_background") and self.work.busy:
            self.work.bg_new = True                     # a command or helper left running after its turn (_turn_ended)
        if tool == "Bash" and kind == "PreToolUse" and not self.work.stopping:
            self.step_before = None if args.get("run_in_background") else set(
                await asyncio.get_running_loop().run_in_executor(None, claude_shells))
        elif kind in ("PostToolUse", "Stop", "Interrupt") and (tool == "Bash" or not tool):
            self.step_before = None                     # that command is over
        return self.on_hook(ev)

    def on_hook(self, ev):
        """One hook event: a tool Claude is about to use or has used, an approval prompt going up, its turn ending
        (chat_work._on_work, fed there by the chat page). Returns why this tool call is blocked, or None."""
        kind, tool, w = ev.get("hook_event_name"), str(ev.get("tool_name") or ""), self.work
        if not w.hooked:
            w.hooked = True
            self.log("hooks on")
        if kind == "Interrupt":                         # Esc in Claude Code: the chat's own Stop (chat_work "hush")
            self._interrupted()
            return None
        if kind == "Stop":
            asyncio.ensure_future(self._turn_ended(str(ev.get("last_assistant_message") or "")))
            return None
        if w.stopping:                                  # they said stop: nothing more of this turn runs or is said
            if kind == "PreToolUse":
                self.log("step blocked", tool=tool)
                return STOP_REASON
            return None
        ours = tool.startswith("mcp__") and "livecall" in tool   # the call's own tools: not work to report
        if kind in ("PreToolUse", "PostToolUse"):
            w.waiting = False                           # they answered it, or it moved on
            if ours:
                return None
        if not w.busy:
            # a turn the call didn't start (typed in the chat, a background task waking it): more from them now
            # goes to it as a note
            w.start("", foreign=True)
        if kind == "PreToolUse" and tool == "AskUserQuestion":
            w.waiting = True
            asyncio.ensure_future(self._work_asks("question", "a question for them"))
        elif kind == "PreToolUse":
            w.activity = activity_of(tool, ev.get("tool_input"))
        elif kind == "PermissionRequest" and tool != "AskUserQuestion":   # (sent for its question too: said once)
            w.waiting = True
            asyncio.ensure_future(self._work_asks("approval", f"{tool} {tool_detail(ev.get('tool_input'))}".strip()))
            if tool == "Bash":
                if self.ok_task and not self.ok_task.done():
                    self.ok_task.cancel()
                self.ok_task = asyncio.ensure_future(self._ok_watch())
        elif kind == "PostToolUse":
            w.activity = "thinking it through"
        return None

    async def _work_asks(self, kind, what):
        """Claude needs the user on the screen — an OK on a prompt, or an answer to a question. Said once
        (chat_work._work_asks)."""
        w = self.work
        w.waiting = True
        try:
            line = await self._write_line(
                f"What they asked: {w.request}\nTo carry on you need "
                f"{'their OK' if kind == 'approval' else 'an answer from them'} on the screen, for: {what[:200]}\n"
                "Tell them that in one short spoken line, in first person, and what it's for in plain words — no file "
                "paths or commands read out, no question.")
        except Exception as e:  # noqa: BLE001
            self.log("status error", err=repr(e)[:160])
            return
        if line and w.waiting and self.ears is not None and not self.ears.speech:   # (they may have OK'd it meanwhile)
            w.last_status = line
            await self._say_line(line)

    async def _end_step(self):
        """A stop pulls the plug, as the dashboard's does (the page presses the chat's Stop, which ends the running
        step; so does Esc in Claude Code). A channel can't, so the server ends the command Claude is running for this
        step itself — the shell that started under Claude Code since the step began, not its background tasks. Then
        Claude's turn ends in seconds, not when the command would have. Looked for until that turn ends: a command
        still waiting for its OK on screen is ended when it starts."""
        before, loop, asked = self.step_before, asyncio.get_running_loop(), {}
        while before is not None and self.work.stopping and not self.closed:
            for pid, group in (await loop.run_in_executor(None, claude_shells)).items():
                if pid in before:
                    continue
                asked[pid] = asked.get(pid, 0) + 1
                sig = signal.SIGTERM if asked[pid] <= 3 else signal.SIGKILL    # (one that won't go: 3 s, then forced)
                try:
                    if group == pid:                    # its own process group: the command and what it started
                        os.killpg(group, sig)
                    else:
                        os.kill(pid, sig)
                except OSError:
                    continue
                if asked[pid] == 1:
                    self.log("step ended", pid=pid)
            await asyncio.sleep(OK_LOOK_S)

    async def _ok_watch(self):
        """chat_work's "answered": the OK was given on the screen. The dashboard's page reports the tap; Claude Code
        reports nothing (no hook fires until the step has finished). For a command it can be seen: once it's OK'd
        its shell starts under Claude Code. Looked for while the prompt is up; then the work is no longer waiting,
        so its progress lines go on and "how's it going?" doesn't say it's waiting for an OK it already has."""
        w, gen, loop = self.work, self.work.gen, asyncio.get_running_loop()
        w.waiting = True                                # (as _work_asks sets it: the prompt is up from now)
        before = set(await loop.run_in_executor(None, claude_shells))
        while w.waiting and w.gen == gen and not self.closed:
            await asyncio.sleep(OK_LOOK_S)
            if set(await loop.run_in_executor(None, claude_shells)) - before and w.waiting and w.gen == gen:
                w.waiting = False
                self.log("OK given", seen="its command started")

    async def _turn_ended(self, answer=""):
        """Claude's turn has ended (chat_work._work_done): the job is done; a question that was waiting for a stopped
        turn goes now; and if nothing of the answer was spoken, one line says it's on the screen — or, for a job
        already running when Call was pressed, what its answer (the Stop hook's last message) says."""
        w = self.work
        stopped, w.stop_until = w.stopping, 0.0
        nxt, self.nxt = self.nxt, None
        # nothing to add when it was stopped, wasn't the call's job, or its answer was spoken
        silent, request = stopped or not w.busy or w.replied or w.foreign, w.request
        told = (f"What it answered on the screen: {answer[-1500:]}\nTell them what it found in one or two short spoken "
                "lines, in first person — no lists, no question." if w.joined and answer.strip() else
                "It's done, and what there is to see is on the screen. Tell them that in one short spoken line, in "
                "first person — no details, no question.")
        bg = w.bg_new and w.busy and not stopped        # it left a background task running (chat_work _say_bg_wait)
        if stopped:
            self.log("work dropped", why="stopped")
        elif w.busy:
            secs = round(time.time() - w.t0, 1)
            self.log("work done", secs=secs, replied=w.replied, foreign=w.foreign)
            w.done()
            self.call.send({"type": "work", "state": "done", "secs": secs})
        if nxt:
            self._send_box(nxt)
        if silent or nxt:
            if bg and not nxt:
                await self._say_bg_wait()
            return
        try:                                            # nothing for the ear: it answered on the screen only
            line = await self._write_line(f"What they asked: {request}\n{told}")
        except Exception as e:  # noqa: BLE001
            self.log("status error", err=repr(e)[:160])
            return
        if line and not self.closed and self.ears is not None and not self.ears.speech and not w.busy:
            await self._say_line(line, who="haiku", holding=False)
        if bg:
            await self._say_bg_wait()

    BG_WAIT_LINE = "It's carrying on in the background, so I'll stop the music now. I'll come back to you when it's done."

    async def _say_bg_wait(self):
        """(chat_work _say_bg_wait) Claude ended its turn but left a background task running — the hold
        music stops with the turn, so say why, and that the result comes later (Claude Code wakes when the task is
        done and its answer is spoken like any other). Not while they're talking."""
        if self.closed or self.ears is None or self.ears.speech:
            return
        self.log("background wait line")
        await self._say_line(self.BG_WAIT_LINE, who="status", holding=False)

    def _interrupted(self):
        """Esc in Claude Code — the chat's own Stop, which the dashboard's page reports as "hush": Claude's turn is
        over (no end-of-turn hook follows), so the call goes quiet now, nothing more of that work is said, and the
        quick voice is told, not spoken. A question that was waiting for a stopped turn goes now."""
        w = self.work
        w.stop_until = 0.0
        nxt, self.nxt = self.nxt, None
        if w.busy:
            handed = not w.foreign
            w.cancelled = True
            w.done()
            self.oq = None
            self.log("work stopped", why="Esc")
            self.call.send({"type": "work", "state": "stopped"})
            if handed:
                asyncio.ensure_future(self._tell_stopped())
            if self.ears is not None:
                self.ears.stop_page(self.ears.turn)
        if nxt:
            self._send_box(nxt)

    def hush(self):
        """The page's Stop button (chat_work's "hush"): the call goes quiet now and the work is stopped — no "stop
        it?" first. The quick voice is told, not spoken."""
        if self.work.busy or self.outbox is not None or self.nxt is not None:
            self.stop_work()
            self.oq = None
            asyncio.ensure_future(self._tell_stopped())
        if self.ears is not None:
            self.ears.stop_page(self.ears.turn)

    async def _tell_stopped(self):
        async with self.lock:
            self.history.own(f"(Not from {self.name} — background for you: they pressed Stop on the screen, so the "
                             "work you handed over was stopped and nothing more of it is coming. Don't bring it up "
                             "unless they do.)", "ok")
        self.log("talker told", stopped=True)

    def _record(self, q):
        rows, size = [], 0
        for r in reversed(self.transcript[-RECORD_LINES:]):
            r = "You: " + r[8:] if r.startswith("Claude: ") else r
            r = r if len(r) <= RECORD_LINE_CHARS else r[:RECORD_LINE_CHARS] + "…"
            if rows and size + len(r) > RECORD_CHARS:
                break
            rows.append(r)
            size += len(r) + 1
        head = ("The call so far, newest last — one shared conversation: the user's lines and yours (You). Don't repeat "
                "or contradict what was just said:")
        return (head + "\n" + "\n".join(reversed(rows)) + "\n\n" + q) if rows else q

    async def _write_line(self, q):
        return await self.brain.line(status_system(self.name), self._record(q))

    def _quiet(self):
        ears = self.ears
        return ears is not None and not ears.speech and ears.speaking is None

    async def _say_line(self, line, who="status", holding=True):
        """A line from Haiku #2, spoken, and into Haiku #1's conversation as its own (it heard it too)."""
        if self.closed or self.ears is None:
            return
        tid = self.ears.next_turn()
        self.timing[tid] = {"who": who, "holding": holding}
        self.transcript.append(f"Claude: {line}")
        if who == "status":                             # a progress line: not carried (chat.html callSince)
            self.not_carried.add(len(self.transcript) - 1)
        q = asyncio.Queue()
        q.put_nowait(line)
        q.put_nowait(None)
        self.call.send({"type": "bot", "turn": tid, "text": line, "who": who})
        await self.call.speak(tid, q, who, {})
        async with self.lock:
            self.history.own(f"(Not from {self.name} — background: while the work runs, you just said this to them:)",
                             line)

    async def _status_loop(self, gen):
        """Every ~12 s while the work runs, a fresh progress line from what it's doing; never a stale one."""
        earlier = []
        await asyncio.sleep(STATUS_FIRST_S)
        while self.work.gen == gen:
            if time.time() - self.work.t0 > WORK_TIMEOUT_S:
                self.log("work timed out")
                self.work.done()
                return
            if self.work.waiting:
                await asyncio.sleep(2)
                continue
            secs = int(time.time() - self.work.t0)
            try:
                line = await self._write_line(
                    f"What they asked: {self.work.request}\nTime so far: {secs} seconds\nWhat you're doing right now: "
                    f"{self.work.activity}\nEarlier updates: {earlier or 'none'}\nWrite the next update.")
            except Exception as e:  # noqa: BLE001
                self.log("status error", err=repr(e)[:160])
                return
            if self.work.gen != gen:
                return
            if line:
                earlier.append(line)
                for _ in range(25):                     # the user or another reply talking: wait up to 5 s for a gap
                    if self._quiet() or self.work.gen != gen:
                        break
                    await asyncio.sleep(0.2)
                if self.work.gen != gen:
                    return
                if self._quiet():
                    self.work.last_status = line
                    await self._say_line(line)
                else:
                    self.call.send({"type": "bot", "turn": None, "who": "status", "text": line + " (not spoken)"})
            await asyncio.sleep(STATUS_EVERY_S)

    async def _ack_addition(self, text):
        """They added to the question being handed over: one short line back, never silence (core._ack_additions)."""
        try:
            line = await self._write_line(
                f"Their question for you: \"{self.q_words}\"\nWhat they have just added to it: \"{text}\"\n"
                "Not a progress update this time: always say one short line (under 12 words) back to what they have just "
                "added, the way a friend would on the phone. If they're dropping it ('never mind', 'it's fine', 'forget "
                "it'), say easily that you'll leave it — never that you'll keep going or are still looking. If they bring "
                "up something else, show you caught that too and that you'll get to it. Otherwise it's more for their "
                "question: show you caught what they added and that you're on it. A statement, not a question. Vary the "
                "shape as well as the words from every line you've said before — no stock phrases like 'on it' or 'got "
                "it'. Don't give the answer.")
        except Exception as e:  # noqa: BLE001
            self.log("status error", err=repr(e)[:160])
            return
        for _ in range(30):                             # they may still be talking: wait up to 3 s
            if self._quiet():
                break
            await asyncio.sleep(0.1)
        why = ("the answer is playing" if self.call.answer_audible() else
               "they're talking" if not self._quiet() else "")
        if not line or why:
            self.log("ack skipped", line=line, why=why or "nothing written")
            return
        await self._say_line(line, who="haiku")
