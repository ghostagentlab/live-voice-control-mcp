"""livecall: started by Claude Code as an MCP server (a channel). It serves the call page on 127.0.0.1 and passes
what you say into the Claude Code chat; Claude's `reply` comes back and is spoken in the page.

With an API key set (~/.livecall/settings.json or LIVECALL_API_KEY) the quick voice (quickvoice.py) answers first and
hands real work to Claude; without one, the user's words go straight to Claude."""
import asyncio
import io
import json
import os
import pathlib
import secrets
import struct
import subprocess
import sys
import time
import traceback
import wave

import numpy as np
from aiohttp import WSMsgType, web

from . import context, voice, voiceid
from . import settings as cfg
from .channel import Channel
from .listener import Listener, debug_logger
from .quickvoice import QuickVoice, make_brain, words_note

PAGE = pathlib.Path(__file__).parent / "web" / "page.html"
HOLD = pathlib.Path(__file__).parent / "web" / "hold"      # the hold music: 24 kHz mono, 64 s each (page.html)
VERSION = "0.1.0"
ADD_WAIT_S = 1.2                   # quiet after the user's last words before they go to Claude (core.py ADD_WAIT_S)
LOG_DIR = cfg.HOME
RUN = LOG_DIR / "run"              # one note per open call, named after the Claude Code process: hook.py finds it
NO_KEY_NOTE = ("No API key is set, so the quick voice is off: everything you say goes straight to Claude Code. It "
               "still works, but it's slower: expect a few seconds of silence before each answer, and no quick "
               "replies or progress updates while Claude works. Add an Anthropic API key in Settings for the full "
               "experience.")
LEARN_MAX_S = 60                   # "Learn my voice" keeps at most this much of the reading
LEARN_QUIET_S = 1.5                # ...and the mic stays unheard this long after it (the end of the reading)
ANSWER_WAIT_S = 60                 # longest wait for an answer to finish playing before telling the quick voice
UNTOLD_MAX = 20                    # lines kept for the next typed message (calls in a row add up; chat.html)
# the Indian voice says "sir" (chat_work.py for the quick voice, chatlive.py LIVE_SIR_NOTE for the work)
SIR_QUICK = ("\n\nAddress {name} as \"sir\" often when you speak — two or three times a turn, naturally placed "
             "(\"Okay sir, …\", \"…, sir.\").")
SIR_WORK = ("In your spoken sentences (the reply tool), address the user as \"sir\" — once or twice, naturally "
            "placed. Not in the screen part.")


class Call:
    """The call page (one at a time) and everything said on it."""

    def __init__(self):
        self.token = secrets.token_urlsafe(24)
        self.port = None
        self.ws = None
        self.channel = None
        self.ears = None                   # the Listener, while a call page is connected
        self.answers = asyncio.Lock()      # Claude's replies, spoken one after another
        self.qv = None                     # the quick voice, while a call is open (None: no API key)
        self.sir = False                   # the Indian voice is on this call
        self.learning = None               # mic frames kept while "Learn my voice" records (None: not now)
        self.learned = None                # ...and the task making the voiceprint from them
        self.who = {}                      # turn -> "haiku" | "status" | "claude" (who is speaking it)
        self.spoken = {}                   # turn -> [[start, end, text]] as it plays
        self.pieces = []                   # the user's finished words not yet sent to Claude: [(text, ended_at, turn, t)]
        self.joiner = None
        self.voice = cfg.voice_of(cfg.load())      # Settings, read again as each call starts
        self.listening = "parakeet"                # what listens: "parakeet" (as the dashboard's live call) or "apple"
        debug = os.environ.get("LIVECALL_DEBUG") or cfg.load().get("debug")
        self._dbg = debug_logger(LOG_DIR / "events.jsonl") if debug else None

    def log(self, kind, **kw):
        if self._dbg:
            self._dbg(kind, **kw)

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}/?t={self.token}"

    # -- web -------------------------------------------------------------------------------------------------
    def _local(self, request):
        """Only this Mac, only our own page: the Host must be ours (no DNS rebinding) and a request with an Origin
        must come from our own page (no other web page in the browser can talk to it)."""
        ours = {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}
        if request.host not in ours:
            return False
        origin = request.headers.get("Origin")
        return origin is None or origin in {f"http://{h}" for h in ours}

    def _ours(self, request):
        if not self._local(request) or not secrets.compare_digest(request.query.get("t", ""), self.token):
            raise web.HTTPForbidden()

    async def page(self, request):
        self._ours(request)
        return web.FileResponse(PAGE, headers={"Cache-Control": "no-store"})

    # -- Settings (the page's panel) ------------------------------------------------------------------------------
    def _settings_view(self):
        return {**cfg.public(cfg.load()), "voices": cfg.VOICES, "presets": {k: v if isinstance(v, str) else
                [[n, w] for n, w in v] for k, v in cfg.PRESETS.items()}, "voiceprint": voiceid.PRINT.exists(),
                "voice_model": voiceid.MODEL.exists(), "hold": sorted(f.name for f in HOLD.glob("*.wav")),
                "on_call": self.ws is not None and not self.ws.closed}

    async def settings_get(self, request):
        self._ours(request)
        return web.json_response(self._settings_view(), headers={"Cache-Control": "no-store"})

    async def settings_post(self, request):
        """Save what the page's Settings panel sent. The key is taken in and never sent back; the log gets only the
        names of what changed. It applies from the next call."""
        self._ours(request)
        try:
            body = json.loads(await request.read() or b"{}")
            cfg.update(body)
        except (ValueError, TypeError) as e:
            return web.json_response({"error": str(e) or "That couldn't be saved."}, status=400)
        self.log("settings saved", fields=sorted(body) if isinstance(body, dict) else [])
        return web.json_response(self._settings_view(), headers={"Cache-Control": "no-store"})

    async def sample(self, request):
        """Settings -> Play sample: the sample line in the chosen voice or blend, as a WAV. Not during a call: it
        would play where the call hears it (chat.html locks its voice picker during a call for the same reason)."""
        self._ours(request)
        if self.ws is not None and not self.ws.closed:
            return web.json_response({"error": "Hang up first: a sample would play into the call."}, status=409)
        try:
            body = json.loads(await request.read() or b"{}")
            v = cfg.voice_of(body if isinstance(body, dict) else {})
            audio = await asyncio.wrap_future(voice.synth(cfg.SAMPLE, v))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            return web.json_response({"error": f"The voice couldn't be made: {e}"}, status=500)
        out = io.BytesIO()
        with wave.open(out, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(voice.SR_OUT)
            w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
        return web.Response(body=out.getvalue(), content_type="audio/wav", headers={"Cache-Control": "no-store"})

    async def hold(self, request):
        self._ours(request)
        f = HOLD / request.match_info["name"]
        if f.parent != HOLD or f.suffix != ".wav" or not f.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(f)

    async def socket(self, request):
        self._ours(request)
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=4 * 1024 * 1024)
        await ws.prepare(request)
        if self.ws is not None and not self.ws.closed:
            await self.ws.close(message=b"another call page took over")
        self.ws = ws
        RUN.mkdir(parents=True, exist_ok=True)      # this session's hooks now report to this call (hook.py)
        run = RUN / f"{os.getppid()}.json"
        run.touch(mode=0o600)
        run.write_text(json.dumps({"port": self.port, "token": self.token, "pid": os.getpid()}))
        settings = cfg.load()                       # Settings as they are now: this call runs with them
        shown = cfg.public(settings)
        self.voice = cfg.voice_of(settings)
        self.sir = shown["voice"] == "in_omega"
        self.listening = os.environ.get("LIVECALL_LISTENING") or shown["listening"]
        voiceid.ENABLED = shown["voice_check"]
        bt = request.query.get("bt") == "1"         # 🎧 the page's mic is a Bluetooth headset (Listener bt_mic)
        words = cfg.word_list(settings)
        hints = ", ".join(words) + "." if words else ""     # (the shape of the dashboard's STT_VOCAB)
        brain = make_brain(settings)
        qv = None
        if brain:
            name = shown["name"] or "the user"
            chat = await asyncio.get_running_loop().run_in_executor(
                None, context.chat_context, context.session_file(), shown["name"] or "User")
            qv = QuickVoice(self, brain, name, context.for_quick_voice(chat) + words_note(name, words)
                            + (SIR_QUICK.format(name=shown["name"] or "them") if self.sir else ""))
            n = chat.count("\n") + 1 if chat else 0
            self.log("call start", context_messages=n, context_chars=len(chat), words=len(words))
        self.qv = qv
        if qv:
            ears = Listener(self.send, qv.heard, log=self.log, listening=self.listening, busy=qv.busy, words=hints,
                            names=words, holding_line=qv.holding_line, continues=qv.continues, voice=voice.key(self.voice),
                            bt_mic=bt)
            ears.on_barge = qv.on_barge
            busy, asked = await asyncio.get_running_loop().run_in_executor(None, context.chat_busy)
            if busy:                                # Call pressed while the chat was already working
                qv.joined_busy(asked)
            self.send({"type": "note", "text": f"(chat context: the quick voice has this chat's last {n} messages)"
                       if n else "(chat context: none, nothing of this chat could be read yet)"})
        else:
            ears = Listener(self.send, self.heard, log=self.log, listening=self.listening, words=hints,
                            names=words, voice=voice.key(self.voice), bt_mic=bt)
        self.ears = ears
        if bt and voiceid.ENABLED and voiceid.PRINT.exists():   # (not on(): it's still loading at call start)
            self.log("bluetooth mic: only-your-voice rules off")
            self.send({"type": "note", "text": "(🎧 Bluetooth mic: answering any voice — the only-your-voice check is off)"})
        ready = asyncio.ensure_future(self._get_ready(ears, qv))
        try:
            async for m in ws:
                if m.type == WSMsgType.BINARY:
                    if self.learning is not None:   # "Learn my voice": the reading is kept, not listened to
                        if len(self.learning) < LEARN_MAX_S * 16000 // 512:
                            self.learning.append(m.data)
                    elif ready.done() and not ready.exception():
                        ears.on_frame(m.data)       # mic audio: 512 samples, 16 kHz, Int16
                elif m.type == WSMsgType.TEXT:
                    await self.on_msg(json.loads(m.data))
        finally:
            ready.cancel()
            if qv:
                self._keep_untold(qv.untold())
            if self.ws is ws:
                run.unlink(missing_ok=True)
            self.learning = None
            if qv:
                qv.close()
            await ears.close()
            if self.ws is ws:
                self.ws, self.ears, self.qv = None, None, None
        return ws

    async def hook(self, request):
        """A hook event from this Claude Code session (hook.py). The answer may block the tool call (a stop)."""
        if not self._local(request) or not secrets.compare_digest(request.query.get("t", ""), self.token):
            raise web.HTTPForbidden()
        ev = json.loads(await request.read() or b"{}")
        if ev.get("hook_event_name") == "UserPromptSubmit":   # typed in Claude Code during the call: what it hasn't had
            lines = self.qv.untold() if self.qv else []       # of the call goes with it (hook.py)
            self.log("typed in Claude Code", carried=len(lines))
            return web.json_response({"untold": lines})
        deny = await self.qv.hooked(ev) if self.qv else None
        self.log("hook", event=ev.get("hook_event_name"), tool=ev.get("tool_name"), denied=bool(deny))
        return web.json_response({"deny": deny} if deny else {})

    def _keep_untold(self, lines):
        """Hung up: what the call said that never reached Claude Code waits for the next message typed there (hook.py
        adds it; chat.html kept it in the browser for the same)."""
        if not lines:
            return
        f = untold_file()
        try:
            old = json.loads(f.read_text())
        except (OSError, ValueError):
            old = []
        fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as out:
            json.dump((old + lines)[-UNTOLD_MAX:], out)
        self.log("kept for the next typed message", lines=len(lines))

    async def _get_ready(self, ears, qv):
        """Load the voice and the ears (the page shows what it's waiting for)."""
        self.send({"type": "state", "s": "warming up"})
        try:
            await asyncio.wrap_future(voice.warm(self.voice))
            await ears.start()
            voiceid.POOL.submit(voiceid.claude_voice, voice.key(self.voice), self._line16)   # its own voice's print
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.send({"type": "note", "text": f"(couldn't start: {e})"})
            raise
        self.send({"type": "state", "s": "listening"})
        if qv:
            asyncio.ensure_future(qv.hello())
        else:
            self.send({"type": "note", "text": NO_KEY_NOTE})

    def _line16(self, text):
        """A line in Claude's voice as a mic would hear it (16 kHz), for its voiceprint."""
        a = voice.synth(text, self.voice).result()
        n = int(len(a) * 16000 / voice.SR_OUT)
        return np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a).astype(np.float32)

    def send(self, obj):
        if self.ws is not None and not self.ws.closed:
            asyncio.ensure_future(self.ws.send_str(json.dumps(obj)))

    async def on_msg(self, j):
        kind = j.get("type")
        if kind in ("played", "drained") and self.ears:
            self.ears.on_page(j)
        elif kind == "hush":                        # the Stop button: quiet now, and the work stops
            if self.qv:
                self.qv.hush()
            elif self.ears:
                self.ears.stop_page(self.ears.turn)
        elif kind == "learn":
            await self.learn(bool(j.get("on")))
        elif kind == "say" and (text := " ".join(str(j.get("text", "")).split())):   # typed on the page
            if self.qv and self.ears:               # (not awaited: the page's audio keeps flowing meanwhile)
                tid = self.ears.next_turn()
                asyncio.ensure_future(self.qv.heard(tid, text, {"start": time.time(), "last_speech": time.time()}))
            else:
                self.send({"type": "you", "text": text})
                await self.push(text)

    async def learn(self, on):
        """"Learn my voice" on the page: the user reads aloud for half a minute and their voiceprint is made from it
        (voiceid.learn). From then on the voice check is on: only their voice is answered or talks over Claude."""
        if on:
            if self.learning is not None:           # already recording
                return
            if not voiceid.MODEL.exists():
                why = "(Can't learn your voice: the voice model isn't installed.)"
            elif self.ears is None or self.ears.busy() or self.ears.speech:
                why = "(Wait until it's quiet, then press Learn my voice again.)"
            else:
                self.learning = []
                self.send({"type": "learn", "s": "go"})
                return
            self.send({"type": "learn", "s": "no"})
            self.send({"type": "note", "text": why})
            return
        if self.learning is None or (self.learned and not self.learned.done()):
            return
        self.learned = asyncio.ensure_future(self._learned())   # (not awaited: the mic keeps flowing meanwhile)

    async def _learned(self):
        # the mic stays unheard until the print is made and a moment longer: they may still be reading the last line
        frames, self.learning = self.learning, []
        audio = np.frombuffer(b"".join(frames), np.int16).astype(np.float32) / 32768.0
        try:
            secs, saved = await asyncio.get_running_loop().run_in_executor(voiceid.POOL, voiceid.learn, audio)
            await asyncio.sleep(LEARN_QUIET_S)
        finally:
            self.learning = None
        self.log("learned voice", secs=secs, saved=saved)
        self.send({"type": "learn", "s": "done" if saved else "short"})
        self.send({"type": "note", "text": f"(Learned your voice from {secs} s of it. From now on only your "
                   "voice is answered, and only your voice can talk over Claude.)" if saved else f"(Only heard {secs} s of your voice, it needs "
                   f"{voiceid.LEARN_MIN_S:.0f}. Try again, a little closer to the mic.)"})

    # -- the user's words -> Claude --------------------------------------------------------------------------------
    async def heard(self, tid, text, t):
        """A finished piece of what the user said. Pieces are joined and sent as one message once they've finished:
        ADD_WAIT_S of quiet and none of their words still being read (their mid-sentence pauses are 0.4-0.9 s, so a
        sentence often comes in pieces; a pushed piece can't be taken back)."""
        self.send({"type": "you", "turn": tid, "text": text})
        self.pieces.append((text, t["last_speech"], tid, t))
        if self.joiner is None or self.joiner.done():
            self.joiner = asyncio.ensure_future(self._send_when_done())

    async def _send_when_done(self):
        while True:
            await asyncio.sleep(0.05)
            ears = self.ears
            if ears is not None and (ears.speech or ears.unread > 0):
                continue
            if self.pieces and time.time() - self.pieces[-1][1] >= ADD_WAIT_S:
                pieces, self.pieces = self.pieces, []
                text = " ".join([await self._name_checked(p, tid, t) for p, _, tid, t in pieces])
                await self.push(text)
                if not self.pieces:                  # (more came while the check ran: they're sent next)
                    return

    async def _name_checked(self, text, tid, t):
        """The name check (hearing.check_names) on a piece, waited for before it's sent: it can't be taken back."""
        got = await QuickVoice._name_checked(t)
        if not got or got[1] == text:
            return text
        self.log("name check", turn=tid, was=text, now=got[1], whisper=got[0], late=False, path="no key")
        self.send({"type": "note", "text": f"(name check: {text} → {got[1]})"})
        return got[1]

    async def push(self, text, **meta):
        if self.sir and meta.get("kind") not in ("addition", "stop"):
            meta["spoken_style"] = SIR_WORK
        self.send({"type": "sent", "text": text, **({"kind": meta["kind"]} if "kind" in meta else {})})
        await self.channel.push(text, via="voice_call", answer_with="the reply tool, spoken aloud", **meta)

    # -- Claude's side ---------------------------------------------------------------------------------------
    async def reply(self, args):
        text = str(args.get("text", "")).strip()
        if not text:
            return "Nothing to say: `text` was empty."
        if self.ws is None or self.ws.closed or self.ears is None:
            return "No call is open right now, so this wasn't spoken. Answer in the chat instead."
        if self.qv and not self.qv.answer_allowed():
            return "Not spoken: the user stopped this work on the call. Stop here."
        asyncio.ensure_future(self._answer(text, self.qv, self.ears))
        return "Spoken on the call."

    async def _answer(self, text, qv, ears):
        """Claude's reply, spoken in order; then the quick voice is told what the user heard of it."""
        async with self.answers:
            if ears is not self.ears:
                return
            tid = ears.next_turn()
            q = asyncio.Queue()
            for part in voice.sentences(text):
                q.put_nowait(part)
            q.put_nowait(None)
            self.send({"type": "bot", "text": text, "turn": tid, "who": "claude"})
            if qv is not None:
                qv.answer_done()                  # (step 3: a reply ends the job; its progress lines stop now)
            await self.speak(tid, q, "claude", {})
            t0 = time.time()
            # until it has played (the page says so, or by the clock) or was cut
            while (ears.speaking == tid and time.time() < ears.play_end + 0.5
                   and time.time() - t0 < ANSWER_WAIT_S):
                await asyncio.sleep(0.1)
            if qv is not None and qv is self.qv:
                await qv.told(self.heard_of(tid))

    def heard_of(self, tid):
        """What the user has heard of turn tid so far: its phrases that started playing before it was cut."""
        ears = self.ears
        cut = min((w for w, turn in (ears.cuts if ears else []) if turn >= tid), default=float("inf"))
        now = time.time()
        return " ".join(x[2] for x in self.spoken.get(tid, []) if x[0] < min(now, cut))

    def answer_audible(self):
        ears = self.ears
        sp = ears.speaking if ears else None
        return sp is not None and self.who.get(sp) == "claude" and time.time() < ears.play_end + 0.3

    async def start_call(self, _args):
        settings = cfg.load()
        voice.warm(cfg.voice_of(settings))      # start loading the voice now (~15 s cold), while the page opens
        subprocess.Popen(["open", self.url])
        note = "" if make_brain(settings) else " Tell the user: " + NO_KEY_NOTE
        return f"Opened the call page in the browser: {self.url}.{note}"

    async def speak(self, tid, q, who, t):
        """Speak turn tid: phrases from q (None ends), each voiced as soon as it arrives (the next is made while one
        plays). Talked over (the page dropped the turn), it stops. Claude's answer cuts off a quick-voice line that is
        playing; a quick-voice line that would start over the answer isn't said."""
        ears = self.ears
        if ears is None:
            return
        self.who[tid] = who
        futs = asyncio.Queue()

        async def feed():
            while True:
                c = await q.get()
                if c is None:
                    break
                c = voice.speakable(c)
                if c:
                    await futs.put((c, voice.synth(c, self.voice)))
            await futs.put(None)

        feeder = asyncio.ensure_future(feed())
        started = False
        pending = []
        try:
            while True:
                item = await futs.get()
                if item is None:
                    break
                part, f = item
                pending.append(f)
                try:
                    audio = await asyncio.wrap_future(f)
                except Exception as e:  # noqa: BLE001
                    traceback.print_exc()
                    self.send({"type": "note", "text": f"(voice error: {e})"})
                    continue
                if self.ws is None or self.ws.closed or tid < ears.page_min_turn:
                    break                                         # hung up, or talked over
                if not len(audio):
                    continue
                if not started:
                    sp = ears.speaking
                    if who == "claude" and sp is not None and sp < tid and self.who.get(sp) != "claude":
                        self.log("answer cut quick voice", turn=tid, cut=sp)
                        ears.stop_page(tid - 1)
                    elif who != "claude" and self.answer_audible():
                        self.log("quick voice dropped for the answer", turn=tid)
                        break
                    ears.speaking_started(tid)
                    started = True
                ears.mark_played(tid, part, len(audio) / voice.SR_OUT)
                self.spoken.setdefault(tid, []).append(ears.played[-1])
                t.setdefault("played", ears.played[-1][0])
                pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
                await self.ws.send_bytes(struct.pack("<I", tid) + pcm)
        finally:
            feeder.cancel()
            while not futs.empty():
                item = futs.get_nowait()
                if item:
                    pending.append(item[1])
            for f in pending:
                f.cancel()
            if started:
                ears.speaking_done(tid)


TOOLS_DOC = {
    "reply": ("Speak to the user on the live voice call. Use this for EVERY answer to a voice-call message: 1-3 short "
              "spoken sentences, plain words. Details go in your normal chat text.",
              {"type": "object", "properties": {"text": {"type": "string", "description": "What to say out loud."}},
               "required": ["text"]}),
    "start_call": ("Open the live voice call page in the user's browser (when they ask to start a call or talk by "
                   "voice).", {"type": "object", "properties": {}}),
}


async def run():
    # stdout is the protocol channel: keep a private copy of it. Everything else that prints (libraries, model
    # downloads, progress bars, our own notes) goes to ~/.livecall/livecall.log, never into a pipe nobody reads.
    proto_fd = os.dup(1)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_fd = os.open(LOG_DIR / "livecall.log", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    os.dup2(log_fd, 1)
    os.dup2(log_fd, 2)
    sys.stdout = sys.stderr = os.fdopen(log_fd, "w", buffering=1, closefd=False)

    call = Call()
    tools = {"reply": (*TOOLS_DOC["reply"], call.reply), "start_call": (*TOOLS_DOC["start_call"], call.start_call)}
    call.channel = Channel("livecall", VERSION, tools, out_fd=proto_fd)

    app = web.Application()
    app.router.add_get("/", call.page)
    app.router.add_get("/ws", call.socket)
    app.router.add_get("/settings", call.settings_get)
    app.router.add_post("/settings", call.settings_post)
    app.router.add_post("/sample", call.sample)
    app.router.add_get("/hold/{name}", call.hold)
    app.router.add_post("/hook", call.hook)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    call.port = runner.addresses[0][1]
    print(f"{time.strftime('%F %T')} livecall {VERSION} started, pid {os.getpid()}, page on port {call.port}")
    if os.environ.get("LIVECALL_URL_FILE"):            # (tests: where to find the page)
        pathlib.Path(os.environ["LIVECALL_URL_FILE"]).write_text(call.url)

    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader()
    await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), sys.stdin)
    await call.channel.serve(reader)        # until Claude Code closes stdin
    untold_file().unlink(missing_ok=True)   # (its chat is over: nothing to add the call's words to)
    await runner.cleanup()


def untold_file():
    return RUN / f"{os.getppid()}.untold.json"


def main():
    if len(sys.argv) > 1:                   # `livecall setup` / `livecall doctor`, typed by the user (cli.py)
        from . import cli
        raise SystemExit(cli.run(sys.argv[1:]))
    asyncio.run(run())


if __name__ == "__main__":
    main()
