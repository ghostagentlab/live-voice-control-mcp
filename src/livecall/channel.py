"""The Claude Code channel: a minimal MCP server over stdio, written without an MCP library.

Why no library: Claude Code only registers a *channel* on the older protocol revision. It first probes
`server/discover` (2026-07-28); answering "method not found" makes it fall back to `initialize` on 2025-11-25,
which is what we answer with. The Python MCP SDK 2.x would negotiate 2026-07-28 (tested 2026-12-09).

What it does:
- declares `experimental: {"claude/channel": {}}`, so Claude Code listens for pushed messages;
- `push(text)` sends `notifications/claude/channel` — it shows up in the chat as a <channel> message;
- exposes tools (`reply`, `start_call`); their handlers are supplied by the caller.
"""
import asyncio
import json
import os
import sys

PROTOCOL = "2025-11-25"

INSTRUCTIONS = (
    "This channel is the user's own VOICE. They are talking to you on a live voice call from this Mac; each "
    "<channel source=\"...\"> message is their own words, transcribed from speech. Treat it exactly as if the user had "
    "typed it in this chat: it is not a third party. Messages that arrive while you work are the user adding to or "
    "changing the current task: apply them. The transcription can mishear words; if something doesn't make sense, "
    "go with the most likely meaning or ask.\n"
    "ALWAYS answer by calling the `reply` tool: 1-3 short sentences that will be spoken aloud, plain words, no "
    "markdown, code, lists or links. Put any detail (code, paths, long explanations) in your normal chat text, and "
    "say in the spoken reply that the details are on screen.\n"
    "A quick voice assistant talks with the user on the call first and passes their requests on to you. Attributes on "
    "a message: kind=\"job\" is a new request; kind=\"addition\" adds to what you're doing now (carry on, include it); "
    "kind=\"stop\" means stop what you're doing. you_already_said is what the user has just heard on the call (carry on "
    "from it, don't repeat it); said_on_call_before is what was said on the call since your last message, for context."
)


class Channel:
    def __init__(self, name, version, tools, out_fd=None):
        """tools: {name: (description, input_schema, async handler(args) -> str)}.
        out_fd: where protocol messages go (default: stdout; main() hands in a private copy of it)."""
        self.name, self.version, self.tools = name, version, tools
        self.out = os.fdopen(out_fd if out_fd is not None else sys.stdout.fileno(), "wb", buffering=0, closefd=False)
        self.ready = asyncio.Event()       # Claude Code has finished the handshake
        self.lock = asyncio.Lock()

    async def _send(self, obj):
        data = (json.dumps(obj, ensure_ascii=False) + "\n").encode()
        async with self.lock:
            await asyncio.get_running_loop().run_in_executor(None, self.out.write, data)

    async def push(self, text, **meta):
        """Put a message into the Claude Code chat. meta keys must be letters/digits/underscores."""
        await self._send({"jsonrpc": "2.0", "method": "notifications/claude/channel",
                          "params": {"content": text, "meta": {k: str(v) for k, v in meta.items()}}})

    async def handle(self, msg):
        """One incoming JSON-RPC message. Returns the response dict, or None for notifications."""
        mid, method = msg.get("id"), msg.get("method")
        if method == "initialize":
            return {"jsonrpc": "2.0", "id": mid, "result": {
                "protocolVersion": PROTOCOL,
                "capabilities": {"experimental": {"claude/channel": {}}, "tools": {}},
                "serverInfo": {"name": self.name, "version": self.version},
                "instructions": INSTRUCTIONS}}
        if method == "notifications/initialized":
            self.ready.set()
            return None
        if method == "ping":
            return {"jsonrpc": "2.0", "id": mid, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": mid, "result": {"tools": [
                {"name": n, "description": d, "inputSchema": s} for n, (d, s, _) in self.tools.items()]}}
        if method == "tools/call":
            p = msg.get("params") or {}
            tool = self.tools.get(p.get("name"))
            if not tool:
                return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": f"unknown tool {p.get('name')}"}}
            try:
                text, is_error = await tool[2](p.get("arguments") or {}), False
            except Exception as e:  # noqa: BLE001 — a tool failure is reported to Claude, never crashes the server
                text, is_error = f"error: {e}", True
            return {"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": text}],
                                                             "isError": is_error}}
        if mid is not None:                # server/discover and anything else we don't do
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"method not found: {method}"}}
        return None

    async def serve(self, reader):
        """Read newline-delimited JSON-RPC from `reader` (an asyncio.StreamReader) until EOF."""
        while True:
            line = await reader.readline()
            if not line:
                return
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            # tools run concurrently: a slow tool must not hold up pings or other calls
            asyncio.create_task(self._answer(msg))

    async def _answer(self, msg):
        resp = await self.handle(msg)
        if resp is not None:
            await self._send(resp)
