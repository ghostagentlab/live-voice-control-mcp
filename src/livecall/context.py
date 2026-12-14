"""What's been happening in the Claude Code chat this call comes from: its last messages, for the quick voice (it
starts blank every call). The dashboard's call page sends this itself (chat.html liveChatContext: the
last 4 rounds — each typed message and only the final answer to it — up to 2,000 characters each); here it's read from
Claude Code's own session file."""
import json
import os
import pathlib
import re

ROUNDS, EACH = 4, 2000


def session_file(pid=None):
    """The transcript of the Claude Code session that started us, or None. Claude Code keeps a note per running
    session, <its folder>/sessions/<its pid>.json, naming the session id (it follows /clear and /resume); the
    transcript is <its folder>/projects/<project>/<session id>.jsonl. (Checked on Claude Code 2.1.337; if a later one
    moves these, there is simply no chat context.)"""
    cfg = pathlib.Path(os.environ.get("CLAUDE_CONFIG_DIR") or pathlib.Path.home() / ".claude")
    try:
        sid = str(json.loads((cfg / "sessions" / f"{pid or os.getppid()}.json").read_text())["sessionId"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not re.fullmatch(r"[0-9a-fA-F-]{8,64}", sid):
        return None
    return next(iter((cfg / "projects").glob(f"*/{sid}.jsonl")), None)


def chat_busy(pid=None):
    """Call pressed while the chat is already working on something (chat_work.py w_busy / the page's busy_text):
    (True, what was last typed) when Claude Code's note for this session says it's busy, else (False, "")."""
    cfg = pathlib.Path(os.environ.get("CLAUDE_CONFIG_DIR") or pathlib.Path.home() / ".claude")
    try:
        if json.loads((cfg / "sessions" / f"{pid or os.getppid()}.json").read_text()).get("status") != "busy":
            return False, ""
    except (OSError, ValueError, AttributeError):
        return False, ""
    path = session_file(pid)
    try:
        asked = [t for who, t in _texts(path) if who == "user"] if path else []
    except OSError:
        asked = []
    return True, asked[-1][:300] if asked else ""


def _texts(path):
    """(who, text) for each typed request and Claude's final answer to it, oldest first (what it wrote between its
    tools along the way is left out). Also left out: tool calls and their results, helpers' own chats, notes Claude
    Code adds itself, slash commands, and the call's own messages."""
    out = []
    with open(path, errors="replace") as f:
        for line in f:
            try:
                j = json.loads(line)
            except ValueError:
                continue
            who = j.get("type")
            if who not in ("user", "assistant") or j.get("isSidechain") or j.get("isMeta") or j.get("isCompactSummary"):
                continue
            c = (j.get("message") or {}).get("content")
            parts = [c] if isinstance(c, str) else [b.get("text", "") for b in c or []
                                                     if isinstance(b, dict) and b.get("type") == "text"]
            text = " ".join(" ".join(p.split()) for p in parts if p and not p.lstrip().startswith("<")).strip()
            if not text:
                continue
            if out and who == "assistant" and out[-1][0] == who:    # written in pieces between its tools: the last
                out[-1] = (who, text)                               # one is its final answer
            else:
                out.append((who, text))
    return out


def chat_context(path, name="User"):
    """The end of the chat, newest last: the last ROUNDS rounds as "<name>: …" / "Claude: …" lines (a round: a typed
    message and Claude's final answer to it). "" when there is nothing to read."""
    if not path:
        return ""
    try:
        msgs = _texts(path)
    except OSError:
        return ""
    starts = [i for i, (who, _) in enumerate(msgs) if who == "user"]
    first = starts[-ROUNDS] if len(starts) >= ROUNDS else 0
    lines = [f"{name if who == 'user' else 'Claude'}: {t[:EACH] + '…' if len(t) > EACH else t}" for who, t in msgs[first:]]
    return "\n".join(lines)


def for_quick_voice(context):
    """The paragraph added to the quick voice's instructions (chat_work.py's, with "they" for "he")."""
    return ("\n\nWhat's been happening in the chat this call comes from — its last messages, newest last. They "
            "may refer to it; a simple question about it you can answer from it yourself, anything that needs "
            "more goes over:\n" + context) if context else ""
