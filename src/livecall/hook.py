"""The Claude Code hook behind a call (`livecall-hook`): tells the call server what Claude is doing — each tool it
uses, an approval prompt going up, its turn ending — and, when the user has said stop on the call, blocks Claude's
next step.

It also adds to a message typed in Claude Code what was said on the call and never reached Claude (UserPromptSubmit):
from the open call, or kept from the last one (<pid>.untold.json, written at hang-up).

Claude Code runs this for every tool call in every session, so it does nothing (and loads nothing but the standard
library) unless THIS session has a call open: the call server leaves a note in ~/.livecall/run/ named after the
Claude Code process that started it, and only a hook that is a child of that same process uses it. Whatever goes
wrong here, Claude's tool call is allowed."""
import json
import os
import pathlib
import subprocess
import sys
import urllib.request

HOME = pathlib.Path(os.environ.get("LIVECALL_HOME", pathlib.Path.home() / ".livecall"))
RUN = HOME / "run"


def ancestors():
    """This process's parents, nearest first."""
    out = subprocess.run(["ps", "-axo", "pid=,ppid="], capture_output=True, text=True).stdout
    up = dict(line.split() for line in out.splitlines() if line.strip())
    chain, p = [], str(os.getppid())
    while p in up and p not in chain and len(chain) < 12:
        chain.append(p)
        p = up[p]
    return chain


def call_for(chain, run=None):
    """The open call started by one of these processes (the nearest), or None."""
    for pid in chain:
        try:
            return json.loads(((run or RUN) / f"{pid}.json").read_text())
        except (OSError, ValueError):
            continue
    return None


UNTOLD_HEAD = "(On the call before this — said after the last thing that reached you:"   # (chat.html)


def kept_untold(chain, run=None):
    """The lines kept at hang-up for this session (and gone once read), or []."""
    for pid in chain:
        f = (run or RUN) / f"{pid}.untold.json"
        took = f.with_name(f"{f.name}.{os.getpid()}")
        try:
            os.rename(f, took)                              # (one reader only)
        except OSError:
            continue
        try:
            lines = json.loads(took.read_text())
            return [str(x) for x in lines] if isinstance(lines, list) else []
        except (OSError, ValueError):
            return []
        finally:
            took.unlink(missing_ok=True)
    return []


def main():
    try:
        if not RUN.is_dir() or not any(RUN.iterdir()):      # no call open anywhere, nothing kept: nothing to do
            return
        data = sys.stdin.read()
        ev = json.loads(data or "{}")
        typed = ev.get("hook_event_name") == "UserPromptSubmit"
        if typed and str(ev.get("prompt") or "").lstrip().startswith("<channel"):
            return                                          # the call's own message, not typed
        chain = ancestors()
        call = call_for(chain)
        untold = kept_untold(chain) if typed else []
        answer = {}
        if call is not None:
            req = urllib.request.Request(f"http://127.0.0.1:{call['port']}/hook?t={call['token']}",
                                         data=data.encode(), method="POST")
            try:
                answer = json.loads(urllib.request.urlopen(req, timeout=2).read() or b"{}")
            except Exception:  # noqa: BLE001 — what was kept still goes
                answer = {}
        untold += [str(x) for x in answer.get("untold") or []]
        if untold:
            print(json.dumps({"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext":
                                                     UNTOLD_HEAD + "\n" + "\n".join(untold) + ")"}}))
            return
        if answer.get("deny"):
            print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                                     "permissionDecisionReason": answer["deny"]}}))
    except Exception:  # noqa: BLE001 — never in Claude's way
        pass


if __name__ == "__main__":
    main()
