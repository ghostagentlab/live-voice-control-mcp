"""`livecall setup` / `livecall doctor`: the one change setup makes to Claude Code's own settings (shown first, asked,
the rest of the file kept), and the checks. A temp Claude Code folder, never the real one."""
import json

import pytest

from livecall import cli


@pytest.fixture
def claude_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    return tmp_path


def test_allowing_reply_keeps_the_rest_of_the_file(claude_dir, capsys):
    f = claude_dir / "settings.json"
    f.write_text(json.dumps({"model": "opus", "permissions": {"allow": ["Bash(ls:*)"], "deny": ["Read(./secrets)"]}}))
    assert cli.reply_allowed() is False
    assert cli.allow_reply(ask=lambda q: "y") is True
    d = json.loads(f.read_text())
    assert d == {"model": "opus", "permissions": {"allow": ["Bash(ls:*)", cli.REPLY_TOOL], "deny": ["Read(./secrets)"]}}
    assert json.loads((claude_dir / "settings.json.before-livecall").read_text())["permissions"]["allow"] == ["Bash(ls:*)"]
    assert cli.REPLY_TOOL in capsys.readouterr().out           # the change was shown
    assert cli.reply_allowed() is True and cli.allow_reply(ask=lambda q: 1 / 0) is True    # already there: not asked


def test_saying_no_changes_nothing(claude_dir):
    assert cli.allow_reply(ask=lambda q: "") is False and cli.allow_reply(ask=lambda q: "n") is False
    assert not (claude_dir / "settings.json").exists()
    assert cli.allow_reply(ask=lambda q: "yes") is True         # no file yet: made, with only this in it
    assert json.loads((claude_dir / "settings.json").read_text()) == {"permissions": {"allow": [cli.REPLY_TOOL]}}


def test_a_settings_file_that_cant_be_read_is_left_alone(claude_dir):
    f = claude_dir / "settings.json"
    f.write_text("{ not json")
    assert cli.reply_allowed() is None and cli.allow_reply(ask=lambda q: "y") is False
    assert f.read_text() == "{ not json"


def test_the_plugin_files_are_found(claude_dir):
    m = cli.marketplace()
    assert (m / ".claude-plugin" / "marketplace.json").is_file() and (m / "plugin" / "hooks" / "hooks.json").is_file()


def test_doctor_reports_without_showing_the_key(tmp_path, claude_dir, monkeypatch, capsys):
    monkeypatch.setattr(cli.cfg, "HOME", tmp_path)
    monkeypatch.setattr(cli.cfg, "FILE", tmp_path / "livecall.json")
    monkeypatch.setattr(cli, "claude", lambda *a: None)         # (no Claude Code here)
    cli.cfg.save({"api_key": "sk-test-NEVER-SHOWN", "base_url": cli.cfg.OPENROUTER_URL})
    assert cli.doctor() == 1                                    # no Claude Code, no plugin: things to fix
    out = capsys.readouterr().out
    assert "a key is saved (openrouter)" in out and "sk-test" not in out and "✗ Claude Code" in out
    assert cli.run(["help"]) == 0 and cli.run(["nonsense"]) == 2
