"""Settings: the file's rules, the page's endpoints (guarded like the page; the key goes in and never comes out), the
chat context read from Claude Code's session file, and that both reach the quick voice. Always a temp folder, never the
real ~/.livecall."""
import io
import json
import os
import stat
import wave

import aiohttp
import pytest

from livecall import context, quickvoice
from livecall import settings as cfg
from livecall import voice
from test_server import Server

KEY = "sk-test-NEVER-SHOWN-0123456789"


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "HOME", tmp_path)
    monkeypatch.setattr(cfg, "FILE", tmp_path / "settings.json")
    return tmp_path


def test_the_key_goes_in_and_is_never_shown(home):
    s = cfg.update({"provider": "openrouter", "api_key": f"  {KEY} ", "name": "  Sam   Lee "})
    assert s["api_key"] == KEY and s["base_url"] == cfg.OPENROUTER_URL and s["name"] == "Sam Lee"
    assert stat.S_IMODE(os.stat(cfg.FILE).st_mode) == 0o600
    shown = cfg.public(cfg.load())
    assert shown["has_key"] is True and KEY not in json.dumps(shown) and shown["provider"] == "openrouter"
    cfg.update({"name": "Sam", "api_key": ""})                  # saved again with the key box left empty: kept
    assert cfg.load()["api_key"] == KEY
    cfg.update({"clear_key": True})
    assert "api_key" not in cfg.load() and cfg.public(cfg.load())["has_key"] is False


def test_provider_and_address(home):
    assert cfg.public({})["provider"] == "anthropic"
    cfg.update({"provider": "other", "base_url": "https://example.test/api"})
    assert cfg.public(cfg.load())["provider"] == "other" and cfg.load()["base_url"] == "https://example.test/api"
    with pytest.raises(ValueError):
        cfg.update({"provider": "other", "base_url": "example.test"})
    cfg.update({"provider": "anthropic"})
    assert "base_url" not in cfg.load()
    # a settings file from before the page existed (address only) still reads as its provider
    assert cfg.provider({"base_url": "https://openrouter.ai/api"}) == "openrouter"


def test_a_model_name_goes_when_the_service_changes(home):
    cfg.save({"base_url": cfg.OPENROUTER_URL, "model": "anthropic/claude-haiku-5.5", "debug": True})
    cfg.update({"provider": "openrouter", "name": "Sam"})       # same service: the model and other fields stay
    assert cfg.load()["model"] == "anthropic/claude-haiku-5.5" and cfg.load()["debug"] is True
    cfg.update({"provider": "anthropic"})
    assert "model" not in cfg.load()


def test_voice_and_blend(home):
    assert cfg.voice_of({}) == cfg.DEFAULT_VOICE
    assert cfg.voice_of({"voice": "bf_isabella"}) == "bf_isabella"
    blend = cfg.voice_of({"voice": "jf_alpha", "voice_b": "bf_isabella", "mix": 30})
    assert blend == [("jf_alpha", 0.3), ("bf_isabella", 0.7)] and voice.key(blend) == "jf_alpha30+bf_isabella70"
    # the language each reads with, as core.py synth(): the named blends (mx_…, oz_…) are all en-gb; a* and j* alone en-us
    assert voice.lang_of(blend) == "en-gb" and voice.lang_of([("bm_daniel", 0.7), ("bm_fable", 0.3)]) == "en-gb"
    assert voice.lang_of("jf_alpha") == "en-us" and voice.lang_of("af_heart") == "en-us"
    assert voice.lang_of("bf_isabella") == "en-gb" and voice.lang_of([("af_sky", 0.5), ("jf_alpha", 0.5)]) == "en-us"
    assert cfg.voice_of({"voice": "af_sky", "voice_b": "af_sky", "mix": 50}) == "af_sky"
    assert cfg.voice_of({"voice": "af_sky", "voice_b": "bm_lewis", "mix": 0}) == "bm_lewis"
    assert cfg.voice_of({"voice": "not_a_voice", "voice_b": "../x"}) == cfg.DEFAULT_VOICE
    s = cfg.update({"voice": "../../etc", "voice_b": "nope", "mix": 250, "hold_music": 0, "voice_check": False,
                    "something_else": 1})
    assert "voice" not in s and s["voice_b"] == "" and s["mix"] == 100 and "something_else" not in s
    assert cfg.public(s)["hold_music"] is False and cfg.public(s)["voice_check"] is False
    assert cfg.public({})["hold_music"] is True and cfg.public({})["voice_check"] is True


def test_his_named_voices(home):
    # the dashboard's voice.py blends and its Indian voice, as they are (Voice B and the mix don't apply)
    assert cfg.voice_of({"voice": "mx_alpha30", "voice_b": "am_adam", "mix": 50}) == [("jf_alpha", 0.3), ("bf_isabella", 0.7)]
    assert cfg.voice_of({"voice": "oz_daniel70"}) == [("bm_daniel", 0.7), ("bm_fable", 0.3)]
    assert cfg.voice_of({"voice": "in_omega"}) == "in_omega"
    assert voice.lang_of(cfg.voice_of({"voice": "mx_alpha70"})) == "en-gb" and voice.lang_of("in_omega") == "en-us"
    s = cfg.update({"voice": "in_omega", "voice_b": "mx_alpha30"})                # a named voice can't be Voice B
    assert s["voice"] == "in_omega" and s["voice_b"] == "" and cfg.public(s)["voice"] == "in_omega"
    assert voice._indianise("ðə wˈɔːɾɚ") == "də ʋˈɔːʈəɾ"                       # (the original rewrite, unchanged)


def test_word_list(home):
    s = cfg.update({"words": " Kokoro \n\nTailscale\n  \nZoe"})
    assert cfg.word_list(s) == ["Kokoro", "Tailscale", "Zoe"]
    note = quickvoice.words_note("Sam", cfg.word_list(s))
    assert "Kokoro, Tailscale, Zoe" in note and "Sam" in note and quickvoice.words_note("Sam", []) == ""


# -- the chat so far ------------------------------------------------------------------------------------------------
def _transcript(tmp_path, lines, pid=4242, sid="0a1b2c3d-1111-2222-3333-444455556666"):
    (tmp_path / "sessions").mkdir(exist_ok=True)
    (tmp_path / "sessions" / f"{pid}.json").write_text(json.dumps({"pid": pid, "sessionId": sid}))
    d = tmp_path / "projects" / "-Users-sam-code"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{sid}.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    return d / f"{sid}.jsonl"


def u(text, **kw):
    return {"type": "user", "message": {"role": "user", "content": text}, **kw}


def a(*blocks):
    return {"type": "assistant", "message": {"role": "assistant", "content": [
        {"type": "text", "text": b} if isinstance(b, str) else b for b in blocks]}}


def test_chat_context_is_the_typed_words_and_claudes_answers(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    f = _transcript(tmp_path, [
        {"type": "mode", "mode": "x"},
        u("Why do the   tests fail?"),
        a({"type": "thinking", "thinking": "hm"}, {"type": "tool_use", "name": "Bash", "input": {"command": "pytest"}}),
        {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "content": "3 failed"}]}},
        a("Let me look."), a("Three fail, all in the date code."),          # (only the final answer is kept)
        u("<command-name>/clear</command-name>"),
        u("<channel source=\"plugin:livecall:livecall\">\nwhat about now\n</channel>", isMeta=True),
        u("a helper's own chat", isSidechain=True),
        u([{"type": "text", "text": "<system-reminder>note</system-reminder>"}, {"type": "text", "text": "Fix them."}]),
        a("Done: " + "x" * 2400),
    ])
    assert context.session_file(4242) == f and context.session_file(1) is None
    got = context.chat_context(f, "Sam").split("\n")
    assert got[:3] == ["Sam: Why do the tests fail?", "Claude: Three fail, all in the date code.", "Sam: Fix them."]
    assert got[3] == "Claude: " + ("Done: " + "x" * 2400)[:2000] + "…" and len(got) == 4
    assert "this call comes from" in context.for_quick_voice("Sam: hi") and context.for_quick_voice("") == ""


def test_chat_context_is_the_last_four_rounds(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    f = _transcript(tmp_path, [x for i in range(20) for x in (u(f"question {i}"), a(f"checking {i}"), a(f"answer {i}"))])
    got = context.chat_context(f, "Sam").split("\n")
    assert got == [y for i in range(16, 20) for y in (f"Sam: question {i}", f"Claude: answer {i}")]
    assert context.chat_context(None) == "" and context.chat_context(tmp_path / "missing.jsonl") == ""


def test_chat_busy_is_claude_codes_own_busy_note_and_the_last_thing_typed(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    _transcript(tmp_path, [u("Why do the tests fail?"), a("Three fail."), u("Fix them and run the build."),
                           a({"type": "tool_use", "name": "Bash", "input": {"command": "make"}})])
    note = tmp_path / "sessions" / "4242.json"
    assert context.chat_busy(4242) == (False, "")                         # (a note with no status)
    for status, want in (("busy", (True, "Fix them and run the build.")), ("idle", (False, ""))):
        note.write_text(json.dumps({"pid": 4242, "sessionId": "0a1b2c3d-1111-2222-3333-444455556666", "status": status}))
        assert context.chat_busy(4242) == want
    assert context.chat_busy(1) == (False, "")                            # no note at all


def test_a_session_note_naming_something_odd_is_not_followed(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions").mkdir()
    (tmp_path / "projects" / "p").mkdir(parents=True)
    (tmp_path / "outside.jsonl").write_text("{}")
    (tmp_path / "sessions" / "7.json").write_text(json.dumps({"sessionId": "../../outside"}))
    assert context.session_file(7) is None


def test_the_quick_voice_is_given_the_chat_and_the_words():
    notes = context.for_quick_voice("Sam: hi\nClaude: hello") + quickvoice.words_note("Sam", ["Tailscale"])
    q = quickvoice.QuickVoice(None, quickvoice.FakeBrain(), "Sam", notes)
    assert q.system.startswith(quickvoice.talker_system("Sam")) and "Claude: hello" in q.system and "Tailscale" in q.system


def test_the_voice_rules_can_be_switched_off(monkeypatch):
    from livecall import voiceid
    monkeypatch.setitem(voiceid._M, "user", object())           # a voiceprint is loaded
    assert voiceid.on()
    monkeypatch.setattr(voiceid, "ENABLED", False)              # Settings -> Voice check off (set as a call starts)
    assert not voiceid.on()


# -- the page's endpoints, on the real server -------------------------------------------------------------------------
@pytest.fixture
async def srv():
    s = await Server().start(LIVECALL_DEBUG="1")
    yield s
    await s.stop()


async def test_settings_endpoints_are_guarded_and_never_give_the_key_back(srv):
    base, t = f"http://127.0.0.1:{srv.port}", srv.token
    async with aiohttp.ClientSession() as s:
        for method, path in (("GET", "/settings"), ("POST", "/settings"), ("POST", "/sample"), ("GET", "/hold/hold.wav")):
            assert (await s.request(method, base + path)).status == 403                      # no token
            assert (await s.request(method, f"{base}{path}?t=wrong")).status == 403
            assert (await s.request(method, f"{base}{path}?t={t}", headers={"Host": "evil.test"})).status == 403
            assert (await s.request(method, f"{base}{path}?t={t}", headers={"Origin": "http://evil.test"})).status == 403
        # first run, nothing saved: the page can still open Settings
        r = await s.get(f"{base}/settings?t={t}")
        first = await r.json()
        assert r.status == 200 and first["has_key"] is False and first["provider"] == "anthropic"
        assert first["voice"] == "af_heart" and "jf_alpha" in first["voices"] and first["hold"] == ["hold.wav", "hold2.wav", "hold3.wav"]
        assert first["presets"]["mx_alpha30"] == [["jf_alpha", 0.3], ["bf_isabella", 0.7]] and first["presets"]["in_omega"] == "in_omega"
        assert first["on_call"] is False and first["voiceprint"] is False
        r = await s.post(f"{base}/settings?t={t}", data=json.dumps(
            {"provider": "openrouter", "api_key": KEY, "name": "Sam", "voice": "jf_alpha", "voice_b": "bf_isabella",
             "mix": 30, "words": "Tailscale\nKokoro", "hold_music": False}), headers={"Origin": base})
        body = await r.text()
        assert r.status == 200 and KEY not in body
        saved = json.loads(body)
        assert saved["has_key"] and saved["provider"] == "openrouter" and saved["mix"] == 30 and not saved["hold_music"]
        assert KEY not in await (await s.get(f"{base}/settings?t={t}")).text()
        r = await s.post(f"{base}/settings?t={t}", data=json.dumps({"provider": "other", "base_url": "nope"}))
        assert r.status == 400 and "https://" in (await r.json())["error"]
        assert (await s.post(f"{base}/settings?t={t}", data="not json")).status == 400
        assert (await s.post(f"{base}/settings?t={t}", data="5")).status == 200        # nothing in it: nothing changed
        assert (await (await s.get(f"{base}/settings?t={t}")).json())["name"] == "Sam"
        # the hold music is served; nothing else from that folder's neighbours is
        r = await s.get(f"{base}/hold/hold.wav?t={t}")
        assert r.status == 200 and (await r.read())[:4] == b"RIFF"
        assert (await s.get(f"{base}/hold/..%2Fpage.html?t={t}")).status in (403, 404)
        assert (await s.get(f"{base}/hold/nothing.wav?t={t}")).status == 404
    on_disk = json.load(open(os.path.join(srv.home, "settings.json")))
    assert on_disk["api_key"] == KEY and stat.S_IMODE(os.stat(os.path.join(srv.home, "settings.json")).st_mode) == 0o600
    for name in ("events.jsonl", "livecall.log"):                # the logs never hold the key
        p = os.path.join(srv.home, name)
        assert not os.path.exists(p) or KEY not in open(p).read()
    assert "settings saved" in open(os.path.join(srv.home, "events.jsonl")).read()


async def test_a_sample_in_the_indian_voice(srv):
    async with aiohttp.ClientSession() as s:
        r = await s.post(f"http://127.0.0.1:{srv.port}/sample?t={srv.token}", data=json.dumps({"voice": "in_omega"}))
        assert r.status == 200
        w = wave.open(io.BytesIO(await r.read()))
        assert 1.5 < w.getnframes() / 24000 < 8


async def test_a_sample_in_a_blend_of_two_voices(srv):
    async with aiohttp.ClientSession() as s:
        r = await s.post(f"http://127.0.0.1:{srv.port}/sample?t={srv.token}",
                         data=json.dumps({"voice": "jf_alpha", "voice_b": "bf_isabella", "mix": 30}))
        assert r.status == 200 and r.content_type == "audio/wav"
        w = wave.open(io.BytesIO(await r.read()))
        assert w.getframerate() == 24000 and w.getnchannels() == 1 and 2 < w.getnframes() / 24000 < 8
