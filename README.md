# livecall

<!-- mcp-name: io.github.ghostagentlab/live-voice-control-mcp -->

**Talk to Claude Code out loud.** A live voice call into the Claude Code chat you already have open: you talk, it
answers in a natural voice, and you can talk over it, like a phone call. Everything that hears and speaks runs on
your Mac.

https://github.com/user-attachments/assets/e79ba73f-c752-4d33-afe4-eac93919949e

## What a call is like

- **You talk, Claude Code works.** What you say arrives in your Claude Code chat as a message. Claude does the work
  there as usual (files, commands, the web), and its answer is spoken back to you.
- **A quick voice keeps the call going.** A small, fast model (Claude Haiku) answers small talk at once, says
  "one sec, let me check" when you ask for real work, hands the work to Claude Code, and tells you how it's going
  while you wait. Ask "how's it going?" or say "stop" mid-job.
- **Talk over it.** Start talking and it stops to listen. Its own voice coming back through your speakers isn't
  taken for you, and with "Learn my voice" only your voice is answered (not the TV, not a video).
- **It knows the chat.** The quick voice starts each call with the last messages of your Claude Code chat, so "that
  bug we were on" means something.
- **Nothing is lost.** What was said on the call is added to your next typed message, so Claude Code knows it too.
- **Your words, spelled right.** Add names and project words to a list; a second listener checks each sentence for
  them ("tail scale" → "Tailscale").
- **Hold music** while Claude works (optional), 33 voices plus blends, mute, and a speaker-off switch.

## How it works

```
 browser call page  ──mic──▶  livecall (on your Mac)  ──channel message──▶  Claude Code chat
   (speaker, mic,            hears: Parakeet / Whisper                       does the work
    settings)       ◀─voice─  speaks: Kokoro             ◀──reply tool─────  answers
                             quick voice: Claude Haiku (your API key)
                             hooks: what Claude is doing, stop, approvals
```

livecall is a [Claude Code channel](https://code.claude.com/docs/en/channels): an MCP server that Claude Code starts
and that can push messages into the chat. A plugin adds its hooks, so the call knows when Claude is running a
command, waiting for your OK, or done.

## Needs

- A Mac with Apple silicon (M1 or later). Hearing and speaking run on its GPU.
- [Claude Code](https://code.claude.com) logged in (any plan) and [uv](https://docs.astral.sh/uv/).
- Python 3.12 or later (uv can install it).
- For the quick voice: an [Anthropic](https://console.anthropic.com) or [OpenRouter](https://openrouter.ai) API key.
  Without one the call still works: your words go straight to Claude Code and only its answers are spoken.

## Install

```sh
uv tool install live-voice-control-mcp
livecall setup
```

`setup` downloads the models, adds the plugin to Claude Code, and offers to let Claude speak on the call without
asking each time. It changes nothing else, and `livecall doctor` shows what's ready.

Then start Claude Code like this and say or type **start a call**:

```sh
claude --dangerously-load-development-channels plugin:livecall@livecall
```

The call page opens in your browser. Its ⚙ Settings has the API key, your name, the voice and the rest.

Claude Code shows a warning screen for this start line: channels are a research preview, and only channels on
Anthropic's approved list start without it.

## What it takes

Measured on an M-series Mac:

| | |
|---|---|
| Download | about 4 GB: 1.5 GB of Python packages (with the voice-check model), 2.6 GB of models (+0.5 GB with a word list) |
| Install | about 4 minutes on a fast connection (packages 30 s, models 3 min) |
| Quick voice cost | about $0.002 for a call of a dozen exchanges (Claude Haiku 5.5, with prompt caching) |
| Claude Code's work | your usual Claude Code plan |

## Privacy

Your voice never leaves the Mac: hearing, speaking and the voice check all run locally. What leaves: your words as
text to Claude Code (as with typing), and, for the quick voice, the call's words and the chat's last messages to the
API you chose. Settings and the key stay in `~/.livecall` (the key is never sent back to the page or logged).

## Made with

[Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (voice, Apache 2.0) ·
[Parakeet TDT 0.6B v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) (hearing, CC-BY 4.0) via
[parakeet-mlx](https://github.com/senstella/parakeet-mlx) ·
[Whisper small.en](https://github.com/openai/whisper) (MIT) via mlx-whisper ·
[Silero VAD](https://github.com/snakers4/silero-vad) (MIT) ·
[SpeechBrain ECAPA](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) (voice check, Apache 2.0) ·
[MLX](https://github.com/ml-explore/mlx). The hold music is original.

Built from the voice-call engine of my own dashboard, ported to work as a plugin for anyone's Claude Code.

## License

MIT
