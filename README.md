<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="branding/complete/videoforge-logo-dark.svg">
  <img src="branding/complete/videoforge-logo-light.svg" alt="videoforge" height="72">
</picture>

### Script in. Finished episodes out.

**YouTube 16:9 and Shorts / Reels 9:16, made with open-weight models on your own machine: an NVIDIA GPU or just the CPU.**<br>
For creators who make AI video series. No paid APIs, no accounts, no uploads.

![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![Platform](https://img.shields.io/badge/platform-Windows%20%C2%B7%20Linux%20%C2%B7%20macOS-0078D6)
![Runs on](https://img.shields.io/badge/runs%20on-NVIDIA%20GPU%20%7C%20CPU-76B900)
![Models](https://img.shields.io/badge/models-open%20%26%20local-8A2BE2)
![Formats](https://img.shields.io/badge/output-16%3A9%20%7C%209%3A16%20%7C%204K-E34F26)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

<a href="https://cdn.jsdelivr.net/gh/hey24sheep/videoforge@main/docs/media/showreel.mp4"><img src="docs/media/showreel.webp" width="820" alt="videoforge showreel: 15 seconds of AI science-fiction footage"></a>

<sub>Made end to end by videoforge on one 8 GB laptop GPU: script, AI shots, original music, grade and titles. No stock footage.<br>▶ <a href="https://cdn.jsdelivr.net/gh/hey24sheep/videoforge@main/docs/media/showreel.mp4">Watch with sound</a> · spec: <a href="series/showreel/reel/episode.yaml">series/showreel/reel/episode.yaml</a></sub>

<br>

**[🌐 Website](https://hey24sheep.com/videoforge)** · **[⚡ Quickstart](#-quickstart)** · **[🖥️ GPU or CPU](#gpu-or-cpu-what-runs-where)** · **[✨ Features](#-features)** ·
**[🛠️ Commands](#️-commands)** · **[📚 Docs](#-docs)** · **[🎨 Styles](#-styles-and-formats)** ·
**[🎬 Samples](#-what-it-can-do-style-samples)** · **[💧 Watermark](#-watermark)** · **[📜 License](#-license-and-notice)**

</div>

## 🎬 What it can do: style samples

Each sample is about 10 s at 1080p, made end to end by videoforge with `vf build <episode> --formats yt`, on a CPU,
with no GPU: text-to-video footage from the `fastwan` engine, camera moves, grade, titles, captions, a Kokoro voice,
a synthesized score and the mix. Each one uses a different style profile, script and voice. Click a preview to watch it, or watch them all on the
[videoforge website](https://hey24sheep.com/videoforge).

<table>
<tr>
<td align="center" width="33%"><a href="https://cdn.jsdelivr.net/gh/hey24sheep/videoforge@main/docs/media/samples/script_to_film.mp4"><img src="docs/media/samples/script_to_film.webp" width="100%" alt="Script to film: isometric style sample"></a><br><b>Script to film</b><br><sub>style <code>isometric</code> · voice <code>bf_emma</code> · music piano + drone<br>▶ <a href="https://cdn.jsdelivr.net/gh/hey24sheep/videoforge@main/docs/media/samples/script_to_film.mp4">watch with sound</a> · <a href="series/showreel/script_to_film/episode.yaml">episode.yaml</a></sub></td>
<td align="center" width="33%"><a href="https://cdn.jsdelivr.net/gh/hey24sheep/videoforge@main/docs/media/samples/paper_fox.mp4"><img src="docs/media/samples/paper_fox.webp" width="100%" alt="The paper fox: papercraft style sample"></a><br><b>The paper fox</b><br><sub>style <code>papercraft</code> · voice <code>bf_isabella</code> · music music box<br>▶ <a href="https://cdn.jsdelivr.net/gh/hey24sheep/videoforge@main/docs/media/samples/paper_fox.mp4">watch with sound</a> · <a href="series/showreel/paper_fox/episode.yaml">episode.yaml</a></sub></td>
<td align="center" width="33%"><a href="https://cdn.jsdelivr.net/gh/hey24sheep/videoforge@main/docs/media/samples/small_world.mp4"><img src="docs/media/samples/small_world.webp" width="100%" alt="Small world: hyper-real macro sample"></a><br><b>Small world</b><br><sub>style <code>realistic_scenic</code> (hyper-real macro) · voice <code>bm_lewis</code> · music minimal arpeggio<br>▶ <a href="https://cdn.jsdelivr.net/gh/hey24sheep/videoforge@main/docs/media/samples/small_world.mp4">watch with sound</a> · <a href="series/showreel/small_world/episode.yaml">episode.yaml</a></sub></td>
</tr>
<tr>
<td align="center" width="33%"><a href="https://cdn.jsdelivr.net/gh/hey24sheep/videoforge@main/docs/media/samples/ink_rain.mp4"><img src="docs/media/samples/ink_rain.webp" width="100%" alt="Ink and rain: ink wash style sample"></a><br><b>Ink &amp; rain</b><br><sub>style <code>ink_wash</code> · voices <code>af_sky</code> + <code>bm_fable</code> · music koto<br>▶ <a href="https://cdn.jsdelivr.net/gh/hey24sheep/videoforge@main/docs/media/samples/ink_rain.mp4">watch with sound</a> · <a href="series/showreel/ink_rain/episode.yaml">episode.yaml</a></sub></td>
<td align="center" width="33%"><a href="https://cdn.jsdelivr.net/gh/hey24sheep/videoforge@main/docs/media/samples/deep_blue.mp4"><img src="docs/media/samples/deep_blue.webp" width="100%" alt="Deep blue: realistic style sample"></a><br><b>Deep blue</b><br><sub>style <code>realistic</code> · voices <code>bm_george</code> + <code>am_michael</code> (radio) · music dark pad<br>▶ <a href="https://cdn.jsdelivr.net/gh/hey24sheep/videoforge@main/docs/media/samples/deep_blue.mp4">watch with sound</a> · <a href="series/showreel/deep_blue/episode.yaml">episode.yaml</a></sub></td>
<td align="center" width="33%"><a href="https://cdn.jsdelivr.net/gh/hey24sheep/videoforge@main/docs/media/samples/neon_market.mp4"><img src="docs/media/samples/neon_market.webp" width="100%" alt="Neon night market: cyberpunk style sample"></a><br><b>Neon night market</b><br><sub>style <code>cyberpunk</code> · voices <code>am_onyx</code> + <code>af_heart</code> · music synthwave<br>▶ <a href="https://cdn.jsdelivr.net/gh/hey24sheep/videoforge@main/docs/media/samples/neon_market.mp4">watch with sound</a> · <a href="series/showreel/neon_market/episode.yaml">episode.yaml</a></sub></td>
</tr>
</table>

<sub>More: ▶ <a href="https://cdn.jsdelivr.net/gh/hey24sheep/videoforge@main/docs/media/samples/insert_coin.mp4">Insert coin</a> (style <code>pixel</code> · voice <code>am_puck</code> · music 8-bit chiptune · <a href="series/showreel/insert_coin/episode.yaml">episode.yaml</a>)</sub>

---

**videoforge is a free, open-source AI video production pipeline.** It turns a written script into finished,
platform-ready video episodes (YouTube 16:9 at 1080p or 4K, and Shorts / Reels / TikTok 9:16) on your own computer,
with open-weight models for voices, key frames, AI video clips, lip-sync and music. It runs on an NVIDIA GPU with
8 GB of VRAM, or on the CPU alone (slower). It is a command-line tool (`vf`) with a browser GUI and an MCP server for
AI agents, written in Python and licensed Apache-2.0. No paid APIs, no accounts, no cloud uploads.

## ⚡ Quickstart

> **About 5 minutes** to your first video on Windows with an NVIDIA GPU, **about 10 minutes** on a CPU-only machine.

### Windows with an NVIDIA GPU

**You need:** Windows 10/11 · NVIDIA GPU with 8 GB+ VRAM, driver 570+ · 32 GB RAM for the AI stages · Python 3.12,
git and ffmpeg (missing any? `winget install Python.Python.3.12 Git.Git Gyan.FFmpeg`, then open a new terminal).

**1. Install the `vf` command** (1-2 min)
```powershell
git clone https://github.com/hey24sheep/videoforge.git
cd videoforge
py -3.12 -m pip install -e ".[gpu]"      # no NVIDIA GPU? leave out [gpu]
```

**2. Check this machine**: what it can run, what is missing, how to fix it
```powershell
vf setup                                  # "vf" not found? use: py -3.12 -m vf setup
```

**3. Make the first video**: the demo uses bundled pictures and music, no AI models (~10 s on the GPU)
```powershell
vf build series/demo/ep01 --formats short --preview
```
Open `series/demo/ep01/out/demo_episode_01_short_preview.mp4`. (The demo has no voices, so `narrator ... no voice`
is expected.) Prefer a browser? `vf gui`.

**4. Install the AI stages**: voices, key frames, clips, music (30-90 min, ~20 GB; weights up to ~150 GB on first
use, so pick a big drive, not OneDrive)
```powershell
powershell -ExecutionPolicy Bypass -File setup\install.ps1 -AiRoot C:\videoforge-ai
vf setup --apply                          # in a new terminal: saves the suggested settings to vf.config.json
```

**5. Make your own episode**
```powershell
vf new myseries ep01 --no 1 --title "Pilot"
vf run series/myseries/ep01 --formats short --allow-encode      # stops at the key-frame sheet; --until cut to finish
```
Fill in the generator script `vf new` writes ([worked example](series/demo/ep02/ep02_gen.py)). The first run downloads
models and needs ~20 GB of free RAM for the text encoders. Manual install and every setting: [docs/setup.md](docs/setup.md).

### Linux / macOS, CPU only

You need Python 3.12+, git and ffmpeg 6.1+ (`sudo apt install ffmpeg` on Ubuntu 24.04, or `brew install ffmpeg`).
```bash
git clone https://github.com/hey24sheep/videoforge.git
cd videoforge
python3.12 -m venv .venv && . .venv/bin/activate
pip install -e .                  # no [gpu] extra: CuPy needs an NVIDIA GPU
vf thermal                        # does a temperature sensor read?
# no sensor (common on macOS and cloud VMs)? the guard fails closed and refuses builds; turn it off and watch temps yourself:
#   vf config set VF_THERMAL 0 --force
VF_RENDER_JOBS=4 vf build series/demo/ep01 --formats short --preview    # ~4 min (~10.5 min with one job)
```
CPU voices and `fastwan` AI clips: [docs/setup.md: CPU only](docs/setup.md#cpu-only).

### GPU or CPU: what runs where

| ✅ Works on the CPU (slower) | 🟢 Needs an NVIDIA GPU |
|---|---|
| `vf lint`, script tools, `vf gui`, title sequences (`vf.mograph`) | key frames (Z-Image, FLUX.2 Klein) and the cast lock |
| compositing, captions, audio mix: `vf build`, `vf cut`, `vf check --no-sync` (preview: ~10.5 s of work per video second on one job, ~3.9 s with `VF_RENDER_JOBS=4`; a final 1080p60 render: ~220 s per video second, hours per episode) | the other clip engines (K6, LTX, Wan2.2 A14B, `fast` / `quality`) |
| AI clips with `gen: {engine: fastwan}` (FastWan2.2-TI2V-5B animates the shot's still: ~2.5 min per 2 s clip at 480x832 on 4 threads with AMX) | talking shots and lip-sync, the lip-sync check in `vf check` |
| voices (Chatterbox, Kokoro) in a CPU `tts` venv (Linux; on macOS the pinned CUDA torch wheels do not install) | music (ACE-Step), the Qwen3-VL judge |

On a CPU-only machine, give each AI shot its own still (`gen: {image: my_still.png, engine: fastwan, motion: ...}`),
because key frames need the GPU. In the cloud: write and check there, push, then build on the GPU machine (or drive it
through the [MCP server](docs/mcp.md)).

---

## ✨ Features

| | |
|---|---|
| 📝 **Script to screen** | Describe a series once in YAML, write each episode as a spec or a small generator script, build. |
| 🎭 **Consistent characters** | A cast sheet locks each face across every shot and episode, checked by face similarity. |
| 🗣️ **Acted voices** | Every line is acted several times, transcribed and scored; only a take that passes every gate is used. |
| 👄 **Talking shots** | Audio-driven acting with lip-sync; cuts are placed so no mouth moves without a voice. |
| 🎥 **Film-like camera** | Eased dolly, pan, orbit and handheld moves, motion blur, 2.5D depth parallax (GPU; flat on the CPU). |
| 🧪 **Quality gates** | Smears, jitter, frozen or black frames, lip-sync, floating props, loudness, safe-area text. Bad takes are re-made. |
| 🩹 **Self-healing builds** | Opt-in: small clip faults are fixed in place (stabilise, deflicker, regrade) within a time budget. |
| 📈 **Learns from your picks** | `vf pick` keeps or rejects takes; `vf tune` adjusts the checks to your taste. |
| ⚡ **Cached everywhere** | AI material is made once; editing one shot re-renders only that shot. Released takes are pinned. |
| 🎞️ **Title sequences** | 3D photo-card intros and outros with titles and a production card, CPU only. |
| ⚖️ **Judges** | Open-model judges for scripts, dialogue, music, clips and stills, plus blind critic rubrics. |
| 🔌 **MCP server** | Any AI agent (Claude Code, Claude Desktop, ...) can write, render, check and judge through 30 tools. |

<table>
<tr>
<td width="25%" valign="top">🔒 <b>Yours, on your machine</b><br><sub>No account, no credits, no uploads. Scripts, voices and footage never leave your PC.</sub></td>
<td width="25%" valign="top">📺 <b>Made for series</b><br><sub>A series bible, locked faces, reusable voices and a release cut with intro and outro.</sub></td>
<td width="25%" valign="top">✅ <b>Checked before you watch</b><br><sub>Review rounds are about story, not defects.</sub></td>
<td width="25%" valign="top">🔓 <b>Open where it counts</b><br><sub>Open-weight models, every licence in the <a href="docs/reference.md#models">model table</a>; Apache-2.0 code.</sub></td>
</tr>
</table>

### 🧭 How it works

```mermaid
flowchart LR
  A[series.yaml<br/>style, cast, voices] --> C
  B[episode spec<br/>or generator script] --> C[vf lint]
  C --> D[vf voices<br/>acted + checked takes]
  D --> E[vf keyframes<br/>first frames + cast lock]
  E --> F[clips<br/>image to video + QC re-rolls]
  F --> G[compositor<br/>camera, grade, captions, mix]
  G --> H[vf check<br/>quality gates]
  H --> I[vf cut<br/>intro + episode + outro]
```
Every stage is cached on disk, so a re-run only redoes what changed. Each AI stage runs in its own Python environment,
so a crash in one model never takes the build down.

---

## 🛠️ Commands

Full options for every command: [CLI reference](docs/cli.md) (or `vf help <command>`).

`<ep>` is an episode folder such as `series/demo/ep01` (or its `episode.yaml`). Every render command needs
`--formats`: `yt` (1920x1080), `short` (1080x1920), `yt4k` (3840x2160), or a list such as `yt,short`.

**✍️ Write and check** · [guide](docs/episodes.md)

| Command | What it does |
|---|---|
| `vf new <series> <ep> --no 1 --title "Pilot"` | write a new episode's generator script |
| `vf script-qa drafts/*.md --bible bible.md` | 12 yes/no craft questions against the series bible |
| `vf script-judge prompts` / `table` | rank 2-3 drafts with persona judges |
| `vf lint <ep>` | authoring mistakes that cause artifacts or late failures |

**🎬 Generate** · [guide](docs/episodes.md#generate-step-by-step)

| Command | What it does |
|---|---|
| `vf voices <ep>` | acted, transcribed, scored takes + timings |
| `vf keyframes <ep> --formats short` | first frames -> `out/keyframes_sheet.jpg` |
| `vf plan <ep> --formats short` | engine, device and ETA per shot for this machine |
| `vf run <ep> --formats short --allow-encode` | all of the above in one go (`--until cut` to finish) |
| `vf pick <ep> clip s03 2` · `vf pick <ep> reject s03 1001` | keep or reject a take |
| `vf tune <series>` | what 8+ picks teach the checks |

**🚀 Render, check, release** · [guide](docs/release.md)

| Command | What it does |
|---|---|
| `vf build <ep> --formats yt --preview` | half resolution, 30 fps |
| `vf build <ep> --formats yt,short` | final render to `<ep>/out/` (captions burned in) |
| `vf check <ep>` | quality gates; exit 1 = blocked |
| `vf cut <ep> --formats short` | intro + episode + outro + phone copy; pins the released takes |
| `vf archive <ep>/episode.yaml` | keep voice takes, refs, keyframes and the cast lock with the episode |

**⏳ Long jobs** · add `--detach` to `build`, `keyframes`, `voices`, `cut` or `run`

| Command | What it does |
|---|---|
| `vf status` | running and recent jobs, stage, GPU, temperatures |
| `vf logs <id> -f` · `vf wait <id>` | follow a log · block until the job ends |
| `vf stop <id>` · `vf restart` | stop (cache kept) · rerun a job a reboot killed |

**🧰 More**

| Command | What it does |
|---|---|
| `vf gui` | the whole pipeline in the browser at 127.0.0.1:8765 · [GUI](docs/gui.md) |
| `vf-mcp` | MCP server for AI agents (`pip install -e ".[mcp]"`) · [MCP](docs/mcp.md) |
| `vf judge script\|dialogue\|music\|clip\|image\|video ...` | open-model judges · [Judges](docs/judges.md) |
| `python -m vf.mograph render examples/titles/demo_titles.yaml` | title sequence · [Titles](docs/titles.md) |
| `vf setup` · `vf doctor` · `vf config set NAME VALUE` | machine scan · health check · settings |
| `vf styles` · `vf formats` | list styles and formats |

---

## 📚 Docs

| | Page | What's inside |
|---|---|---|
| 🧱 | [Series and episodes](docs/episodes.md) | series files, voices, genre, script checks, generating step by step, choosing takes |
| 🚀 | [Render, check, release](docs/release.md) | build, check, cut, release files, long jobs |
| 🖥️ | [GUI](docs/gui.md) | the browser app: episodes, checkpoints, jobs, setup |
| 🔌 | [MCP server](docs/mcp.md) | let an AI agent run the studio; tools; working with Claude Code |
| ⚖️ | [Judges](docs/judges.md) | open-model judges and blind critics |
| 🎞️ | [Title sequences](docs/titles.md) | 3D photo-card intros and outros |
| ⚙️ | [Setup](docs/setup.md) | install in detail, every setting, CPU-only machines, the thermal guard |
| 🗺️ | [Workflow](docs/workflow.md) | the ordered path from script to delivered video, with every gate |
| 📖 | [Reference](docs/reference.md) | episode fields, cast lock, camera, caching, quality gates, models and licences |
| ⌨️ | [CLI reference](docs/cli.md) | every `vf` command, sub-command and option (generated from `--help`) |
| 🧰 | [MCP tool reference](docs/mcp-tools.md) | every MCP tool and its parameters (generated from the server) |
| ⏱️ | [Benchmarks](docs/benchmarks.md) | measured speeds; `python tools/bench.py` measures your machine |
| 🧪 | [Lab notes](docs/lab-notes/) · [Changelog](CHANGELOG.md) | dated measurements, design history, changes by version |

<details>
<summary><b>⏱️ Timings</b> (RTX 4060 Laptop 8 GB at 55 W, 31 GB RAM, Windows 11; a desktop GPU is faster)</summary>

| Step | Time |
|---|---|
| key frame, Z-Image-Turbo INT8 (576x1024) | ~11-13 s |
| AI clip, Kandinsky 6 Lite, 5 s at 384x672 (`profile: k6`, as `vf new` writes it) | ~1.3 min (`hires: true` 480x864: ~4.3 min) |
| AI clip, LTX-2.5 distilled, 4 s at 384x704 (`gen: {engine: ltx}`) | ~50 s (first run downloads ~30 GB) |
| AI clip, Wan2.2-I2V-A14B, 480x832 (`gen: {engine: wan22}`) | ~5 min |
| AI clip, FastWan2.2-TI2V-5B, 2 s at 480x832, **CPU** (`gen: {engine: fastwan}`, 4 threads with AMX) | ~2.5 min |
| clip finishing: denoise, 60 fps frame generation, upscale (measured with older deblur + 4x settings) | ~30 s per clip |
| talking shot, InfiniteTalk (one 81-frame window) | ~5.5 min |
| music, ACE-Step 1.5 turbo | ~3.5 min model load, then ~11 s per 30 s of audio |
| compositor: 60 s at 1080p60, 16:9 + 9:16 | 41 s cold, ~6 s when cached |
| demo episode preview (60 s, 540x960), GPU + NVENC | 9 s |
| same, CPU only (NumPy + libx264): one job / `VF_RENDER_JOBS=4` | ~10.5 min / ~3.9 min |
| title sequence, `vf.mograph` (12 s at 1080x1920/60, CPU) | ~4 min |
| README showreel from scratch (15 s, 4 AI shots, 1080p60) | 14.4 min (+ ~4 min music, ~2 min key frames) |

</details>

<details>
<summary><b>📁 Repository layout</b></summary>

```text
vf/            pipeline: build, render, checks, cut, picks, heal, title sequences, MCP server; AI stages in vf/gen/
tools/         job runner, music, benches, helpers
styles/        style profiles
prompts/       episode-design prompt, judge rubrics (prompts/judges/)
series/        one folder per series (series/demo and series/showreel are in git)
examples/      title-sequence example
setup/         installer and package lists of the AI environments
docs/          guides, setup, workflow, reference, benchmarks, lab notes
.claude/       skills for Claude Code; .mcp.json registers the MCP server
```
Not in git: renders (`out/`), caches (`cache/`, `.vfcache/`), job logs, model weights and other media.
`CLAUDE.md` holds the rules every Claude Code session follows; put your own in `CLAUDE.local.md` (gitignored).

</details>

---

## 🎨 Styles and formats

Set `style:` per series or episode, or add your own to `styles/styles.yaml`. A style sets the prompt wording, colour
grade, motion timing and default camera. Risk = how likely small 8 GB models are to show artifacts in that look.

| Style | Look | 8 GB artifact risk |
|---|---|---|
| `anime` | Anime, high-speed dynamic tracking | 🔴 high |
| `neo_noir` | Neo-noir cinema: chiaroscuro, wet asphalt | 🟡 medium |
| `comic` | Comic book / graphic novel: inked outlines, halftone | 🟢 low |
| `realistic` | Hyper-realistic cinematic live action, anamorphic | 🔴 very high |
| `realistic_scenic` | Realistic without people: landscapes, space, vehicles, objects | 🟡 medium |
| `clay3d` | Modern 3D animation: clay render, soft ambient occlusion | 🟢 low |
| `isometric` | Isometric diorama: 45-degree tilt-shift miniature | 🟢 low |
| `cyberpunk` | Neon synthwave: chromatic aberration, laser trails | 🟡 medium |
| `ink_wash` | Traditional sumi-e: brush strokes, watercolour bleed | 🟢 very low |
| `papercraft` | 2.5D papercraft stop-motion: layered paper cut-outs | 🟢 very low |
| `pixel` | Retrowave pixel art: hi-fi pixel grid | 🟢 low |

| Format | Size | Use |
|---|---|---|
| `yt` | 1920x1080 | YouTube 16:9, burned-in subtitles |
| `short` | 1080x1920 | Shorts / Reels / TikTok 9:16, large word captions |
| `yt4k` | 3840x2160 | YouTube 4K |

---

## 💧 Watermark

Every render carries a small `hey24sheep.com/videoforge` mark in the bottom-right corner: about 18 px tall at 1080p,
60 % white, clear of the captions. Title sequences get the same mark.

> 🙏 **Please keep it on.** It is as small as it can be, and every video that carries it helps videoforge grow and
> stay maintained.

| Turn it off from | How |
|---|---|
| command line | `vf build ... --no-watermark` (also `vf cut` and `vf run`) |
| environment | `VF_WATERMARK=0` |
| series / episode | `watermark: false` in `series.yaml` or `episode.yaml` |
| MCP | `watermark: false` on `build`, `run_pipeline`, `release_cut`, `render_titles` |
| your own mark instead | `watermark: {text: "your.site", size: 0.017, opacity: 0.6, margin: 0.02}` (fractions of the short side) |

Renders with and without the mark are cached separately.

---

## ❓ FAQ

**Can I make AI videos without a paid API or a subscription?**<br>
Yes. Every model videoforge uses is open-weight and runs locally; weights download once, on first use. There are no
credits, keys or accounts. The licence of each model is in the [model table](docs/reference.md#models).

**Does it run on an 8 GB GPU? On a laptop? Without a GPU?**<br>
It is built for an 8 GB NVIDIA card (the showreel above was made on an 8 GB laptop GPU). Without an NVIDIA GPU,
compositing, captions, the audio mix, title sequences, voices and `fastwan` AI clips run on the CPU, more slowly;
key frames, the other clip engines, lip-sync and music need the GPU. See [GPU or CPU](#gpu-or-cpu-what-runs-where).

**Which formats does it make?**<br>
YouTube 16:9 (1920x1080), YouTube 4K (3840x2160) and vertical 9:16 (1080x1920) for YouTube Shorts, Instagram Reels
and TikTok, from one episode spec, with burned-in captions. Output is 60 fps by default.

**Which AI models does it use?**<br>
Kandinsky 6.0 Lite, LTX-2.5, Wan2.2 and FastWan2.2 for image-to-video; Z-Image-Turbo and FLUX.2 Klein for key frames
and the cast lock; Chatterbox, Qwen3-TTS and Kokoro for voices; MuseTalk, LatentSync and InfiniteTalk for talking
shots; ACE-Step for music; Qwen3-VL as the judge. Details: [docs/reference.md](docs/reference.md#models).

**How does it keep a character's face the same across shots?**<br>
A series `cast:` sheet holds reference images; each key frame is edited towards the face crops and checked with face
similarity, and re-rolled when it does not match. [docs/workflow.md](docs/workflow.md).

**Can an AI agent drive it?**<br>
Yes: `vf-mcp` is an MCP server with about 30 tools (write an episode, lint, build, check, judge, release), usable
from Claude Code, Claude Desktop or any MCP client. [docs/mcp.md](docs/mcp.md).

**How is it different from a node-graph tool or a cloud video app?**<br>
Node-graph tools generate single images or clips; cloud apps render on someone else's servers and charge per
second. videoforge is a whole production line for a series: script checks, acted and transcribed voices, locked
characters, clips with automatic quality gates and re-rolls, a virtual camera, grade, captions, mix, and a release cut
with intro and outro, all cached so an edit re-renders in minutes, on your own machine.

**Can I use the videos commercially?**<br>
The code is Apache-2.0. What you may do with the output depends on the licences of the models you use; the
[model table](docs/reference.md#models) lists each one. Every render carries a small corner mark by default
([Watermark](#-watermark)).

## 📜 License and notice

**Copyright 2026 hey24sheep (HTG Productions).** videoforge is free and open source under the
[Apache License 2.0](LICENSE): use it, change it, and sell what you make with it, for personal or commercial work.

**What we ask in return**
- If you share videoforge or a fork of it, the licence requires you to include the [LICENSE](LICENSE) and
  [NOTICE](NOTICE) files, keep the copyright notices, and mark the files you changed.
- Please also credit **videoforge by hey24sheep** with a link to
  [hey24sheep.com/videoforge](https://hey24sheep.com/videoforge). That part is our request, not a licence term.
- Keep the small corner mark on your videos if you can ([Watermark](#-watermark)). It is how people find the project.

**Support the project**
- ⭐ Star the repo, share what you make, report bugs and send pull requests.
- To sponsor or donate, get in touch through [hey24sheep.com](https://hey24sheep.com/videoforge).

**Good to know**
- videoforge is provided as is, without warranty (Apache 2.0, sections 7 and 8).
- AI models, tools and packages installed during setup keep their own licences; check each model card before
  commercial use. Every licence is listed in [docs/reference.md](docs/reference.md#models); LTX-2.5 has a revenue
  limit and Wan2GP may not be resold. The creative-writing skills in `.claude/skills/` are third-party, Apache-2.0.
- You are responsible for what you make with it. Don't clone a real person's face or voice without their consent.
- The videoforge name and logo (`branding/`) belong to hey24sheep and are not covered by the Apache licence
  (section 6): use them to credit or link to videoforge, not as the name or logo of your own product or fork. The
  logo's lettering is drawn from Chakra Petch (SIL Open Font License 1.1; see `branding/OFL-ChakraPetch.txt`).
  Other product and model names in these docs belong to their owners.

<div align="center">
<br>
<sub>Made with videoforge · <a href="https://hey24sheep.com/videoforge">hey24sheep.com/videoforge</a></sub>
</div>
