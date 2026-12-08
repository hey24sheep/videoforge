<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="branding/complete/videoforge-logo-dark.svg">
  <img src="branding/complete/videoforge-logo-light.svg" alt="videoforge" height="72">
</picture>

**Turn a script into finished, platform-ready episodes: YouTube 16:9 and Shorts / Reels 9:16.**
**Open-weight models, running on your own machine: an NVIDIA GPU or just the CPU ([what runs where](#gpu-or-cpu-what-runs-where)).**

For creators who make AI video series, with no paid APIs and no accounts.

![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![Platform](https://img.shields.io/badge/platform-Windows%20%C2%B7%20Linux%20%C2%B7%20macOS-0078D6)
![Runs on](https://img.shields.io/badge/runs%20on-NVIDIA%20GPU%20%7C%20CPU-76B900)
![Models](https://img.shields.io/badge/models-open%20%26%20local-8A2BE2)
![Formats](https://img.shields.io/badge/output-16%3A9%20%7C%209%3A16%20%7C%204K-E34F26)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

<a href="docs/media/showreel.mp4"><img src="docs/media/showreel.webp" width="820" alt="videoforge showreel: 15 seconds of AI science-fiction footage"></a>

<sub>Made end to end by videoforge on one 8 GB laptop GPU: script, AI shots, original music, grade and titles. Open-weight models, no stock footage. ▶ <a href="docs/media/showreel.mp4">Watch with sound</a> · spec: <a href="series/showreel/reel/episode.yaml">series/showreel/reel/episode.yaml</a></sub>

[Quickstart](#-quickstart) · [Features](#-features) · [How it works](#-how-it-works) ·
[Make an episode](#-series-and-episode-files) · [Release](#-render-check-release) · [GUI](#️-gui) ·
[MCP](#-mcp-server-let-an-ai-agent-run-the-studio) · [Timings](#️-timings) · [Docs](#-reference) ·
[License](#-license-attribution-and-support)

</div>

---

## ⚡ Quickstart

Your first video takes about 5 minutes on Windows with an NVIDIA GPU, and about 10 minutes on a CPU-only machine
(the demo render alone is ~4 minutes there).

### Windows with an NVIDIA GPU

**You need:** Windows 10/11, an NVIDIA GPU with 8 GB+ VRAM and driver 570 or newer, 32 GB RAM for the AI stages,
Python 3.12, git and ffmpeg. Missing a tool? Install all three, then open a new terminal:
```powershell
winget install Python.Python.3.12 Git.Git Gyan.FFmpeg
```

**1. Get it and install the `vf` command** (1-2 minutes):
```powershell
git clone https://github.com/hey24sheep/videoforge.git
cd videoforge
py -3.12 -m pip install -e ".[gpu]"
```
No NVIDIA GPU? Leave out `[gpu]`; renders then run on the CPU (the demo below: ~10.5 min, or ~4 min with
`VF_RENDER_JOBS=4`). Every command here works in PowerShell and in cmd.

**2. Check this machine**: what it can run, what is missing, and how to fix each problem:
```powershell
vf setup
```
If `vf` is not found, run `py -3.12 -m vf setup` instead (and the same form for every other command). pip puts
`vf` in Python's `Scripts` folder, which winget's Python leaves off the PATH.

**3. Make the first video.** The demo episode uses bundled pictures and music, no AI models (~10 s on the GPU):
```powershell
vf build series/demo/ep01 --formats short --preview
```
Open `series/demo/ep01/out/demo_episode_01_short_preview.mp4`. The demo has no voices, so the
`narrator ... no voice` warning is expected. Prefer a browser? Run `vf gui` (it keeps running until Ctrl+C).

**4. Install the AI stages** (voices, key frames, clips, music). One script sets up the AI environments, tool repos
and helper binaries in a folder you pick. Plan for 30-90 minutes and ~20 GB of downloads; model weights download on
first use, up to ~150 GB in total. Pick a drive with that much space, not OneDrive:
```powershell
powershell -ExecutionPolicy Bypass -File setup\install.ps1 -AiRoot C:\videoforge-ai
```
Open a new terminal and run `vf setup` again. `vf setup --apply` saves the settings it suggests to
`vf.config.json` (the AI folder it found, a VRAM cap on smaller cards); it never changes Windows settings.

**5. Make your own episode:**
```powershell
vf new myseries ep01 --no 1 --title "Pilot"
vf run series/myseries/ep01 --formats short --allow-encode
```
`vf new` writes a generator script to fill in (worked example:
[series/demo/ep02/ep02_gen.py](series/demo/ep02/ep02_gen.py)). `vf run` stops at the key-frame sheet so you can
review it; add `--until cut` for the finished video. The first run downloads models and needs ~20 GB of free RAM for
the text encoders. Manual install and every setting: [docs/setup.md](docs/setup.md).

### Linux / macOS, CPU only

Without an NVIDIA GPU, videoforge still renders, captions, mixes and releases episodes. You need Python 3.12+, git
and ffmpeg 6.1 or newer (`sudo apt install ffmpeg` on Ubuntu 24.04, or `brew install ffmpeg`).
```bash
git clone https://github.com/hey24sheep/videoforge.git
cd videoforge
python3.12 -m venv .venv && . .venv/bin/activate
pip install -e .                  # no [gpu] extra: CuPy needs an NVIDIA GPU
vf thermal                        # does a temperature sensor read?
# no sensor (common on macOS and cloud VMs)? turn the guard off for this machine, and watch the temperatures yourself:
#   vf config set VF_THERMAL 0 --force
VF_RENDER_JOBS=4 vf build series/demo/ep01 --formats short --preview
```
The thermal guard fails closed: with no sensor, a build (in the terminal or with `--detach`) stops at once with a
`FAIL` naming `VF_THERMAL=0`. The 60 s demo preview takes about 4 minutes with
`VF_RENDER_JOBS=4` (about 10.5 minutes with one job).

How to set up CPU voices and `fastwan` AI clips: [docs/setup.md: CPU only](docs/setup.md#cpu-only).

### GPU or CPU: what runs where

| Works on the CPU (slower) | Needs an NVIDIA GPU |
|---|---|
| `vf lint`, script tools, `vf gui`, title sequences (`vf.mograph`) | key frames (Z-Image, FLUX.2 Klein) and the cast lock |
| compositing, captions, audio mix: `vf build`, `vf cut`, `vf check --no-sync` (~10.5 s of work per video second on one job, ~3.9 s with `VF_RENDER_JOBS=4`) | the other clip engines (K6, LTX, Wan2.2 A14B, `fast` / `quality`) |
| AI clips with `gen: {engine: fastwan}` (FastWan2.2-TI2V-5B animates the shot's still: ~2.5 min per 2 s clip at 480x832 on 4 threads with AMX) | talking shots and lip-sync, the lip-sync check in `vf check` |
| voices (Chatterbox, Kokoro) in a CPU `tts` venv (Linux; on macOS the pinned CUDA torch wheels do not install) | music (ACE-Step), the Qwen3-VL judge |

On a CPU-only machine, give each AI shot its own still (`gen: {image: my_still.png, engine: fastwan, motion: ...}`),
because key frames need the GPU.

---

## ✨ Features

| | |
|---|---|
| 📝 **Script to screen** | Describe a series once in YAML, write each episode as a spec (or a small generator script) and build. |
| 🎭 **Consistent characters** | A cast sheet locks each character's face across every shot and episode, checked by face similarity. |
| 🗣️ **Acted voices** | Every line is acted several times, transcribed and scored; only a take that passes every gate is used. |
| 👄 **Talking shots** | Audio-driven acting with lip-sync; cut points are chosen so no mouth moves without a voice. |
| 🎥 **Film-like camera** | Eased dolly, pan, orbit and handheld moves, motion blur and 2.5D depth parallax (GPU; the CPU path moves the frame flat). |
| 🧪 **Quality gates** | Smears, jitter, frozen or black frames, lip-sync offset, floating props, loudness and safe-area text. Bad takes are re-made. |
| 🩹 **Self-healing builds** | Opt-in: small clip faults are fixed in place (stabilise, deflicker, regrade toward the key frame) within a time budget. |
| 📈 **Learns from your picks** | Keep or reject takes with `vf pick`; `vf tune` adjusts the checks to your taste, `vf plan` estimates time per shot. |
| ⚡ **Cached everywhere** | AI material is made once; editing one shot re-renders only that shot. `vf cut` pins the released AI clip takes, so a later QC or heal change cannot alter them. |
| 🎞️ **Title sequences** | 3D photo-card intros and outros with titles and a production card, CPU only. |
| ⚖️ **Judges** | Open-model judges for scripts, dialogue, music, clips and stills, plus blind critic rubrics. |
| 🔌 **MCP server** | Any AI agent (Claude Code, Claude Desktop, ...) can write, render, check and judge videos through 30 tools. |

**Why videoforge?**
- **Yours, on your machine.** No account, no credits, no uploads: scripts, voices and footage never leave your PC.
- **Made for series, not single clips.** A series bible, locked faces, reusable voices and a release cut with intro
  and outro.
- **Checked before you watch.** Review rounds are about story, not defects.
- **Open where it counts.** Open-weight models with every licence listed in the [model table](docs/reference.md#models),
  Apache-2.0 code.

---

## 🧭 How it works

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

Every stage is cached on disk, so a re-run only redoes what changed. Each AI stage runs in its own Python
environment and hands back files, so a crash in one model never takes the build down.

---

## 🧱 Series and episode files

### The series
```text
series/<series>/
  series.yaml        # style, look, fonts, captions, characters, voices, cast lock, intro/outro, release name
  cast/              # 1-3 reference images per character (cast lock)
  <ep>/              # one folder per episode: episode.yaml (or <ep>_gen.py), picks.yaml, out/
```
Start from `series/demo/series.yaml`. Characters go under `characters:` (prompts use `{key}`), faces under `cast:`.
Pick a look with `style:` ([styles](#-styles-and-formats)).

**Voices.** Each speaker gets a reference voice; every take is transcribed and re-made when words are dropped:
```yaml
voices:
  narrator: {ref: default}                               # Chatterbox's built-in speaker (male)
  host: {ref: "kokoro:af_heart"}                          # a synthetic voice: af_ = US female, bf_ = UK female
  caller: {ref: voices/caller.wav, exaggeration: 0.7}   # your own 5-15 s recording
```
`kokoro:<voice>` needs no recording: Kokoro-82M reads a short text once in that voice, the clip is cached, and
Chatterbox then speaks every line with it (the first letter of the voice name is its accent: `a` US, `b` UK English).
A recording path is looked up in the episode folder, then the series folder. Add `direct:` to a voice for acted takes
that must pass every gate. Use only synthetic or self-recorded voices; never clone a real person's voice without
consent.

**Genre.** `genre: "cozy mystery"` (episode, series or style; default "drama") sets what the script judges expect.

### The episode
`vf new <series> <ep> --no 1 --title "Pilot"` writes `series/<series>/<ep>/<ep>_gen.py`. Write the beats and lines
there; it times the shots from the real voice takes. To design shots with Claude, paste
[prompts/director.md](prompts/director.md) with your premise: it returns a shot list, dialogue and music cues as YAML.
Every field is in [docs/reference.md](docs/reference.md).

### Check the script before spending GPU time

| Tool | Use it for |
|---|---|
| `vf script-qa drafts/*.md --bible bible.md` | a quick local gate: 12 yes/no craft questions against the series bible |
| `vf script-judge prompts` + `vf script-judge table` | choosing between 2-3 drafts: persona judges (optional Claude subagents), drama 70 % + logic 30 %, ranked |
| `vf script-judge transcript` | judging what a viewer actually sees and hears in a built episode |
| `vf judge script` | any script outside an episode (reels, ads) |

```bash
vf script-judge prompts --premise P.md --entry A=a.md --entry B=b.md --out judge/   # one prompt per judge
vf script-judge table judge/                                                        # drama + logic score, ranking
```

The Claude critics are optional prompts for an AI agent session. The pipeline itself needs no account or paid API.
The full path with every gate: [docs/workflow.md](docs/workflow.md).

### Generate, step by step
A generator episode has no `episode.yaml` until it runs: `vf run series/<series>/<ep> --until lint` writes it.
```bash
vf lint      series/<series>/<ep>                    # authoring mistakes that cause artifacts or late failures
vf voices    series/<series>/<ep>                    # acted, transcribed, scored takes + timings
vf keyframes series/<series>/<ep> --formats short    # first frames -> out/keyframes_sheet.jpg
vf plan      series/<series>/<ep> --formats short    # engine, device and ETA per shot for this machine
```
Review `out/keyframes_sheet.jpg` before animating; pin a frame you like with `keyframe_seed:`. `vf plan` only
advises: copy a suggestion into the episode to use it. Or run it all at once:
`vf run series/<series>/<ep> --formats short --allow-encode --detach` (stops after the key frames; `--until cut`
goes on to the release). New prompts need `--allow-encode`, because the text encoders want ~20 GB of free RAM.

**Choose takes.** After a build, `out/clip_qc.json` lists every take each AI shot made. Keep or reject one:
```bash
vf pick series/<series>/<ep> clip s03 2                     # build with take 2 (or a seed): no re-rolls for s03
vf pick series/<series>/<ep> reject s03 1001 --why wobble   # never keep that take while another exists
vf tune series/<series>                                     # what 8+ picks teach; --apply writes tuning.yaml
```
Choices go to `<ep>/picks.yaml`; commit it with the episode. The GUI's "Use this take" and "Re-roll" do the same.
`vf tune` moves each check's weight or threshold by at most 25 % and also learns prompt words that keep failing
(`vf lint` warns about them) and each engine's re-roll rate (`vf plan` uses it).

---

## 🚀 Render, check, release

```bash
vf build series/<series>/<ep> --formats yt --preview   # half resolution, 30 fps
vf build series/<series>/<ep> --formats yt,short       # final
vf check series/<series>/<ep>                          # exit 1 = blocked
vf cut   series/<series>/<ep> --formats short          # intro + episode + outro + phone copy
```
- Outputs land in `series/<series>/<ep>/out/`. Captions are burned in: subtitles on 16:9, large word chunks on 9:16.
- Every render command needs `--formats`: `yt` (1920x1080), `short` (1080x1920), `yt4k` (3840x2160), or a list
  such as `yt,short`.
- `vf cut` writes one release file and one phone copy per format (`..._FULL.mp4` for `short`, `..._FULL_yt.mp4` for
  `yt`), and pins the released AI takes in `picks.yaml`
  so a later rebuild of that format gives the same episode.
- An episode argument may be the folder or its `episode.yaml`.

**Long jobs** survive a closed terminal with `--detach` (on `build`, `keyframes`, `voices`, `cut` and `run`):
```bash
vf build series/<series>/<ep> --formats short --detach   # prints the job id
vf status                                                # running and recent jobs, stage, GPU, temperatures
vf logs <id> -f                                          # follow a job's log (part of the id is enough)
vf wait <id>                                             # block until it ends (progress + ETA); exit code = result
vf stop <id>                                             # stop it (cached work is kept)
vf restart                                               # rerun a job a reboot or a closed session killed
```
`python tools/jobwatch.py watch --id <id>` waits for the next event (error, milestone, stall, end); agents use it.

---

## 🖥️ GUI

```bash
vf gui                     # opens http://127.0.0.1:8765 (--port N, --no-open)
```
The same pipeline in the browser. It runs the same `vf` commands and background jobs, so the terminal, the GUI and an
MCP agent always see the same state.

- **Episodes:** every series and episode, and a form for a new one.
- **Episode:** each step as a checkpoint (Generate, Lint, Voices, Keyframes, Preview, Final, Check, Release) with its
  state (not run, running with progress and ETA, done, out of date, failed, blocked) and preview: lint findings,
  voice takes, the key-frame sheet, a player per format, the check gates. "Continue" moves to the next checkpoint.
- **Jobs:** progress, live log, Stop and Restart.
- **Setup:** the `vf setup` machine scan with suggested settings and an Apply button, `vf doctor`, temperatures and
  every `VF_*` setting. The scan only reads (no network, at most 20 s); Apply never touches the thermal limits or the
  watermark, and keeps `vf.config.json.bak`.

Formats are chosen on every render (nothing is pre-ticked), one GPU job runs at a time, text encoders load only
when you tick "Allow text encoders", the watermark stays on unless you untick it, and the page listens on
127.0.0.1 only.

---

## 🔌 MCP server: let an AI agent run the studio

videoforge ships a [Model Context Protocol](https://modelcontextprotocol.io) server. Describe the video you want; the
agent writes the episode, shows you the key frames, builds and checks it.

```bash
py -3.12 -m pip install -e ".[mcp]"      # adds the MCP SDK and the `vf-mcp` command
```
- **Claude Code:** open the repo; `.mcp.json` registers the server (approve it once).
- **Claude Desktop and other clients:** add `{ "mcpServers": { "videoforge": { "command": "vf-mcp" } } }` to the
  client's MCP config.
- **Remote agent:** `python -m vf.mcp_server --http 8766` serves streamable HTTP on 127.0.0.1; expose it through
  your own tunnel and auth.

| Group | Tools |
|---|---|
| discover | `doctor`, `list_styles`, `list_formats`, `list_series`, `read_file` |
| author | `write_file` (series/ and examples/ only, YAML validated), `new_episode`, `lint` |
| render (GPU jobs) | `voices`, `keyframes`, `build`, `run_pipeline`, `check`, `release_cut`, `render_titles` |
| after the build | `framecheck`, `archive` |
| jobs | `job_status`, `job_log`, `job_stop`, `job_restart` |
| judge | `judge_music`, `judge_clip`, `judge_script`, `judge_dialogue`, `critic_prompts`, `critic_table`, `script_transcript`, `script_judge_prompts`, `script_judge_table` |

Resources: `videoforge://docs/readme`, `videoforge://docs/workflow`, `videoforge://docs/reference`,
`videoforge://styles`. The prompt `make_video(idea, seconds)` starts the whole flow and asks you for the formats.

GPU tools return a job id at once and keep running if the client disconnects; the agent polls `job_status`. One GPU
job runs at a time: a second is refused with the running job's id. Render tools need `formats`, and text encoders
load only with `allow_encode=True`. Quick tools answer `{ok, exit, output}` (exit 1 = a gate failed, 2 = a usage
problem); a failed call answers `{ok: false, error, hint}`. Paths cannot leave the repo.
Try: *"Make a 15-second 16:9 video of a lighthouse in a storm, realistic style. Show me the key frames before you
build."*

---

## ⚖️ Judges

Every check is an open model, or an optional blind Claude critic with a fixed rubric:

| Command | Judges | Model |
|---|---|---|
| `vf judge script a.md b.md [--context ctx.md] [--ref approved.md]` | hook, stakes, reveal, tension, dialogue, ending (12 yes/no) | Qwen3.5-9B |
| `vf judge dialogue take*.wav --text "line" [--direction "quiet, tired"]` | words heard, word error rate, same voice across takes, acting | faster-whisper, ECAPA, Step-Audio-2-mini |
| `vf judge music a.wav b.wav --target "brief" [--key]` | match to the brief, loudness curve, key / bpm | CLAP, ACE-Step LM |
| `vf judge clip shot.mp4 --q "Is there a person?=no"` | yes/no questions and a description of what happens | Qwen3-VL (GPU) |
| `vf judge image still.png --q "..."` | the same, on one picture | Qwen3-VL (GPU) |
| `vf judge video episode.yaml [--video cut.mp4]` | brightness dips, frozen frames, lip-sync, loudness | `vf check` |

**Blind critics** (rubrics in `prompts/judges/`):
```bash
vf judge critics script --entry v1=a.md --entry v2=b.md --context brief.md --out judge/
# run one fresh Claude subagent per judge/<critic>.prompt.txt, save replies as judge/<critic>.answer.md
vf judge table judge/          # per-entry mean over critics and criteria, plus the lowest criterion
```
Entries are relabelled A, B, C in a different order for each critic, and the score is derived from the criteria.

---

## 🎞️ Title sequences (intro / outro)

`vf/mograph.py` renders motion-graphics titles: photos and documents as cards floating in 3D, a drifting camera,
depth fog, dust and grain, two-line titles, a cut-out figure and a production card. It runs on the CPU.
```bash
python -m vf.mograph render examples/titles/demo_titles.yaml
```
Copy `examples/titles/demo_titles.yaml` and change the cards, titles, `house:` card, `watermark:` and `music:`. Every field is
described at the top of `vf/mograph.py`. On a machine with only the title tool: `pip install numpy
opencv-python-headless pillow pyyaml` and ffmpeg.

---

## 💧 Watermark

Every video videoforge renders carries a small `hey24sheep.com/videoforge` mark in the bottom-right corner: about
18 px tall at 1080p, 60 % white, clear of the captions. Title sequences get the same mark.

> 🙏 **Please keep it on.** It is as small as it can be, and every video that carries it helps videoforge grow and
> stay maintained.

If you must turn it off:

| Where | How |
|---|---|
| command line | `vf build ... --no-watermark` (also `vf cut` and `vf run`) |
| environment | `VF_WATERMARK=0` |
| series / episode | `watermark: false` in `series.yaml` or `episode.yaml` |
| MCP | `watermark: false` on `build`, `run_pipeline`, `release_cut`, `render_titles` |

Your own mark instead: `watermark: {text: "your.site", size: 0.017, opacity: 0.6, margin: 0.02}` (fractions of the
frame's short side). Renders with and without the mark are cached separately.

---

## 🎨 Styles and formats

Set `style:` per series or episode, or add your own to `styles/styles.yaml`. A style sets the prompt wording, colour
grade, motion timing and default camera. The risk column says how likely small 8 GB models are to show artifacts in
that look. `vf styles` lists them.

| Style | Look | 8 GB artifact risk |
|---|---|---|
| `anime` | Anime, high-speed dynamic tracking | high |
| `neo_noir` | Neo-noir cinema: chiaroscuro, wet asphalt | medium |
| `comic` | Comic book / graphic novel: inked outlines, halftone | low |
| `realistic` | Hyper-realistic cinematic live action, anamorphic | very high |
| `realistic_scenic` | Realistic without people: landscapes, space, vehicles, objects | medium |
| `clay3d` | Modern 3D animation: clay render, soft ambient occlusion | low |
| `isometric` | Isometric diorama: 45-degree tilt-shift miniature | low |
| `cyberpunk` | Neon synthwave: chromatic aberration, laser trails | medium |
| `ink_wash` | Traditional sumi-e: brush strokes, watercolour bleed | very low |
| `papercraft` | 2.5D papercraft stop-motion: layered paper cut-outs | very low |
| `pixel` | Retrowave pixel art: hi-fi pixel grid | low |

Formats (`vf formats`): `yt` 1920x1080, `short` 1080x1920, `yt4k` 3840x2160.

---

## ⏱️ Timings

Measured on one laptop: RTX 4060 Laptop 8 GB (55 W), 31 GB RAM, Windows 11. A desktop GPU is faster. More in
[docs/benchmarks.md](docs/benchmarks.md); `python tools/bench.py` measures your machine.

| Step | Time |
|---|---|
| key frame, Z-Image-Turbo INT8 (576x1024) | ~11-13 s |
| AI clip, Kandinsky 6 Lite, 5 s at 384x672 (default `k6`) | ~1.3 min (`hires: true` 480x864: ~4.3 min) |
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

---

## ☁️ Cloud and CPU-only machines

A machine without the NVIDIA GPU and the model weights can still do most of the work; the table in
[GPU or CPU: what runs where](#gpu-or-cpu-what-runs-where) lists what. In `vf gui`, the steps that need the GPU fail
with their reason. Work in the cloud, push, pull on the GPU machine and build there. A cloud agent can also drive the GPU machine through
the [MCP server](#-mcp-server-let-an-ai-agent-run-the-studio) (`--http`, behind your own tunnel and auth).

---

## 🤖 Working with Claude Code

- `CLAUDE.md`: the rules every session follows (cache keys, files not to edit, workflow gates, model limits).
- `CLAUDE.local.md` (gitignored): your own rules; Claude Code reads it next to `CLAUDE.md`.
- `.claude/skills/`: skills for script doctoring, story planning and review, and writing craft (the story and
  writing skills are third-party, Apache-2.0).
- `.mcp.json`: registers the MCP server, so Claude calls `build`, `keyframes`, `judge_*` and the other tools directly.

---

## 📚 Reference

| Topic | Where |
|---|---|
| Install in detail, every setting, CPU-only machines, the thermal guard | [docs/setup.md](docs/setup.md) |
| The ordered path from script to delivered video, with every gate | [docs/workflow.md](docs/workflow.md) |
| Episode fields, cast lock, camera, caching, quality gates, models and licences | [docs/reference.md](docs/reference.md) |
| Measured speeds | [docs/benchmarks.md](docs/benchmarks.md) |
| Lab notes: dated measurements and design history | [docs/lab-notes/](docs/lab-notes/) |
| Changes by version | [CHANGELOG.md](CHANGELOG.md) |

### Repository layout
```text
vf/            pipeline: build, render, checks, cut, picks, heal, title sequences, MCP server; AI stages in vf/gen/
tools/         job runner, music, benches, helpers
styles/        style profiles
prompts/       episode-design prompt, judge rubrics (prompts/judges/)
series/        one folder per series (series/demo and series/showreel are in git)
examples/      title-sequence example
setup/         installer and package lists of the AI environments
docs/          setup, workflow, reference, benchmarks, lab notes
.claude/       skills for Claude Code; .mcp.json registers the MCP server
```
Not in git: renders (`out/`), caches (`cache/`, `.vfcache/`), job logs, model weights and other media.

---

## 📜 License, attribution and support

**Copyright 2026 hey24sheep (HTG Productions).** videoforge is free and open source under the
[Apache License 2.0](LICENSE): use it, change it, and sell what you make with it, for personal or commercial work.

**What we ask in return**
- If you share videoforge or a fork of it, the licence requires you to include the [LICENSE](LICENSE) and
  [NOTICE](NOTICE) files, keep the copyright notices, and mark the files you changed.
- Please also credit **videoforge by hey24sheep** with a link to
  [hey24sheep.com/videoforge](https://hey24sheep.com/videoforge). That part is our request, not a licence term.
- Keep the small corner mark on your videos if you can ([Watermark](#-watermark)). It is how people find the project.

**Support the project**
- Star the repo, share what you make, report bugs and send pull requests.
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
