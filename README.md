<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="branding/complete/videoforge-logo-dark.svg">
  <img src="branding/complete/videoforge-logo-light.svg" alt="videoforge" height="72">
</picture>

**Turn a script into finished, platform-ready episodes: YouTube 16:9 and Shorts / Reels 9:16.**
**Open-weight models, running on your own GPU.**

For creators who make AI video series on one 8 GB NVIDIA card, with no paid APIs.

![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![Platform](https://img.shields.io/badge/platform-Windows%2010%2F11%20%C2%B7%20Linux%2FmacOS%20(CPU%20render)-0078D6?logo=windows&logoColor=white)
![GPU](https://img.shields.io/badge/GPU-NVIDIA%208%20GB-76B900?logo=nvidia&logoColor=white)
![Models](https://img.shields.io/badge/models-open%20%26%20local-8A2BE2)
![Formats](https://img.shields.io/badge/output-16%3A9%20%7C%209%3A16%20%7C%204K-E34F26)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

<a href="docs/media/showreel.mp4"><img src="docs/media/showreel.webp" width="820" alt="videoforge showreel: 15 seconds of AI science-fiction footage"></a>

<sub>Made end to end by videoforge on one 8 GB laptop GPU: script, AI shots, original music, grade and titles. Open-weight models, no stock footage. ▶ <a href="docs/media/showreel.mp4">Watch with sound</a> · spec: <a href="series/showreel/reel/episode.yaml">series/showreel/reel/episode.yaml</a></sub>

[Quickstart](#-quickstart) · [Features](#-features) · [Why](#-why-videoforge) · [Setup](docs/setup.md) · [Create](#-create-a-series-and-an-episode) ·
[Release](#-render-check-release) · [GUI](#️-gui) · [MCP](#-mcp-server-let-an-ai-agent-run-the-studio) ·
[Reference](#-reference) · [License](#-license-attribution-and-support)

</div>

---

## ⚡ Quickstart

First video: about 5 minutes on Windows with an NVIDIA GPU (install 1-2 min, demo ~10 s); about 15 minutes on a
CPU-only machine with 4 threads, most of it the demo render ([Linux / macOS, CPU only](#linux--macos-cpu-only)).

### Windows with an NVIDIA GPU

**You need:** Windows 10/11, an NVIDIA GPU with 8 GB+ VRAM and a recent driver (570 or newer), 32 GB RAM for the AI
stages, Python 3.12, git and ffmpeg.
Missing a tool? Install all three in one line, then open a new terminal:
```powershell
winget install Python.Python.3.12 Git.Git Gyan.FFmpeg
```
Not on Windows? See [Linux / macOS, CPU only](#linux--macos-cpu-only) below. Windows without an NVIDIA GPU: the same
steps with `py -3.12 -m pip install -e .` (no `[gpu]`); the demo then renders on the CPU (~12 min).
Every command below works in PowerShell and in cmd.

**1. Get it**
```powershell
git clone https://github.com/hey24sheep/videoforge.git
cd videoforge
```

**2. Install the `vf` command** (1-2 minutes):
```powershell
py -3.12 -m pip install -e ".[gpu]"
```

**3. Check this machine**: what it can run, what is missing, and the fix for each problem:
```powershell
vf setup
```
If `vf` is not found (pip puts it in Python's `Scripts` folder, which winget's Python leaves off the PATH), run
`.\vf setup` from the repo folder, or `py -3.12 -m vf setup`, and the same form for every other command.

**4. First video**: the demo episode uses bundled media and no AI models (~10 s on the GPU):
```powershell
vf build series/demo/ep01 --formats short --preview
```
Open `series/demo/ep01/out/demo_episode_01_short_preview.mp4` (a half-size preview). The demo is pictures, captions
and music only, so the `narrator ... no voice` warning is expected. Prefer the browser? `vf gui`
shows every step with its preview; it keeps running until you press Ctrl+C.

**Then, for AI generation** (voices, key frames, clips, music): one installer sets up the AI environments, tool repos
and helper binaries in a folder you pick. Plan for 30-90 minutes and ~20 GB of downloads (mostly PyTorch); model
weights come later, on first use, up to ~150 GB in total. Use a folder on a drive with that much space, not OneDrive:
```powershell
powershell -ExecutionPolicy Bypass -File setup\install.ps1 -AiRoot C:\videoforge-ai
```
Open a new terminal and run `vf setup` again. `vf setup --apply` saves the settings it suggests to `vf.config.json`
(the AI folder it found, a VRAM cap on smaller cards); it never changes Windows settings.

**Make your own episode:** `vf new <series> <ep> --no 1 --title "Pilot"`, write the beats (worked example:
[series/demo/ep02/ep02_gen.py](series/demo/ep02/ep02_gen.py)), then
`vf run series/<series>/<ep> --formats short --allow-encode`. It stops at the key-frame sheet for your review; add
`--until cut` for the finished video. The first run downloads models and needs ~20 GB of free RAM for the text
encoders. Manual install, every setting and the thermal guard: [docs/setup.md](docs/setup.md).

### Linux / macOS, CPU only

Without an NVIDIA GPU videoforge renders, captions, mixes and releases episodes from finished media; the compositor
runs on NumPy instead of CUDA and encodes with libx264. You need Python 3.12+, git and ffmpeg 7+
(`sudo apt install ffmpeg`, `brew install ffmpeg`).
```bash
git clone https://github.com/hey24sheep/videoforge.git
cd videoforge
python3.12 -m venv .venv && . .venv/bin/activate
pip install -e .                  # no [gpu] extra: CuPy needs an NVIDIA GPU
vf thermal                        # does any temperature sensor read?
vf build series/demo/ep01 --formats short --preview
```
The 60 s demo preview takes about 11-12 minutes on 4 CPU threads (about 10 s on an 8 GB laptop GPU). The demo uses
bundled media only, so it needs no AI models.

**No temperature sensor?** The thermal guard fails closed: a job waits until a sensor reads. On Linux it reads the
CPU temperature (psutil, else `/sys/class/thermal`); macOS without nvidia-smi has no reader, and many cloud VMs expose
no sensor at all, so the build waits for ever. Turn the guard off for that machine with
`vf config set VF_THERMAL 0 --force` (or for one run: `VF_THERMAL=0 vf build ...`), and keep an eye on the
temperatures yourself. `VF_RENDER_JOBS=4` renders four shots at once (the CPU compositor keeps about one thread busy
per shot).

| Works on the CPU | Needs an NVIDIA GPU |
|---|---|
| `vf lint`, script tools, `vf gui`, title sequences (`vf.mograph`) | key frames (Z-Image, FLUX.2 Klein), talking shots, lip-sync |
| AI clips with `gen: {engine: fastwan}` (FastWan2.2-TI2V-5B, animates the shot's `image:` or `keyframe:` still, ~2.5 min per 2 s clip at 480x832 on 4 threads with AMX) | the other clip engines (K6, LTX, Wan A14B) |
| compositing, captions, audio mix, `vf build`, `vf cut`, `vf check --no-sync` (slow) | music (ACE-Step), the Qwen3-VL judge |
| voices (Chatterbox, Kokoro refs) in the `tts` venv, slowly (Linux; on macOS the pinned CUDA torch wheels do not install) | |

For voices, create the `tts` venv as in [docs/setup.md](docs/setup.md#3-create-the-ai-environments); vf finds
`<AI_ROOT>/tools/envs/<name>/bin/python` on Linux and macOS (`VF_TTS_PYTHON` and `VF_GEN_PYTHON` override it).
For `fastwan` clips, a CPU `gen` venv (the model, ~23 GB, downloads on first use):
```bash
python3.12 -m venv <AI_ROOT>/tools/envs/gen
<AI_ROOT>/tools/envs/gen/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
<AI_ROOT>/tools/envs/gen/bin/pip install diffusers transformers accelerate sentencepiece ftfy pillow psutil opencv-python-headless
```
Key frames still need the GPU: on a CPU machine give each AI shot its own still (`gen: {image: my_still.png,
engine: fastwan, motion: ...}`) and `fastwan` animates it.

---

## ✨ Features

| | |
|---|---|
| 🔌 **MCP server** | Any AI agent (Claude Code, Claude Desktop, ...) can write, render, check and judge videos through 30 tools. |
| 📝 **Script to screen** | Describe a series once in YAML, write each episode as a spec (or a small generator script) and build. |
| 🎭 **Consistent characters** | A cast sheet locks each character's face across every shot and episode, checked by face similarity. |
| 🗣️ **Acted voices** | Every line is acted several times, transcribed and scored; only a take that passes every gate is used. |
| 👄 **Talking shots** | Audio-driven acting with lip-sync; cut points are chosen so no mouth moves without a voice. |
| 🎥 **Film-like camera** | Eased dolly, pan, orbit and handheld moves, motion blur and 2.5D depth parallax in the compositor (GPU path; the CPU fallback moves the frame flat). |
| 🧪 **Automatic quality gates** | Smears, jitter, frozen or black frames, lip-sync offset, floating props, loudness and safe-area text. |
| ⚡ **Cached everywhere** | AI material is made once; editing one shot re-renders only that shot (a 60 s episode: both formats in 41 s cold, ~6 s after a one-shot edit). |
| 🎞️ **Title sequences** | 3D photo-card intros and outros with titles, a production card and a watermark, CPU only. |
| ⚖️ **Judges** | Open-model judges for scripts, dialogue, music, clips and stills, plus blind critic rubrics: `vf judge`. |
| 📦 **Release cut** | Intro + episode + outro joined, checked and exported, plus a phone-size copy. |

---

## 💡 Why videoforge

- **Yours, on your machine.** No account, no credits, no uploads: scripts, voices and footage never leave your PC.
- **Made for series, not single clips.** A series bible, locked cast faces, reusable voices, cached episodes and a
  release cut with intro and outro.
- **Checks before you watch.** Automatic gates catch artifacts, lip-sync drift and loudness problems, and redo bad
  takes, so a review round is about story, not defects.
- **Open where it counts.** Open-weight models with every licence listed in the [model table](docs/reference.md#models),
  Apache-2.0 code, and an MCP server so any AI agent can drive it.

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

Each stage is cached on disk, so a re-run only redoes what changed. Each AI stage runs in its own Python
environment and hands back files, so a crash in one model never takes the build down.

---

## 🎨 Supported styles

Pick a style per series or per episode (`style:`), or add your own to `styles/styles.yaml`. Each style sets the prompt
wording, the colour grade, the motion timing and the default camera. The risk column says how likely small 8 GB models
are to produce visible artifacts in that look. List them any time with `vf styles`.

| Style | Look | 8 GB artifact risk |
|---|---|---|
| `anime` | Anime, high-speed dynamic tracking | high |
| `neo_noir` | Neo-noir cinema: chiaroscuro, wet asphalt | medium |
| `comic` | Comic book / graphic novel: inked outlines, halftone | low |
| `realistic` | Hyper-realistic cinematic live action, anamorphic | very high |
| `realistic_scenic` | Realistic without people words: landscapes, space, vehicles, objects | medium |
| `clay3d` | Modern 3D animation: clay render, soft ambient occlusion | low |
| `isometric` | Isometric diorama: 45-degree tilt-shift miniature | low |
| `cyberpunk` | Neon synthwave: chromatic aberration, laser trails | medium |
| `ink_wash` | Traditional sumi-e: brush strokes, watercolour bleed | very low |
| `papercraft` | 2.5D papercraft stop-motion: layered paper cut-outs | very low |
| `pixel` | Retrowave pixel art: hi-fi pixel grid | low |

Output formats (`vf formats`): `yt` 1920x1080, `short` 1080x1920, `yt4k` 3840x2160.

---

## 🧱 Create a series and an episode

### 1. The series
```text
series/<series>/
  series.yaml        # style, look, fonts, captions, characters, voices, cast lock, intro/outro, release name
  cast/              # 1-3 reference images per character (cast lock)
  <ep>/              # one folder per episode
```
Start from `series/demo/series.yaml`. Characters go under `characters:` (prompts use `{key}`), faces under `cast:`.

#### Voices
Each speaker in `voices:` gets a reference voice that Chatterbox speaks with; every take is transcribed and re-made
when words are dropped or garbled.
```yaml
voices:
  narrator: {ref: default}             # Chatterbox's built-in speaker (male)
  host: {ref: "kokoro:af_heart"}       # a synthetic reference spoken by Kokoro-82M: af_heart US female, bf_emma UK female
  caller: {ref: voices/caller.wav, exaggeration: 0.7}   # your own 5-15 s recording (episode folder, then series folder)
```
`kokoro:<voice>` needs no recording: Kokoro reads a short text once in that voice, the clip is cached, and Chatterbox
then speaks every line with it. The first letter of the voice name is its accent (`a` US, `b` UK English). Add
`direct:` to a voice for acted takes that must pass every gate (vf/voicedir.py). Use only synthetic or self-recorded
references; never clone a real person's voice without consent.

#### Genre
`genre:` names the genre the script and review judges assume (the personas of `vf script-judge prompts`, the rubric of
`vf script-qa` and `vf judge script`, the director vote in `vf.qa`). The first one set wins: the episode's
`genre:`, the series', the style profile's (`neo_noir` gives "neo-noir"), else "drama". `--genre` on `vf script-qa`,
`vf judge script` and `vf script-judge prompts` overrides it for one run.
```yaml
genre: "cozy mystery"                  # series.yaml or episode.yaml
```

### 2. The episode
```bash
vf new <series> <ep> --no 1 --title "Pilot"      # scaffolds series/<series>/<ep>/<ep>_gen.py
```
Write the beats and lines in the generator script; it lays out shot lengths and line timings from the real voice
takes. To design shots with Claude, paste `prompts/director.md` with your premise: it returns a shot list, dialogue
with delivery notes, and music and sound cues as YAML. Every field is in [docs/reference.md](docs/reference.md).

### 3. Check the script before spending GPU time
Which scorer when:

| Tool | Use it for | Needs |
|---|---|---|
| `vf script-qa` | a quick local gate on drafts against the series bible (12 yes/no craft questions) | gen venv |
| `vf script-judge prompts` + `table` | choosing between 2-3 drafts: persona judges, drama 70 % + logic 30 %, ranked | Claude subagents (optional) |
| `vf script-judge transcript` | what a viewer actually sees and hears in a built episode, to judge the real cut | a build |
| `vf judge script` / `vf judge critics script` | any script outside an episode (reels, ads), same rubric family | gen venv / Claude (optional) |

The Claude critics are optional. They are prompts for an AI agent session (Claude Code or another agent) to run, and
only for judging scripts and cuts; the pipeline itself needs no account and no paid API, and `vf script-qa`,
`vf judge script` and every gate in `vf check` run on local open models.
```bash
vf script-qa drafts/*.md --bible series/<series>/bible.md                 # local model rubric
vf script-judge prompts --premise P.md --entry A=a.md --entry B=b.md --out judge/
vf script-judge table judge/                                              # drama + logic score, ranking
```

### 4. Generate, step by step (each step is cached)
```bash
vf lint      series/<series>/<ep>/episode.yaml                  # authoring mistakes that cause artifacts
vf voices    series/<series>/<ep>/episode.yaml                  # acted, transcribed, scored takes + timings
vf keyframes series/<series>/<ep>/episode.yaml --formats short  # first frames -> out/keyframes_sheet.jpg
vf plan      series/<series>/<ep>/episode.yaml --formats short  # engine, hires, device, ETA per shot -> plan.yaml
```
`vf plan` is advice for this machine: it reads the hardware tier (`vf doctor` shows it: `cpu`, `gpu8`, `gpu12`,
`gpu16`, `gpu24`), suggests an engine and `hires` only where the episode sets none, names no engine the machine cannot
run, and estimates the time left from what is already cached. Builds do not read `plan.yaml` yet: copy a suggestion
into the episode to use it. `VF_TIER` (or a series/episode `tier:` key) lowers the tier, never above what the probe
finds.
Review `out/keyframes_sheet.jpg` before animating; pin a frame you like with `keyframe_seed:`. Or run the whole
path in one go: `vf run series/<series>/<ep>/<ep>_gen.py --formats short --detach` (it stops after the key frames;
`--until cut` goes on to the release). New or changed prompts need `--allow-encode` (the text encoders want ~20 GB of
free RAM, so a run stops early and says so without it).
Keep a voice take or re-roll one shot's key frame with `vf pick` (or the GUI's "Use this take" / "Re-roll"); the
choices go to `<ep>/picks.yaml`, so commit it with the episode. After a build, every AI shot lists the takes it made in
`out/clip_qc.json` (`candidates`: seed, engine, QC score, judge verdict, cast score, smart-check notes):
```bash
vf pick series/<series>/<ep> clip s03 2                  # build with take 2 (or a seed): no QC re-rolls for s03
vf pick series/<series>/<ep> reject s03 1001 --why wobble   # never keep that take while another exists
vf tune series/<series>            # what your picks teach (8+ picks); --apply writes tuning.yaml, --reset deletes it
```
`vf tune` moves the judge/cast ranking weights, the smart-check thresholds and the fix order by at most 25 % of each
default and writes `series/<series>/tuning.yaml` (commit it); builds read only that file. From the takes your builds
made it also learns prompt words that keep failing (`vf lint` warns about them) and each engine's re-roll rate
(`vf plan` estimates).

---

## 🚀 Render, check, release

```bash
vf build series/<series>/<ep>/episode.yaml --formats yt --preview   # half resolution, 30 fps
vf build series/<series>/<ep>/episode.yaml --formats yt,short       # final
vf check series/<series>/<ep>/episode.yaml                          # exit 1 = blocked
vf cut series/<series>/<ep>/episode.yaml --formats short            # intro + episode + outro + phone copy
```
Outputs land in `series/<series>/<ep>/out/`. Captions are burned in: subtitles on 16:9, large word chunks on 9:16.
Every render command asks for `--formats` (`yt`, `short`, `yt4k`, or a comma list such as `yt,short`) and checks it
before any work starts. `vf cut` writes one release file and one phone copy per format (`..._FULL.mp4` for `short`,
`..._FULL_yt.mp4` for `yt`). Any episode argument may be the `episode.yaml` or its folder.

**Long jobs** survive a closed terminal with `--detach` (on `build`, `keyframes`, `voices`, `cut` and `run`): the job
runs under the thermal guard and is resumable.
```bash
vf build series/<series>/<ep> --formats short --detach   # prints the job id
vf status                                                # running and recent jobs, stage, GPU, temperatures
vf logs <id or part of it> -f                            # follow a job's log
vf wait <id>                                             # block until it ends (progress + eta; exit code = result)
vf stop <id>                                             # stop it (cached work is kept)
vf restart                                               # rerun a job a reboot or a closed session killed
```
`python tools/jobwatch.py watch --id <id>` waits for the next event (error, milestone, stall, end); agents use it.

---

## 🖥️ GUI

```bash
vf gui                     # opens http://127.0.0.1:8765 (--port N, --no-open)
```
The same pipeline in the browser, for people who prefer clicking to typing. It runs the same `vf` commands and the
same background jobs as `--detach`, so the terminal, the GUI and an MCP agent always see the same state.

- **Episodes:** every series and episode, and a form for a new one (`vf new`).
- **Episode:** the path as checkpoints: Generate (if there is a `_gen.py`), Lint, Voices, Keyframes, Preview render,
  Final render, Check, Release cut. Each shows its state (not run, running with progress and ETA, done, out of date,
  failed, blocked) and its preview: lint findings, the voice takes with players, the zoomable keyframe sheet, a video
  player per format, the check gates, the release files. "Continue" moves to the next checkpoint.
- **Jobs:** running and recent jobs with progress, the live log, Stop and Restart.
- **Setup:** a machine scan (`vf setup`: GPU, RAM, CPU, disk, what this machine can run with the reason and fix, the AI
  folders it found, suggested settings with an Apply button), `vf doctor`'s checks, temperatures, and every `VF_*` setting.
  The scan only reads; it looks for AI folders in likely places (no network, removable or cloud-sync folders, no links)
  and stops after 20 s. Apply never touches the thermal limits or the watermark, and keeps vf.config.json.bak.

The rules stay: formats are chosen on every render (nothing is pre-ticked), one GPU job at a time, text encoders only
when you tick "Allow text encoders", the watermark stays on unless you untick it. The page listens on 127.0.0.1 only.

---

## 💧 Watermark

Every video videoforge renders carries a small `hey24sheep.com/videoforge` mark in the bottom-right corner: about
18 px tall at 1080p, 60 % white, out of the way of captions. Title sequences made with `vf.mograph` get the same mark.

> 🙏 **Please keep it on.** It is as small as it can be, and every video that carries it helps videoforge grow and
> stay maintained.

If you must turn it off:

| Where | How |
|---|---|
| command line | `vf build ... --no-watermark` (also `vf cut` and `vf run`) |
| environment | `VF_WATERMARK=0` |
| series / episode | `watermark: false` in `series.yaml` or `episode.yaml` |
| MCP | `watermark: false` on `build`, `run_pipeline`, `release_cut`, `render_titles` |

Your own mark instead: `watermark: {text: "your.site", size: 0.017, opacity: 0.6, margin: 0.02}` (sizes are fractions
of the frame's short side). Renders with and without the mark are cached separately, so switching costs nothing.

---

## 🔌 MCP server: let an AI agent run the studio

videoforge ships a [Model Context Protocol](https://modelcontextprotocol.io) server. Any MCP client (Claude Code,
Claude Desktop, other agents) can write, render, check and judge videos through tools. Describe the video you want in
plain words; the agent writes the episode, shows you the key frames, builds and checks it.

```bash
py -3.12 -m pip install -e ".[mcp]"      # adds the MCP SDK and the `vf-mcp` command
```

**Claude Code:** open the repo; `.mcp.json` registers the server automatically (approve it once).
**Claude Desktop / other clients:** add this to the client's MCP config:
```json
{ "mcpServers": { "videoforge": { "command": "vf-mcp" } } }
```
**Remote agent:** `python -m vf.mcp_server --http 8766` serves streamable HTTP on 127.0.0.1 (expose it through your
own tunnel and auth).

| Group | Tools |
|---|---|
| discover | `doctor`, `list_styles`, `list_formats`, `list_series`, `read_file` |
| author | `write_file` (series/ and examples/ only, YAML validated), `new_episode`, `lint` |
| render (GPU jobs) | `voices`, `keyframes`, `build`, `run_pipeline`, `check`, `release_cut`, `render_titles` |
| after the build | `framecheck`, `archive` |
| jobs | `job_status` (stage, progress, eta), `job_log`, `job_stop`, `job_restart` |
| judge | `judge_music`, `judge_clip`, `judge_script`, `judge_dialogue`, `critic_prompts`, `critic_table`, `script_transcript`, `script_judge_prompts`, `script_judge_table` |

Resources: `videoforge://docs/readme`, `videoforge://docs/workflow`, `videoforge://docs/reference`,
`videoforge://styles`. Prompt: `make_video(idea, format, seconds)` starts the whole flow.

GPU tools return a job id at once and keep running if the client disconnects; the agent polls `job_status`. One GPU
job runs at a time: a second is refused with the running job's id. Render tools need `formats` (the agent asks you),
and text encoders load only with `allow_encode=True`. Quick tools answer `{ok, exit, output}` (exit 1 = a gate failed,
2 = a usage problem, with its `error`); any failed call answers `{ok: false, error, hint}`. Paths cannot
leave the repo. Try it: *"Make a 15-second 16:9 video of a lighthouse in a storm, realistic style. Show me the
key frames before you build."*

---

## ⚖️ Judges

Every check is an open model, or an optional blind Claude critic with a fixed rubric. `vf judge` is the one front door:

| Command | Judges | Model |
|---|---|---|
| `vf judge script a.md b.md [--context ctx.md] [--ref approved.md]` | hook, stakes, reveal, tension, dialogue, ending... (12 yes/no) | Qwen3.5-9B rubric (`vf/gen/scriptqa.py`) |
| `vf judge dialogue take*.wav --text "line" [--direction "quiet, tired"]` | words heard, word error rate, same voice across takes, acting | faster-whisper, ECAPA, Step-Audio-2-mini |
| `vf judge music a.wav b.wav --target "what it should sound like" [--key]` | match to the brief, loudness curve, key / bpm | CLAP, ACE-Step LM |
| `vf judge clip shot.mp4 --q "Is there a person?=no"` | yes/no questions + a description of what happens | Qwen3-VL (`vf/gen/judge.py`) |
| `vf judge image still.png --q "..."` | the same, on one picture | Qwen3-VL |
| `vf judge video episode.yaml [--video cut.mp4]` | brightness dips, frozen frames, lip-sync, loudness | `vf check` |

**Blind critics** for scripts, dialogue and video takes (rubrics in `prompts/judges/`):
```bash
vf judge critics script --entry v1=a.md --entry v2=b.md --context brief.md --out judge/
# run one fresh Claude subagent per judge/<critic>.prompt.txt (Opus, Sonnet), save replies as judge/<critic>.answer.md
vf judge table judge/          # per-entry mean over critics and criteria, plus the lowest criterion
```
Entries are relabelled A, B, C in a different order for each critic; the score is derived from the criteria, never
typed as one number. For a full A/B review of a re-cut against an approved cut, use `python -m vf.qa` (see
[docs/lab-notes/review_workflow.md](docs/lab-notes/review_workflow.md)).

---

## 🎞️ Title sequences (intro / outro)

`vf/mograph.py` renders motion-graphics titles: photos and documents as cards floating in 3D, a drifting camera, depth
fog, dust and grain, two-line titles (a small white line over a big accent line), a cut-out figure, a production-house
card and a watermark. It runs on the CPU, so it also works without a GPU.

```bash
python -m vf.mograph render examples/titles/demo_titles.yaml
```
Copy `examples/titles/demo_titles.yaml` and change the cards, titles, `house:` card, `watermark:` and `music:`.
Every field is described at the top of `vf/mograph.py`.

---

## ⏱️ Timings

Measured on one laptop: RTX 4060 Laptop 8 GB (55 W), 31 GB RAM, Windows 11. A desktop GPU is faster.

| Step | Time |
|---|---|
| key frame, Z-Image-Turbo INT8 (576x1024) | ~11-13 s |
| AI clip, Kandinsky 6 Lite, 5 s at 384x672 (`k6` profile) | ~1.3 min |
| AI clip, LTX-2.5 distilled, 4 s at 384x704 (`gen: {engine: ltx}`) | ~50 s (first run downloads ~30 GB) |
| clip finishing: denoise, frame interpolation to 60 fps, upscale (measured with the earlier deblur + 4x settings) | ~30 s per clip |
| talking shot, InfiniteTalk (one 81-frame window) | ~5.5 min |
| music, ACE-Step 1.5 turbo | ~3.5 min model load, then ~11 s per 30 s of audio |
| compositor: 60 s at 1080p60, 16:9 + 9:16 | 41 s cold, ~6 s when cached |
| demo episode preview (60 s, 540x960), GPU + NVENC | 9 s |
| same, CPU only (NumPy + libx264), one job / `VF_RENDER_JOBS=4` | ~10.5 min / ~3.9 min |
| title sequence, `vf.mograph` (12 s at 1080x1920/60, CPU) | ~4 min |
| README showreel from scratch (15 s, 4 AI shots, 1080p60) | 14.4 min (+ ~4 min music, ~2 min key frames) |

Everything is cached: a rebuild after a spec edit renders only what changed.

---

## ☁️ Running in the cloud

A cloud machine without the NVIDIA GPU and the model weights can still do a lot:

| Works in the cloud | Needs the GPU machine |
|---|---|
| writing and judging scripts (`script-judge`, story skills) | key frames, clips from engines other than `fastwan`, talking shots |
| editing specs, generator scripts, docs, `vf lint` | music generation |
| `vf build`, `vf check --no-sync`, `vf cut` from finished clips: CPU only, slow (see [CPU only](docs/setup.md#cpu-only)) | lip-sync checks (`vf check` without `--no-sync`) |
| voices in a CPU `tts` venv and `gen: {engine: fastwan}` clips in a CPU `gen` venv: slow (see [Linux / macOS, CPU only](#linux--macos-cpu-only)) | |
| `vf gui` (local browser GUI; GPU steps fail with their reason) | |
| title sequences with `vf.mograph` (`pip install numpy opencv-python-headless pillow pyyaml`, ffmpeg) | |
| a cloud agent driving the GPU machine through the MCP server (`python -m vf.mcp_server --http 8766` on the GPU machine, behind your own tunnel and auth) | |

Work in the cloud, push, pull on the GPU machine, run the build there.

---

## 🤖 Working with Claude Code

The repo is set up for Claude Code sessions:
- `CLAUDE.md`: the rules every session follows (cache keys, files not to edit, workflow gates, model limits).
- `.claude/skills/`: skills for this project (script doctoring, story planning and review, writing craft). The story
  and writing skills are third-party, Apache-2.0; see the licence file in that folder.
- Your own rules: put them in `CLAUDE.local.md` (gitignored); Claude Code reads it next to `CLAUDE.md`.
- `.mcp.json`: registers the videoforge [MCP server](#-mcp-server-let-an-ai-agent-run-the-studio), so Claude can
  call `build`, `keyframes`, `judge_*` and the other tools directly instead of shell commands.

---

## 📚 Reference

| Topic | Where |
|---|---|
| Episode spec fields, cast lock, camera, caching, quality gates, models | [docs/reference.md](docs/reference.md) |
| The ordered path from script to delivered Short, with every gate | [docs/workflow.md](docs/workflow.md) |
| Lab notes (dated measurements and design history): review harness, video models, precision, model research | [docs/lab-notes/](docs/lab-notes/) |
| Render speed on your machine | `python tools/bench.py` (appends to `docs/benchmarks.md`) |
| Changes by version | [CHANGELOG.md](CHANGELOG.md) |

### Repository layout
```text
vf/            pipeline: build, render, checks, cut, title sequences (mograph.py), judges (judge.py),
               MCP server (mcp_server.py), encoder choice (enc.py); AI stages in vf/gen/
tools/         job runner, music, precision benches, helpers
styles/        style profiles          prompts/   episode-design prompts, judge rubrics (prompts/judges/)
series/        one folder per series   examples/  title-sequence example
setup/         package lists of the AI environments
docs/          workflow, reference, model notes
.claude/       skills for Claude Code                          .mcp.json   MCP server registration
```
Not in git: renders (`out/`), caches (`cache/`, `.vfcache/`), job logs, QA renders, model weights and other media
(see `.gitignore`).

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
  commercial use (each licence is listed in [docs/reference.md](docs/reference.md#models); LTX-2.5 has a revenue limit and Wan2GP may not be resold). The creative-writing skills in
  `.claude/skills/` are third-party, Apache-2.0.
- You are responsible for what you make with it. Don't clone a real person's face or voice without their consent.
- The videoforge name and logo (`branding/`) belong to hey24sheep and are not covered by the Apache licence
  (section 6): use them to credit or link to videoforge, not as the name or logo of your own product or fork. The
  logo's lettering is drawn from Chakra Petch (SIL Open Font License 1.1; see `branding/OFL-ChakraPetch.txt`).
  Other product and model names in these docs belong to their owners.
