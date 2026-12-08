# Setup in detail

The short path is the [Quickstart](../README.md#-quickstart): prerequisites, `setup\install.ps1`, `vf setup`, first video.
This page has what the installer does step by step (to do it by hand or fix one part), the CPU-only option, every
setting and the thermal guard.

`setup\install.ps1` runs steps 2-4 below in order (all but MuseTalk and LatentSync) and prints each one; `-DryRun` only prints them, `-Optional` adds the
`judge` venv, `-AiRoot <folder>` picks the AI root. Steps that are already done are skipped, so run it again after a
failure.

## 1. What you need
| Item | Used for |
|---|---|
| Windows 10/11 | the GPU AI venvs and helper binaries are Windows builds; lint, CPU render and the GUI also run on Linux/macOS, and CPU voices and `fastwan` clips on Linux ([CPU only](#cpu-only)) |
| NVIDIA GPU, 8 GB+ VRAM, driver 570 or newer | AI generation, CUDA compositing, NVENC encoding |
| 32 GB RAM | the AI stages (loading a text encoder needs ~20 GB free) |
| Python 3.12 | the render environment and the AI environments (4, plus the optional `judge`) |
| ffmpeg 6.1+ on the PATH | encoding, muxing, loudness (`VF_FFMPEG` only points the clip generators elsewhere) |
| ~150 GB free disk | model weights and the clip cache |
| git | cloning this repo and the model tool repos |

## CPU only?
Partly. A machine without an NVIDIA GPU can render and release episodes from finished clips, slowly. Of the AI
media, voices and `gen: {engine: fastwan}` clips also run on the CPU, slowly; key frames, the other clip engines,
talking shots, lip-sync and music need the GPU.

| Part | CPU only | Notes |
|---|---|---|
| `vf lint`, script tools, editing specs | ✅ | no GPU code |
| title sequences (`vf.mograph`) | ✅ | CPU by design, ~4 min per 12 s at 1080x1920/60 |
| compositor in `vf build` | ⚠️ slow | NumPy instead of CUDA: a preview takes ~10.5 s per video second on one job (`VF_RENDER_JOBS=4`: ~3.9 s) vs ~0.15 s on the GPU, a final 1080p60 render ~220 s ([benchmarks](benchmarks.md)); camera moves without depth parallax, and stronger film grain |
| encoding in `vf build` / `vf cut` | ✅ | libx264 / libx265 when NVENC is missing (`VF_ENCODER`) |
| voices (Chatterbox, Kokoro) | ⚠️ slow | CPU `tts` venv (Linux; on macOS the pinned CUDA torch wheels do not install) |
| clips with `gen: {engine: fastwan}` | ⚠️ slow | CPU `gen` venv, ~2.5 min per 2 s clip at 480x832 on 4 threads with AMX; needs a still per shot (`image:`) |
| key frames, other clip engines (K6, LTX, Wan A14B), talking shots, lip-sync, music | ❌ | CUDA PyTorch models |

The compositor falls back to NumPy by itself when CuPy cannot start; `VF_GPU=0` forces it. Measured on the
demo episode (60 s, 540x960 preview): GPU + NVENC 9 s; CPU + libx264 ~10.5 min on one job, ~3.9 min with
`VF_RENDER_JOBS=4` (docs/benchmarks.md; `vf plan` uses these figures).
CPU-encoded segments get their own cache key, so they never mix with NVENC ones.
Install the render environment on Linux or macOS as in the
[README quickstart](../README.md#linux--macos-cpu-only). `VF_RENDER_JOBS=4` renders four shots at once (the CPU
compositor keeps about one thread busy per shot).

**No temperature sensor?** The thermal guard fails closed. On Linux it reads the CPU temperature (psutil, else
`/sys/class/thermal`); macOS without nvidia-smi has no reader, and many cloud VMs expose none. With no sensor a
build, in the terminal or with `--detach`, stops at once with a `FAIL` naming `VF_THERMAL=0`; a running job whose
sensor stops reading pauses until it reads again. Turn the guard off for that machine with `vf config set VF_THERMAL 0 --force` (or
for one run: `VF_THERMAL=0 vf build ...`) and keep an eye on the temperatures yourself.

**Voices on the CPU:** a `tts` venv (the pinned CUDA torch wheels also run on the CPU on Linux):
```bash
python3.12 -m venv <AI_ROOT>/tools/envs/tts
<AI_ROOT>/tools/envs/tts/bin/pip install -r setup/requirements-tts.txt --extra-index-url https://download.pytorch.org/whl/cu124
```
vf finds `<AI_ROOT>/tools/envs/<name>/bin/python` on Linux and macOS (`VF_TTS_PYTHON` and `VF_GEN_PYTHON` override
it).

**`fastwan` clips on the CPU:** a CPU `gen` venv (the model, ~23 GB, downloads on first use):
```bash
python3.12 -m venv <AI_ROOT>/tools/envs/gen
<AI_ROOT>/tools/envs/gen/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
<AI_ROOT>/tools/envs/gen/bin/pip install diffusers transformers accelerate sentencepiece ftfy pillow psutil opencv-python-headless
```
Key frames still need the GPU, so give each AI shot its own still and `fastwan` animates it:
`gen: {image: my_still.png, engine: fastwan, motion: ...}`.

## 2. Get the code and the render environment
Already done if you followed the [Quickstart](../README.md#-quickstart). On Windows with several Pythons, install into 3.12:
```powershell
py -3.12 -m pip install -e ".[gpu]"
```
This installs numpy, scipy, pillow, pyyaml, opencv and cupy-cuda12x (with the CUDA 12 runtime and NVRTC as wheels: no
CUDA toolkit install needed, only the NVIDIA driver), and adds the `vf` command.
`vf.cmd` in the repo root runs the per-user Python 3.12 (`%LOCALAPPDATA%\Programs\Python\Python312`), else `py -3.12`;
put the repo folder on the PATH to call it from anywhere.

## 3. Create the AI environments
The AI stages live in separate venvs, so their torch versions never clash. The exact package lists are in `setup/`.

| venv | Runs | Torch build |
|---|---|---|
| `gen` | key frames, video clips, image edits, judge, depth, upscaling | cu128 |
| `tts` | voices and their checks | cu124 |
| `talk` | talking shots (InfiniteTalk via Wan2GP) | cu128 |
| `music` | music (ACE-Step 1.5) | cu128 |
| `judge` | optional: acting judge for voice takes (Step-Audio-2-mini, 4-bit) | cu126 |

Skip this step if you ran the installer. By hand: pick one folder for all AI venvs, tools and models, the
**AI root** (any drive with ~150 GB free, not OneDrive), and tell videoforge where it is. In PowerShell:
```powershell
$env:VF_AI_ROOT = 'C:\videoforge-ai'
setx VF_AI_ROOT $env:VF_AI_ROOT
```
(`setx` saves it for new terminals; the first line sets it for this one.) Then create the venvs inside it:
```powershell
py -3.12 -m venv "$env:VF_AI_ROOT\tools\envs\gen"
& "$env:VF_AI_ROOT\tools\envs\gen\Scripts\pip" install -r setup/requirements-gen.txt --extra-index-url https://download.pytorch.org/whl/cu128
```
Repeat for `tts` (`.../whl/cu124`), `talk` and `music` (`.../whl/cu128`), and optionally `judge` (`.../whl/cu126`).
Every path below is relative to the AI root, written `<AI_ROOT>`. All stages, tools and model paths follow
`VF_AI_ROOT`; the variables in [Configuration](#configuration) override single paths.

## 4. Tool repos and binaries (under `<AI_ROOT>/tools/`)
| Folder | Source |
|---|---|
| `wan2gp/` | github.com/deepbeepmeep/Wan2GP (talking shots) |
| `ACE-Step-1.5/` | github.com/ace-step/ACE-Step-1.5 (music) |
| `musetalk/`, `latentsync/` | MuseTalk and LatentSync (older lip-sync path; not installed by the installer) |
| `rife/` | [rife-ncnn-vulkan 20221029](https://github.com/nihui/rife-ncnn-vulkan/releases/tag/20221029) Windows zip, unpacked here (frame interpolation), or set `VF_RIFE` |
| `esrgan/` | [realesrgan-ncnn-vulkan 20220424](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0) Windows zip, unpacked here (anime upscaler), or set `VF_ESRGAN` |

The video stage imports `gguf` from `.pydeps/` in the repo root (`install.ps1` does this); by hand, from the repo root:
`py -3.12 -m pip install --target .pydeps gguf==0.19.0`.

## 5. Model weights
Weights download from Hugging Face on first use into `VF_HF_HOME` (default `<AI_ROOT>/models/hf`). To fetch the
quality video model up front, from the repo folder: `<gen python> -m vf.gen.fetch_models`. The models used are listed in
[docs/reference.md](reference.md) (Models).

`vf setup --download` fetches the video models of this machine's hardware tier up front (the same downloads, run in
the gen venv): `base` + `fast` on `cpu` and `gpu8`, plus the Wan2.2 A14B quality model (`lora` + `gguf`) on `gpu12` and
up. `vf setup --download --bigger` also takes the next tier's models; nothing beyond the tier is fetched unasked.
`vf doctor` and `vf setup` show the tier, what it implies and what the next tier adds
([design: Hardware tiers](design/smart-harness.md#hardware-tiers-owner-add-on-detail-in-p3)).

## 6. Verify the install

```powershell
vf                                                             # the commands, grouped
vf setup                                                       # hardware, what it can run, AI folders found; --apply saves fixes
vf doctor                                                      # core, GPU and AI parts, each with its fix; the hardware tier
vf status                                                      # running and recent jobs (--watch: live)
vf lint  series/demo/ep01/episode.yaml               # spec check, no GPU
vf build series/demo/ep01/episode.yaml --formats short --preview   # no AI models needed
vf check series/demo/ep01/episode.yaml               # quality gates on the render
py -3.12 -m vf.mograph render examples/titles/demo_titles.yaml   # title sequence, CPU only
py -3.12 -m vf.mcp_server --help                                 # only if you want the MCP server: py -3.12 -m pip install -e ".[mcp]" first
```
Expected: on a Windows machine with the GPU and the AI environments, `vf doctor` ends with
`render yes · GPU speed yes · AI stages yes · background jobs yes` (each problem line carries its fix; `opt` lines are
optional parts). On a CPU-only machine `render yes` is what counts: `GPU speed no` and `AI stages no` are expected, and
`background jobs no` means no temperature sensor reads (see [Thermal guard](#thermal-guard)). `vf doctor` exits 0
whenever `render` is yes; the demo writes `series/demo/ep01/out/demo_episode_01_short_preview.mp4` and
`qc_short.json`; `vf check` ends with `PASS`; the title example writes `examples/titles/out/demo_titles.mp4`.
The demo series uses only bundled images, a video loop and a music pad, so it tests the compositor without any model.

## Configuration
`vf config` lists every setting with its value and where it came from. `vf config set VF_ENCODER cpu` saves a value
to `vf.config.json` (not committed); an environment variable wins over the file. `VF_CONFIG_FILE` (environment only)
points at another settings file. Relative folder settings (`VF_GLOBAL_CACHE`, `VF_JOBS_DIR`, `VF_STATE_DIR`) are
relative to the repo folder, never the folder a command runs from.

| Variable | Default | What it sets |
|---|---|---|
| `VF_AI_ROOT` | set by the installer (`-AiRoot`, default `C:\videoforge-ai`); `~/videoforge-ai` on Linux and macOS | root of the AI venvs (`tools/envs/`), tools (`tools/`) and models (`models/`) |
| `VF_GEN_PYTHON` | `<AI_ROOT>/tools/envs/gen/Scripts/python.exe` | interpreter of the `gen` venv |
| `VF_TTS_PYTHON` | `<AI_ROOT>/tools/envs/tts/Scripts/python.exe` | interpreter of the `tts` venv |
| `VF_HF_HOME` | `<AI_ROOT>/models/hf` | Hugging Face model cache |
| `VF_FFMPEG` | a local ffmpeg build | ffmpeg used by the clip generator |
| `VF_RIFE`, `VF_ESRGAN` | `<AI_ROOT>/tools/...` | interpolation and upscaler binaries |
| `VF_GLOBAL_CACHE` | `./cache` | shared cache of AI clips, voices, stills |
| `VF_ALLOW_ENCODE` | off | allow loading text encoders for new prompts (needs ~20 GB free RAM; `fastwan` needs no RAM floor). The WanGP engines (`ltx`, `wan22`, talking shots) encode inside WanGP on every run and are not gated |
| `VF_GC` | `1` | `0` = skip the cache clean-up after a build |
| `VF_GC_DAYS` | `30` | the clean-up keeps every cache file used or written in this many days |
| `VF_NO_CACHE` | off | `1` = ignore the disk caches |
| `VF_GPU` | `1` | `0` = NumPy instead of CUDA in the compositor (very slow) |
| `VF_WATERMARK` | `1` | `0` = no corner mark ([please keep it](../README.md#-watermark)) |
| `VF_LOGO` | `auto` | logo in the `vf` overview: the real image in Windows Terminal (sixel), kitty, iTerm2, WezTerm; block art elsewhere (`halfblocks` for old fonts, `off`) |
| `VF_ENCODER` | `auto` | `auto` = NVENC when it works, else CPU; `nvenc`; `cpu` = libx264 / libx265 |
| `VF_GEN_PERSIST` | `1` | `0` = one-shot model processes instead of the warm worker |
| `VF_TIER` | `auto` | hardware tier `vf plan`, `vf doctor` and `vf setup` assume: `auto` (probe), `cpu`, `gpu8`, `gpu12`, `gpu16`, `gpu24`; lowers the tier, never above the probe (a series or episode `tier:` key wins over it) |
| `VF_TEMP_MAX` | `80` | °C: a job pauses when the CPU, GPU or RAM sensor reaches this ([thermal guard](#thermal-guard)) |
| `VF_TEMP_RESUME` | `70` | °C: a paused job resumes when every sensor is at or below this |
| `VF_THERMAL` | `1` | `0` = no thermal guard |
| `VF_TEMP_POLL`, `VF_TEMP_FAST_POLL` | `10`, `2` | seconds between reads while cool / once warm (fast poll at least 0.5) |
| `VF_TEMP_HOLD`, `VF_TEMP_CRIT_HOLD` | `10`, `3` | seconds a reading stays at a limit before the guard acts |
| `VF_TEMP_BLIND` | `3` | polls without a sensor (or with one lost) before a job is paused |
| `VF_TEMP_ZONE` | `limit` | `watch` = the ACPI zone no longer pauses or stops jobs |

Thermal settings may always be made stricter. A looser value (a higher limit, slower reads, longer holds, more blind
polls, a smaller `VF_TEMP_CPU_OFFSET`, more `VF_CPU_CORES`, a shorter `VF_TEMP_RECOVER`, `VF_JOB_PRIORITY normal`,
`VF_TEMP_ZONE watch`, `VF_THERMAL 0`) needs `vf config set ... --force`, which also saves `VF_TEMP_FORCE 1`;
without it the guard caps every value at its default, whatever the file or environment says. `vf config unset` (or a
set back to a safe value) removes `VF_TEMP_FORCE` again once no loosened value is left in the file.

## Thermal guard
`vf thermal` shows the CPU, GPU and RAM temperatures. Every job started with `tools/jobwatch.py run` runs under six
layers, tuned so a laptop in a hot room stays under 80 °C. A GPU command run straight in a terminal (`vf build`,
`cut`, `run`, `voices`, `keyframes`, `check`, `judge clip|image|script|dialogue` without `--detach`) gets the same
guard over its child processes, where the heavy work runs; at the kill limit it stops them and exits 1
(`=== THERMAL KILL`). Work inside the command's own process (the compositor) is covered between GPU steps only.

1. **Load caps**: the whole job (every child process) runs at below-normal priority on a quarter of the CPU cores, at least 2 (`VF_CPU_CORES`).
2. **Cool start**: a job starts only when every sensor is at or below `VF_TEMP_RESUME` (70 °C).
3. **Throttle**: from `VF_TEMP_SOFT` (72 °C) the job gets short rests, longer as it nears the limit.
4. **Pause**: reads every 2 s once warm; at `VF_TEMP_MAX` (80 °C) the job is suspended until every sensor is back at 70 °C (`=== THERMAL pause`).
5. **Emergency stop**: at `VF_TEMP_CRIT` (88 °C), or 20 min over 80 °C while paused, the job is killed
   (`=== THERMAL KILL`; cached work survives, rerun when cool).
6. **Fail closed**: no readable sensor for 3 polls pauses the job, and so does losing any sensor that read when the
   job started (e.g. the CPU reader gone while the GPU still reads). An error inside the guard pauses the job; a guard
   that cannot load means the job does not start, and a job whose guard thread dies is stopped.
   The guard lives in the job's runner, so the job never outlives it: on Windows the runner holds a Job Object that
   kills the whole tree when the runner ends for any reason (even `taskkill /F`); on Linux the job gets
   `PR_SET_PDEATHSIG`; and every vf process of a job (or of a terminal command's tree) stops its children and exits
   when the process guarding it is gone. `vf status` shows such a job as KILLED, never running.

The guard runs on Windows and on Linux/macOS (SIGSTOP / SIGCONT, nice, CPU affinity on Linux). Off Windows it reads
nvidia-smi (GPU) and the CPU from psutil, else `/sys/class/thermal`; with no readable sensor a job starts only with
`VF_THERMAL=0`.

Every limit acts only after the reading stays there for `VF_TEMP_HOLD` seconds (10; emergency stop 3), so a 1-2 s sensor
spike does not stop a build.

A step that takes the GPU lock also waits for a cool machine, so runs outside jobwatch are covered between steps. Nothing
changes system, power or driver settings: videoforge only slows, pauses or stops its own processes. Without admin rights Windows exposes the GPU (nvidia-smi) and the ACPI
thermal zone, which reads lower than the CPU cores under load, and no RAM sensor. For the exact core and DIMM
temperatures run [LibreHardwareMonitor](https://github.com/LibreHardwareMonitor/LibreHardwareMonitor) with its web
server on (port 8085): `vf thermal` uses it when it answers (`VF_TEMP_LHM`).
