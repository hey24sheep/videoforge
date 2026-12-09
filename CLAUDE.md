# videoforge - notes for Claude sessions

Generic pipeline: script -> finished 16:9 / 9:16 videos with open models on a local GPU. Read README.md first.
Open and planned work: `docs/backlog.md` (keep it current; designs in `docs/design/`).
Put your own rules (house style, private series, machine paths) in `CLAUDE.local.md` (gitignored), never here.

## Product rules
- Every series/episode can differ; never hard-code a story, characters or style into vf/.
- Every render command needs `--formats` (yt = 16:9 1080p, short = 9:16 1080x1920, yt4k). Ask which before a final render.
- Never add dips, flicker, crash zooms, transitions or effects the episode does not ask for.
- Open models only, downloaded at first use; no paid APIs, no accounts, no credentials.
- The watermark ("hey24sheep.com/videoforge", vf/render.py `watermark`) stays on by default. Users may turn it off
  (`--no-watermark`, VF_WATERMARK=0, `watermark: false`, MCP `watermark=False`); never turn it off unasked.
- Brand: `branding/` (icon, wordmark, complete, favicon; rules in branding/README.md). Show the icon alone or icon + the
  real wordmark, never "videoforge" set in another font beside the icon. Name and logo are not covered by Apache-2.0.
- Speed target: a 1-minute episode re-renders in 1-2 min after edits (AI footage is generated once and cached).

## Workflow and gates (docs/workflow.md)
- Script first: `vf script-qa`, `vf script-judge transcript|prompts|table`, blind critics (`prompts/script_critic.md`).
- Generic judges: `vf judge script|dialogue|music|clip|image|video ...`; `vf judge critics ... --out DIR` writes blind
  critic prompts (rubrics in prompts/judges/), `vf judge table DIR` derives the scores.
- After every render: `vf check <episode.yaml>` (brightness dips, frozen frames, SyncNet lip-sync, silent mouths,
  loudness). Exit 1 = BLOCK.
- `vf lint` runs before every build. Never write camera moves, walking, hand-prop actions or mouth movement into motion
  prompts; props/wet/smoke states go in the keyframe. The AI camera stays steady; the compositor adds the camera move.
- A dialogue line spoken in person gets `fx: null`; `fx: phone` can be a character's series default.
- Lip-sync shots with `speed != 1` get the voice time-compressed automatically.

## Layout
- `vf/` pipeline (memo cache, spec, gpu kernels, layers, render, captions, audio, qc, build CLI, styles, gen/)
- `styles/styles.yaml` style profiles; `prompts/director.md` master episode-design prompt
- `series/<name>/series.yaml` + `series/<name>/<ep>/episode.yaml`; outputs in `<ep>/out/`. Only `series/demo` and
  `series/showreel` are tracked; other series are gitignored.
- `cache/` global cache (AI clips, TTS, key art); `<ep>/.vfcache` project cache
- AI root: env `VF_AI_ROOT` (default `C:\videoforge-ai`, `~/videoforge-ai` off Windows; set with `vf config set VF_AI_ROOT <folder>`; `vf setup`
  finds it) holds the AI venvs (gen, tts, talk, ...), tools and models. The main interpreter (CuPy, OpenCV, PyYAML)
  renders; torch work runs in the venvs through `vf.gen.bridge.run_gen`.
- In a cloud session (no GPU): scripts, specs, docs, tests, CPU renders (`VF_THERMAL=0`, `VF_RENDER_JOBS`), voices
  in a CPU tts venv and `fastwan` clips in a CPU gen venv (slow; ask before long runs).

## Cache keys (vf/fhash.py, vf/memo.py)
- Files are keyed by CONTENT (sqlite stat cache `cache/_fhash.sqlite3`, rebuildable), so moving or copying the repo or
  the cache keeps every key. Arguments are bound by name; an argument equal to its default is left out (`version=`
  functions add the defaults of omitted parameters, so a new optional parameter there re-makes their outputs once).
- Code is keyed by NORMALISED source (no comments, docstrings or blank lines) of the function and every vf function it
  reaches (also the vf functions held in a dict/list/tuple global, e.g. a dispatch table). Public module constants (names without a leading `_`) that a reached function reads as a bare global name
  are keyed by value when they are an int, float, str, bool, tuple, or a dict/list with a stable repr, except values
  holding an absolute path (memo.py `_walk`, `_const_repr`, `_has_path`). Not keyed: `_private` constants and
  constants read as a module attribute (`mod.CONST`) or through a function-local import. A real code change re-makes
  what it touches.
- Files hashed as text are keyed whole, path constants included: a vf module that cannot be imported in the current
  interpreter (torch-only, memo.py `_walk` -> `_referenced_modules`) is keyed by its normalised file text, and
  `vf/gen/lipsync.py`, `latentsync_run.py`, `rtx_vsr.py`, `framegen.py` by their raw bytes (comments count) in K6
  finish keys (vf/k6.py `_FIN_SRC`, `_LS_SRC`).
- `cache/` and `<ep>/.vfcache/` are gitignored: every machine keeps its own cache.
- Never edit vf/layers.py, render.py, gpu.py, captions.py, camera.py or enc.py for UI text: they are the render cache
  key (renderer_code), so any change re-renders every segment.
- Key locks: one byte-range lock file `cache/.locks/keys.lock`; two builds make each clip once.
- `vf gc` (auto after a successful build, VF_GC=0 to skip, grace VF_GC_DAYS) moves cache files no recent build used to
  the Recycle Bin; it refuses on old manifests, paths outside the cache roots, live builds or a held GPU lock.

## AI stages
- Clip engines (vf/engines.py registry; add one there: name, version, runner, venv, env settings):
  pick per shot, episode or series: `gen: {engine: ltx}`, `gen: {engine: wan22}` (default k6).
  - `k6` (default): Kandinsky 6.0 Lite distill (MIT), `vf/gen/k6_batch.py`, 6 steps, 384x672 ~1.3 min/clip;
    `hires: true` 480x864 ~4.3 min/clip.
  - `ltx`: LTX-2.5 distilled INT8 through Wan2GP (vf/gen/ltx_batch.py), ~47 s/clip, sizes multiples of 64 (384x704).
  - `wan22`: Wan2.2-I2V-A14B through WanGP, 4-step LoRAs, 480x832, `last_image` pins the end frame, ~5 min/clip.
  - `fast` / `quality` (vf/gen/video.py): Wan2.2 TI2V-5B Turbo / A14B GGUF.
  - `fastwan`: FastWan2.2-TI2V-5B, 3-step DMD (vf/gen/fastwan_batch.py), the CPU engine (bf16, no GPU needed),
    480x832, ~2.5 min per 2 s clip on 4 AMX threads (tiny TAEHV decode; `VF_FASTWAN_VAE=bf16` full VAE, +6.5 min). Naming an engine implies `profile: k6` (stages.profile_of).
- K6 finishing (`k6.finish`, cached; the NVIDIA steps of a clip run in one gen-venv process, `vf/gen/finish_run.py`,
  falling back to one process per step on any failure, `VF_FINISH_ONE=0` forces that): optional lip-sync (MuseTalk / LatentSync), RTX VSR 1x
  DENOISE_MEDIUM, exposure match, optional grade, NVIDIA frame generation, RTX VSR upscale (`VF_UP`, default 2x;
  quality `VF_UPQ`, default HIGH). Without an NVIDIA GPU (k6.py `_nvidia`: no nvidia-smi) it keeps exposure and grade,
  holds frames to the output rate and skips denoise, frame generation and the upscale; a K6 lip-sync shot
  (`gen.lipsync`, `late: true` too) stops the build before keyframes (needs an NVIDIA GPU).
- Keyframes: Z-Image-Turbo (`vf keyframes <ep> --formats short` -> out/keyframes_sheet.jpg; re-roll with
  `keyframe_seed:` or `vf pick`).
- Cast lock (vf/cast.py): series `cast:` sheet with refs; Z-Image candidates -> FLUX.2 Klein edit with face crops ->
  SFace score >= threshold (0.40), else re-roll. `python -m vf.cast plan|qc <episode.yaml>`.
- Voices: Chatterbox / Qwen3-TTS / Kokoro, every take transcribed (faster-whisper) and judged; `voices.<who>.direct:`
  (vf/voicedir.py) acts each line N times and keeps a take that passes every gate. Never clone a real person.
- Talking shots: `gen: {talk: {line: ...}}` (vf/talk.py, InfiniteTalk through WanGP); cut points move so no open
  mouth shows without voice.
- Judges: Qwen3-VL-4B yes/no questions on sampled frames (vf/gen/judge.py); write specific questions from the shot's
  intent, generic "glitch?" questions never fire. Depth: Depth-Anything-V2-Small only (Base/Large are non-commercial).
- Licences of every model: docs/reference.md#models.

## GPU, RAM and heat (8 GB card assumptions)
- Keep the resident set < 8 GB: Windows silently pages VRAM to RAM and steps get 4-15x slower. Every GPU process runs
  under an allocator cap so overflow raises OOM instead.
- One heavy model process at a time: `gpu_lock()` (vf/gpulock.py) serialises threads and processes; `status.busy()` is
  the one answer for "is a GPU job running".
- Thermal guard (vf/thermal.py): jobs start only when cool, throttle from 72 C, pause at 80 C, are killed at 88 C;
  a lost sensor fails closed. Limits can only be loosened with `--force` / VF_TEMP_FORCE=1.
- Compositing runs on the GPU via CUDA RawKernels; never add per-pixel NumPy work on full frames to the hot path.
  Frames are piped raw to h264_nvenc. Output is 60 fps by default (`fps:` in the series/episode) and `vf cut` joins
  at 60 fps; nothing rejects a higher `fps:`, but the pipeline is built for at most 60. Vulkan device 0 may be an
  iGPU: ncnn tools need `-g 1`.

## Jobs
- Start long runs detached: `vf build <episode> --formats short --detach` (also keyframes, voices, cut, run), or
  `python tools/jobwatch.py run --name <x> --resumable -- python -m vf build ...`. A build started in a session's
  shell dies with that session.
- `vf status`, `vf logs [JOB] [-f]`, `vf wait [JOB]`, `vf stop JOB`, `vf restart [JOB]`. Job names are
  `<cmd>_<series>_<ep>`. `python tools/jobwatch.py watch --id <job>` exits with one EVENT line on errors, FLAGs,
  stalls, milestones or the job's end.
- Run builds with PYTHONUNBUFFERED=1; recheck any job running 30+ min (log and cache file times, GPU use).

## CLI rules
- Exit codes: 0 ok, 1 a gate failed or an internal error, 2 a usage problem (`ui.UsageError`: one `FAIL` line + hint).
  Tracebacks only inside jobwatch jobs (`VF_JOB=1`) or with `VF_DEBUG=1`.
- `vf run` stops after keyframes unless `--until cut`; text encoders load only with `--allow-encode`.
- The command table is `vf/ui.py` GROUPS; add a new command there. After changing a command, option or MCP tool, run `python tools/gen_docs.py`
  (docs/cli.md, docs/mcp-tools.md; tests/test_docs_generated.py fails when they fall behind). Progress lines are parsed by `vf/progress.py` only.
- `vf gui` runs the CLI commands, never its own pipeline code. MCP (`vf/mcp_server.py`): `formats` required,
  `allow_encode` off, one GPU job at a time.
- `vf config set` refuses unknown names, bad values and looser thermal limits without `--force`.
- `<episode>/picks.yaml` (`vf pick`) pins voice takes, keyframe re-rolls, clip takes (`clips:`; `vf cut` writes
  `released:` pins keyed by clip job after a checked release), rejected takes (`reject:`) and `heal:` overrides; commit it with the
  episode. Heal act mode (`gen.heal.mode: act`, docs/workflow.md) and `vf tune` (series/<s>/tuning.yaml) learn from it.

## Repository hygiene
- Tests: `python -m pytest -q` (CPU only; CI runs them). Add a test with every fix.
- Before every push: `python tools/junkcheck.py` (also the pre-push hook; `--install` sets it up). Junk = logs,
  review/critic files, `ep*/out` build output, snapshots, local settings. Never `--no-verify`.
- `vf archive <episode.yaml>` after a final build keeps voice takes, refs, keyframes and the cast lock with the episode.
- Repo is Apache-2.0 with a NOTICE file.
