# Backlog

The working list of open and planned work, kept in the repo so every session starts with the same context.
Newest decisions at the top of each section. Move an item to "Done" with its commit when it lands; delete it from
"Done" once it is in CHANGELOG.md.

## Now

- **Smart harness** ([design](design/smart-harness.md)). P0-P4 and P6 done (see Done). Next: P5 expensive fixes +
  post-render loop (re-roll with fixed prompt suffixes, engine escalation opt-in per series AND asked before each
  switch, lip-sync redo, `vf check --fix`, `vf cut --heal N`, `vf build --heal MODE`), P7 GPU model checks.
- **Review loop**: independent adversarial rescore until every area scores above 9, then fast-forward `main`.
- **Review 31 open items** (found, not fixed: each needs a decision or re-renders/re-finishes caches):
  - Font file contents are not in the render segment key (fonts are keyed by name): replacing `fonts/X.ttf` with a
    new version serves stale titles and captions. Fix in render.py `shot_key` = every segment re-renders once.
  - Log text inside `k6._finish_make` is part of the K6 finish key: editing a log line re-finishes every K6 clip.
  - `render._keyed_shot` keys non-pixel gen fields (`retries`, `judge`, `heal`, `cast_rerolls`): editing them
    re-renders the shot's segments although the kept take is the same.
  - `vf check` frozen gate on AI shots: film grain (default 0.018) keeps a frozen clip's frame difference above the
    0.03 threshold; clip QC catches frozen raw clips and lint now flags the speed-clamp hold, but the composite
    gate cannot see a freeze under grain. Needs a grain-aware measure checked on real AI renders.
  - `VF_THERMAL=0` in a hand-edited vf.config.json turns the guard off without `--force` (other loosened limits
    are capped); `vf config import --force` does not write VF_TEMP_FORCE. Changing it breaks existing no-sensor
    setups once.
  - `.part.mp4` names collide if two builds pass the 4 h key-lock wait; `vf plan` ignores pinned / re-rolled seeds
    when it reports "clip cached"; `vf.mograph` leaves its intermediate `_video.mp4`; `.mcp.json` runs `python`;
    `vf new` on a CPU-only machine scaffolds a GPU (k6) episode.
  - Captions: on a line change the old and new subtitle overlap for a few frames. Fix in captions.py = every
    segment re-renders once.
  - `vf.mograph` timing in the docs (~4 min per 12 s) was measured once; re-measure on the reference machine.
  - Cache keys that re-make work needlessly (each fix re-keys existing caches once): a glob / `%` layer src is keyed
    as an absolute pattern (moving the repo re-renders those segments); `portrait` is in the K6 finish key though the
    finish never reads it (a talking shot built for short then yt is finished twice); Qwen `design` takes key the
    speaker's `ref:` they never read (a new ref re-acts those lines).
  - Two builds acting the same directed line at once both act it (no key lock per line).
  - Captions: a line spanning a very short middle shot (< MIN_TAIL) blinks off for that shot (captions.py: every
    segment re-renders once).
  - A failed directed-voice run leaves its `cache/voicedir/work_*` folder; a shot with `keyframe_seed` and a
    `{name}` character still draws the identity anchor it never compares against.
  - `vf cut --skip-build --no-check` still takes the GPU slot (and the thermal guard) though it uses no GPU.
  - `vf pick clip|reject <n>` reads a number that is also a recorded seed as that seed (documented order; easy trap
    for shots with `seed: 1..3`). `vf config get` prints display placeholders for path defaults. `vf doctor --bogus`
    hints `vf -h` instead of `vf doctor -h`.
  - `vf stop <vf run pid>` removes only the parent's terminal record; its child build is later listed as KILLED.
  - memo.py `_referenced_modules` reads the relative-import level from LOAD_CONST; on Python 3.14 it may be
    LOAD_SMALL_INT, leaving function-local `from .x import f` unkeyed. Check before allowing 3.14.
  - Review 31j CLI LOWs: `vf stop` on a terminal build lets the build's own cleanup delete the record and log the
    STOPPED evidence promised; the first `vf status` after a terminal build was killed misses it (the next shows
    KILLED); MCP `job_status('pid N')` misses a killed terminal build; `vf.cmd` (VF_CWD) does not rebase
    `--entry NAME=path`; a runner killed by hand is labelled a thermal stop (orphan line says THERMAL KILL).
  - Review 31k build LOWs: `vf build` checks the safe area of its formats only after voices and clips (vf lint
    flags it earlier); `vf.mograph` draws `watermark: "false"` as text (a fix re-renders mograph intros once); rarer
    layer values (`glow: orange` on a gradient) crash at render and unknown `fit` / `anim` / `blend` names are
    ignored; `vf cut` warns "fitted with bars" for a finished intro of the same aspect at another size.
  - Other modules and tools still default `VF_AI_ROOT` to `C:\videoforge-ai` when the variable is unset (vf/config.py
    now picks `~/videoforge-ai` off Windows); `vf setup` writes the variable, so only an unset root differs.

## Done

- Caching C1: carried-forward candidates record `raw` and are touched into the manifest (gc keeps them); L: `vf tune`
  learns `words:` (vf lint WARN) and `reroll:` (vf plan ETA) from out/take_history.jsonl (tests/test_tune.py).
- Smart harness P4 cheap fixes act (act mode only: `gen.heal.mode: act` or `VF_HEAL=act`; report stays the
  default and builds exactly as before): R0 trim, R1 `lock` (<= 5 % zoom) / `colour_hold` / `deflicker` in one
  clipqc repair plan, R2 resynth (CPU blend), R3 regrade toward the keyframe at finishing; fixed cost table, budget
  900 s GPU / 600 s CPU; picks.yaml `clips:` pins (written by `vf cut`) and `heal:` overrides
  (tests/test_heal_act.py). Still needs the GPU PC: act mode on a real episode (before/after BLOCK counts, clean
  demo rebuild gives identical hashes), the R1 repairs on real K6 clips, GPU frame generation for R2 (TODO, CPU
  blend only today).
- Smart harness P6 learning from picks: take `candidates` in out/clip_qc.json, `vf pick clip|reject` (picks.yaml
  `clips:` / `reject:`, honoured by the build), `vf tune <series> [--apply|--reset]` -> committed
  `series/<s>/tuning.yaml` (vf/tune.py, tests/test_tune.py). Builds use its weights and smart-check thresholds; the
  learned `ladder` order (`tune.ladder(spec)`) orders the P4 cheap rungs in act mode (trim, repair, resynth,
  refinish); the P5 rungs will follow it too.
- Smart harness P0 heal skeleton: `vf/heal.py` holds the old re-roll ladder 1:1, `out/heal.json`, `VF_HEAL`
  (tests/test_heal.py). Still to confirm on the GPU PC: the demo build gives the same clip_qc.json and render hashes.
- Smart harness P2 smart checks, report only: `clipqc.measure_extra` / `verdict_extra` (camera move, doubled move,
  colour vs keyframe, colour drift, luma dip/pump, no motion, frozen, wobble, identity drift) saved as
  `_take.smart` notes in out/clip_qc.json and the build log; `vf check` WARNs `colour_jump` and `keyframe_colour`
  (tests/test_smartqc.py). Open: faces not masked out of the wobble residual; the identity curve reuses the cast
  gate's 4 sampled frames (cast-locked shots only; the design wants ~2/s); keyframe colour outliers are also warned at
  `vf keyframes`.
- Smart harness P1 shot doctor: `vf lint` rules and `vf lint --rewrite` (vf/lint.py, tests/test_lint_doctor.py).
- Smart harness P3: hardware tiers + planner (`vf/hw.py tier()` used by `vf doctor`, `vf plan`, `vf setup
  --download [--bigger]`; `VF_TIER`, series/episode `tier:`). Advice only: builds do not read plan.yaml yet. The ETA
  table still needs checking against the demo on the GPU PC (P3 acceptance: within 30 %).

## Needs the GPU PC (cannot run in a cloud session)

- Verify one-process finishing (`vf/gen/finish_run.py`):
  `python -c "import glob; from vf import k6; print(k6.finish(sorted(glob.glob('cache/k6/*.mp4'))[0], 24, 60))"`.
- `python tools/bench.py` for real GPU numbers in docs/benchmarks.md.
- `vf config set VF_AI_ROOT <folder>` on the PC.
- Calibrate smart-harness thresholds (P2 report mode -> act) on labelled clips: a precision/recall table per
  class before any of them acts. All estimates, in `clipqc.TH_EXTRA`: AI camera move 2.5 % of the short side /
  |log s| 0.03 / roll 0.8 deg, steady > 0.7 (x1.5 with people); colour vs keyframe dE 6; colour drift dE 4 or
  contrast/chroma x1.15; luma pump 3 %; no motion < 0.5 % of the frame moving; frozen < 0.01 mean diff for 6 frames;
  wobble p95 residual 1.0 px (work res); identity drop 0.08. In `checks.GATES`: `colour_jump_de` 10,
  `keyframe_outlier_de` 8. P4 estimates too (vf/heal.py): the COST table (repair 5 s, resynth 5/3 s, regrade
  30/2 s), the repair keep rule (QC score at most +0.5), deflicker window 15 frames, colour_hold smoothing 9 frames.
- R2 resynth with NVIDIA frame generation (vf/heal.py, `decide_cheap`: GPU builds still use the CPU blend).

## Waiting on the owner

- Repository rename (needs a name).
- Donate link.
- "The Guest" episode script awaits approval before any build.
- Smart harness open defaults: learning data in committed `series/<s>/tuning.yaml`; planner only advises
  (writes plan.yaml); intended flicker must be declared (`allow_dip` / `light: flicker`); SyncNet weight licence.

## Ideas (not scheduled)

- **Non-NVIDIA GPUs (AMD, Intel, Apple)**, asked 2026-12-09. Today only NVIDIA GPUs are used; every other machine
  runs the CPU path (README "GPU or CPU"). What it would take, per layer:
  - AI models (`vf/gen/`: image, depth, director/judge, guard, ...): a device choice instead of the hard-coded
    `.to('cuda')`; PyTorch has ROCm (AMD, mostly Linux), XPU (Intel) and MPS (Apple). Test each model per backend;
    8 GB VRAM caps and offloading were tuned for CUDA.
  - Compositor (`vf/gpu.py`, CuPy RawKernels): CuPy has an experimental ROCm build for AMD; Intel/Apple need another
    backend (or stay on the NumPy path). These files are the render cache key: any change re-renders every segment.
  - Encoder (`vf/enc.py`): add AMF (AMD), QSV (Intel), VideoToolbox (Apple) beside NVENC, each tried once like NVENC.
  - K6 finishing (RTX VSR denoise/upscale, NVIDIA frame generation): NVIDIA-only; other GPUs need replacements
    (e.g. RIFE ncnn-vulkan for frames, already used in vf/interp.py, plus an open upscaler).
  - macOS: the pinned CUDA torch wheels block the tts venv, so no voices on a Mac today.
  - Docs: say plainly in the README (and the website, see the website-sync handoff) that AMD/Intel/Apple GPUs are
    not used yet. Needs real hardware to test; nothing here can be checked in a cloud session.
- FastWan keyframe-latent cache (caching C2): measured in the real worker at ~1.6 s of a ~165-190 s clip (<1 %);
  not built (docs/design/caching-lessons.md).
- Partial regeneration (caching C3): re-make only the bad window of a take from the last good frame (Wan2.2
  `last_image`); prototype on the GPU PC first, no vf/ code until the seam is invisible.
- Park the gen worker between jobs instead of stopping it (saves model reloads; needs a RAM-safety measurement).
- Profile FastWan attention on CPU; torch.compile cache dir.
- DINOv2 drift check (licence check first).
- CPU speed: the 30 s clip in 5-6 min target is not reachable on 4 threads (~19 min at best, docs/benchmarks.md).

## Excluded (licence)

CodeFormer, Depth-Anything Base/Large, TalkVerse, OmniAvatar; likely DOVER and ProPainter.
