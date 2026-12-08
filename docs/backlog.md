# Backlog

The working list of open and planned work, kept in the repo so every session starts with the same context.
Newest decisions at the top of each section. Move an item to "Done" with its commit when it lands; delete it from
"Done" once it is in CHANGELOG.md.

## Now

- **Smart harness** ([design](design/smart-harness.md)). Phases P0-P7. Building in parallel:
  - P0 heal skeleton (`vf/heal.py`, current re-roll ladder ported 1:1, `out/heal.json`, `VF_HEAL`).
  - P1 shot doctor (`vf lint` rules, `vf lint --rewrite`).
  - P3 hardware tiers + planner (`vf/hw.py tier()` used by `vf doctor`, `vf plan`, `vf setup`).
  - Later: P4 cheap fixes act, P5 expensive fixes + post-render loop, P6 learning from picks (`vf tune`),
    P7 GPU model checks (RAFT, smear, SigLIP2) after calibration on the GPU PC.
- **Review loop**: independent adversarial rescore until every area scores above 9, then fast-forward `main`.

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
  `keyframe_outlier_de` 8.

## Waiting on the owner

- Repository rename (needs a name).
- Donate link.
- "The Guest" episode script awaits approval before any build.
- Smart harness open defaults: learning data in committed `series/<s>/tuning.yaml`; planner only advises
  (writes plan.yaml); intended flicker must be declared (`allow_dip` / `light: flicker`); SyncNet weight licence.

## Done

- P2 smart checks, report mode: `clipqc.measure_extra` / `verdict_extra` notes per kept take in out/clip_qc.json
  (`smart`) and the build log; `vf check` WARNs `colour_jump` and `keyframe_colour`. Synthetic suite in
  tests/test_smartqc.py. Open follow-ups: faces are not masked out of the wobble residual yet; the identity curve
  reuses the cast gate's 4 sampled frames (cast-locked shots only; the design wants ~2/s); the keyframe colour
  outlier report runs in `vf check`, not yet at the `vf keyframes` stage.

## Ideas (not scheduled)

- Park the gen worker between jobs instead of stopping it (saves model reloads; needs a RAM-safety measurement).
- Profile FastWan attention on CPU; torch.compile cache dir.
- DINOv2 drift check (licence check first).
- CPU speed: the 30 s clip in 5-6 min target is not reachable on 4 threads (~19 min at best, docs/benchmarks.md).

## Excluded (licence)

CodeFormer, Depth-Anything Base/Large, TalkVerse, OmniAvatar; likely DOVER and ProPainter.
