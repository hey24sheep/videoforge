# Backlog

The working list of open and planned work, kept in the repo so every session starts with the same context.
Newest decisions at the top of each section. Move an item to "Done" with its commit when it lands; delete it from
"Done" once it is in CHANGELOG.md.

## Now

- **Smart harness** ([design](design/smart-harness.md)). Phases P0-P7. Building in parallel:
  - P0 heal skeleton: done (`vf/heal.py` holds the old ladder 1:1, `out/heal.json`, `VF_HEAL`; tests/test_heal.py).
    Still to confirm on the GPU PC: the demo build gives the same clip_qc.json and render hashes.
  - P2 smart checks in report mode (camera drift, colour vs keyframe, colour drift, luma pumping, no motion,
    wobble, identity curve; `vf check` colour jumps).
  - P3 hardware tiers + planner: done (see Done).
  - Later: P4 cheap fixes act, P5 expensive fixes + post-render loop, P6 learning from picks (`vf tune`),
    P7 GPU model checks (RAFT, smear, SigLIP2) after calibration on the GPU PC.
- **Review loop**: independent adversarial rescore until every area scores above 9, then fast-forward `main`.

## Done

- Smart harness P1 shot doctor: `vf lint` rules and `vf lint --rewrite` (vf/lint.py, tests/test_lint_doctor.py).
- Smart harness P3: hardware tiers + planner (`vf/hw.py tier()` used by `vf doctor`, `vf plan`, `vf setup
  --download [--bigger]`; `VF_TIER`, series/episode `tier:`). Advice only: builds do not read plan.yaml yet. The ETA
  table still needs checking against the demo on the GPU PC (P3 acceptance: within 30 %).

## Needs the GPU PC (cannot run in a cloud session)

- Verify one-process finishing (`vf/gen/finish_run.py`):
  `python -c "import glob; from vf import k6; print(k6.finish(sorted(glob.glob('cache/k6/*.mp4'))[0], 24, 60))"`.
- `python tools/bench.py` for real GPU numbers in docs/benchmarks.md.
- `vf config set VF_AI_ROOT <folder>` on the PC.
- Calibrate smart-harness thresholds (P2 report mode -> act) on labelled clips.

## Waiting on the owner

- Repository rename (needs a name).
- Donate link.
- "The Guest" episode script awaits approval before any build.
- Smart harness open defaults: learning data in committed `series/<s>/tuning.yaml`; planner only advises
  (writes plan.yaml); intended flicker must be declared (`allow_dip` / `light: flicker`); SyncNet weight licence.

## Ideas (not scheduled)

- Park the gen worker between jobs instead of stopping it (saves model reloads; needs a RAM-safety measurement).
- Profile FastWan attention on CPU; torch.compile cache dir.
- DINOv2 drift check (licence check first).
- CPU speed: the 30 s clip in 5-6 min target is not reachable on 4 threads (~19 min at best, docs/benchmarks.md).

## Excluded (licence)

CodeFormer, Depth-Anything Base/Large, TalkVerse, OmniAvatar; likely DOVER and ProPainter.
