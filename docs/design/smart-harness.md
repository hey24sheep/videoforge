# Smart harness (heal, doctor, planner, learning)

Status: being built in phases (see "Phases"). P0-P4 and P6 are built (P5 is not); P4 still needs calibration on the GPU PC before any
series turns act mode on. Progress is tracked in [docs/backlog.md](../backlog.md).
Every phase keeps the CPU path working and the 8 GB / one-heavy-model rule.

## Summary

**Phases** (each can ship on its own; ordered by value and risk):
- **P0 Decision skeleton.** Move the existing re-roll ladder (vf/stages.py:574-600) into a new `vf/heal.py` with the same behaviour, and write `out/heal.json`. Acceptance: the demo renders to the same hashes and picks the same takes.
- **P1 Shot doctor.** New deterministic `vf lint` rules plus `vf lint --rewrite`, which proposes prompt text and never edits episode.yaml. CPU only.
- **P2 Smart checks, report only.** CPU measurements in clipqc: unrequested camera move or drift, colour against the keyframe, colour drift within a clip, luma pumping or dips, no motion, structure wobble, identity over time. In `vf check`: colour jumps across cuts and keyframe colour outliers within a scene. Synthetic-clip tests.
- **P3 Planner.** `vf plan <ep> --formats` writes `plan.yaml` (engine, hires, device, seconds, still suggestion) and prints an ETA from the cache state and the machine probe. A value the user sets always wins.
- **P4 Cheap fixes act automatically.** Trim, lock-stabilise, colour restore toward the keyframe, colour hold, deflicker, frame resynthesis (VFG on GPU, blend on CPU). Bounded budget, overrides in picks.yaml, and `vf cut` pins released takes.
- **P5 Expensive fixes.** Re-roll with a fixed list of prompt suffixes, opt-in engine escalation (ltx/wan22), lip-sync redo with the measured offset, and a post-render loop (`vf check --fix`, `vf cut --heal N`). Needs the GPU PC to validate.
- **P6 Learning from picks.** `vf pick clip|reject`, every take's candidates recorded, and `vf tune <series>` writes a committed, bounded (±25 %), resettable `series/<s>/tuning.yaml`. Builds read only that yaml, never a machine-local ledger.
- **P7 GPU model checks.** RAFT face/mouth residual (`vf/gen/flowqc.py`), Qwen tile smear (`vf/gen/smear.py`) and SigLIP2 morph (`vf/gen/framefeat.py`), each promoted only after calibration on the GPU PC's labelled clips.

**Decisions for the owner:**
1. Should new checks start in report mode and become active per series after calibration? And should `vf cut` pin released takes automatically, so later QC changes never alter a released episode?
2. Engine escalation to ltx: its licence only allows commercial use under $10M revenue. Proposed default is no escalation; each series opts in with `gen.heal.escalate`.
3. Colour reference: the keyframe only (this restores the intended look), or also the scene median (this homogenises, which is close to grading)?
4. The stabilise crop is capped at 3 %. Fixing an unrequested AI camera move needs up to about 5 %. Is that allowed?
5. May heal add fixed suffixes to motion prompts on a re-roll (for example "static locked-off camera")?
6. Default heal budget: proposed 900 s on GPU and 600 s on CPU of estimated extra AI work per build.
7. Where learning data lives: committed series files (proposed) or machine-local only.
8. The SyncNet weights' licence is ambiguous (docs/reference.md). Heal would rely on them more.
9. Should the planner only advise and write plan.yaml (proposed), or may `vf build` re-plan by itself?
10. Deflicker and the dip check: proposed rule is that intended flicker must be declared (`allow_dip` or `light: flicker`).

## Design

## 0. Principles
- **One controller.** `vf/heal.py` holds policy only and does no pixel work. Pixel work stays in the modules that already do it: clipqc.repair, k6._grade/_expo, stages re-rolls, talk.stage, k6.finish lip-sync.
- **Measure, then decide.** Measurements are memoised and keyed by content (memo.py rules). Verdicts are pure functions that take thresholds as arguments. Today `clipqc.TH` sits in the `_analyze` version hash (`clipqc._version`), so any tuning re-analyses every clip. Moving thresholds into `verdict(rep, th)` means per-series tuning never invalidates a cache.
- **Same inputs, same decisions.** A build's decisions come only from cached measurements, episode/series yaml, picks.yaml, plan.yaml and tuning.yaml. The budget uses a fixed table of estimated costs, not the wall clock. A wall-clock cap exists only as a logged safety stop.
- **Learning is offline.** Only an explicit `vf tune` changes the committed tuning.yaml. Builds never read `cache/framecheck/fixes.jsonl` or other machine-local data.
- **Restore, never stylise.** Colour is moved toward the approved keyframe. The stabiliser undoes AI camera motion. Nothing adds a look, transition or effect.
- **CPU path.** A check or fix that needs CUDA (judge, smear, RAFT, VFG resynth, lip-sync) is skipped with one note per build. The `_judge_off` pattern (stages.py:381) is reused as a shared `heal.capabilities()`.

## 1. Architecture and data flow
```
vf lint (+doctor rules, --rewrite) -> vf plan (plan.yaml) -> spec.load (picks + plan merged under explicit keys)
-> stages.keyframes (+ keyframe colour-outlier report per scene)
-> stages.generate loop: _make_clips -> clipqc.analyze (+ clipqc.measure_extra) -> _run_judge -> cast.clip_gate
   -> heal.classify -> heal.decide(budget, policy, overrides) -> remedy -> log (out/heal.json)
-> best take -> best_window -> k6.finish (grade ref = keyframe when heal decided colour restore) -> render
-> vf check (+ colour_jump, identity curve) -> heal.post (check --fix -> picks.yaml heal entries, auto: true)
-> vf cut --heal N (rebuild affected shots from cache, re-check, at most N rounds) -> pins written to picks.yaml released:
```
Where each piece plugs in:
- **NEW `vf/heal.py`** (pure Python, CPU-testable):
  - `CLASSES`, `REMEDIES` (ladders), `classify(rep, judge_v, cast, hints, th) -> [Failure(cls, sev, frames, evidence)]`
  - `decide(state, failures, budget, cfg) -> Action`, `Budget`, `Log` (writes out/heal.json)
  - `post(check_json, spec) -> {shot: [Action]}`, `capabilities()`, `tune(series)` (the CLI for `vf tune`)
- **`vf/stages.py:generate`.** Replace the if/elif ladder at lines 574-600 with `heal.decide`. Generalise the job mutation at lines 533-536 (seed, plus engine, plus prompt suffix). Pass the heal grade into `_k6_finish_opts` (line 727). Pass new terms into `best_window` through `per_frame_bad`.
- **`vf/clipqc.py`.**
  - New memoised `measure_extra(clip, ref_image=None)`: LF camera path stats from `_path`, per-frame Lab mean/std, luma series, motion energy, background flow residual.
  - New `verdict(rep, extra, th)`.
  - New plan actions in `_repair`: `lock` (warp to the frame-0 path, not the smoothed one), `colour_hold`, `deflicker`, `resynth`.
- **`vf/k6.py`.** `_grade` / `_expo` are reused as they are. A heal colour restore passes `grade=dict(ref=<keyframe>, strength=s)` when the episode has no `grade:`.
- **`vf/lint.py:lint`.** New rule functions plus `rewrites(spec) -> [(shot, key, old, new, why)]`.
- **`vf/checks.py`.**
  - New gates: `colour_jump` (adjacent shots in one scene run) and `identity_curve` (WARN).
  - New `CHECKER_SRC` entries.
  - `check(..., fix=False)` calls `heal.post`.
- **`vf/picks.py`.** New sections `clips:`, `reject:` and `heal:`. `vf pick` gets the kinds `clip` and `reject`. New `apply_clips(spec)` is called next to `apply_keyframes`.
- **NEW `vf/plan.py`.** Reuses `setup._gpus/_ram/_cpu`, `k6._nvidia`, `k6._clip_key` plus `fhash.cache_dir('k6')`, `k6._fin_key` and `talk._clip_path` for the cache probe, and `stages._video_jobs` to build the would-be jobs.
- **`vf/framecheck.py`.** Add build-time actions to `ACTIONS` (resynth, regrade, lock, trim, escalate). Heal appends resolved outcomes to the ledger; before and after both come from QC, so they resolve at once. `vf tune` reads `policy()`.
- **`vf/talk.py:stage`.** The re-roll loop around lines 394-421 also re-rolls on SyncNet failure, not only on the silent-mouth cut.

## 2. Failure taxonomy -> check -> remedy

Ladder rungs, cheapest first:
- **R0** trim / best window (0 s)
- **R1** CPU repair: patch, stabilise, lock, colour_hold, deflicker (~2-5 s)
- **R2** frame resynth: GPU VFG, CPU blend fallback
- **R3** re-finish with a grade/exposure ref (~30 s GPU, ~2 s CPU)
- **R4** lip-sync redo (~2 min)
- **R5** re-roll the seed
- **R6** re-roll with a fixed prompt suffix
- **R7** engine escalation (opt-in)
- **R8** stop, flag, and give a doctor suggestion (`vf pick keyframe`, restage)

Threshold sources: **E** = existing code (cited); **est** = estimate that must be calibrated before act mode on the labelled sets (framecheck labels.json, the 16 judge clips in vf/gen/judge.py).

| Class | Signal / threshold | Source | Where | Ladder | CPU |
|---|---|---|---|---|---|
| Transient smear (1-5 frames) | transient events, fail >= 3 % (busy 4.5 %), patchable rules | E clipqc.TH | clipqc.analyze | R0, R1 patch, R2 resynth, R5 | yes (R2 only blends on CPU) |
| Persistent smear / melt (face, hands) | smear.py tile p(smear) (calibrate); RAFT face p99 residual (absolute, est) | E smear.py / flowqc.py (not wired) | P7, after cheap checks, face/hand shots only | R5, R7 ltx (hands), R8 | skipped with a note |
| Morph / identity drift | SFace curve at ~2/s: median < thr + margin 0.04 fails (E); drop > 0.08 first->last third (est); SigLIP2 frame cosine dip (est) | E cast.clip_gate/clip_scores; framefeat.py | clipqc.measure_extra calls cast.clip_scores with n=10 | R0 (early window), R5, R8 keyframe suspect | yes (YuNet/SFace opencv; SigLIP2 CPU) |
| Pop-in / vanish | judge `appear`; sudden z > 12 and area > 3 % | E judge.py, clipqc | existing | R5, then R8 keyframe suspect when the same question fails twice (E) | judge GPU only |
| AI lettering | judge `text` | E | existing | R5, R8 suggest `gen.ink` | GPU only |
| Prop persistence / intent | judge custom questions, `_persist_questions` | E | existing | R5, R6, R8 | GPU only |
| Camera jitter (HF) | rms/peak against TH (locked 0.7/2.0 px) | E clipqc | existing | R1 stabilise (E), R5 | yes |
| Unrequested move / AI drift | from `_path`: net translation > 2.5 % of short side, \|log s\| > 0.03, rotation > 0.8 deg, monotonic (end > 0.7 x max); x1.5 with the people hint | est | measure_extra | R1 lock-to-frame-0 when the crop needs <= cap (decision 4), R6 suffix "static locked-off camera", R7 wan22 (3-7x steadier on static shots, model_research.md) | yes |
| Doubled move | an AI move above while `camera:` also moves | est | verdict | same as above, at higher severity | yes |
| Structure wobble | background flow residual vs the global similarity, p95 > 1.0 px work-res (est), faces masked out | est | measure_extra (DIS flow, already used in `_mouth`) | R5, R6, R7 wan22 | yes |
| Colour off the keyframe | ΔE_ab between the clip's mid-frame Lab mean and the keyframe > 6 (est; CIE JND ~2.3) | est; Lab stats from k6._lab_stats | measure_extra(ref=keyframe) | R3 grade toward the keyframe at strength 0.5 (a,b only, the `_grade` rule), R5 | yes |
| Colour drift in a clip | ΔE vs frame 0 rising > 4, or chroma/contrast std ratio > 1.15 (FastWan showed x1.37 contrast and x1.5 chroma, benchmarks.md) | est | measure_extra | R1 colour_hold (generalise fastwan_batch's per-clip YCbCr match to a smoothed per-frame transform), R5 | yes |
| Scene grade inconsistency | keyframe Lab mean > 8 ΔE from the scene-run median; scene = explicit `scene:` shot key, else shots linked by `image_from`, else consecutive gen shots with no card between | est | stages.keyframes report + checks.colour_jump | R8 suggest `vf pick keyframe` (approved stills are never changed); R3 only with `heal.colour: scene` (decision 3) | yes |
| Exposure level | clip median L vs target 0.36 | E k6._expo (K6 path only) | — | the wan/fast profile path has no expo: add R3 there in P4 | yes |
| Exposure dip / pumping in a clip | dip > 18 % within 14 frames and back (E GATES, applied at clip level); detrended HF luma amplitude > 3 % (est) | E checks.GATES | measure_extra | R0 window, R1 deflicker (gain toward the rolling median; skipped when `allow_dip` / `flash` / `light: flicker`), R5 | yes |
| Frozen / no motion | raw-clip motion energy < ε while the motion prompt asks for motion (est); final: >= 6 identical frames (E) | E checks.playback | measure_extra, checks | raw: R5; final (usually speed or end of clip): lengthen TAIL_S or move the cut, R8 | yes |
| Lip-sync offset | \|offset\| > 4 frames | E checks.sync | checks / heal.post | gen.lipsync: R4 with offset corrected by -offset x 40 ms (once); talk: re-roll the talk seed | GPU only |
| Lip-sync weak | conf < 4 | E | heal.post | R4 musetalk <-> latentsync, or `late: true`; talk re-roll | GPU only |
| Open mouth, no voice (talk) | > 100 ms | E checks.silent_mouth, talk.py | existing | move the cut point (E), talk re-roll (E) | talk venv |
| Mouth moving under voice-over | clipqc mouth spans | E | existing | R0 window excluding the spans, R5, R8 suggest "lips pressed together" | yes |
| Floating prop | props WARN | E | existing | R8 suggestion only | GPU only |
| Black / blown / flicker frames | qc.check_shot | E | existing | report | yes |
| Loudness | true peak > -1 dBTP | E audio.limit -1.6 | existing | re-mix with ceiling -2.0 (deterministic) | yes |

**Combining failures.** All R0/R1 repairs for every class are applied in one `_repair` plan. After that, the most severe remaining class picks the next rung. Severity weights reuse the current scores: judge fail +5 and cast fail +5 (stages.py:557, 569).

## 3. Budget and stop rules
Each step is checked in this order:
1. A user pin wins. `picks.clips` pins, `gen.retries: 0` and `heal: off` mean no action, except the cast gate (keeps today's rule).
2. Stop on a pass. Report-mode failures do not count.
3. Stop when the error is not fixable by a seed (`_seed_fixable`, E).
4. Stop when the same class persists after two different rungs of the same family. This generalises "keyframe suspect" and ends in R8 with a flag.
5. Stop when the score has not improved over the last two attempts (< 0.25, est).
6. Per-shot caps: re-rolls <= `retries` (E, default 2); escalations <= 1; R4 <= 1; total actions <= 4.
7. Per-build budget: the estimated cost of the next action must fit in the remaining `budget_s`. Costs come from the ETA table (§5); the wall clock is not used. The default on CPU is lower.
8. The thermal guard and gpu_lock stay unchanged.
9. Post-render rounds <= `--heal N` (default 1).

Every step logs to out/heal.json:
`{shot, attempt, seed, engine, classes, measurements, action, rung, why, est_cost_s, result_score, skipped: [why]}`.
A summary line is printed for each decision, and `clip_qc.json` gets `heal` and `candidates` per shot.

## 4. Config surface
```yaml
# episode/series/shot gen (merged like other gen keys)
gen:
  heal: {mode: report|act|off, budget_s: 900, escalate: [], prompt_fix: false, deny: [], colour: keyframe}
  qc: {camera_move: false, colour: false, pump: false, wobble: false, identity_curve: false}  # per-shot opt-outs (existing qc: block)
  scene: harbour        # optional shot key for scene runs
# picks.yaml
clips:  {s03: {seed: 2001, engine: ltx, window: [4, 124]}}   # pin; vf cut writes these
reject: {s03: [{seed: 1001, why: smear}]}                      # vf pick reject
heal:   {s03: off}  |  {s03: {deny: [escalate], mode: report}}
# <ep>/plan.yaml (vf plan): per shot {engine, hires, still, seconds, device}, machine fingerprint, made_at
# series/<s>/tuning.yaml (vf tune): threshold offsets (bounded), ladder order, sample counts; delete = reset
```
- **Env** (register in vf/config.py so `vf config set` accepts them): `VF_HEAL` (off|report|act), `VF_HEAL_BUDGET_S`.
- **New commands in vf/ui.py GROUPS:**
  - Make: `plan` — "per-shot engine, size, device and ETA for this machine". Example: `vf plan series/x/ep02 --formats short`.
  - Check: `tune` — "learn QC thresholds and fix order from your picks (bounded, resettable)". Example: `vf tune series/x [--apply|--reset]`.
  - Add both to `OWN` and `LIGHT`.
- **New flags on existing commands:** `vf lint --rewrite`, `vf check --fix`, `vf build --heal MODE`, `vf cut --heal N`, `vf pick ... clip|reject`.
- **ui lists:** add `plan` and `tune` to `PATH_CMDS`, and `--heal` to `VALUE_OPTS`.
- **MCP (optional):** a `plan` tool.

## 5. Planner (`vf plan`)
**Probe.** nvidia present (`k6._nvidia`), VRAM (`setup._gpus`), RAM total/free, core count, CPU AMX flag from /proc/cpuinfo.

**Cache state, per shot.** Is the clip key present? Is the finish key present? Are the K6 prompt embeddings present in `cache/k6_emb`? A missing embedding means the 16 GB encoder pass and roughly 20 GB of free RAM: warn.

**Rules.** User keys win. Nothing changes for a cached shot.
- Talk shots: GPU only. On CPU they are an error-level note.
- Gait, hand or grab actions with `ltx` in `heal.escalate`: ltx. Otherwise k6 with the doctor warning.
- Static or prop shots with no people, or `last_image: same`: wan22 if it fits the budget.
- Cast close-ups: `hires: true` when VRAM >= 8 GB.
- CPU: fastwan for every motion shot. Suggest `still: true` when the motion prompt asks for nothing to move. Use the tiny VAE for previews and bf16 for a final. `seconds` is clamped to dur x speed + tail.
- Steps never change (quality rule).

**ETA table** (defaults; refined from measured lines kept in `cache/timings.json`, parsed by vf/progress.py):
- k6: 78 s per clip; hires 258 s
- ltx: 47 s plus about 86 s load per batch (est)
- wan22: about 300 s plus about 86 s
- wan/fast: 50 s
- fastwan per clip: 3 x 46.6 s x (L/13)^1.82 + 5 s decode + 14 s load, scaled by 4/threads (exponent derived from benchmarks.md; scaling is an estimate)
- talk: about 8 min per shot; keyframe: 12 s
- finishing: 30 s per clip on GPU, 2 s on CPU
- render: GPU 41 s cold per 60 s; CPU preview 10.5 s per video second with one render job (the default; the demo, 2026-12-08), ~2.9x faster with
  `VF_RENDER_JOBS=4`, CPU final 223 s per video second
- expected re-rolls: 1 + p_fail x retries, with p_fail taken from earlier heal.json files (default 0.3, est)

**Precedence.** Explicit shot gen > picks `clips` pin > plan.yaml > episode/series gen defaults (only for keys that neither sets) > engine defaults. This merge goes in `spec.load` next to `picks.apply_keyframes`.

**Machine mismatch.** If a plan made for another machine names an engine this machine cannot run, the build warns and names `vf plan`. It never swaps silently.

## 6. Shot doctor (vf lint additions; deterministic)
New rules:
- Text on screen in the keyframe or motion prompt (sign, letter, newspaper, screen reads, written, label): suggest `gen.ink`.
- Crowded faces (>= 3 people, crowd, group): identity drift and pop-ins.
- Two cast members in one keyframe: the cast lock is weak.
- Profile or back-of-head wording: SFace is unreliable.
- Transform words (turns into, morphs, becomes): the model will smear.
- Flicker or strobe light without `allow_dip`: `vf check` will BLOCK. Ask the author to declare it.
- A `camera:` move plus camera words in the motion prompt: a doubled move.
- Shot shorter than the engine's minimum useful clip (k6: 4 skipped frames plus the window; 1.0 s, est): warn.
- Shot longer than the clip length (exists).
- On CPU: fastwan clips > 2 s cost about 2 min each (info).
- `last_image` on an engine without support (`Engine.last_image`).
- Face close-up without `hires` (info).
- Mouth words widened to all shots that carry a voice line (exists).

`--rewrite` writes `out/lint_rewrites.yaml` and prints a diff. It strips camera phrases, turns gait into "stands, weight shifts", turns a grab into "grip tightens", adds "lips pressed together", and proposes ink for text. Each rewrite is a fixed regex-to-text table: no local model. A Qwen3.5-9B `--deep` pass is not recommended until the rule hit rates show a gap.

## 7. Cache-key implications
- **clipqc measurements.** New measurements go in a separate memo, `measure_extra`, so existing `_analyze` keys stay intact. Refactoring TH into `verdict()` changes `_analyze` once; that costs about 1-2 s per clip to re-measure. If scores change, a different best take or window could be chosen for old episodes. That is why `vf cut` pins (§4) and report mode come first.
- **Repairs.** `_repair` keys on its plan dict, so new actions get new keys automatically. Bump `VERSION + '-repair'` only when existing actions change.
- **Colour restore.** It changes `k6._fin_key` (the grade arg) only for the healed shots.
- **Escalation and prompt suffixes.** Each gives a new `k6._clip_key` through the job. Earlier takes stay cached, so a rebuild repeats the same decisions instantly.
- **plan.yaml / tuning.yaml / picks.yaml.** Read as data. They change clip keys only through the job fields they set. tuning.yaml thresholds affect decisions, never measurement keys.
- **checks.py.** New gates get `CHECKER_SRC` entries so cached verdicts expire when the checker code changes (the 2026-12-07 lesson).
- **Render cache.** Do not touch layers/render/gpu/camera/enc.
- **Determinism.** The heal decision code is not memoised and is recomputed every build. It must stay a pure function: no wall-clock decisions and no reading of machine-local ledgers.

## 8. What can be built and tested where
- **Here, on CPU:**
  - heal.py logic: table-driven unit tests
  - all new clipqc measurements, on synthetic numpy clips (pan, zoom, roll, colour ramp, luma pump, freeze, local wobble) plus clean controls
  - lint rules and rewrites
  - plan.py with mocked probes and cache hits
  - picks and tune bounds
  - the `generate` integration with a mocked bridge and k6.clips (extend tests/test_generation.py)
  - colour_hold, deflicker and lock repairs; colour restore through `_grade` on CPU
  - the fastwan CPU end-to-end smoke test (~2 min per clip; ask before long runs)
- **GPU PC only:**
  - judge, smear.py, flowqc RAFT, VFG resynth, lip-sync R4, talk re-rolls, ltx/wan22 escalation
  - threshold calibration on the labelled clips
  - real ETA numbers
  - before/after BLOCK counts on real episodes

## 9. Phases, with tests and acceptance
- **P0 skeleton.**
  - Work: heal.py with the current ladder ported 1:1; out/heal.json; `VF_HEAL`.
  - Tests: replay synthetic report/verdict sequences and get the same keep/re-roll/flag decisions as today.
  - Acceptance: the demo build gives the same clip_qc.json and render hashes; every decision is logged.
- **P1 doctor.**
  - Work: lint rules and `--rewrite`.
  - Tests: one positive and one negative phrase per rule, taken from real defects.
  - Acceptance: tracked series gain no new errors; lint takes under 1 s.
- **P2 checks, report only.**
  - Work: measure_extra, verdict, colour_jump, keyframe scene outliers.
  - Tests: synthetic suite.
  - Acceptance: 100 % recall at the stated magnitudes and 0 false positives on clean synthetic clips. On the GPU PC, a precision/recall table on the labelled sets before promotion.
- **P3 planner.**
  - Work: `vf plan`, plan.yaml, the merge rule.
  - Tests: probes for a CPU-only, an 8 GB and a 12 GB machine; cached shots; precedence.
  - Acceptance: an explicit key always wins; ETA is within ±30 % of the measured demo on the GPU PC.
- **P4 cheap fixes active.**
  - Work: R0-R3, budget, overrides, pins at `vf cut`.
  - Tests: pin precedence; `VF_HEAL=0` behaves like P0; synthetic defects end below threshold.
  - Acceptance: a clean demo rebuild gives identical hashes.
  - Built (2026-12-08): `heal.settings` / `decide_cheap` / `Budget` (pure), `clipqc.heal_repair` (plan keys
    `lock`, `colour_hold`, `deflicker`, `resynth`, only when asked for: older plans keep their keys),
    `clipqc.lock_crop` (the crop the lock needs = the window every warped frame covers, so a one-way pan of d
    needs d, not 2d), `clipqc.heal_frames` (R0 window terms), `stages._heal_take`, picks `clips:` / `heal:`,
    `picks.pin_takes` (called by `vf cut` after a passed release), `vf pick ... clip`. Not built: GPU frame
    generation for R2 (CPU blend only), R3 on the wan/fast profiles (no finish step there), `vf build --heal`.
    A healed take keeps its original QC verdict in clip_qc.json; the repaired clip's QC is in out/heal.json.
    Keep rule: a repair stays when a targeted class is gone, its QC score is at most 0.5 worse and QC does not newly
    fail. `colour_hold` matches a and b only (never L); colour_hold, deflicker and resynth skip `allow_dip` / `flash` /
    `light: flicker` shots; the R0 window terms apply only when a trim was decided.
- **P5 expensive fixes and post-render loop.**
  - Work: R4-R7, `check --fix`, `cut --heal`.
  - Tests: with mocked bridge and k6.
  - Acceptance on the GPU PC: fewer BLOCKs on 3 episodes and total time within budget.
- **P6 learning.**
  - Work: clip/reject picks, every take's candidates in clip_qc.json, `vf tune`. The ranking adds a bounded weighted term to the QC score.
  - Rules: no change before 8 picks; bounds ±25 %; `--reset`.
  - Tests: synthetic pick histories.
- **P7 GPU model checks.**
  - Work: flowqc, smear and SigLIP2 behind calibration, in one GPU pass per attempt under gpu_lock.
  - Acceptance: precision >= 0.8 on the labelled set before act mode.

## 10. Notes
- **Licences.** Nothing new is needed through P6. SigLIP2 (framecheck) and RAFT (BSD-3) are already in the repo. Excluded: CodeFormer, ProPainter, DOVER and Depth-Anything B/L. Check the OCR weights before using them.
- **Research item #2 (park the gen worker instead of stopping it).** It cuts the cost of every heal re-roll (judge reload); the ETA table should include it.

### Critical Files for Implementation
- /home/user/videoforge/vf/stages.py
- /home/user/videoforge/vf/clipqc.py
- /home/user/videoforge/vf/lint.py
- /home/user/videoforge/vf/checks.py
- /home/user/videoforge/vf/picks.py
- /home/user/videoforge/vf/k6.py
- /home/user/videoforge/vf/ui.py
- /home/user/videoforge/vf/framecheck.py

## Decisions (owner, 2026-12-08)
1. Rollout: report first; act per series after calibration. `vf cut` pins released takes.
2. Engine escalation: opt-in per series (`gen.heal.escalate`), AND ask the user (prompt) before each escalation
   (interactive y/n; detached/MCP jobs record it as a pending suggestion instead of escalating).
3. Colour reference: keyframe only; scene mismatches reported with a `vf pick keyframe` suggestion.
4. Allowed: fixed prompt suffixes on re-roll; stabilise crop up to 5 %; budget 900 s GPU / 600 s CPU.
Open (defaults proposed, not yet asked): learning data in committed series/<s>/tuning.yaml; planner advises only
(writes plan.yaml); intended flicker must be declared (allow_dip / light: flicker); SyncNet licence check.

## Hardware tiers (owner add-on; detail in P3)
One shared function (vf/hw.py `tier()`): probe nvidia-smi VRAM, RAM, cores/AMX -> tier name + budget.
Used by: `vf doctor` (report tier, implied models/budget, what an upgrade unlocks), the planner (engines, hires,
judge model, retry/heal budget), `vf setup` (download only the tier's models; offer bigger ones, never unasked).
Default stays 8 GB / CPU. Overrides: VF_TIER env, `vf config set VF_TIER`, series `tier:`. The tier enters cache
keys only through the job fields it changes (engine, size, model id), never as a raw key part.

Built in P3 (vf/hw.py, `vf plan`, `vf doctor`, `vf setup --download [--bigger]`):

| Tier | Machine (probe) | Suggested engine | Engines it may run | `hires` suggested on | Judge | Heal/retry budget | VRAM cap per process | `vf setup --download` |
|---|---|---|---|---|---|---|---|---|
| `cpu` | no NVIDIA GPU | fastwan | fastwan | never | none (CUDA only) | 600 s | - | base, fast |
| `gpu8` | any NVIDIA card (8 GB measured) | k6 | all; wan22 / quality slow under 32 GB RAM | cast close-ups | Qwen3-VL-4B | 900 s | 7.2 GB (today's default) | base, fast (`--bigger`: + lora, gguf) |
| `gpu12` | 12+ GB VRAM, 32+ GB RAM | k6 | all | shots with people | Qwen3-VL-4B | 1350 s | 10.8 GB | base, fast, lora, gguf |
| `gpu16` | 16+ GB VRAM, 32+ GB RAM | k6; wan22 for static shots with no people | all | every K6 shot | Qwen3-VL-4B | 1800 s | 14.4 GB | base, fast, lora, gguf |
| `gpu24` | 24+ GB VRAM, 64+ GB RAM | k6; wan22 for static shots with no people | all | every K6 shot | Qwen3-VL-4B | 2700 s | 21.6 GB | base, fast, lora, gguf |

- Fetch sets are vf/gen/fetch_models.py's: `base` (Wan2.2 text encoder and VAE, shared with fastwan), `fast` (FastWan,
  TI2V-5B Turbo, the tiny decoder), `lora` + `gguf` (the Wan2.2 I2V A14B quality model, Apache-2.0). Every other model
  still downloads on first use, as before.
- On every tier: `last_image: same` suggests wan22 (the engine that pins the end frame) where it is not slow; ltx is
  never suggested (licence, decision 2); talking shots and missing key frames on `cpu` are error-level notes.
- Precedence: episode `tier:` > series `tier:` > `VF_TIER` > the probe; `auto` passes to the next. An override can
  only lower the tier. The VRAM cap is a `vf setup` suggestion (`VF_PROC_VRAM_GB`), applied only with `--apply`.
- Builds read neither plan.yaml nor, except for the act-mode heal budget (the tier's `budget_s` when no
  `gen.heal.budget_s` or `VF_HEAL_BUDGET_S` is set), the tier, so no cache key changed (tests/test_hw.py checks the
  clip and finish keys).
- Left out: no larger judge or keyframe model exists in the code (only Qwen3-VL-2B/4B, Z-Image-Turbo, FLUX.2 Klein 4B),
  and none is named. FLUX.2 Klein 9B and Qwen3-VL-8B were not added: the first is under a non-commercial licence, the
  second is not in the code (adding a model is a separate, licence-checked change). LTX stays opt-in (revenue cap).

## Built in P6 (vf/tune.py, picks.yaml `clips:` / `reject:`)
- Every take is a `candidates` row in out/clip_qc.json (seed, engine, attempt, score, qc_score, judge, cast,
  cast_fail, repaired, rungs, rejected, kept, smart classes, fp). Records only: the kept take and every key are
  unchanged. `score` has no reject penalty. `fp` fingerprints the clip inputs (keyframe image content, motion prompt
  as sent, engine; stages._clip_fp). A build lists the earlier build's candidates with the same `fp` first (a take
  made again keeps its place with the new record; `n` renumbered), so pin -> rebuild keeps the tune evidence; a new
  keyframe, prompt or engine starts the list again.
- A `clips:` pin sets the job seed (same job = same clip key), stops QC and cast re-rolls for the shot and uses the
  pinned window start. A rejected take scores +100 and counts as a fail, so it is kept only when nothing else exists.
  Pins and rejections carry the `fp` of the take they were made from: another `fp` = stale, ignored and logged. An
  explicit shot engine wins over a pin (a pin for another engine is ignored); a pin's unknown engine stops the build
  before keyframes. A `clips:`, `reject:`, `heal:` or `keyframes:` section that is not a mapping is ignored (warning).
- `vf tune`: weights from pairwise preferences where the QC ranking disagreed, thresholds from false alarms (pinned
  take with the note) against misses (`--why` names the class, no note), ladder by a Beta mean shrunk toward the
  default order. Bounded +-25 %, nothing before 8 picks, deterministic, `--reset` deletes the file.
- Builds read the weights and `th_extra` (clipqc.verdict_extra `th`); act mode orders the P4 cheap rungs by
  `ladder` (heal.decide_cheap); the P5 rungs are not built.
- `vf cut` pins are `auto: true` (vf tune skips them) and carry the act-mode heal the take had (`heal: {repair, k0,
  grade}`); a build replays exactly that on the pinned take. Since review 15 they live in `released:`, one per clip
  job key (k6._clip_key), so each format keeps its own and an edited shot matches none; an older `auto` pin in
  `clips:` whose raw take is `k6/<job key>.mp4` is read as a released pin and moved there at the next release.
  A rejected seed (`reject:`) is never applied from a released pin.
