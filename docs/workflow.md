# videoforge workflow: idea to delivered video

One path, in order. Every step names its command, what it checks, and when it blocks. The same steps run from the
terminal (`vf ...`), from the GUI (`vf gui`: each step is a checkpoint with its preview) and from an AI agent over MCP.

## Rules that apply to every step
- Open-weight models run locally: no accounts, no paid APIs, never clone a real person's voice. Their licences allow
  commercial use, some with conditions (LTX-2.5: a revenue limit; Wan2GP: not to be resold or hosted as a service);
  read [the model table](reference.md#models) before paid work.
- The Claude critics in steps 1 and 6 are optional: prompts for an agent session (Claude Code or another agent) to run.
  Without them the pipeline still runs; `vf script-qa` and `vf check` gate on local models.
- One heavy GPU job at a time (`vf status` shows what runs). Long jobs: `--detach`, then `vf wait <id>` or `vf logs <id> -f`.
- Never add flashes, dips, flicker, crash zooms or transitions nobody asked for.
- Choose the formats (`yt`, `short`, `yt4k`) before every final render: there is no default.

## 0. One command
`vf run <ep>_gen.py --formats short --detach` (stops after keyframes), review the sheet, then
`vf run <ep>_gen.py --formats short --until cut --detach` (gen, lint, voices, keyframes, release cut). `vf doctor` first on a new machine. Steps below are what it runs.

## 1. Script (gate: model rubric + blind critics)
1. Write 2-3 genuinely different drafts as `series/<s>/<ep>/script_options/<id>_<name>.md` (logline, tone, hooks advanced,
   dialogue as `- <time> WHO: text` bullets, shot list). Keep the approved previous episode as `REF_*.md`.
2. `vf script-qa series/<s>/<ep>/script_options/*.md --bible series/<s>/bible.md --ref <REF.md> --json out.json`
   Qwen3.5-9B answers 12 yes/no questions per script (hook, stakes, reveal, rising tension, dialogue, standalone, cliffhanger,
   no gore, shown not told, freshness, bible fit, surprise) from the Yes/No logits, plus editor notes. A draft must reach the
   reference mean minus 0.25 or it BLOCKs. Spoken seconds are measured (2.6 words/s) and reported; the shots must add up
   to 54-120 s with the last line inside.
   The rubric and the persona judges name the series' genre: `genre:` in the episode, else the series, else the style
   profile, else "drama"; `--genre` overrides it for one run (`vf script-qa`, `vf judge script`, `vf script-judge prompts`).
3. Blind critics (optional, needs an agent session): Opus and Sonnet as fresh agents with `prompts/script_critic.md` (scripts relabelled, different order per
   critic, no opinions passed in). Score = mean of their criteria, computed by the operator.
4. Revise at most twice, re-score, then take the winner forward.

## 2. Episode file
Write a generator script `<ep>/<ep>_gen.py` on `vf/autolayout.py` (beats with `insert()` / `talk_shot()` + lines with
acting directions) and let it write `episode.yaml`: shot lengths and `at:` times then come from the real voice lengths
(`voice_durs(out/voices.json)`, re-run after step 3). Scaffold one with `vf new <series> <ep> --no N --title T`; a worked one is `series/demo/ep02/ep02_gen.py`.
Set `episode: {no, title}` (the intro's title card shows it). `vf lint <episode.yaml>` (0 errors).
Authoring rules that matter: the AI camera never moves; props and states live in the keyframe; no mouth movement words
in motion prompts; one shot per beat, each <= 5 s of clip (dur x speed <= 5).
- Text on a prop (a log entry, a note) is written INTO the prop: `gen: {ink: {text, center, angle, size}}`
  (vf/inktext.py, carried onto the clip by the ink stamp). Never a `text` layer with `in_scene` (it looks pasted on top).
  Metal or a pressed label: `style: engrave` (or `emboss`) + `bake: true`, so the text is part of the picture the
  model animates and cannot float off a moving prop; keep the motion still.
- Talk shots keep the hands out of frame: never name a hand-held prop in their keyframe unless a hand holds it in the
  picture ("lantern glow below his face" made a lantern float). Lint warns; `vf check` reviews it.
- Lint also runs the shot doctor (warnings unless marked info; none blocks): on-screen text in a prompt (sign, letter,
  label, `reads "..."`: use `gen.ink`), a crowd or 3+ people, two cast members in one keyframe, a cast member in
  profile or from behind, transformations (turns into, morphs, becomes), flicker / strobe / lightning without
  `allow_dip: true` on the shot (`vf check` BLOCKs the dip otherwise), camera words in the motion prompt of a shot
  with a `camera:` move (a doubled move), under 1.0 s of clip on the k6 path, `last_image` on an engine that cannot
  pin an end frame, info: fastwan clips over 2 s on a machine without an NVIDIA GPU (~2.5 min per 2 s), info: a face
  close-up at the default K6 size without `hires: true`.
- `vf lint <episode.yaml> --rewrite` proposes prompt rewrites from a fixed table (no model) in
  `out/lint_rewrites.yaml` and prints a diff: camera phrases stripped from the motion prompt, gait -> "stands, weight
  shifts", grab and other hand actions -> "grip tightens", mouth words on a voiced shot without lip-sync -> "lips
  pressed together", a quoted text in the keyframe -> "with no lettering" plus a `gen.ink` proposal. It never edits
  episode.yaml: copy what you want into the episode (or its `<ep>_gen.py`).
In-person voices that must not sound like a telephone: `fx: null` on that dialogue line (the series voice default stays).

## 3. Voices
`vf voices <episode.yaml>` acts every line (directed voices, vf/voicedir.py) and writes out/voices.json;
re-run the generator so the timings follow the real takes. A line that
scores low in the delivery check (vf/gen/delivery.py: MOS + same-voice) can be re-taken, but short lines score low by nature.

## 4. Keyframes and cast
`vf keyframes <episode.yaml> --formats short` and review `out/keyframes_sheet.jpg`. Cast lock is on: a keyframe below
identity 0.40 (`cast_threshold`) is re-rolled and flagged; profile shots are unreliable for the face model, check by eye.

## 5. Clips and build
`vf plan <episode.yaml> --formats short` (optional) writes `plan.yaml`: per-shot engine, hires and device for this
machine's hardware tier and an ETA from the cache. Advice only; copy a suggestion into the episode to use it.
`vf build <episode.yaml> --formats short --preview` first, then the final once the formats are chosen.
`VF_GC=0` while iterating. Clip QC, repairs and re-rolls are automatic (`out/clip_qc.json`).
Every take a shot made is listed there (`candidates`; earlier builds' takes stay listed until the shot's keyframe,
motion prompt or engine changes). Overrule QC with `vf pick <ep> clip <shot> <seed|n>` (the build uses that take, no
re-rolls; `--window A B` sets its first clip frame) or `vf pick <ep> reject <shot> <seed|n> [--why text]` (never kept
while another take exists; name a smart-check class such as `wobble` in `--why`). A pick remembers the shot's clip
inputs: after a new keyframe, motion prompt or engine the build ignores it and says so; pick again.
`vf tune <series>` learns from those picks once there are 8: judge/cast ranking weights, smart-check thresholds
(`clipqc.TH_EXTRA`) and the heal ladder order, each within 25 % of its default. It prints the proposal; `--apply`
writes `series/<s>/tuning.yaml` (commit it; builds read nothing else), `--reset` deletes it.
It also learns from every take the builds made, with no picks needed (each build appends its takes to
`out/take_history.jsonl`; `vf archive` keeps a copy): `words:` are motion-prompt words whose takes kept failing (4+
takes over 2+ shots, a fail rate of 0.6+ and twice the series' rate for that class), which `vf lint` WARNs about
with the counts; `reroll:` is each engine's share of failed takes (5+ shots), which `vf plan` uses for its ETA.

Heal (vf/heal.py, every decision in `out/heal.json` with its rung, estimated cost and reason). The default is report:
the smart-check notes (section 6) are written and nothing else changes. A series, episode or shot that sets
`gen: {heal: {mode: act}}` (or a run with `VF_HEAL=act`) lets the cheap fixes act on the kept take:
- R0 trim: the clip window moves past a brightness dip or a frozen run when the clip is long enough. A declared dip
  (`allow_dip`, `allow_black`, `flash`, `light: flicker`) is never trimmed away. A kept R1 repair can also move the
  window, since it is chosen on the repaired clip's per-frame scores.
- R1 CPU repairs, all in one cached repair: `lock` (an unrequested AI camera move is warped back to the first kept
  frame, at most 5 % zoom; more than that is left for a re-roll), `colour_hold` (colour drift held to the first
  frames: a and b only, brightness is never touched), `deflicker` (dips and pumping pulled to the rolling median).
  No colour hold, deflicker or resynth on a shot with `allow_dip`, `flash` or `light: flicker`.
- R2 resynth: a short smear the patch cannot fix is replaced by a blend of its clean neighbours (CPU; the GPU frame
  generation version is not built yet).
- R3 regrade: a clip off its keyframe's colour is graded toward the keyframe at finishing (a, b only, strength 0.5),
  unless the episode sets `grade:` or the shot `grade: false`.
A repair is kept only when a targeted note is gone, its clip QC score is at most 0.5 worse and QC does not newly
fail. The work is bounded by a fixed cost
table: the machine tier's budget (`vf doctor`: 900 s on an 8 GB card, more on bigger ones), 600 s without an NVIDIA
GPU. An episode or series `gen.heal.budget_s` wins, then `VF_HEAL_BUDGET_S`, then the tier. At most 4
actions per shot, in the order of the series' learned ladder (`vf tune`; default trim, repair, resynth, refinish).
`gen.heal.deny: [lock, R3, ...]` (or one name, `deny: R3`) turns actions or rungs off. A shot with `retries: 0` or
a pin gets no new heal decision. Precedence: picks.yaml `heal:` > `gen.heal` (shot, episode, series) > `VF_HEAL` (a machine-wide default). picks.yaml:
```yaml
clips: {s03: {seed: 1001, engine: k6, window: [4, 53]}}   # pin: this seed and window, no re-roll, no new heal
heal: {s05: off, s06: {mode: report, deny: [lock]}}
```
`vf cut` pins every released AI take when all checks pass, the series intro's and outro's included, under
`released:` (shot -> list, latest release first, up to 8). Each pin records `job`, the cache key of the clip job it
released (engine, its settings and steps, K6 precision and `K6_*` settings, keyframe content, prompt, seed, frames,
size; changing VF_K6_PREC, or K6_STEPS for a k6 shot without its own `steps:`, therefore un-pins its releases), `src:` the released clip itself, after QC
repair and heal, `raw:` the take it came from and `heal: {repair: [...], k0, grade}`, the heal the take had. A build applies a
released pin only while the shot, unedited, makes exactly that job: then it uses `src` as is while it is in the cache
(else it replays the heal on the raw take), so a later QC or heal change cannot alter a released episode. Each format
keeps its own pin (another keyframe size is another job), and an edited shot (length, speed, steps, size, prompt)
matches none: it is made again with re-rolls and heal, and the build says so. A pin you made in `clips:` wins over
released pins, and a seed you rejected (`vf pick ... reject`) is never applied from one. A `vf cut` pin from before
`released:` (in `clips:`, `auto: true`) whose `raw:` is a K6-path take (`k6/<job key>.mp4`) still counts as a released
pin and moves to `released:` at the next cut; an older one without `raw:` keeps the pinned-take rules (no re-rolls
after an edit; `vf pick <episode> clip <shot> --clear` drops it). A rejected seed also beats such a pin.
Takes of the `fast`/`quality` profiles (the gen worker, vf/gen/video.py) get a job key too, made from the same
inputs (profile, keyframe and last-image content, prompt, seed, frames, size, steps) and what the worker's own key
holds (`GEN_VERSION`, `PROFILES`, `DEFAULT_PROFILE`, `VF_FP8_COMPUTE`), so they follow the same rules. An older `vf cut` pin of such a take in `clips:` cannot be matched to a job: the
next cut replaces it with a `released:` pin. `vf tune` does not count released pins. `vf pick <episode> clip <shot>
--clear` unpins both. The intro and outro are pinned for reproducibility; `vf check` checks the main episode. A pin
made on another engine than the shot now uses is ignored (the build says so).
Lip-sync: talking shots use `gen.talk` (vf/talk.py, InfiniteTalk acting + cut points from the silent-mouth analysis, see CLAUDE.md); `gen.lipsync` (LatentSync, 8 steps, guidance 1.0, ~2 min per 4 s shot, 3.8 GB) is the old paste-on path: faces that should act look pasted.
A shot with `speed != 1` gets its voice time-compressed by the speed automatically (`rate`); before 2026-11-06 it did
not and the mouth drifted 440 ms. Never go back to the 20-step default: it spills past 8 GB and takes hours.

## 6. Checks on the rendered video (all must pass, or be explained when you hand it over)
- `vf check <episode.yaml>` (every rendered format; `--formats` narrows it): brightness dips (> 18 % and back within 14 frames), frozen frames, SyncNet
  lip-sync offset (|offset| <= 4 frames = 160 ms, confidence >= 4) on every lip-synced shot, open mouth without voice.
  Exit code 1 = BLOCK. WARN gates to look at yourself: floating props on talk shots (out/prop_review.jpg; series
  `check_props`), loudness (true peak > -1 dBTP), colour jumps across a cut inside one scene run and keyframe colour
  outliers within a scene (`scene:` shot key; else gen shots between cards, joined by `image_from`).
  The build adds notes per AI shot to out/clip_qc.json (`smart`): AI camera move, colour off the
  keyframe or drifting, luma dips/pumping, no motion, structure wobble, identity curve. They never re-roll or fail
  (in heal act mode the cheap fixes of section 5 act on them);
  `gen: {qc: {smart: false}}` or one group (`camera_move`, `colour`, `pump`, `motion`, `wobble`, `identity_curve`:
  false) turns them off.
  A shot that really wants a dip says `allow_dip: true` (only when it was asked for).
- Review harness for a revised cut against the approved base (`vf/qa.py`, qa-11): RAFT flicker/motion, director vote
  (Qwen3.5-9B), face-quality drop (VisualQuality-R1), blind Opus + Sonnet critics (optional), see [lab-notes/review_workflow.md](lab-notes/review_workflow.md).
- Learned frame checker (`vf/framecheck.py`, runs as the last `vf run` stage, CPU only, warn-only): flags defect
  frames, predicts each shot's critic score and writes `out/framecheck_fixes.md`, the fix plan ranked by what fixed the
  same defect type before. The every-frame critic loop that trains it:
  1. `vf framecheck grids <episode.yaml>` -> `out/framecheck/<shot>.jpg` + `intent.txt` (12 fps, numbered tiles).
  2. Parallel critics with `prompts/frame_review.md`: each writes `review_<name>.md` + `labels_<name>.json`; merge
     the label files into `labels.json` in the grid folder.
  3. `vf framecheck learn <grid dir>` then `vf framecheck train` (prints held-out frame AUC and score correlation).
  4. Before rebuilding: `vf framecheck fixes record <episode> <shot> <action,...> --labels <this labels.json>` per
     fixed shot; after the next review: `vf framecheck fixes resolve <next labels.json>`; `vf framecheck fixes table`.
  It is a first pass: critics still read every frame before anything is handed over.
- Review identity (median) < 0.60 on a shot: regenerate (new seeds), keep the best, flag it. Do not hide it.
- A person watching it is the final gate. Weight story clarity and visible artifacts above polish.

## 7. Deliver
`vf cut <episode.yaml> --formats short --detach` (vf/cut.py): series intro
(its `{episode}` text = the episode label) + episode + series outro, `vf check`, joined at 60 fps ->
`out/<Name>_epNN_<Title>_FULL.mp4`, plus `_FULL_phone.mp4` (HEVC sized to < 28 MB). `--skip-build` re-joins the newest
renders. A music-only part (intro) sets `audio: {lufs: -18}`: at the dialogue target of -14 it is too loud.
Say what changed, what was not verified and what is still flawed when you hand it over.

## 8. Close out
`vf archive <episode.yaml>`: voice takes (directed lines; plain TTS lines keep their settings), voice refs, keyframes, cast refs and settings go to `<episode>/archive/`, so a
lost render can be made again; commit that folder with the episode.

## Known limits (not bugs in the finishing chain)
- Kandinsky 6 output is 24 fps with a 4-frame cadence from its temporal decoder; the 60 fps conversion keeps that cadence
  (final alternation 0.16-0.31 vs raw 0.14-0.22). Faces drift off the cast anchor in some shots (one test episode: a close-up at 0.54,
  two wide shots at 0.48 and 0.57, all flagged).
- LatentSync redraws the lips, so lipstick colour is not preserved (muted natural red).
- The director vote can wrongly block a change a person already approved: it is advisory then.
