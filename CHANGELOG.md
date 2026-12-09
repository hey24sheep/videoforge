# videoforge changelog

## Unreleased
- Text-to-video shots (`engine: fastwan` with no keyframe) are prompted with the style's look (`t2v_prefix`, else
  `prompt_prefix`) and a neutral motion phrase. They got the image-to-video wrapper ("cinematic live-action
  footage ... steady on a tripod, consistent identity and wardrobe, stable anatomy, lips closed"), which drew tripods
  and people into empty scenes and dropped the style's look. The realistic, isometric and papercraft styles get a
  `t2v_prefix` that names no figures. Text-to-video clips are made again once; image-to-video prompts are unchanged.
- `gen: {engine: fastwan}` is text-to-video too: a shot with a `motion:` prompt and no `image:` / `keyframe:` makes its
  clip from the prompt alone (the clip's first frame then stands in for the keyframe in QC, heal and archive), so a
  machine without a GPU makes AI footage end to end. `vf lint` reads such a prompt as the scene (steam from the stall
  it names is not "from nowhere"). Clip runners (fastwan, ltx, wan22, k6) now get HF_HOME = `VF_HF_HOME` (default
  `<AI root>/models/hf`) like the gen worker: before, a runner downloaded its ~23 GB model again into ~/.cache.
- Review 31m (twelfth scoring round). **One-time cost: every render segment re-renders once** (render.py changed): a
  fade or dip between shots with different `look:` grades each side with its own look (the incoming look was applied
  to the outgoing shot). `vf check` ignores a brightness dip smaller than 6 levels (a title swap on a near-black card
  blocked it). `vf lint` checks `color` / `tint` / `top` / `bottom` of every layer as `#rrggbb`; `vf cut` rebases a
  `%04d` frame pattern. AI clips, voices and keyframes are kept.
- Review 31n (thirteenth scoring round). `vf lint` now stops, before voices and clips, on: a gen `image:` /
  `last_image:` that does not exist, an `image_from:` that names no gen shot with an image or keyframe, a shot with no
  first frame on an engine that cannot make video from text (or a `still: true` shot without one), and `synth:`
  sources with an unknown parameter or a value they cannot render (`synth:rain?intensty=`, `notes=A4` without `@t`).
  A dip between shots with different looks passes through each look's own graded black (it went to pure black). A
  text-to-video shot's stand-in keyframe is the kept take's first frame. The final join writes its file list as
  UTF-8 (a non-ASCII path failed on Windows). Patterns under a folder named with `[` (`intro [v2]/frames/*.png`)
  resolve. Every render segment re-renders once (with the round 31m change).
- Review 31o. Frame patterns under a folder named with `[` render (they loaded, then failed at render); `?`
  patterns resolve in the series folder. `vf lint` checks talk shots' `image:` (and asks for a face), follows
  `image_from:` chains and numeric ids as the build does, rejects `synth:` lengths of 0 / negative / nan and negative
  seeds, and names `last_keyframe` (never supported: use `last_image`). A `synth:` music source lasts the episode
  (it looped a 4 s clip with a dip at every seam); an audio item's `dur:` sets a synth's length.
- Review 31p. A `[` in a folder name is literal everywhere vf matches files (`vf.layers.vglob`): frame folders, the
  render cache key of a frame sequence (new frames under the same names were not seen), `vf check` and the MCP
  check. A sprite with a `?` pattern draws as a sequence. An audio item's `dur:` is checked as the mix renders it,
  synth music played from `start:` lasts the episode, and a negative piano note time is a lint error.
- Review 31q. `vf lint` checks a gen shot's own `zoom` / `tint` / `tint_amount` / `focus` / `sharpen` (copied onto
  the clip's layer after the clip was made), `talk:` / `lipsync:` written as text instead of `{line: ...}`, an image
  or sprite layer pointing at a video file, and `mask:` / `depth:` patterns (one file only). `vf cut` rebases
  patterns under `[`-named sub folders. `synth:heartbeat` with a rate falling below zero renders.
- Review 31r. `judge: [{..., expect: yes}]` works unquoted (YAML read yes / no as true / false: every take came back
  unjudged, and `no` could never fail one). `vf lint` names `lipsync` / `ink` / `stamp` / `erase` / `retex` /
  `face_tone` on a shot that is not on the K6 path (they did nothing there), clip-only edits on `still: true` shots,
  a `talk` / `lipsync` line whose speaker has no voice, bad `ink:` values, and an image layer given a frame folder or
  pattern; `lipsync: false` / `talk: false` are off, not errors. `gen.ink` on a still is drawn into the still, and
  per-format `gen: {short: {...}}` overrides reach still, K6 and talk layers too.
- Review 31s. Baked `ink` (`bake: true`) is allowed on every profile again (31r blocked it outside K6).
  `stamp` / `retex` / `erase` / `lock` files (img, key, plate, mask, matte) resolve from the episode folder like
  every other path (they were read from the current folder) and lint checks they exist. A gen shot with no
  `profile:` / `engine:` gets a lint info naming the profile it runs (`fast`, Wan2.2; the docs called K6 the
  default, which only `vf new` episodes get). `judge:` as a single mapping and `lock` on a still are lint errors.
- Review 31t. Baked `ink` on a text-to-video shot (no first frame to draw into) is a lint error; it vanished. An
  `image_from:` shot's smoke / wet checks read the source shot's keyframe (a false error stopped the build). A
  malformed `ink:` list is reported instead of crashing lint. `frames/f%04d.png` layer patterns load.
- Review 31u. Numbered frame patterns (`f%04d.png`) work everywhere `*` patterns do (`vf.layers.is_pattern` /
  `vglob`): sprites and image-layer checks, the segment cache key (edited frames re-render), RGBA frames. An
  `image_from:` chain that ends at a supplied `image:` reads its motion prompt for the smoke / wet checks (a false
  error). `gen.ink` text YAML reads as a date or number is kept as written; as true / false it is an error.
- Review 31v. A real file named with `%` (`teaser_100%done.mp4`) is a file, not a frame pattern. Unquoted `0700`
  stays "0700" (YAML 1.1 read octal 448); a text written as a number with trailing zeros (`text: 4.50`) is an error
  that asks for quotes (it drew 4.5). `vf gc` finds the episodes when the repo path holds a `[`. The README
  showreel's episode says where its music file comes from.
- Review 31l (eleventh scoring round). A text layer YAML reads as something else is fixed at load: `text: 11:45`
  stays "11:45" (YAML 1.1 read it as the number 705; episode and series files now load without base-60 numbers),
  `text: 2026-01-01` stays the date as written, and `text: NO` / `YES` / `ON` / `OFF` is an error that says to quote
  it (it crashed the build after voices and clips). `vf check`'s brightness-dip window is a time (0.23 s), not 14
  frames: at 30 fps (previews, `fps: 30` episodes) a text swap on a dark card blocked the check. No cache is re-made.
- Review 31k (tenth scoring round). `vf lint` checks the shape of layer, camera, look and watermark values, not only
  that they are numbers: `zoom: [1.0, 1.15]` or `opacity: [0.5, 1]` (a list where a number or keyframes go),
  `focus: 0.5` (a point goes there), keyframed `look:` values (the grade is not keyframed). A text-layer or
  watermark font that cannot be found is a lint error (it crashed the build after voices and clips). An explicit
  `gain_db: null` / `at: null` in audio or dialogue, `dur: 2s`, `captions: 3` are named at load; `captions: true` is
  the default captions and an empty `layers:` is no layers. `vf cut` names a mistyped `release: {intro_after: ...}`
  before any build. No cache is re-made.
- Review 31j (ninth scoring round). `vf lint` (and so the build, before voices and clips) stops on layer, look,
  camera and watermark values the renderer cannot read: a missing `mask` / `depth` file, a word where a number goes
  (`focus: 0.5`, `exposure: high`, `handheld: some`, `watermark: {size: small}`), a colour that is not `#rrggbb`
  (`tint: blue`), an unknown `look.tonemap`. A recorded line (`wav:`) that is not PCM WAV (float WAV, MP3) is a lint
  error naming the line and the ffmpeg command that converts it; lint times captions from the recorded file as the
  build does. `watermark: "false"` (quoted) turns the mark off instead of drawing the word; `fps: 29.97` is an error
  (it rendered at 29). `VF_LTX_COOL_DECODE=0` / `VF_TALK_COOL_DECODE=0` need `--force`; `vf config set` into a
  folder that does not exist is a usage error; MCP `job_stop('-h')` no longer reports a stop. No cache is re-made.
- Review 31i (eighth scoring round). **One-time cost: every render segment re-renders once** (spec.resolve, which
  the renderer reaches, now finds layer patterns such as `assets/seq/*.png` next to series.yaml); AI clips, voices,
  key frames and K6 finishing are reused. `vf cut` gives the series outro (and intro) the episode's own
  `watermark: {text: ...}`, splits a cold open half a frame before the next shot (one frame of it showed before the
  intro), and notes that a finished intro video keeps its own mark. Layer values the layout cannot read (`x: center`),
  a flat `flash: [t, k]` and a non-numeric dialogue `dur` stop `vf lint` and the build before the voices, naming the
  shot; `captions: {yt: ...}` also sets yt4k. Thermal guard: a job paused for a lost sensor is still killed at
  VF_TEMP_CRIT / after VF_TEMP_HOT_MIN. `vf wait` / `vf logs` with no job take a running terminal build; a reused
  pid's old record no longer reads as a kill; `vf config export` writes settings only; MCP `job_status` finds a
  terminal build by its pid.
- Review 31h (seventh scoring round). Spec: `music.start` / `duck_db`, dialogue and voice `gain_db` must be numbers;
  an image / video / sprite layer without `src` and a text layer without `text` are errors; an unknown format under
  `captions:` is an error; `transition: {dur: null}` is a hard cut (it crashed the render). CLI: `vf wait` / `vf logs`
  with no job take the running job, else the last one started (a restarted job kept its older id); `vf check --video`
  names a missing or empty file (exit 2), as MCP `check(video=...)` does; `vf config import` exits 2 when it refused a
  value; `VF_TALK_CORES` / `VF_LTX_CORES` above the default need `--force`; MCP `job_log` refuses `lines < 1`.
- Review 31g. `vf cut` rebases an intro's `music: {src: ...}` (the earlier shorthand fix had skipped the mapping
  form); every part of a release is joined as 48 kHz stereo (a mono or 96 kHz `vf.mograph` intro set the whole
  release's audio); a non-numeric `episode.no` is refused before the builds. `vf check` without `--formats` skips
  renders made before the current edit (out/timeline.json is rewritten only when the timeline changes), instead of
  blocking on an old render of another format. Non-numeric `at` / `gain_db` / `fade_*` / `lufs` / transition `dur`
  and unknown `synth:` kinds are caught before the build. `watermark: 0` reads the same in `vf cut` as in render.
- Review 31f (sixth scoring round). `vf stop` / `vf wait` / `vf logs <episode>` act on a running terminal build of
  that episode, not on an older job record (stop marked the old job stopped and left the build running); a
  `vf run <folder>` terminal build is named `run_<series>_<ep>`. Talking shots (`gen.talk`) stop before the key
  frames on a machine without an NVIDIA GPU. A failed voice-check take no longer crashes the summary, and the acting
  judge writes its result file even when no take could be judged.
- Review 31e (fifth scoring round). `title: 1984` and a text layer's `text: 2026` (numbers to YAML) no longer crash
  the build after rendering; lint warns about a transition longer than its shot. The talking-shot cut solver no
  longer crashes when a cut gap falls between two frames. One unreadable take no longer stops the voice checks or
  the acting judge. `vf wait pid N` exits 1 for a killed terminal build after `vf status` moved its record, and
  `vf logs pid N` finds it; `vf restart <episode>` restarts the matching job that needs it, not the newest one;
  `vf config import` drops a VF_TEMP_FORCE flag nothing needs any more. Temp files of `vf judge dialogue` and talk
  batches are removed.
- Review 31d (fourth scoring round). Build: the intro's `music:` shorthand survives `vf cut`; a layer pattern that
  matches no file is an error; `captions: false` / `off` / `none` turn captions off and an unknown style is an error;
  `vf lint` counts each spec problem; `vf archive` records the episode and recopies a new take of the same length.
  AI: `vf judge image` keeps same-named files apart; one bad K6 clip no longer ends the batch; K6 embeddings follow
  `VF_GLOBAL_CACHE`; a failed GPU wait in the finisher shows its real error; Qwen takes are written atomically.
  CLI: `vf config import` checks the imported set (not the old file) and drops values the import resets to the
  default; `vf config export` to a missing folder is a usage error; `vf restart --force` passes the GPU memory check;
  `vf thermal --json` exits 1 when too hot; MCP reads only jobwatch's own `started` line. `vf gc` re-checks for a live
  build before moving files. `vf config` shows default paths in this machine's style; the docs name the Linux AI root.
- Review 31c (third scoring round). AI: `fastwan` needs only `--allow-encode` to encode a new prompt (the 20 GB free
  RAM floor refused every prompt on a 15 GB CPU machine); one failed Qwen voice take no longer stops the voice stage,
  and a line whose take keeps failing is retried once, not on every build; `vf judge dialogue` / `music` take the
  GPU lock; a one-shot gen child that hangs after its last result is killed at once; the `wan` engine runs
  `vf.gen.video` under its real name, so it reuses the warm worker's prompt embeddings and clips.
- Build: `audio: {music: file.wav}` works (it crashed the mix); a shot id used twice is an error; lint names a missing
  dialogue `wav:`; `vf cut` names a missing intro/outro before building and rebases the intro's key frames and refs;
  `vf.mograph` takes `watermark: true` and partial mappings; the frozen gate skips `still:` shots.
- Jobs and CLI: the thermal guard no longer kills a paused job that is below VF_TEMP_MAX ("over 80 C for 20 min");
  a settings file that is not valid JSON is reported and never overwritten by `vf config set`; `vf config` refuses
  thermal values the guard would ignore; `vf wait pid N` exits 1 for a killed terminal build; `vf logs pid N` works
  unquoted; a KILLED job with a newer run is not restarted; `vf restart` exits 2 while the GPU is busy; KILLED jobs
  show their real run time; MCP `job_status` matches ids like the CLI and `log` is the real path. `vf doctor` /
  `vf setup` say builds run when the guard is off. `vf gc` collects `_measure_extra`.
- Docs: the cast-lock threshold (0.40), the script timing rule, what `VF_FFMPEG` covers, Linux `tts` venv commands,
  what `vf archive` keeps for plain TTS lines.
- Review 31b (second scoring round). AI stages: the fastwan text encoder asks before it loads (`--allow-encode`,
  like every other engine); fastwan / ltx use `VF_FFMPEG`; a released take pinned on one shot's seed no longer
  matches a different shot with the same job; a directed-voice line whose takes were not all scored is acted again
  on the next run; the gen worker is stopped under the GPU lock; heal no longer plans a resynth with no smears.
  Spec / lint: `grade:` merges from series and episode and needs `ref`; `sfx:` / `beds:` must be lists of sources
  with `src`; lint names a missing audio file or grade ref (`vf check` and the GUI still load the episode).
  `vf check` no longer flags a shot's own dip transition, and takes no GPU slot (or thermal guard) when no shot is
  lip-synced or talking. `vf cut`: an intro copied next to the episode keeps its own files; episode numbers are
  read when YAML parsed `no:` as `false`. `vf gc` collects every memo folder it owns.
- Jobs: a job using the GPU or CPU is not reported STALLED for a quiet log; `vf restart` exits 1 when it refuses
  and names `--force`; job snapshots leave out values that match the settings file; `vf config` checks
  `VF_TEMP_HOT_MIN` / `VF_TEMP_POLL`; `python -m vf.gpulock` shows the lock owner; `python vf/thermal.py` runs
  again; `vf new` writes a title with quotes as valid Python.
- Setup: on Linux / macOS the default AI root is `~/videoforge-ai`; psutil is a core dependency (Linux sensors, job
  trees); `.venv/`, `venv/` and `vf.config.json.bak` are ignored and junkcheck refuses them; docs/setup.md names the
  Linux sensors the guard reads; the title example no longer replaces the default watermark.
- Review 31 fixes. `gen: {engine: wan}` makes clips again (its runner was given `out=` twice and failed every
  clip). `vf check` no longer BLOCKs a still or title card as "frozen" (the gate covers AI shots). `vf lint` / the
  spec catch, before any GPU time: a dialogue line without a numeric `at`, without `text`, or with an unknown `fx`;
  an unknown `gen.lipsync.engine` or `late` with latentsync; a `gen.talk.line` that names no line; `lip_sync: true`
  used as if it lip-synced; a shot too long for one clip (the frozen tail is now named); a keyframed title `x` no
  longer crashes lint. `gen.lipsync.line` / `gen.talk.line` pick the matching line inside the shot first.
- CLI: options can no longer be abbreviated (`--det` ran the build in the terminal); `vf logs` / `vf wait` /
  `vf restart` take the running or newest job when an episode has several; a job's start date (`20261202`) is a job
  id part, not a pid; `vf run` checks its target before the GPU slot; `--watch` needs seconds above 0; `vf archive`
  works without directed voices and names a missing file with exit 2; `vf-mcp` without the extra prints the pip
  line (exit 2). `vf doctor` / `vf setup`: low free disk is a warning (it failed "render" on a machine that renders),
  measured on the repo, cache and AI disks; on Linux, CPU voices and fastwan clips are listed as usable.
- AI stages: one failed voice take no longer aborts the directed-voice stage; a busy gen worker is no longer
  duplicated (and its pid file kept); a Klein timeout kills the real model process; the plain voices, the vision
  judge and the prop check take the GPU lock; a rejected take always loses to a non-rejected one.
- A broken picks.yaml is skipped with a warning (writers refuse instead of overwriting it); `s03: 2001` and
  `s04: [1001]` hand edits are read as seeds. A `synth:` bed without `dur=` lasts the episode (it stopped after 4 s).
  An episode's `watermark: false` also covers its intro and outro in `vf cut`. Docs: CPU final-render speed, the
  frame QC (warnings, not a withheld file).
- The one-shot gen worker (`VF_GEN_PERSIST=0`) runs a module the warm worker serves through `vf/gen/oneshot.py`,
  imported under its real name, so it reuses the clips, key frames and prompt embeddings the warm worker cached
  (run as `python -m vf.gen.video` it keyed them under `__main__` and made them again), and a released `fast` /
  `quality` take still matches its pin. The voice worker keeps its launch and its cache keys. One-time cost: a
  machine that ran with `VF_GEN_PERSIST=0`, and `vf judge clip` / `image` verdicts, make their entries once more under
  the shared keys.
- README rewritten for reading order: a shorter quickstart (CPU install details moved to docs/setup.md), the smart
  harness in the feature list, styles and timings further down. Stale facts fixed: CPU demo times, the MCP
  `make_video` prompt (it takes no format argument), and missing engine timings (hires K6, Wan2.2, FastWan on CPU).
  The `fast` / `quality` job key also follows the worker's PROFILES table, DEFAULT_PROFILE and VF_FP8_COMPUTE.
- `fast` / `quality` profile takes get job-keyed `released:` pins too: a release in another format no longer
  replaces the first format's pin, and an edited shot is made again with its re-rolls and heal.
- `vf lint` reports unknown layer types, camera moves and transition types (`cut`, `fade`, `dip`, `dip_white`,
  `flash` are known) and a shot `transition:` or `camera:` that is not a mapping as errors; they failed only at the
  render stage, or an unknown transition cut hard. It warns about a transition without `dur` or on the first shot
  (both render as a hard cut).
- `camera: false` in series.yaml or episode.yaml now locks the default camera (the style's move stayed on), and a
  plain-string camera default (`camera: push_in`) is a spec error naming the mapping form instead of a crash.
  `autolayout.insert` / `talk_shot` with `cam=False` lock the shot (they added a push-in).
- `vf cut` no longer stops when a hand-edited picks.yaml has a bad `released:` row. The CPU compositor's
  differences (no depth parallax, stronger grain) are documented.
- `vf cut` pins released takes under `released:`, keyed by the clip job they released: a release for another
  format no longer replaces the first format's pin, and an edited shot is made again with its QC re-rolls and heal
  (it was treated as pinned). A replayed lock past the 5 % crop limit is no longer recorded as applied, and
  `vf gc` keeps the clips picks.yaml names. A `clips:` pin from an earlier `vf cut` (with `raw:`) counts as a released pin (and
  moves to `released:` at the next cut), a re-released take moves to the front of its shot's list, and a seed you
  rejected is never applied from a released pin.
- An edited shot's new take no longer gets the released take's heal or window replayed on it, and a replayed lock
  keeps the 5 % crop limit (a hand or older pin could mirror the frame edges past it).
- `vf pick clip` of a released take keeps the release freeze (`src`/`raw`); a hand-edited tuning.yaml with a
  non-name in `ladder:` or a true/false weight is ignored instead of stopping lint, plan and builds.
- Numeric ids: `vf keyframes` colour warnings and an int `image_from:` scene link work. CPU render figures in the
  docs match `vf plan` (one job 10.5 s per video second).
- A `vf cut` pin uses its released clip only while the shot still makes the same raw take (`raw:` in the pin): an
  edit to the shot's length, speed, steps or size is no longer ignored after a release (it was, since `src:`).
- `vf check` handles numeric shot ids (it stopped with a format error, and the colour checks were skipped).
- `vf archive` no longer duplicates the take history after out/ was cleared once.
- `vf pick clip|reject` refuses a shot without an AI clip; `vf lint` names a heal `budget_s` that is not positive.
- `vf plan`'s CPU render estimate is measured with one render job (10.5 s per video second for a preview) and
  follows `VF_RENDER_JOBS` (2.9x faster at 4); it assumed 4 jobs before.
- `vf cut` pins record the released clip itself (`src:`): a later QC threshold or repair change cannot alter a
  released take while that file is in the cache (else QC and heal run again on the raw take, and the build says so).
  The series intro's and outro's AI takes are pinned too.
- Hand-written numeric keys in picks.yaml (`heal: {3: off}`, `keyframes: {3: 2}`) match shot `id: 3`.
- A replayed pin records a grade only when it applied one; `vf archive` keeps a take history whose verdict flips back
  (A, B, A) in order; tests never write into the real cache.
- `vf pick clip` of the kept take also keeps the window you watched (an R0 trim or a kept repair moved it).
- An episode or series `gen.heal.budget_s` now wins over `VF_HEAL_BUDGET_S`; lint names a shot-level `budget_s`
  (budgets are per build). Act-mode heal reads the machine tier only for its default budget (documented).
- `vf tune` learns `words:` from warn-level notes only (info notes never act) and `reroll:` from takes the build
  re-rolled (QC, judge or cast gate); candidates record `warn`. A kept repair keeps its `identity_drift` note.
- Numeric shot ids (`id: 3`) keep their picks.yaml pins, rejections and heal overrides.
- The keyframe-outlier hint names the next re-roll count; `vf config set` range errors read "at least N".
- `vf pick clip` of the take an act-mode build healed keeps that heal in the pin (the rebuild used to finish the
  raw clip, losing the lock or grade).
- Heal act mode: the kept take's candidate record says what heal fixed (`healed`, post-heal `smart`, heal rungs in
  `rungs`), so `vf tune` counts a fixed defect as a hit, not a false alarm; heal.json logs the R0 trim on the window
  the shot really uses; heal.json `mode` is what the build decided; the R0 window terms use the tuned thresholds.
- The heal budget follows the machine tier (gpu12 1350 s ... gpu24 2700 s) when nothing sets one.
- `vf lint` warns about an unknown `gen.heal` mode, deny name or key, and about `light: flicker` without
  `allow_dip` (heal leaves it, `vf check` still BLOCKs the dip). `vf pick` of an unknown shot is a usage error.
- FastWan speed in the docs corrected to the measured ~2.5 min per 2 s clip on 4 CPU threads (was ~2 min).
- `vf keyframes` warns about a keyframe far off its scene's colour (the `vf check` keyframe_colour test) right
  after making the sheet, so it can be re-rolled before any clip is made.
- `vf tune` also learns from every take the builds made (out/take_history.jsonl, no picks needed): prompt words
  that keep failing (`words:`, `vf lint` warns with the counts) and each engine's fail rate (`reroll:`, `vf plan`
  ETA). `vf archive` keeps the history.
- Earlier candidate takes listed in out/clip_qc.json stay in the build manifest, so `vf gc` keeps them for a later
  `vf pick clip` (candidates record `raw`, the take's path in the cache).
- Heal act mode: a declared dip (`allow_dip`, `allow_black`, `flash`, `light: flicker`) is never trimmed away or
  deflickered (`allow_black` was not counted, and a frozen-run trim also pushed the window past an `allow_dip` dip).
- `vf cut --no-check` and `--skip-build` no longer pin takes (pins come only from a checked release of its own build).
- `vf tune` ignores a malformed out/clip_qc.json instead of stopping.
- Heal: a series or episode `gen.heal.mode` now wins over `VF_HEAL`, which is only the machine-wide default.
- Heal act mode: a released take that act mode healed rebuilds the same. `vf cut` stores the applied repair and
  grade in the pin (`heal:`) and the build replays exactly that (it used to finish the raw clip without the grade).
- Heal act mode: colour hold changes colour only (a, b), never brightness, and colour hold, deflicker and the frame
  blend leave shots with `allow_dip`, `flash` or `light: flicker` alone (a declared dip was flattened and the clip
  darkened). The window moves past a dip or frozen run only when that trim was decided (not under `deny: [trim]`).
- `vf cut` pins are marked `auto: true`: `vf tune` no longer counts them as your picks, and the next release
  replaces an `auto` or stale pin (other keyframe, prompt or engine); a pin you made is kept.
- `gen.heal.deny: R3` (one name) works; a deny value that is not a name or a list is ignored with a warning.
- `vf plan` finds the finished clip of an act-mode regraded take in the cache.
- `vf tune` keeps its evidence after the pick -> rebuild flow: `out/clip_qc.json` keeps the earlier builds' takes of
  a shot until its keyframe, motion prompt or engine changes, and a rejected take's recorded score no longer carries
  the reject penalty (older files are read as before minus the penalty). A pinned rebuild still lists the other takes
  and the `reroll` rung of the pinned one.
- `vf pick <ep> clip|reject <shot> <seed>` works for a take seen in an earlier build, and any other number is used as
  a bare seed with a warning (it stopped with exit 2 after a pinned rebuild).
- Clip pins and rejections remember the shot's clip inputs (`fp`): after a new keyframe, motion prompt or engine the
  build ignores them and says so. Picks written before keep matching on shot and seed.
- A picks.yaml pin with an unknown engine stops the build before keyframes; a shot's own engine always wins over a
  pin. A picks.yaml section written as a list or a single value is ignored with a warning instead of crashing a
  build, `vf pick` or `vf tune`.
- The kept take records its clip fps and final speed, so `vf plan` finds the finished clip of a 16 fps or slowed
  take in the cache.
- `vf setup` reports a bad `VF_TIER` instead of failing (`--download` makes it a usage error); `vf plan` notes a
  missing `gen.image` and an unknown engine by name, and probes the finish cache with the take's own fps and speed.
- An older build's `out/heal.json` is removed when a build's clip stage starts.
- Learning from picks: `out/clip_qc.json` lists every take of an AI shot (`candidates`: seed, engine, scores, judge
  verdict, cast score, smart notes); `vf pick <ep> clip <shot> <seed|n>` pins a take for the build and
  `vf pick <ep> reject <shot> <seed|n> [--why]` rejects one; new `vf tune <series> [--apply|--reset]` learns ranking
  weights, smart-check thresholds and the heal ladder order from 8+ picks, within 25 % of each default, into a
  committed `series/<s>/tuning.yaml`. No tuning.yaml and no picks = the same takes as before; no cache key changes.
- Heal act mode (opt-in: `gen: {heal: {mode: act}}` per series, episode or shot, or `VF_HEAL=act`): the kept take
  of an AI shot gets the cheap fixes for its smart-check notes: a window that skips a dip or frozen run, a lock that
  undoes an AI camera move (up to 5 % zoom), colour hold, deflicker, a blend over short unpatched smears, and a grade
  toward the keyframe at finishing. Each step is in `out/heal.json` with its rung, estimated cost and reason, bounded
  by a budget (900 s GPU / 600 s CPU, `VF_HEAL_BUDGET_S`) and ordered by a series' learned ladder (`vf tune`). A
  pinned take (picks.yaml `clips:`) is never healed, and a pin made on another engine is ignored; picks.yaml `heal:`
  overrides a shot; `vf cut` pins the released takes; `vf pick <episode> clip <shot> --clear` unpins. Report mode
  (the default) builds exactly as before: same decisions, clips and cache keys.
- MCP `release_cut` works again (its phone size reached the job runner as a number and every call failed).
- `vf check` and `vf framecheck` check the newest render of a format: a preview built after a final is checked, not
  the older final.
- A talk shot re-analyses a mouth file left truncated by a killed analyser (it is now written atomically).
- Synth sounds re-make when a generator (`rain`, `piano`, ...) or its helpers change: code keys now follow the vf
  functions held in a dispatch table. Synth wavs re-make once.
- `--formats short,short` (CLI and MCP) counts once; before, it rendered twice and made landscape clips.
- Final renders, releases and phone copies are written to `.part.mp4` and renamed, so a failed or killed join never
  leaves a truncated newest file for `vf check` / `vf cut --skip-build` to pick.
- `vf framecheck` picks the same render as `vf check` (the newest of a final and a preview) and exits 2 when nothing
  is rendered.
- Talk generation settings (size, pad, window cap, audio shift) are in the talk cache keys when they change.
- Clip re-roll / keep / flag decisions now live in `vf/heal.py` (same behaviour as before). Every decision is
  printed and logged to `<episode>/out/heal.json`; `VF_HEAL` (off, report, act; default report) is in place for
  later heal phases.
- `vf lint` shot doctor: new warnings for on-screen text (use `gen.ink`), crowds, two cast members in one keyframe,
  profile / back-of-head cast shots, transformations, flicker light without `allow_dip`, a doubled camera move, too
  little clip time and `last_image` on an engine that ignores it; info notes for fastwan clips on the CPU and face
  close-ups without `hires`. `vf lint --rewrite` writes proposed prompt rewrites to `out/lint_rewrites.yaml` and
  prints a diff (episode.yaml is not changed).
- Hardware tiers (`cpu`, `gpu8`, `gpu12`, `gpu16`, `gpu24`, vf/hw.py): `vf doctor` reports the tier, what it implies
  and what the next tier adds; `vf setup` shows it, suggests a larger VRAM cap per model process on 12 GB+ cards and
  `vf setup --download` fetches the tier's video models (`--bigger`: the next tier's too, never unasked). New
  `vf plan <episode> --formats ...` writes `plan.yaml` (engine, hires, still, seconds, device per shot) and prints an
  ETA from the cache; advice only, builds do not read it. `VF_TIER` or a series/episode `tier:` lowers the tier. No
  cache key changes; an 8 GB card and a CPU machine behave as before.
- Smart checks, report only: every kept AI clip gets notes in out/clip_qc.json and the build log (AI camera move,
  colour against the keyframe and drift, luma dips and pumping, no motion, structure wobble, identity curve), and
  `vf check` warns on colour jumps inside a scene and keyframe colour outliers. Nothing re-rolls or fails on them;
  thresholds are estimates until calibrated. Existing clip QC keys are unchanged.
- `vf cut` joins a part with no audio track (a title or episode with no voice, music or sound) with silence; before,
  ffmpeg failed after every build had run.
- A K6 shot with `gen: {lipsync: true}` is no longer re-rolled for moving its mouth (only `lip_sync:` was read).
- Render keys resolve layer paths against the episode, so a build started from the episode folder and one started from
  the repo root share segments; the cast record (`_cast`) is left out of the key. Segments re-render once.
- `vf gc` collects crash leftovers (`<clip>.part.mp4`, `<clip>.<pid>...tmp.mp4`) next to a kept clip.
- `vf build` exits 1 when a QC error stops a format's final file (before, it exited 0, so jobwatch and MCP reported
  the job done). `vf cut` also refuses a render older than its own build instead of releasing the previous one.
- The episode / series / style `camera:` default is part of each shot's render key: changing it re-renders the shots
  that use it (before, they kept their old segments). Segments re-render once.
- Video no longer drifts against the audio: each shot's frame count comes from its start and end on the episode's
  frame grid instead of rounding every shot's length on its own (40 shots could be 0.3-0.7 s off). Segments
  re-render once.
- Parallel shot rendering (`VF_RENDER_JOBS` > 1) no longer races on the shared decoded-clip and layer caches (a
  KeyError could fail the build, and the RAM caps stopped holding). Segments re-render once.
- Mask files, depth maps and every frame an image-sequence glob matches are render inputs: repainting one
  re-renders the shot (before, the old segment was reused).
- Segments composited on the CPU (NumPy) and on the GPU (CuPy) get their own cache keys, so their different grain
  never mixes in one video. Segments re-render once.
- A build in a folder whose path holds a single quote (`O'Brien`) no longer fails when the segments are joined.
- Lip-sync without an NVIDIA GPU stops the build before keyframes and clips, naming the shots; k6 finishing also
  refuses it. Before, `late: true` lip-sync was skipped without a word and the mouthless clip cached under the
  lip-synced key, and other lip-sync failed after every clip was generated.
- Finish keys also hash `_lab_stats` (the grade's statistics) and `_finish_make` (step order), so an edit there
  re-finishes clips instead of serving stale ones. One-time cost: every finished clip re-finishes once.
- fastwan follows the thermal guard's core cap (OMP_NUM_THREADS under jobwatch) instead of using every core;
  `VF_FASTWAN_THREADS` still overrides.
- Without an NVIDIA GPU the Qwen3-VL clip judge is skipped with one line per build and takes are marked unjudged;
  before, each attempt loaded the model and then failed on CUDA. The gen worker's judge also refuses (no load) on a
  machine without CUDA unless the verdict is cached.
- fastwan caches its UMT5 prompt encodings (global cache, keyed by prompt, model and device): the 11 GB text encoder
  loads only for new prompts. Measured on the CPU: encode stage 140 s -> 0 s on a re-run, same clip bit for bit.
- k6 finishing runs RTX VSR denoise, NVIDIA frame generation and the RTX VSR upscale of a clip in one gen-venv process
  (vf/gen/finish_run.py) instead of three, calling the same functions with the same arguments. If that process fails
  the steps run as separate processes as before (one log line); `VF_FINISH_ONE=0` always does. Not yet run on a GPU.
- `vf cut --skip-build` joins the episode render again: it took the previous release file (`..._FULL_yt.mp4`, newer
  and ending in `_yt.mp4`) as the episode, so the cut held intro + old cut + outro and `vf check` checked the old cut.
- `vf check` and `vf framecheck` find the render of an episode (or series folder) whose name contains "phone"; only
  the `_phone.mp4` copies `vf cut` writes are skipped.
- `release: {intro_after: <shot>}` (cold open) also works when the series intro is a finished video; it was ignored
  and the intro played first.
- Fixed: `ripples` and `glitch` layers, and layers with keyframes inside a setting (`radial: {center: [[t, ...]]}`),
  froze on their first frame over a static plate (the static-layer cache reused it). Time-dependent types are listed
  in vf/layers.py `ANIMATED`. Segments re-render once.
- Segment QC verdicts (`<segment>.qc.json`) store the QC code hash and the frame luminance: after a QC change the
  build re-checks cached segments without re-rendering them.
- The render key leaves out build records in `gen` (`_take` with QC reasons and judge errors, `_kf_pick`, `_cast_*`),
  so a shot no longer re-renders when only those change; the chosen clip still keys it through its video layer.
- AI clips finish on a machine without an NVIDIA GPU: k6 finishing keeps the exposure and grade steps, holds frames
  to the output rate and leaves scaling to the compositor (before, it called RTX VSR and NVIDIA frame generation and
  failed). Its lossless working encode falls back to libx264; that edit changes the finish key, so clips already
  finished on a GPU machine re-finish once (the AI clips themselves stay cached).
- CPU renders are bit-identical run to run: CPU (libx264) segments drop the VBV bitrate cap, which made each encode
  of the same frames differ. vf/enc.py is part of the render key, so segments re-render once.
- CPU AI video: `gen: {engine: fastwan}` animates a shot's still with FastWan2.2-TI2V-5B (FastVideo, Apache-2.0, 3-step
  DMD) on the CPU in bf16, no NVIDIA GPU needed: ~2 min per 2 s clip at 480x832 on 4 Xeon threads with AMX, decoded
  by vf's tiny TAEHV decoder in 5 s (`VF_FASTWAN_VAE=bf16|fp32` uses the full VAE: 6.5 min). Image-to-video frames
  are colour-matched to the keyframe (the model grades them harder). `VF_FASTWAN_DEVICE`, `VF_FASTWAN_VAE` are part
  of the clip key. Measurements in docs/benchmarks.md.
- A shot that names a clip engine (`gen: {engine: ltx}`) now runs on it without also writing `profile: k6`; before,
  the engine was ignored (with a lint warning) and the shot ran the `fast` profile. An explicit other `profile:` still
  wins and still warns.
- Linux / macOS: vf finds the AI venvs' `bin/python` (vf/venvs.py; `VF_<NAME>_PYTHON` overrides), the thermal guard
  reads the CPU temperature on Linux (psutil, else /sys/class/thermal), ink notes and `vf.mograph` titles fall back to
  an installed font when a Windows font is missing, and `vf gc` off Windows says it moved files to `<repo>/_trash`.
- `VF_RENDER_JOBS=N` renders N shots at once: the CPU compositor keeps about one thread busy per shot.
- Voices: `kokoro:<voice>` refs also work in directed voices (`direct:`), `vf archive` records them, and `vf lint`
  rejects a Kokoro name that is not a US/UK English voice. A take that fails only on speaking rate is reported as
  "speaking rate too fast/slow: N w/s" instead of "mis-heard".
- `vf lint` (and `vf run`'s lint stage) runs the Shorts safe-area text check that `vf build` runs.
- `vf gc` keeps working after the repo or cache folder is moved (the project manifest stores relative paths).
- `vf qa`: the director gets the episode's genre also for a timeline snapshot; QA_VERSION qa-12 (rubric changed, the
  "worse" band is not yet re-calibrated). `VF_ZIMAGE_PREC` typos stop with a clear error.
- Cache: the compatibility layer for cache entries made by earlier versions (path+mtime keys, adoption under new names,
  old cache roots, alias logs) is gone; keys hash file content only. One-time cost: these entries from before this
  release are not found any more and are made once again on the next build that needs them: K6 finishes, Z-Image
  `fp8store` stills, K6 raw clips cached under `VF_K6_PREC=fp8store`, and any entry only reachable through an old key.
  This ends the 1.2.0 promise that clips and stills under the old fp8 keys keep being used. Everything made by this
  release keeps its key when the repo or the cache is moved or copied.
- `genre:` in an episode, a series or a style profile (first set wins, else "drama") names the genre the script and
  review judges assume: `vf script-qa`, `vf judge script`, the `vf script-judge prompts` personas and the `vf.qa`
  director vote. `--genre` on `vf script-qa`, `vf judge script` and `vf script-judge prompts` (MCP: `genre`)
  overrides it for one run. The review prompts no longer assume one genre.
- Voices: `ref: "kokoro:<voice>"` (e.g. `kokoro:af_heart` US female, `kokoro:bf_emma` UK female) makes a synthetic
  reference with Kokoro-82M (Apache-2.0) once, caches it, and Chatterbox speaks every line with it: female and
  accented voices without a recording.
- `tools/bench.py`: measures render speed on this machine (cold, warm, one-shot edit), cache hashing, CLI start-up and
  the test suite on a temp copy of the demo, and appends the table to `docs/benchmarks.md` (`--no-append` prints only).
- Docs: a Linux / macOS CPU-only quickstart in the README (including the thermal setting for machines without a
  sensor), README sections on voices and genre, and the dated dev notes moved to `docs/lab-notes/`.
- Thermal guard pauses (and on a thermal kill stops) the shared GPU worker too: it may outlive the job that started it, so a pause used to stop only the script while the worker kept the GPU hot.
- Thermal guard reads the CPU die temperature from the AMD Radeon driver (no admin, `VF_TEMP_AMD`); the ACPI zone becomes its own `zone` sensor without the +8 C margin (`VF_TEMP_ZONE=limit|watch`).
- LTX clip stage runs on 2 cores (`VF_LTX_CORES`) and waits for a cool machine before each clip and each video decode (`VF_LTX_COOL_DECODE`); `vf.thermal.limit_self()` caps any stage process.
- Thermal guard: the job tree skips the guard's own process and any "child" older than its parent (Windows reuses pids), so a pause can no longer suspend the guard and freeze the job.
- Thermal guard: Windows handle calls use 64-bit types (a truncated handle could fail a resume and leave a job suspended with the GPU idle); a failed resume is retried and logged.
- Talk stage runs on 2 cores (`VF_TALK_CORES`) and waits for a cool machine before each video decode (`VF_TALK_COOL_DECODE`); the thermal guard keeps a narrower core mask a stage set itself.
- `vf cut` writes the archive automatically after a passed release (`VF_ARCHIVE=0` to skip). `vf config export` /
  `vf config import` save and restore every setting.
- `vf archive <episode.yaml>`: keeps the kept voice take of every line, voice refs, every shot's keyframe, cast refs and
  lock.json (voice settings, seeds, prompts, kept takes, VF_* settings, videoforge commit) in `<episode>/archive/`, so a
  lost render can be remade with the same people and voices. Every build now writes `out/shots.json` for it.
- `tools/junkcheck.py`: blocks a push that adds junk (logs, review sheets, critic files, episode build output, build
  snapshots, test files, local settings, media over 25 MB outside allowed folders). `--install` makes it the pre-push hook.
- Thermal guard (`vf/thermal.py`), safe for hot rooms: jobs run at below-normal priority on a quarter of the cores (at least 2, `VF_CPU_CORES`), start
  only when cool, are throttled from 72 °C, paused at 80 °C or earlier when the temperature rises fast (2 s reads once warm; resume at 70 °C), killed at 88 °C or after 20 min over
  80 °C, and paused when no sensor reads (fail closed). The CPU reading adds an 8 °C margin to the ACPI zone.
  `vf thermal` shows the temperatures; `vf status` too; settings in `vf config` (group thermal).
- `gen.ink` styles: `style: engrave` (cut into metal or pressed into paper: groove shading from one light) and `style: emboss` (raised), with `depth` and `light`.
- `gen.ink` `bake: true`: the text goes into the keyframe the video model animates, so it moves with the prop. The tracked stamp it replaces can drift off a prop that moves (text floats).

## 1.3.0 (2026-11-13): terminal CLI
- `vf` with no command shows the commands in groups (Make, Check, Look after); `vf --version`; colour help on every
  command (`rich`, `rich-argparse`). Output to a file or pipe stays plain text, so job logs read the same.
- `vf status [--watch] [--all] [--json]`: running and recent jobs, `vf run` stage bar, last log line or known failure
  cause, GPU load, VRAM, temperature.
- `vf config [get|set|unset] [--json]`: every `VF_*` setting with value, source (env / file / default) and default.
  `vf config set` saves to `vf.config.json` (not committed); an environment variable still wins.
- Progress bar over the render loop of `vf build`; coloured stage rules in `vf run`; coloured `vf doctor`.
- `vf`, `vf status`, `vf config` and `vf --version` start without the render stack (no cupy import).
- Fix: tools/jobwatch.py could report a finished job as running or STALLED when Windows reused its pid.

## 1.2.1 (2026-11-10): cleanup
- `vf.gen.k6_batch` run on its own now defaults to `K6_PREC=bf16`, the same as `vf` itself.
- Unused precision bakes removed from models/hf/vf_baked: K6 fp8 and int8, Z-Image fp8store and fp8compute, Wan 5B fp8compute.
  Any path switched back on re-bakes on first use.
- Added `tools/precision/` (gemm_bench, dump_jobs, ab_compare).

## 1.2.0 (2026-11-10): model precision pass
- K6: new clips run the DiT in full BF16, block-offloaded: -21 % per step and exact model precision (`VF_K6_PREC=fp8store` = old).
- Z-Image: W8A8 INT8 linears (`vf/gen/int8lin.py`) + regional torch.compile: -40 % per still, closer to BF16 (`VF_ZIMAGE_PREC`, `VF_ZIMAGE_COMPILE`).
- Klein: W8A8 INT8: -10 %, closer to BF16 (`VF_KLEIN_PREC`).
- Cached clips/stills under the old fp8 keys are still used: approved episodes do not regenerate.
- Rejected after measurement: InfiniteTalk FP8 (3.5x error for ~10 %), LoRA merge (~3 %). Skipped: LoRA training, step cuts, INT4.

## 1.1.0 (2026-11-10)
Run tool and package
- `vf run <gen.py|episode.yaml> [--until STAGE] [--preview] [--detach]`: gen -> lint -> voices -> keyframes -> release cut.
- `vf doctor` (environment check), `vf new` (episode scaffold), `vf.cmd` launcher, `pyproject.toml` (`vf` command).
- `vf cut`: series intro (`{episode}` label) + episode + outro, checks, join, phone copy < 28 MB; `release: {wrap: false}`.
- `vf/autolayout.py`: episode generators; shot lengths and line times from the real voice takes.
Quality features
- `gen.ink` (vf/inktext.py): text written into props; `audio: {lufs}` per spec; lint rules (unheld props in talk shots,
  in-scene text layers, K6-only steps on talk shots); `vf check` WARN gates (floating props, loudness).
Speed
- `vf check` caches per-shot results (cache/check) and scans playback at 108x192 on NVDEC (one test episode: 91 -> 18 s).
- Talk stage: one InfiniteTalk model load per build (batched takes), SageAttention 2.2 (talk venv), `--preload 3000`.
- Klein prompt embeddings cached (cache/klein_emb): bit-identical, 53 -> 33 s per run.
- Rejected after A/B: MagCache step skipping on InfiniteTalk (faces break; opt-in `gen.talk.step_cache`, off).
- `gen.motion_style`, pinned seed/seconds/image: reuse approved takes elsewhere (e.g. a trailer) with zero new clips.

## 1.0.0
K6 + finishing chain, cast lock, directed voices, InfiniteTalk talk shots, checks, jobwatch.
