# Caching intermediate data and learning from past takes

Status: plan, revised after its first scoring (5/10). The learning part was folded into `vf tune`, the
per-class rung order was dropped, C1 now uses the build manifest, and C2 now uses `memo`. Goal: re-rolls and
rebuilds get faster, and the harness stops repeating the same mistakes across episodes of a series. Builds stay
deterministic: the same files give the same output.

## What is already cached (no work)

- **Prompt encodings.** K6 (`k6_batch.encode_missing`, `_emb_path`) and FastWan (`fastwan_batch.embeddings`).
- **Per-keyframe analysis**, memo-cached by content: face features (`cast.faces`, `identity`), clip QC
  (`clipqc` measure / repair), retime, upscale, plate lock and face tone.
- **Takes.** Every take is memo-cached by seed, and `k6.clips` touches every take of the current build. gc keeps
  every file named in a manifest written within `VF_GC_DAYS` (30) days, plus the newest final build of each episode.

## C1. Earlier candidate takes stay protected

**Gap.** Consider an earlier build's take that `out/clip_qc.json` `candidates` still lists. The build that made it is
older than the grace period and is not the newest final build. gc collects that take. A later `vf pick clip` of it
then has to generate the take again.

**Fix.** It stays inside the existing gc rules.
- Every candidate record gains `raw`: the take's path relative to the cache root. A take outside the cache root
  gets no `raw`.
- When `generate` carries the earlier candidates forward (`stages._candidates`, `prev`), it calls `memo.touch` on each
  `raw` that exists. The build's manifest then names it, so gc keeps it by the usual manifest rules.
- Old records without `raw` stay unprotected. They are made again if picked, as today.

**Tests.**
- A carried-forward candidate's file is in this build's TOUCHED set.
- A record whose `raw` is absolute or points outside the cache root is ignored.
- A record without `raw` is ignored.

## C2. FastWan keyframe latent, memo-cached (CPU path)

**Gap.** `fastwan_batch.py` VAE-encodes the keyframe for every job, and every setting (tiny included) encodes with
the full VAE. A re-roll encodes the same image at the same size again.

**Fix.** Add `fastwan_cond(image, w, h)` with `@memo('global', version=...)`, like `fastwan_prompt_emb`.
- Memo keys the image by content and the normalised code, which covers `_load_image`: resize mode, cover-crop.
- The version adds the snapped size, the encode dtype actually used (bf16 for tiny and bf16, fp32 for fp32), DEVICE
  and the model repo or revision. The revision also covers latents mean and std.
- The value is the normalised fp32 `cond`, stored as `.npy`. It round-trips exactly.

When every job's cond is cached and the decode is tiny, the full VAE is not loaded at all. Mean and std are then read
from its config.

**Expected saving.** About tens of seconds per job on CPU. This is an estimate; it is measured first on one 480x832
keyframe with the default (tiny), and that run needs the owner's OK because CPU runs are slow.

**Tests (CPU, no torch).**
- A pure helper receives a fake encoder. The first call encodes; the second does not.
- The key changes with w, h, dtype and device.
- tiny and bf16 share one entry.

K6 is out of scope: it encodes inside diffusers.

## L. Learning from past takes: part of `vf tune`

One learning file per series: `series/<s>/tuning.yaml`, with its existing CLI, clamping loader and `--reset`. With no
file, everything behaves exactly as today.

### Input: `<ep>/out/take_history.jsonl`

Every build appends one line per candidate take, in every heal mode:
- the shot, `fp`, seed and engine;
- `smart` (the classes), `fail` and `judge`;
- the motion prompt's words: lower-cased, with a fixed stop-word list in code.

The file is gitignored like the rest of `out/`. `vf archive` keeps it with the episode. A history file is needed
because `candidates` are dropped when `fp` changes, which is exactly when a prompt gets fixed.

### Reading the history (`tune._history_rows`)

1. Read the lines in file order.
2. Keep the last line for each `(shot, fp, seed, engine)`; a later build's verdict replaces an earlier one.
3. Sort what is kept by key and count from that.

The same file always gives the same `tuning.yaml`.

### New `tuning.yaml` sections

`words:` lists prompt words that keep failing. For each word and failure class (a smart class, `qc` or `judge`), a
word counts when all of these hold:
- it appears in at least 4 takes over at least 2 shots;
- its failure rate is at least 0.6;
- that rate is at least 2x the series base rate for the class.

At most 20 entries are kept, ranked by count, with ties broken alphabetically.

`vf lint` WARNs (never FAILs) when a shot's motion prompt uses such a word, with the evidence, for example:
"tuning: 'spins' -> camera_move 4/5 takes over 2 shots". It skips the words its built-in rules already flag (camera,
gait and hand rules), so nothing is warned about twice.

`reroll:` holds the fail rate per engine: the share of takes that failed, with at least 5 shots of that engine. It
replaces `plan.P_FAIL` (0.3) for that engine in `vf plan`'s ETA (`1 + p_fail * rr`), clamped to 0.05-0.9.

Both sections come from `vf tune --apply` and need no picks, so `MIN_PICKS` does not gate them. Without `--apply`,
`vf tune` prints them and writes nothing.

### Dropped from the first plan

The rung order per failure class is gone. `decide_cheap` gives each class at most one action, R0 and R3 always
"win", and R1/R2 share one keep/revert decision. Rung order keeps coming from `tune.ladder` (your picks).

### Cache keys

Nothing learned here reaches a memo-keyed function. `lint` and `plan` give advice only, and `tuning.yaml` is not
part of any key. A build's outputs do not change; only `out/take_history.jsonl` is new.

### Tests (tests/test_tune.py, tests/test_lint_doctor.py, tests/test_plan.py)

- Shuffled history lines give the same tuning, and the last line per key wins.
- Thresholds: 3 takes give no lesson; 4 takes over 2 shots give one.
- Report-mode builds write the history.
- Lint warns with the evidence and exits 0; a word a built-in rule flags is not repeated.
- The plan ETA uses the learned rate only at 5 or more shots.
- With no `tuning.yaml`, lint and plan output are unchanged.

## C3 / C4 (GPU PC, backlog only)

- **Partial regeneration:** re-make only a bad window from the last good frame.
- **Keeping the gen worker loaded:** needs a RAM measurement first.

## Order of work

1. C1.
2. L: the history, then tune, then lint and plan.
3. C2 helper and tests. The measurement waits for the owner's OK.
