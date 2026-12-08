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

## C2. FastWan keyframe latent cache: measured, not built

Measured 2026-12-08 in the real worker on this repo's CPU machine (4 threads with AMX, `gencpu` venv). The worker was
an instrumented copy of `vf/gen/fastwan_batch.py`, run on two 480x832, 57-frame jobs: the same keyframe, seeds 1 and
1001, nothing else running.

| Step | Measured |
|---|---|
| Keyframe VAE encode | 1.66 s, 1.53 s |
| Full VAE load | 2.10 s cold, 0.83 s warm (once per batch) |
| 3 denoising steps | 182 s, 156 s |
| Tiny decode | 6.5 s |
| Whole clip | 190.5 s, 163.9 s |
| Peak RSS | 12.8 GB |

What a cache would save:
- A cached cond saves about 1.6 s per re-roll, under 1 % of a clip.
- When every cond is cached and the decode is tiny, it also skips the VAE load: about 2 s per batch.

Not worth the code. It would cost no re-renders: fastwan clip keys use the `FASTWAN_VERSION` string (vf/k6.py
`_clip_key`), not the worker's source.

An earlier standalone script measured 5.3 s per encode. It probably ran while a review build was using the same
CPU, and it is superseded by the numbers above.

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

`words:` lists prompt words that keep failing. For each word and failure class (a warn-level smart class, `qc` or `judge`; info notes never act, so they teach
nothing), a
word counts when all of these hold:
- it appears in at least 4 takes over at least 2 shots;
- its failure rate is at least 0.6;
- that rate is at least 2x the series base rate for the class.

At most 20 entries are kept, ranked by count, with ties broken alphabetically.

`vf lint` WARNs (never FAILs) when a shot's motion prompt uses such a word, with the evidence, for example:
"tuning: 'spins' -> camera_move 4/5 takes over 2 shots". It skips the words its built-in rules already flag (camera,
gait and hand rules), so nothing is warned about twice.

`reroll:` holds the re-roll rate per engine: the share of takes the build re-rolled (QC fail, judge fail or the
cast gate), with at least 5 shots of that engine. It replaces `ETA['p_fail']` (0.3) for that engine in `vf plan`'s ETA (`1 + p_fail * rr`), clamped to 0.05-0.9.

Both sections come from `vf tune --apply` and need no picks, so `MIN_PICKS` does not gate them. Without `--apply`,
`vf tune` prints them and writes nothing.

### Dropped from the first plan

The rung order per failure class is gone. `decide_cheap` gives each class at most one action, R0 and R3 always
"win", and R1/R2 share one keep/revert decision. Rung order keeps coming from `tune.ladder` (your picks).

### Cache keys

Nothing learned here reaches a memo-keyed function. `lint` and `plan` give advice only, and `tuning.yaml` is not
part of any key. A build's outputs do not change; only `out/take_history.jsonl` is new.

### Tests (tests/test_tune.py; the plan ETA in tests/test_hw.py)

- The lines of different takes give the same tuning in any order; for one take (the same key) the later line wins.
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
