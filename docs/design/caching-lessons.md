# Caching intermediate data and a lessons ledger

Status: plan (scored before building). Goal: re-rolls and rebuilds get faster, and the harness stops repeating the
same mistakes across episodes of a series. The builds must stay deterministic: the same files give the same output.

## What is already cached (no work)

- Prompt encodings: K6 (`k6_batch.encode_missing`, `_emb_path`) and FastWan (`fastwan_batch.embeddings`). The text
  encoder loads only for prompts it has not seen.
- Per-keyframe analysis: face features (`cast.faces`, `identity`), clip QC (`clipqc` measure / repair), retime,
  upscale, plate lock, face tone. All are memo-cached by content.
- Takes: every take is memo-cached by seed. `out/clip_qc.json` `candidates` keeps the earlier builds' takes of a
  shot while its keyframe, motion prompt and engine stay the same (P6).

## C1. gc keeps every recorded candidate take (CPU, small)

Today `vf gc` keeps only the files the last build touched (`memo.TOUCHED`). The raw takes of earlier builds that
`candidates` still lists can be moved to the Recycle Bin. A later `vf pick clip` of such a take then has to generate
it again.

The fix: `gc` also keeps every file that an episode's `out/clip_qc.json` candidates name, for the episodes found under
`series/`. Each candidate records its take path (the field is added if it is missing). Grace days still apply to
everything else.

Test: a candidate's file survives `gc`, and a file no candidate names is collected as before.

## C2. Keyframe latent cache for FastWan (CPU path)

FastWan VAE-encodes the keyframe for every job (`fastwan_batch.py`, the `vae.encode` call). A re-roll with a new
seed encodes the same image at the same size again. On CPU with the full bf16 VAE this costs about tens of seconds
per job. This is an estimate: it gets measured first with `VF_FASTWAN_VAE=bf16` on one 480x832 keyframe.

The cache works like `embeddings()`:
- The key is (keyframe content hash, w, h, VAE dtype, model id).
- It stores the normalised `cond` tensor as `.npy` under `cache/fastwan/cond/`.
- It is read before the VAE call and written after it.

The helper `cond_latent(key, encode)` is pure, so it is tested on CPU with a fake encoder: the first call encodes and
a second call does not. The worker test runs only when the gen venv exists.

K6 is out of scope: its pipeline encodes inside diffusers, and changing that needs the GPU PC.

## C3. Partial regeneration prototype (GPU PC, research only)

Re-generate only a bad window of a take: keep the good frames, then run I2V from the last good frame for the bad
span (Wan2.2 `last_image` pins the end). No code in vf/ until a prototype on the PC shows the seam is invisible.
Backlog item only.

## C4. Keep the gen worker loaded between jobs

Already in Ideas ("park the gen worker"). It needs a RAM measurement on the PC. Unchanged.

## L. Lessons ledger: `series/<s>/lessons.yaml`

A plain committed file, written only by `vf lessons <series> --apply`, in the same style as `vf tune`. It needs no
cache or machine data at read time. With no file, everything behaves exactly as today. `--reset` deletes it.

### Inputs

`<ep>/out/heal_history.jsonl` is append-only. The build adds one line per heal.json entry (the decision and the
act-rung result), plus the shot's motion prompt words and engine. Lines are deduplicated by
`(shot, fp, seed, action, rung)`, so rebuilding the same take adds nothing. It is gitignored like the rest of `out/`.
`vf lessons` reads it for every episode of the series.

### Derived content, deterministic and bounded

1. **Rung order per failure class.** Each act-mode rung counts its outcomes per smart-check class: `result: kept`
   is a win, discarded is a loss. A rung's rank is its Beta mean, shrunk toward the default order with 2
   pseudo-trials, as in `tune.ladder`. It is used only where a class has at least `MIN_N = 5` outcomes. Precedence:
   picks.yaml `heal:` override > lessons per-class order > tune.ladder > built-in LADDER. `stop` stays last.
   Act mode only; report mode logs what the order would be.
2. **Prompt words that keep failing.** For each motion-prompt word (lower-cased, stop words dropped), it counts the
   takes per failure class. A word is a lesson when:
   - it appears in at least 4 takes over at least 2 shots, and
   - its failure rate is at least 0.6 and at least 2x the series base rate for that class.
   At most 20 words are kept, ranked by count. `vf lint` WARNs (never FAILs) when a shot's motion prompt uses one,
   with the evidence, for example: "lessons: 'spins' -> camera_move 4/5 takes (2 shots)".
3. **Re-roll rate per engine.** This is the mean attempts per shot. `vf plan` uses it for the ETA, in place of the
   fixed 1.0, when there are at least 5 shots of that engine.

### Interfaces

- `vf lessons <series>` prints what it would write and changes nothing.
- `--apply` writes the file and `--reset` deletes it.
- MCP: none for now.

### Consumers

- `vf lint` (the shot doctor): reads lessons.yaml from the episode's series folder.
- `vf plan`: reads the engine re-roll rates.
- `heal.decide_cheap`: gets the per-class order through a new `lessons.order(spec, cls)`.
- `load()` clamps and validates the file, like `tune.load`, and ignores a malformed file with one warning.

### Cache keys

`lessons.order` changes which rung runs, not how a rung makes its output. The rung outputs keep their own memo keys,
so no render or clip key changes. lessons.yaml is not part of any key.

### Tests (tests/test_lessons.py)

- Deduplication: the same history twice gives the same ledger.
- Thresholds: 3 takes give no lesson and 4 takes give one.
- Precedence: a picks.yaml override beats lessons, which beats tune.
- A malformed file is ignored.
- Lint warns with evidence and the exit code stays 0.
- The plan ETA uses the rate only at 5 or more shots.
- With no lessons.yaml, the build output and heal.json are byte-identical to before.

## Order of work

1. C1, then L inputs (heal_history.jsonl), then L derivation and CLI, then the consumers.
2. C2 is independent; its measurement needs a CPU gen venv (ask before the long run).
3. C3 and C4 stay in the backlog for the GPU PC.
