# Owner rules for the videoforge workflow

The owner's standing rules for their own series. They sit on top of [workflow.md](workflow.md), which is the generic
path every user and agent follows. Paths and tools here are the owner's machine (Windows, `D:\claude_work\hero_film`).

## Rules that apply to every step
- Fully local, open commercial licences only, no accounts, no paid APIs, no real-person voice cloning, no InsightFace.
- Never delete: move to `_trash/<date>` (videoforge or hero_film). Work only inside videoforge, the scratchpad and hero_film.
- One heavy GPU process at a time, always under `process_cap` (7.2 GB). Before any heavy run: `nvidia-smi` shows 0 MiB, no
  stray python. Wrap long runs with `tools/memwatch.ps1 <csv>`; afterwards `tools/passcheck.ps1 <csv>` (shared memory must stay flat).
- Never add flashes, dips, flicker, crash zooms or transitions the owner did not ask for. Disclose every choice of mine.
- Ask on taste decisions. Ask which formats before a final render. Models for every check, formulas only for exact facts.
- Python: `%LOCALAPPDATA%\Programs\Python\Python312\python.exe` (render, vf CLI); gen venv and tts venv are used through
  `vf.gen.bridge` only. pip into the tts venv needs `--no-deps` or a torch pin.

## Owner-only steps
- Script gate numbers: the winner needs >= 7.0 from both blind critics, no criterion < 5, the same winner (or within 0.3);
  at most two revisions. Show the owner the winner and both score tables.
- The owner's own eyes are the final gate. Weight story clarity and visible artifacts above polish.
- Close out: update `STATE.md` (decisions, files, blockers), save a memory for anything non-obvious, move superseded
  renders to `_trash/<date>` (never delete).
- Sending: send the release and phone copy with the file tool; say what changed, what was not verified, what is still flawed.
- History: this path was written 2026-11-06 from the Dead Air ep01 work; each gate exists because a defect got through
  without it.
