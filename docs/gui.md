# GUI

[README](../README.md) · [Episodes](episodes.md) · [Release](release.md) · [GUI](gui.md) · [MCP](mcp.md) · [Judges](judges.md) · [Titles](titles.md) · [Setup](setup.md) · [Workflow](workflow.md) · [Reference](reference.md)

```bash
vf gui                     # opens http://127.0.0.1:8765 (--port N, --no-open); runs until Ctrl+C
```
The same pipeline in the browser. It runs the same `vf` commands and background jobs, so the terminal, the GUI and an
MCP agent always see the same state.

- **Episodes:** every series and episode, and a form for a new one.
- **Episode:** each step as a checkpoint (Generate, Lint, Voices, Keyframes, Preview, Final, Check, Release) with its
  state (not run, running with progress and ETA, done, out of date, failed, blocked) and preview: lint findings,
  voice takes, the key-frame sheet, a player per format, the check gates. "Continue" moves to the next checkpoint.
- **Jobs:** progress, live log, Stop and Restart.
- **Setup:** the `vf setup` machine scan with suggested settings and an Apply button, `vf doctor`, temperatures and
  every `VF_*` setting. The scan only reads (no network, at most 20 s); Apply never touches the thermal limits or the
  watermark, and keeps `vf.config.json.bak`.

Formats are chosen on every render (nothing is pre-ticked), one GPU job runs at a time, text encoders load only
when you tick "Allow text encoders", the watermark stays on unless you untick it, and the page listens on
127.0.0.1 only.
