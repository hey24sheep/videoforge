# Render, check, release

[README](../README.md) · [Episodes](episodes.md) · [Release](release.md) · [GUI](gui.md) · [MCP](mcp.md) · [Judges](judges.md) · [Titles](titles.md) · [Setup](setup.md) · [Workflow](workflow.md) · [Reference](reference.md)

```bash
vf build series/<series>/<ep> --formats yt --preview   # half resolution, 30 fps
vf build series/<series>/<ep> --formats yt,short       # final
vf check series/<series>/<ep>                          # exit 1 = blocked
vf cut   series/<series>/<ep> --formats short          # intro + episode + outro + phone copy
```
- Outputs land in `series/<series>/<ep>/out/`. Captions are burned in: subtitles on 16:9, large word chunks on 9:16.
- Every render command needs `--formats`: `yt` (1920x1080), `short` (1080x1920), `yt4k` (3840x2160), or a list
  such as `yt,short`.
- `vf cut` writes one release file and one phone copy per format (`..._FULL.mp4` for `short`, `..._FULL_yt.mp4` for
  `yt`), and pins the released AI clip takes in `picks.yaml`, so a later QC or heal change cannot alter them.
- An episode argument may be the folder or its `episode.yaml`.

## Long jobs

Long jobs survive a closed terminal with `--detach` (on `build`, `keyframes`, `voices`, `cut` and `run`):
```bash
vf build series/<series>/<ep> --formats short --detach   # prints the job id
vf status                                                # running and recent jobs, stage, GPU, temperatures
vf logs <id> -f                                          # follow a job's log (part of the id is enough)
vf wait <id>                                             # block until it ends (progress + ETA); exit code = result
vf stop <id>                                             # stop it (cached work is kept)
vf restart                                               # rerun a job a reboot or a closed session killed
```
`python tools/jobwatch.py watch --id <id>` waits for the next event (error, milestone, stall, end); agents use it.
