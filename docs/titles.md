# Title sequences (intro / outro)

[README](../README.md) · [Episodes](episodes.md) · [Release](release.md) · [GUI](gui.md) · [MCP](mcp.md) · [Judges](judges.md) · [Titles](titles.md) · [Setup](setup.md) · [Workflow](workflow.md) · [Reference](reference.md)

`vf/mograph.py` renders motion-graphics titles: photos and documents as cards floating in 3D, a drifting camera,
depth fog, dust and grain, two-line titles, a cut-out figure and a production card. It runs on the CPU.
```bash
python -m vf.mograph render examples/titles/demo_titles.yaml
```
Copy `examples/titles/demo_titles.yaml` and change the cards, titles, `house:` card, `watermark:` and `music:`. Every
field is described at the top of `vf/mograph.py`. On a machine with only the title tool: `pip install numpy
opencv-python-headless pillow pyyaml` and ffmpeg.
