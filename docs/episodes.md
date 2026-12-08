# Series and episodes

[README](../README.md) · [Episodes](episodes.md) · [Release](release.md) · [GUI](gui.md) · [MCP](mcp.md) · [Judges](judges.md) · [Titles](titles.md) · [Setup](setup.md) · [Workflow](workflow.md) · [Reference](reference.md)

Write a series, its voices and episodes, check the script, generate step by step and choose takes. Every field: [reference.md](reference.md).

## Series and episode files

```text
series/<series>/
  series.yaml        # style, look, fonts, captions, characters, voices, cast lock, intro/outro, release name
  cast/              # 1-3 reference images per character (cast lock)
  <ep>/              # one folder per episode: episode.yaml (or <ep>_gen.py), picks.yaml, out/
```
Start from `series/demo/series.yaml`. Characters go under `characters:` (prompts use `{key}`), faces under `cast:`.
Pick a look with `style:` ([styles](../README.md#-styles-and-formats)).

**Voices.** Each speaker gets a reference voice; every take is transcribed and re-made when words are dropped:
```yaml
voices:
  narrator: {ref: default}                               # Chatterbox's built-in speaker (male)
  host: {ref: "kokoro:af_heart"}                          # a synthetic voice: af_ = US female, bf_ = UK female
  caller: {ref: voices/caller.wav, exaggeration: 0.7}   # your own 5-15 s recording
```
`kokoro:<voice>` needs no recording: Kokoro-82M reads a short text once in that voice, the clip is cached, and
Chatterbox then speaks every line with it (the first letter of the voice name is its accent: `a` US, `b` UK English).
A recording path is looked up in the episode folder, then the series folder. Add `direct:` to a voice for acted takes
that must pass every gate. Use only synthetic or self-recorded voices; never clone a real person's voice without
consent.

**Genre.** `genre: "cozy mystery"` (episode, series or style; default "drama") sets what the script judges expect.

**The episode.** `vf new <series> <ep> --no 1 --title "Pilot"` writes `series/<series>/<ep>/<ep>_gen.py`. Write the
beats and lines there; it times the shots from the real voice takes (worked example:
[series/demo/ep02/ep02_gen.py](../series/demo/ep02/ep02_gen.py)). To design shots with Claude, paste
[prompts/director.md](../prompts/director.md) with your premise: it returns a shot list, dialogue and music cues as
YAML.

## Check the script before spending GPU time

| Tool | Use it for |
|---|---|
| `vf script-qa drafts/*.md --bible bible.md` | a quick local gate: 12 yes/no craft questions against the series bible |
| `vf script-judge prompts` + `vf script-judge table` | choosing between 2-3 drafts: persona judges (optional Claude subagents), drama 70 % + logic 30 %, ranked |
| `vf script-judge transcript` | judging what a viewer actually sees and hears in a built episode |
| `vf judge script` | any script outside an episode (reels, ads) |

```bash
vf script-judge prompts --premise P.md --entry A=a.md --entry B=b.md --out judge/   # one prompt per judge
vf script-judge table judge/                                                        # drama + logic score, ranking
```
The Claude critics are optional prompts for an AI agent session. The pipeline itself needs no account or paid API.

## Generate, step by step

A generator episode has no `episode.yaml` until it runs: `vf run series/<series>/<ep> --until lint` writes it.
```bash
vf lint      series/<series>/<ep>                    # authoring mistakes that cause artifacts or late failures
vf voices    series/<series>/<ep>                    # acted, transcribed, scored takes + timings
vf keyframes series/<series>/<ep> --formats short    # first frames -> out/keyframes_sheet.jpg
vf plan      series/<series>/<ep> --formats short    # engine, device and ETA per shot for this machine
```
Review `out/keyframes_sheet.jpg` before animating; pin a frame you like with `keyframe_seed:`. `vf plan` only
advises: copy a suggestion into the episode to use it. Or run it all at once:
`vf run series/<series>/<ep> --formats short --allow-encode --detach` (stops after the key frames; `--until cut`
goes on to the release). New prompts need `--allow-encode`, because the text encoders want ~20 GB of free RAM.

## Choose takes

After a build, `out/clip_qc.json` lists every take each AI shot made. Keep or reject one:
```bash
vf pick series/<series>/<ep> clip s03 2                     # build with take 2 (or a seed): no re-rolls for s03
vf pick series/<series>/<ep> reject s03 1001 --why wobble   # never keep that take while another exists
vf tune series/<series>                                     # what 8+ picks teach; --apply writes tuning.yaml
```
Choices go to `<ep>/picks.yaml`; commit it with the episode. The GUI's "Use this take" and "Re-roll" do the same.
`vf tune` moves each check's weight or threshold by at most 25 % and also learns prompt words that keep failing
(`vf lint` warns about them) and each engine's re-roll rate (`vf plan` uses it).
