# Judges

[README](../README.md) · [Episodes](episodes.md) · [Release](release.md) · [GUI](gui.md) · [MCP](mcp.md) · [Judges](judges.md) · [Titles](titles.md) · [Setup](setup.md) · [Workflow](workflow.md) · [Reference](reference.md)

Every check is an open model, or an optional blind Claude critic with a fixed rubric:

| Command | Judges | Model |
|---|---|---|
| `vf judge script a.md b.md [--context ctx.md] [--ref approved.md]` | hook, stakes, reveal, tension, dialogue, ending (12 yes/no) | Qwen3.5-9B |
| `vf judge dialogue take*.wav --text "line" [--direction "quiet, tired"]` | words heard, word error rate, same voice across takes, acting | faster-whisper, ECAPA, Step-Audio-2-mini |
| `vf judge music a.wav b.wav --target "brief" [--key]` | match to the brief, loudness curve, key / bpm | CLAP, ACE-Step LM |
| `vf judge clip shot.mp4 --q "Is there a person?=no"` | yes/no questions and a description of what happens | Qwen3-VL (GPU) |
| `vf judge image still.png --q "..."` | the same, on one picture | Qwen3-VL (GPU) |
| `vf judge video episode.yaml [--video cut.mp4]` | brightness dips, frozen frames, lip-sync, loudness | `vf check` |

**Blind critics** (rubrics in `prompts/judges/`):
```bash
vf judge critics script --entry v1=a.md --entry v2=b.md --context brief.md --out judge/
# run one fresh Claude subagent per judge/<critic>.prompt.txt, save replies as judge/<critic>.answer.md
vf judge table judge/          # per-entry mean over critics and criteria, plus the lowest criterion
```
Entries are relabelled A, B, C in a different order for each critic, and the score is derived from the criteria.
