# MCP server: let an AI agent run the studio

[README](../README.md) · [Episodes](episodes.md) · [Release](release.md) · [GUI](gui.md) · [MCP](mcp.md) · [Judges](judges.md) · [Titles](titles.md) · [Setup](setup.md) · [Workflow](workflow.md) · [Reference](reference.md)

## MCP server

videoforge ships a [Model Context Protocol](https://modelcontextprotocol.io) server. Describe the video you want; the
agent writes the episode, shows you the key frames, builds and checks it.

```bash
py -3.12 -m pip install -e ".[mcp]"      # adds the MCP SDK and the `vf-mcp` command
```
- **Claude Code:** open the repo; `.mcp.json` registers the server (approve it once).
- **Claude Desktop and other clients:** add `{ "mcpServers": { "videoforge": { "command": "vf-mcp" } } }` to the
  client's MCP config.
- **Remote agent:** `python -m vf.mcp_server --http 8766` serves streamable HTTP on 127.0.0.1; expose it through
  your own tunnel and auth.

Every tool with its parameters: [MCP tool reference](mcp-tools.md).

| Group | Tools |
|---|---|
| discover | `doctor`, `list_styles`, `list_formats`, `list_series`, `read_file` |
| author | `write_file` (series/ and examples/ only, YAML validated), `new_episode`, `lint` |
| render (GPU jobs) | `voices`, `keyframes`, `build`, `run_pipeline`, `check`, `release_cut`, `render_titles` |
| after the build | `framecheck`, `archive` |
| jobs | `job_status`, `job_log`, `job_stop`, `job_restart` |
| judge | `judge_music`, `judge_clip`, `judge_script`, `judge_dialogue`, `critic_prompts`, `critic_table`, `script_transcript`, `script_judge_prompts`, `script_judge_table` |

Resources: `videoforge://docs/readme`, `videoforge://docs/episodes`, `videoforge://docs/workflow`,
`videoforge://docs/reference`, `videoforge://styles`. The prompt `make_video(idea, seconds)` starts the whole flow and
asks you for the formats.

GPU tools return a job id at once and keep running if the client disconnects; the agent polls `job_status`. One GPU
job runs at a time: a second is refused with the running job's id. Render tools need `formats`, and text encoders
load only with `allow_encode=True`. Quick tools answer `{ok, exit, output}` (exit 1 = a gate failed, 2 = a usage
problem); a failed call answers `{ok: false, error, hint}`. Paths cannot leave the repo.
Try: *"Make a 15-second 16:9 video of a lighthouse in a storm, realistic style. Show me the key frames before you
build."*

## Working with Claude Code

- `CLAUDE.md`: the rules every session follows (cache keys, files not to edit, workflow gates, model limits).
- `CLAUDE.local.md` (gitignored): your own rules; Claude Code reads it next to `CLAUDE.md`.
- `.claude/skills/`: skills for script doctoring, story planning and review, and writing craft (the story and
  writing skills are third-party, Apache-2.0).
- `.mcp.json`: registers the MCP server, so Claude calls `build`, `keyframes`, `judge_*` and the other tools directly.
