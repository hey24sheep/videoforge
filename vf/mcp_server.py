"""videoforge as an MCP server: any MCP client (Claude Code, Claude Desktop, other agents) can plan, write, render,
check and judge episodes through tools, without knowing the CLI.

    python -m vf.mcp_server                 stdio (what Claude Code / Claude Desktop launch; see .mcp.json)
    python -m vf.mcp_server --http 8766     streamable HTTP on 127.0.0.1 (a remote or cloud agent through a tunnel)

Design:
- Every tool wraps an existing `vf` command, so the server and the CLI never disagree.
- Quick tools (lint, styles, read, judge table) answer directly. GPU work (key frames, builds, cuts, checks, judges
  that load a model) starts as a detached job under tools/jobwatch.py and returns its id at once; the client polls
  `job_status` / `job_log`. A job survives the client disconnecting.
- Paths are relative to the repo root and may not leave it; files are written only under series/ and examples/.
"""
import argparse, glob, json, os, re, subprocess, sys

try:
    from mcp.server.mcpserver import MCPServer
except ImportError as _e:   # the optional extra: one FAIL line (stderr: stdout is the stdio protocol), exit 2
    print(f'FAIL the MCP SDK is not installed ({_e})\nhint pip install -e ".[mcp]"', file=sys.stderr)
    sys.exit(2)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
WRITABLE = ('series', 'examples')

mcp = MCPServer(
    name='videoforge',
    instructions=(
        'videoforge turns a script into finished 16:9 and 9:16 videos with open models on a local GPU. '
        'Typical flow: list_styles -> new_episode or write_file (series/<s>/<ep>/episode.yaml) -> lint -> '
        'keyframes (review the sheet image) -> build (preview first) -> check -> release_cut. '
        'GPU tools return a job id: poll job_status / job_log until it ends; run one GPU job at a time. '
        'Read the resource videoforge://docs/workflow before writing an episode. Judge with judge_* tools and '
        'blind critics (critic_prompts -> run each prompt in a fresh subagent -> critic_table).'),
)


# ------------------------------------------------------------------ helpers
def _path(p, write=False):
    full = os.path.realpath(os.path.join(ROOT, p))
    if os.path.commonpath([full, os.path.realpath(ROOT)]) != os.path.realpath(ROOT):
        raise ValueError(f'path leaves the repo: {p}')
    if write and os.path.relpath(full, ROOT).replace('\\', '/').split('/')[0] not in WRITABLE:
        raise ValueError(f'writes are allowed only under {", ".join(WRITABLE)}/')
    return full


_NOISE = re.compile(r'(cupy.*warn|warn.*cupy|^\s*warnings\.warn\(|it/s\]|s/it\]|%\|)', re.I)


def _noise(line):
    """Progress bars and the CuPy import warning; every other line (lint [warn], QC WARN, ...) is kept."""
    return not line.strip() or bool(_NOISE.search(line))


def _hint(e):
    m = str(e)
    if 'no episode file' in m:
        return 'pass series/<series>/<ep>/episode.yaml or that folder; list_series shows them'
    if 'formats' in m:
        return 'ask the user which formats: yt (16:9), short (9:16), yt4k'
    if isinstance(e, FileNotFoundError):
        return 'check the path (relative to the repo root)'
    return ''


def _safe(fn):
    """Every tool answers; a failure comes back as {ok: False, error, hint} instead of an exception trace."""
    import functools

    @functools.wraps(fn)
    def w(*a, **k):
        try:
            return fn(*a, **k)
        except subprocess.TimeoutExpired as e:
            return dict(ok=False, error=f'timed out after {e.timeout:.0f} s', hint='run it as a job, or retry')
        except Exception as e:
            return dict(ok=False, error=f'{type(e).__name__}: {e}', hint=_hint(e))
    ret = fn.__annotations__.get('return')
    if ret is not None and ret is not dict:   # a str tool may now also answer {ok: False, ...}
        import inspect
        w.__annotations__ = dict(fn.__annotations__, **{'return': ret | dict})
        w.__signature__ = inspect.signature(fn).replace(return_annotation=ret | dict)
    return w


def tool(fn):
    return mcp.tool()(_safe(fn))


def _vf(*args, timeout=600):
    """Run `python -m vf ...` -> {ok, exit, output[, error]}: exit 0 = ok, 1 = a gate failed (lint errors, check BLOCK),
    2 = a usage problem (its FAIL line is `error`). CuPy's stderr warnings are dropped."""
    r = subprocess.run([PY, '-m', 'vf'] + [str(a) for a in args], cwd=ROOT, capture_output=True, text=True,
                       timeout=timeout, encoding='utf-8', errors='replace')
    err = '\n'.join(l for l in r.stderr.splitlines() if not _noise(l))
    out = (r.stdout + ('\n' + err if err.strip() else '')).strip()
    d = dict(ok=r.returncode == 0, exit=r.returncode, output=out)
    fails = [l[5:].strip() for l in out.splitlines() if l.startswith('FAIL ')]
    if r.returncode and fails:
        d['error'] = fails[-1]
    return d


def _running():
    """Ids of live jobs: jobwatch jobs running or stalled, and builds running in a terminal (vf/status.py busy)."""
    from .status import busy
    return busy()


def _job(name, argv, env=None, gpu=True):
    """Start a detached job under tools/jobwatch.py; return its id and log path. A GPU job is refused while another
    job runs (one GPU job at a time on the 8 GB card): wait for it, or stop it with job_stop."""
    if gpu:
        busy = _running()
        if busy:
            return dict(ok=False, busy=busy, error='another job is running: one GPU job at a time',
                        hint='poll job_status until it ends, or job_stop(<id>) if the user wants it stopped')
    cmd = [PY, 'tools/jobwatch.py', 'run', '--name', re.sub(r'[^\w-]', '_', name), '--resumable'] + \
          ([] if gpu else ['--no-slot'])   # a CPU job may run beside a GPU job
    for k, v in (env or {}).items():
        cmd += ['--env', f'{k}={v}']
    p = subprocess.run(cmd + ['--'] + [str(a) for a in argv], cwd=ROOT, capture_output=True, text=True)
    out = p.stdout + p.stderr
    m = re.search(r'^started (\S+)', out, re.M)   # jobwatch's own line, not 'job not started (...'
    if not m:
        return dict(ok=False, error='the job did not start', output=out.strip()[-2000:],
                    hint='run doctor(); the output above says what jobwatch refused')
    from .status import _jobwatch
    return dict(ok=True, job=m.group(1), log=os.path.join(_jobwatch().JOBS, m.group(1) + '.log'),
                next='poll job_status(job) until it is ok / FAILED; job_log(job) shows the tail')


def _name(cmd, ep):
    """Job name `<cmd>_<series>_<ep>`, as the CLI's --detach names it (vf wait ep02 finds both)."""
    p = os.path.join(ROOT, ep)
    d = p if os.path.isdir(p) else os.path.dirname(p)   # an episode folder, or a file in it
    return '_'.join([cmd, os.path.basename(os.path.dirname(d)), os.path.basename(d)])


def _env(allow_encode=False, watermark=True):
    """Job environment as the CLI's --detach sets it: no cache clean-up inside a job (VF_GC=0), text encoders only when
    asked (VF_ALLOW_ENCODE=0 also overrides a vf.config.json that turns them on), the watermark switch."""
    return dict(VF_GC='0', VF_ALLOW_ENCODE='1' if allow_encode else '0', **_wm(watermark))


def _fmts(formats):
    """'yt,short' checked against vf/spec.py FORMATS (ValueError names the choices)."""
    from .spec import FORMATS
    fs = [f.strip() for f in str(formats or '').split(',') if f.strip()]
    bad = [f for f in fs if f not in FORMATS]
    if not fs or bad:
        raise ValueError(f"formats {formats!r}: choose from {', '.join(FORMATS)} (comma list); ask the user")
    return ','.join(dict.fromkeys(fs))


def _wm(on):
    """Job env for the watermark switch (vf/render.py reads VF_WATERMARK)."""
    return {} if on else {'VF_WATERMARK': '0'}


def _ep(episode):
    p = _path(episode)
    if os.path.isdir(p):
        p = os.path.join(p, 'episode.yaml')
    if not os.path.exists(p):
        raise ValueError(f'no episode file: {episode}')
    return os.path.relpath(p, ROOT)


# ------------------------------------------------------------------ discover
@tool
def doctor() -> dict:
    """Check the machine: Python, venvs, GPU, NVENC (or the CPU encoder), ffmpeg, model folders, free disk."""
    return _vf('doctor', timeout=300)


@tool
def list_styles() -> dict:
    """Every visual style (series or per-shot `style:`), with its look and how risky it is on an 8 GB GPU."""
    return _vf('styles')


@tool
def list_series() -> dict:
    """Series folders, their episodes and the finished videos in each episode's out/ folder."""
    res = {}
    base = os.path.join(ROOT, 'series')
    for s in sorted(os.listdir(base)):
        sd = os.path.join(base, s)
        if not os.path.isdir(sd):
            continue
        eps = {}
        for e in sorted(os.listdir(sd)):
            if os.path.exists(os.path.join(sd, e, 'episode.yaml')):
                od = os.path.join(sd, e, 'out')
                eps[e] = sorted(f for f in os.listdir(od) if f.endswith('.mp4')) if os.path.isdir(od) else []
        res[s] = eps
    return res


@tool
def read_file(path: str, max_chars: int = 20000) -> str:
    """Read a text file in the repo (episode.yaml, series.yaml, a script draft, a QC json, a log)."""
    s = open(_path(path), encoding='utf-8', errors='replace').read()
    return s if len(s) <= max_chars else s[:max_chars] + f'\n[truncated at {max_chars} of {len(s)} chars; raise max_chars]'


@tool
def write_file(path: str, content: str) -> str:
    """Write a text file under series/ or examples/ (an episode.yaml, a generator script, a script draft).
    YAML files are parsed first and refused if invalid."""
    full = _path(path, write=True)
    if full.endswith(('.yaml', '.yml')):
        import yaml
        yaml.safe_load(content)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    open(full, 'w', encoding='utf-8').write(content)
    return f'wrote {os.path.relpath(full, ROOT)} ({len(content)} chars)'


@tool
def new_episode(series: str, episode: str, number: int, title: str) -> dict:
    """Scaffold series/<series>/<episode>/<episode>_gen.py (a generator that writes episode.yaml)."""
    return _vf('new', series, episode, '--no', number, '--title', title)


# ------------------------------------------------------------------ author + render
@tool
def lint(episode: str) -> dict:
    """Check an episode for authoring mistakes that cause artifacts (no GPU, seconds)."""
    return _vf('lint', _ep(episode))


@tool
def keyframes(episode: str, formats: str, allow_encode: bool = False) -> dict:
    """GPU job: the first frame of every AI shot + out/keyframes_sheet.jpg to review before any video is made.
    formats: yt (16:9), short (9:16), or both 'yt,short': ask the user, never assume.
    allow_encode=True lets text encoders load for new or changed prompts (~20 GB free RAM); without it a job whose
    prompts are not all cached stops early and says so: ask the user, then rerun with allow_encode=True."""
    ep = _ep(episode)
    formats = _fmts(formats)
    return _job(_name('keyframes', ep), [PY, '-m', 'vf', 'keyframes', ep, '--formats', formats] +
                (['--allow-encode'] if allow_encode else []), env=_env(allow_encode))


@tool
def build(episode: str, formats: str, preview: bool = True, allow_encode: bool = False, watermark: bool = True) -> dict:
    """GPU job: voices, AI clips (cached, QC'd, re-rolled), finishing, grade, captions, mix and encode.
    preview=True renders at half size / 30 fps for review; set False for the final.
    watermark=False leaves out the small hey24sheep.com/videoforge corner mark; please keep it on unless the user
    asks (it is as small as it can be and helps the project grow).
    formats: ask the user (yt, short, yt4k; comma list). allow_encode: see keyframes."""
    ep = _ep(episode)
    formats = _fmts(formats)
    argv = [PY, '-m', 'vf', 'build', ep, '--formats', formats] + (['--preview'] if preview else []) + \
           (['--allow-encode'] if allow_encode else [])
    return _job(_name('build', ep), argv, env=_env(allow_encode, watermark))


@tool
def run_pipeline(target: str, formats: str = '', until: str = 'keyframes', preview: bool = False,
                 allow_encode: bool = False, watermark: bool = True) -> dict:
    """GPU job: the path for a <ep>_gen.py or episode.yaml: gen -> lint -> voices -> keyframes -> cut -> framecheck.
    until: gen | lint | voices | keyframes (default: stop for the sheet review) | cut | framecheck.
    formats (needed from keyframes on): ask the user (yt, short, yt4k; comma list). allow_encode: see keyframes.
    watermark=False leaves out the small hey24sheep.com/videoforge corner mark; please keep it on unless the user
    asks (it is as small as it can be and helps the project grow)."""
    t = os.path.relpath(_path(target), ROOT)
    if until not in ('gen', 'lint', 'voices', 'keyframes', 'cut', 'framecheck'):
        return dict(ok=False, error=f'unknown stage {until!r}', hint='gen, lint, voices, keyframes, cut, framecheck')
    if until not in ('gen', 'lint', 'voices') and not formats:
        return dict(ok=False, error=f'until={until} needs formats', hint='ask the user: yt, short or yt,short')
    if formats:   # checked whatever the stage (a typo must fail now, not at the next run)
        formats = _fmts(formats)
    return _job(_name('run', t), [PY, '-m', 'vf', 'run', t, '--until', until] +
                (['--formats', formats] if formats else []) + (['--preview'] if preview else []) +
                (['--allow-encode'] if allow_encode else []), env=_env(allow_encode, watermark),
                gpu=until not in ('gen', 'lint'))


@tool
def check(episode: str, video: str = '', formats: str = '', lipsync: bool = True) -> dict:
    """GPU job: post-render gates on the newest render of each format (or only `video`; `formats` narrows it):
    brightness dips, frozen frames, lip-sync (lipsync=False skips the SyncNet model), loudness.
    Exit 1 in the log = BLOCK; results in <episode>/out/check_<fmt>.json."""
    ep = _ep(episode)
    if not video and not glob.glob(os.path.join(glob.escape(os.path.join(ROOT, os.path.dirname(ep))), 'out', '*.mp4')):
        return dict(ok=False, error=f'no render of {ep} yet: nothing to check',
                    hint='build(episode, formats, preview=True) first, then check')
    if video and not os.path.isfile(os.path.join(ROOT, _path(video))):
        return dict(ok=False, error=f'no such video: {video}', hint='a path inside the repo, e.g. the episode out/ file')
    argv = [PY, '-m', 'vf', 'check', ep] + (['--video', _path(video)] if video else []) + \
           (['--formats', _fmts(formats)] if formats else []) + ([] if lipsync else ['--no-sync'])
    return _job(_name('check', ep), argv, gpu=lipsync)   # without SyncNet the gates are CPU-only


@tool
def release_cut(episode: str, formats: str, phone_mb: float = 28.0, allow_encode: bool = False,
                watermark: bool = True) -> dict:
    """GPU job: series intro + episode + outro, checked and joined, plus a phone copy under phone_mb, per format.
    formats: ask the user (yt, short, yt4k; comma list). allow_encode: see keyframes.
    watermark=False leaves out the small hey24sheep.com/videoforge corner mark; please keep it on unless the user
    asks (it is as small as it can be and helps the project grow)."""
    ep = _ep(episode)
    return _job(_name('cut', ep), [PY, '-m', 'vf', 'cut', ep, '--formats', _fmts(formats), '--phone-mb', phone_mb] +
                (['--allow-encode'] if allow_encode else []), env=_env(allow_encode, watermark))


@tool
def render_titles(spec: str, watermark: bool = True) -> dict:
    """CPU job: a motion-graphics title sequence (intro / outro) from a vf.mograph spec yaml.
    watermark=False leaves out the small hey24sheep.com/videoforge corner mark; please keep it on unless the user
    asks (it is as small as it can be and helps the project grow)."""
    return _job('mcp_titles', [PY, '-m', 'vf.mograph', 'render', os.path.relpath(_path(spec), ROOT)], env=_wm(watermark),
                gpu=False)


# ------------------------------------------------------------------ jobs
@tool
def job_status(job: str = '') -> dict:
    """Recent jobs as data: id, status (running / ok / FAILED / STALLED / KILLED / STOPPED), vf run stage
    {i, n, name}, build step {i, n, name}, progress {stage, i, n, eta seconds} (AI clips, render), elapsed seconds, last
    log line, failure cause; plus GPU and temperatures. job: one id (or part)."""
    from .status import collect
    d = collect(48, show_all=True)
    if job:
        from .status import _jobwatch
        k = job.replace('pid', '').strip()   # `12345` / `pid 12345`: a terminal command, as job_log and job_stop
        d['jobs'] = [r for r in d['jobs'] if (r['id'] == f'pid {k}' if k.isdigit() else _jobwatch().match_id(job, r['id']))]
        if not d['jobs']:
            return dict(ok=False, error=f'no job matching {job!r} in the last 48 h', hint='job_status() lists them')
    return dict(ok=True, **d)


@tool
def job_log(job: str, lines: int = 60) -> str:
    """Last lines of a job's log (progress bars and the CuPy import warning dropped; lint/QC warnings kept).
    job: the id, or a unique part of it."""
    from .status import _find, _jobwatch, _shell
    try:
        j = _shell(job) or _find(_jobwatch(), job, newest=True)   # `pid N`: a command running in a terminal, as in vf logs
    except (SystemExit, Exception) as e:
        raise ValueError(str(e))
    if not j.get('log') or not os.path.isfile(j['log']):
        raise ValueError(f"{j['id']} keeps no log (started by an older vf)")
    txt = open(j['log'], encoding='utf-8', errors='replace').read().replace('\r', '\n').splitlines()
    if lines < 1:
        raise ValueError(f'lines must be 1 or more, not {lines}')
    return '\n'.join([l for l in txt if not _noise(l)][-lines:])


@tool
def job_restart(job: str = '') -> dict:
    """Rerun a job a reboot or session end killed (or one that failed on a transient cause), only when nothing else
    runs and the GPU is clear. job: id or a unique part; empty = the newest that needs it. Cached work is reused."""
    return _vf('restart', job) if job else _vf('restart')


@tool
def archive(episode: str) -> dict:
    """After the FINAL build: keep the voice takes, refs, keyframes, cast refs and settings in <episode>/archive/, so a
    lost render can be made again. Commit that folder with the episode."""
    return _vf('archive', _ep(episode), timeout=900)


@tool
def framecheck(episode: str, video: str = '') -> dict:
    """Learned frame checker (CPU): defect frames, a score per shot and a fix plan for the newest render (or `video`)."""
    return _vf('framecheck', 'check', _ep(episode), *(['--video', _path(video)] if video else []), timeout=1800)


@tool
def script_transcript(episode: str) -> dict:
    """The viewer transcript of a built episode (what a viewer sees and hears, shot by shot): the input the script
    judges read. Returns it as `output`."""
    return _vf('script-judge', 'transcript', _ep(episode))


@tool
def script_judge_prompts(premise: str, entries: dict[str, str], out_dir: str, kind: str = 'episode',
                         genre: str = '') -> dict:
    """Persona judges for 2-3 script drafts (drama 70 % + logic 30 %). Writes <out_dir>/<persona>.prompt.txt; run each
    in a FRESH subagent on the model named in <out_dir>/jobs.json, save the reply as <out_dir>/<persona>.answer.md,
    then call script_judge_table. genre: what the personas watch (default: the series' `genre:`, else drama)."""
    args = ['script-judge', 'prompts', '--premise', _path(premise), '--out', _path(out_dir, write=True), '--kind', kind]
    if genre:
        args += ['--genre', genre]
    for n, p in entries.items():
        args += ['--entry', f'{n}={_path(p)}']
    return _vf(*args)


@tool
def script_judge_table(out_dir: str) -> dict:
    """Per-draft scores, ranks and Borda total from the saved persona answers (script_judge_prompts)."""
    return _vf('script-judge', 'table', _path(out_dir))


@tool
def job_stop(job: str) -> dict:
    """Stop a running job (only when the user asks): a job id, a unique part of it, or `pid N` for a command running
    in a terminal (job_status lists both). Cached work is kept; the job is marked STOPPED."""
    if str(job).startswith('-'):   # `-h` printed the help and reported a successful stop
        return dict(ok=False, exit=2, job=job, error='job must be a job id, a part of it, or `pid N`')
    return dict(_vf('stop', job, timeout=120), job=job)   # the CLI's own stop: same lookup, escalation and outcome


@tool
def voices(episode: str) -> dict:
    """GPU job: act and check every dialogue line, then print their timings (set shot/line `at:` from them)."""
    ep = _ep(episode)
    return _job(_name('voices', ep), [PY, '-m', 'vf', 'voices', ep], env=_env())


@tool
def list_formats() -> dict:
    """Output formats: name -> width x height and label. Ask the user which ones before any render."""
    from .spec import FORMATS
    return {k: dict(size=f"{v['W']}x{v['H']}", label=v['label']) for k, v in FORMATS.items()}


# ------------------------------------------------------------------ judges
@tool
def judge_music(files: list[str], target: str, avoid: list[str] | None = None) -> dict:
    """Rank music takes: CLAP match to `target` minus `avoid`, plus each take's loudness per second (CPU)."""
    args = ['judge', 'music'] + [_path(f) for f in files] + ['--target', target]
    for a in avoid or []:
        args += ['--avoid', a]
    return _vf(*args)


@tool
def judge_clip(file: str, questions: list[str] | None = None, frames: int = 8) -> dict:
    """GPU job: a vision-language model describes a clip or still and answers yes/no questions.
    Write a question as 'Is there a person in frame?=no' to mark the expected answer."""
    kind = 'image' if file.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')) else 'clip'
    argv = [PY, '-m', 'vf', 'judge', kind, _path(file), '--frames', str(frames)]
    for q in questions or []:
        argv += ['--q', q]
    return _job('mcp_judge', argv)


@tool
def judge_script(files: list[str], context: str = '', genre: str = '') -> dict:
    """GPU job: score script drafts with the local rubric model (12 yes/no craft questions each). genre: named in
    the rubric (default: the series' `genre:` next to `context`, else drama)."""
    argv = [PY, '-m', 'vf', 'judge', 'script'] + [_path(f) for f in files] + (['--context', _path(context)] if context else [])
    argv += ['--genre', genre] if genre else []
    return _job('mcp_script', argv)


@tool
def judge_dialogue(files: list[str], text: str, direction: str = '') -> dict:
    """Job: voice takes of one line: words heard + error rate, same voice across takes, acting (if installed)."""
    argv = [PY, '-m', 'vf', 'judge', 'dialogue'] + [_path(f) for f in files] + ['--text', text]
    return _job('mcp_dialogue', argv + (['--direction', direction] if direction else []))


@tool
def critic_prompts(kind: str, entries: dict[str, str], out_dir: str, context: str = '') -> dict:
    """Blind critics. kind: script | dialogue | video. entries: {name: path} (text files, or frame-sheet images for
    video). Writes one prompt per critic (Opus, Sonnet) with relabelled, reordered entries.
    Run each prompt in a FRESH subagent, save its reply to <out_dir>/<critic>.answer.md, then call critic_table."""
    args = ['judge', 'critics', kind, '--out', _path(out_dir, write=True)]
    for n, p in entries.items():
        args += ['--entry', f'{n}={_path(p)}']
    if context:
        args += ['--context', _path(context)]
    out = _vf(*args)
    d = _path(out_dir)
    if not os.path.isdir(d):
        return dict(ok=False, error='no prompts written', output=out)
    return {f[:-11]: os.path.relpath(os.path.join(d, f), ROOT) for f in os.listdir(d) if f.endswith('.prompt.txt')}


@tool
def critic_table(out_dir: str) -> dict:
    """Scores from the critics' saved answers: per-entry mean over critics and criteria, and the lowest criterion."""
    return _vf('judge', 'table', _path(out_dir))


# ------------------------------------------------------------------ docs
for _uri, _rel, _desc in [('videoforge://docs/readme', 'README.md', 'Setup, commands, styles, timings'),
                          ('videoforge://docs/episodes', 'docs/episodes.md', 'Series, voices, episodes, script checks, takes'),
                          ('videoforge://docs/workflow', 'docs/workflow.md', 'Idea to delivered video, with every gate'),
                          ('videoforge://docs/reference', 'docs/reference.md', 'Episode fields, camera, caching, models'),
                          ('videoforge://styles', 'styles/styles.yaml', 'Style profiles')]:
    def _make(rel):
        return lambda: open(os.path.join(ROOT, rel), encoding='utf-8').read()
    mcp.resource(_uri, name=_rel, description=_desc)(_make(_rel))


@mcp.prompt()
def make_video(idea: str, seconds: int = 30) -> str:
    """Start a new video from an idea."""
    return (f'Make a {seconds}-second video with videoforge from this idea: {idea}\n'
            'First ask me which formats I want (yt = 16:9 1080p, short = 9:16 1080x1920, yt4k); never assume. Read videoforge://docs/workflow first. Write 2-3 script options and judge them with critic_prompts / '
            'critic_table; pick a style with list_styles; write the episode with write_file; lint; keyframes and '
            'show me the sheet; then build a preview, check it, and only then the final.')


def main():
    ap = argparse.ArgumentParser(prog='python -m vf.mcp_server')
    ap.add_argument('--http', type=int, default=0, help='serve streamable HTTP on 127.0.0.1:<port> instead of stdio')
    a = ap.parse_args()
    if a.http:
        mcp.run('streamable-http', host='127.0.0.1', port=a.http)
    else:
        mcp.run()


if __name__ == '__main__':
    main()
