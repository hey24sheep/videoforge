"""One-command tools for the whole package: run an episode, check the machine, start new episodes.

  vf run <ep_gen.py | episode.yaml> [--until STAGE] [--formats F] [--allow-encode] [--preview] [--detach]
      the full path from script to release, each stage a subprocess, stops at the first failure:
        gen       run the episode generator (if a *_gen.py is given) -> episode.yaml
        lint      vf lint (errors stop the run)
        voices    vf voices (directed voices, out/voices.json); then gen again so shots follow the real takes
        keyframes vf keyframes --formats F (+ out/keyframes_sheet.jpg); the default last stage
        cut       vf cut: intro + episode + outro, vf check, join, phone copy (or a --preview build)
        framecheck  the learned frame checker (vf/framecheck.py) on the new build: out/framecheck_fixes.md. It
                  never stops the run (skipped with a note when no model is trained yet).
      --until defaults to keyframes (stop for the sheet review); --formats is needed from keyframes on, and text
      encoders load only with --allow-encode (the old run forced both: short + encoders on). --detach starts the same run under tools/jobwatch.py (survives
      the session) and prints the job id to watch.
  vf doctor   checks interpreters, venvs, GPU/VRAM, NVENC, ffmpeg, model folders, fonts, free disk
  vf new <series> <ep> --no N --title "Title"   scaffolds series/<series>/<ep>/<ep>_gen.py on vf/autolayout.py
"""
import os, re, shutil, subprocess, sys, time
_AI = os.environ.get('VF_AI_ROOT', r'C:\videoforge-ai')  # root of the AI venvs, tools and models (docs/setup.md: Configuration)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGES = ['gen', 'lint', 'voices', 'keyframes', 'cut', 'framecheck']


def _py():
    return sys.executable


def _sh(args, log):
    log('$ ' + ' '.join(args))
    t = time.time()
    r = subprocess.run(args, cwd=ROOT)
    log(f'  -> exit {r.returncode} in {time.time() - t:.0f}s')
    return r.returncode


def run(target, until='keyframes', preview=False, detach=False, log=print, formats=None):
    """formats: list (or comma string) of output formats; needed from the keyframes stage on (no default: you
    pick the formats of every render). Text encoders load only when VF_ALLOW_ENCODE=1 (`vf run --allow-encode`)."""
    target = os.path.abspath(target)
    if os.path.isdir(target):   # an episode folder: its generator if it has one, else its episode.yaml
        g = os.path.join(target, os.path.basename(target) + '_gen.py')
        gens = sorted(f for f in os.listdir(target) if f.endswith('_gen.py'))   # any *_gen.py, as vf build's check
        if not os.path.exists(g) and len(gens) == 1:
            g = os.path.join(target, gens[0])
        elif not os.path.exists(g) and len(gens) > 1:
            from .ui import UsageError
            raise UsageError(f"{target} has {len(gens)} generators ({', '.join(gens)}): name the one to run")
        target = g if os.path.exists(g) else os.path.join(target, 'episode.yaml')
    if not os.path.exists(target):
        from . import ui
        ui.fail(f'no such file or folder: {target}')
        ui.info('vf run takes <ep>_gen.py, an episode.yaml or the episode folder (vf new makes one)')
        return 2
    fmts = ','.join(formats) if isinstance(formats, (list, tuple)) else (formats or '')
    if STAGES.index(until) >= STAGES.index('keyframes') and not fmts:
        log(f'--until {until} needs --formats (e.g. short or yt,short)')
        return 2
    if detach:
        gpu = STAGES.index(until) > STAGES.index('lint')   # gen + lint only: CPU work, no GPU job slot (as MCP does)
        if gpu:
            from .build import one_job
            one_job()
        epdir = os.path.dirname(os.path.abspath(target))
        name = '_'.join(['run', os.path.basename(os.path.dirname(epdir)), os.path.basename(epdir)])
        args = [_py(), os.path.join(ROOT, 'tools', 'jobwatch.py'), 'run', '--name', name, '--resumable', '--env', 'VF_GC=0',
                '--env', 'PYTHONIOENCODING=utf-8'] + ([] if gpu else ['--no-slot']) + \
               ['--', _py(), '-m', 'vf', 'run', target, '--until', until] + \
               (['--formats', fmts] if fmts else []) + (['--preview'] if preview else []) + \
               (['--allow-encode'] if os.environ.get('VF_ALLOW_ENCODE') == '1' else [])
        return subprocess.run(args, cwd=ROOT).returncode
    gen = target if target.endswith('.py') else None
    ep = os.path.join(os.path.dirname(target), 'episode.yaml') if gen else target
    if preview and gen:
        ep = os.path.join(os.path.dirname(target), 'episode_preview.yaml')
    stop = STAGES.index(until)

    def regen():
        return _sh([_py(), gen] + (['--preview'] if preview else []), log) if gen else 0

    steps = [
        ('gen', regen),
        ('lint', lambda: _lint(ep, log, fmts)),
        ('voices', lambda: _sh([_py(), '-m', 'vf', 'voices', ep], log) or regen()),
        ('keyframes', lambda: _sh([_py(), '-m', 'vf', 'keyframes', ep, '--formats', fmts], log)),
        ('cut', lambda: _sh([_py(), '-m', 'vf', 'build', ep, '--formats', fmts, '--preview'], log)
         if preview else _sh([_py(), '-m', 'vf', 'cut', ep, '--formats', fmts], log)),
        ('framecheck', lambda: _framecheck(ep, log) if not preview else 0),
    ]
    for i, (name, fn) in enumerate(steps):
        if i > stop:
            break
        from . import ui
        if ui.live() and log is print:   # terminal: a coloured rule; logs keep the line tools/jobwatch.py and vf status read
            ui.CON.rule(f'[bold {ui.ACCENT}][{i + 1}/{stop + 1}] {name}[/]', align='left', style=ui.ACCENT)
        else:
            log(f'=== [{i + 1}/{stop + 1}] {name}')
        rc = fn()
        if rc:
            log(f'=== run stopped at {name} (exit {rc})')
            return rc
    log('=== run done' + (f' (stopped after {until} for review)' if until not in ('cut', 'framecheck') else ''))
    rel = os.path.relpath(target, ROOT)
    nxt = {'keyframes': f'look at {os.path.relpath(os.path.join(os.path.dirname(ep), "out", "keyframes_sheet.jpg"), ROOT)}, '
                        f'then vf run {rel} --formats {fmts} --until cut',
           'cut': f'vf check {os.path.relpath(ep, ROOT)}' if preview else 'watch the release file in out/ on the phone',
           'voices': f'set at: from the timings, then vf run {rel} --formats {fmts or "<formats>"}'}.get(until)
    if nxt:
        log(f'next: {nxt}')
    return 0


def _framecheck(ep, log):
    """Warn-only stage: a missing model or a failure is logged, never an exit code."""
    from . import framecheck
    if not os.path.exists(framecheck._p('model.pkl')):
        log('  framecheck: no trained model yet (vf framecheck learn + train); skipped')
        return 0
    try:
        framecheck.check(ep, log=log)
    except Exception as e:   # the checker must never cost a finished build
        log(f'  framecheck failed (ignored): {type(e).__name__}: {e}')
    return 0


def _lint(ep, log, fmts=''):
    from . import spec as S
    from .lint import LAYOUT_FORMATS, lint
    items = lint(S.load(ep), [f for f in fmts.split(',') if f] or LAYOUT_FORMATS)   # safe area of the run's formats
    for lvl, where, msg in items:
        log(f'  [{lvl}] {where}: {msg}')
    errs = sum(i[0] == 'error' for i in items)
    log(f"  lint: {errs} error(s), {sum(i[0] == 'warn' for i in items)} warning(s)")
    return 1 if errs else 0


# ------------------------------------------------------------------ doctor
def _wrap(line, indent):
    """Wrap a doctor line to the terminal with a hanging indent (piped output: unchanged)."""
    if not sys.stdout.isatty():
        return line
    import shutil, textwrap
    return textwrap.fill(line, max(60, shutil.get_terminal_size().columns - 1), subsequent_indent=' ' * indent,
                         break_on_hyphens=False)

def tier_lines(t, err=None):
    """vf doctor's hardware-tier lines: the tier, what it implies, what the next tier up adds."""
    from . import hw
    if t is None:
        return [f'  warn hardware tier  (not probed: {err})']
    how = 'probe' if t.source == 'probe' else f'{t.source}; the probe says {t.detected}'
    gpu = f'NVIDIA {t.vram_gb:g} GB' if t.nvidia else 'no NVIDIA GPU'
    out = [f"  info hardware tier {t.name}  ({how}: {gpu}, {t.ram_gb:g} GB RAM, {t.cores} threads"
           f"{', AMX' if t.amx else ''})"]
    if t.note:
        out.append(f'       note: {t.note}')
    out += [f'       {x}' for x in hw.lines(t)]
    nx = hw.next_up(t)
    if nx:
        out.append(f"       next tier {nx} ({hw.needs(nx)}) adds: {'; '.join(hw.unlocks(t)) or 'nothing new'}")
    return out


def doctor(log=print, as_json=False):
    """Every part videoforge uses, in three tiers: core (needed to render at all; a FAIL here = exit 1), GPU (speed:
    without it vf renders on the CPU, slowly) and AI (needed to make new voices, frames, clips). Optional parts are
    listed as 'opt'. Every line that is not ok carries the fix."""
    rows, verdict = doctor_rows()
    core_ok = verdict['render']
    from . import hw
    try:   # the hardware tier (vf/hw.py) never stops the doctor
        t, t_err = hw.tier(), None
    except Exception as e:
        t, t_err = None, f'{type(e).__name__}: {e}'
    if as_json:
        import json
        tier = dict(t.as_dict(), implies=hw.lines(t), next=hw.next_up(t), next_adds=hw.unlocks(t)) if t else \
            dict(error=t_err)
        print(json.dumps(dict(checks=rows, ready=verdict, tier=tier), indent=1))
        return 0 if core_ok else 1
    log('videoforge doctor')
    for tier, title in (('core', 'core: needed to render'), ('gpu', 'GPU: speed (else CPU, slow)'),
                        ('ai', 'AI: new voices, keyframes, clips'),
                        ('jobs', 'background jobs (--detach, GUI, MCP): the thermal guard')):
        log(f'  {title}')
        for r in rows:
            if r['tier'] == tier:
                log(_wrap(f"  {r['status']:4s} {r['what']}" + (f"  ({r['detail']})" if r['detail'] else ''), 7))
                if r['fix']:
                    log(_wrap(f"       fix: {r['fix']}", 12))
    log(f"  info encoder for build/cut: {verdict['encoder']} (VF_ENCODER={os.environ.get('VF_ENCODER', 'auto')}); "
        f"{verdict['jobs_running']} job(s) running")
    for x in tier_lines(t, t_err):
        log(_wrap(x, 7))
    yes = lambda b: 'yes' if b else 'no'
    log(f"doctor: render {yes(verdict['render'])} · GPU speed {yes(verdict['gpu_render'])} · "
        f"AI stages {yes(verdict['ai'])} · background jobs {yes(verdict['jobs'])}")
    if not (verdict['ai'] and verdict['jobs']):
        log('next: vf setup  (scans this machine: what it can run, where the AI folders are, settings to fix)')
    return 0 if core_ok else 1


def doctor_rows(gpu_probe=True):
    """(rows, verdict) for vf doctor and vf setup. gpu_probe=False skips the NVENC test encode (a GPU job is running)."""
    rows = []

    def item(tier, good, what, detail='', fix='', optional=False):
        st = 'ok' if good else ('opt' if optional else ('FAIL' if tier == 'core' else 'warn'))
        rows.append(dict(tier=tier, status=st, what=what, detail=str(detail or ''), fix='' if good else fix))

    pip = 'pip install -e .  (docs/setup.md step 2)'
    item('core', sys.version_info >= (3, 11), 'python', sys.version.split()[0] + ' ' + sys.executable,
         'install Python 3.12')
    for mod, need in (('yaml', 'core'), ('numpy', 'core'), ('PIL', 'core'), ('scipy', 'core'), ('cv2', 'core'),
                      ('cupy', 'gpu')):
        try:
            __import__(mod)
            item(need, True, f'import {mod}')
        except Exception as e:
            item(need, False, f'import {mod}', str(e)[:70],
                 pip if mod != 'cupy' else 'pip install -e ".[gpu]" (cupy-cuda12x; without it the compositor uses NumPy: ~70x slower)')
    for exe in ('ffmpeg', 'ffprobe'):
        item('core', shutil.which(exe), exe, shutil.which(exe) or 'not on PATH', 'install ffmpeg 6.1+ and put it on PATH')
    from .fhash import cache_root
    seen = set()   # each disk once: the repo (renders), the cache and the AI folder (models)
    for what, where in (('repo', ROOT), ('cache', cache_root()), ('AI folder', _AI)):
        try:
            du, dev = shutil.disk_usage(where), os.stat(where).st_dev
        except OSError:
            continue   # an AI folder that does not exist yet: its own row says so
        if dev in seen:
            continue
        seen.add(dev)
        free = du.free / 2 ** 30
        # renders need a few GB; models + cache want ~150 GB, which is advice (a warn), not a broken renderer
        item('core' if free < 5 else 'ai', free > 40, f'free disk ({what})', f'{free:.0f} GB free at {where}',
             'free space: vf gc --apply, or move VF_GLOBAL_CACHE / VF_AI_ROOT to a bigger disk (~150 GB for models + '
             'cache)')
    smi = shutil.which('nvidia-smi')
    q = ''
    if smi:
        try:
            q = subprocess.run([smi, '--query-gpu=name,memory.total,temperature.gpu', '--format=csv,noheader'],
                               capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception as e:
            q = ''
    item('gpu', bool(q), 'NVIDIA GPU', q or ('nvidia-smi failed' if smi else 'nvidia-smi not on PATH'),
         'install the NVIDIA driver (8 GB+ VRAM card); CPU-only renders work, AI stages do not')
    if not gpu_probe:
        rows.append(dict(tier='gpu', status='warn', what='NVENC encoder', detail='not tested: a GPU job is running',
                         fix='run again when the job ends'))
    else:
        try:
            r = subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=c=black:s=256x256:d=0.2', '-c:v',
                                'hevc_nvenc', '-f', 'null', '-'], capture_output=True, text=True, timeout=60)
            err = ' '.join((r.stderr or '').split())
            item('gpu', r.returncode == 0, 'NVENC encoder', err[:70] + ('...' if len(err) > 70 else ''),
                 'needs an NVIDIA GPU + an ffmpeg built with NVENC; else libx264/libx265 are used (VF_ENCODER)')
        except Exception as e:
            item('gpu', False, 'NVENC encoder', str(e)[:70], 'install an ffmpeg 6.1+ built with NVENC')
    from . import enc
    try:
        from .gen.bridge import GEN_PY
    except Exception:
        from .venvs import python as _vpy
        GEN_PY = _vpy('gen')
    from .checks import TALK_PY
    from .venvs import python as _venv_py
    venv = lambda k: ((f'powershell -ExecutionPolicy Bypass -File setup\\install.ps1 -AiRoot {_AI} '
                       f'(by hand: docs/setup.md step 3)') if os.name == 'nt' else
                      '')   # the OS row above already says why
    item('ai', os.name == 'nt', 'Windows 10/11', f'{sys.platform}', 'the GPU AI venvs and tools are Windows builds: on '
         'Linux/macOS vf lints, renders (CPU) and runs the GUI; CPU voices and fastwan clips need a CPU venv '
         '(Linux; docs/setup.md "CPU only")')
    for k, p_, opt in (('gen', GEN_PY, False),
                       ('tts', _venv_py('tts'), False),
                       ('talk', TALK_PY, False),
                       ('music', _venv_py('music'), True),
                       ('judge', _venv_py('judge'), True)):
        item('ai', p_ and os.path.exists(p_), f'{k} venv', p_, venv(k), optional=opt)
    models = os.environ.get('VF_HF_HOME', os.path.join(_AI, 'models', 'hf'))
    item('ai', os.path.isdir(models), 'model folder', models,
         'set VF_AI_ROOT (or VF_HF_HOME) to your models folder; weights download there on first use')
    for sub in ('flux2-klein-4b', 'ace-step-1.5'):   # both download on first use: not a blocker
        item('ai', os.path.isdir(os.path.join(models, sub)), f'model {sub}', 'downloads on first use',
             'nothing to do: it downloads the first time a step needs it', optional=True)
    from .inktext import FONT_DIRS
    item('ai', any(os.path.exists(os.path.join(d, 'Inkfree.ttf')) for d in FONT_DIRS), 'ink font (Inkfree.ttf)',
         '', 'only for gen.ink text on props: copy Inkfree.ttf into fonts/', optional=True)
    try:
        from .thermal import read, limits
        t, L = read(), limits()
        ok_t = bool(t) or not L['on']
        item('jobs', ok_t, 'temperature sensors', ', '.join(f'{k} {v[0]:.0f} C' for k, v in t.items()) or
             ('none readable: builds and --detach jobs are refused (fail closed)' if L['on'] else
              'none readable; the guard is off (VF_THERMAL=0): builds run, watch the temperatures yourself'),
             ('run LibreHardwareMonitor with its web server on (port 8085), or vf config set VF_THERMAL 0 --force'
              if os.name == 'nt' else 'no CPU sensor in psutil or /sys/class/thermal (and no nvidia-smi): for '
              'CPU-only work, vf config set VF_THERMAL 0 --force'))
    except Exception as e:
        item('jobs', False, 'temperature sensors', str(e)[:70], 'see vf thermal')
    from .status import busy
    running = busy()
    core_ok = all(r['status'] != 'FAIL' for r in rows if r['tier'] == 'core')
    gpu_ok = all(r['status'] == 'ok' for r in rows if r['tier'] == 'gpu')
    ai_ok = all(r['status'] in ('ok', 'opt') for r in rows if r['tier'] == 'ai')
    jobs_ok = all(r['status'] == 'ok' for r in rows if r['tier'] == 'jobs')
    verdict = dict(render=core_ok, gpu_render=core_ok and gpu_ok, ai=core_ok and gpu_ok and ai_ok, jobs=jobs_ok,
                   encoder=enc.name(), jobs_running=len(running))
    return rows, verdict


# ------------------------------------------------------------------ new episode scaffold
TEMPLATE = '''"""{series} {ep}: "{title}". episode.yaml generator (vf/autolayout.py); edit this file, not episode.yaml.
python {ep}_gen.py [--preview]   (or: vf run series/{series}/{ep}/{ep}_gen.py)
"""
import argparse, os, sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))
from vf.autolayout import L, insert, talk_shot, layout, voice_durs  # noqa: E402

# who: keys of series.yaml voices; directions are acting notes for vf/voicedir.py
BEATS = [
    insert('opening',
           "A wide establishing view ..., nobody in frame.",       # keyframe prompt (props/states live here)
           "Slow ambient motion only. No people.",                 # motion prompt (no camera words, no mouths)
           lines=[L('narrator', "First line.", "Inner voice, low and slow.")], mindur=3.0),
    # talk_shot('speaker_cu', 'narrator', 'host', "{{host}}, close-up ..., lips closed.", "Line said on screen.",
    #           "Acting note.", "Close-up ... speaking quietly, his lips moving as he talks.", style=None),
]


def build(durs, preview):
    shots, dialogue, total, starts = layout(BEATS, durs, preview=preview)
    ep = dict(title={title_py}, episode=dict(no={no}, title={title_py}), gen=dict(profile='k6', retries=1),
              audio=dict(), voices={{}}, dialogue=dialogue, shots=shots)
    return ep, total


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--preview', action='store_true')
    a = ap.parse_args()
    ep, total = build(voice_durs(os.path.join(HERE, 'out', 'voices.json')), a.preview)
    out = os.path.join(HERE, 'episode_preview.yaml' if a.preview else 'episode.yaml')
    with open(out, 'w', encoding='utf-8') as f:
        f.write('# GENERATED by {ep}_gen.py. Edit that file.\\n')
        yaml.safe_dump(ep, f, sort_keys=False, allow_unicode=True, width=200)
    print(out, 'shots', len(ep['shots']), 'lines', len(ep['dialogue']), 'total %.1fs' % total)
'''


SERIES_TEMPLATE = """# Series-wide settings: every episode in this folder inherits these (docs/episodes.md).
name: {name}
style: realistic          # vf styles lists the profiles
captions:
  yt: subtitle
  short: shorts
voices: {{}}
# Give each speaker a voice, or their lines stay captions without audio (vf lint warns). Needs the tts venv (vf doctor):
# voices:
#   narrator: default     # the built-in voice; or {{ref: refs/narrator.wav, exaggeration: 0.6}}
"""


def new(series, ep, no, title, log=print, force=False):
    from .ui import UsageError
    for what, v in (('series', series), ('episode', ep)):
        if not re.fullmatch(r'[A-Za-z0-9][\w-]*', v or ''):
            raise UsageError(f'{what} name {v!r}: use letters, digits, - and _ only (one folder name, no / or spaces)')
    d = os.path.join(ROOT, 'series', series, ep)
    p = os.path.join(d, f'{ep}_gen.py')
    if os.path.exists(p):
        raise UsageError(f'{os.path.relpath(p, ROOT)} exists: pick another episode name, or edit that file')
    y = os.path.join(d, 'episode.yaml')
    if os.path.exists(y) and not force and not open(y, encoding='utf-8').readline().startswith('# GENERATED'):
        raise UsageError(f'{os.path.relpath(y, ROOT)} is hand-written: the generator would overwrite it on its first '
                         'run. Pick a new episode folder, or pass --force to scaffold anyway.')
    sy = os.path.join(ROOT, 'series', series, 'series.yaml')
    os.makedirs(d, exist_ok=True)
    if not os.path.exists(sy):
        open(sy, 'w', encoding='utf-8').write(SERIES_TEMPLATE.format(name=series.replace('_', ' ').replace('-', ' ').title()))
        log(f'wrote {sy} (series-wide style, captions, voices)')
    open(p, 'w', encoding='utf-8').write(TEMPLATE.format(series=series, ep=ep, no=no, title_py=repr(title),
                                                         title=title.replace('\\', '/').replace('"', "'")))
    log(f'wrote {p}\nnext: write the beats, then  vf run {os.path.relpath(p, ROOT)} --formats <formats> --allow-encode  (yt, short or yt,short; '
        '--allow-encode loads the text encoders for new prompts, ~20 GB free RAM)')
    return 0
