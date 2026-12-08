"""videoforge settings: every VF_* variable in one table, plus a local settings file.

    vf config                     table: setting, value, where it came from (env / file / default), what it does
    vf config get VF_ENCODER      one value
    vf config set VF_ENCODER cpu  save to vf.config.json (repo root, not committed)
    vf config unset VF_ENCODER    remove from the file
    vf config --json              machine-readable
    vf config export [FILE]       every setting's current value to FILE (default vf.settings.json)
    vf config import FILE         load an exported file (values that differ from the defaults go to vf.config.json)

Order: a real environment variable wins, then vf.config.json, then the default in the code. `apply()` runs in
vf/__init__.py, before any module reads its variable, and every child process inherits the result.
Standard library only: the gen venvs import the vf package too.
"""
import json, math, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILE = os.path.join(ROOT, 'vf.config.json')   # the default; VF_CONFIG_FILE (environment only) overrides it: path()


def path():
    """The settings file: VF_CONFIG_FILE when the environment sets it (tests, a second setup; relative = to the repo
    folder), else vf.config.json in the repo root."""
    v = os.environ.get('VF_CONFIG_FILE')
    return os.path.normpath(os.path.join(ROOT, os.path.expanduser(v))) if v else FILE
_AI = '<AI_ROOT>'
DEFAULT_AI_ROOT = r'C:\videoforge-ai' if os.name == 'nt' else os.path.expanduser('~/videoforge-ai')   # install.ps1

_J = os.path.join   # defaults shown in this machine's path style (Windows: Scripts\python.exe; Linux/macOS: bin/python)
_PY = ('Scripts', 'python.exe') if os.name == 'nt' else ('bin', 'python')

# (name, default as shown, group, what it sets). Defaults mirror the code; the code stays the source of truth.
SETTINGS = [
    ('VF_AI_ROOT', DEFAULT_AI_ROOT, 'paths', 'root of the AI venvs (tools/envs/), tools and models'),
    ('VF_GEN_PYTHON', _J(_AI, 'tools', 'envs', 'gen', *_PY), 'paths', 'interpreter of the gen venv'),
    ('VF_TTS_PYTHON', _J(_AI, 'tools', 'envs', 'tts', *_PY), 'paths', 'interpreter of the tts venv'),
    ('VF_HF_HOME', _J(_AI, 'models', 'hf'), 'paths', 'Hugging Face model cache'),
    ('VF_GLOBAL_CACHE', _J('.', 'cache'), 'paths', 'shared cache of AI clips, voices, stills (relative = to the repo folder)'),
    ('VF_FRAMECHECK_DIR', _J('.', 'cache', 'framecheck'), 'paths', 'learned frame checker: features, labels, model'),
    ('VF_JOBS_DIR', _J('.', 'jobs'), 'paths', 'background job records and logs (tools/jobwatch.py; relative = to the repo folder)'),
    ('VF_STATE_DIR', _J('.', 'cache'), 'paths', 'GPU job slot lock and terminal-command records (vf/procid.py; relative = to the repo folder)'),
    ('VF_CONFIG_FILE', _J('.', 'vf.config.json'), 'paths', 'this settings file (environment only; relative = to the repo folder)'),
    ('VF_FFMPEG', 'a local ffmpeg build', 'paths', 'ffmpeg used by the clip generator'),
    ('VF_RIFE', _J(_AI, 'tools', 'rife'), 'paths', 'frame interpolation binary'),
    ('VF_ESRGAN', _J(_AI, 'tools', 'esrgan'), 'paths', 'anime upscaler binary'),
    ('VF_WATERMARK', '1', 'output', '0 = no corner mark (please keep it: README Watermark)'),
    ('VF_ENCODER', 'auto', 'output', 'auto = NVENC when it works, else CPU; nvenc; cpu'),
    ('VF_GPU', '1', 'output', '0 = NumPy instead of CUDA in the compositor (very slow)'),
    ('VF_HOST_CACHE_GB', '2.5', 'output', 'compositor frame cache in RAM'),
    ('VF_DEV_CACHE_GB', '1.5', 'output', 'compositor frame cache on the GPU'),
    ('VF_NO_CACHE', 'off', 'cache', '1 = ignore the disk caches'),
    ('VF_GC', '1', 'cache', '0 = skip the cache clean-up after a build'),
    ('VF_GC_DAYS', '30', 'cache', 'days a cache file stays after its last use (gc keeps anything used within them)'),
    ('VF_MEMO_LOCK_WAIT', '14400', 'cache', 'seconds a build waits for another process making the same cache entry'),
    ('VF_ALLOW_ENCODE', 'off', 'models', '1 = allow text encoders to load for new prompts (~20 GB free RAM)'),
    ('VF_ENCODE_MIN_RAM', '20', 'models', 'free RAM (GB) a text encoder needs before it loads'),
    ('VF_ENCODE_VRAM_CAP', '6.0', 'models', 'VRAM (GB) a text encoder may use'),
    ('VF_PROC_VRAM_GB', '7.2', 'models', 'VRAM cap (GB) per model process'),
    ('VF_TIER', 'auto', 'models', 'hardware tier vf plan, doctor and setup assume: auto (probe), cpu, gpu8, gpu12, gpu16, '
                                  'gpu24; never above the probe (vf/hw.py)'),
    ('VF_LTX_MODEL', 'ltx2_25_22B_distilled', 'models', 'LTX video model'),
    ('VF_LTX_STEPS', '8', 'models', 'LTX sampling steps'),
    ('VF_THERMAL', '1', 'thermal', '0 = no thermal guard (vf/thermal.py)'),
    ('VF_TEMP_MAX', '80', 'thermal', 'C: jobs pause (process tree suspended) when CPU, GPU or RAM reaches this'),
    ('VF_TEMP_RESUME', '70', 'thermal', 'C: paused jobs resume when every sensor is back at or below this'),
    ('VF_TEMP_SOFT', '72', 'thermal', 'C: from here jobs are duty-cycled (short rests that grow towards VF_TEMP_MAX)'),
    ('VF_TEMP_CRIT', '88', 'thermal', 'C: emergency stop (job killed; cached work survives)'),
    ('VF_TEMP_HOT_MIN', '20', 'thermal', 'minutes over VF_TEMP_MAX while paused before the emergency stop'),
    ('VF_TEMP_FORCE', '0', 'thermal', '1 = thermal limits above the safe defaults are used (vf config set ... --force '
                                      'writes it); else they are capped at the defaults'),
    ('VF_TEMP_AMD', '1', 'thermal', '1 = read the CPU die temperature from the AMD Radeon driver (no admin needed)'),
    ('VF_TEMP_ZONE', 'limit', 'thermal', 'limit = the ACPI zone keeps the same pause/kill limits as CPU and GPU; watch = ignored'),
    ('VF_TEMP_CPU_OFFSET', '8', 'thermal', 'C added to the ACPI zone (it reads below the CPU cores under load)'),
    ('VF_TEMP_BLIND', '3', 'thermal', 'polls with no readable sensor before a job is paused (fail closed)'),
    ('VF_CPU_CORES', '0', 'thermal', 'logical cores a job may use (0 = a quarter of them, at least 2)'),
    ('VF_TEMP_RECOVER', '60', 'thermal', 'seconds at half speed after a thermal pause'),
    ('VF_TEMP_HOLD', '10', 'thermal', 'seconds a reading must stay at/above a limit before the guard acts'),
    ('VF_TEMP_CRIT_HOLD', '3', 'thermal', 'seconds at/above VF_TEMP_CRIT before the emergency stop'),
    ('VF_JOB_PRIORITY', 'below_normal', 'thermal', 'job process priority: below_normal, idle or normal'),
    ('VF_TEMP_POLL', '10', 'thermal', 'seconds between temperature reads while cool'),
    ('VF_TEMP_FAST_POLL', '2', 'thermal', 'seconds between reads once a sensor is within 6 C of VF_TEMP_SOFT'),
    ('VF_TEMP_LHM', 'http://localhost:8085/data.json', 'thermal', 'LibreHardwareMonitor web server: exact CPU core + RAM temps'),
    ('VF_LOGO', 'auto', 'output', 'logo in the vf overview: auto, sixel, kitty, iterm, blocks, halfblocks (old fonts), off'),
    ('VF_ARCHIVE', '1', 'output', '0 = vf cut skips the episode archive (voices, keyframes, refs, lock.json)'),
    ('VF_TALK_PROFILE', '5', 'models', 'InfiniteTalk offload profile: 5 = nothing pinned, 4 = part pinned in RAM (DMA)'),
    ('VF_TALK_PIN', '0.2', 'models', 'share of RAM the talk model may pin (profile 4)'),
    ('VF_TALK_CORES', '2', 'thermal', 'logical cores the talk stage (InfiniteTalk) may use; its CPU streams weights and heats most'),
    ('VF_LTX_CORES', '2', 'thermal', 'logical cores the LTX clip stage may use (its prompt encoding spiked the CPU)'),
    ('VF_LTX_COOL_DECODE', '1', 'thermal', '1 = the LTX stage waits for a cool machine before each video decode'),
    ('VF_TALK_COOL_DECODE', '1', 'thermal', '1 = the talk stage waits for a cool machine before each video decode'),
    ('VF_TALK_PRELOAD', '3000', 'models', 'MB of the talk model kept in VRAM'),
    ('VF_GEN_PERSIST', '1', 'worker', '0 = one-shot model processes instead of the warm worker'),
    ('VF_GEN_PORT', '47219', 'worker', 'port of the warm gen worker'),
    ('VF_GEN_IDLE', '600', 'worker', 'seconds before an idle gen worker exits'),
    ('VF_GEN_PARK_IDLE', '120', 'worker', 'seconds before an idle worker parks its weights in RAM'),
    ('VF_GEN_TIMEOUT', '3600', 'worker', 'seconds per gen child run / worker reply'),
    ('VF_ENGINE_IDLE', '2700', 'worker', 'seconds a video engine runner may print nothing before it counts as hung'),
    ('VF_HEAL', 'report', 'models', 'clip heal decisions (vf/heal.py, out/heal.json): off, report or act; a series '
     '`gen.heal.mode` wins over it'),
    ('VF_HEAL_BUDGET_S', '0', 'models', 'seconds of estimated heal work per build in act mode (0 = the machine tier: '
                                        '900 on an 8 GB card, more on bigger ones, 600 without an NVIDIA GPU); a '
                                        'series gen.heal.budget_s wins over it'),
]
NAMES = {s[0] for s in SETTINGS}

# What `vf config set` accepts. Anything else is refused (exit 2), so a typo cannot turn into a silent bad setting.
_FLAGS = ('0', '1')
KINDS = {n: ('path',) for n, d, g, h in SETTINGS if g == 'paths'}
KINDS.update({n: ('choice',) + _FLAGS for n in (
    'VF_WATERMARK', 'VF_GPU', 'VF_NO_CACHE', 'VF_GC', 'VF_ALLOW_ENCODE', 'VF_THERMAL', 'VF_TEMP_AMD', 'VF_ARCHIVE',
    'VF_LTX_COOL_DECODE', 'VF_TALK_COOL_DECODE', 'VF_GEN_PERSIST')})
KINDS.update({
    'VF_ENCODER': ('choice', 'auto', 'nvenc', 'cpu'),
    'VF_TEMP_ZONE': ('choice', 'limit', 'watch'),
    'VF_LOGO': ('choice', 'auto', 'sixel', 'kitty', 'iterm', 'blocks', 'halfblocks', 'off'),
    'VF_JOB_PRIORITY': ('choice', 'below_normal', 'idle', 'normal'),
    'VF_TALK_PROFILE': ('choice', '4', '5'),
    'VF_HEAL': ('choice', 'off', 'report', 'act'),
    'VF_TIER': ('choice', 'auto', 'cpu', 'gpu8', 'gpu12', 'gpu16', 'gpu24'),   # vf/hw.py CHOICES
    'VF_LTX_MODEL': ('text',), 'VF_TEMP_LHM': ('text',),
    'VF_TALK_PIN': ('num', 0, 1),
})
for _n in ('VF_HOST_CACHE_GB', 'VF_DEV_CACHE_GB', 'VF_ENCODE_MIN_RAM', 'VF_ENCODE_VRAM_CAP', 'VF_PROC_VRAM_GB',
           'VF_TEMP_CPU_OFFSET', 'VF_TEMP_RECOVER', 'VF_TEMP_HOLD', 'VF_TEMP_CRIT_HOLD', 'VF_TEMP_POLL',
           'VF_GEN_IDLE', 'VF_GEN_PARK_IDLE', 'VF_GEN_TIMEOUT', 'VF_TALK_PRELOAD', 'VF_GC_DAYS',
           'VF_MEMO_LOCK_WAIT', 'VF_ENGINE_IDLE', 'VF_HEAL_BUDGET_S'):
    KINDS[_n] = ('num', 0, None)
for _n in ('VF_LTX_STEPS', 'VF_TEMP_BLIND', 'VF_CPU_CORES', 'VF_TALK_CORES', 'VF_LTX_CORES'):
    KINDS[_n] = ('int', 0, None)
KINDS['VF_GEN_PORT'] = ('int', 1024, 65535)
KINDS['VF_TEMP_FAST_POLL'] = ('num', 0.5, None)   # faster than 0.5 s only burns CPU on nvidia-smi / powershell
KINDS['VF_TEMP_BLIND'] = ('int', 1, None)
KINDS['VF_TEMP_FORCE'] = ('choice',) + _FLAGS
# the ranges vf/thermal.py limits() accepts: a value outside them falls back to the default there, so refuse it here
KINDS.update({'VF_TEMP_MAX': ('num', 30, 110), 'VF_TEMP_SOFT': ('num', 25, 110), 'VF_TEMP_RESUME': ('num', 20, 110),
              'VF_TEMP_CRIT': ('num', 30, 120), 'VF_TEMP_CPU_OFFSET': ('num', 0, 40), 'VF_TEMP_RECOVER': ('num', 0, 3600),
              'VF_TEMP_HOLD': ('num', 0, 600), 'VF_TEMP_CRIT_HOLD': ('num', 0, 600),
              'VF_TEMP_FAST_POLL': ('num', 0.5, 600), 'VF_TEMP_BLIND': ('int', 1, 1000)})
KINDS['VF_TEMP_HOT_MIN'] = ('num', 0.5, 240)   # minutes (vf/thermal.py limits), not degrees
KINDS['VF_TEMP_POLL'] = ('num', 2, 600)        # vf/thermal.py reads at most every 2 s
# Safety rule: CPU, GPU and RAM never pass 80 C. Raising a thermal limit above its default, or turning the
# guard off, needs --force.
SAFETY = {'VF_TEMP_MAX', 'VF_TEMP_RESUME', 'VF_TEMP_SOFT', 'VF_TEMP_CRIT', 'VF_TEMP_HOT_MIN',
          # slower reads, longer holds, more blind polls also loosen the guard: capped at their defaults the same way
          # (vf/thermal.py limits()); a lower (tighter) value is always allowed
          'VF_TEMP_HOLD', 'VF_TEMP_CRIT_HOLD', 'VF_TEMP_POLL', 'VF_TEMP_FAST_POLL', 'VF_TEMP_BLIND'}
UNITS = {'VF_TEMP_HOT_MIN': 'min', 'VF_TEMP_HOLD': 's', 'VF_TEMP_CRIT_HOLD': 's', 'VF_TEMP_POLL': 's',
         'VF_TEMP_FAST_POLL': 's', 'VF_TEMP_BLIND': 'polls'}
ORDER = ('VF_TEMP_RESUME', 'VF_TEMP_SOFT', 'VF_TEMP_MAX', 'VF_TEMP_CRIT')   # each strictly below the next


def _unit(name):
    return UNITS.get(name, 'C')


def _looser(name, value):
    """Does `name = value` loosen the thermal guard past its safe default (needs --force, and VF_TEMP_FORCE=1)?"""
    if name == 'VF_TEMP_ZONE':
        return value == 'watch'   # the ACPI zone no longer pauses or kills (default: limit)
    if name == 'VF_JOB_PRIORITY':
        return value == 'normal'  # jobs compete with the desktop at full priority: more heat
    if name in ('VF_LTX_COOL_DECODE', 'VF_TALK_COOL_DECODE'):
        return value == '0'       # decode bursts without the cool-down wait (one hit 90 C: vf/gen/ltx_batch.py)
    try:
        if name == 'VF_TEMP_CPU_OFFSET':   # a smaller offset makes the ACPI-based CPU estimate read cooler
            return float(value) < 8
        if name == 'VF_TEMP_RECOVER':      # a shorter half-speed spell after a pause: back to full heat sooner
            return float(value) < 60
        if name in ('VF_CPU_CORES', 'VF_TALK_CORES', 'VF_LTX_CORES'):   # more cores than the default quarter: more heat
            return int(float(value)) > max(2, (os.cpu_count() or 4) // 4)
    except ValueError:
        return False
    if name not in SAFETY:
        return False
    try:
        return float(value) > float({s[0]: s[1] for s in SETTINGS}[name])
    except ValueError:
        return False


def _drop_stale_force(d):
    """Remove VF_TEMP_FORCE from the settings dict `d` when no value left in it loosens the guard: the flag stayed 1
    after the loosened setting was unset, so a later env value above a limit was honoured (2026-12-07 review).
    True when it was removed."""
    if d.get('VF_TEMP_FORCE') != '1':
        return False
    if any(_looser(k, v) for k, v in d.items() if k != 'VF_TEMP_FORCE'):
        return False
    d.pop('VF_TEMP_FORCE')
    return True


def _order(name, value, pending=None):
    """Reason when `name = value` breaks resume < soft < max < crit with the other current values, else None.
    pending: values about to be saved with it (vf config import checks the imported set, not the old file)."""
    if name not in ORDER:
        return None
    cur = {n: v for n, v, *_ in rows() if n in ORDER}
    cur.update({n: str(v) for n, v in (pending or {}).items() if n in ORDER})
    cur[name] = value
    try:
        vals = [float(cur[n]) for n in ORDER]
    except ValueError:
        return None   # another value is unreadable: vf/thermal.py falls back to its default for it
    for (a, x), (b, y) in zip(zip(ORDER, vals), list(zip(ORDER, vals))[1:]):
        if not x < y:
            return (f'{name} {value} breaks the order {" < ".join(n[8:].lower() for n in ORDER)}: {a} is {x:g}, '
                    f'{b} is {y:g}; change {b if name == a else a} first')
    return None


def validate(name, value, force=False, pending=None):
    """None when `vf config set name value` may be saved, else the reason (one line)."""
    if name not in NAMES:
        import difflib
        near = difflib.get_close_matches(name, NAMES, 3, 0.6)
        return f'{name} is not a setting' + (f'; did you mean {" / ".join(near)}?' if near else '; see vf config')
    if name == 'VF_CONFIG_FILE':
        return 'VF_CONFIG_FILE names the settings file itself: set it in the environment, not in the file'
    k = KINDS.get(name, ('text',))
    if k[0] == 'choice' and value not in k[1:]:
        return f'{name} takes {" | ".join(k[1:])}, not {value!r}'
    if k[0] in ('num', 'int'):
        try:
            x = float(value) if k[0] == 'num' else int(value)
        except ValueError:
            return f'{name} takes {"a number" if k[0] == "num" else "a whole number"}, not {value!r}'
        if not math.isfinite(x):   # NaN passed every range check and disabled the thermal guard's comparisons
            return f'{name} takes a finite number, not {value!r}'
        if (k[1] is not None and x < k[1]) or (k[2] is not None and x > k[2]):
            rng = f'between {k[1]} and {k[2]}' if k[1] is not None and k[2] is not None else \
                f'at least {k[1]}' if k[1] is not None else f'at most {k[2]}'
            return f'{name} must be {rng}, not {value}'
    if k[0] == 'path' and name in ('VF_JOBS_DIR', 'VF_STATE_DIR', 'VF_GLOBAL_CACHE', 'VF_FRAMECHECK_DIR'):
        p = value.replace('\\', '/') if os.sep == '/' and not os.path.isabs(value) else value
        p = os.path.normpath(os.path.join(ROOT, os.path.expanduser(p)))   # relative = to the repo, as the code reads it
        if os.path.exists(p) and not os.path.isdir(p):
            return f'{name} {value} resolves to {p}, which is a file, not a folder'
    why = _order(name, value, pending)
    if why:
        return why
    if not force:
        default = {s[0]: s[1] for s in SETTINGS}[name]
        if name == 'VF_TEMP_ZONE' and _looser(name, value):
            return ('VF_TEMP_ZONE watch stops the ACPI zone from pausing or stopping jobs (safety limit: never past '
                    '80 C); add --force if you really mean it')
        if _looser(name, value):
            if name in SAFETY:
                return (f'{name} {value} is above the safe default {default} {_unit(name)} (safety limit: never past '
                        '80 C); add --force if you really mean it')
            return (f'{name} {value} lets jobs run hotter than the default ({default}; safety limit: never past 80 C); '
                    'add --force if you really mean it')
        if name == 'VF_TEMP_FORCE' and value == '1':
            return 'VF_TEMP_FORCE 1 lets thermal limits go above the safe defaults; add --force if you mean it'
        if name == 'VF_NO_CACHE' and value not in ('0', 'off', ''):
            return ('VF_NO_CACHE saved to the file would remake every AI clip, keyframe and voice on every build '
                    '(hours of GPU); set it in the shell for one run instead, or add --force')
        if name == 'VF_THERMAL' and value == '0':
            return 'VF_THERMAL 0 turns the thermal guard off (safety limit: never past 80 C); add --force if you mean it'
    return None


_WARNED = set()


def _broken():
    """Why the settings file cannot be read as settings (None when it is fine or missing)."""
    try:
        with open(path(), encoding='utf-8') as f:
            d = json.load(f)
    except OSError:
        return None
    except ValueError as e:
        return f'not valid JSON ({e})'
    return None if isinstance(d, dict) else 'not a JSON object of VF_* names to values'


def load_file():
    try:
        with open(path(), encoding='utf-8') as f:
            d = json.load(f)
        if isinstance(d, dict):
            return {str(k): str(v) for k, v in d.items()}
    except OSError:
        return {}
    except ValueError:
        pass
    if path() not in _WARNED:   # once per process: every setting in it is ignored, so say so
        _WARNED.add(path())
        import sys
        print(f'WARN {path()}: {_broken()}; its settings are ignored until it is fixed', file=sys.stderr)
    return {}


def _save(d):
    dst = path()
    why = _broken()
    if why:   # writing now would drop every setting the broken file holds
        from . import ui
        raise ui.UsageError(f'{dst} is {why}: fix or remove it first (nothing was written)')
    if not os.path.isdir(os.path.dirname(os.path.abspath(dst))):
        from . import ui
        raise ui.UsageError(f'the folder of {dst} does not exist (VF_CONFIG_FILE): create it first (nothing was written)')
    tmp = dst + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(dict(sorted(d.items())), f, indent=1)
    os.replace(tmp, dst)


_FROM_ENV = set()   # VF_* names the environment set before apply() read the file
_APPLIED = [False]


def apply():
    """Fill os.environ from vf.config.json; a variable already set in the environment wins."""
    _FROM_ENV.update(k for k in os.environ if k.startswith('VF_'))
    _APPLIED[0] = True
    for k, v in load_file().items():
        os.environ.setdefault(k, v)
    # one AI-root default for every module and child process (they read VF_AI_ROOT from the environment); an AI
    # folder elsewhere is set once with `vf config set VF_AI_ROOT <folder>` (vf setup finds and suggests it)
    if not os.environ.get('VF_AI_ROOT'):
        os.environ['VF_AI_ROOT'] = DEFAULT_AI_ROOT


def rows():
    """[(name, value, source, default, group, help)] for every known setting, plus unknown VF_* in env or file."""
    f = load_file()
    env = _FROM_ENV if _APPLIED[0] else {k for k in os.environ if k.startswith('VF_')}

    def where(name):
        if name in env:
            return os.environ.get(name, ''), 'env'
        if name in f:
            return f[name], 'file'
        return None, 'default'
    out = []
    for name, default, group, what in SETTINGS:
        val, src = where(name)
        out.append((name, default if val is None else val, src, default, group, what))
    for name in sorted((set(f) | set(env)) - NAMES):
        val, src = where(name)
        out.append((name, val or '', src, '', 'other', '(not in the table: see the code)'))
    return out


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog='vf config', description=__doc__.split('\n\n')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog='examples:\n' + __doc__.split('\n\n')[1])
    ap.add_argument('action', nargs='?', default='show', choices=['show', 'get', 'set', 'unset', 'path', 'export', 'import'],
                    metavar='ACTION', help='show (default), get, set, unset, path, export or import')
    ap.add_argument('name', nargs='?', help='setting name; the VF_ prefix and case are optional (encoder = VF_ENCODER)')
    ap.add_argument('value', nargs='?', help='set: the new value (checked: choices, numbers, safety limits)')
    ap.add_argument('--json', action='store_true', help='print the table as JSON')
    ap.add_argument('--group', default=None, help='only this group: ' + ', '.join(sorted({s[2] for s in SETTINGS})))
    ap.add_argument('--force', action='store_true', help='set: save a value above a safety default anyway')
    a = ap.parse_args(argv)
    from . import ui
    if a.action == 'path':
        print(path())
        return 0
    if a.action == 'export':   # every setting with its current value (env > file > default): a machine's whole setup
        dst = a.name or 'vf.settings.json'
        try:
            with open(dst, 'w', encoding='utf-8') as f:
                json.dump({n: v for n, v, s, d, g, h in rows() if n in NAMES and n != 'VF_CONFIG_FILE'}, f, indent=1,
                          sort_keys=True)   # settings only: VF_CWD, VF_DEBUG and job variables are no settings
        except OSError as e:
            raise ui.UsageError(f'cannot write {os.path.abspath(dst)}: {e.strerror} (does its folder exist?)')
        ui.ok(f'{len(rows())} settings exported to {os.path.abspath(dst)}')
        return 0
    if a.action == 'import':   # values that differ from the code default go into vf.config.json
        if not a.name:
            ap.error('import needs a file, e.g. vf config import vf.settings.json')
        try:
            src = json.load(open(a.name, encoding='utf-8'))
        except FileNotFoundError:
            raise ui.UsageError(f'no such settings file: {os.path.abspath(a.name)} '
                                '(vf config export FILE writes one; check the name)')
        except (OSError, ValueError) as e:
            raise ui.UsageError(f'cannot read {a.name} as a settings file: {e}')
        if not isinstance(src, dict):
            raise ui.UsageError(f'{a.name} is not a settings file (a JSON object of VF_* names to values)')
        defaults = {s[0]: s[1] for s in SETTINGS}
        d = load_file()
        n = skipped = 0
        for k, v in src.items():
            if str(v) != str(defaults.get(k)):
                why = validate(k, str(v), a.force, pending=src)
                if why:
                    ui.warn(f'skipped: {why}')
                    skipped += 1
                    continue
                d[k] = str(v)
                n += 1
            elif k in d:   # the imported setup uses the default: an older saved value must not survive it
                del d[k]
                n += 1
        if 'VF_TEMP_FORCE' not in src:
            _drop_stale_force(d)   # as set / unset: no flag left behind once nothing in the file loosens the guard
        _save(d)
        ui.ok(f'{n} setting(s) imported into {os.path.basename(path())} (the rest match the defaults)')
        return 2 if skipped else 0   # as vf config set: a refused value is a usage problem (the lines above say why)
    if a.action in ('get', 'set', 'unset'):
        if not a.name:
            ap.error(f'{a.action} needs a setting name, e.g. VF_ENCODER')
        name = a.name.upper()
        if not name.startswith('VF_'):
            name = 'VF_' + name
        if a.action == 'get':
            r = [x for x in rows() if x[0] == name]
            if not r:
                ui.fail(validate(name, '') or f'{name}: not set')
                return 2
            print(r[0][1])
            return 0
        d = load_file()
        if a.action == 'set':
            if a.value is None:
                ap.error('set needs a value')
            why = validate(name, a.value, a.force)
            if why:
                ui.fail(why)
                return 2
            d[name] = a.value
            forced = _looser(name, a.value)
            if forced:   # vf/thermal.py caps every thermal limit at its default unless this says it was meant
                d['VF_TEMP_FORCE'] = '1'
            elif name != 'VF_TEMP_FORCE':
                _drop_stale_force(d)
            _save(d)
            ui.ok(f'{name} = {a.value}  (saved to {os.path.basename(path())})')
            if forced:
                ui.warn('VF_TEMP_FORCE = 1 saved too: thermal limits above the safe defaults now apply')
            if name in _FROM_ENV and os.environ.get(name) != a.value:
                ui.warn(f'the environment sets {name}={os.environ[name]}, which wins over the file')
        else:
            if d.pop(name, None) is None:
                ui.fail(f'{name} was not in {os.path.basename(path())}')
                return 2
            if name != 'VF_TEMP_FORCE' and _drop_stale_force(d):
                ui.info('VF_TEMP_FORCE removed too: no loosened thermal setting is left in the file, so the safe '
                        'defaults cap every thermal limit again')
            _save(d)
            ui.ok(f'{name} removed: back to the default')
        return 0
    groups = sorted({s[2] for s in SETTINGS})
    if a.group and a.group not in groups:
        ui.fail(f'no group {a.group!r}; groups: ' + ', '.join(groups))
        return 2
    r = sorted((x for x in rows() if not a.group or x[4] == a.group), key=lambda x: groups.index(x[4]) if x[4] in groups else len(groups))
    if a.json:
        print(json.dumps([dict(name=n, value=v, source=s, default=d, group=g, help=h) for n, v, s, d, g, h in r],
                         indent=1))
        return 0
    ui.config_table(r, path())
    return 0
