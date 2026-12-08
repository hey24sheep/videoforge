"""Hardware tiers: one probe of this machine (NVIDIA VRAM, RAM, cores, AMX) -> a tier name and what it implies.

    cpu    no NVIDIA GPU: fastwan clips on the CPU, no judge, no talking shots
    gpu8   any NVIDIA card (the 8 GB laptop everything is measured on): today's defaults, resident set < 8 GB
    gpu12  12+ GB VRAM and 32+ GB RAM
    gpu16  16+ GB VRAM and 32+ GB RAM
    gpu24  24+ GB VRAM and 64+ GB RAM

A bigger tier only raises what the code already supports: the heal/retry budget, `hires` on more shots, the per-process
VRAM cap (`VF_PROC_VRAM_GB`, suggested by `vf setup`) and which already-supported larger models `vf setup --download`
fetches. It names no new model. Users of the tier: `vf doctor` (report), `vf plan` (advice), `vf setup` (downloads,
settings), and act-mode heal (vf/heal.py budget: the tier's budget_s when no `gen.heal.budget_s` or VF_HEAL_BUDGET_S
sets one, so a bigger machine may heal more shots). Nothing else in a build reads it and it is in no cache key: a
plan's suggestion only reaches a key through the job fields it sets (engine, size), once the user copies it into the
episode.

Overrides, first wins: episode `tier:`, series `tier:`, VF_TIER (env or `vf config set VF_TIER`), the probe. `auto`
at any level means "ask the next one". An override can lower the tier, never raise it above the probe: a tier the
machine cannot run would plan engines it cannot run.
"""
import os, re
from dataclasses import asdict, dataclass

ORDER = ('cpu', 'gpu8', 'gpu12', 'gpu16', 'gpu24')
CHOICES = ('auto',) + ORDER
# (nominal VRAM GB, min VRAM GB, min RAM GB). Cards report a little under their size (12 GB -> 11.99), a 32 GB machine
# about 31.3 GB (the 0.9 rule of vf/setup.py capabilities).
NEED = {'gpu12': (12, 11.0, 28.8), 'gpu16': (16, 15.0, 28.8), 'gpu24': (24, 23.0, 57.6)}
BIG_RAM = 28.8   # the Wan2.2 A14B paths (wan22 engine, quality profile) were measured with 32 GB RAM (setup.NEEDS)
GPU_ENGINES = ('k6', 'ltx', 'wan', 'wan22', 'fastwan', 'fast', 'quality')   # engines.ENGINES + the two old profiles
BIG_ENGINES = ('wan22', 'quality')
# `vf setup --download` sets (vf/gen/fetch_models.py). base = the Wan2.2 text encoder / VAE (fastwan shares UMT5),
# fast = FastWan + TI2V-5B Turbo + the tiny decoder, lora + gguf = the Wan2.2 I2V A14B quality profile (Apache-2.0).
FETCH = {'base': 'Wan2.2 text encoder + VAE (shared)', 'fast': 'FastWan / TI2V-5B Turbo + tiny decoder',
         'lora': 'Wan2.2 A14B Lightning LoRAs', 'gguf': 'Wan2.2 I2V A14B GGUF Q4 (quality profile)'}
JUDGE = 'Qwen3-VL-4B'   # vf/gen/judge.py default; the only larger-than-2B judge in the code
TABLE = {
    # engine: what the planner suggests for a motion shot with no engine of its own; hires: which K6 shots get
    # `hires: true` (never / closeups / people / all); budget_s: heal/retry budget (smart-harness decision 4);
    # wan22_static: wan22 for static shots with no people; models: fetch sets downloaded by default
    'cpu': dict(engine='fastwan', hires='never', budget_s=600, wan22_static=False, models=('base', 'fast')),
    'gpu8': dict(engine='k6', hires='closeups', budget_s=900, wan22_static=False, models=('base', 'fast')),
    'gpu12': dict(engine='k6', hires='people', budget_s=1350, wan22_static=False,
                  models=('base', 'fast', 'lora', 'gguf')),
    'gpu16': dict(engine='k6', hires='all', budget_s=1800, wan22_static=True, models=('base', 'fast', 'lora', 'gguf')),
    'gpu24': dict(engine='k6', hires='all', budget_s=2700, wan22_static=True, models=('base', 'fast', 'lora', 'gguf')),
}
HIRES = {'never': 'never', 'closeups': 'cast close-ups', 'people': 'shots with people', 'all': 'every K6 shot'}


@dataclass(frozen=True)
class Tier:
    name: str
    vram_gb: float          # largest NVIDIA card (0 = none)
    ram_gb: float
    cores: int
    amx: bool
    nvidia: bool
    engine: str             # suggested clip engine
    engines: tuple          # engines this machine can run
    slow: tuple             # can run, but measured with more RAM than this machine has: never suggested
    hires: str
    judge: str              # vision judge model, '' = none (CUDA only)
    budget_s: int
    proc_vram_gb: float     # VRAM cap per model process (0 = no GPU)
    wan22_static: bool
    models: tuple           # fetch sets `vf setup --download` takes
    source: str = 'probe'   # probe | VF_TIER | series | episode
    detected: str = ''      # what the probe alone says
    note: str = ''

    def as_dict(self):
        return asdict(self)


def _amx():
    try:
        return 'amx_tile' in open('/proc/cpuinfo').read()
    except OSError:
        return False


def probe(gpus=None, ram_gb=None, cores=None):
    """{vram_gb, ram_gb, cores, amx, nvidia} of this machine (vf/setup.py and k6._nvidia probes). vf setup passes the
    values its own scan already has."""
    from . import setup
    from .k6 import _nvidia
    nv = _nvidia()
    gpus = setup._gpus() if gpus is None and nv else gpus or []
    vram = max((g['vram_gb'] for g in gpus if g['vendor'] == 'NVIDIA' and g.get('vram_gb')), default=0) if nv else 0
    ram = setup._ram()[0] if ram_gb is None else ram_gb
    cores = setup._cpu()[1] if cores is None else cores
    return dict(vram_gb=float(vram or 0), ram_gb=round(float(ram or 0), 1), cores=int(cores or 0), amx=_amx(),
                nvidia=bool(nv))


def detect(p):
    """The tier name the probe alone gives."""
    if not p['nvidia']:
        return 'cpu'
    for name in ('gpu24', 'gpu16', 'gpu12'):
        _, v, r = NEED[name]
        if p['vram_gb'] >= v and p['ram_gb'] >= r:
            return name
    return 'gpu8'


def check(value, where='VF_TIER'):
    """A tier value from a setting or a yaml key, lower-cased; ValueError on anything else."""
    v = str(value).strip().lower()
    if v not in CHOICES:
        raise ValueError(f'{where}: unknown tier {value!r}; choose from {", ".join(CHOICES)}')
    return v


def spec_tier(spec):
    """(value, source) of a `tier:` key in the episode yaml, else in series.yaml, else (None, None)."""
    if not spec:
        return None, None
    ep = {}
    if spec.get('path') and os.path.exists(spec['path']):
        import yaml
        ep = yaml.safe_load(open(spec['path'], encoding='utf-8')) or {}
    for v, src in ((ep.get('tier'), 'episode'), ((spec.get('series') or {}).get('tier'), 'series')):
        if v is not None and check(v, f'{src} tier:') != 'auto':
            return check(v), src
    return None, None


def make(name, p, source='probe', detected=None, note=''):
    """The Tier `name` on the machine p."""
    t = TABLE[name]
    gpu = name != 'cpu'
    engines = GPU_ENGINES if gpu else ('fastwan',)
    slow = tuple(e for e in BIG_ENGINES if gpu and p['ram_gb'] < BIG_RAM)
    cap = 0.0 if not gpu else 7.2 if name == 'gpu8' else round(0.9 * NEED[name][0], 1)   # gpu8: the measured default
    return Tier(name=name, vram_gb=p['vram_gb'], ram_gb=p['ram_gb'], cores=p['cores'], amx=p['amx'],
                nvidia=p['nvidia'], engine=t['engine'], engines=engines, slow=slow, hires=t['hires'],
                judge=JUDGE if gpu else '', budget_s=t['budget_s'], proc_vram_gb=cap,
                wan22_static=t['wan22_static'], models=t['models'], source=source, detected=detected or name,
                note=note)


def tier(spec=None, p=None):
    """This machine's Tier, after the overrides (module doc). p: a probe() dict (tests pass one)."""
    p = p or probe()
    auto = detect(p)
    want, src = spec_tier(spec)
    if want is None:
        env = os.environ.get('VF_TIER')
        if env and check(env) != 'auto':
            want, src = check(env), 'VF_TIER'
    if want is None:
        return make(auto, p)
    if ORDER.index(want) > ORDER.index(auto):
        return make(auto, p, 'probe', auto, f'{src} asks for tier {want}, above this machine ({auto}): using {auto}')
    return make(want, p, src, auto)


def next_up(t):
    """The tier above t, or None."""
    i = ORDER.index(t.name)
    return ORDER[i + 1] if i + 1 < len(ORDER) else None


def needs(name):
    """What a machine needs for tier `name` (one line)."""
    if name == 'cpu':
        return 'any machine'
    if name == 'gpu8':
        return 'an NVIDIA GPU, 8 GB measured'
    n, _, r = NEED[name]
    return f'{n}+ GB VRAM and {round(r / 0.9):g}+ GB RAM'


def lines(t):
    """Human-readable lines: what tier t implies."""
    out = [f"engines: {', '.join(e for e in t.engines if e not in t.slow)}"
           + (f"; {', '.join(t.slow)} slow here (measured with 32 GB RAM)" if t.slow else '')
           + f'; suggested: {t.engine}',
           f'hires (K6 480x864): {HIRES[t.hires]}',
           f"vision judge: {t.judge or 'none (needs CUDA)'}",
           f'heal/retry budget: {t.budget_s} s',
           f"VRAM cap per model process: {f'{t.proc_vram_gb:g} GB' if t.proc_vram_gb else '-'}",
           f"models: {', '.join(t.models)} (vf setup --download)"]
    if t.name == 'cpu':
        out.append('talking shots and lip-sync: no (CUDA only)')
    if t.wan22_static:
        out.append('wan22 suggested for static shots with no people')
    return out


def unlocks(t):
    """What the next tier up adds over t (list of lines), or []."""
    nx = next_up(t)
    if not nx:
        return []
    vram, _, ram = NEED.get(nx, (8, 0, 0))
    u = make(nx, dict(vram_gb=float(vram), ram_gb=max(t.ram_gb, ram), cores=t.cores, amx=t.amx, nvidia=True))
    out = []
    if nx == 'gpu8':
        out.append('K6, LTX, Wan2.2 clips, the vision judge, talking shots and lip-sync')
    if u.hires != t.hires:
        out.append(f'hires on {HIRES[u.hires]}')
    if u.budget_s != t.budget_s:
        out.append(f'heal/retry budget {u.budget_s} s')
    if u.proc_vram_gb != t.proc_vram_gb:
        out.append(f'VRAM cap {u.proc_vram_gb:g} GB per model process')
    extra = [m for m in u.models if m not in t.models]
    if extra:
        out.append('downloads ' + ', '.join(f'{m} ({FETCH[m]})' for m in extra))
    if u.wan22_static and not t.wan22_static:
        out.append('wan22 for static shots with no people')
    return out


def downloads(t, bigger=False):
    """fetch_models sets `vf setup --download` takes on tier t: its own, plus the next tier's extra ones only when the
    user asks for them (bigger=True). Never more than the code already downloads on first use."""
    out = list(t.models)
    if bigger:
        out += [m for m in offer(t) if m not in out]
    return out


def offer(t):
    """The next tier's extra fetch sets (offered by vf setup, never fetched unasked); [] at the top or on the CPU
    (the next tier's models need an NVIDIA GPU to run)."""
    nx = next_up(t)
    if not nx or not t.nvidia:
        return []
    return [m for m in TABLE[nx]['models'] if m not in t.models]
