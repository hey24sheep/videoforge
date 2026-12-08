"""vf plan: per-shot engine, size, device and seconds for this machine, written to <episode>/plan.yaml, plus an ETA
from the cache state (docs/design/smart-harness.md section 5).

Advice only: no build reads plan.yaml yet. A key the episode, series or style sets (`engine`, `profile`, `hires`,
`k6_size`, `still`) always wins over a suggestion, a shot whose clip is already cached keeps what made it,
and a plan never names an engine this machine cannot run (vf/hw.py tier). The cache probe only reads: clip keys
(k6._clip_key) and finish keys (k6._fin_key) of the take the last build kept; nothing is generated.
"""
import json, os, re, time

from . import hw
from .spec import _merge, resolve

# ETA table (seconds; smart-harness.md section 5). Measured on the 8 GB laptop; other machines are estimates.
ETA = dict(k6=78, k6_hires=258, ltx=47, wan22=300, wan=50, fast=50, quality=450, load=86, talk=480, keyframe=12,
           finish_gpu=30, finish_cpu=2, render_gpu=41 / 60, render_cpu_preview=10.5, render_cpu=223, p_fail=0.3,
           fastwan_vae_bf16=390)
K6_PATH = ('k6', 'ltx', 'wan', 'wan22', 'fastwan')   # engines on the K6 path (vf/engines.py): keys probed
_CLOSE = r'\b(close-up|close up|closeup|extreme close|portrait)\b'
_STILL = r'\b(nothing moves|no motion|motionless|static|completely still|frozen|perfectly still)\b'
_USER = ('engine', 'profile', 'hires', 'k6_size', 'still')   # keys a suggestion never overrides


def _render_speedup():
    """CPU render speed-up from VF_RENDER_JOBS (shots at once), measured: 4 jobs = 2.9x one job (docs/benchmarks.md);
    one job (the default) = 1. The CPU preview figure is one job on the demo (10.5 s per video second, 2026-12-08)."""
    try:
        n = max(1, min(4, int(os.environ.get('VF_RENDER_JOBS') or 1)))
    except ValueError:
        n = 1
    return 1 + (n - 1) * (2.9 - 1) / 3


def fastwan_s(frames, threads):
    """FastWan per-clip seconds: 3 steps x 46.6 s x (L/13)^1.82 + 5 s decode + 14 s load, at 4 threads."""
    L = (int(frames) - 1) // 4 + 1
    s = 3 * 46.6 * (L / 13) ** 1.82 + 5 + 14
    if os.environ.get('VF_FASTWAN_VAE', 'tiny') == 'bf16':
        s += ETA['fastwan_vae_bf16']
    return s * 4 / max(1, threads)


def _threads(t):
    for v in (os.environ.get('VF_FASTWAN_THREADS'), os.environ.get('VF_CPU_CORES')):
        if v and v.strip() not in ('', '0'):
            return int(float(v))
    return max(2, t.cores // 4)


def _people(spec, g):
    from .stages import _HINT_WORDS
    text = ' '.join(str(g.get(k, '')) for k in ('keyframe', 'motion')).lower()
    return bool(re.search(_HINT_WORDS['people'], text))


def _kept(spec):
    """{shot: image} from out/keyframes.json and {shot: take} from out/clip_qc.json of the last build (read only)."""
    out = os.path.join(spec['root'], 'out')
    kf, takes = {}, {}
    try:
        kf = {r['shot']: r.get('image') for r in json.load(open(os.path.join(out, 'keyframes.json'), encoding='utf-8'))}
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:
        takes = json.load(open(os.path.join(out, 'clip_qc.json'), encoding='utf-8')) or {}
    except (OSError, ValueError):
        pass
    return kf, takes


def _image(spec, s, by_id, kf):
    """The shot's start image if it exists on disk, else None (a missing `image:` is noted by the caller)."""
    g = s['gen']
    src = by_id.get(g.get('image_from')) if g.get('image_from') else s
    for o in (s, src):
        if o and o['gen'].get('image'):
            p = resolve(spec, o['gen']['image'])
            return p if os.path.exists(p) else None
    p = kf.get(src['id']) if src else None
    return p if p and os.path.exists(p) else None


def _cached(spec, s, g, img, formats, take):
    """(clip cached?, finish cached?) for gen block g on the K6 path; None = cannot tell."""
    from . import k6, stages
    from .fhash import cache_dir
    if g.get('ink'):   # the job animates an inked keyframe that only a build writes: cannot tell
        return None, None
    sh = dict(s, gen=dict(g, _image=img))
    if g.get('last_image') and g['last_image'] != 'same':
        sh['gen']['_last'] = resolve(spec, g['last_image'])
    job = stages._video_jobs(spec, [sh], formats)[0]
    clip = os.path.exists(k6._clip_out(job, cache_dir('k6')))
    if not clip:
        return False, False
    src = (take or {}).get('clip')
    if g.get('lipsync') or not src or not os.path.exists(src):
        return True, None
    from .interp import target_fps
    speed = float((take or {}).get('speed') or g.get('speed', 1.0))   # the build may have lowered it
    ft = round(target_fps(spec.get('fps', 60), speed), 4)
    o = stages._k6_finish_opts(spec, sh, formats)
    hg = ((take or {}).get('heal_applied') or {}).get('grade')
    if isinstance(hg, dict) and not o['grade'] and g.get('grade') is not False:   # act-mode R3 (or a pin's replay)
        from .heal import STRENGTH
        o['grade'] = dict(ref=img, strength=float(hg.get('strength', STRENGTH)))
    key =k6._fin_key(src, int((take or {}).get('fps') or 24), ft, o['portrait'], None, o['expo'], o['grade'])
    return True, os.path.exists(os.path.join(cache_dir('k6fin'), key + '.mp4'))


def _engine_of(spec, g):
    """The engine (or old profile) a build would use for gen block g."""
    from .stages import profile_of
    prof = profile_of(spec, g)
    return (g.get('engine') or 'k6') if prof == 'k6' else prof


def _clip_eta(t, engine, hires, frames):
    if engine == 'fastwan':
        return fastwan_s(frames, _threads(t))
    if engine == 'k6':
        return ETA['k6_hires' if hires else 'k6']
    return ETA.get(engine, ETA['k6'])


def shot_plan(spec, s, t, formats, by_id, kf, takes, notes):
    """One shot's plan row and its ETA parts {keyframe, clip, finish} (seconds)."""
    from .stages import _clip_frames
    sid = s['id']
    user = _merge(spec.get('gen'), s['gen'])            # episode/series/style defaults + the shot: all user keys
    set_ = {k for k in _USER if k in user} | ({'engine'} if (spec.get('models') or {}).get('video_profile') else set())
    note = lambda lvl, msg: notes.append(dict(level=lvl, shot=sid, msg=msg))
    eta = dict(keyframe=0.0, clip=0.0, finish=0.0)
    img = _image(spec, s, by_id, kf)
    if user.get('image') and not img:
        note('error', f"gen.image not found: {user['image']}")
    if not img:
        if t.nvidia:
            eta['keyframe'] = ETA['keyframe'] * (1 if 'keyframe_seed' in user else int(user.get('keyframe_candidates', 3)))
        elif user.get('keyframe') or user.get('image_from'):
            note('error', 'keyframes need an NVIDIA GPU: give the shot its own still (gen: {image: ...})')
    if user.get('talk'):
        row = dict(engine='talk' if t.nvidia else None, hires=None, still=False, seconds=round(s['dur'], 2),
                   device='cuda' if t.nvidia else None, cached=dict(clip=None, finish=None), user=['talk'])
        if t.nvidia:
            eta['clip'] = ETA['talk']
        else:
            note('error', 'talking shots (InfiniteTalk) need an NVIDIA GPU; this machine has none')
        return row, eta
    if user.get('still'):
        return dict(engine=None, hires=None, still=True, seconds=None, device=None,
                    cached=dict(clip=None, finish=None), user=['still']), eta
    cur = _engine_of(spec, user)
    # 1. what the build would make today: a cached clip keeps it (nothing changes for a cached shot)
    clip = fin = None
    if img and cur in K6_PATH:
        clip, fin = _cached(spec, s, user, img, formats, takes.get(sid))
    g = dict(user)
    if not clip:   # 2. suggestions, only for keys nobody set
        if 'engine' not in set_ and 'profile' not in set_:
            eng = t.engine
            if t.nvidia and user.get('last_image') == 'same' and 'wan22' not in t.slow:
                eng = 'wan22'   # the engine that pins the end frame
            elif t.wan22_static and 'wan22' not in t.slow and not _people(spec, user) and (
                    not user.get('motion') or re.search(_STILL, str(user.get('motion')).lower())):
                eng = 'wan22'
            g['engine'] = eng
            g.pop('profile', None)
        if not t.nvidia and 'still' not in set_ and re.search(_STILL, str(user.get('motion', '')).lower()):
            g['still'] = True
            note('info', 'the motion prompt asks for nothing to move: `still: true` costs no clip (camera move only)')
            return dict(engine=None, hires=None, still=True, seconds=None, device=None,
                        cached=dict(clip=None, finish=None), user=sorted(set_)), eta
        if 'hires' not in set_ and 'k6_size' not in set_:
            people = _people(spec, user)
            close = bool(re.search(_CLOSE, str(user.get('keyframe', '')).lower()))
            g['hires'] = {'never': False, 'closeups': people and close, 'people': people, 'all': True}[t.hires]
    eng = _engine_of(spec, g)
    from . import engines as _eng
    if g.get('engine') and _eng.ENGINES.get(g['engine']) is None and eng not in t.engines:
        note('error', f"unknown engine {g['engine']!r}: choose from {', '.join(sorted(_eng.ENGINES))}")
        eng = None
    elif eng not in t.engines:
        note('error', f"engine {eng} needs an NVIDIA GPU; this machine ({t.name}) runs "
                      f"{', '.join(t.engines)}: set `engine: fastwan` or build on a GPU machine")
        eng = None
    elif eng in t.slow:
        note('warn', f'engine {eng} was measured with 32 GB RAM; this machine has {t.ram_gb:g} GB: slow')
    hires = bool(g.get('hires')) if eng == 'k6' else None
    if hires and 'hires' not in set_:
        note('info', f'hires: true suggested (tier {t.name}: {hw.HIRES[t.hires]})')
    if eng == 'wan22' and 'engine' not in set_:
        note('info', 'engine wan22 suggested ' + ('(end frame pinned)' if user.get('last_image') == 'same'
                                                  else '(static shot, no people)'))
    if eng and eng != cur and 'engine' not in set_ and not clip:
        note('info', f'engine {eng} suggested (a build without it uses {cur})')
    frames = _clip_frames(dict(s, gen=g), 24)   # dur x speed (or `seconds`) + the QC tail, capped at 5 s
    secs = round(frames / 24, 2)
    if eng and img and eng in K6_PATH and (eng != cur or g.get('hires') != user.get('hires')) and not clip:
        clip, fin = _cached(spec, s, g, img, formats, takes.get(sid))
    if eng and not clip:
        rr = int(user.get('retries', (spec.get('gen') or {}).get('retries', 2)))
        from .tune import fail_rate   # learned from the series' takes (vf tune `reroll:`), else the default
        pf = fail_rate(spec.get('series_dir'), eng)
        eta['clip'] = _clip_eta(t, eng, hires, frames) * (1 + (ETA['p_fail'] if pf is None else pf) * rr)
    if eng in K6_PATH and not fin:
        eta['finish'] = ETA['finish_gpu' if t.nvidia else 'finish_cpu']
    device = None if not eng else (os.environ.get('VF_FASTWAN_DEVICE', 'cpu') if eng == 'fastwan' else 'cuda')
    return dict(engine=eng, hires=hires, still=False, seconds=secs, device=device,
                cached=dict(clip=clip, finish=fin), user=sorted(set_)), eta


def plan(spec, formats, t=None, preview=False):
    """The plan dict (what plan.yaml holds). t: the hw.Tier (default: this machine's, after overrides)."""
    t = t or hw.tier(spec)
    shots = [s for s in spec['shots'] if s.get('gen')]
    by_id = {s['id']: s for s in shots}
    kf, takes = _kept(spec)
    notes, rows = [], {}
    tot = dict(keyframe=0.0, clip=0.0, finish=0.0)
    loads = set()
    for s in shots:
        row, eta = shot_plan(spec, s, t, formats, by_id, kf, takes, notes)
        row['eta_s'] = round(sum(eta.values()))
        rows[s['id']] = row
        for k, v in eta.items():
            tot[k] += v
        if eta['clip'] and row['engine'] in ('ltx', 'wan22'):
            loads.add(row['engine'])   # one model load per engine batch
    tot['clip'] += ETA['load'] * len(loads)
    dur = spec.get('duration', 0.0) * len(formats)
    tot['render'] = dur * (ETA['render_gpu'] if t.nvidia else
                           ETA['render_cpu_preview' if preview else 'render_cpu'] / _render_speedup())
    tot = {k: round(v) for k, v in tot.items()}
    tot['total'] = sum(tot.values())
    return dict(made_by='vf plan', made_at=time.strftime('%Y-%m-%d %H:%M:%S'), formats=list(formats),
                preview=bool(preview),
                machine=dict(tier=t.name, source=t.source, detected=t.detected, nvidia=t.nvidia, vram_gb=t.vram_gb,
                             ram_gb=t.ram_gb, cores=t.cores, amx=t.amx, budget_s=t.budget_s, judge=t.judge or None),
                eta_s=tot, shots=rows, notes=notes)


def write(spec, p):
    import yaml
    path = os.path.join(spec['root'], 'plan.yaml')
    with open(path + '.tmp', 'w', encoding='utf-8') as f:
        f.write('# vf plan: advice for this machine; builds do not read this file yet. Explicit episode keys win.\n')
        yaml.safe_dump(p, f, sort_keys=False, allow_unicode=True, width=200)
    os.replace(path + '.tmp', path)
    return path


def _mmss(s):
    return f'{int(s) // 60}:{int(s) % 60:02d}' if s < 3600 else f'{int(s) // 3600}h{int(s) % 3600 // 60:02d}m'


def run(episode, formats, preview=False, as_json=False, log=print):
    """vf plan: write plan.yaml, print the ETA and notes. Exit code 1 when a note is an error."""
    from . import spec as S
    from . import ui
    try:
        sp = S.load(episode)
        t = hw.tier(sp)
    except ValueError as e:
        raise ui.UsageError(str(e))
    p = plan(sp, formats, t, preview)
    path = write(sp, p)
    errs = [n for n in p['notes'] if n['level'] == 'error']
    if as_json:
        print(json.dumps(dict(p, path=path), indent=1))
        return 1 if errs else 0
    log(f"tier {t.name} ({t.source}){': ' + t.note if t.note else ''}; budget {t.budget_s} s")
    rows = [(sid, r['engine'] or ('still' if r['still'] else '-'), '' if r['hires'] is None else
             ('yes' if r['hires'] else 'no'), '' if r['seconds'] is None else f"{r['seconds']:g}", r['device'] or '-',
             {True: 'yes', False: 'no', None: '?'}[r['cached']['clip']], _mmss(r['eta_s']))
            for sid, r in p['shots'].items()]
    if rows:
        ui.table(['shot', 'engine', 'hires', 'seconds', 'device', 'cached', 'eta'], rows, title='plan')
    for n in p['notes']:
        {'error': ui.fail, 'warn': ui.warn}.get(n['level'], ui.info)(f"{n['shot']}: {n['msg']}")
    e = p['eta_s']
    log(f"eta {_mmss(e['total'])}: keyframes {_mmss(e['keyframe'])}, clips {_mmss(e['clip'])}, finishing "
        f"{_mmss(e['finish'])}, render {_mmss(e['render'])} ({', '.join(formats)}{', preview' if preview else ''}; "
        "estimates from the ETA table, render not cache-probed)")
    log(f'wrote {path} (advice: builds do not read it yet)')
    return 1 if errs else 0
