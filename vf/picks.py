"""Hand-made picks for an episode: which voice take a line uses, which seed a keyframe is drawn with.

Stored next to episode.yaml in picks.yaml (a generated episode.yaml is rewritten by its _gen.py; this file is not):

  takes:                     # voicedir line key -> take file (out/voices.json lists both)
    3f9c0a...: 3f9c0a..._04.wav
  keyframes:                 # shot id -> re-roll count: new stills, same best-of-N / cast gate (gen.keyframe_reroll)
    s03: 2
  clips:                     # shot id -> the clip take the build uses (out/clip_qc.json `candidates`); no QC re-rolls
    s03: {seed: 2001, engine: k6, window: [4, 124], fp: 9c1e0a2b77d4}   # all but seed optional; window: clip frames
  reject:                    # shot id -> takes you rejected: never kept while another take exists; vf tune learns
    s03: [{seed: 1001, why: smear, fp: 9c1e0a2b77d4}]
  released:                  # shot id -> vf cut's pins of released takes, newest first (each keyed by its clip job)
    s03: [{seed: 2001, job: 7d01..., engine: k6, window: [4, 124], src: k6/..., raw: k6/..., auto: true}]
  heal:                      # shot id -> heal override (edit by hand; vf pick does not write it): off, or
    # {mode: report|act, deny: [lock, deflicker, R3, ...]}
    s05: off

A pinned clip take gets no re-roll and no new heal decision. An explicit shot engine wins: a pin made on another
engine than the shot now uses is ignored (logged). `fp` is the shot's clip-input fingerprint when the pick was made
(stages._clip_fp: keyframe image content, motion prompt, engine): when one of them changed since, the pin or
rejection is stale and the build ignores it (logged). A pick without `fp` (hand-written, or made before fingerprints)
matches on shot id + seed only. `vf pick clip` of the take the build kept also keeps its window and heal. `vf cut` pins every released take (pin_takes) under `released:` with `auto: true` (vf tune does not
count those) and `job`, the clip job's cache key: the build applies one only while the shot makes that same job (an
edited shot or another format matches none). For a take act-mode heal changed it keeps `heal: {repair: [lock, ...],
k0, grade: {ref: keyframe, strength}}`: the build replays exactly that repair and grade on the pinned take.

An unknown or stale pick is ignored (the line's text changed -> new key; the take list changed -> no such file; the
clip's inputs changed -> another fp). A section that is not a mapping (a list, a scalar) is ignored with a warning.
`vf pick` sets and clears them; the GUI uses it. `vf tune <series>` learns from the clip pins and rejections.
"""
import argparse, os, re

import yaml

NAME = 'picks.yaml'


def path(root):
    return os.path.join(root, NAME)


def load(root, write=False):
    """picks.yaml as a dict. A file that is not valid YAML is skipped with a warning (a hand edit never stops a
    build, lint or check); `write`: the caller saves it back, so it refuses instead of overwriting the user's edits."""
    p = path(root)
    if not os.path.isfile(p):
        return {}
    try:
        d = yaml.safe_load(open(p, encoding='utf-8')) or {}
    except yaml.YAMLError as e:
        msg = f"{p} is not valid YAML ({str(e).splitlines()[0]}{' ' + str(getattr(e, 'problem_mark', '')).strip()})"
        if write:
            raise ValueError(msg + ': fix the file first')
        from . import ui
        ui.warn(msg + ': its picks are ignored')
        return {}
    return d if isinstance(d, dict) else {}


def _save(root, d):
    d = {k: v for k, v in d.items() if v}
    p = path(root)
    if not d:
        if os.path.exists(p):
            os.remove(p)
        return
    with open(p + '.tmp', 'w', encoding='utf-8') as f:
        yaml.safe_dump(d, f, sort_keys=True)
    os.replace(p + '.tmp', p)


def section(root, name, d=None):
    """picks.yaml section `name` (d: the file as loaded) as a dict: {} when missing; a list or a scalar is ignored with
    a warning (a hand edit never crashes a build or vf tune)."""
    v = (load(root) if d is None else d).get(name) if (root or d is not None) else None
    if v is None:
        return {}
    if not isinstance(v, dict):
        from . import ui
        ui.warn(f'{path(root or ".")}: `{name}:` is a {type(v).__name__}, not shot id -> pick: ignored')
        return {}
    return {str(k): x for k, x in v.items()}   # a hand-written `3:` is an int key; shot ids are looked up as strings


def apply_keyframes(spec):
    """Re-roll counts onto the shots' gen (spec.load calls this; no picks file = nothing changes)."""
    kf = section(spec['root'], 'keyframes')
    for s in spec['shots']:
        v = kf.get(str(s['id']))
        if s.get('gen') and v:   # picks.yaml keys are strings; a yaml `id: 3` is an int
            try:
                s['gen']['keyframe_reroll'] = int(v)
            except (TypeError, ValueError):
                _dropped('keyframes', s['id'], v)


def clip_pins(root):
    """{shot: dict(seed, engine, window, fp[, auto, heal, src])} from `clips:` (malformed entries are ignored). auto:
    written by vf cut (vf tune does not count it); heal: the act-mode heal the released take had (a build replays it);
    src: the released clip itself (cache-relative, after QC repair and heal) and raw: the raw take it was made from;
    src is used as is only while it exists and the build makes that same raw take (an edit to the shot's length,
    speed, steps or size makes another job: the new take is used)."""
    out = {}
    for shot, v in section(root, 'clips').items():
        if _legacy_job(v):   # an older vf cut pin of a K6-path take: read as a `released:` pin (released())
            continue
        if isinstance(v, int) and not isinstance(v, bool):   # a hand edit `s03: 2001` = that seed
            v = dict(seed=v)
        try:
            w = v.get('window')
            out[str(shot)] = dict(seed=int(v['seed']), engine=v.get('engine') or None,
                                  window=[int(w[0]), int(w[1])] if w else None,
                                  fp=str(v['fp']) if v.get('fp') else None,
                                  **({'auto': True} if v.get('auto') is True else {}),
                                  **({'heal': v['heal']} if isinstance(v.get('heal'), dict) else {}),
                                  **({'src': v['src'], 'raw': v['raw']} if isinstance(v.get('src'), str) and
                                     isinstance(v.get('raw'), str) else {}))
        except (AttributeError, KeyError, TypeError, ValueError, IndexError):
            _dropped('clips', shot, v)
            continue
    return out


def _dropped(sect, shot, v):
    from . import ui
    ui.warn(f'picks.yaml {sect}.{shot}: {v!r} is not understood and is ignored (vf pick writes the right form)')


def pin_takes(root, log=print):
    """picks.yaml `released:` pins for every AI clip take of the last build (out/clip_qc.json: seed, job, engine,
    window, fp, src/raw and the act-mode heal it had), so a later QC or heal change never alters a released episode.
    Each shot keeps one pin per clip job (latest release first, RELEASED_MAX); an older `auto: true` pin in `clips:`
    moves to `released:` (or is dropped when it names no K6-path job), a pin you made stays. A take without a job key
    (an unreadable keyframe) gets the old `clips:` auto pin.
    -> shots newly pinned."""
    import json
    try:
        takes = json.load(open(os.path.join(root, 'out', 'clip_qc.json'), encoding='utf-8')) or {}
    except (OSError, ValueError):
        return []
    d = load(root, write=True)
    clips = dict(section(root, 'clips', d))
    rel = dict(section(root, 'released', d))
    new = []
    for sid, t in takes.items():
        if not (isinstance(t, dict) and isinstance(t.get('seed'), int) and t.get('window')):
            continue
        from .stages import _raw_rec   # the exact clip released (QC repair + heal): a later QC change cannot alter it
        src = _raw_rec(t['clip']).get('raw') if isinstance(t.get('clip'), str) else None
        raw = _raw_rec(t['raw']).get('raw') if isinstance(t.get('raw'), str) else None   # the job it came from
        pin = dict({k: t[k] for k in ('seed', 'base', 'engine', 'window', 'fp', 'job') if t.get(k) is not None}, auto=True,
                   **({'heal': t['heal_applied']} if isinstance(t.get('heal_applied'), dict) else {}),
                   **({'src': src, 'raw': raw} if src and raw else {}))
        if pin.get('job'):   # `released:` one pin per released clip job: each format keeps its own, edits match none
            lst = [x for x in (rel.get(sid) if isinstance(rel.get(sid), list) else []) if isinstance(x, dict)]
            old, moved = clips.get(sid), False
            if isinstance(old, dict) and old.get('auto') is True:   # an older vf cut pin in `clips:` moves over
                clips.pop(sid)
                moved = True
                if _legacy_job(old) and all(x.get('job') != _legacy_job(old) for x in lst):
                    lst.append(dict(old, job=_legacy_job(old)))
            nl = ([pin] + [x for x in lst if x.get('job') != pin['job']])[:RELEASED_MAX]   # this release first
            if moved or nl != (rel.get(sid) or []):
                rel[sid] = nl
                new.append(sid)
            continue
        old = clips.get(sid)
        stale = not isinstance(old, dict) or old.get('auto') is True or any(
            old.get(k) and t.get(k) and old[k] != t[k] for k in ('fp', 'engine'))
        if stale and old != pin:
            clips[sid] = pin
            new.append(sid)
    if new:
        d['clips'] = clips
        if rel:
            d['released'] = rel
        if not d['clips']:
            d.pop('clips')
        _save(root, d)
        log(f"[cut] pinned {len(new)} released take(s) in {NAME} ({', '.join(new)}; "
            f"`vf pick <episode> clip <shot> --clear` unpins one)")
    return new


RELEASED_MAX = 8   # released pins kept per shot (formats x later releases)
_LEGACY = re.compile(r'^k6/([0-9a-f]{24})\.mp4$')   # the raw take of a K6-path clip job: k6._clip_out = its key


def _legacy_job(v):
    """The clip job key of an older vf cut pin in `clips:` (auto: true, raw: k6/<job key>.mp4), else None."""
    m = isinstance(v, dict) and v.get('auto') is True and isinstance(v.get('raw'), str) and _LEGACY.match(v['raw'])
    return m.group(1) if m else None


def released(root):
    """{shot: [pin]} from `released:` (written by vf cut): each pin carries `job`, the cache key of the clip job it
    released (stages._released applies it only while the shot makes that same job). Malformed entries are ignored."""
    out = {}
    rows = {str(k): list(v) if isinstance(v, list) else [] for k, v in section(root, 'released').items()}
    for shot, v in section(root, 'clips').items():   # an older vf cut pin in `clips:` (before `released:`)
        if _legacy_job(v) and all(x.get('job') != _legacy_job(v) for x in rows.get(shot, []) if isinstance(x, dict)):
            rows.setdefault(shot, []).append(dict(v, job=_legacy_job(v)))
    for shot, lst in rows.items():
        for v in lst:
            try:
                w = v.get('window')
                out.setdefault(str(shot), []).append(dict(
                    seed=int(v['seed']), job=str(v['job']), engine=v.get('engine') or None,
                    window=[int(w[0]), int(w[1])] if w else None, fp=str(v['fp']) if v.get('fp') else None, auto=True,
                    **({'base': int(v['base'])} if isinstance(v.get('base'), int) else {}),
                    **({'heal': v['heal']} if isinstance(v.get('heal'), dict) else {}),
                    **({'src': v['src'], 'raw': v['raw']} if isinstance(v.get('src'), str) and
                       isinstance(v.get('raw'), str) else {})))
            except (AttributeError, KeyError, TypeError, ValueError, IndexError):
                continue
    return out


def rejected(root):
    """{shot: [dict(seed, why, fp)]} from `reject:` (malformed entries are ignored)."""
    out = {}
    for shot, rows in section(root, 'reject').items():
        for r in rows if isinstance(rows, list) else [rows]:
            if isinstance(r, int) and not isinstance(r, bool):   # a hand edit `s03: [1001]` = those seeds
                r = dict(seed=r)
            try:
                out.setdefault(str(shot), []).append(dict(seed=int(r['seed']), why=str(r.get('why') or ''),
                                                          fp=str(r['fp']) if r.get('fp') else None))
            except (KeyError, TypeError, ValueError, AttributeError):
                _dropped('reject', shot, r)
                continue
    return out


def candidates(root, shot):
    """The take candidates recorded for a shot (out/clip_qc.json: the last build's takes plus the earlier builds' ones
    with the same clip inputs), [] when none."""
    import json
    try:
        t = (json.load(open(os.path.join(root, 'out', 'clip_qc.json'), encoding='utf-8')) or {}).get(str(shot)) or {}
    except (OSError, ValueError, AttributeError):
        return []
    return list(t.get('candidates') or []) if isinstance(t, dict) else []


def _shot_ids(root, gen_only=False):
    """Shot ids of the episode (as the spec names them: `shotNN` when a shot has no id; gen_only: AI shots only), or
    None if unreadable."""
    import yaml
    try:
        ep = yaml.safe_load(open(os.path.join(root, 'episode.yaml'), encoding='utf-8')) or {}
        return [str(x.get('id', f'shot{i + 1:02d}')) for i, x in enumerate(ep.get('shots') or [])
                if isinstance(x, dict) and (x.get('gen') or not gen_only)]
    except (OSError, yaml.YAMLError, AttributeError):
        return None


def _kept(root, shot, pin):
    """The shot's kept take in out/clip_qc.json (its window and act-mode `heal_applied`) when the pin names that take
    (same seed, and the same engine and clip inputs where both record them), else None."""
    import json
    try:
        t = (json.load(open(os.path.join(root, 'out', 'clip_qc.json'), encoding='utf-8')) or {}).get(str(shot))
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(t, dict) or t.get('seed') != pin.get('seed'):
        return None
    if any(t.get(k) and pin.get(k) and t[k] != pin[k] for k in ('engine', 'fp')):
        return None
    return t


def _take_of(root, shot, val):
    """A clip/reject pick value -> the candidate: a recorded seed first, else the n-th candidate (1-based), else a bare
    seed (no build recorded it: the next build makes that seed; a warning lists the recorded candidates)."""
    from . import ui
    try:
        v = int(val)
    except (TypeError, ValueError):
        raise ui.UsageError(f'{val!r} is not a seed or a candidate number (out/clip_qc.json `candidates`)')
    cands = candidates(root, shot)
    for c in cands:
        if c.get('seed') == v:
            return c
    if 1 <= v <= len(cands):
        return cands[v - 1]
    if cands:
        ui.warn(f'shot {shot}: {v} is not a recorded seed or candidate number (candidates: '
                + ', '.join(f"{n + 1} (seed {c.get('seed')})" for n, c in enumerate(cands)) + '): used as a bare seed')
    return dict(seed=v)


def _sync_voices(root, key, pin):
    """Mark a pick in out/voices.json as `pending` (the mix and autolayout still use `wav` until vf voices runs)."""
    import json
    p = os.path.join(root, 'out', 'voices.json')
    try:
        rows = json.load(open(p, encoding='utf-8'))
    except (OSError, ValueError):
        return
    for r in rows:
        if r.get('key') == key:
            cur = os.path.basename(r.get('wav') or '').split('_pick_')[-1]
            want = pin or r.get('auto')
            if want and want != cur:
                r['pending'] = want
            else:
                r.pop('pending', None)
    with open(p + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(rows, f, indent=1)
    os.replace(p + '.tmp', p)


def write_keyframes(spec, shots):
    """out/keyframes.json: every gen shot's keyframe and re-roll count (GUI per-shot cards). Best effort."""
    import json
    try:
        os.makedirs(os.path.join(spec['root'], 'out'), exist_ok=True)
        rows = [dict(shot=s['id'], image=s['gen'].get('_image'), reroll=int(s['gen'].get('keyframe_reroll', 0)),
                     seed=s['gen'].get('keyframe_seed')) for s in shots if s.get('gen')]
        with open(os.path.join(spec['root'], 'out', 'keyframes.json'), 'w', encoding='utf-8') as f:
            json.dump(rows, f, indent=1)
    except (OSError, TypeError, ValueError):
        pass


def main(argv):
    from . import ui
    ap = argparse.ArgumentParser(prog='vf pick', description=ui.COMMANDS['pick'][0], epilog=ui.examples('pick'),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('episode', help='episode folder or episode.yaml')
    ap.add_argument('kind', choices=['take', 'keyframe', 'clip', 'reject'])
    ap.add_argument('key', help='take: the line key (out/voices.json "key"); keyframe, clip, reject: the shot id')
    ap.add_argument('value', nargs='?', help='take: the take file name; keyframe: the re-roll count (1, 2, ...); '
                    "clip, reject: a take's seed or its number in out/clip_qc.json `candidates` (1, 2, ...). "
                    'Leave out with --clear')
    ap.add_argument('--clear', action='store_true', help='forget this pick (back to the automatic choice; reject: '
                    "all of the shot's rejections)")
    ap.add_argument('--why', help='reject: what is wrong with the take (a smart-check class such as wobble or '
                    'colour_ref teaches vf tune)')
    ap.add_argument('--window', nargs=2, type=int, metavar=('A', 'B'),
                    help='clip: the clip frames to use (the start counts; the end follows the shot length)')
    a = ap.parse_args(argv)
    root = a.episode if os.path.isdir(a.episode) else os.path.dirname(os.path.abspath(a.episode))
    if not os.path.isfile(os.path.join(root, 'episode.yaml')):
        raise ui.UsageError(f'no episode.yaml in {root}: give the episode folder or its episode.yaml')
    if a.clear == bool(a.value):
        raise ui.UsageError('give a value or --clear, not both or neither (vf pick -h shows the options)')
    if (a.why and a.kind != 'reject') or (a.window and a.kind != 'clip'):
        raise ui.UsageError('--why goes with reject, --window with clip (vf pick -h shows the options)')
    if a.kind in ('clip', 'reject', 'keyframe') and not a.clear:
        ids = _shot_ids(root)
        if ids and a.key not in ids:   # (an episode with no shots yet has nothing to check against)
            raise ui.UsageError(f'no shot {a.key!r} in {os.path.join(root, "episode.yaml")} (shots: '
                                + ', '.join(ids[:12]) + (' ...' if len(ids) > 12 else '') + ')')
        gen = _shot_ids(root, gen_only=True)
        if ids and a.key not in (gen or []):
            raise ui.UsageError(f'shot {a.key!r} has no AI clip (`gen:`): nothing to pick for it')
    sect = dict(take='takes', keyframe='keyframes', clip='clips', reject='reject')[a.kind]
    val = a.value
    if a.kind in ('clip', 'reject') and val is not None:
        c = _take_of(root, a.key, val)
        if a.kind == 'clip':
            val = dict(seed=int(c['seed']), **({'engine': c['engine']} if c.get('engine') else {}),
                       **({'window': list(a.window)} if a.window else {}), **({'fp': c['fp']} if c.get('fp') else {}))
            k = _kept(root, a.key, val)
            if k:   # the take you watched: the pin keeps its window and act-mode heal (as vf cut's pins do)
                if not a.window and isinstance(k.get('window'), list) and len(k['window']) == 2:
                    val['window'] = [int(x) for x in k['window']]
                from .stages import _raw_rec   # the release freeze (vf cut's src/raw) stays with your pin
                src = _raw_rec(k['clip']).get('raw') if isinstance(k.get('clip'), str) else None
                raw = _raw_rec(k['raw']).get('raw') if isinstance(k.get('raw'), str) else None
                if src and raw:
                    val.update(src=src, raw=raw)
                h = k.get('heal_applied')
                if isinstance(h, dict):
                    val['heal'] = h
                    ui.info(f'{a.key}: the build healed this take ({", ".join(h.get("repair") or []) or "grade"}); '
                            'the pin keeps that heal')
        else:
            rows = section(root, 'reject').get(a.key)
            rows = [r for r in (rows if isinstance(rows, list) else [])
                    if isinstance(r, dict) and r.get('seed') != c['seed']]
            val = rows + [dict(seed=int(c['seed']), **({'why': a.why} if a.why else {}),
                               **({'fp': c['fp']} if c.get('fp') else {}))]
    if a.kind == 'keyframe' and val is not None:
        try:
            val = int(val)
            assert val >= 1
        except (ValueError, AssertionError):
            raise ui.UsageError(f're-roll count must be 1 or more, not {val!r} (e.g. vf pick ep02 keyframe s03 1)')
    if a.kind == 'take' and val is not None and (os.path.basename(val) != val or not val.startswith(a.key + '_')):
        raise ui.UsageError(f'{val!r} is not a take of line {a.key}: use a take file name from out/voices.json')
    try:
        d = load(root, write=True)
    except ValueError as e:
        raise ui.UsageError(str(e))
    m = dict(section(root, sect, d))
    if a.clear:
        m.pop(a.key, None)
        if a.kind == 'clip':   # vf cut's released pins of the shot go too ("unpins one")
            rel = dict(section(root, 'released', d))
            rel.pop(a.key, None)
            d['released'] = rel
    else:
        m[a.key] = val
    d[sect] = m
    _save(root, d)
    if a.kind == 'take':
        _sync_voices(root, a.key, val)
    what = dict(take='take', keyframe='keyframe re-roll', clip='clip take', reject='rejected takes')[a.kind]
    shown = val
    if a.kind == 'clip' and not a.clear:
        shown = f"seed {val['seed']}"
    elif a.kind == 'reject' and not a.clear:
        shown = ', '.join(f"seed {r['seed']}" for r in val)
    ui.ok(f'{a.key}: automatic {what}' if a.clear else f'{a.key}: {what} {shown}')
    ui.next_step(f'vf voices {a.episode}' if a.kind == 'take' else
                 f'vf keyframes {a.episode} --formats short' if a.kind == 'keyframe' else
                 f'vf build {a.episode} --formats short --preview')
    return 0
