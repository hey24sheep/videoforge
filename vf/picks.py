"""Owner picks for an episode: which voice take a line uses, which seed a keyframe is drawn with.

Stored next to episode.yaml in picks.yaml (a generated episode.yaml is rewritten by its _gen.py; this file is not):

  takes:                     # voicedir line key -> take file (out/voices.json lists both)
    3f9c0a...: 3f9c0a..._04.wav
  keyframes:                 # shot id -> re-roll count: new stills, same best-of-N / cast gate (gen.keyframe_reroll)
    s03: 2

An unknown or stale pick is ignored (the line's text changed -> new key; the take list changed -> no such file).
`vf pick` sets and clears them; the GUI uses it.
"""
import argparse, os

import yaml

NAME = 'picks.yaml'


def path(root):
    return os.path.join(root, NAME)


def load(root):
    p = path(root)
    if not os.path.isfile(p):
        return {}
    d = yaml.safe_load(open(p, encoding='utf-8')) or {}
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


def rekey_take(root, old, new, take):
    """A voice line's cache key changed (2026-12-07: content keys) and its old take was adopted under the new key:
    move the owner's pin with it, so a kept take stays kept. Best effort (the pin is still honoured in memory)."""
    try:
        d = load(root)
        m = dict(d.get('takes') or {})
        if m.get(old) is None or m.get(new) is not None:
            return
        m.pop(old)
        m[new] = take
        d['takes'] = m
        _save(root, d)
    except (OSError, ValueError):
        pass


def apply_keyframes(spec):
    """Re-roll counts onto the shots' gen (spec.load calls this; no picks file = nothing changes)."""
    kf = load(spec['root']).get('keyframes') or {}
    for s in spec['shots']:
        if s.get('gen') and kf.get(s['id']):
            s['gen']['keyframe_reroll'] = int(kf[s['id']])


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
    ap.add_argument('kind', choices=['take', 'keyframe'])
    ap.add_argument('key', help='take: the line key (out/voices.json "key"); keyframe: the shot id')
    ap.add_argument('value', nargs='?', help='take: the take file name; keyframe: the re-roll count (1, 2, ...). '
                    'Leave out with --clear')
    ap.add_argument('--clear', action='store_true', help='forget this pick (back to the automatic choice)')
    a = ap.parse_args(argv)
    root = a.episode if os.path.isdir(a.episode) else os.path.dirname(os.path.abspath(a.episode))
    if not os.path.isfile(os.path.join(root, 'episode.yaml')):
        raise ui.UsageError(f'no episode.yaml in {root}: give the episode folder or its episode.yaml')
    if a.clear == bool(a.value):
        raise ui.UsageError('give a value or --clear, not both or neither (vf pick -h shows the options)')
    sect = 'takes' if a.kind == 'take' else 'keyframes'
    val = a.value
    if a.kind == 'keyframe' and val is not None:
        try:
            val = int(val)
            assert val >= 1
        except (ValueError, AssertionError):
            raise ui.UsageError(f're-roll count must be 1 or more, not {val!r} (e.g. vf pick ep02 keyframe s03 1)')
    if a.kind == 'take' and val is not None and (os.path.basename(val) != val or not val.startswith(a.key + '_')):
        raise ui.UsageError(f'{val!r} is not a take of line {a.key}: use a take file name from out/voices.json')
    d = load(root)
    m = dict(d.get(sect) or {})
    if a.clear:
        m.pop(a.key, None)
    else:
        m[a.key] = val
    d[sect] = m
    _save(root, d)
    if a.kind == 'take':
        _sync_voices(root, a.key, val)
    what = 'take' if a.kind == 'take' else 'keyframe re-roll'
    ui.ok(f'{a.key}: automatic {what}' if a.clear else f'{a.key}: {what} {val}')
    ui.next_step(f'vf voices {a.episode}' if a.kind == 'take' else f'vf keyframes {a.episode} --formats short')
    return 0
