"""Owner picks for an episode: which voice take a line uses, which seed a keyframe is drawn with.

Stored next to episode.yaml in picks.yaml (a generated episode.yaml is rewritten by its _gen.py; this file is not):

  takes:                     # voicedir line key -> take file (out/voices.json lists both)
    3f9c0a...: 3f9c0a..._04.wav
  keyframes:                 # shot id -> keyframe_seed (same as `keyframe_seed:` on the shot; this wins)
    s03: 12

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


def apply_keyframes(spec):
    """Pinned keyframe seeds onto the shots' gen (spec.load calls this; no picks file = nothing changes)."""
    kf = load(spec['root']).get('keyframes') or {}
    for s in spec['shots']:
        if s.get('gen') and s['id'] in kf:
            s['gen']['keyframe_seed'] = int(kf[s['id']])


def main(argv):
    from . import ui
    ap = argparse.ArgumentParser(prog='vf pick', description=ui.COMMANDS['pick'][0], epilog=ui.examples('pick'),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('episode', help='episode folder or episode.yaml')
    ap.add_argument('kind', choices=['take', 'keyframe'])
    ap.add_argument('key', help='take: the line key (out/voices.json "key"); keyframe: the shot id')
    ap.add_argument('value', nargs='?', help='take: the take file name; keyframe: the seed. Leave out with --clear')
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
        except ValueError:
            raise ui.UsageError(f'seed must be a whole number, not {val!r} (e.g. vf pick ep02 keyframe s03 12)')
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
    what = 'take' if a.kind == 'take' else 'keyframe seed'
    ui.ok(f'{a.key}: automatic {what}' if a.clear else f'{a.key}: {what} {val}')
    ui.next_step(f'vf voices {a.episode}' if a.kind == 'take' else f'vf keyframes {a.episode} --formats short')
    return 0
