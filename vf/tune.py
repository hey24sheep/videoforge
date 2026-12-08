"""`vf tune <series>`: learn QC weights, smart-check thresholds and the heal ladder order from your picks.

Learning is offline (docs/design/smart-harness.md P6): only an explicit `vf tune --apply` writes the committed, plain
data file series/<s>/tuning.yaml; builds read that file and nothing machine-local (no cache/ ledger). No file = the
built-in defaults exactly. `--reset` deletes it.

Inputs, per episode of the series: picks.yaml `clips:` pins and `reject:` entries (vf pick clip|reject) and the take
candidates recorded in out/clip_qc.json (`candidates` per shot: every build keeps the earlier builds' takes while the
shot's keyframe, motion prompt and engine stay the same, so a pin -> rebuild keeps the evidence). A pin or a
rejection whose take is not among the recorded candidates, or whose `fp` names other clip inputs, does not count;
nor does a pin `vf cut` wrote (`auto: true`) until you pick that shot yourself.
A candidate's `score` is its QC score with the judge / unjudged / cast terms, without the reject penalty.

Rules (deterministic: same files, same tuning.yaml):
- No change before MIN_PICKS usable picks.
- Ranking weights (judge fail, unjudged, cast fail, added to the QC score): every pin prefers its take over the
  shot's other candidates, every rejection prefers the other candidates over the rejected one. Where the QC ranking
  disagreed with that preference and only one of the two takes carried a term, the term was too heavy (it sank the
  preferred take) or too light (it did not sink the other one). offset = BOUND x (up - down) / (up + down + agree + 2).
- Smart-check thresholds (clipqc.TH_EXTRA, used by verdict_extra): a pinned take with a note of a class is a false
  alarm (more lenient); a rejected take whose `--why` names the class but has no such note is a miss (stricter); a
  rejected take with the note is a hit. offset = BOUND x (false - miss) / (false + miss + hit + 2).
- Heal ladder order: a pinned take made by a rung (repair, reroll) is a win for it, a rejected one a loss; rungs are
  ranked by a Beta mean shrunk toward the default order with 2 pseudo-trials; `stop` stays last.
Every number stays within +-BOUND of its default (also when tuning.yaml is edited by hand: load() clamps it).
"""
import argparse, json, os

import yaml

NAME = 'tuning.yaml'
MIN_PICKS = 8
BOUND = 0.25
# score terms added to a take's QC score in vf/stages.py:generate (defaults = the values before tuning existed)
WEIGHTS = dict(judge_fail=5.0, unjudged=1.0, cast_fail=5.0)
# smart-check class -> (clipqc.TH_EXTRA keys, direction: +1 = a larger value is more lenient)
CLASS_TH = dict(camera_move=(('move_pct', 'move_log_s', 'move_rot_deg'), 1),
                doubled_move=(('move_pct', 'move_log_s', 'move_rot_deg'), 1),
                colour_ref=(('colour_ref_de',), 1), colour_drift=(('colour_drift_de',), 1),
                luma_dip=(('dip_drop',), 1), luma_pump=(('pump_pct',), 1), no_motion=(('still_pct',), -1),
                frozen=(('frozen_diff',), -1), wobble=(('wobble_px',), 1), identity_drift=(('identity_drop',), 1))
# heal ladder rungs, cheapest first (docs/design/smart-harness.md section 2, R0..R8)
LADDER = ('trim', 'repair', 'resynth', 'refinish', 'lipsync', 'reroll', 'reroll_prompt', 'escalate', 'stop')


def _th_defaults():
    from .clipqc import TH_EXTRA
    return {k: TH_EXTRA[k] for cls in CLASS_TH.values() for k in cls[0]}


def _clamp(v, d):
    lo, hi = sorted((d * (1 - BOUND), d * (1 + BOUND)))
    return min(hi, max(lo, float(v)))


def path(series_dir):
    return os.path.join(series_dir, NAME)


def load(series_dir):
    """tuning.yaml as {th_extra, weights, ladder}, unknown keys dropped and every number clamped to +-BOUND of its
    default; {} when there is no file (or no series folder)."""
    p = path(series_dir) if series_dir else None
    if not p or not os.path.isfile(p):
        return {}
    try:
        d = yaml.safe_load(open(p, encoding='utf-8')) or {}
    except (OSError, yaml.YAMLError):
        return {}
    if not isinstance(d, dict):
        return {}
    out = {}
    thd = _th_defaults()
    for sect, defs in (('th_extra', thd), ('weights', WEIGHTS)):
        v = d.get(sect)
        if isinstance(v, dict):
            m = {k: _clamp(x, defs[k]) for k, x in v.items() if k in defs and isinstance(x, (int, float))}
            if m:
                out[sect] = m
    lad = d.get('ladder')
    if isinstance(lad, list) and sorted(lad) == sorted(LADDER):
        out['ladder'] = list(lad)
    return out


def _of(spec):
    return load(spec.get('series_dir')) if spec else {}


def weights(spec):
    """The score terms a build adds to the QC score (defaults when the series has no tuning.yaml)."""
    return dict(WEIGHTS, **_of(spec).get('weights', {}))


def th_extra(spec):
    """Threshold overrides for clipqc.verdict_extra, or None (the defaults)."""
    return _of(spec).get('th_extra') or None


def ladder(spec):
    """The heal ladder order (LADDER when not tuned)."""
    return list(_of(spec).get('ladder') or LADDER)


# ------------------------------------------------------------------ reading the series
def _episodes(series_dir):
    return sorted(os.path.join(series_dir, e) for e in os.listdir(series_dir)
                  if os.path.isfile(os.path.join(series_dir, e, 'episode.yaml')))


def _candidates(root):
    """{shot: [candidate]} from out/clip_qc.json ({} when not built)."""
    try:
        takes = json.load(open(os.path.join(root, 'out', 'clip_qc.json'), encoding='utf-8')) or {}
    except (OSError, ValueError):
        return {}
    if not isinstance(takes, dict):   # malformed: no evidence
        return {}
    return {s: [c for c in (t.get('candidates') or []) if isinstance(c, dict)] for s, t in takes.items()
            if isinstance(t, dict) and isinstance(t.get('candidates') or [], list)}


def _find(cands, seed, engine=None, fp=None):
    for c in cands:
        if c.get('seed') == seed and (engine is None or c.get('engine') in (None, engine)) and \
                (fp is None or c.get('fp') in (None, fp)):
            return c
    return None


def _score(c):
    """A candidate's QC score. Records written before candidates carried `fp` added the reject penalty to a rejected
    take's score: taken off here."""
    from .stages import REJECTED_PENALTY
    s = float(c.get('score') or 0)
    if c.get('rejected') and 'fp' not in c and s >= REJECTED_PENALTY:
        s -= REJECTED_PENALTY
    return s


def history(series_dir):
    """[(episode, shot, kind 'pin'|'reject', candidate, others, why)] for every usable pick, in a fixed order."""
    from . import picks
    out = []
    for root in _episodes(series_dir):
        ep = os.path.basename(root)
        cands = _candidates(root)
        pins, rej = picks.clip_pins(root), picks.rejected(root)
        pins = {k: p for k, p in pins.items() if not p.get('auto')}   # vf cut's release pins: not your choice
        for shot in sorted(set(pins) | set(rej)):
            cs = cands.get(shot) or []
            p = pins.get(shot)
            c = _find(cs, p['seed'], p.get('engine'), p.get('fp')) if p else None
            if c:
                out.append((ep, shot, 'pin', c, [o for o in cs if o is not c], ''))
            for r in rej.get(shot, []):
                c = _find(cs, r['seed'], fp=r.get('fp'))
                if c and not (p and p['seed'] == r['seed']):
                    out.append((ep, shot, 'reject', c, [o for o in cs if o is not c and o.get('seed') not in
                                                        {x['seed'] for x in rej.get(shot, [])}], r.get('why') or ''))
    return out


# ------------------------------------------------------------------ learning
def _terms(c):
    j = c.get('judge')
    return dict(judge_fail=j == 'fail', unjudged=j == 'unjudged', cast_fail=bool(c.get('cast_fail')))


def _pairs(hist):
    """(preferred, other) take pairs, each pair once per shot."""
    seen, out = set(), []
    for ep, shot, kind, c, others, _ in hist:
        for o in others:
            p, q = (c, o) if kind == 'pin' else (o, c)
            k = (ep, shot, p.get('seed'), q.get('seed'))
            if k not in seen:
                seen.add(k)
                out.append((p, q))
    return out


def learn(series_dir):
    """The proposal: dict(picks, ready, weights, th_extra, ladder, samples). Pure and deterministic."""
    hist = history(series_dir)
    n = len(hist)
    prop = dict(version=1, picks=n, ready=n >= MIN_PICKS)
    # 1) ranking weights
    votes = {k: [0, 0, 0] for k in WEIGHTS}   # up, down, agree
    for p, q in _pairs(hist):
        tp, tq = _terms(p), _terms(q)
        wrong = _score(p) > _score(q)
        for k in WEIGHTS:
            if tp[k] == tq[k]:
                continue
            votes[k][(1 if tp[k] else 0) if wrong else 2] += 1
    w = {}
    for k, (up, down, agree) in votes.items():
        f = BOUND * (up - down) / (up + down + agree + 2)
        if f:
            w[k] = round(_clamp(WEIGHTS[k] * (1 + f), WEIGHTS[k]), 4)
    # 2) smart-check thresholds
    counts = {c: [0, 0, 0] for c in CLASS_TH}   # false alarm, miss, hit
    for ep, shot, kind, c, others, why in hist:
        notes = set(c.get('smart') or [])
        for cls in CLASS_TH:
            if kind == 'pin' and cls in notes:
                counts[cls][0] += 1
            elif kind == 'reject' and cls in notes:
                counts[cls][2] += 1
            elif kind == 'reject' and cls in why:
                counts[cls][1] += 1
    thd, th, fr = _th_defaults(), {}, {}
    for cls, (fa, miss, hit) in counts.items():
        f = BOUND * (fa - miss) / (fa + miss + hit + 2)
        if f:
            keys, sign = CLASS_TH[cls]
            for k in keys:   # two classes share the camera keys: the larger evidence wins, ties by class order
                if k not in fr or abs(f) > abs(fr[k]):
                    fr[k] = sign * f
    for k, f in fr.items():
        th[k] = round(_clamp(thd[k] * (1 + f), thd[k]), 4)
    # 3) heal ladder order
    wl = {r: [0, 0] for r in LADDER}
    for ep, shot, kind, c, others, why in hist:
        for r in c.get('rungs') or []:
            if r in wl:
                wl[r][0 if kind == 'pin' else 1] += 1
    mean = {r: ((0.6 - 0.05 * i) * 2 + wl[r][0]) / (2 + sum(wl[r])) for i, r in enumerate(LADDER)}
    order = sorted((r for r in LADDER if r != 'stop'), key=lambda r: (-round(mean[r], 9), LADDER.index(r))) + ['stop']
    prop['samples'] = dict(weights={k: v for k, v in votes.items() if any(v)},
                           th_extra={k: v for k, v in counts.items() if any(v)},
                           ladder={k: v for k, v in wl.items() if any(v)})
    if prop['ready']:
        if w:
            prop['weights'] = w
        if th:
            prop['th_extra'] = th
        if order != list(LADDER):
            prop['ladder'] = order
    return prop


def _dump(prop):
    body = {k: prop[k] for k in ('version', 'picks', 'weights', 'th_extra', 'ladder', 'samples') if k in prop}
    return ('# vf tune: learned from your picks (vf pick clip|reject). Every value stays within 25 % of its default.\n'
            '# Builds read it; delete it (vf tune <series> --reset) for the defaults.\n'
            + yaml.safe_dump(body, sort_keys=True, default_flow_style=None))


def _series_dir(arg):
    from . import ui
    p = arg if os.path.isdir(arg) else os.path.join('series', arg)
    if os.path.isfile(p) and os.path.basename(p) == 'series.yaml':
        p = os.path.dirname(p)
    if not os.path.isdir(p):
        raise ui.UsageError(f'no series folder {arg!r}: give series/<name> (or its name)')
    return p


def main(argv):
    from . import ui
    ap = argparse.ArgumentParser(prog='vf tune', description=ui.COMMANDS['tune'][0], epilog=ui.examples('tune'),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('series', help='series folder (series/<name>) or its name')
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--apply', action='store_true', help=f'write the proposal to <series>/{NAME} (builds read it)')
    g.add_argument('--reset', action='store_true', help=f'delete <series>/{NAME}: back to the defaults')
    a = ap.parse_args(argv)
    sd = _series_dir(a.series)
    p = path(sd)
    if a.reset:
        if os.path.exists(p):
            os.remove(p)
            ui.ok(f'{p} deleted: builds use the default thresholds, weights and ladder')
        else:
            ui.ok(f'no {NAME} in {sd}: already the defaults')
        return 0
    prop = learn(sd)
    if not prop['ready']:
        ui.warn(f"{prop['picks']} usable pick(s); tuning starts at {MIN_PICKS} (vf pick <ep> clip|reject <shot> "
                '<seed|n>, after a build recorded the candidates). Nothing changes.')
        return 0
    thd = _th_defaults()
    rows = ([f'weight {k}: {WEIGHTS[k]:g} -> {v:g}' for k, v in sorted(prop.get('weights', {}).items())] +
            [f'threshold {k}: {thd[k]:g} -> {v:g}' for k, v in sorted(prop.get('th_extra', {}).items())] +
            ([f"ladder: {' > '.join(prop['ladder'])}"] if prop.get('ladder') else []))
    print(f"vf tune {sd}: {prop['picks']} picks")
    for r in rows or ['no change: your picks agree with the defaults']:
        print('  ' + r)
    if not a.apply:
        ui.next_step(f'vf tune {a.series} --apply')
        return 0
    if not rows:
        if os.path.exists(p):
            os.remove(p)
        ui.ok('defaults kept (no tuning.yaml)')
        return 0
    with open(p + '.tmp', 'w', encoding='utf-8') as f:
        f.write(_dump(prop))
    os.replace(p + '.tmp', p)
    ui.ok(f'{p} written: commit it with the series; vf tune {a.series} --reset undoes it')
    return 0
