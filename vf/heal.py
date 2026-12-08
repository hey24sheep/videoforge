"""Heal: the decision policy of the clip generation loop (vf/stages.py:generate). Policy only - no pixel work, no
model, no wall clock: the same QC reports, judge verdicts and cast scores give the same decisions on every machine.

P0 (docs/design/smart-harness.md): today's re-roll / keep / flag ladder, ported 1:1, and every decision logged to
<episode>/out/heal.json plus one printed line. VF_HEAL = off | report | act (default report): the ladder below runs in
every mode (`off` only disables the heal actions of later phases).

Actions: reroll (new seed next attempt), keep (best take so far stays), flag (keep the best take, warn), stop (no clip
and no earlier take: the build names the shot).

P4 (act mode only; `gen: {heal: {mode: act}}` or VF_HEAL=act): the cheap rungs for the smart-check classes of the kept
take (decide_cheap): R0 trim (the window avoids the defect), R1 CPU repairs in one clipqc plan (lock, colour_hold,
deflicker), R2 frame resynth (CPU blend), R3 re-finish graded toward the keyframe. A fixed cost table and a per-build
Budget bound them; picks.yaml `clips:` pins and `heal:` overrides win (settings). A repair is kept when a targeted
class is gone, its QC score is at most 0.5 worse and QC does not newly fail (stages._heal_take). A pin `vf cut` wrote
for a healed take replays that heal exactly (stages._heal_replay), no new decision."""
import json, os
from collections import namedtuple

MODES = ('off', 'report', 'act')
Decision = namedtuple('Decision', 'action why flag')   # flag: message for the take's `flags` (clip_qc.json), or None


def mode():
    """VF_HEAL (off|report|act); anything else = report."""
    m = (os.environ.get('VF_HEAL') or 'report').strip().lower()
    return m if m in MODES else 'report'


# ---------------------------------------------------------------- P4: cheap rungs (R0-R3), act mode only
RUNGS = dict(trim='R0', lock='R1', colour_hold='R1', deflicker='R1', resynth='R2', regrade='R3')
# estimated extra seconds per action (design section 5; never the wall clock). R2 on the GPU will be NVIDIA frame
# generation (not built yet: both use the CPU blend); R3 is one more finishing pass.
COST = dict(gpu=dict(trim=0, repair=5, resynth=5, regrade=30), cpu=dict(trim=0, repair=5, resynth=3, regrade=2))
BUDGET_S = dict(gpu=900, cpu=600)   # per build (owner decision 4)
LOCK_CAP = 0.05                     # the lock may zoom in up to 5 % (owner decision 4)
MAX_ACTIONS = 4                     # per shot (design section 3, rule 6)
STRENGTH = 0.5                      # colour restore toward the keyframe (the k6._grade rule, a/b only)


def problems(v, shot=False):
    """What is wrong with one `gen.heal` value (lint): an unknown mode or deny name is otherwise ignored silently.
    shot: a shot's own `gen.heal` (budget_s is per build: episode or series only)."""
    if v is None or v is False or isinstance(v, str) and v.strip().lower() in MODES:
        return []
    if isinstance(v, str):
        return [f'heal mode {v!r} is not one of {", ".join(MODES)} (the build uses report)']
    if not isinstance(v, dict):
        return [f'heal {v!r} is not a mode or a mapping (mode, deny, budget_s)']
    out = []
    m = v.get('mode')
    if m is not None and m is not False and not (isinstance(m, str) and m.strip().lower() in MODES):
        out.append(f'heal mode {m!r} is not one of {", ".join(MODES)} (the build uses report)')
    d = v.get('deny')
    names = set(RUNGS) | set(RUNGS.values())
    for x in ([d] if isinstance(d, str) else d if isinstance(d, (list, tuple)) else []):
        if str(x) not in names:
            out.append(f'heal deny {x!r} is not an action or rung ({", ".join(sorted(names))}): it denies nothing')
    b = v.get('budget_s')
    if b is not None:
        try:
            ok = float(b) > 0
        except (TypeError, ValueError):
            ok = False
        if not ok:
            out.append(f'heal budget_s {b!r} is not a positive number of seconds (the build ignores it)')
    for k in sorted(set(v) - {'mode', 'deny', 'budget_s'}):
        out.append(f'heal key {k!r} is not used (mode, deny, budget_s)')
    if shot and 'budget_s' in v:
        out.append('heal budget_s is per build: set it on the episode or series `gen.heal`, not on a shot')
    return out


def settings(spec, s, override=None):
    """(mode, cfg) of one shot. Mode: picks.yaml `heal:` override > `gen.heal.mode` (shot over episode/series) >
    VF_HEAL (the machine-wide default) > report. cfg: the merged gen.heal dict (budget_s, deny). override: picks `heal: {shot: ...}`
    (`off`, or {mode, deny})."""
    def as_dict(v):   # YAML reads a bare `off` as False
        d = dict(mode=v) if isinstance(v, (str, bool)) else dict(v) if isinstance(v, dict) else {}
        if d.get('mode') is False:
            d['mode'] = 'off'
        return d
    def deny(v):   # `deny: R3` (one name) is a list of one; any other non-list is ignored with a warning
        if v is None or isinstance(v, (list, tuple)):
            return [str(x) for x in v or ()]
        if isinstance(v, str):
            return [v]
        from . import ui
        ui.warn(f"shot {s.get('id')}: heal deny {v!r} is not a name or a list of names: ignored")
        return []
    cfg = dict(as_dict((spec.get('gen') or {}).get('heal')), **as_dict((s.get('gen') or {}).get('heal')))
    ov = as_dict(override)
    cfg['deny'] = deny(cfg.get('deny')) + deny(ov.get('deny'))
    env = (os.environ.get('VF_HEAL') or '').strip().lower()
    for m in (ov.get('mode'), cfg.get('mode'), env if env in MODES else None):   # the series setting wins (owner)
        if isinstance(m, str) and m.strip().lower() in MODES:
            return m.strip().lower(), cfg
    return 'report', cfg


class Budget:
    """Estimated extra seconds of heal work left in this build (COST table, never the wall clock)."""

    def __init__(self, total):
        self.total = self.left = float(total)

    def spend(self, cost):
        if cost > self.left + 1e-9:
            return False
        self.left -= cost
        return True


def budget(spec, gpu):
    """The build's heal budget: episode/series gen.heal.budget_s (the series setting wins) > VF_HEAL_BUDGET_S (> 0)
    > this machine's tier (vf/hw.py budget_s: cpu 600, gpu8 900, more on bigger cards) > 900 s GPU / 600 s CPU."""
    cfg = (spec.get('gen') or {}).get('heal')
    for v in (cfg.get('budget_s') if isinstance(cfg, dict) else None, os.environ.get('VF_HEAL_BUDGET_S')):
        try:
            if v is not None and float(v) > 0:
                return Budget(float(v))
        except (TypeError, ValueError):
            pass
    try:
        from .hw import tier
        t = tier(spec)
        if (t.name == 'cpu') == (not gpu):   # the tier saw the same machine kind as this build
            return Budget(float(t.budget_s))
    except Exception:   # a failed probe or a bad VF_TIER: the fixed budget
        pass
    return Budget(BUDGET_S['gpu' if gpu else 'cpu'])


LADDER_OF = dict(trim='trim', lock='repair', colour_hold='repair', deflicker='repair', resynth='resynth',
                 regrade='refinish')   # action -> its vf/tune.py LADDER name


def decide_cheap(notes, ctx, bud, deny=(), ladder=None):
    """Act mode: the cheap rungs for one kept take -> (actions, skipped).
    notes: clipqc.verdict_extra items (+ dict(cls='smear', ...) for short smears the patch could not fix);
    ctx: gpu, allow_dip, lock_crop (zoom the lock needs, from clipqc.lock_crop; None = no path), platelock,
    trimmed (classes the R0 window already leaves out), grade_set (an episode `grade:`), finish (K6 finish path).
    ladder: the series' learned rung order (vf/tune.py ladder); it orders the actions, so it decides which ones the
    budget and the per-shot cap keep first.
    actions: [dict(action, rung, cls, est_cost_s, why)], one R1/R2 plan cost counted once; skipped: [dict(cls, why)].
    Pure: the same notes, context and budget give the same answer on every machine."""
    cost = COST['gpu' if ctx.get('gpu') else 'cpu']
    deny = set(deny or ())
    acts, skipped, want = [], [], []
    for n in notes:
        c = n['cls']
        if c in ('luma_dip', 'frozen') and c in (ctx.get('trimmed') or ()):
            want.append(('trim', c, 'the cleanest window leaves the defect out'))
        elif n.get('severity') != 'warn' and c != 'smear':
            skipped.append(dict(cls=c, why='info only'))
        elif c in ('camera_move', 'doubled_move'):
            z = ctx.get('lock_crop')
            if ctx.get('platelock'):
                skipped.append(dict(cls=c, why='the shot has a plate lock (`gen.lock`)'))
            elif z is None:
                skipped.append(dict(cls=c, why='no camera path to lock to'))
            elif z > LOCK_CAP + 1e-9:
                skipped.append(dict(cls=c, why=f'locking needs a {z * 100:.1f} % crop > {LOCK_CAP * 100:g} % '
                                               '(a re-roll is a later rung)'))
            else:
                want.append(('lock', c, f'lock to the first frame ({z * 100:.1f} % crop)'))
        elif c in ('colour_drift', 'luma_dip', 'luma_pump', 'smear') and ctx.get('allow_dip'):
            # the light is meant to change: holding colour, deflickering or blending frames would flatten it
            skipped.append(dict(cls=c, why='the shot declares a dip / flash / flicker'))
        elif c == 'colour_drift':
            want.append(('colour_hold', c, 'hold the colour (a, b) of the first frames'))
        elif c in ('luma_dip', 'luma_pump'):
            want.append(('deflicker', c, 'gain toward the rolling median brightness'))
        elif c == 'smear':
            want.append(('resynth', c, 'blend the clean neighbour frames' + ('' if not ctx.get('gpu') else
                                                                             ' (GPU frame generation: not built yet)')))
        elif c == 'colour_ref':
            if ctx.get('grade_set'):
                skipped.append(dict(cls=c, why='the episode sets `grade:` (its reference wins)'))
            elif not ctx.get('finish'):
                skipped.append(dict(cls=c, why='only the K6 finish path re-grades'))
            else:
                want.append(('regrade', c, f'grade toward the keyframe (a, b; strength {STRENGTH:g})'))
        else:
            skipped.append(dict(cls=c, why='no cheap fix (re-rolls are a later rung)'))
    if ladder:
        rank = {r: n for n, r in enumerate(ladder)}
        want.sort(key=lambda x: rank.get(LADDER_OF[x[0]], len(rank)))   # stable: note order within a rung
    repair_paid = False
    for act, c, why in want:
        rung = RUNGS[act]
        if act in deny or rung in deny:
            skipped.append(dict(cls=c, why=f'{act} denied (heal.deny)'))
            continue
        if len({a['action'] for a in acts} | {act}) > MAX_ACTIONS:
            skipped.append(dict(cls=c, why=f'more than {MAX_ACTIONS} actions for one shot'))
            continue
        # every R1/R2 action rides in one clipqc repair plan: its cost is paid once
        est = 0 if act == 'trim' else cost['regrade'] if act == 'regrade' else \
            (0 if repair_paid and rung == 'R1' else cost['resynth' if act == 'resynth' else 'repair'])
        if not bud.spend(est):
            skipped.append(dict(cls=c, why=f'heal budget: {act} needs ~{est} s, {bud.left:.0f} s left'))
            continue
        repair_paid = repair_paid or rung == 'R1'
        acts.append(dict(action=act, rung=rung, cls=c, est_cost_s=est, why=why))
    return acts, skipped


def classes(made=True, qc_fail=False, judge_fail=False, unjudged=False, cast_fail=False, again=()):
    """Failure classes of one take, in a fixed order (heal.json `classes`)."""
    return [c for c, on in (('clip_missing', not made), ('qc', qc_fail), ('judge', judge_fail),
                            ('keyframe_suspect', bool(again)), ('cast', cast_fail), ('unjudged', unjudged)) if on]


def decide_missing(attempt, retries, cast_rerolls, error, fixable, has_best, best_score=None):
    """No clip came back for this attempt. Re-roll while attempts are left and a new seed can help (_seed_fixable),
    else keep the best earlier take (flag), else stop (the build names the shot)."""
    if attempt < max(retries, cast_rerolls) and fixable:
        return Decision('reroll', f'clip failed ({error}) -> re-roll', None)
    if has_best:
        return Decision('flag', f'FLAG clip failed ({error}); kept the best earlier take (score {best_score})', None)
    return Decision('stop', f'clip failed ({error}); no earlier take', None)


def decide(attempt, retries, cast_rerolls, fail, cast_fail=False, swing=False, again=(), reasons=(), best=None,
           cast=None, score=None):
    """One made take after QC + judge + cast gate. fail: QC or judge failed (the merged report's `fail`);
    cast: dict(med, thr, margin) of the gate; again: judge questions this shot already failed on an earlier take;
    best: the best take's report so far (this take included); score: this take's. Order = the old if/elif ladder."""
    best = best or {}
    if cast_fail and attempt < cast_rerolls:
        return Decision('reroll', f"cast identity {cast['med']} < {cast['thr']} + margin {cast['margin']} (raw clip) "
                                  f"-> re-roll", None)
    if cast_fail:
        return Decision('flag', f"FLAG cast identity still below {cast['thr']} after {cast_rerolls} re-roll(s); kept "
                                f"the best take (identity {best.get('cast')})", None)
    if fail and swing:   # swing shots use one plate frame, not the AI motion: no re-roll
        return Decision('keep', 'QC fail ignored (lock mode swing uses only the plate frame)', None)
    if fail and again:   # the same judge question on two seeds points at the keyframe (never changed here)
        msg = (f"keyframe suspect: the judge failed the same question on {attempt + 1} takes ({'; '.join(again)}); "
               f"re-roll the keyframe (`keyframe_seed:` / `vf pick`) or restage")
        return Decision('flag', f"FLAG {msg}; stopped clip re-rolls, kept the best take (score {best.get('score')})",
                        msg)
    if fail and attempt < retries:
        return Decision('reroll', f"QC fail ({'; '.join(reasons)}) -> re-roll", None)
    if fail:
        return Decision('keep', f"QC still failing after {retries} re-rolls; kept the best take "
                                f"(score {best.get('score')}) - consider restaging the shot", None)
    return Decision('keep', f'pass (score {score}) -> keep', None)


def clear(root):
    """Remove out/heal.json at the start of a build's clip stage."""
    try:
        os.remove(os.path.join(root, 'out', 'heal.json'))
    except (OSError, TypeError):
        pass


class Log:
    """out/heal.json: one entry per decision, in decision order. Deterministic (no times); written by write()."""

    def __init__(self, root, log=print):
        self.path = os.path.join(root, 'out', 'heal.json') if root else None
        self.mode, self.entries, self._log = mode(), [], log

    def add(self, shot, attempt, seed, cls, d, scores=None, echo=True):
        self.entries.append(dict(shot=shot, attempt=attempt, seed=seed, classes=list(cls), action=d.action,
                                 why=d.why, scores=dict(scores or {})))
        if echo:   # the summary line (the old ladder's own log text)
            self._log(f'    {shot}: {d.why}')

    def act(self, shot, seed, a, result=None, measurements=None):
        """One act-mode cheap-rung entry (decide_cheap action or skip): rung, est_cost_s and why, plus the result."""
        e = dict(shot=shot, seed=seed, classes=[a['cls']], action=a.get('action', 'skip'), rung=a.get('rung'),
                 why=a['why'], est_cost_s=a.get('est_cost_s', 0), mode='act')
        if result is not None:
            e['result'] = result
        if measurements:
            e['measurements'] = measurements
        self.entries.append(e)
        self._log(f"    {shot}: heal {e['rung'] or '--'} {e['action']} ({a['cls']}): {a['why']}"
                  + (f' -> {result}' if result else ''))

    def write(self):
        if not self.path or not self.entries:
            return None
        try:   # a log that cannot be written never stops a build
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            tmp = self.path + '.tmp'
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(dict(version=1, mode=self.mode, decisions=self.entries), f, indent=1)
            os.replace(tmp, self.path)
        except OSError as e:
            self._log(f'  heal: could not write {self.path} ({e})')
            return None
        return self.path
