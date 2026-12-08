"""Heal: the decision policy of the clip generation loop (vf/stages.py:generate). Policy only - no pixel work, no
model, no wall clock: the same QC reports, judge verdicts and cast scores give the same decisions on every machine.

P0 (docs/design/smart-harness.md): today's re-roll / keep / flag ladder, ported 1:1, and every decision logged to
<episode>/out/heal.json plus one printed line. VF_HEAL = off | report | act (default report): the ladder below runs in
every mode (`off` only disables the heal actions of later phases).

Actions: reroll (new seed next attempt), keep (best take so far stays), flag (keep the best take, warn), stop (no clip
and no earlier take: the build names the shot)."""
import json, os
from collections import namedtuple

MODES = ('off', 'report', 'act')
Decision = namedtuple('Decision', 'action why flag')   # flag: message for the take's `flags` (clip_qc.json), or None


def mode():
    """VF_HEAL (off|report|act); anything else = report."""
    m = (os.environ.get('VF_HEAL') or 'report').strip().lower()
    return m if m in MODES else 'report'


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
