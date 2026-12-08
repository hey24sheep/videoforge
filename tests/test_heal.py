"""vf/heal.py P0: the re-roll / keep / flag ladder ported 1:1 from vf/stages.py:generate, and out/heal.json.
CPU only: synthetic QC report / judge verdict / cast-gate sequences, every model mocked."""
import itertools, json, os, sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from vf import config, heal, k6, stages  # noqa: E402
from vf.gen import bridge  # noqa: E402
from tests.test_generation import FakeClips, _judge, _qc, _shot, _spec, gen_env  # noqa: E402,F401


# ---------------------------------------------------------------- the old ladder, transcribed before the port
def _old_made(attempt, srr, crr, fail, cfail, swing, again):
    """stages.generate before P0 (if/elif after QC + judge + cast gate): (action, re-rolled, flags entry)."""
    if cfail and attempt < crr:
        return 'reroll', True, False
    elif cfail:
        return 'flag', False, False
    elif fail and swing:
        return 'keep', False, False
    elif fail and again:
        return 'flag', False, True
    elif fail and attempt < srr:
        return 'reroll', True, False
    elif fail:
        return 'keep', False, False
    return 'keep', False, False


def _old_missing(attempt, srr, crr, fixable, has_best):
    if attempt < max(srr, crr) and fixable:
        return 'reroll'
    elif has_best:
        return 'flag'
    return 'stop'


CAST = dict(med=0.41, thr=0.40, margin=0.04)


def test_made_take_matches_old_ladder():
    """Every combination of attempt, retries, cast re-rolls, QC/judge fail, cast fail, swing and repeated question."""
    for attempt, srr, crr, fail, cfail, swing, again in itertools.product(
            range(4), range(3), range(3), (False, True), (False, True), (False, True), ((), ('q1',))):
        d = heal.decide(attempt, srr, crr, fail, cfail, swing, list(again), ['qc 3.0'], dict(score=1.0, cast=0.41),
                        CAST, 3.0)
        act, rr, fl = _old_made(attempt, srr, crr, fail, cfail, swing, again)
        assert (d.action, d.action == 'reroll', d.flag is not None) == (act, rr, fl), (attempt, srr, crr, fail,
                                                                                         cfail, swing, again)


def test_missing_clip_matches_old_ladder():
    for attempt, srr, crr, fixable, has_best in itertools.product(range(4), range(3), range(3), (False, True),
                                                                  (False, True)):
        d = heal.decide_missing(attempt, srr, crr, 'VRAM cap', fixable, has_best, 1.0 if has_best else None)
        assert d.action == _old_missing(attempt, srr, crr, fixable, has_best), (attempt, srr, crr, fixable, has_best)


# explicit rows: (attempt, retries, cast_rerolls, fail, cast_fail, swing, again) -> action, words in the line
TABLE = [
    ((0, 2, 0, False, False, False, ()), 'keep', 'pass'),
    ((0, 2, 0, True, False, False, ()), 'reroll', 'QC fail (qc 3.0) -> re-roll'),
    ((2, 2, 0, True, False, False, ()), 'keep', 'QC still failing after 2 re-rolls'),
    ((0, 0, 0, True, False, False, ()), 'keep', 'still failing'),             # retries: 0 = approved take
    ((0, 0, 1, True, True, False, ()), 'reroll', 'cast identity 0.41 < 0.4 + margin 0.04'),   # cast beats retries: 0
    ((1, 0, 1, False, True, False, ()), 'flag', 'FLAG cast identity still below 0.4 after 1 re-roll(s)'),
    ((0, 2, 0, True, False, True, ()), 'keep', 'QC fail ignored (lock mode swing'),
    ((1, 3, 0, True, False, False, ('q1',)), 'flag', 'FLAG keyframe suspect: the judge failed the same question on 2'),
    ((1, 3, 0, False, False, False, ('q1',)), 'keep', 'pass'),               # `again` needs a failing take
]


@pytest.mark.parametrize('args,action,words', TABLE)
def test_ladder_table(args, action, words):
    d = heal.decide(*args, reasons=['qc 3.0'], best=dict(score=1.0, cast=0.41), cast=CAST, score=0.5)
    assert d.action == action and words in d.why
    assert (d.flag is not None) == ('keyframe suspect' in words)


def test_missing_table_lines():
    assert heal.decide_missing(0, 1, 0, 'VRAM cap', True, False).why == 'clip failed (VRAM cap) -> re-roll'
    d = heal.decide_missing(1, 1, 0, 'VRAM cap', True, True, 3.0)
    assert d.action == 'flag' and d.why == 'FLAG clip failed (VRAM cap); kept the best earlier take (score 3.0)'
    assert heal.decide_missing(0, 2, 0, 'ltx runner exited 3', False, False).action == 'stop'


def test_classes_order():
    assert heal.classes(made=False) == ['clip_missing']
    assert heal.classes(True, True, True, True, True, ['q']) == ['qc', 'judge', 'keyframe_suspect', 'cast', 'unjudged']
    assert heal.classes() == []


def test_mode(monkeypatch):
    monkeypatch.delenv('VF_HEAL', raising=False)
    assert heal.mode() == 'report'
    for m in ('off', 'report', 'act'):
        monkeypatch.setenv('VF_HEAL', m)
        assert heal.mode() == m
    monkeypatch.setenv('VF_HEAL', 'bogus')
    assert heal.mode() == 'report'
    assert config.validate('VF_HEAL', 'act') is None and config.validate('VF_HEAL', 'on') is not None


# ---------------------------------------------------------------- heal.json from a mocked build
def test_heal_json_written(monkeypatch, gen_env):
    q = 'Is the lantern clearly visible?'
    fc = FakeClips(gen_env.tmp, [['a0.mp4', None], ['b1.mp4', 'a1.mp4'], ['a2.mp4']])   # attempt 1 runs s2 first
    monkeypatch.setattr(k6, 'clips', fc)
    monkeypatch.setattr(stages, '_qc_clip', _qc({'a0.mp4': 3.0}))
    monkeypatch.setattr(bridge, 'run_gen', _judge({'a1.mp4': [q], 'a2.mp4': [q]}))
    logs = []
    spec = _spec(gen_env.tmp, [_shot('s1'), _shot('s2')])
    stages.generate(spec, ['short'], log=logs.append, retries=3)
    assert fc.batches == [[1, 1], [1001, 1001], [2001]]   # s1 stops at the keyframe-suspect flag, s2 passes at 1
    h = json.load(open(os.path.join(str(gen_env.tmp), 'out', 'heal.json'), encoding='utf-8'))
    assert h['version'] == 1 and h['mode'] == 'report'
    rows = [(e['shot'], e['attempt'], e['seed'], e['action']) for e in h['decisions']]
    assert rows == [('s2', 0, 1, 'reroll'), ('s1', 0, 1, 'reroll'), ('s2', 1, 1001, 'keep'),
                    ('s1', 1, 1001, 'reroll'), ('s1', 2, 2001, 'flag')]
    e = h['decisions']
    assert e[0]['classes'] == ['clip_missing'] and 'VRAM cap' in e[0]['scores']['error']
    assert e[1]['classes'] == ['qc'] and e[1]['scores'] == dict(score=3.0)
    assert e[2]['classes'] == [] and e[3]['classes'] == ['judge'] and e[4]['classes'] == ['judge', 'keyframe_suspect']
    for d in e:
        assert set(d) == {'shot', 'attempt', 'seed', 'classes', 'action', 'why', 'scores'}
        assert any(m == f"    {d['shot']}: {d['why']}" for m in logs)   # one summary line per decision
    assert any('keyframe suspect' in f for f in spec['shots'][0]['gen']['_take']['flags'])


def test_heal_off_keeps_the_ladder(monkeypatch, gen_env):
    monkeypatch.setenv('VF_HEAL', 'off')
    fc = FakeClips(gen_env.tmp, [['a0.mp4'], ['a1.mp4']])
    monkeypatch.setattr(k6, 'clips', fc)
    monkeypatch.setattr(stages, '_qc_clip', _qc({'a0.mp4': 3.0}))
    monkeypatch.setattr(bridge, 'run_gen', _judge({}))
    spec = _spec(gen_env.tmp, [_shot('s1')])
    stages.generate(spec, ['short'], log=lambda *a: None, retries=1)
    assert fc.batches == [[1], [1001]]   # the QC re-roll still happens
    h = json.load(open(os.path.join(str(gen_env.tmp), 'out', 'heal.json'), encoding='utf-8'))
    assert h['mode'] == 'off' and [d['action'] for d in h['decisions']] == ['reroll', 'keep']


def test_log_write_failure_does_not_raise(tmp_path):
    (tmp_path / 'out').write_text('a file, not a folder')
    msgs = []
    lg = heal.Log(str(tmp_path), msgs.append)
    lg.add('s1', 0, 1, [], heal.Decision('keep', 'pass (score 0) -> keep', None))
    assert lg.write() is None and 'could not write' in msgs[-1]
    assert heal.Log(str(tmp_path)).write() is None   # nothing decided: no file


def test_clear_removes_an_older_builds_heal_json(tmp_path):
    from vf import heal
    (tmp_path / 'out').mkdir()
    (tmp_path / 'out' / 'heal.json').write_text('{}')
    heal.clear(str(tmp_path))
    assert not (tmp_path / 'out' / 'heal.json').exists()
    heal.clear(str(tmp_path))   # nothing to remove: no error
    heal.clear(None)
