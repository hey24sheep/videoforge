"""Smart harness P6, learning from picks: `vf pick clip|reject`, take candidates in out/clip_qc.json, `vf tune`
(vf/tune.py) and the build reading series/<s>/tuning.yaml. CPU only, every model mocked."""
import json, os, sys

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from vf import k6, picks, stages, tune  # noqa: E402
from vf.clipqc import TH_EXTRA  # noqa: E402
from vf.gen import bridge  # noqa: E402
from test_generation import FakeClips, _judge, _qc, _shot, _spec, gen_env  # noqa: E402,F401


# ---------------------------------------------------------------- synthetic pick histories
def _cand(seed, score, judge='pass', smart=(), rungs=(), cast_fail=False):
    return dict(seed=seed, engine='k6', score=score, qc_score=score, judge=judge, smart=list(smart),
                rungs=list(rungs), cast_fail=cast_fail)


def _episode(sd, name, takes, clips=None, reject=None):
    root = os.path.join(sd, name)
    os.makedirs(os.path.join(root, 'out'), exist_ok=True)
    open(os.path.join(root, 'episode.yaml'), 'w').write('title: x\n')
    json.dump({shot: dict(seed=c[0]['seed'], candidates=c) for shot, c in takes.items()},
              open(os.path.join(root, 'out', 'clip_qc.json'), 'w'))
    d = {k: v for k, v in (('clips', clips), ('reject', reject)) if v}
    if d:
        yaml.safe_dump(d, open(os.path.join(root, 'picks.yaml'), 'w'))
    return root


def _history(sd, n, smart=('wobble',)):
    """n episodes, one shot each: QC kept a clean take (score 1), you pinned the judge-failed one with a wobble note
    (score 6): the judge weight and the wobble threshold were too strict; the pinned takes were re-rolls."""
    for k in range(n):
        _episode(sd, f'ep{k:02d}', {'s1': [_cand(1, 1.0), _cand(1001, 6.0, judge='fail', smart=smart,
                                                                rungs=['reroll'])]},
                 clips={'s1': {'seed': 1001, 'engine': 'k6'}})


def test_fewer_than_8_picks_change_nothing(tmp_path, capsys):
    _history(str(tmp_path), 7)
    p = tune.learn(str(tmp_path))
    assert p['picks'] == 7 and not p['ready']
    assert not any(k in p for k in ('weights', 'th_extra', 'ladder'))
    assert tune.main([str(tmp_path), '--apply']) == 0
    assert not os.path.exists(tune.path(str(tmp_path)))


def test_learns_within_bounds_and_apply_writes(tmp_path):
    sd = str(tmp_path)
    _history(sd, 40)
    p = tune.learn(sd)
    assert p['ready'] and p['picks'] == 40
    w = p['weights']['judge_fail']
    assert tune.WEIGHTS['judge_fail'] * 0.75 <= w < tune.WEIGHTS['judge_fail']   # too heavy -> lighter, bounded
    assert TH_EXTRA['wobble_px'] < p['th_extra']['wobble_px'] <= TH_EXTRA['wobble_px'] * 1.25   # false alarms
    for k, v in p['th_extra'].items():
        assert TH_EXTRA[k] * 0.75 <= v <= TH_EXTRA[k] * 1.25
    assert p['ladder'].index('reroll') < p['ladder'].index('repair') and p['ladder'][-1] == 'stop'
    assert tune.main([sd, '--apply']) == 0
    got = tune.load(sd)
    assert got['weights'] == p['weights'] and got['th_extra'] == p['th_extra'] and got['ladder'] == p['ladder']


def test_misses_make_a_check_stricter(tmp_path):
    sd = str(tmp_path)
    for k in range(10):   # rejected for colour, the colour check said nothing
        _episode(sd, f'ep{k:02d}', {'s1': [_cand(1, 0.5), _cand(1001, 2.0)]},
                 reject={'s1': [{'seed': 1, 'why': 'colour_ref: too warm'}]})
    p = tune.learn(sd)
    assert p['ready'] and TH_EXTRA['colour_ref_de'] * 0.75 <= p['th_extra']['colour_ref_de'] < TH_EXTRA['colour_ref_de']


def test_learning_is_deterministic(tmp_path):
    sd = str(tmp_path)
    _history(sd, 12)
    a, b = tune.learn(sd), tune.learn(sd)
    assert a == b and tune._dump(a) == tune._dump(b)
    tune.main([sd, '--apply'])
    first = open(tune.path(sd)).read()
    tune.main([sd, '--apply'])
    assert open(tune.path(sd)).read() == first


def test_load_clamps_hand_edits_and_reset_deletes(tmp_path):
    sd = str(tmp_path)
    yaml.safe_dump(dict(weights=dict(judge_fail=99, bogus=1), th_extra=dict(wobble_px=0.01, dip_frames=1),
                        ladder=['stop']), open(tune.path(sd), 'w'))
    got = tune.load(sd)
    assert got == dict(weights=dict(judge_fail=5.0 * 1.25), th_extra=dict(wobble_px=TH_EXTRA['wobble_px'] * 0.75))
    assert tune.main([sd, '--reset']) == 0 and not os.path.exists(tune.path(sd))
    assert tune.load(sd) == {}


def test_no_tuning_file_is_the_defaults(tmp_path):
    spec = dict(series_dir=str(tmp_path))
    assert tune.weights(spec) == tune.WEIGHTS and tune.th_extra(spec) is None and tune.ladder(spec) == list(tune.LADDER)
    assert tune.weights({}) == tune.WEIGHTS and tune.th_extra({}) is None
    assert tune.WEIGHTS['unjudged'] == stages.UNJUDGED_PENALTY   # the build's old constants
    assert tune.WEIGHTS['judge_fail'] == 5.0 and tune.WEIGHTS['cast_fail'] == 5.0


# ---------------------------------------------------------------- the build
def test_candidates_recorded_without_changing_the_choice(monkeypatch, gen_env):
    from vf import render
    monkeypatch.setattr(k6, 'clips', FakeClips(gen_env.tmp, [['a0.mp4'], ['a1.mp4']]))
    monkeypatch.setattr(stages, '_qc_clip', _qc({'a0.mp4': 3.0, 'a1.mp4': 0.5}))
    monkeypatch.setattr(bridge, 'run_gen', _judge({'a1.mp4': 'error'}))
    spec = _spec(gen_env.tmp, [_shot('s1')])
    stages.generate(spec, ['short'], log=lambda *a: None, retries=1)
    take = spec['shots'][0]['gen']['_take']
    assert os.path.basename(take['raw']) == 'a1.mp4' and take['seed'] == 1001   # same choice as before candidates
    c = take['candidates']
    assert [x['seed'] for x in c] == [1, 1001] and [x['kept'] for x in c] == [False, True]
    assert c[0]['judge'] == 'pass' and c[1]['judge'] == 'unjudged' and c[1]['score'] == 1.5 and c[1]['qc_score'] == 0.5
    assert c[0]['engine'] == 'k6' and c[1]['rungs'] == ['reroll'] and 'pinned' not in take
    # the render key leaves the build record (and its candidates) out
    s = spec['shots'][0]
    assert render._keyed_shot(s) == render._keyed_shot(dict(s, gen={k: v for k, v in s['gen'].items() if k != '_take'}))


def test_clip_pin_is_used_without_rerolls(monkeypatch, gen_env):
    fc = FakeClips(gen_env.tmp, [['b1.mp4']])
    monkeypatch.setattr(k6, 'clips', fc)
    monkeypatch.setattr(stages, '_qc_clip', _qc({'b1.mp4': 9.0}))   # QC hates it: the pin still wins
    monkeypatch.setattr(bridge, 'run_gen', _judge({}))
    yaml.safe_dump({'clips': {'s1': {'seed': 2001, 'engine': 'k6', 'window': [6, 60]}}},
                   open(os.path.join(str(gen_env.tmp), 'picks.yaml'), 'w'))
    spec = _spec(gen_env.tmp, [_shot('s1')])
    stages.generate(spec, ['short'], log=lambda *a: None, retries=2)
    take = spec['shots'][0]['gen']['_take']
    assert fc.batches == [[2001]] and take['seed'] == 2001 and take['pinned'] is True
    assert spec['shots'][0]['layers'][0]['start'] == pytest.approx(6 / 24)
    assert 'engine' not in spec['shots'][0]['gen']   # the default engine: the job (cache key) is unchanged


def test_rejected_take_is_rerolled_and_not_kept(monkeypatch, gen_env):
    fc = FakeClips(gen_env.tmp, [['a0.mp4'], ['a1.mp4']])
    monkeypatch.setattr(k6, 'clips', fc)
    monkeypatch.setattr(stages, '_qc_clip', _qc({'a0.mp4': 0.2, 'a1.mp4': 0.8}))
    monkeypatch.setattr(bridge, 'run_gen', _judge({}))
    yaml.safe_dump({'reject': {'s1': [{'seed': 1, 'why': 'smear'}]}},
                   open(os.path.join(str(gen_env.tmp), 'picks.yaml'), 'w'))
    spec = _spec(gen_env.tmp, [_shot('s1')])
    stages.generate(spec, ['short'], log=lambda *a: None, retries=1)
    take = spec['shots'][0]['gen']['_take']
    assert fc.batches == [[1], [1001]] and take['seed'] == 1001
    assert [x['rejected'] for x in take['candidates']] == [True, False]


def test_tuning_yaml_moves_the_ranking(monkeypatch, gen_env, tmp_path_factory):
    """Judge fail 4.0 (tuned) + QC 0.5 beats QC 5.0 clean; with the default 5.0 it does not."""
    def run(sd):
        monkeypatch.setattr(k6, 'clips', FakeClips(gen_env.tmp, [['a0.mp4'], ['a1.mp4']]))
        monkeypatch.setattr(stages, '_qc_clip', _qc({'a0.mp4': 0.5, 'a1.mp4': 5.0}))
        monkeypatch.setattr(bridge, 'run_gen', _judge({'a0.mp4': ['q1']}))
        spec = _spec(gen_env.tmp, [_shot('s1')], series_dir=sd)
        stages.generate(spec, ['short'], log=lambda *a: None, retries=1)
        return spec['shots'][0]['gen']['_take']['seed']
    sd = str(tmp_path_factory.mktemp('series'))
    assert run(sd) == 1001   # no tuning.yaml: today's ranking (0.5 + 5 > 5.0)
    yaml.safe_dump(dict(weights=dict(judge_fail=4.0)), open(tune.path(sd), 'w'))
    assert run(sd) == 1      # 0.5 + 4 < 5.0


# ---------------------------------------------------------------- vf pick clip | reject
def test_pick_clip_and_reject_cli(tmp_path):
    root = _episode(str(tmp_path), 'ep01', {'s1': [_cand(1, 1.0), _cand(1001, 2.0), _cand(2001, 3.0)]})
    assert picks.main([root, 'clip', 's1', '2', '--window', '4', '50']) == 0    # n = 2 -> seed 1001
    assert picks.load(root)['clips'] == {'s1': {'seed': 1001, 'engine': 'k6', 'window': [4, 50]}}
    assert picks.main([root, 'clip', 's1', '2001']) == 0                        # a recorded seed
    assert picks.clip_pins(root) == {'s1': dict(seed=2001, engine='k6', window=None, fp=None)}
    assert picks.main([root, 'reject', 's1', '1', '--why', 'wobble']) == 0       # seed 1 (a seed beats n)
    assert picks.main([root, 'reject', 's1', '1001']) == 0
    assert picks.rejected(root) == {'s1': [dict(seed=1, why='wobble', fp=None), dict(seed=1001, why='', fp=None)]}
    from vf import ui
    with pytest.raises(ui.UsageError):
        picks.main([root, 'clip', 's1', 'x7'])                                 # not a number
    with pytest.raises(ui.UsageError):
        picks.main([root, 'clip', 's1', '1', '--why', 'x'])
    assert picks.main([root, 'reject', 's1', '--clear']) == 0 and picks.rejected(root) == {}
    assert picks.main([root, 'clip', 's1', '--clear']) == 0 and not os.path.exists(picks.path(root))


# ---------------------------------------------------------------- review 7: evidence across rebuilds, stale picks
def _build(monkeypatch, gen_env, root, plan, scores, judge=None, retries=1, **shot):
    """One build of shot s1 in episode `root`: generate, then out/clip_qc.json as vf/build.py writes it."""
    fc = FakeClips(gen_env.tmp, plan)
    monkeypatch.setattr(k6, 'clips', fc)
    monkeypatch.setattr(stages, '_qc_clip', _qc(scores))
    monkeypatch.setattr(bridge, 'run_gen', _judge(judge or {}))
    logs = []
    os.makedirs(root, exist_ok=True)
    open(os.path.join(root, 'episode.yaml'), 'w').write('title: x\n')
    sh = _shot('s1')
    sh['gen'].update(shot)
    spec = _spec(root, [sh])
    stages.generate(spec, ['short'], log=logs.append, retries=retries)
    os.makedirs(os.path.join(root, 'out'), exist_ok=True)
    take = spec['shots'][0]['gen']['_take']
    json.dump({'s1': take}, open(os.path.join(root, 'out', 'clip_qc.json'), 'w'), default=str)
    return fc, take, logs


def _hist_of(root):
    """tune.history of one episode folder (its parent is the series)."""
    open(os.path.join(root, 'episode.yaml'), 'w').write('title: x\n')
    return [(x[2], x[3]['seed'], [o['seed'] for o in x[4]]) for x in tune.history(os.path.dirname(root))]


SC = {'a0.mp4': 2.0, 'a1.mp4': 1.5}   # seed 1: QC 2.0 (fails -> re-roll); seed 1001: QC 1.5 + judge fail = 6.5
JF = {'a1.mp4': ['q1']}


def test_tune_learns_from_rejects_after_a_rebuild(monkeypatch, gen_env):
    """8 episodes: QC kept seed 1, you rejected it and rebuilt (the build keeps seed 1001, judge failed). The
    rejected take's recorded score has no reject penalty, so QC disagreed with you: judge_fail gets lighter."""
    sd = os.path.join(str(gen_env.tmp), 'series')
    for e in range(8):
        root = os.path.join(sd, f'ep{e}')
        os.makedirs(root)
        open(os.path.join(root, 'episode.yaml'), 'w').write('title: x\n')
        _, take, _ = _build(monkeypatch, gen_env, root, [['a0.mp4'], ['a1.mp4']], SC, JF)
        assert take['seed'] == 1
        assert picks.main([root, 'reject', 's1', '1']) == 0
        _, take, _ = _build(monkeypatch, gen_env, root, [['a0.mp4'], ['a1.mp4']], SC, JF)   # the documented rebuild
        assert take['seed'] == 1001
        c = {x['seed']: x for x in take['candidates']}
        assert c[1]['rejected'] is True and c[1]['score'] == 2.0 and c[1001]['score'] == 6.5
    p = tune.learn(sd)
    assert p['ready'] and p['samples']['weights']['judge_fail'] == [0, 8, 0]
    assert p['weights']['judge_fail'] < tune.WEIGHTS['judge_fail']


def test_old_records_with_the_reject_penalty_still_count(tmp_path):
    sd = str(tmp_path)
    for k in range(8):   # clip_qc.json written before the fix: penalty in `score`, no `fp`
        _episode(sd, f'ep{k}', {'s1': [dict(_cand(1, 101.0), rejected=True), _cand(1001, 6.0, judge='fail')]},
                 reject={'s1': [{'seed': 1}]})
    assert tune.learn(sd)['samples']['weights']['judge_fail'] == [0, 8, 0]


def test_pin_rebuild_keeps_the_candidates_and_the_reroll_rung(monkeypatch, gen_env):
    root = os.path.join(str(gen_env.tmp), 'ep01')
    _build(monkeypatch, gen_env, root, [['a0.mp4'], ['a1.mp4']], SC, JF)
    assert picks.main([root, 'clip', 's1', '1001']) == 0
    fc, take, logs = _build(monkeypatch, gen_env, root, [['a1.mp4']], SC, JF)
    assert fc.batches == [[1001]] and take['pinned'] is True
    c = take['candidates']
    assert [(x['n'], x['seed'], x['kept']) for x in c] == [(1, 1, False), (2, 1001, True)]
    assert c[1]['rungs'] == ['reroll'] and c[0]['fp'] == c[1]['fp'] == take['fp']
    assert _hist_of(root) == [('pin', 1001, [1])]
    # finding 2: the earlier take is still a recorded candidate: reject it or switch to it, no --clear first
    assert picks.main([root, 'reject', 's1', '1']) == 0 and picks.rejected(root)['s1'][0]['seed'] == 1
    assert picks.main([root, 'clip', 's1', '1']) == 0 and picks.clip_pins(root)['s1']['seed'] == 1
    assert picks.main([root, 'clip', 's1', '5555']) == 0 and picks.clip_pins(root)['s1']['seed'] == 5555  # bare


def test_changed_clip_inputs_make_picks_and_history_stale(monkeypatch, gen_env):
    root = str(gen_env.tmp)
    _build(monkeypatch, gen_env, root, [['a0.mp4'], ['a1.mp4']], SC, JF)
    assert picks.main([root, 'clip', 's1', '1001']) == 0
    assert picks.main([root, 'reject', 's1', '1']) == 0
    old = picks.clip_pins(root)['s1']['fp']
    assert old and picks.rejected(root)['s1'][0]['fp'] == old
    fc, take, logs = _build(monkeypatch, gen_env, root, [['a0.mp4'], ['a1.mp4']], SC, JF, motion='snow falls')
    assert fc.batches == [[1], [1001]] and 'pinned' not in take        # the pin was for the old motion prompt
    assert any('clip pin ignored (made for another keyframe' in x for x in logs)
    assert any('1 rejection(s) ignored' in x for x in logs)
    assert take['seed'] == 1 and not take['candidates'][0]['rejected']
    assert [x['seed'] for x in take['candidates']] == [1, 1001]        # the old prompt's takes are not merged
    assert {x['fp'] for x in take['candidates']} == {take['fp']} and take['fp'] != old


def test_pin_never_overrides_an_explicit_engine(monkeypatch, gen_env):
    root = str(gen_env.tmp)
    yaml.safe_dump({'clips': {'s1': {'seed': 2001, 'engine': 'k6'}}}, open(picks.path(root), 'w'))
    fc, take, logs = _build(monkeypatch, gen_env, root, [['a0.mp4'], ['a1.mp4']], SC, JF, engine='ltx')
    assert fc.batches == [[1], [1001]] and take['engine'] == 'ltx' and 'pinned' not in take
    assert any('clip pin ignored (made with k6, the shot now uses ltx)' in x for x in logs)


def test_unknown_pin_engine_stops_before_keyframes(monkeypatch, gen_env):
    root = str(gen_env.tmp)
    yaml.safe_dump({'clips': {'s1': {'seed': 2001, 'engine': 'bogus'}}}, open(picks.path(root), 'w'))
    ran = []
    monkeypatch.setattr(stages, 'keyframes', lambda spec, formats, log: ran.append('kf'))
    with pytest.raises(ValueError, match=r"picks.yaml clips: s1: unknown video engine 'bogus'"):
        stages.generate(_spec(root, [_shot('s1')]), ['short'], log=lambda *a: None)
    assert ran == []


def test_pin_window_start_is_kept_inside_the_clip(monkeypatch, gen_env):
    root = str(gen_env.tmp)
    monkeypatch.setattr(stages, '_qc_clip', lambda p, h: (p, dict(score=0.1, fail=False, reasons=[], frames=60)))
    monkeypatch.setattr(bridge, 'run_gen', _judge({}))
    need = 49                                           # 2 s x 24 fps + 1
    for w, want in (([6, 55], 6), ([30, 79], 60 - need)):   # the second is clamped: the span stays in the clip
        yaml.safe_dump({'clips': {'s1': {'seed': 7, 'window': w}}}, open(picks.path(root), 'w'))
        monkeypatch.setattr(k6, 'clips', FakeClips(gen_env.tmp, [['b1.mp4']]))
        spec = _spec(root, [_shot('s1')])
        stages.generate(spec, ['short'], log=lambda *a: None)
        assert spec['shots'][0]['gen']['_take']['window'] == [want, want + need]
        assert spec['shots'][0]['layers'][0]['start'] == pytest.approx(want / 24)


def test_take_records_the_clip_fps_and_the_lowered_speed(monkeypatch, gen_env):
    """A 16 fps clip (wan22) with 30 frames covers 1.875 s of a 2 s shot: speed 1 -> 0.9375. vf plan's finish probe
    reads both from the take (tests/test_hw.py)."""
    def clips16(jobs, log=print, on_clip=None, errors=None):
        p = os.path.join(str(gen_env.tmp), 'w16.mp4')
        open(p, 'w').close()
        return [(p, 16) for _ in jobs]
    monkeypatch.setattr(k6, 'clips', clips16)
    monkeypatch.setattr(stages, '_qc_clip', lambda p, h: (p, dict(score=0.1, fail=False, reasons=[], frames=30)))
    monkeypatch.setattr(bridge, 'run_gen', _judge({}))
    spec = _spec(gen_env.tmp, [_shot('s1')])
    stages.generate(spec, ['short'], log=lambda *a: None)
    take = spec['shots'][0]['gen']['_take']
    assert take['fps'] == 16 and take['speed'] == pytest.approx(0.9375)


@pytest.mark.parametrize('body', [{'clips': ['s1', 1001]}, {'reject': 's1'}, {'clips': 3, 'reject': [1, 2]},
                                  {'heal': ['s1'], 'keyframes': ['s1']}])
def test_malformed_picks_sections_are_ignored(monkeypatch, gen_env, body, capsys):
    root = os.path.join(str(gen_env.tmp), 'ep01')
    os.makedirs(root)
    yaml.safe_dump(body, open(picks.path(root), 'w'))
    assert picks.clip_pins(root) == {} and picks.rejected(root) == {} and picks.section(root, 'heal') == {}
    assert 'ignored' in capsys.readouterr().out
    picks.apply_keyframes(dict(root=root, shots=[]))
    _, take, _ = _build(monkeypatch, gen_env, root, [['a0.mp4'], ['a1.mp4']], SC, JF)   # builds as without picks
    assert take['seed'] == 1 and 'pinned' not in take
    assert _hist_of(root) == []                                                        # vf tune does not crash
    assert tune.main([os.path.dirname(root)]) == 0
    assert picks.main([root, 'clip', 's1', '1']) == 0 and picks.clip_pins(root)['s1']['seed'] == 1


def test_auto_pins_are_not_picks(tmp_path):
    """the pins `vf cut` writes (auto: true) teach nothing; a `vf pick clip` on that shot replaces it and counts"""
    sd = str(tmp_path)
    for k in range(8):
        _episode(sd, f'ep{k:02d}', {'s1': [_cand(1, 1.0), _cand(1001, 6.0, judge='fail')]},
                 clips={'s1': {'seed': 1, 'engine': 'k6', 'auto': True}})
    assert tune.history(sd) == [] and not tune.learn(sd)['ready']
    root = os.path.join(sd, 'ep00')
    assert picks.main([root, 'clip', 's1', '1001']) == 0
    assert [(x[1], x[3]['seed']) for x in tune.history(sd)] == [('s1', 1001)]


@pytest.mark.parametrize('body', [[1, 2], dict(s1=dict(candidates=[1, 'x', dict(seed=1)])), dict(s1=dict(candidates=3)),
                                  'text'])
def test_malformed_clip_qc_json_is_no_evidence(tmp_path, body):
    (tmp_path / 'out').mkdir()
    (tmp_path / 'out' / 'clip_qc.json').write_text(json.dumps(body))
    got = tune._candidates(str(tmp_path))
    assert all(isinstance(c, dict) for v in got.values() for c in v)


# ---------------------------------------------------------------- caching C1: earlier candidate takes stay in the manifest
def test_candidate_raw_paths_are_cache_relative(tmp_path, monkeypatch):
    from vf import fhash
    monkeypatch.setattr(fhash, 'CACHE_ROOT', str(tmp_path / 'cache'))
    assert stages._raw_rec(str(tmp_path / 'cache' / 'k6' / 'a.mp4')) == {'raw': 'k6/a.mp4'}
    assert stages._raw_rec(str(tmp_path / 'elsewhere' / 'a.mp4')) == {}


def test_carried_candidates_are_touched_only_inside_the_cache(tmp_path, monkeypatch):
    from vf import fhash, memo
    cache = tmp_path / 'cache'
    (cache / 'k6').mkdir(parents=True)
    (cache / 'k6' / 'a.mp4').write_bytes(b'x')
    (tmp_path / 'out.mp4').write_bytes(b'x')
    monkeypatch.setattr(fhash, 'CACHE_ROOT', str(cache))
    monkeypatch.setattr(memo, 'TOUCHED', set())
    got = []
    monkeypatch.setattr(memo, 'touch', lambda p: got.append(os.path.abspath(p)))
    for raw in ('k6/a.mp4', '../out.mp4', str(tmp_path / 'out.mp4'), 'C:/x.mp4', 'k6/missing.mp4', None, 3):
        stages._touch_raw({'raw': raw})
    stages._touch_raw({})
    assert got == [os.path.abspath(str(cache / 'k6' / 'a.mp4'))]


def test_earlier_candidates_are_touched_when_carried_forward(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(stages, '_touch_raw', lambda c: seen.append(c['seed']))
    prev = [dict(seed=1, engine='k6', fp='F', raw='k6/1.mp4'), dict(seed=2, engine='k6', fp='OLD', raw='k6/2.mp4'),
            dict(seed=3, engine='k6', fp='F', raw='k6/3.mp4')]
    take = dict(out='x', qc={})
    cands = [dict(take=take, rec=dict(seed=3, engine='k6', fp='F'))]
    out = stages._candidates({}, dict(id='s', gen={}), cands, take, [], 'F', prev)
    assert seen == [1] and [c['seed'] for c in out] == [1, 3]   # 2: other inputs (dropped); 3: made again now


# ---------------------------------------------------------------- learning from past takes (caching-lessons L)
def _hist(sd, ep, rows):
    d = sd / ep / 'out'
    d.mkdir(parents=True, exist_ok=True)
    (sd / ep / 'episode.yaml').write_text('shots: []')
    with open(d / tune.HISTORY, 'a') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')


def _take(shot, seed, motion, smart=(), fail=False, engine='k6', fp='F', info=(), cast_fail=False):
    return dict(shot=shot, fp=fp, seed=seed, engine=engine, smart=sorted(set(smart) | set(info)), warn=sorted(smart),
                fail=fail, judge='pass', cast_fail=cast_fail, words=tune.words(motion))


def _spin_series(tmp_path, n_bad=4):
    sd = tmp_path / 'ser'
    rows = [_take('a', i, 'the wheel spins', smart={'camera_move'}) for i in range(n_bad // 2)]
    rows += [_take('b', i, 'a top spins', smart={'camera_move'}) for i in range(n_bad - n_bad // 2)]
    rows += [_take(f'c{i}', 1, 'steam rises') for i in range(6)]
    _hist(sd, 'ep01', rows)
    return sd


def test_words_are_learned_with_evidence(tmp_path):
    lt = tune.learn_takes(str(_spin_series(tmp_path)))
    assert lt['words'] == [dict(word='spins', cls='camera_move', fail=4, takes=4, shots=2)]
    assert lt['takes'] == 10 and lt['reroll'] == {'k6': 0.05}   # warn notes are no re-roll: none failed (floor)


def test_three_takes_are_no_lesson_and_one_shot_is_not_enough(tmp_path):
    assert tune.learn_takes(str(_spin_series(tmp_path, n_bad=3)))['words'] == []
    sd = tmp_path / 'one'
    _hist(sd, 'ep01', [_take('a', i, 'it spins', smart={'camera_move'}) for i in range(5)] +
          [_take(f'c{i}', 1, 'steam rises') for i in range(6)])
    assert tune.learn_takes(str(sd))['words'] == []


def test_history_order_does_not_matter_and_the_last_line_wins(tmp_path):
    a, b = tmp_path / 'a', tmp_path / 'b'
    rows = [_take('a', i, 'it spins', smart={'camera_move'}) for i in range(3)] + \
           [_take('b', i, 'it spins', smart={'camera_move'}) for i in range(3)] + [_take('c', 1, 'x')]
    _hist(a, 'ep01', rows)
    _hist(b, 'ep01', rows[::-1])
    assert tune.learn_takes(str(a)) == tune.learn_takes(str(b))
    _hist(a, 'ep01', [dict(r, smart=[]) for r in rows])   # a later build: the same takes measured clean
    assert tune.learn_takes(str(a))['words'] == []


def test_record_appends_each_take_once(tmp_path):
    spec = dict(root=str(tmp_path), shots=[dict(id='s', gen=dict(motion='The wheel spins', _take=dict(candidates=[
        dict(seed=1, engine='k6', fp='F', smart=['camera_move'], fail=False, judge='pass'), 'junk'])))])
    assert tune.record(spec) == 1 and tune.record(spec) == 0
    spec['shots'][0]['gen']['_take']['candidates'][0]['fail'] = True
    assert tune.record(spec) == 1
    rows = tune._read(str(tmp_path / 'out' / tune.HISTORY))
    assert [r['fail'] for r in rows] == [False, True] and rows[0]['words'] == ['wheel', 'spins']


def test_reroll_rate_needs_five_shots_and_is_clamped(tmp_path):
    sd = tmp_path / 'ser'
    _hist(sd, 'ep01', [_take(f's{i}', 1, 'x', fail=True) for i in range(4)])
    assert tune.learn_takes(str(sd))['reroll'] == {}
    _hist(sd, 'ep01', [_take('s9', 1, 'x', fail=True)])
    assert tune.learn_takes(str(sd))['reroll'] == {'k6': 0.9}


def test_apply_writes_words_without_picks_and_load_validates(tmp_path, capsys):
    sd = _spin_series(tmp_path)
    assert tune.main([str(sd), '--apply']) == 0
    assert tune.lessons(str(sd))[0]['word'] == 'spins' and tune.fail_rate(str(sd), 'k6') == 0.05
    d = yaml.safe_load(open(tune.path(str(sd))))
    assert 'weights' not in d and 'ladder' not in d   # picks-gated sections stay out below MIN_PICKS
    d['words'] = [dict(word='x', cls='qc', fail='3', takes=4, shots=2), 'junk']
    d['reroll'] = dict(k6=7, fast=True)
    yaml.safe_dump(d, open(tune.path(str(sd)), 'w'))
    assert tune.lessons(str(sd)) == [] and tune.fail_rate(str(sd), 'k6') == 0.9 and tune.fail_rate(str(sd), 'fast') is None


def test_lint_warns_with_the_evidence(tmp_path):
    from vf import lint as L
    sd = _spin_series(tmp_path)
    tune.main([str(sd), '--apply'])
    shot = dict(id='s1', dur=3.0, start=0, gen=dict(_image='/x/k.png', motion='The fan spins.'))
    spec = dict(style=None, series={'name': 't'}, series_dir=str(sd), gen={}, shots=[shot], dialogue=[], duration=3)
    hits = [m for lvl, w, m in L.lint(spec, ()) if w == 's1' and lvl == 'warn' and m.startswith('tuning:')]
    assert hits == ["tuning: 'spins' -> camera_move in 4/4 earlier takes over 2 shots of this series: restage or "
                    "reword it (vf tune learned it)"]
    shot['gen']['motion'] = 'The fan turns.'
    assert not [m for lvl, w, m in L.lint(spec, ()) if m.startswith('tuning:')]


def test_lint_leaves_built_in_words_to_their_rule(tmp_path):
    from vf import lint as L
    sd = tmp_path / 'ser'
    sd.mkdir()
    yaml.safe_dump(dict(words=[dict(word='pans', cls='camera_move', fail=5, takes=5, shots=3)]),
                   open(tune.path(str(sd)), 'w'))
    shot = dict(id='s1', dur=3.0, start=0, gen=dict(_image='/x/k.png', motion='It pans left.'))
    spec = dict(style=None, series={'name': 't'}, series_dir=str(sd), gen={}, shots=[shot], dialogue=[], duration=3)
    msgs = [m for _, w, m in L.lint(spec, ()) if w == 's1']
    assert any('camera move' in m for m in msgs) and not any(m.startswith('tuning:') for m in msgs)


def test_archive_merges_the_take_history(tmp_path):
    from vf.archive import _merge_history
    src, dst = tmp_path / 'out.jsonl', tmp_path / 'arch.jsonl'
    dst.write_text('{"a": 1}\n')
    src.write_text('{"a": 1}\n{"b": 2}\n\n')
    _merge_history(str(src), str(dst))
    _merge_history(str(src), str(dst))
    assert dst.read_text() == '{"a": 1}\n{"b": 2}\n'


def test_archive_keeps_a_verdict_that_flips_back(tmp_path):
    """review 12: A, B, then A again: a fresh clone (archive only) must learn A, as the machine with out/ does"""
    from vf.archive import _merge_history
    sd = tmp_path / 'ser'
    ep = sd / 'ep01'
    (ep / 'out').mkdir(parents=True)
    (ep / 'archive').mkdir()
    (ep / 'episode.yaml').write_text('shots: []')
    A = _take('s1', 1, 'steam rises')
    B = dict(A, fail=True)
    out, arc = ep / 'out' / tune.HISTORY, ep / 'archive' / tune.HISTORY
    line = lambda r: json.dumps(r, sort_keys=True) + '\n'
    out.write_text(line(A) + line(B))
    _merge_history(str(out), str(arc))
    with open(out, 'a') as f:
        f.write(line(A))
    _merge_history(str(out), str(arc))
    full = tune._history_rows(str(sd))
    import shutil
    shutil.rmtree(ep / 'out')
    assert [r['fail'] for r in tune._history_rows(str(sd))] == [r['fail'] for r in full] == [False]


def test_info_notes_teach_nothing_and_cast_rerolls_count(tmp_path):
    """review 11: an info note never acts, so it is no failure; a cast-gate re-roll is one"""
    sd = tmp_path / 'ser'
    _hist(sd, 'ep01', [_take(f's{i}', 1, 'the wheel spins', info={'frozen'}) for i in range(6)])
    lt = tune.learn_takes(str(sd))
    assert lt['words'] == [] and lt['reroll'] == {'k6': 0.05}
    _hist(sd, 'ep01', [_take(f's{i}', 2, 'x', cast_fail=True) for i in range(3)])
    assert tune.learn_takes(str(sd))['reroll'] == {'k6': 0.333}   # 3 of 9 takes re-rolled


# ---------------------------------------------------------------- review 11
def test_numeric_shot_ids_keep_their_pins(monkeypatch, gen_env):
    """a yaml `id: 3` is an int; picks.yaml keys are strings: the pin must still be found"""
    root = str(gen_env.tmp)
    monkeypatch.setattr(stages, '_qc_clip', lambda p, h: (p, dict(score=0.1, fail=False, reasons=[], frames=60)))
    monkeypatch.setattr(bridge, 'run_gen', _judge({}))
    yaml.safe_dump({'clips': {'3': {'seed': 7, 'window': [6, 55]}}}, open(picks.path(root), 'w'))
    fc = FakeClips(gen_env.tmp, [['b1.mp4']])
    monkeypatch.setattr(k6, 'clips', fc)
    spec = _spec(root, [_shot(3)])
    stages.generate(spec, ['short'], log=lambda *a: None)
    t = spec['shots'][0]['gen']['_take']
    assert fc.batches == [[7]] and t['window'][0] == 6 and t.get('pinned')


def test_pick_of_the_kept_take_keeps_its_window(tmp_path):
    (tmp_path / 'episode.yaml').write_text('shots: [{id: s1, dur: 1, gen: {motion: x}}]\n')
    (tmp_path / 'out').mkdir()
    (tmp_path / 'out' / 'clip_qc.json').write_text(json.dumps(dict(s1=dict(
        seed=1001, engine='k6', fp='F', window=[17, 30], candidates=[dict(seed=1001, engine='k6', fp='F')]))))
    assert picks.main([str(tmp_path), 'clip', 's1', '1001']) == 0
    assert picks.clip_pins(str(tmp_path))['s1']['window'] == [17, 30]
    assert picks.main([str(tmp_path), 'clip', 's1', '1001', '--window', '4', '17']) == 0   # yours wins
    assert picks.clip_pins(str(tmp_path))['s1']['window'] == [4, 17]
    assert picks.main([str(tmp_path), 'clip', 's1', '7']) == 0                           # another take: no window
    assert 'window' not in picks.load(str(tmp_path))['clips']['s1']


def test_archive_after_out_was_cleared_does_not_duplicate(tmp_path):
    """review 13: [a, b] archived, out/ cleared, then [x, y] and [x, y, z] archived: a, b, x, y, z"""
    from vf.archive import _merge_history
    src, dst = tmp_path / 'out.jsonl', tmp_path / 'arch.jsonl'
    for body in ('a\nb\n', 'x\ny\n', 'x\ny\nz\n', 'x\ny\nz\n'):
        src.write_text(body)
        _merge_history(str(src), str(dst))
    assert dst.read_text().split() == ['a', 'b', 'x', 'y', 'z']


def test_check_handles_numeric_shot_ids(tmp_path):
    from vf import checks
    (tmp_path / 'out').mkdir()
    y = tmp_path / 'episode.yaml'
    y.write_text(yaml.safe_dump(dict(shots=[dict(id=1, dur=1, gen={'motion': 'x'}), dict(id=2, dur=1, gen={'motion': 'y'})])))
    (tmp_path / 'out' / 'timeline.json').write_text(json.dumps([dict(id=1, start=0, dur=1.5), dict(id=2, start=1.5, dur=1)]))
    sh = checks.shots_of(str(y))
    assert [s['id'] for s in sh] == ['1', '2'] and sh[1]['start'] == 1.5   # the timeline still applies
    assert set(checks.scenes(sh)) == {'1', '2'} and f"{sh[0]['id']:14s}"
