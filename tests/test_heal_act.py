"""Smart harness P4: the cheap heal rungs (R0 trim, R1 lock / colour_hold / deflicker, R2 resynth, R3 regrade) act
only in act mode; report mode and VF_HEAL=off build exactly as before; picks.yaml pins and overrides win; a fixed
cost table and a per-build budget bound the work. CPU only, synthetic clips from tests/test_smartqc.py."""
import json, os, shutil, sys

import cv2
import numpy as np
import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from vf import clipqc, heal, k6, picks, stages  # noqa: E402
from vf.gen import bridge  # noqa: E402
from tests.test_generation import _judge, _spec, gen_env  # noqa: E402,F401
from tests import test_smartqc as sq  # noqa: E402

HINTS = dict(people=False, motion=True, skip_start=0)


@pytest.fixture(scope='module')
def lab(tmp_path_factory):
    """the defect clips the cheap rungs fix (+ a clean control), their keyframes and QC reports"""
    tmp = tmp_path_factory.mktemp('healact')
    T = sq._texture()
    ramp = lambda i: i / (sq.N - 1)
    base = [sq._subject(sq._view(T), i) for i in range(sq.N)]
    c = dict(clean=base,
             pan=[sq._subject(sq._view(T, tx=-0.04 * sq.W * ramp(i)), i) for i in range(sq.N)],
             roll=[sq._subject(sq._view(T, rot=1.3 * ramp(i)), i) for i in range(sq.N)],
             zoom=[sq._subject(sq._view(T, s=np.exp(0.05 * ramp(i))), i) for i in range(sq.N)],
             colour_ramp=[sq._shift_lab(f, db=10 * ramp(i)) for i, f in enumerate(base)],
             pump=[f * (1 + 0.06 * np.sin(2 * np.pi * i / 5)) for i, f in enumerate(base)],
             dip=[f * (0.65 if 12 <= i <= 15 else 1.0) for i, f in enumerate(base)])
    clips = {k: sq._write(tmp / f'{k}.mp4', v) for k, v in c.items()}
    key = str(tmp / 'key.png')
    cv2.imwrite(key, np.clip(sq._view(T), 0, 255).astype(np.uint8))
    off = str(tmp / 'key_off.png')
    cv2.imwrite(off, sq._shift_lab(sq._view(T), da=6, db=8).astype(np.uint8))
    return dict(clips=clips, key=key, off=off, tmp=tmp, rep={k: clipqc.analyze(p, dict(people=False)) for k, p in clips.items()})


def _notes(clip, key, hints=HINTS):
    return clipqc.verdict_extra(clipqc.measure_extra(clip, key), hints)


# ---------------------------------------------------------------- decide_cheap (pure)
def _n(cls, sev='warn'):
    return dict(cls=cls, severity=sev, evidence=dict(why=cls))


CTX = dict(gpu=False, allow_dip=False, lock_crop=0.03, platelock=False, trimmed=set(), grade_set=False, finish=True)


@pytest.mark.parametrize('cls,ctx,action', [
    ('camera_move', {}, 'lock'),
    ('doubled_move', {}, 'lock'),
    ('camera_move', dict(lock_crop=0.051), None),         # more crop than the 5 % cap
    ('camera_move', dict(lock_crop=None), None),
    ('camera_move', dict(platelock=True), None),
    ('colour_drift', {}, 'colour_hold'),
    ('luma_pump', {}, 'deflicker'),
    ('luma_dip', {}, 'deflicker'),
    ('luma_dip', dict(allow_dip=True), None),             # declared dip / flash / flicker
    ('luma_pump', dict(allow_dip=True), None),
    ('luma_dip', dict(trimmed={'luma_dip'}), 'trim'),     # R0: the window leaves it out
    ('smear', {}, 'resynth'),
    ('colour_ref', {}, 'regrade'),
    ('colour_ref', dict(grade_set=True), None),           # the episode's own grade: reference wins
    ('colour_ref', dict(finish=False), None),
    ('wobble', {}, None), ('no_motion', {}, None), ('identity_drift', {}, None),   # P5 rungs
])
def test_decide_cheap_table(cls, ctx, action):
    acts, skipped = heal.decide_cheap([_n(cls)], dict(CTX, **ctx), heal.Budget(600))
    assert [a['action'] for a in acts] == ([action] if action else [])
    if action:
        a = acts[0]
        assert a['rung'] == heal.RUNGS[action] and a['why'] and a['est_cost_s'] == (
            0 if action == 'trim' else heal.COST['cpu']['regrade' if action == 'regrade' else
                                                     'resynth' if action == 'resynth' else 'repair'])
    else:
        assert len(skipped) == 1 and skipped[0]['cls'] == cls and skipped[0]['why']


def test_info_notes_do_not_act_and_deny():
    assert heal.decide_cheap([_n('camera_move', 'info')], CTX, heal.Budget(600))[0] == []
    for deny in (['lock'], ['R1']):
        acts, sk = heal.decide_cheap([_n('camera_move'), _n('colour_ref')], CTX, heal.Budget(600), deny)
        assert [a['action'] for a in acts] == ['regrade'] and 'denied' in sk[0]['why']


def test_budget_and_one_repair_cost():
    b = heal.Budget(5)   # every R1 action rides in one repair plan: paid once
    acts, sk = heal.decide_cheap([_n('camera_move'), _n('colour_drift'), _n('luma_pump')], CTX, b)
    assert [a['action'] for a in acts] == ['lock', 'colour_hold', 'deflicker'] and b.left == 0 and not sk
    acts, sk = heal.decide_cheap([_n('camera_move')], CTX, heal.Budget(4))
    assert acts == [] and 'heal budget' in sk[0]['why']
    b = heal.Budget(10)   # GPU regrade costs 30 s
    acts, sk = heal.decide_cheap([_n('colour_drift'), _n('colour_ref')], dict(CTX, gpu=True), b)
    assert [a['action'] for a in acts] == ['colour_hold'] and 'regrade needs ~30 s' in sk[0]['why'] and b.left == 5


def test_at_most_four_actions():
    acts, sk = heal.decide_cheap([_n('camera_move'), _n('colour_drift'), _n('luma_pump'), _n('smear'),
                                  _n('colour_ref')], CTX, heal.Budget(600))
    assert len(acts) == 4 and 'more than 4' in sk[0]['why']


def test_settings_precedence(monkeypatch):
    monkeypatch.delenv('VF_HEAL', raising=False)
    s = dict(id='s1', gen=dict(heal=dict(deny=['lock'])))
    assert heal.settings(dict(gen={}), s) == ('report', dict(deny=['lock']))
    ep = dict(gen=dict(heal=dict(mode='act', budget_s=100)))
    assert heal.settings(ep, s)[0] == 'act'
    assert heal.settings(ep, dict(id='s1', gen=dict(heal=False)))[0] == 'off'    # YAML `heal: off`
    assert heal.settings(ep, s, False)[0] == 'off'                               # picks `heal: {s1: off}`
    m, cfg = heal.settings(ep, s, dict(mode='report', deny=['R3']))
    assert m == 'report' and cfg['deny'] == ['lock', 'R3']
    monkeypatch.setenv('VF_HEAL', 'off')                                         # the series setting wins (owner)
    assert heal.settings(ep, s)[0] == 'act' and heal.settings(ep, s, dict(mode='report'))[0] == 'report'
    assert heal.settings(dict(gen={}), s)[0] == 'off'                            # VF_HEAL: the default without one
    monkeypatch.setenv('VF_HEAL', 'act')
    assert heal.settings(dict(gen={}), s)[0] == 'act'
    assert heal.settings(dict(gen={}), dict(id='s1', gen=dict(heal=False)))[0] == 'off'


def test_budget_sources(monkeypatch):
    from vf import hw
    monkeypatch.delenv('VF_HEAL_BUDGET_S', raising=False)
    monkeypatch.setattr(hw, 'tier', lambda spec=None, p=None: (_ for _ in ()).throw(RuntimeError('no probe')))
    assert heal.budget({}, True).total == 900 and heal.budget({}, False).total == 600   # no tier: the fixed budget
    assert heal.budget(dict(gen=dict(heal=dict(budget_s=50))), True).total == 50
    monkeypatch.setenv('VF_HEAL_BUDGET_S', '7')
    assert heal.budget(dict(gen=dict(heal=dict(budget_s=50))), True).total == 50   # the series setting wins
    assert heal.budget({}, True).total == 7


# ---------------------------------------------------------------- the repairs end below threshold
@pytest.mark.parametrize('name,action,cls', [('pan', 'lock', 'camera_move'), ('roll', 'lock', 'camera_move'),
                                             ('colour_ramp', 'colour_hold', 'colour_drift'),
                                             ('pump', 'deflicker', 'luma_pump'), ('dip', 'deflicker', 'luma_dip')])
def test_repair_clears_the_defect(lab, name, action, cls):
    clip, rep = lab['clips'][name], lab['rep'][name]
    assert cls in {n['cls'] for n in _notes(clip, lab['key'])}
    if action == 'lock':
        assert clipqc.lock_crop(rep) <= heal.LOCK_CAP
    fixed = clipqc.heal_repair(clip, rep, [dict(action=action)], 0, heal.LOCK_CAP)
    assert fixed != clip and os.path.exists(fixed)
    left = _notes(fixed, lab['key'])
    assert cls not in {n['cls'] for n in left}, left
    assert not [n for n in left if n['cls'] == 'colour_ref']   # no repair moves the colour off the keyframe


def test_zoom_needs_more_than_the_crop_cap(lab):
    assert clipqc.lock_crop(lab['rep']['zoom']) > heal.LOCK_CAP
    assert clipqc.lock_crop(lab['rep']['clean']) < 0.005
    assert clipqc.lock_crop(dict(frames=3)) is None


def test_repair_keys(lab, monkeypatch):
    """repair() plans keep their exact keys; each heal action set is its own plan (own cache key)."""
    seen = []
    orig = clipqc._repair
    monkeypatch.setattr(clipqc, '_repair', lambda p, plan, *a, **k: seen.append(plan) or orig(p, plan, *a, **k))
    clipqc.repair(lab['clips']['dip'], lab['rep']['dip'], dict(locked=True, people=False))   # stabilises
    clip, rep = lab['clips']['pan'], lab['rep']['pan']
    assert set(seen[-1]) == {'smears', 'stab', 'path', 'scale', 'work'}
    assert clipqc.heal_repair(clip, rep, [dict(action='trim'), dict(action='regrade')]) == clip   # nothing to repair
    outs = {a: clipqc.heal_repair(clip, rep, [dict(action=a)]) for a in ('lock', 'deflicker', 'colour_hold')}
    assert len(set(outs.values())) == 3
    assert [set(p) - {'smears', 'stab', 'path', 'scale', 'work'} for p in seen[1:]] == \
        [{'lock'}, {'deflicker'}, {'colour_hold'}]


def test_heal_frames_locate_the_dip(lab):
    fr = clipqc.heal_frames(clipqc.measure_extra(lab['clips']['dip'], lab['key']))
    assert fr['luma_dip'] and set(fr['luma_dip']) <= set(range(12, 16))
    assert clipqc.heal_frames(clipqc.measure_extra(lab['clips']['clean'], lab['key'])) == {}


def test_colour_restore_moves_toward_the_keyframe(lab, tmp_path, monkeypatch):
    """R3 is k6._grade toward the keyframe (a, b only): the clip ends closer to the keyframe colour."""
    monkeypatch.setattr(k6, '_nvidia', lambda: False)   # libx264 lossless on the CPU
    out = str(tmp_path / 'graded.mp4')
    k6._grade(lab['clips']['clean'], out, lab['off'], heal.STRENGTH)
    de = lambda c: clipqc.verdict_extra(clipqc.measure_extra(c, lab['off']), HINTS, th=dict(colour_ref_de=0))[0][
        'evidence']['de']
    assert de(out) < de(lab['clips']['clean']) - 3


# ---------------------------------------------------------------- generate: report vs act, pins, overrides
@pytest.fixture
def build(monkeypatch, gen_env, lab):
    """generate() over real synthetic clips: shot image <name>.png -> clip <name>.mp4 (a fresh copy per seed)."""
    tmp = gen_env.tmp
    fin = []

    def clips(jobs, log=print, on_clip=None, errors=None):
        out = []
        for j in jobs:
            k = os.path.splitext(os.path.basename(j['image']))[0]
            p = str(tmp / f"{k}_{j['seed']}.mp4")
            shutil.copyfile(lab['clips'][k], p)
            out.append((p, 24))
        return out
    monkeypatch.setattr(k6, 'clips', clips)
    monkeypatch.setattr(k6, 'finish', lambda clip, fps, ft, **kw: fin.append(
        (clip, {k: v for k, v in kw.items() if k != 'log'})) or clip + '.fin')
    monkeypatch.setattr(bridge, 'run_gen', _judge({}))
    monkeypatch.delenv('VF_HEAL', raising=False)

    def run(names, durs=None, ep_gen=None, picked=None, keys=None, **shot_gen):
        fin.clear()
        shots = []
        for i, k in enumerate(names):
            img = str(tmp / f'{k}.png')
            shutil.copyfile((keys or {}).get(k, lab['key']), img)
            g = dict(dict(_image=img, motion='steam rises', profile='k6'), **shot_gen.get(k, {}))
            shots.append(dict(id=f's{i}', dur=(durs or {}).get(k, 2.0), start=0, gen=g))
        if picked:
            (tmp / 'picks.yaml').write_text(yaml.safe_dump(picked))
        elif (tmp / 'picks.yaml').exists():
            (tmp / 'picks.yaml').unlink()
        spec = _spec(tmp, shots, gen=dict({'judge': True}, **(ep_gen or {})))
        logs = []
        stages.generate(spec, ['short'], log=logs.append, retries=1)
        h = json.load(open(os.path.join(str(tmp), 'out', 'heal.json'), encoding='utf-8'))
        return spec, h, list(fin), logs
    return run


ACT = dict(heal=dict(mode='act'))
# the HEAD (P2) decisions of this build: report mode and VF_HEAL=off must give exactly these
HEAD_ROWS = [('s0', 0, 1, 'keep'), ('s1', 0, 1, 'reroll'), ('s2', 0, 1, 'keep'), ('s1', 1, 1001, 'keep')]


@pytest.mark.parametrize('env', [None, 'report', 'off'])
def test_report_and_off_build_as_before(build, lab, monkeypatch, env):
    if env:
        monkeypatch.setenv('VF_HEAL', env)
    spec, h, fin, logs = build(['pan', 'dip', 'clean'], durs=dict(clean=0.5), keys=dict(clean=lab['off']),
                               ep_gen=None)
    assert [(e['shot'], e['attempt'], e['seed'], e['action']) for e in h['decisions']] == HEAD_ROWS
    for e in h['decisions']:
        assert set(e) == {'shot', 'attempt', 'seed', 'classes', 'action', 'why', 'scores'}
    assert [(os.path.basename(c), kw) for c, kw in fin] == [
        (f'{k}_1.mp4', dict(portrait=True, lipsync=None, expo=0.36, grade=None)) for k in ('pan', 'dip', 'clean')]
    assert not any('heal' in s['gen']['_take'] for s in spec['shots'])
    assert [s['gen']['_take']['window'] for s in spec['shots']] == [[0, 49], [0, 49], [4, 17]]
    assert all('report only' in l for l in logs if ': note (' in l)


def test_act_mode_heals(build, lab):
    spec, h, fin, logs = build(['pan', 'dip', 'clean'], durs=dict(clean=0.5), keys=dict(clean=lab['off']),
                               ep_gen=ACT)
    assert [(e['shot'], e['attempt'], e['seed'], e['action']) for e in h['decisions'] if 'rung' not in e] == HEAD_ROWS
    act = [e for e in h['decisions'] if e.get('mode') == 'act']
    assert h['mode'] == 'act'
    assert all({'rung', 'est_cost_s', 'why'} <= set(e) for e in act)
    got = {(e['shot'], e['action'], e['classes'][0]): e for e in act}
    assert got[('s0', 'lock', 'camera_move')]['result'] == 'fixed'
    assert got[('s1', 'deflicker', 'luma_dip')]['rung'] == 'R1'
    assert got[('s2', 'regrade', 'colour_ref')]['rung'] == 'R3'
    take0 = spec['shots'][0]['gen']['_take']
    assert take0['clip'] != take0['raw'] and not take0['smart'] and take0['heal'][0]['action'] == 'lock'
    assert fin[0][0] == take0['clip'] and fin[0][1]['grade'] is None
    assert fin[2][1]['grade'] == dict(ref=spec['shots'][2]['gen']['_image'], strength=0.5)   # the keyframe, 0.5
    assert any('heal R1 lock' in l for l in logs)


def test_act_trims_before_repairing_and_respects_allow_dip(build):
    # 13 frames: a window after the dip exists (the pumping the dip also reads as is denied, so only R0 acts)
    spec, h, fin, _ = build(['dip'], durs=dict(dip=0.5), ep_gen=dict(heal=dict(mode='act', deny=['deflicker', 'R2'])))
    act = [e for e in h['decisions'] if e.get('mode') == 'act']
    assert ('trim', 'luma_dip') in {(e['action'], e['classes'][0]) for e in act}
    assert 'deflicker' not in {e['action'] for e in act if e['classes'][0] == 'luma_dip'}
    a = spec['shots'][0]['gen']['_take']['window'][0]
    assert a >= 16 and spec['shots'][0]['layers'][0]['start'] == a / 24   # the window starts after the dip
    spec, h, _, _ = build(['dip'], ep_gen=ACT, dip=dict(light='flicker'))
    assert not [e for e in h['decisions'] if e.get('action') == 'deflicker']


def test_pins_win(build):
    pin = dict(clips=dict(s0=dict(seed=1001, engine='k6', window=[6, 55])))
    spec, h, fin, logs = build(['dip'], durs=dict(dip=0.5), ep_gen=ACT, picked=pin)
    rows = [(e['shot'], e['attempt'], e['seed'], e['action']) for e in h['decisions']]
    assert rows == [('s0', 0, 1001, 'keep')]   # the pinned seed, QC fail kept: no re-roll and no heal action
    t = spec['shots'][0]['gen']['_take']
    assert t['seed'] == 1001 and t['window'][0] == 6 and 'heal' not in t
    assert spec['shots'][0]['layers'][0]['start'] == 6 / 24
    assert any('pinned take' in l for l in logs)
    stale = dict(clips=dict(s0=dict(seed=1001, engine='ltx')))   # made on another engine: ignored
    spec, h, _, logs = build(['dip'], picked=stale)
    assert h['decisions'][0]['seed'] == 1 and any('clip pin ignored' in l for l in logs)


def test_picks_heal_override_and_budget(build):
    _, h, _, _ = build(['pan'], ep_gen=ACT, picked=dict(heal=dict(s0=False)))
    assert not [e for e in h['decisions'] if e.get('mode') == 'act']
    _, h, _, _ = build(['pan'], ep_gen=ACT, picked=dict(heal=dict(s0=dict(deny=['lock']))))
    assert [e['why'] for e in h['decisions'] if e.get('mode') == 'act'] == ['lock denied (heal.deny)']
    _, h, _, _ = build(['pan'], ep_gen=dict(heal=dict(mode='act', budget_s=1)))
    assert 'heal budget' in [e for e in h['decisions'] if e.get('mode') == 'act'][0]['why']
    _, h, _, _ = build(['pan'], ep_gen=ACT, pan=dict(retries=0))   # an approved take is never changed
    assert not [e for e in h['decisions'] if e.get('mode') == 'act']


def test_cut_pins_released_takes(tmp_path):
    (tmp_path / 'out').mkdir()
    takes = dict(s0=dict(seed=1001, engine='k6', window=[4, 53], clip='x'), s1=dict(still=True, image='k.png'),
                 s2=dict(seed=1, engine='k6', window=[0, 20]))
    (tmp_path / 'out' / 'clip_qc.json').write_text(json.dumps(takes))
    (tmp_path / 'picks.yaml').write_text(yaml.safe_dump(dict(clips=dict(s2=dict(seed=7)))))
    assert picks.pin_takes(str(tmp_path), log=lambda *a: None) == ['s0']
    d = picks.load(str(tmp_path))
    assert d['clips'] == dict(s0=dict(seed=1001, engine='k6', window=[4, 53], auto=True),
                              s2=dict(seed=7))   # a user pin stays
    assert picks.pin_takes(str(tmp_path), log=lambda *a: None) == []


def test_pick_clip_cli(tmp_path):
    (tmp_path / 'episode.yaml').write_text('shots: [{id: s3, dur: 1, gen: {motion: x}}]\n')
    assert picks.main([str(tmp_path), 'clip', 's3', '1001']) == 0
    assert picks.load(str(tmp_path))['clips'] == dict(s3=dict(seed=1001))
    assert picks.main([str(tmp_path), 'clip', 's3', '--clear']) == 0
    assert not os.path.exists(tmp_path / 'picks.yaml')


def test_learned_ladder_orders_the_cheap_rungs():
    notes = [_n('camera_move'), _n('colour_drift'), _n('luma_pump'), _n('smear'), _n('colour_ref')]
    acts, sk = heal.decide_cheap(notes, CTX, heal.Budget(600), ladder=['refinish', 'resynth', 'trim', 'repair'])
    assert [a['action'] for a in acts] == ['regrade', 'resynth', 'lock', 'colour_hold'] and sk[0]['cls'] == 'luma_pump'
    from vf import tune
    assert heal.decide_cheap(notes, CTX, heal.Budget(600), ladder=tune.LADDER)[0] == \
        heal.decide_cheap(notes, CTX, heal.Budget(600))[0]   # the default ladder = the note order


# ---------------------------------------------------------------- review 8: pins, allow_dip, R0, deny
def _pin(pinned, sid):
    """the newest released pin of a shot (picks.yaml `released:`)"""
    return pinned['released'][sid][0]


def _release(spec):
    """what `vf build` writes to out/clip_qc.json, then `vf cut`'s pin_takes"""
    root = spec['root']
    os.makedirs(os.path.join(root, 'out'), exist_ok=True)
    json.dump({s['id']: s['gen']['_take'] for s in spec['shots']},
              open(os.path.join(root, 'out', 'clip_qc.json'), 'w'), default=str)
    return picks.pin_takes(root, log=lambda *a: None)


@pytest.mark.parametrize('env', ['act', 'report'])
def test_pinned_rebuild_replays_the_heal(build, lab, monkeypatch, env):
    """a released healed take, pinned by vf cut, rebuilds to the same finish input and grade (no new decisions)"""
    spec, _, fin, _ = build(['pan', 'clean'], durs=dict(clean=0.5), keys=dict(clean=lab['off']), ep_gen=ACT)
    assert fin[0][0] != spec['shots'][0]['gen']['_take']['raw'] and fin[1][1]['grade']   # lock + regrade acted
    assert _release(spec) == ['s0', 's1']
    pinned = picks.load(spec['root'])
    assert _pin(pinned, 's0')['auto'] is True and _pin(pinned, 's0')['heal']['repair'] == ['lock']
    assert _pin(pinned, 's1')['heal']['grade'] == dict(ref='keyframe', strength=heal.STRENGTH)
    if env == 'report':
        monkeypatch.setenv('VF_HEAL', 'report')
    spec2, h2, fin2, logs = build(['pan', 'clean'], durs=dict(clean=0.5), keys=dict(clean=lab['off']),
                                  ep_gen=ACT, picked=pinned)
    assert fin2 == fin
    assert not [e for e in h2['decisions'] if e.get('mode') == 'act']   # replayed, not decided again
    assert [s['gen']['_take']['window'] for s in spec2['shots']] == [s['gen']['_take']['window'] for s in spec['shots']]
    assert any('replays its heal' in l for l in logs)
    no_heal = {k: {x: y for x, y in v.items() if x not in ('heal', 'src')} for k, (v, *_) in pinned['released'].items()}
    _, _, fin3, _ = build(['pan', 'clean'], durs=dict(clean=0.5), keys=dict(clean=lab['off']), ep_gen=ACT,
                          picked=dict(clips=no_heal))   # a pin without heal data: the raw take, as before
    assert [os.path.basename(c) for c, _ in fin3] == ['pan_1.mp4', 'clean_1.mp4'] and fin3[1][1]['grade'] is None


def _luma(p):
    cap, out = cv2.VideoCapture(p), []
    while True:
        ok, f = cap.read()
        if not ok:
            return np.array(out)
        out.append(float(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).mean()))


def test_colour_hold_keeps_brightness(lab):
    """colour_hold moves a and b only: a dip (or the clip's brightness) is never flattened by it"""
    clip, rep = lab['clips']['dip'], lab['rep']['dip']
    fixed = clipqc.heal_repair(clip, rep, [dict(action='colour_hold')], 13)   # reference frames inside the dip
    assert np.abs(_luma(fixed) - _luma(clip)).max() < 3


@pytest.mark.parametrize('cls', ['colour_drift', 'smear', 'luma_dip', 'luma_pump'])
def test_declared_flicker_skips_the_light_repairs(cls):
    acts, sk = heal.decide_cheap([_n(cls)], dict(CTX, allow_dip=True), heal.Budget(600))
    assert acts == [] and 'dip / flash / flicker' in sk[0]['why']


def test_act_mode_leaves_a_declared_flicker_alone(build, lab):
    T = sq._texture()
    base = [sq._subject(sq._view(T), i) for i in range(sq.N)]
    lab['clips']['soft'] = sq._write(lab['tmp'] / 'softf.mp4', [
        f * (1 - 0.3 * np.sin(np.pi * (i - 4) / 10) if 4 <= i <= 14 else 1.0) for i, f in enumerate(base)])
    spec, h, fin, _ = build(['soft'], durs=dict(soft=0.5), ep_gen=ACT, soft=dict(light='flicker'))
    t = spec['shots'][0]['gen']['_take']
    assert not {e['action'] for e in h['decisions'] if e.get('mode') == 'act'} & {'colour_hold', 'resynth', 'deflicker'}
    assert t['clip'] == t['raw'] or np.abs(_luma(t['clip']) - _luma(t['raw'])).max() < 3


def test_r0_window_only_with_a_trim(build, lab):
    """the R0 window terms apply only when a trim was decided: deny trim (or R0) = the report window"""
    T = sq._texture()
    base = [sq._subject(sq._view(T), i) for i in range(sq.N)]
    lab['clips']['frz'] = sq._write(lab['tmp'] / 'frz.mp4', [base[8] if 8 <= i <= 16 else f for i, f in enumerate(base)])
    lab['clips']['frz2'] = sq._write(lab['tmp'] / 'frz2.mp4', [base[8] if 8 <= i <= 18 else f for i, f in enumerate(base)])
    spec, _, _, _ = build(['frz', 'clean', 'frz2'], durs=dict(frz=0.5, clean=0.5, frz2=0.5))
    want = [s['gen']['_take']['window'] for s in spec['shots']]
    spec, h, _, _ = build(['frz', 'clean', 'frz2'], durs=dict(frz=0.5, clean=0.5, frz2=0.5), ep_gen=ACT)
    got = [s['gen']['_take']['window'] for s in spec['shots']]
    assert got[0][0] > want[0][0] and got[1:] == want[1:]   # R0 skips the run; no window avoids frz2's: no trim
    act = {(e['shot'], e['action'], e['classes'][0]) for e in h['decisions'] if e.get('mode') == 'act'}
    assert ('s0', 'trim', 'frozen') in act and ('s2', 'trim', 'frozen') not in act
    want = want[:2]
    for deny in (['trim'], ['R0']):
        spec, h, _, _ = build(['frz', 'clean'], durs=dict(frz=0.5, clean=0.5),
                              ep_gen=dict(heal=dict(mode='act', deny=deny)))
        assert [s['gen']['_take']['window'] for s in spec['shots']] == want
        assert 'trim denied (heal.deny)' in [e['why'] for e in h['decisions'] if e.get('mode') == 'act']


def test_deny_scalar_and_bad_values(monkeypatch):
    monkeypatch.delenv('VF_HEAL', raising=False)
    s = dict(id='s1', gen=dict(heal=dict(mode='act', deny='R3')))
    assert heal.settings({}, s)[1]['deny'] == ['R3']
    assert heal.settings({}, s, dict(deny='lock'))[1]['deny'] == ['R3', 'lock']
    assert heal.settings({}, dict(id='s1', gen=dict(heal=dict(deny=3))))[1]['deny'] == []   # ignored, warned
    acts, sk = heal.decide_cheap([_n('colour_ref')], CTX, heal.Budget(600), heal.settings({}, s)[1]['deny'])
    assert acts == [] and 'denied' in sk[0]['why']


def test_cut_replaces_stale_and_auto_pins(tmp_path):
    (tmp_path / 'out').mkdir()
    take = lambda seed, fp: dict(seed=seed, engine='k6', window=[4, 53], fp=fp)
    (tmp_path / 'out' / 'clip_qc.json').write_text(json.dumps(dict(
        s0=take(1001, 'new'), s1=take(2001, 'b'), s2=take(1, 'c'), s3=take(1, 'd'))))
    (tmp_path / 'picks.yaml').write_text(yaml.safe_dump(dict(clips=dict(
        s0=dict(seed=7, engine='k6', fp='old'),                            # a stale user pin (other fp): replaced
        s1=dict(seed=1, engine='k6', window=[4, 53], fp='b', auto=True),   # an auto pin: replaced
        s2=dict(seed=5, fp='c'),                                           # a fresh user pin: kept
        s3=dict(seed=1, engine='ltx')))))                                  # another engine: stale, replaced
    assert picks.pin_takes(str(tmp_path), log=lambda *a: None) == ['s0', 's1', 's3']
    c = picks.load(str(tmp_path))['clips']
    assert c['s0'] == dict(take(1001, 'new'), auto=True) and c['s1'] == dict(take(2001, 'b'), auto=True)
    assert c['s2'] == dict(seed=5, fp='c') and c['s3'] == dict(take(1, 'd'), auto=True)
    assert picks.pin_takes(str(tmp_path), log=lambda *a: None) == []   # the same release again: nothing new


# ---------------------------------------------------------------- review 9: declared dips in act mode
def test_declared_dip_is_no_window_term():
    n = 60
    luma = [50.0] * n
    luma[30:36] = [20.0] * 6        # an intended dip
    energy = [1.0] * n
    energy[8:16] = [0.0] * 8        # a frozen run
    extra = dict(ok=True, frames=n, luma=luma, energy=energy)
    assert 'luma_dip' in stages._heal_fr(extra, dict(allow_dip=False))
    fr = stages._heal_fr(extra, dict(allow_dip=True))
    assert 'luma_dip' not in fr and fr.get('frozen')
    assert not any(stages._heal_terms(fr, n)[30:36])


@pytest.mark.parametrize('shot', [dict(allow_black=True), dict(allow_dip=True), dict(flash=True),
                                  dict(gen=dict(light='flicker'))])
def test_every_declared_dip_counts_for_heal(monkeypatch, shot):
    monkeypatch.setattr(stages, 'qc_hints', lambda spec, s: {})
    import vf.camera as cam
    monkeypatch.setattr(cam, 'settings', lambda spec, s: {})
    s = dict(id='s', **{k: v for k, v in shot.items() if k != 'gen'}, gen=dict(motion='x', **shot.get('gen', {})))
    assert stages._smart_hints({}, s)['allow_dip']
    assert not stages._smart_hints({}, dict(id='s', gen=dict(motion='x')))['allow_dip']


# ---------------------------------------------------------------- review 10
def _clip_qc(spec):
    os.makedirs(os.path.join(spec['root'], 'out'), exist_ok=True)
    json.dump({x['id']: x['gen']['_take'] for x in spec['shots']},
              open(os.path.join(spec['root'], 'out', 'clip_qc.json'), 'w'), default=str)


def test_pick_of_the_kept_healed_take_keeps_its_heal(build):
    spec, _, fin, _ = build(['pan'], ep_gen=ACT)
    t = spec['shots'][0]['gen']['_take']
    assert t['heal_applied']['repair'] == ['lock']
    _clip_qc(spec)
    (open(os.path.join(spec['root'], 'episode.yaml'), 'w')).write('shots: [{id: s0, dur: 2, gen: {motion: x}}]\n')
    assert picks.main([spec['root'], 'clip', 's0', str(t['seed'])]) == 0
    pinned = picks.load(spec['root'])
    assert pinned['clips']['s0']['heal'] == t['heal_applied']
    _, _, fin2, _ = build(['pan'], ep_gen=ACT, picked=pinned)
    assert fin2[0][0] == fin[0][0]                   # the rebuild finishes the same locked clip


def test_kept_candidate_records_what_heal_fixed(build):
    spec, _, _, _ = build(['pan'], ep_gen=ACT)
    k = [c for c in spec['shots'][0]['gen']['_take']['candidates'] if c['kept']][0]
    assert 'camera_move' in k['healed'] and 'camera_move' not in k['smart'] and 'repair' in k['rungs']


def test_tune_counts_a_healed_pin_as_a_hit(tmp_path, monkeypatch):
    from vf import tune
    hist = [('ep', f's{i}', 'pin', dict(seed=1, smart=[], healed=['camera_move'], rungs=['repair']), [], '')
            for i in range(tune.MIN_PICKS)]
    monkeypatch.setattr(tune, 'history', lambda sd: hist)
    monkeypatch.setattr(tune, 'learn_takes', lambda sd: dict(words=[], reroll={}, takes=0))
    p = tune.learn(str(tmp_path))
    assert p['samples']['th_extra']['camera_move'] == [0, 0, tune.MIN_PICKS]   # hits, never false alarms
    assert 'th_extra' not in p                                                  # nothing loosened


def test_r0_logs_the_window_the_shot_uses(build):
    spec, h, _, _ = build(['dip'], durs=dict(dip=0.5), ep_gen=ACT)
    w = spec['shots'][0]['gen']['_take']['window']
    trims = [e for e in h['decisions'] if e.get('mode') == 'act' and e['action'] == 'trim']
    assert trims and all(e['result'].endswith(f'window starts at clip frame {w[0]}') for e in trims)


def test_heal_json_mode_is_what_the_build_decided(build, monkeypatch):
    monkeypatch.setenv('VF_HEAL', 'act')
    _, h, _, _ = build(['pan'], ep_gen=dict(heal=dict(mode='report')))
    assert h['mode'] == 'report' and not [e for e in h['decisions'] if e.get('mode') == 'act']


def test_heal_setting_problems_are_named():
    assert heal.problems('act') == [] and heal.problems(None) == [] and heal.problems(False) == []
    assert heal.problems(dict(mode='act', deny=['lock', 'R2'], budget_s=5)) == []
    got = heal.problems(dict(mode='acts', deny=['lockk'], budjet=1))
    assert len(got) == 3 and "'acts'" in got[0] and "'lockk'" in got[1] and "'budjet'" in got[2]


def test_lint_warns_about_heal_typos_and_an_undeclared_flicker_light():
    from vf import lint as L
    shot = dict(id='s1', dur=3.0, start=0, gen=dict(_image='/x/k.png', motion='steam rises', heal=dict(mode='acts'),
                                                    light='flicker'))
    spec = dict(style=None, series={'name': 't'}, gen=dict(heal='sometimes'), shots=[shot], dialogue=[], duration=3)
    msgs = [(w, m) for _, w, m in L.lint(spec, ())]
    assert any(w == 's1' and "'acts'" in m for w, m in msgs) and any(w == 'episode' and "'sometimes'" in m
                                                                       for w, m in msgs)
    assert any(w == 's1' and '`light: flicker`' in m for w, m in msgs)
    shot['allow_dip'] = True
    assert not any('`light: flicker`' in m for _, _, m in L.lint(spec, ()))


def test_tier_budget_when_nothing_sets_one(monkeypatch):
    from vf import hw
    monkeypatch.delenv('VF_HEAL_BUDGET_S', raising=False)

    class T:
        name, budget_s = 'gpu24', 2700
    monkeypatch.setattr(hw, 'tier', lambda spec=None, p=None: T)
    assert heal.budget({}, True).total == 2700
    assert heal.budget({}, False).total == 600            # a CPU build on a GPU tier: the fixed CPU budget
    assert heal.budget(dict(gen=dict(heal=dict(budget_s=50))), True).total == 50


def test_pick_of_an_unknown_shot_is_a_usage_error(tmp_path):
    from vf.ui import UsageError
    (tmp_path / 'episode.yaml').write_text('shots: [{id: s1, dur: 1, gen: {motion: x}}, {dur: 1, gen: {motion: y}}, {id: card, dur: 1}]\n')
    for kind in ('clip', 'reject', 'keyframe'):
        with pytest.raises(UsageError):
            picks.main([str(tmp_path), kind, 'nosuch', '1'])
    assert picks.main([str(tmp_path), 'keyframe', 'shot02', '1']) == 0   # a shot without an id is shotNN
    with pytest.raises(UsageError):
        picks.main([str(tmp_path), 'clip', 'card', '1'])          # no AI clip: nothing to pick
    assert heal.problems(dict(budget_s=-5)) and heal.problems(dict(budget_s='x')) and not heal.problems(dict(budget_s=5))


def test_window_terms_use_the_tuned_thresholds():
    n = 30
    luma = [50.0] * n
    luma[20:23] = [38.0] * 3                      # a 24 % dip: over the default 18 %, under a tuned 30 %
    extra = dict(ok=True, frames=n, luma=luma, energy=[1.0] * n)
    assert 'luma_dip' in stages._heal_fr(extra, dict(allow_dip=False))
    assert 'luma_dip' not in stages._heal_fr(extra, dict(allow_dip=False), dict(dip_drop=0.3))


def test_series_budget_wins_over_the_env(monkeypatch):
    monkeypatch.setenv('VF_HEAL_BUDGET_S', '5000')
    assert heal.budget(dict(gen=dict(heal=dict(budget_s=30))), True).total == 30
    assert heal.budget({}, True).total == 5000


def test_shot_level_budget_is_named_by_lint():
    assert heal.problems(dict(budget_s=5), shot=True) and not heal.problems(dict(budget_s=5))


def test_keyframe_outlier_hint_names_the_next_reroll(tmp_path):
    from vf import checks
    (tmp_path / 'picks.yaml').write_text(yaml.safe_dump(dict(keyframes=dict(s1=2))))
    assert checks._next_reroll(str(tmp_path), 's1') == 3 and checks._next_reroll(str(tmp_path), 's2') == 1


def _clips_in_cache(monkeypatch, lab, seen=None, keyed=False):
    """k6.clips writing the raw takes into the cache root (cache/k6, as on a real machine): pins then carry src/raw.
    keyed: name each file by its clip job key (k6._clip_out), as the real k6.clips does"""
    from vf import fhash

    def clips(jobs, log=print, on_clip=None, errors=None):
        out = []
        for j in jobs:
            if seen is not None:
                seen.append(dict(j))
            k = os.path.splitext(os.path.basename(j['image']))[0]
            d = os.path.join(fhash.CACHE_ROOT, 'k6')
            os.makedirs(d, exist_ok=True)
            p = (k6._clip_out(j, d) if keyed else
                 os.path.join(d, f"{k}_{j['seed']}_{j['frames']}_{j.get('steps', 0)}.mp4"))
            shutil.copyfile(lab['clips'][k], p)
            out.append((p, 24))
        return out
    monkeypatch.setattr(k6, 'clips', clips)


# ---------------------------------------------------------------- review 12
def test_released_clip_survives_a_qc_change(build, lab, monkeypatch):
    """vf cut pins the released clip itself (src): a later QC threshold change cannot re-repair it"""
    _clips_in_cache(monkeypatch, lab)
    spec, _, fin, _ = build(['pan', 'clean'], durs=dict(clean=0.5), keys=dict(clean=lab['off']), ep_gen=ACT)
    _release(spec)
    pinned = picks.load(spec['root'])
    assert _pin(pinned, 's0').get('src') and _pin(pinned, 's1').get('src')
    orig, ran = stages._qc_clip, []
    monkeypatch.setattr(stages, '_qc_clip', lambda p, h: ran.append(os.path.basename(p)) or orig(p, h))
    _, h2, fin2, _ = build(['pan', 'clean'], durs=dict(clean=0.5), keys=dict(clean=lab['off']), ep_gen=ACT,
                           picked=pinned)
    assert fin2 == fin and not ran                     # the released clips, no QC re-run


def test_missing_released_clip_falls_back_and_says_so(build, lab, monkeypatch):
    _clips_in_cache(monkeypatch, lab)
    spec, _, fin, _ = build(['pan'], ep_gen=ACT)
    _release(spec)
    pinned = picks.load(spec['root'])
    _pin(pinned, 's0')['src'] = 'k6/gone.mp4'
    _, _, fin2, logs = build(['pan'], ep_gen=ACT, picked=pinned)
    assert fin2 == fin and any('no longer in the cache' in l for l in logs)   # heal replays on the raw take


def test_hand_written_int_keys_in_picks(tmp_path):
    (tmp_path / 'picks.yaml').write_text('heal: {3: off}\nkeyframes: {3: 2}\n')
    assert picks.section(str(tmp_path), 'heal') == {'3': False}
    spec = dict(root=str(tmp_path), shots=[dict(id=3, gen={'motion': 'x'})])
    picks.apply_keyframes(spec)
    assert spec['shots'][0]['gen']['keyframe_reroll'] == 2


def test_replay_records_only_the_grade_it_applied(build, lab):
    spec, _, _, _ = build(['pan', 'clean'], durs=dict(clean=0.5), keys=dict(clean=lab['off']), ep_gen=ACT)
    _release(spec)
    pinned = picks.load(spec['root'])
    assert _pin(pinned, 's1')['heal'].get('grade')
    spec2, _, fin2, _ = build(['pan', 'clean'], durs=dict(clean=0.5), keys=dict(clean=lab['off']), ep_gen=ACT,
                              picked=pinned, clean=dict(grade=False))
    k = [c for c in spec2['shots'][1]['gen']['_take']['candidates'] if c['kept']][0]
    assert fin2[1][1]['grade'] is None and 'colour_ref' not in k.get('healed', []) and 'refinish' not in k['rungs']


# ---------------------------------------------------------------- review 13: an edited shot is never frozen by a pin
def test_src_pin_gives_way_to_an_edited_job(build, lab, monkeypatch):
    seen = []
    _clips_in_cache(monkeypatch, lab, seen)
    spec, _, fin, _ = build(['pan'], ep_gen=ACT)
    _release(spec)
    pinned = picks.load(spec['root'])
    assert _pin(pinned, 's0')['src'] and _pin(pinned, 's0')['raw']
    seen.clear()
    spec2, _, fin2, logs = build(['pan'], ep_gen=ACT, picked=pinned, pan=dict(steps=12))
    t = spec2['shots'][0]['gen']['_take']
    assert seen and seen[0].get('steps') == 12 and t['raw'].endswith('_12.mp4')   # the edited take is used
    assert any('changed since its release' in l for l in logs)   # (its repair replays by content: same file here)


def test_report_mode_src_pin_gives_way_to_a_longer_shot(build, lab, monkeypatch):
    """raw clips in the cache as on a real machine (cache/k6): lengthening the shot after release uses the new clip"""
    from vf import fhash
    seen = []

    def clips(jobs, log=print, on_clip=None, errors=None):
        out = []
        for j in jobs:
            seen.append(dict(j))
            d = os.path.join(fhash.CACHE_ROOT, 'k6')
            os.makedirs(d, exist_ok=True)
            p = os.path.join(d, f"clean_{j['seed']}_{j['frames']}.mp4")
            shutil.copyfile(lab['clips']['clean'], p)
            out.append((p, 24))
        return out
    monkeypatch.setattr(k6, 'clips', clips)
    spec, _, fin, _ = build(['clean'], durs=dict(clean=0.5))
    _release(spec)
    pinned = picks.load(spec['root'])
    assert _pin(pinned, 's0')['src'].startswith('k6/') and _pin(pinned, 's0')['raw'].startswith('k6/')
    _, _, fin_same, _ = build(['clean'], durs=dict(clean=0.5), picked=pinned)
    assert fin_same[0][0] == fin[0][0]                            # unchanged shot: the released clip
    seen.clear()
    _, _, fin2, logs = build(['clean'], durs=dict(clean=1.5), picked=pinned)
    assert fin2[0][0] != fin[0][0] and os.path.basename(fin2[0][0]).startswith(f"clean_{seen[0]['seed']}_{seen[0]['frames']}")
    assert any('changed since its release' in l for l in logs)


# ---------------------------------------------------------------- review 14
def test_released_heal_is_not_replayed_on_an_edited_take(build, lab, monkeypatch, tmp_path):
    T = sq._texture()
    ramp = lambda i: i / (sq.N - 1)
    big = sq._write(tmp_path / 'bigpan.mp4', [sq._subject(sq._view(T, tx=-0.12 * sq.W * ramp(i)), i) for i in range(sq.N)])
    calls, orig = [], clipqc.heal_repair
    monkeypatch.setattr(clipqc, 'heal_repair', lambda p, r, a, k0=0, cap=0.05: calls.append(
        ([x['action'] for x in a], clipqc.lock_crop(r, k0))) or orig(p, r, a, k0, cap))
    from vf import fhash

    def clips(jobs, log=print, on_clip=None, errors=None):
        out = []
        for j in jobs:
            d = os.path.join(fhash.CACHE_ROOT, 'k6')
            os.makedirs(d, exist_ok=True)
            p = os.path.join(d, f"pan_{j['seed']}_{j['frames']}_{j.get('steps', 0)}.mp4")
            shutil.copyfile(big if j.get('steps') == 12 else lab['clips']['pan'], p)
            out.append((p, 24))
        return out
    monkeypatch.setattr(k6, 'clips', clips)
    spec, _, _, _ = build(['pan'], ep_gen=ACT)
    _release(spec)
    pinned = picks.load(spec['root'])
    assert _pin(pinned, 's0')['heal']['repair'] == ['lock']
    calls.clear()
    spec2, _, _, logs = build(['pan'], ep_gen=ACT, picked=pinned, pan=dict(steps=12))
    assert any('changed since its release' in l for l in logs) and not any('replays its heal' in l for l in logs)
    assert not any('lock' in a and c > heal.LOCK_CAP for a, c in calls)


def test_replay_never_locks_past_the_cap(build, lab, monkeypatch, tmp_path):
    """an older or hand pin (no raw) that asks for lock on a clip needing more than 5 %: the lock is left out"""
    T = sq._texture()
    ramp = lambda i: i / (sq.N - 1)
    lab['clips']['big'] = sq._write(tmp_path / 'big.mp4',
                                    [sq._subject(sq._view(T, tx=-0.12 * sq.W * ramp(i)), i) for i in range(sq.N)])
    spec, _, _, logs = build(['big'], ep_gen=ACT, picked=dict(clips=dict(s0=dict(seed=1, heal=dict(repair=['lock'], k0=0)))))
    assert any('pinned lock not replayed' in l for l in logs)


def test_pick_of_a_released_take_keeps_the_release_freeze(tmp_path):
    from vf import fhash
    cache = fhash.CACHE_ROOT
    os.makedirs(os.path.join(cache, 'k6'), exist_ok=True)
    clip, raw = os.path.join(cache, 'k6', 'c.mp4'), os.path.join(cache, 'k6', 'r.mp4')
    (tmp_path / 'episode.yaml').write_text('shots: [{id: s1, dur: 1, gen: {motion: x}}]\n')
    (tmp_path / 'out').mkdir()
    (tmp_path / 'out' / 'clip_qc.json').write_text(json.dumps(dict(s1=dict(seed=5, clip=clip, raw=raw, window=[4, 20]))))
    assert picks.main([str(tmp_path), 'clip', 's1', '5']) == 0
    p = picks.clip_pins(str(tmp_path))['s1']
    assert (p['src'], p['raw'], p['window']) == ('k6/c.mp4', 'k6/r.mp4', [4, 20])


def test_hand_edited_tuning_never_crashes(tmp_path):
    from vf import tune
    (tmp_path / tune.NAME).write_text(yaml.safe_dump(dict(ladder=[1] + list(tune.LADDER)[1:], weights=dict(judge_fail=True))))
    d = tune.load(str(tmp_path))
    assert 'ladder' not in d and 'weights' not in d


def test_numeric_ids_in_scenes_and_keyframe_stage(tmp_path):
    from vf import checks
    sh = [dict(id='1', gen=True, scene=None, image_from=None, start=0), dict(id='2', gen=True, scene='x', image_from=None, start=1),
          dict(id='3', gen=True, scene=None, image_from=1, start=2)]
    sc = checks.scenes(sh)
    assert sc['3'] == sc['1']                      # an int image_from still links to shot '1'


# ---------------------------------------------------------------- review 15: released pins keyed by the clip job
def test_two_formats_keep_their_own_released_pins(build, lab, monkeypatch):
    """vf cut --formats short, then --formats yt (another keyframe -> another clip job): both releases stay pinned,
    and a short rebuild still finishes the short release's clip"""
    _clips_in_cache(monkeypatch, lab)
    spec, _, fin, _ = build(['pan'], ep_gen=ACT)
    _release(spec)
    short = picks.load(spec['root'])
    spec2, _, _, logs = build(['pan'], ep_gen=ACT, keys=dict(pan=lab['off']), picked=short)
    assert any('changed since its release' in l for l in logs)   # the yt job matches no released pin
    _release(spec2)
    both = picks.load(spec2['root'])
    assert len(both['released']['s0']) == 2 and len({p['job'] for p in both['released']['s0']}) == 2
    _, _, fin3, logs3 = build(['pan'], ep_gen=ACT, picked=both)
    assert fin3 == fin and any('released take' in l for l in logs3)


def test_edited_shot_under_a_released_pin_rerolls(build, lab, monkeypatch):
    """report mode: an edited shot (steps here) is a new clip job, so its failing take re-rolls as unpinned"""
    _clips_in_cache(monkeypatch, lab)
    spec, _, _, _ = build(['dip'])
    _release(spec)
    pinned = picks.load(spec['root'])
    assert _pin(pinned, 's0')['job']
    _, h, _, logs = build(['dip'], dip=dict(steps=12), picked=pinned)
    assert 'reroll' in [e['action'] for e in h['decisions']] and any('changed since its release' in l for l in logs)


def test_capped_replay_records_no_lock(build, lab, tmp_path):
    T = sq._texture()
    ramp = lambda i: i / (sq.N - 1)
    lab['clips']['big'] = sq._write(tmp_path / 'big.mp4',
                                    [sq._subject(sq._view(T, tx=-0.12 * sq.W * ramp(i)), i) for i in range(sq.N)])
    spec, _, _, logs = build(['big'], ep_gen=ACT, picked=dict(clips=dict(s0=dict(seed=1, heal=dict(repair=['lock'], k0=0)))))
    line = [l for l in logs if 'pinned lock not replayed' in l]
    assert line and 'None' not in line[0]
    t = spec['shots'][0]['gen']['_take']
    k = [c for c in t['candidates'] if c['kept']][0]
    assert t['clip'] == t['raw'] and 'repair' not in t['heal_applied'] and 'repair' not in k['rungs']


def test_gc_keeps_the_clips_picks_yaml_names(tmp_path, monkeypatch):
    from vf import fhash, gc
    cache = tmp_path / 'cache'
    (cache / 'k6').mkdir(parents=True)
    monkeypatch.setattr(fhash, 'CACHE_ROOT', str(cache))
    y = tmp_path / 'picks.yaml'
    y.write_text(yaml.safe_dump(dict(released=dict(s0=[dict(seed=1, job='j', src='k6/a.mp4', raw='k6/b.mp4')]))))
    keep = gc._yaml_paths([str(y)])
    assert gc._norm(str(cache / 'k6' / 'a.mp4')) in keep and gc._norm(str(cache / 'k6' / 'b.mp4')) in keep


def test_clear_unpins_released_takes_too(tmp_path):
    (tmp_path / 'episode.yaml').write_text('shots: [{id: s0, dur: 2, gen: {motion: x}}]\n')
    (tmp_path / 'picks.yaml').write_text(yaml.safe_dump(dict(released=dict(s0=[dict(seed=1, job='j')]))))
    assert picks.released(str(tmp_path))['s0'][0]['job'] == 'j'
    assert picks.main([str(tmp_path), 'clip', 's0', '--clear']) == 0
    assert picks.released(str(tmp_path)) == {}


# ---------------------------------------------------------------- review 16: older vf cut pins, re-release, reject
def _as_legacy(pinned):
    """picks.yaml as a vf cut before `released:` wrote it: the newest release pin in `clips:`, without `job`"""
    return dict(clips={s: {k: v for k, v in lst[0].items() if k != 'job'} for s, lst in pinned['released'].items()})


def test_older_auto_pin_reads_as_a_released_pin(build, lab, monkeypatch):
    _clips_in_cache(monkeypatch, lab, keyed=True)
    spec, _, fin, _ = build(['dip'])
    _release(spec)
    legacy = _as_legacy(picks.load(spec['root']))
    _, _, fin2, logs = build(['dip'], picked=legacy)
    assert fin2 == fin and any('released take' in l for l in logs)        # unchanged shot: still frozen
    _, h, _, logs = build(['dip'], dip=dict(steps=12), picked=legacy)
    assert 'reroll' in [e['action'] for e in h['decisions']] and any('changed since its release' in l for l in logs)


def test_older_auto_pin_moves_to_released_on_the_next_cut(build, lab, monkeypatch):
    _clips_in_cache(monkeypatch, lab, keyed=True)
    spec, _, fin, _ = build(['pan'], ep_gen=ACT)
    _release(spec)
    legacy = _as_legacy(picks.load(spec['root']))
    spec2, _, _, _ = build(['pan'], ep_gen=ACT, keys=dict(pan=lab['off']), picked=legacy)   # the other format
    _release(spec2)
    after = picks.load(spec2['root'])
    assert 'clips' not in after and len(after['released']['s0']) == 2
    _, _, fin3, logs = build(['pan'], ep_gen=ACT, picked=after)            # the first format again
    assert fin3 == fin and any('released take' in l for l in logs)


def test_a_rerelease_moves_its_pin_first(tmp_path):
    (tmp_path / 'out').mkdir()
    old = [dict(seed=1, job=f'j{i}', window=[0, 9], auto=True) for i in range(picks.RELEASED_MAX)]
    (tmp_path / 'picks.yaml').write_text(yaml.safe_dump(dict(released=dict(s0=old))))
    json.dump(dict(s0=dict(seed=1, job='j7', window=[0, 9])), open(tmp_path / 'out' / 'clip_qc.json', 'w'))
    assert picks.pin_takes(str(tmp_path), log=lambda *a: None) == ['s0']
    assert [p['job'] for p in picks.released(str(tmp_path))['s0']][:2] == ['j7', 'j0']


def test_a_rejected_seed_beats_its_released_pin(build, lab, monkeypatch):
    _clips_in_cache(monkeypatch, lab, keyed=True)
    spec, _, _, _ = build(['dip'])
    _release(spec)
    pinned = picks.load(spec['root'])
    seed = _pin(pinned, 's0')['seed']
    pinned['reject'] = dict(s0=[dict(seed=seed, why='smear')])
    spec2, _, _, logs = build(['dip'], picked=pinned)
    assert spec2['shots'][0]['gen']['_take']['seed'] != seed and any('is rejected' in l for l in logs)


# ---------------------------------------------------------------- review 17
def test_a_rejected_seed_beats_an_older_auto_pin_in_clips(build, lab):
    spec, _, _, logs = build(['dip'], picked=dict(clips=dict(s0=dict(seed=1, auto=True)),
                                                  reject=dict(s0=[dict(seed=1, why='smear')])))
    assert spec['shots'][0]['gen']['_take']['seed'] != 1 and any('is rejected' in l for l in logs)
    spec, _, _, _ = build(['dip'], picked=dict(clips=dict(s0=dict(seed=1)), reject=dict(s0=[dict(seed=1)])))
    assert spec['shots'][0]['gen']['_take']['seed'] == 1   # a pin you made wins over your rejection


def test_a_bad_released_row_does_not_hide_an_older_pin(tmp_path):
    (tmp_path / 'picks.yaml').write_text(yaml.safe_dump(dict(
        released=dict(s0=['junk']), clips=dict(s0=dict(seed=1, auto=True, raw='k6/' + 'a' * 24 + '.mp4')))))
    assert [p['job'] for p in picks.released(str(tmp_path))['s0']] == ['a' * 24]


# ---------------------------------------------------------------- fast / quality profiles: released pins per job
def test_worker_profile_releases_keep_one_pin_per_format(build, lab, monkeypatch):
    """a `fast` shot (gen worker, vf/gen/video.py) gets job-keyed released pins like a K6 shot: a second format keeps
    the first one's pin, and an edited shot matches none"""
    from vf import fhash
    judge = bridge.run_gen

    def run_gen(kind, jobs, check=True, **kw):
        if kind != 'video':
            return judge(kind, jobs, check=check, **kw)
        out = []
        for j in jobs:
            d = os.path.join(fhash.CACHE_ROOT, 'global', 'i2v')
            os.makedirs(d, exist_ok=True)
            ident = dict(j, image=open(j['image'], 'rb').read().hex())   # the worker's own naming: every
            name = __import__('hashlib').sha1(json.dumps(ident, sort_keys=True).encode()).hexdigest()  # argument
            p = os.path.join(d, f"{name}.mp4")   # one file per job, as the memo cache does (not from _job_key)
            shutil.copyfile(lab['clips']['pan'], p)
            out.append(dict(ok=True, out=p, fps=24))
        return out
    monkeypatch.setattr(bridge, 'run_gen', run_gen)
    fast = dict(pan=dict(profile='fast'))
    spec, _, fin, _ = build(['pan'], **fast)
    _release(spec)
    short = picks.load(spec['root'])
    assert _pin(short, 's0')['job'] and 'clips' not in short
    spec2, _, _, logs = build(['pan'], keys=dict(pan=lab['off']), picked=short, **fast)   # the other format
    assert any('changed since its release' in l for l in logs)
    _release(spec2)
    both = picks.load(spec2['root'])
    assert len(both['released']['s0']) == 2
    _, _, fin3, logs3 = build(['pan'], picked=both, **fast)
    assert fin3 == fin and any('released take' in l for l in logs3)
    _, h, _, logs4 = build(['pan'], picked=both, pan=dict(profile='fast', steps=12))    # an edit: made again
    assert any('changed since its release' in l for l in logs4)


def test_worker_job_key_follows_its_inputs(tmp_path):
    img = tmp_path / 'a.png'
    img.write_bytes(b'png1')
    j = dict(image=str(img), prompt='p', seed=1, frames=49, width=480, height=832, profile='fast')
    k = stages._job_key(j)
    assert k and k == stages._job_key(dict(j)) and k != stages._job_key(dict(j, profile='quality'))
    for change in (dict(seed=2), dict(frames=81), dict(width=832, height=480), dict(prompt='q'), dict(steps=8)):
        assert stages._job_key(dict(j, **change)) != k, change
    img.write_bytes(b'png2')
    assert stages._job_key(j) != k                     # keyframe content, not its path


def test_worker_job_key_follows_the_worker_settings(tmp_path, monkeypatch):
    """the worker keys its clips on GEN_VERSION, PROFILES, DEFAULT_PROFILE and VF_FP8_COMPUTE too: a change to any of
    them is another job (the released pin no longer applies); a comment or formatting change is not"""
    img = tmp_path / 'a.png'
    img.write_bytes(b'png1')
    j = dict(image=str(img), prompt='p', seed=1, frames=49, width=480, height=832, profile='fast')
    src = open(stages._WORKER_SRC, encoding='utf-8').read()
    copy = tmp_path / 'video.py'
    monkeypatch.setattr(stages, '_WORKER_SRC', str(copy))
    copy.write_text(src)
    k = stages._job_key(j)
    assert k == stages._job_key(dict(j))
    copy.write_text(src.replace("PROFILES = {", "# a comment\nPROFILES = {", 1))
    assert stages._job_key(j) == k                                 # comments do not count
    copy.write_text(src.replace("steps=4, shift=5.0, decoder='tae'", "steps=6, shift=5.0, decoder='tae'", 1))
    assert stages._job_key(j) != k                                 # the fast profile's default steps
    copy.write_text(src.replace("GEN_VERSION = 'i2v-1'", "GEN_VERSION = 'i2v-2'", 1))
    assert stages._job_key(j) != k
    head, _, tail = src.partition('\ndef i2v(')
    copy.write_text(head + '\ndef i2v(' + tail.replace('steps=None', 'steps=8', 1))
    assert stages._job_key(j) != k                                 # an i2v signature default (memo._defaults_part)
    copy.write_text(src.replace("+ ('|fp8compute' if FP8_COMPUTE else ''))", "+ ('|fp8compute' if FP8_COMPUTE else '') + '|x')", 1))
    assert stages._job_key(j) != k                                 # a new term in the decorator's version
    copy.write_text(src)
    from vf import memo
    monkeypatch.setattr(memo, 'SALT', memo.SALT + 'x')
    assert stages._job_key(j) != k                                 # memo.SALT, in every memo key
    monkeypatch.setattr(memo, 'SALT', memo.SALT[:-1])
    monkeypatch.setenv('VF_FP8_COMPUTE', '1')
    assert stages._job_key(j) != k


def test_worker_job_key_follows_constants_the_key_reads(tmp_path, monkeypatch):
    """a constant the decorator's version or an i2v default comes to read is part of the job key; one it does not
    read (a speed setting) is not"""
    img = tmp_path / 'a.png'
    img.write_bytes(b'png1')
    j = dict(image=str(img), prompt='p', seed=1, frames=49, width=480, height=832, profile='fast')
    src = open(stages._WORKER_SRC, encoding='utf-8').read()
    copy = tmp_path / 'video.py'
    monkeypatch.setattr(stages, '_WORKER_SRC', str(copy))
    head, _, tail = src.partition('\ndef i2v(')
    copy.write_text(src)
    k = stages._job_key(j)
    copy.write_text(src.replace("PARK_GB = 5.0", "PARK_GB = 6.0", 1))
    assert stages._job_key(j) == k                                  # not read by the key
    shifted = head.replace("PARK_GB = 5.0", "DEFAULT_SHIFT = 5.0\nPARK_GB = 5.0", 1) + '\ndef i2v(' + \
        tail.replace('shift=None', 'shift=DEFAULT_SHIFT', 1)
    copy.write_text(shifted)
    k2 = stages._job_key(j)
    copy.write_text(shifted.replace("DEFAULT_SHIFT = 5.0", "DEFAULT_SHIFT = 3.0", 1))
    assert stages._job_key(j) != k2                                 # a constant used as an i2v default
    versioned = src.replace("+ ('|fp8compute' if FP8_COMPUTE else ''))", "+ ('|fp8compute' if FP8_COMPUTE else '') + ATTN_BACKEND)", 1)
    copy.write_text(versioned)
    k3 = stages._job_key(j)
    copy.write_text(versioned.replace("ATTN_BACKEND = '_native_cudnn'", "ATTN_BACKEND = ''", 1))
    assert stages._job_key(j) != k3                                 # a constant the version comes to read
