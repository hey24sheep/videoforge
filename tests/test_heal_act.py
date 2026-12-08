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
    monkeypatch.setenv('VF_HEAL', 'off')                                         # an explicit env wins over yaml
    assert heal.settings(ep, s)[0] == 'off' and heal.settings(ep, s, dict(mode='act'))[0] == 'act'


def test_budget_sources(monkeypatch):
    monkeypatch.delenv('VF_HEAL_BUDGET_S', raising=False)
    assert heal.budget({}, True).total == 900 and heal.budget({}, False).total == 600
    assert heal.budget(dict(gen=dict(heal=dict(budget_s=50))), True).total == 50
    monkeypatch.setenv('VF_HEAL_BUDGET_S', '7')
    assert heal.budget(dict(gen=dict(heal=dict(budget_s=50))), True).total == 7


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
            g = dict(_image=img, motion='steam rises', profile='k6', **shot_gen.get(k, {}))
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
                               ep_gen=ACT if env == 'off' else None)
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
    assert d['clips'] == dict(s0=dict(seed=1001, engine='k6', window=[4, 53]), s2=dict(seed=7))   # a user pin stays
    assert picks.pin_takes(str(tmp_path), log=lambda *a: None) == []


def test_pick_clip_cli(tmp_path):
    (tmp_path / 'episode.yaml').write_text('shots: []\n')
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
