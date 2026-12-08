"""P2 smart checks (report only): synthetic clips with one defect each are reported at the stated magnitude, clean
controls give no report at all (docs/design/smart-harness.md section 8)."""
import json, os, sys

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from vf import checks, clipqc  # noqa: E402

W, H, N, FPS = 288, 512, 31, 24.0   # portrait work size: _read keeps it as it is


def _texture(seed=0, w=W + 160, h=H + 160):
    """Busy, trackable stand-in for a scene: blurred noise plus solid shapes."""
    r = np.random.default_rng(seed)
    t = cv2.GaussianBlur(r.uniform(0, 255, (h, w, 3)).astype(np.float32), (0, 0), 2.0)
    t = cv2.normalize(t, None, 40, 215, cv2.NORM_MINMAX)
    for _ in range(40):
        c = tuple(float(v) for v in r.uniform(30, 225, 3))
        x, y = int(r.uniform(0, w)), int(r.uniform(0, h))
        cv2.rectangle(t, (x, y), (x + int(r.uniform(8, 40)), y + int(r.uniform(8, 40))), c, -1)
    return t


def _view(T, tx=0.0, ty=0.0, s=1.0, rot=0.0):
    """W x H window of T centred on its middle, moved / zoomed / rolled."""
    h, w = T.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rot, s)
    M[:, 2] += (W / 2 - w / 2 + tx, H / 2 - h / 2 + ty)
    return cv2.warpAffine(T, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


_PATCH = _texture(9, 64, 64)


def _subject(f, i):
    """small textured subject moving 4 px a frame (under 3 % of the frame): the clip is alive, the camera and the
    background are not."""
    x = int(60 + 4 * i)
    f[300:364, x:x + 64] = _PATCH
    return f


def _write(path, frames):
    clipqc._write([np.clip(f, 0, 255).astype(np.uint8) for f in frames], FPS, str(path))
    return str(path)


def _clips(tmp):
    T = _texture()
    ramp = lambda i: i / (N - 1)
    base = [_subject(_view(T), i) for i in range(N)]
    lab = lambda f, dL=0.0, da=0.0, db=0.0: _shift_lab(f, dL, da, db)
    wob = []
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    for i in range(N):   # a local region (a "wall", ~1/5 of the frame) bends back and forth by up to 4 px
        a = 4.0 * np.sin(2 * np.pi * i / 6)
        m = np.exp(-(((xx - 140) / 75) ** 2 + ((yy - 180) / 110) ** 2))
        mx, my = (xx + a * m * np.sin(yy / 9)).astype(np.float32), (yy + a * m * np.cos(xx / 11)).astype(np.float32)
        wob.append(_subject(cv2.remap(_view(T), mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT), i))
    c = {
        'clean': base,
        'clean_breathe': [_subject(_view(T, tx=0.4 * np.sin(i / 3), ty=0.3 * np.cos(i / 4)), i) for i in range(N)],
        'clean_seed': [_subject(_view(_texture(5)), i) for i in range(N)],
        'pan': [_subject(_view(T, tx=-0.04 * W * ramp(i)), i) for i in range(N)],               # 4 % of the short side
        'zoom': [_subject(_view(T, s=np.exp(0.05 * ramp(i))), i) for i in range(N)],             # log s 0.05
        'roll': [_subject(_view(T, rot=1.5 * ramp(i)), i) for i in range(N)],                    # 1.5 deg
        'colour_ramp': [lab(f, db=10 * ramp(i)) for i, f in enumerate(base)],                    # dE 10 at the end
        'pump': [f * (1 + 0.06 * np.sin(2 * np.pi * i / 5)) for i, f in enumerate(base)],        # 6 % luma pumping
        'dip': [f * (0.65 if 12 <= i <= 15 else 1.0) for i, f in enumerate(base)],              # 35 % dip, 4 frames
        'freeze': [base[min(i, 18)] for i in range(N)],                                          # 13 frozen frames
        'still': [_view(T) for _ in range(N)],                                                   # nothing moves
        'wobble': wob,
    }
    return {k: _write(tmp / f'{k}.mp4', v) for k, v in c.items()}, T


def _shift_lab(f, dL=0.0, da=0.0, db=0.0):
    x = cv2.cvtColor(np.clip(f, 0, 255).astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    x += np.float32([dL, da, db])
    return np.clip(cv2.cvtColor(x, cv2.COLOR_LAB2BGR) * 255.0, 0, 255)


@pytest.fixture(scope='module')
def suite(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('smartqc')
    clips, T = _clips(tmp)
    key = str(tmp / 'key.png')
    cv2.imwrite(key, np.clip(_view(T), 0, 255).astype(np.uint8))
    off = str(tmp / 'key_off.png')   # the same still, graded warmer: dE ~10 from every clean frame
    cv2.imwrite(off, _shift_lab(_view(T), da=6, db=8).astype(np.uint8))
    ex = {k: clipqc.measure_extra(p, key) for k, p in clips.items()}
    return dict(clips=clips, ex=ex, key=key, off=off)


HINTS = dict(people=False, motion=True, skip_start=0)
EXPECT = {'pan': 'camera_move', 'zoom': 'camera_move', 'roll': 'camera_move', 'colour_ramp': 'colour_drift',
          'pump': 'luma_pump', 'dip': 'luma_dip', 'freeze': 'frozen', 'still': 'no_motion', 'wobble': 'wobble'}


@pytest.mark.parametrize('name', ['clean', 'clean_breathe', 'clean_seed'])
def test_clean_controls_report_nothing(suite, name):
    ex = suite['ex'][name]
    if name == 'clean_seed':   # its own keyframe is another texture: compare without a reference
        ex = dict(ex, ref_lab=None)
    assert clipqc.verdict_extra(ex, HINTS) == []


@pytest.mark.parametrize('name', sorted(EXPECT))
def test_each_defect_is_reported(suite, name):
    items = clipqc.verdict_extra(suite['ex'][name], HINTS)
    got = {i['cls'] for i in items}
    assert EXPECT[name] in got, (name, items)
    assert all(i['severity'] in ('info', 'warn') and i['evidence']['why'] for i in items)


def test_steady_camera_move_is_a_warning_and_doubled_when_the_compositor_moves(suite):
    pan = suite['ex']['pan']
    assert [i['severity'] for i in clipqc.verdict_extra(pan, HINTS) if i['cls'] == 'camera_move'] == ['warn']
    assert {i['cls'] for i in clipqc.verdict_extra(pan, dict(HINTS, cam_move=True))} >= {'doubled_move'}


def test_colour_against_the_keyframe(suite, tmp_path):
    clip = suite['clips']['clean']
    assert not [i for i in clipqc.verdict_extra(clipqc.measure_extra(clip, suite['key']), HINTS)]
    items = clipqc.verdict_extra(clipqc.measure_extra(clip, suite['off']), HINTS)
    assert [i['cls'] for i in items] == ['colour_ref'] and items[0]['evidence']['de'] > 6


def test_opt_outs_hints_and_thresholds(suite):
    pump = suite['ex']['pump']
    assert not clipqc.verdict_extra(pump, dict(HINTS, pump=False))
    assert not clipqc.verdict_extra(pump, dict(HINTS, allow_dip=True))
    assert not clipqc.verdict_extra(pump, HINTS, th=dict(pump_pct=50))
    pan = suite['ex']['pan']
    assert not clipqc.verdict_extra(pan, dict(HINTS, camera_move=False))
    assert not clipqc.verdict_extra(suite['ex']['still'], dict(HINTS, motion=False))
    assert clipqc.verdict_extra(dict(ok=False), HINTS) == []


def test_identity_curve():
    ex = dict(suite_free_extra(), identity=[0.62, 0.6, 0.55, 0.49])
    assert [i['cls'] for i in clipqc.verdict_extra(ex, HINTS)] == ['identity_drift']
    assert not clipqc.verdict_extra(dict(ex, identity=[0.6, 0.61, 0.58, 0.57]), HINTS)
    assert not clipqc.verdict_extra(ex, dict(HINTS, identity_curve=False))


def suite_free_extra():
    """a measure_extra result with nothing to report (no clip needed)"""
    n = 12
    return dict(ok=True, frames=n, camera=dict(move_pct=0.1, end_pct=0.1, mono_move=1, log_s=0, mono_scale=0,
                                               rot_deg=0, mono_rot=0),
                lab=[[50, 0, 0]] * n, contrast=[20] * n, chroma=[10] * n, ref_lab=None, luma=[50] * n,
                luma_hf=[0] * n, energy=[0] + [2] * (n - 1), moving=[0] + [5] * (n - 1), wobble=[0] * n)


def test_measurement_is_memoised_and_keys_on_content(suite, tmp_path):
    import shutil
    from vf import memo
    p = suite['clips']['pan']
    q = str(tmp_path / 'moved.mp4')
    shutil.copyfile(p, q)
    h0 = memo.STATS['hit']
    assert clipqc.measure_extra(q, suite['key']) == suite['ex']['pan']   # same content elsewhere: a cache hit
    assert memo.STATS['hit'] == h0 + 1


# ------------------------------------------------------------------ vf check: colour_jump + keyframe outliers
def test_scene_runs():
    g = {'motion': 'm'}
    shots = [dict(id='a', gen=g), dict(id='b', gen=g), dict(id='card'), dict(id='c', gen=g), dict(id='card2'),
             dict(id='d', gen=dict(g, image_from='a')), dict(id='e', scene='x', gen=g), dict(id='f', gen=dict(g, scene='x')),
             dict(id='h', gen=g)]
    sc = checks.scenes(shots)
    assert sc['a'] == sc['b'] == sc['d'] and sc['c'] != sc['a'] and 'card' not in sc   # a card ends a run
    assert sc['e'] == sc['f'] == 'scene:x' and sc['h'] not in (sc['e'], sc['a'], sc['c'])


def _episode(tmp, shots):
    import yaml
    ep = tmp / 'ep'
    (ep / 'out').mkdir(parents=True, exist_ok=True)
    (ep / 'episode.yaml').write_text(yaml.safe_dump(dict(shots=shots)))
    return str(ep / 'episode.yaml')


def test_colour_jump_on_a_two_shot_render(tmp_path, monkeypatch):
    monkeypatch.setattr(checks, 'CHECK_CACHE', str(tmp_path / 'check'))
    T = _texture()
    a = [_view(T) for _ in range(48)]
    b_ok = [_view(T, tx=3) for _ in range(48)]
    b_bad = [_shift_lab(f, dL=-8, da=8, db=10) for f in b_ok]
    y = _episode(tmp_path, [dict(id='s1', dur=2, gen={'motion': 'x'}), dict(id='s2', dur=2, gen={'motion': 'y'})])
    shots = checks.shots_of(y)
    ok = checks.colour(_write(tmp_path / 'ok.mp4', a + b_ok), shots, os.path.dirname(y))
    bad = checks.colour(_write(tmp_path / 'bad.mp4', a + b_bad), shots, os.path.dirname(y))
    assert ok and all(r['ok'] and r['warn'] for r in ok)
    j = [r for r in bad if r['gate'] == 'colour_jump']
    assert len(j) == 1 and not j[0]['ok'] and j[0]['shot'] == 's2' and j[0]['de'] > 10
    # a card between the shots ends the scene run: no jump is measured across it
    y2 = _episode(tmp_path / 'b', [dict(id='s1', dur=2, gen={}), dict(id='t', dur=0.5), dict(id='s2', dur=1.5, gen={})])
    assert not [r for r in checks.colour(str(tmp_path / 'bad.mp4'), checks.shots_of(y2), os.path.dirname(y2))
                if r['gate'] == 'colour_jump']


def test_keyframe_colour_outlier_per_scene(tmp_path):
    T = _texture()
    paths = []
    for k in range(4):
        f = _view(T, tx=4 * k)
        if k == 2:
            f = _shift_lab(f, da=10, db=-10)
        paths.append(str(tmp_path / f'k{k}.png'))
        cv2.imwrite(paths[-1], f.astype(np.uint8))
    ids = ['s1', 's2', 's3', 's4']
    y = _episode(tmp_path, [dict(id=i, dur=1, gen={'image': p}) for i, p in zip(ids, paths)])
    json.dump(dict(shots={i: {'_image': p} for i, p in zip(ids, paths)}),
              open(os.path.join(os.path.dirname(y), 'out', 'shots.json'), 'w'))
    res = checks.keyframe_outliers(checks.shots_of(y), os.path.dirname(y))
    bad = [r for r in res if not r['ok']]
    assert [r['shot'] for r in bad] == ['s3'] and bad[0]['warn'] and 'keyframe s3' in bad[0]['detail']


def test_colour_gates_have_checker_sources():
    assert 'colour' in checks.CHECKER_SRC


def test_build_records_report_only_notes(suite):
    from vf import stages
    s = dict(id='s1', dur=1, gen=dict(motion='steam rises', _image=suite['key']))
    take = dict(out=suite['clips']['pan'], qc=dict(score=0.5, fail=False))
    logs = []
    notes = stages._smart_notes(dict(shots=[s]), s, take, logs.append)
    assert [n['cls'] for n in notes] == ['camera_move'] and 'report only' in logs[0]
    assert take['qc'] == dict(score=0.5, fail=False)   # the QC verdict and score are untouched
    s['camera'] = {'move': 'push_in'}
    assert [n['cls'] for n in stages._smart_notes(dict(shots=[s]), s, take, logs.append)] == ['doubled_move']
    s['gen']['qc'] = {'camera_move': False}
    assert stages._smart_notes(dict(shots=[s]), s, take, logs.append) == []
    s['gen']['qc'] = {'smart': False}
    assert stages._smart_notes(dict(shots=[s]), s, take, logs.append) is None
    s['gen']['qc'] = {}
    assert stages._smart_notes(dict(shots=[s]), s, dict(take, out=suite['key'] + '.gone.mp4'), logs.append) == []


def test_smart_notes_never_stop_a_build(monkeypatch):
    from vf import clipqc, stages
    monkeypatch.setattr(clipqc, 'measure_extra', lambda *a, **k: (_ for _ in ()).throw(RuntimeError('bad clip')))
    out = []
    s = dict(id='s1', dur=2.0, gen=dict(motion='x'))
    assert stages._smart_notes(dict(shots=[s], gen={}), s, dict(out='c.mp4', qc={}), out.append) is None
    assert 'smart checks skipped (RuntimeError: bad clip)' in out[0]


def test_vf_check_survives_a_failing_colour_check(tmp_path, monkeypatch):
    monkeypatch.setattr(checks, 'CHECK_CACHE', str(tmp_path / 'check'))
    T = _texture()
    y = _episode(tmp_path, [dict(id='s1', dur=2, gen={'motion': 'x'}), dict(id='s2', dur=2, gen={'motion': 'y'})])
    v = _write(tmp_path / 'v.mp4', [_view(T) for _ in range(96)])
    monkeypatch.setattr(checks, 'colour', lambda *a, **k: 1 / 0)
    out = []
    r = checks.check(y, v, do_sync=False, log=out.append)
    assert 'pass_' in r and any('colour checks skipped: ZeroDivisionError' in x for x in out)


def test_keyframe_outliers_prefer_the_fresh_keyframes(tmp_path):
    """vf keyframes passes the stills it just made: an old out/shots.json does not hide a new outlier"""
    T = _texture()
    paths = []
    for k in range(4):
        f = _view(T, tx=4 * k)
        paths.append(str(tmp_path / f'k{k}.png'))
        cv2.imwrite(paths[-1], f.astype(np.uint8))
    odd = str(tmp_path / 'odd.png')
    cv2.imwrite(odd, _shift_lab(_view(T, tx=8), da=10, db=-10).astype(np.uint8))
    ids = ['s1', 's2', 's3', 's4']
    y = _episode(tmp_path, [dict(id=i, dur=1, gen={'image': p}) for i, p in zip(ids, paths)])
    json.dump(dict(shots={i: {'_image': p} for i, p in zip(ids, paths)}),
              open(os.path.join(os.path.dirname(y), 'out', 'shots.json'), 'w'))
    sh = checks.shots_of(y)
    assert all(r['ok'] for r in checks.keyframe_outliers(sh, os.path.dirname(y)))
    bad = [r['shot'] for r in checks.keyframe_outliers(sh, os.path.dirname(y), dict(s3=odd)) if not r['ok']]
    assert bad == ['s3']


def test_vf_keyframes_warns_about_an_outlier(tmp_path, monkeypatch, capsys):
    from vf import build, stages, picks
    T = _texture()
    paths = []
    for k in range(4):
        f = _view(T, tx=4 * k)
        if k == 2:
            f = _shift_lab(f, da=10, db=-10)
        paths.append(str(tmp_path / f'k{k}.png'))
        cv2.imwrite(paths[-1], f.astype(np.uint8))
    y = _episode(tmp_path, [dict(id=f's{i}', dur=1, gen={'motion': 'steam rises'}) for i in range(4)])
    monkeypatch.setattr(stages, 'keyframes', lambda spec, formats: [(s, p) for s, p in zip(spec['shots'], paths)])
    monkeypatch.setattr(stages, 'contact_sheet', lambda items, out: None)
    monkeypatch.setattr(picks, 'write_keyframes', lambda spec, shots: None)
    monkeypatch.setattr(build, '_register_build', lambda *a, **k: False)
    monkeypatch.setenv('VF_THERMAL', '0')
    build.main(['keyframes', y, '--formats', 'short'])
    out = capsys.readouterr()
    assert 's2: keyframe dE' in out.out + out.err
