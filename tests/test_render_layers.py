"""Render cache correctness: the prefix cache never freezes an animated layer; the shot key ignores build records;
segment QC verdicts follow the QC code."""
import json, os

import numpy as np
import pytest
from PIL import Image

from vf import layers, qc, render, spec as S

# layer types whose settings below are static: drawn at two times with a fresh ctx they must be identical
STATIC = dict(solid=dict(color='#808080', opacity=0.5), gradient=dict(top='#203040', glow='#ffffff'),
              adjust=dict(exposure=1.5, radial=dict(center=[0.5, 0.5], radius=0.3)),
              image=dict(src='plate.png'), video=None, sprite=None)   # video/sprite: keyed by their frame index
# one animated setup per time-dependent type, and keyframes nested inside a layer's settings
ANIMATED = dict(
    ripples=dict(type='ripples', rate=200, life=0.45, radius=0.1),
    glitch=dict(type='glitch', strength=0.8),
    rain=dict(type='rain', intensity=0.9, opacity=0.9),
    text=dict(type='text', text='HELLO', in_scene=True, size=0.3, font=S.fallback_font('x.ttf'), anim='fade',
              **{'in': 1.5, 'out': 0}),   # fades in by itself (no keyframes)
    solid_nested=dict(type='solid', color='#ffffff', radial=dict(center=[[0, [0.2, 0.5]], [2, [0.8, 0.5]]], radius=0.2)),
    adjust_nested=dict(type='adjust', exposure=3.0, radial=dict(center=[[0, [0.2, 0.5]], [2, [0.8, 0.5]]], radius=0.2)),
    solid_top=dict(type='solid', color='#ffffff', opacity=[[0, 0.0], [2, 1.0]]),
)


def _spec(tmp_path, shot):
    Image.new('RGB', (64, 48), (90, 120, 150)).save(tmp_path / 'plate.png')
    return dict(shots=[shot], fps=30, root=str(tmp_path), series_dir=str(tmp_path), fonts={}, look={}, _captions={})


def _ctx(spec):
    return dict(spec=spec, W=128, H=96, fmt='yt', captions={}, space='linear', fps=30)


def _frame(spec, shot, u, ctx):
    return np.asarray(render.compose(spec, shot, u, 'yt', ctx)).copy()


@pytest.mark.parametrize('name', sorted(ANIMATED))
def test_animated_layer_over_static_plate_is_redrawn(tmp_path, name):
    if name == 'text' and not ANIMATED['text']['font']:
        pytest.skip('no open fallback font installed (DejaVu / Arial)')
    shot = dict(id='s1', dur=2.0, start=0, layers=[dict(type='image', src='plate.png'), ANIMATED[name]])
    spec = _spec(tmp_path, shot)
    ctx = _ctx(spec)   # one ctx for the whole shot, as render_segment uses
    a, b = _frame(spec, shot, 0.5, ctx), _frame(spec, shot, 1.5, ctx)
    assert not np.allclose(a, b), f'{name}: frame at 0.5 s reused at 1.5 s'
    assert np.allclose(b, _frame(spec, shot, 1.5, _ctx(spec)))   # same as a fresh render


def test_every_layer_type_is_classified(tmp_path):
    """A new layer type must be listed in layers.ANIMATED (reads time itself) or proven static here."""
    assert set(layers.DRAW) == set(STATIC) | layers.ANIMATED
    for t, kw in STATIC.items():
        if kw is None:
            continue
        L = dict(type=t, **kw)
        spec = _spec(tmp_path, dict(id='s', dur=2.0, start=0, layers=[L]))
        base = np.full((96, 128, 3), 0.3, np.float32)
        a = np.asarray(layers.DRAW[t](base, L, 0.1, _ctx(spec)))
        b = np.asarray(layers.DRAW[t](base, L, 1.7, _ctx(spec)))
        assert np.allclose(a, b), f'{t} changes over time: add it to layers.ANIMATED'


def test_nested_keyframes_are_detected():
    assert render._animated({'center': [[0, [0.2, 0.5]], [1, [0.8, 0.5]]]})
    assert render._animated([[0, 1.0], [1, 2.0]])
    assert not render._animated({'center': [0.5, 0.5], 'radius': 0.2})
    assert not render._animated([1, 1, 1])


# ------------------------------------------------------------------ shot key
def _key_spec(clip, reason):
    shot = dict(id='s1', dur=2.0, start=0, layers=[dict(type='video', src=clip, fps=24)],
                gen=dict(keyframe='a room', seed=3, _image='kf.png',
                         _take=dict(seed=3, clip=clip, unjudged=True, flags=[f'unjudged: {reason}']),
                         _kf_pick=dict(chosen=1), _cast_r0=['c.png']))
    return dict(root='/ep', series_dir='/s', shots=[shot], look={}, fonts={}, _captions={})


def test_shot_key_ignores_build_records_but_not_the_clip():
    k = render.shot_key(_key_spec('a.mp4', 'judge killed it (pid 1234)'), 0, 'yt')
    assert k == render.shot_key(_key_spec('a.mp4', 'judge killed it (pid 5678)'), 0, 'yt')
    assert '_take' not in k['shot']['gen'] and k['shot']['gen']['seed'] == 3
    assert k != render.shot_key(_key_spec('b.mp4', 'judge killed it (pid 1234)'), 0, 'yt')


# ------------------------------------------------------------------ segment QC sidecar
def test_segment_qc_rechecked_when_qc_code_changes(tmp_path, monkeypatch):
    spec = dict(shots=[dict(id='s1', dur=1.0, start=0)], _captions={})
    seg = str(tmp_path / 'seg.mp4')
    q = qc.QC(spec, 'yt')
    lum = [100.0] * 10 + [0.5] * 10    # black frames
    json.dump(dict(code=q.code(), shot=0, fps=20, lum=lum, items=q.check_shot(0, lum, 20)), open(seg + '.qc.json', 'w'))
    assert any(i['msg'] == 'black frame' for i in q.report(str(tmp_path / 'out'), [seg]))
    # an older QC wrote other verdicts: they are recomputed from the stored luminance and saved
    r = json.load(open(seg + '.qc.json'))
    json.dump(dict(r, code='old', items=[dict(severity='error', where='yt:s1', msg='stale rule')]), open(seg + '.qc.json', 'w'))
    items = qc.QC(spec, 'yt').report(str(tmp_path / 'out'), [seg])
    assert not any(i['msg'] == 'stale rule' for i in items) and any(i['msg'] == 'black frame' for i in items)
    assert json.load(open(seg + '.qc.json'))['code'] == q.code()
    # the stored verdicts are used as they are while the code is the same
    json.dump(dict(r, items=[dict(severity='warn', where='yt:s1', msg='kept')]), open(seg + '.qc.json', 'w'))
    assert [i['msg'] for i in qc.QC(spec, 'yt').report(str(tmp_path / 'out'), [seg])] == ['kept']
    # older sidecars (a bare list) still report
    json.dump([dict(severity='warn', where='yt:s1', msg='legacy')], open(seg + '.qc.json', 'w'))
    assert [i['msg'] for i in qc.QC(spec, 'yt').report(str(tmp_path / 'out'), [seg])] == ['legacy']
    assert os.path.exists(tmp_path / 'out' / 'qc_yt.json')


def test_render_segment_stores_qc_code_and_luminance(tmp_path):
    spec = dict(shots=[dict(id='s1', dur=0.2, start=0, layers=[dict(type='solid', color='#000000')])], fps=10,
                root=str(tmp_path), series_dir=str(tmp_path), fonts={}, look={}, _captions={}, watermark=False)
    q = qc.QC(spec, 'yt')
    out = str(tmp_path / 'seg.mp4')
    render.render_segment.__wrapped__('k', 0, 'yt', 10, 0.05, 'code', [], out=out, _spec=spec, _qc=q)
    r = json.load(open(out + '.qc.json'))
    assert r['code'] == q.code() and r['shot'] == 0 and r['fps'] == 10 and len(r['lum']) == 2
    assert r['items'] == q.check_shot(0, r['lum'], 10)
