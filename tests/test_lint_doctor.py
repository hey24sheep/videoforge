"""Shot doctor (vf/lint.py `_doctor_rules`, `vf lint --rewrite`): one positive and one negative phrase per rule,
and the rewrite proposals. CPU only, no models."""
import hashlib, os, subprocess, sys

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from vf import k6, lint as L  # noqa: E402


def _spec(shots, dialogue=(), cast=None, gen=None):
    series = {'characters': {'mara': 'a tall woman in a grey coat', 'tom': 'a stocky man'}}
    if cast:
        series['cast'] = cast
    return dict(style=None, series=series, gen=gen or {}, shots=shots, dialogue=list(dialogue), duration=20)


def _shot(sid='s1', dur=3.0, extra=None, **g):
    return dict(id=sid, dur=dur, start=0, gen=dict(_image='/x/kf1.png', **g), **(extra or {}))


def _hits(spec, sid='s1', level=None):
    return [m for lvl, w, m in L.lint(spec, ()) if w == sid and (level is None or lvl == level)]


def _has(spec, needle, **kw):
    return any(needle in m for m in _hits(spec, **kw))


CAST = {'mara': {'refs': []}, 'tom': {'refs': []}}

# (needle in the message, positive shot, negative shot, cast sheet or None)
CASES = [
    ('text on screen', _shot(keyframe='a shop window with a neon sign above the door', motion='rain falls'),
     _shot(keyframe='a shop window, no sign, rain on the glass', motion='rain falls'), None),
    ('text on screen', _shot(keyframe='a note on the desk that reads "RUN"', motion='rain falls'),
     _shot(keyframe='a note on the desk', motion='rain falls', ink={'text': 'RUN'}), None),
    ('crowd', _shot(keyframe='a crowded market at dusk', motion='awnings sway'),
     _shot(keyframe='an empty market at dusk, no crowd', motion='awnings sway'), None),
    ('crowd', _shot(keyframe='three men at a bar', motion='lamps glow'),
     _shot(keyframe='two men at a bar', motion='lamps glow'), None),
    ('two cast members', _shot(keyframe='{mara} and {tom} at the table', motion='rain falls'),
     _shot(keyframe='{mara} at the table', motion='rain falls'), CAST),
    ('profile / back-of-head', _shot(keyframe='{mara} seen from behind at the window', motion='rain falls'),
     _shot(keyframe='{mara} faces the window, three-quarter view', motion='rain falls'), CAST),
    ('transformation', _shot(keyframe='a wolf on a hill', motion='the wolf morphs into a man'),
     _shot(keyframe='a wolf on a hill', motion='the wolf breathes, grass sways'), None),
    ('flicker light', _shot(keyframe='a hallway', motion='the bulb flickers overhead'),
     _shot(keyframe='a hallway', motion='the bulb flickers overhead', extra={'allow_dip': True}), None),
    ('flicker light', _shot(keyframe='a field at night', motion='lightning far away, grass sways'),
     _shot(keyframe='a field at night', motion='steady moonlight, grass sways'), None),
    ('under the 1.0 s', _shot(dur=0.9, keyframe='a cup', motion='steam rises from the cup', profile='k6'),
     _shot(dur=1.2, keyframe='a cup', motion='steam rises from the cup', profile='k6'), None),
    ('`last_image` is ignored', _shot(keyframe='a door', motion='rain falls', engine='ltx', last_image='end.png'),
     _shot(keyframe='a door', motion='rain falls', engine='wan22', last_image='end.png'), None),
]


@pytest.mark.parametrize('needle,pos,neg,cast', CASES, ids=[f'{c[0]}-{i}' for i, c in enumerate(CASES)])
def test_doctor_rule_positive_and_negative(needle, pos, neg, cast):
    assert _has(_spec([pos], cast=cast), needle), _hits(_spec([pos], cast=cast))
    assert not _has(_spec([neg], cast=cast), needle), _hits(_spec([neg], cast=cast))


def test_profile_needs_a_cast_member():
    # "seen from behind" with no cast face to score (showreel's astronaut) says nothing
    assert not _has(_spec([_shot(keyframe='a lone astronaut seen from behind', motion='snow drifts')], cast=CAST),
                    'profile / back-of-head')


def test_doubled_camera_move():
    pos = _shot(keyframe='a street', motion='slow push-in on the door', extra={'camera': {'move': 'push_in'}})
    neg = _shot(keyframe='a street', motion='slow push-in on the door')
    assert _has(_spec([pos]), 'the move is doubled')
    assert _has(_spec([neg]), 'camera move in the motion prompt') and not _has(_spec([neg]), 'doubled')


def test_fastwan_cpu_cost_is_info(monkeypatch):
    monkeypatch.setattr(k6, '_nvidia', lambda: False)
    assert _has(_spec([_shot(dur=3.0, keyframe='a lake', motion='ripples', engine='fastwan')]), 'fastwan on the CPU',
                level='info')
    assert not _has(_spec([_shot(dur=1.2, keyframe='a lake', motion='ripples', engine='fastwan')]), 'fastwan')
    monkeypatch.setattr(k6, '_nvidia', lambda: True)
    assert not _has(_spec([_shot(dur=3.0, keyframe='a lake', motion='ripples', engine='fastwan')]), 'fastwan')


def test_face_closeup_without_hires_is_info():
    pos = _shot(keyframe="close-up of {mara}'s face, rain on her cheeks", motion='she blinks', profile='k6')
    assert _has(_spec([pos]), 'hires: true', level='info')
    assert not _has(_spec([dict(pos, gen=dict(pos['gen'], hires=True))]), 'hires')
    # a close-up of an object is not a face
    assert not _has(_spec([_shot(keyframe='extreme close-up of an empty helmet on the ice', motion='frost glitters',
                                 profile='k6')]), 'hires')


def test_rewrites_table():
    spec = _spec([
        _shot('a', keyframe='a shop sign that reads "OPEN" above {mara}',
              motion='{mara} walks toward the door, the camera pushes in slowly; rain falls.'),
        dict(_shot('b', motion='She grabs the rail; he speaks softly. Rain runs down the glass.'), start=3),
        dict(_shot('c', motion='Rain runs down the glass.'), start=6),
    ], dialogue=[{'at': 3.5, 'text': 'hi', 'who': 'tom'}])
    R = {r['id']: r for r in L.rewrites(spec)}
    assert R['a']['motion']['new'] == '{mara} stands, weight shifts; rain falls.'
    assert R['a']['keyframe']['new'] == 'a shop sign with no lettering above {mara}'
    assert R['a']['ink']['text'] == 'OPEN' and R['a']['rules'] == ['camera', 'gait', 'text', 'ink']
    assert R['b']['motion']['new'] == 'Her grip tightens; his lips pressed together. Rain runs down the glass.'
    assert 'c' not in R   # "rain runs down" is not a gait


def test_mouth_rewrite_only_with_a_voice_line():
    spec = _spec([_shot(motion='he speaks softly')])
    assert not L.rewrites(spec)


def test_cli_rewrite_writes_proposals_and_leaves_episode_alone(tmp_path):
    sdir = tmp_path / 's'
    (sdir / 'ep01').mkdir(parents=True)
    yaml.safe_dump({'name': 'S'}, open(sdir / 'series.yaml', 'w'))
    ep = sdir / 'ep01' / 'episode.yaml'
    yaml.safe_dump({'title': 'x', 'shots': [{'id': 's1', 'dur': 3, 'gen': {
        'keyframe': 'a rainy street at night', 'motion': 'a man walks along the street, the camera pans left'}}]},
        open(ep, 'w'))
    before = hashlib.sha256(ep.read_bytes()).hexdigest()
    r = subprocess.run([sys.executable, '-m', 'vf', 'lint', str(ep), '--rewrite'], cwd=ROOT, capture_output=True,
                       text=True, env=dict(os.environ, VF_JOB='0'))
    assert r.returncode == 0, r.stdout + r.stderr
    assert '-a man walks along the street, the camera pans left' in r.stdout
    assert '+a man stands, weight shifts' in r.stdout
    out = yaml.safe_load(open(sdir / 'ep01' / 'out' / 'lint_rewrites.yaml'))
    assert out['shots'][0]['motion']['new'] == 'a man stands, weight shifts'
    assert hashlib.sha256(ep.read_bytes()).hexdigest() == before
