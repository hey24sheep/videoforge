"""Review 18: lint catches render-name typos, vf cut survives a hand-edited picks.yaml, the watermark is on by
default, and the caption builder splits text and cuts as documented."""
import json, os, sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vf import captions, picks, render  # noqa: E402
from tests.test_lint_doctor import _has, _hits, _shot, _spec  # noqa: E402


def test_lint_catches_render_name_typos():
    bad = _shot(extra=dict(layers=[dict(type='imgae', src='x.png')], camera=dict(move='push_inn'),
                           transition=dict(type='wipe', dur=0.5)))
    errs = _hits(_spec([bad]), level='error')
    assert any("layer type 'imgae'" in m for m in errs) and any("camera move 'push_inn'" in m for m in errs)
    assert any("transition type 'wipe'" in m for m in errs)
    ok = _shot(extra=dict(layers=[dict(type='image', src='x.png')], camera=dict(move='push_in'),
                          transition=dict(type='dip', dur=0.5)))
    assert not _has(_spec([ok]), 'is unknown')
    spec = _spec([_shot()])
    spec['camera'] = dict(move='drfit')   # an episode default reaches every shot
    assert _has(spec, "camera move 'drfit'", level='error')


def test_pin_takes_survives_a_hand_edited_released_row(tmp_path):
    (tmp_path / 'out').mkdir()
    (tmp_path / 'picks.yaml').write_text(yaml.safe_dump(dict(released=dict(s0=5))))
    json.dump(dict(s0=dict(seed=1, job='j', window=[0, 9])), open(tmp_path / 'out' / 'clip_qc.json', 'w'))
    assert picks.pin_takes(str(tmp_path), log=lambda *a: None) == ['s0']
    assert picks.released(str(tmp_path))['s0'][0]['job'] == 'j'


def test_watermark_is_on_by_default(monkeypatch):
    monkeypatch.delenv('VF_WATERMARK', raising=False)
    wm = render.watermark({})
    assert wm and wm['text'] == render.WATERMARK == 'hey24sheep.com/videoforge'
    assert render.watermark(dict(watermark=False)) is None
    monkeypatch.setenv('VF_WATERMARK', '0')
    assert render.watermark({}) is None


def test_caption_chunks_and_cuts():
    assert captions._chunks('One two three four. Five six') == ['One two three', 'four.', 'Five six']
    spec = dict(shots=[dict(id='a', start=0.0, dur=2.0), dict(id='b', start=2.0, dur=2.0)])
    parts = captions._to_shots(spec, 1.0, 3.0, dict(text='x'))   # across the cut: no re-fade, local times
    assert [(s, L['at'], L['until']) for s, L in parts] == [('a', 1.0, 2.0), ('b', 0.0, 1.0)]
    assert parts[0][1]['out'] == 0.0 and parts[1][1]['in'] == 0.0
    parts = captions._to_shots(spec, 1.0, 2.2, dict(text='x'))   # a 0.2 s orphan tail is dropped
    assert [s for s, _ in parts] == ['a'] and parts[0][1]['out'] > 0


def test_lint_names_match_the_reference_doc():
    """every transition and camera move docs/reference.md lists passes lint, and a list-valued type is reported"""
    import re
    from vf import camera, lint
    doc = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'docs', 'reference.md'),
               encoding='utf-8').read()
    listed = re.search(r'transition: \{type: fade, dur: 0\.5\}\s+# ([\w |]+)', doc).group(1).split(' | ')
    assert set(listed) == set(lint.TRANSITIONS)
    for t in listed:
        assert not _has(_spec([_shot(extra=dict(transition=dict(type=t, dur=0.5)))]), 'is unknown')
    moves = re.search(r'# moves: ([^\n]+)\n\s+#\s+([^;]+);', doc)
    words = (moves.group(1) + ' ' + moves.group(2)).split()
    names = {w for x in words for w in ([x] if '/' not in x else
             [x.split('/')[0]] + [x.split('_')[0] + '_' + y for y in x.split('_', 1)[1].split('/')[1:]])}
    assert names == set(camera.MOVES)
    assert _has(_spec([_shot(extra=dict(layers=[dict(type=['gradient'])]))]), "layer type ['gradient']", level='error')


def test_lint_reports_scalar_transition_and_camera():
    """`transition: fade` crashed the render after voices and clips; `camera: truck_left` silently made no move"""
    errs = _hits(_spec([_shot(extra=dict(transition='fade', camera='truck_left'))]), level='error')
    assert any('transition: ' in m and 'not a mapping' in m for m in errs)
    assert any('camera: ' in m and 'camera: {move: truck_left}' in m for m in errs)
    ok = _shot(extra=dict(transition=None, camera=False))
    assert not _has(_spec([ok]), 'not a mapping')


def test_transition_without_dur_is_flagged():
    assert _has(_spec([_shot(extra=dict(transition=dict(type='fade')))]), 'has no `dur`', level='warn')
    assert not _has(_spec([_shot(extra=dict(transition=dict(type='cut')))]), 'has no `dur`')
    assert _has(_spec([_shot(extra=dict(transition=dict(type='wipe')))]), "type 'wipe' is unknown", level='error')


def test_episode_camera_false_locks_and_a_scalar_is_named(tmp_path):
    import pytest
    from vf import camera, spec as sp
    style = dict(camera=dict(move='push_in', handheld=0.15))
    assert sp._camera(style, {}, dict(camera=False)) is False
    assert camera.settings(dict(camera=False), dict(id='s1')) is None          # every shot locked
    assert sp._camera(style, dict(camera=False), dict(camera=dict(move='drift'))) == dict(move='drift')
    assert sp._camera(style, {}, {}) == dict(move='push_in', handheld=0.15)   # unchanged default
    with pytest.raises(ValueError, match=r"episode.yaml camera: 'push_in' is not a mapping"):
        sp._camera(style, {}, dict(camera='push_in'))


def test_generator_cam_false_locks_and_first_shot_transition_warns():
    from vf import autolayout
    assert autolayout.insert('a', kf='x', cam=False)['camera'] is False
    assert autolayout.insert('a', kf='x')['camera']['move'] == 'push_in'          # default unchanged
    assert autolayout.talk_shot('t', 'mara', 'f', 'kf', 'hi', 'd', 'm', None, cam=False)['camera'] is False
    first = _shot('s1', extra=dict(transition=dict(type='fade', dur=1.0)))
    second = _shot('s2', extra=dict(transition=dict(type='fade', dur=0.5)))
    spec = _spec([first, second])
    assert _has(spec, 'first shot is ignored', level='warn')
    assert not _has(spec, 'first shot is ignored', sid='s2')


def test_first_shot_cut_needs_no_warning():
    for tr in (dict(type='cut'), dict(type='cut', dur=0.5)):
        assert not _has(_spec([_shot(extra=dict(transition=tr))]), 'first shot is ignored')
    assert not _has(_spec([_shot()]), 'first shot is ignored')


def test_ffmpeg_minimum_is_the_same_in_docs_and_vf_setup():
    import re
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    said = {f: set(re.findall(r'ffmpeg (?:an ffmpeg )?(\d+(?:\.\d+)?)\+', open(os.path.join(root, f), encoding='utf-8').read()))
            for f in ('README.md', 'docs/setup.md', 'vf/runner.py')}
    said['README.md'] |= set(re.findall(r'ffmpeg (\d+(?:\.\d+)?) or newer', open(os.path.join(root, 'README.md'), encoding='utf-8').read()))
    assert set().union(*said.values()) == {'6.1'}, said


def test_a_module_run_with_dash_m_keys_like_its_import():
    """VF_GEN_PERSIST=0 runs `python -m vf.gen.video jobs.json`: its memo keys must equal the warm worker's"""
    import json, subprocess
    from vf.memo import key_for
    import importlib.util
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location('tests.memo_main_fixture',
                                                  os.path.join(root, 'tests', 'memo_main_fixture.py'))
    fx = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = fx
    spec.loader.exec_module(fx)
    fn = getattr(fx.clip, '__wrapped__', fx.clip)
    out = subprocess.run([sys.executable, '-m', 'tests.memo_main_fixture'], cwd=root, capture_output=True, text=True,
                         env=dict(os.environ, PYTHONPATH=root), timeout=120)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout.strip().splitlines()[-1]) == key_for(fn, ('a.png', 'p'), {'seed': 1})
