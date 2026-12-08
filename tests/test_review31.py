"""Review 31: the wan engine's runner contract, frozen-gate scope, lint catching late crashes, CLI job lookup,
and per-take voice failures."""
import os, sys, types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _video(monkeypatch):
    """vf.gen.video without torch / huggingface_hub (the runner's own logic only)."""
    for m in ('huggingface_hub',):
        if m not in sys.modules:
            hf = types.ModuleType(m)
            hf.hf_hub_download = hf.snapshot_download = lambda *a, **k: None
            monkeypatch.setitem(sys.modules, m, hf)
    import importlib
    return importlib.import_module('vf.gen.video')


def test_wan_runner_copies_the_clip_to_the_jobs_out(monkeypatch, tmp_path):
    v = _video(monkeypatch)
    made = tmp_path / 'memo.mp4'
    made.write_bytes(b'clip')
    seen = {}

    def fake_i2v(**kw):
        seen.update(kw)
        return str(made)
    monkeypatch.setattr(v, 'i2v', fake_i2v)
    monkeypatch.setattr(v, 'cached_path', lambda j: str(tmp_path / 'none.mp4'))
    monkeypatch.setattr(v, 'encode_prompts', lambda p: None)
    monkeypatch.setattr(v, 'resolve', lambda j: (j, dict(fps=24)))
    monkeypatch.setattr(v, '_peak_ram_gb', lambda: 0)
    monkeypatch.setattr(v, '_free', lambda *a: None)
    dest = str(tmp_path / 'shot.part.mp4')
    res = v.run_jobs([dict(image='a.png', prompt='p', seed=1, out=dest)], emit=lambda r: None)
    assert res[0]['ok'], res
    assert 'out' not in seen   # never passed twice (memo_file passes its own out=)
    assert res[0]['out'] == dest and open(dest, 'rb').read() == b'clip'


def test_frozen_gate_skips_still_and_card_shots(monkeypatch):
    import numpy as np
    from vf import checks
    still = np.full((120, 96, 54), 80, np.float32)   # 2 s of one unchanging picture at 60 fps
    monkeypatch.setattr(checks, '_series', lambda v: (60.0, still.mean((1, 2)), still))
    shot = lambda gen: dict(id='s1', start=0.0, end=2.0, allow_black=False, allow_dip=False, gen=gen)
    assert checks.playback('x.mp4', [shot(False)]) == []          # a title card holds on purpose
    assert [f['gate'] for f in checks.playback('x.mp4', [shot(True)])] == ['frozen']   # an AI clip must move


def _ep(tmp_path, dialogue, voices=None):
    import yaml
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / 'series.yaml').write_text(yaml.safe_dump(dict(voices=voices or {})))
    ep = tmp_path / 'ep'
    ep.mkdir()
    (ep / 'episode.yaml').write_text(yaml.safe_dump(dict(shots=[dict(id='s1', dur=2)], dialogue=dialogue)))
    return str(ep / 'episode.yaml')


def test_spec_rejects_dialogue_the_mix_would_crash_on(tmp_path):
    import pytest
    from vf import spec
    with pytest.raises(ValueError) as e:
        spec.load(_ep(tmp_path, [dict(who='n', dur=2, text='Hello.'), dict(who='n', at=1, text='Hi', fx='telephone')],
                      voices=dict(n=dict(ref='default', fx='walkie'))))
    m = str(e.value)
    assert '`at`' in m and "unknown fx 'telephone'" in m and "voices.n: unknown fx 'walkie'" in m
    spec.load(_ep(tmp_path / 'ok', [dict(who='n', at=0.5, text='Hi', fx=None), dict(who='n', at=1, text='Yo', fx='room')]))


def test_lipsync_and_talk_lines_pick_the_line_inside_the_shot():
    from tests.test_lint_doctor import _has, _shot, _spec
    from vf.spec import line_for
    dia = [dict(who='mara', at=1.0, text='Yes.'), dict(who='mara', at=9.0, text='Yes.')]
    s = _shot('b', dur=3.0)
    s['start'] = 8.0
    assert line_for(_spec([s], dia), s, 'Yes')['at'] == 9.0
    s['start'] = 20.0   # no match inside the shot: the first in the episode, as before
    assert line_for(_spec([s], dia), s, 'Yes')['at'] == 1.0
    sp = lambda sh: dict(_spec([sh], dia), voices={})
    assert _has(sp(_shot(talk=dict(line='Yse'))), "gen.talk.line 'Yse'", level='error')
    assert not _has(sp(_shot(talk=dict(line=['Yes']))), 'gen.talk.line')


def test_lint_keyframed_title_x_and_the_long_shot_freeze():
    from tests.test_lint_doctor import _has, _hits, _spec
    card = dict(id='s1', dur=3.0, start=0, layers=[dict(type='text', text='T', x=[[0, 0.3], [3, 0.5]])])
    _hits(_spec([card]))   # used to raise TypeError (float of a keyframe list)
    from tests.test_lint_doctor import _shot
    assert _has(_spec([_shot(dur=7.0)]), 'speed 0.71')
    assert _has(_spec([_shot(dur=10.0)]), 'frozen frame')


class _JW:
    """A jobwatch stand-in: two builds of one episode (newest first after _find's reverse), the older one running."""
    def __init__(self, alive_id=None):
        self.jobs = [dict(id='20261201_100000_build_demo_ep02'), dict(id='20261202_100000_build_demo_ep02')]
        self.alive_id = alive_id

    def _recent(self, hours):
        return list(self.jobs)

    def classify(self, j, stall):
        return dict(alive=j['id'] == self.alive_id)

    @staticmethod
    def match_id(key, jid):
        import importlib.util
        p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools', 'jobwatch.py')
        sp = importlib.util.spec_from_file_location('_jw31', p)
        m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m)
        return m.match_id(key, jid)


def test_logs_and_wait_take_the_running_or_newest_of_an_episodes_jobs():
    import pytest
    from vf import status
    from vf.ui import UsageError
    assert status._find(_JW(), 'ep02', newest=True)['id'].startswith('20261202')
    assert status._find(_JW('20261201_100000_build_demo_ep02'), 'ep02', newest=True)['id'].startswith('20261201')
    with pytest.raises(UsageError):   # vf stop still asks which one
        status._find(_JW(), 'ep02')
    assert status._find(_JW(), '20261201')['id'].startswith('20261201')   # a start date is not a pid
    with pytest.raises(UsageError):
        status._find(_JW(), '1234')


def test_cli_refuses_abbreviated_flags():
    import subprocess
    r = subprocess.run([sys.executable, '-m', 'vf', 'build', 'series/demo/ep01', '--formats', 'short', '--det'],
                       capture_output=True, text=True, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       env=dict(os.environ, VF_THERMAL='0'), timeout=60)   # the old parser started a real build
    assert r.returncode == 2 and 'unrecognized arguments: --det' in r.stdout + r.stderr


def test_ping_tells_a_busy_worker_from_a_missing_one(monkeypatch):
    import socket, threading
    from vf.gen import bridge
    srv = socket.socket()
    srv.bind(('127.0.0.1', 0))
    srv.listen(2)
    monkeypatch.setattr(bridge, 'PORT', srv.getsockname()[1])
    held = []
    threading.Thread(target=lambda: held.append(srv.accept()), daemon=True).start()   # accepts, never answers
    assert bridge._ping() == 'busy'
    assert bridge.start_gen() is True   # no second worker for a busy one
    srv.close()
    s2 = socket.socket()
    s2.bind(('127.0.0.1', 0))
    port = s2.getsockname()[1]
    s2.close()
    monkeypatch.setattr(bridge, 'PORT', port)
    assert bridge._ping() is False


def test_a_broken_picks_yaml_is_skipped_by_readers_and_refused_by_writers(tmp_path):
    import pytest
    from vf import picks
    (tmp_path / 'picks.yaml').write_text('clips:\n  s01: {seed: 3\n')
    assert picks.clip_pins(str(tmp_path)) == {}
    with pytest.raises(ValueError):
        picks.load(str(tmp_path), write=True)


def test_hand_written_plain_seed_pins_and_rejections(tmp_path):
    from vf import picks
    (tmp_path / 'picks.yaml').write_text('clips:\n  s03: 2001\nreject:\n  s04: [1001, 1002]\n')
    assert picks.clip_pins(str(tmp_path))['s03']['seed'] == 2001
    assert [r['seed'] for r in picks.rejected(str(tmp_path))['s04']] == [1001, 1002]


def test_lint_checks_the_lipsync_engine_and_the_lip_sync_hint():
    from tests.test_lint_doctor import _has, _shot, _spec
    dia = [dict(who='mara', at=0.5, text='Yes.')]
    sp = lambda sh: dict(_spec([sh], dia), voices={})
    assert _has(sp(_shot(lipsync=dict(line='Yes', engine='MuseTalk'))), "engine 'MuseTalk'", level='error')
    assert _has(sp(_shot(lipsync=dict(line='Yes', engine='latentsync', late=True))), 'late', level='error')
    assert not _has(sp(_shot(lipsync=dict(line='Yes', engine='latentsync'))), 'lipsync.engine')
    assert _has(sp(_shot(lip_sync=True)), 'only a QC hint')


def test_watch_needs_positive_seconds():
    import argparse, pytest
    from vf import status, thermal
    for m in (status, thermal):
        assert m._seconds('2') == 2.0
        for bad in ('0', '-1', 'x'):
            with pytest.raises(argparse.ArgumentTypeError):
                m._seconds(bad)


def test_vf_mcp_without_the_sdk_says_how_to_install_it():
    import subprocess
    r = subprocess.run([sys.executable, '-c', "import sys, runpy; sys.modules['mcp'] = None; "
                        "runpy.run_module('vf.mcp_server', run_name='__main__')"], capture_output=True, text=True,
                       cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), timeout=60)
    assert r.returncode == 2 and 'pip install -e ".[mcp]"' in r.stderr and 'Traceback' not in r.stderr


def test_archive_without_directed_voices(tmp_path):
    import shutil
    from vf import archive
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    shutil.copytree(os.path.join(root, 'series', 'demo'), tmp_path / 'demo')
    (tmp_path / 'demo' / 'ep01' / 'out').mkdir(exist_ok=True)
    lock = archive.archive(str(tmp_path / 'demo' / 'ep01' / 'episode.yaml'), str(tmp_path / 'arch'), log=lambda *a: None)
    assert lock


def test_cut_keeps_the_episodes_watermark_choice_on_intro_and_outro(tmp_path, monkeypatch):
    from vf import cut as C
    seen = []

    class R:
        returncode = 0
    monkeypatch.setattr(C.subprocess, 'run', lambda cmd, **k: seen.append(cmd) or R())
    monkeypatch.setattr(C, '_newest', lambda d, f: __file__)
    monkeypatch.setattr(C.os.path, 'getmtime', lambda p: 1e18)
    C._build('x/episode.yaml', ['yt'], lambda *a: None, mark=False)
    C._build('x/episode.yaml', ['yt'], lambda *a: None)
    assert '--no-watermark' in seen[0] and '--no-watermark' not in seen[1]


def test_heal_repair_without_smears_keeps_the_clip():
    from vf import clipqc
    assert clipqc.heal_repair('clip.mp4', dict(frames=50), [dict(action='resynth')]) == 'clip.mp4'


def test_fastwan_text_encoder_is_gated_before_it_loads():
    import ast
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'vf', 'gen', 'fastwan_batch.py')
    enc = next(n for n in ast.walk(ast.parse(open(p).read())) if isinstance(n, ast.FunctionDef) and n.name == 'encode')
    calls = [ast.unparse(c.func) for c in ast.walk(enc) if isinstance(c, ast.Call)]
    assert 'allow_encoder' in calls
    src = ast.unparse(enc)
    assert src.index('allow_encoder(') < src.index('from_pretrained')


def test_a_seed_that_cannot_help_is_not_rerolled():
    from vf import stages
    assert not stages._seed_fixable('EncodeRefused: fastwan text encoder ... blocked')
    assert not stages._seed_fixable("FileNotFoundError: [Errno 2] No such file or directory: 'ffmpeg'")
    assert stages._seed_fixable('judge: smear in frames 3-5')


def test_voicedir_redoes_a_line_whose_take_failed(tmp_path, monkeypatch):
    import json
    from vf import voicedir
    monkeypatch.setattr(voicedir, '_C', lambda: str(tmp_path))
    (tmp_path / 'k1.json').write_text(json.dumps(dict(takes=[], incomplete=True)))
    (tmp_path / 'k2.json').write_text(json.dumps(dict(takes=[])))
    seen = {}

    def plan(spec, lines, resolve):
        return [(dict(who='a'), 'k1', [], dict(text='x')), (dict(who='a'), 'k2', [], dict(text='y'))]
    monkeypatch.setattr(voicedir, 'plan', plan)

    class Stop(Exception):
        pass

    def log(s):
        seen['log'] = s
        raise Stop
    try:
        voicedir.direct(dict(root=str(tmp_path)), [], None, log=log)
    except Stop:
        pass
    assert seen['log'].startswith('  voicedir: 1 line(s)')   # k1 again, k2 done


def test_check_skips_a_shots_own_dip_transition(monkeypatch):
    import numpy as np
    from vf import checks
    L = np.full(180, 70.0, np.float32)   # 3 s at 60 fps; the shot opens with a 0.6 s dip (out, black, in)
    L[14:22] = 11.0
    G = np.random.default_rng(0).random((180, 4, 4)).astype(np.float32) * 50   # never frozen
    monkeypatch.setattr(checks, '_series', lambda v: (60.0, L, G))
    shot = lambda tr: dict(id='b', start=0.0, end=3.0, allow_black=False, allow_dip=False, gen=False, trans=tr)
    assert [f['gate'] for f in checks.playback('x.mp4', [shot(0.6)])] == []
    L2 = L.copy()
    L2[90:100] = 11.0   # a dip in the middle of the shot is still caught
    monkeypatch.setattr(checks, '_series', lambda v: (60.0, L2, G))
    assert [f['gate'] for f in checks.playback('x.mp4', [shot(0.6)])] == ['luma_dip']


def test_check_without_lipsync_takes_no_gpu_slot(monkeypatch, tmp_path):
    """vf check on an episode with no lip-synced or talking shot runs no GPU model, so it takes no GPU slot (and no
    thermal guard, which fails closed on a machine without a sensor)."""
    from vf import build, ui
    seen = []
    monkeypatch.setattr(build, 'gpu_slot', lambda *a, **k: seen.append(a))
    try:
        build.main(['check', 'series/demo/ep01/episode.yaml', '--video', str(tmp_path / 'none.mp4')])
    except (SystemExit, ui.UsageError, Exception):
        pass
    assert seen == []
