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
    sp = lambda sh: dict(_spec([sh], dia), voices={'mara': 'default'})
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
    assert 'require_consent' in calls
    src = ast.unparse(enc)
    assert src.index('require_consent(') < src.index('from_pretrained')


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


def test_fastwan_consent_has_no_ram_floor(monkeypatch):
    """The CPU engine runs on a 15 GB machine: --allow-encode is the only gate (allow_encoder wants 20 GB free)."""
    import pytest
    from vf.gen import guard
    monkeypatch.delenv('VF_ALLOW_ENCODE', raising=False)
    with pytest.raises(guard.EncodeRefused, match='allow-encode'):
        guard.require_consent('fastwan', 1, ['a prompt'])
    monkeypatch.setenv('VF_ALLOW_ENCODE', '1')
    monkeypatch.setattr(guard, 'free_ram_gb', lambda: 1.0)
    guard.require_consent('fastwan', 1, ['a prompt'])
    guard.require_consent('fastwan', 0)


def test_voicedir_retries_a_short_line_once(tmp_path, monkeypatch):
    """A line whose take keeps failing is acted again once, not on every build."""
    import json
    from vf import voicedir
    monkeypatch.setattr(voicedir, '_C', lambda: str(tmp_path))
    (tmp_path / 'k1.json').write_text(json.dumps(dict(takes=[], incomplete=2)))   # retried once already
    (tmp_path / 'k2.json').write_text(json.dumps(dict(takes=[], incomplete=True)))   # older runs: first failure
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
    except (Stop, Exception):
        pass
    assert seen.get('log', '').startswith('  voicedir: 1 line(s)')   # k2 only


def test_act_voice_keeps_going_after_a_failed_take():
    import ast
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools', 'act_voice.py')
    main = next(n for n in ast.walk(ast.parse(open(p).read())) if isinstance(n, ast.FunctionDef) and n.name == 'main')
    tries = [n for n in ast.walk(main) if isinstance(n, ast.Try)
             and any(isinstance(c, ast.Call) and ast.unparse(c.func) == '_act' for b in n.body for c in ast.walk(b))]
    assert tries and any(isinstance(s, ast.Continue) for h in tries[0].handlers for s in h.body)


def test_thermal_hot_clock_counts_only_time_over_the_limit():
    """A job paused at 82 C that cools to 75 C (above resume) is not killed for 'over 80 C' 20 min later."""
    import inspect
    from vf import thermal
    src = inspect.getsource(thermal)
    i = src.index('# 5. emergency kill')
    assert "self.paused and hi < L['max']" in src[i - 300:i] and 'self.over_since = None' in src[i - 300:i]


def test_a_broken_settings_file_is_not_overwritten(tmp_path, monkeypatch, capsys):
    import pytest
    from vf import config, ui
    f = tmp_path / 'c.json'
    f.write_text('{"VF_AI_ROOT": "/opt/ai",}')
    monkeypatch.setenv('VF_CONFIG_FILE', str(f))
    assert config.load_file() == {}
    assert 'ignored' in capsys.readouterr().err
    with pytest.raises(ui.UsageError):
        config._save({'VF_GC_DAYS': '10'})
    assert f.read_text() == '{"VF_AI_ROOT": "/opt/ai",}'


def test_config_refuses_thermal_values_the_guard_would_ignore():
    from vf import config
    assert config.KINDS['VF_TEMP_MAX'][1] == 30 and config.KINDS['VF_TEMP_CPU_OFFSET'][2] == 40
    assert config.KINDS['VF_TEMP_RECOVER'][2] == 3600


def test_wait_on_a_killed_terminal_build_exits_1(tmp_path, monkeypatch):
    import json
    from vf import procid, status
    d = tmp_path / 'builds'
    d.mkdir()
    monkeypatch.setattr(procid, 'builds_dir', lambda: str(d))
    log = d / '999999.log'
    log.write_text('step 1\n')
    (d / '999999.json').write_text(json.dumps(dict(pid=999999, since=1.0)))   # left behind: it never cleaned up
    monkeypatch.setattr(status, '_pid_alive', lambda *a: False)
    b = dict(id='pid 999999', name='build', pid=999999, since=1.0, log=str(log))
    assert status._shell_log(b, follow=True, quiet=True) == 1
    (d / '999999.json').unlink()
    assert status._shell_log(b, follow=True, quiet=True) == 0


def test_pid_ids_can_be_pasted_unquoted():
    from vf import status
    assert status._join_pid(['pid', '19360', '-f']) == ['pid 19360', '-f']
    assert status._join_pid(['ep02']) == ['ep02']


def test_a_newer_run_supersedes_a_killed_job():
    import importlib.util
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools', 'jobwatch.py')
    spec = importlib.util.spec_from_file_location('jw_t', p)
    jw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(jw)
    old = dict(id='a', name='build_demo_ep05', started=1.0)
    new = dict(id='b', name='build_demo_ep05', started=2.0)
    assert 'newer run' in jw._no_restart(old, dict(cause=None), [old, new])
    assert jw._no_restart(new, dict(cause=None), [old, new]) is None


def test_spec_catches_music_string_and_duplicate_ids(tmp_path):
    import pytest
    from vf import spec
    (tmp_path / 'm.wav').write_bytes(b'')
    ep = tmp_path / 'episode.yaml'
    ep.write_text('audio: {music: m.wav}\nshots:\n- {id: a, dur: 1}\n- {id: b, dur: 1}\n')
    assert spec.load(str(ep))['audio']['music'] == {'src': 'm.wav'}
    ep.write_text('shots:\n- {id: a, dur: 1}\n- {id: a, dur: 1}\n')
    with pytest.raises(ValueError, match='used twice'):
        spec.load(str(ep))


def test_lint_names_a_missing_dialogue_wav(tmp_path):
    from vf import lint, spec
    ep = tmp_path / 'episode.yaml'
    ep.write_text('shots:\n- {id: a, dur: 2}\ndialogue:\n- {who: a, at: 0.2, text: hi, wav: gone.wav}\n')
    msgs = [m for lvl, w, m in lint.lint(spec.load(str(ep)))]
    assert any('missing wav gone.wav' in m for m in msgs)


def test_mograph_watermark_forms():
    import inspect
    from vf import mograph
    src = inspect.getsource(mograph)
    assert "dict(dflt, **m) if isinstance(m, dict)" in src and "m is True" in src


def test_cut_names_a_missing_intro_video(tmp_path):
    import pytest
    from vf import cut, ui
    s = tmp_path / 'series' / 'x'
    (s / 'ep01').mkdir(parents=True)
    (s / 'series.yaml').write_text('intro: titles/intro.mp4\n')
    (s / 'ep01' / 'episode.yaml').write_text('shots:\n- {id: a, dur: 1}\n')
    with pytest.raises(ui.UsageError, match='intro file does not exist'):
        cut.cut(str(s / 'ep01' / 'episode.yaml'), formats=('short',), log=lambda *a: None)


def test_wan_engine_runs_under_its_real_module_name():
    from vf import engines
    e = engines.get('wan')
    assert e.module.split() == ['vf.gen.oneshot', 'vf.gen.video']


def test_gc_owns_the_measure_cache():
    from vf import gc
    assert '_measure_extra' in gc.GC_DIRS


def test_check_frozen_gate_skips_stills(tmp_path):
    from vf import checks
    ep = tmp_path / 'episode.yaml'
    ep.write_text('shots:\n- {id: a, dur: 2, gen: {still: true, prompt: x}}\n- {id: b, dur: 2, gen: {prompt: y}}\n')
    s = checks.shots_of(str(ep))
    assert [x['clip'] for x in s] == [False, True]


def test_captions_off_forms_and_unknown_styles(tmp_path):
    import pytest
    from vf import spec
    ep = tmp_path / 'episode.yaml'
    ep.write_text('captions: false\nshots:\n- {id: a, dur: 1}\n')
    assert set(spec.load(str(ep))['captions'].values()) == {'none'}
    ep.write_text('captions: {short: off}\nshots:\n- {id: a, dur: 1}\n')
    assert spec.load(str(ep))['captions']['short'] == 'none'
    ep.write_text('captions: {short: short}\nshots:\n- {id: a, dur: 1}\n')
    with pytest.raises(ValueError, match='unknown style'):
        spec.load(str(ep))


def test_a_layer_pattern_that_matches_nothing_is_an_error(tmp_path):
    import pytest
    from vf import spec
    ep = tmp_path / 'episode.yaml'
    ep.write_text('shots:\n- {id: a, dur: 1, layers: [{type: video, src: frames/*.png}]}\n')
    with pytest.raises(ValueError, match='matches no file'):
        spec.load(str(ep))
    (tmp_path / 'frames').mkdir()
    (tmp_path / 'frames' / 'f1.png').write_bytes(b'x')
    spec.load(str(ep))


def test_lint_counts_each_spec_problem(tmp_path, capsys):
    import json
    from vf import build
    ep = tmp_path / 'episode.yaml'
    ep.write_text('shots:\n- {id: a, dur: 0}\n- {id: a, dur: 0}\n')
    try:
        build.main(['lint', str(ep), '--json'])
    except SystemExit:
        pass
    assert len(json.loads(capsys.readouterr().out)) >= 3


def test_cut_rebases_the_intro_music_shorthand(tmp_path):
    from vf import cut
    (tmp_path / 'assets').mkdir()
    (tmp_path / 'assets' / 'pad.wav').write_bytes(b'x')
    src = tmp_path / 'intro'
    src.mkdir()
    out = cut._rebase({'audio': {'music': '../assets/pad.wav'}}, str(src), str(tmp_path / 'ep01' / 'intro'))
    assert out['audio']['music'] == '../../assets/pad.wav'


def test_archive_recopies_a_new_take_of_the_same_length(tmp_path):
    from vf import archive
    a = tmp_path / 'a.wav'
    a.write_bytes(b'1234')
    archive._copy(str(a), str(tmp_path / 'arch' / 'voices'), 'x.wav')
    a.write_bytes(b'5678')
    archive._copy(str(a), str(tmp_path / 'arch' / 'voices'), 'x.wav')
    assert (tmp_path / 'arch' / 'voices' / 'x.wav').read_bytes() == b'5678'


def test_judge_image_keeps_same_named_files_apart(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from vf import judge
    seen, made = {}, []
    monkeypatch.setattr(judge.subprocess, 'run', lambda args, **k: made.append(args[-1]))
    monkeypatch.setattr(judge, '_vlm', lambda clips, q, n: seen.setdefault('clips', list(clips)))
    judge.image(SimpleNamespace(files=['ep01/out/keyframes_sheet.jpg', 'ep02/out/keyframes_sheet.jpg'], q=[]))
    assert len(set(seen['clips'])) == 2


def test_finisher_lock_failure_keeps_the_real_error(monkeypatch):
    import pytest
    from vf import gpulock, k6

    class Busy:
        def __enter__(self):
            raise TimeoutError('GPU busy: x')

        def __exit__(self, *a):
            raise AssertionError('released a lock it never took')
    monkeypatch.setattr(gpulock, 'gpu_lock', lambda *a, **k: Busy())
    f = k6._Finisher.__new__(k6._Finisher)
    f.p = f.lock = None
    with pytest.raises(TimeoutError, match='GPU busy'):
        f._start()
    f.close()


def test_k6_batch_isolates_each_clip_and_uses_the_cache_root():
    import ast
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'vf', 'gen', 'k6_batch.py')
    src = open(p).read()
    assert "EMB = _cache_dir('k6_emb')" in src
    main = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == 'main')
    loop = next(n for n in ast.walk(main) if isinstance(n, ast.For) and ast.unparse(n.target) == 'j')
    assert isinstance(loop.body[0], ast.Try) and any(ast.unparse(h.type) == 'Exception' for h in loop.body[0].handlers)


def test_voicedir_reads_takes_through_the_section_guard():
    import inspect
    from vf import voicedir
    assert "_section(spec['root'], 'takes')" in inspect.getsource(voicedir.direct)


def test_gc_rechecks_for_a_live_build_before_moving(monkeypatch):
    from vf import gc
    calls = []
    monkeypatch.setattr(gc, 'plan', lambda log: ([('/x/cache/k6/a.mp4', 10)], None))
    monkeypatch.setattr(gc, '_live_build', lambda: calls.append(1) or 'another build is running (pid 1)')
    assert gc.collect(apply=True, log=lambda *a: None) == -1 and calls


def test_qwen_takes_are_written_atomically():
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools', 'act_voice.py')
    src = open(p).read()
    assert "sf.write(out + '.part.wav'" in src and "os.replace(out + '.part.wav', out)" in src


def test_config_import_checks_the_imported_set(tmp_path, monkeypatch):
    import json
    from vf import config
    for k in list(os.environ):
        if k.startswith('VF_TEMP_') or k == 'VF_ENCODER':
            monkeypatch.delenv(k)
    f = tmp_path / 'c.json'
    f.write_text(json.dumps({'VF_ENCODER': 'cpu'}))
    monkeypatch.setenv('VF_CONFIG_FILE', str(f))
    src = tmp_path / 's.json'
    src.write_text(json.dumps({'VF_TEMP_MAX': '70', 'VF_TEMP_SOFT': '65', 'VF_TEMP_RESUME': '60', 'VF_ENCODER': 'auto'}))
    assert config.main(['import', str(src)]) == 0
    d = json.loads(f.read_text())
    assert d.get('VF_TEMP_MAX') == '70' and d.get('VF_TEMP_SOFT') == '65' and 'VF_ENCODER' not in d


def test_config_export_to_a_missing_folder_is_a_usage_error(tmp_path):
    import pytest
    from vf import config, ui
    with pytest.raises(ui.UsageError, match='folder'):
        config.main(['export', str(tmp_path / 'nodir' / 'x.json')])


def test_mcp_start_parse_needs_jobwatch_own_line():
    import inspect
    from vf import mcp_server
    assert "r'^started (\\S+)', out, re.M" in inspect.getsource(mcp_server._job)


def test_config_import_drops_a_stale_force_flag(tmp_path, monkeypatch):
    import json
    from vf import config
    for k in list(os.environ):
        if k.startswith('VF_TEMP_'):
            monkeypatch.delenv(k)
    f = tmp_path / 'c.json'
    f.write_text(json.dumps({'VF_TEMP_MAX': '85', 'VF_TEMP_FORCE': '1'}))
    monkeypatch.setenv('VF_CONFIG_FILE', str(f))
    src = tmp_path / 's.json'
    src.write_text(json.dumps({'VF_TEMP_MAX': '80'}))
    assert config.main(['import', str(src)]) == 0
    assert 'VF_TEMP_FORCE' not in json.loads(f.read_text())


def test_wait_finds_the_moved_record_of_a_killed_build(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from vf import procid, status
    d, jobs = tmp_path / 'builds', tmp_path / 'jobs'
    d.mkdir()
    jobs.mkdir()
    monkeypatch.setattr(procid, 'builds_dir', lambda: str(d))
    monkeypatch.setattr(status, '_jobwatch', lambda: SimpleNamespace(JOBS=str(jobs)))
    monkeypatch.setattr(status, '_pid_alive', lambda *a: False)
    log = d / '4242.log'
    log.write_text('x\n')
    (jobs / '20261208_170000_build_demo_ep01_pid4242_b642.json').write_text('{"pid_since": 1.0}')   # moved (suffix)
    (jobs / '20261101_100000_build_demo_ep01_pid4343_c001.json').write_text('{"pid_since": 1.0}')
    b = dict(id='pid 4242', name='build', pid=4242, since=1.0, log=str(log))
    assert status._shell_log(b, follow=True, quiet=True) == 1


def test_restart_by_episode_hands_jobwatch_the_key():
    import inspect
    from vf import status
    src = inspect.getsource(status.restart_main)
    assert "key = a.job if _jobwatch().match_id(a.job, j['id'])" in src


def test_talk_cut_solver_handles_an_off_grid_gap():
    """lo off the 25 fps grid with hi = lo (the 1-2 frame gap fix): no frame lies in [lo, hi]; the cut goes at lo
    instead of indexing None (TypeError after every InfiniteTalk take was made)."""
    import inspect
    from vf import talk
    src = inspect.getsource(talk.stage)
    assert 'for t in ts or [lo]:' in src


def test_voice_checks_keep_going_after_a_bad_take():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    qc = open(os.path.join(root, 'tools', 'voice_qc.py')).read()
    jv = open(os.path.join(root, 'tools', 'judge_voice.py')).read()
    assert "[qc] take failed" in qc and "[judge] take failed" in jv


def test_numbers_as_title_and_text_are_strings(tmp_path):
    from vf import spec
    ep = tmp_path / 'episode.yaml'
    ep.write_text('title: 1984\nshots:\n- {id: a, dur: 1, layers: [{type: text, text: 2026}]}\n')
    sp = spec.load(str(ep))
    assert sp['title'] == '1984' and sp['shots'][0]['layers'][0]['text'] == '2026'


def test_lint_warns_on_a_transition_longer_than_its_shot(tmp_path):
    from vf import lint, spec
    ep = tmp_path / 'episode.yaml'
    ep.write_text('shots:\n- {id: a, dur: 2}\n- {id: b, dur: 1, transition: {type: fade, dur: 3}}\n')
    assert any('cut off part way' in m for _, _, m in lint.lint(spec.load(str(ep))))


def test_a_running_terminal_build_answers_to_its_episode_name(monkeypatch, tmp_path):
    from vf import status
    ep = tmp_path / 'series' / 'demo' / 'ep01'
    ep.mkdir(parents=True)
    rec = dict(id='pid 4242', pid=4242, cmd='run', episode=str(ep), since=1.0)
    monkeypatch.setattr(status, '_shell_builds', lambda: [rec])
    assert status._term_name(rec) == 'run_demo_ep01'
    assert status._shell('ep01') is rec and status._shell('demo_ep01') is rec
    assert status._shell('ep02') is None and status._shell('pid 4242') is rec


def test_talking_shots_stop_before_keyframes_without_nvidia(monkeypatch):
    import pytest
    from vf import k6, stages
    monkeypatch.setattr(k6, '_nvidia', lambda: False)
    with pytest.raises(ValueError, match='talking shots'):
        stages._check_lipsync_gpu({}, [dict(id='t1', gen=dict(talk=dict(line=1)))])


def test_voice_qc_failed_take_has_the_summary_fields():
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools', 'voice_qc.py')
    assert "t['heard'], t['wer'] = f'{type(e).__name__}: {e}', None, None, None" in open(p).read()


def test_cut_rebases_the_intro_music_mapping(tmp_path):
    from vf import cut
    (tmp_path / 'assets').mkdir()
    (tmp_path / 'assets' / 'pad.wav').write_bytes(b'x')
    (tmp_path / 'intro').mkdir()
    out = cut._rebase({'audio': {'music': {'src': '../assets/pad.wav'}}}, str(tmp_path / 'intro'),
                      str(tmp_path / 'ep01' / 'intro'))
    assert out['audio']['music']['src'] == '../../assets/pad.wav'


def test_cut_join_makes_every_part_48k_stereo():
    import inspect
    from vf import cut
    assert 'aformat=sample_fmts=fltp:channel_layouts=stereo' in inspect.getsource(cut._join)


def test_cut_refuses_a_non_numeric_episode_number_before_building(tmp_path):
    import pytest
    from vf import cut, ui
    s = tmp_path / 'series' / 'x'
    (s / 'ep01').mkdir(parents=True)
    (s / 'series.yaml').write_text('{}\n')
    (s / 'ep01' / 'episode.yaml').write_text('episode: {no: 1b}\nshots:\n- {id: a, dur: 1}\n')
    with pytest.raises(ui.UsageError, match='must be a number'):
        cut.cut(str(s / 'ep01' / 'episode.yaml'), formats=('short',), log=lambda *a: None)


def test_check_skips_a_render_older_than_the_current_timeline(tmp_path, monkeypatch, capsys):
    import time
    from vf import build, checks
    ep = tmp_path / 'ep'
    (ep / 'out').mkdir(parents=True)
    (ep / 'episode.yaml').write_text('shots:\n- {id: a, dur: 1}\n')
    old = ep / 'out' / 'x_yt_preview.mp4'
    old.write_bytes(b'0')
    t0 = time.time()
    os.utime(old, (t0 - 100, t0 - 100))
    (ep / 'out' / 'timeline.json').write_text('[]')
    os.utime(ep / 'out' / 'timeline.json', (t0 - 50, t0 - 50))
    new = ep / 'out' / 'x_short_preview.mp4'
    new.write_bytes(b'0')
    seen = []

    def fake(yaml_path, video, sync, log=print):
        seen.append(os.path.basename(video))
        (ep / 'out' / 'check.json').write_text('{}')
        return dict(video=video, pass_=True)
    monkeypatch.setattr(checks, 'check', fake)
    monkeypatch.setattr(build, 'gpu_slot', lambda *a, **k: None)
    try:
        build.main(['check', str(ep / 'episode.yaml'), '--no-sync'])
    except SystemExit:
        pass
    assert seen == ['x_short_preview.mp4']


def test_audio_numbers_and_synth_kinds_are_checked(tmp_path):
    import pytest
    from vf import lint, spec
    ep = tmp_path / 'episode.yaml'
    ep.write_text("audio: {sfx: [{src: 'synth:rain', at: 1.5s}]}\nshots:\n- {id: a, dur: 1}\n")
    with pytest.raises(ValueError, match='must be a number'):
        spec.load(str(ep))
    ep.write_text("shots:\n- {id: a, dur: 1}\n- {id: b, dur: 1, transition: {type: fade, dur: 0.3s}}\n")
    with pytest.raises(ValueError, match='transition dur'):
        spec.load(str(ep))
    ep.write_text("audio: {sfx: [{src: 'synth:nosuch', at: 0}]}\nshots:\n- {id: a, dur: 1}\n")
    assert any('unknown synth kind' in m for _, _, m in lint.lint(spec.load(str(ep))))


def test_no_key_picks_the_running_job_then_the_last_started(monkeypatch):
    from types import SimpleNamespace
    from vf import status
    a = dict(id='20261208_170000_build_s_epA_aaaa', started=300.0)   # restarted: old id, newest start
    b = dict(id='20261208_171000_build_s_epB_bbbb', started=200.0)
    jw = SimpleNamespace(_recent=lambda h: [a, b], match_id=lambda k, i: k in i,
                         classify=lambda j, n: dict(alive=False))
    assert status._find(jw, '') is a
    jw.classify = lambda j, n: dict(alive=j is b)
    assert status._find(jw, '') is b


def test_check_video_must_exist(tmp_path):
    import pytest
    from vf import build, ui
    with pytest.raises(ui.UsageError, match='no such video'):
        build.main(['check', 'series/demo/ep01/episode.yaml', '--video', str(tmp_path / 'nosuch.mp4'), '--no-sync'])


def test_config_import_exits_2_when_it_refuses_a_value(tmp_path, monkeypatch):
    import json
    from vf import config
    monkeypatch.setenv('VF_CONFIG_FILE', str(tmp_path / 'c.json'))
    src = tmp_path / 's.json'
    src.write_text(json.dumps({'VF_ENCODER': 'bogus'}))
    assert config.main(['import', str(src)]) == 2


def test_talk_and_ltx_cores_need_force():
    from vf import config
    assert config._looser('VF_TALK_CORES', '512') and config._looser('VF_LTX_CORES', '512')


def test_spec_catches_more_late_crashes(tmp_path):
    import pytest
    from vf import spec
    ep = tmp_path / 'episode.yaml'
    bad = ["audio: {music: {src: 'synth:drone', start: 1s}}\nshots:\n- {id: a, dur: 1}\n",
           "shots:\n- {id: a, dur: 1}\ndialogue:\n- {who: a, at: 0.1, text: hi, gain_db: 3dB}\n",
           "shots:\n- {id: a, dur: 1, layers: [{type: image}]}\n",
           "shots:\n- {id: a, dur: 1, layers: [{type: text}]}\n",
           "captions: {youtube: none}\nshots:\n- {id: a, dur: 1}\n"]
    for y in bad:
        ep.write_text(y)
        with pytest.raises(ValueError):
            spec.load(str(ep))
    ep.write_text('shots:\n- {id: a, dur: 1}\n- {id: b, dur: 1, transition: {type: fade, dur: null}}\n')
    assert 'dur' not in spec.load(str(ep))['shots'][1]['transition']


def test_unreadable_layer_values_are_lint_errors_naming_the_shot(tmp_path):
    from vf import lint, spec
    ep = tmp_path / 'episode.yaml'
    ep.write_text('shots:\n- {id: a, dur: 2, layers: [{type: text, text: hi, x: center}]}\n')
    errs = [(w, m) for lvl, w, m in lint.layout(spec.load(str(ep)), formats=('short',)) if lvl == 'error']
    assert errs and errs[0][0] == 'a' and 'cannot be read' in errs[0][1]


def test_flash_shape_and_dialogue_dur_are_checked(tmp_path):
    import pytest
    from vf import spec
    ep = tmp_path / 'episode.yaml'
    for y in ('shots:\n- {id: a, dur: 1, flash: [0.0, 0.8]}\n',
              "shots:\n- {id: a, dur: 2}\ndialogue:\n- {who: a, at: 0.1, text: hi, dur: 3s}\n"):
        ep.write_text(y)
        with pytest.raises(ValueError):
            spec.load(str(ep))


def test_yt4k_captions_follow_yt(tmp_path):
    from vf import spec
    ep = tmp_path / 'episode.yaml'
    ep.write_text('captions: {yt: none}\nshots:\n- {id: a, dur: 1}\n')
    assert spec.load(str(ep))['captions']['yt4k'] == 'none'


def test_cold_open_splits_half_a_frame_before_the_next_shot():
    import inspect
    from vf import cut
    assert 't = round((n - 0.5) / fps, 6)' in inspect.getsource(cut.cut)


def test_series_relative_layer_pattern_resolves(tmp_path):
    from vf import spec
    (tmp_path / 'assets' / 'seq').mkdir(parents=True)
    (tmp_path / 'assets' / 'seq' / 'f1.png').write_bytes(b'x')
    ep = tmp_path / 'ep01'
    ep.mkdir()
    sp = dict(root=str(ep), series_dir=str(tmp_path))
    assert spec.resolve(sp, 'assets/seq/*.png') == os.path.join(str(tmp_path), 'assets', 'seq', '*.png')


def test_cut_gives_the_outro_the_episode_watermark(tmp_path, monkeypatch):
    import yaml
    from vf import cut
    s = tmp_path / 'series' / 'x'
    (s / 'ep01').mkdir(parents=True)
    (s / 'outro').mkdir()
    (s / 'series.yaml').write_text('outro: outro/episode.yaml\n')
    (s / 'outro' / 'episode.yaml').write_text('shots:\n- {id: o, dur: 1}\n')
    (s / 'ep01' / 'episode.yaml').write_text('watermark: {text: my.site}\nshots:\n- {id: a, dur: 1}\n')
    built = []

    class Stop(Exception):
        pass

    def fake_build(y, formats, log, mark=True):
        built.append(y)
        if len(built) == 2:
            raise Stop
        return {f: y for f in formats}
    monkeypatch.setattr(cut, '_build', fake_build)
    try:
        cut.cut(str(s / 'ep01' / 'episode.yaml'), formats=('short',), log=lambda *a: None)
    except Stop:
        pass
    assert built[-1] == str(s / 'ep01' / 'outro' / 'episode.yaml')
    assert yaml.safe_load(open(built[-1]))['watermark'] == {'text': 'my.site'}



def test_a_reused_pid_old_record_is_no_proof_of_a_kill(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from vf import procid, status
    d, jobs = tmp_path / 'builds', tmp_path / 'jobs'
    d.mkdir()
    jobs.mkdir()
    monkeypatch.setattr(procid, 'builds_dir', lambda: str(d))
    monkeypatch.setattr(status, '_jobwatch', lambda: SimpleNamespace(JOBS=str(jobs)))
    monkeypatch.setattr(status, '_pid_alive', lambda *a: False)
    log = d / '4242.log'
    log.write_text('x\n')
    (jobs / '20261101_100000_build_demo_ep01_pid4242_aaaa.json').write_text('{"pid_since": 5.0}')   # weeks ago
    b = dict(id='pid 4242', name='build', pid=4242, since=99999.0, log=str(log))
    assert status._shell_log(b, follow=True, quiet=True) == 0


def test_config_export_writes_settings_only(tmp_path, monkeypatch):
    import json
    from vf import config
    monkeypatch.setenv('VF_DEBUG', '1')
    monkeypatch.setenv('VF_CONFIG_FILE', str(tmp_path / 'c.json'))
    out = tmp_path / 'x.json'
    assert config.main(['export', str(out)]) == 0
    assert 'VF_DEBUG' not in json.loads(out.read_text())


def _ep2(tmp_path, **ep):
    import yaml
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / 'series.yaml').write_text('{}')
    d = tmp_path / 'ep'
    d.mkdir()
    (d / 'img.png').write_bytes(b'x')
    (d / 'episode.yaml').write_text(yaml.safe_dump(dict(dict(shots=[dict(id='s1', dur=2)]), **ep)))
    return str(d / 'episode.yaml')


def test_lint_stops_layer_look_camera_values_the_render_cannot_read(tmp_path):
    from vf import lint, spec
    sp = spec.load(_ep2(tmp_path, look=dict(exposure='high'), camera=dict(move='drift', handheld='some'),
                        watermark=dict(size='small'),
                        shots=[dict(id='s1', dur=2, look=dict(vignette='x'), layers=[
                            dict(type='image', src='img.png', mask='nofile.png', focus=[0.5, 0.5], tint='blue'),
                            dict(type='image', src='img.png', depth='nodepth.png', zoom=[[0, 1.0], [2, 1.1]])])]))
    errs = ' | '.join(m for lvl, _, m in lint.lint(sp, formats=()) if lvl == 'error')
    for want in ('`exposure`', '`handheld`', '`size`', '`vignette`', 'missing mask file nofile.png',
                 'missing depth file nodepth.png', '`tint`'):
        assert want in errs, (want, errs)
    assert '`focus`' not in errs and '`zoom`' not in errs   # a point and keyframes are fine
    ok = spec.load(_ep2(tmp_path / 'ok', shots=[dict(id='s1', dur=2, layers=[
        dict(type='image', src='img.png', focus=[0.5, 0.4], tint='#336699', opacity=[[0, 0], [1, 1.0]])])]))
    assert not [m for m in lint.lint(ok, formats=()) if m[0] == 'error']


def test_lint_stops_a_recorded_line_that_is_not_pcm_wav(tmp_path):
    import struct, wave
    from vf import lint, spec
    path = _ep2(tmp_path, dialogue=[dict(who='n', at=0, text='Hi there.', wav='line.wav')])
    d = os.path.dirname(path)
    # a float WAV (format tag 3): Python's wave module, which times the captions, cannot read it
    data = struct.pack('<4f', 0, 0, 0, 0)
    fmt = struct.pack('<HHIIHH', 3, 1, 48000, 48000 * 4, 4, 32)
    open(os.path.join(d, 'line.wav'), 'wb').write(b'RIFF' + struct.pack('<I', 4 + 8 + 16 + 8 + len(data)) + b'WAVE'
                                                   + b'fmt ' + struct.pack('<I', 16) + fmt
                                                   + b'data' + struct.pack('<I', len(data)) + data)
    errs = [m for lvl, _, m in lint.lint(spec.load(path), formats=()) if lvl == 'error']
    assert any('not a PCM WAV' in m and 'line.wav' in m for m in errs), errs
    with wave.open(os.path.join(d, 'line.wav'), 'wb') as w:   # PCM: fine, and lint times captions from the file
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000), w.writeframes(b'\0\0' * 16000 * 3)
    sp = spec.load(path)
    assert not [m for m in lint.lint(sp, formats=()) if m[0] == 'error']
    from vf import captions
    real = []
    orig = captions.build

    def spy(s):
        real.append(captions.line_timings(s)[0])
        return orig(s)
    import pytest
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(captions, 'build', spy)
        lint.layout(sp, formats=('yt',))
    assert real and abs(real[0][1] - 3.0) < 1e-6   # the file's 3 s, not the word estimate


def test_quoted_false_watermark_is_off_and_fps_must_be_whole(tmp_path):
    import pytest
    from vf import render, spec
    assert render.watermark(spec.load(_ep2(tmp_path, watermark='false'))) is None
    assert render.watermark(spec.load(_ep2(tmp_path / 'b', watermark='my.site')))['text'] == 'my.site'
    with pytest.raises(ValueError) as e:
        spec.load(_ep2(tmp_path / 'c', fps=29.97))
    assert 'fps must be a whole number' in str(e.value)


def test_config_cool_decode_off_needs_force_and_missing_folder_is_usage(tmp_path, monkeypatch):
    from vf import config, ui
    import pytest
    monkeypatch.setenv('VF_CONFIG_FILE', str(tmp_path / 'c.json'))
    assert config._looser('VF_LTX_COOL_DECODE', '0') and config._looser('VF_TALK_COOL_DECODE', '0')
    assert not config._looser('VF_LTX_COOL_DECODE', '1')
    monkeypatch.setenv('VF_CONFIG_FILE', str(tmp_path / 'nope' / 'c.json'))
    with pytest.raises(ui.UsageError):
        config._save({'VF_GEN_PORT': '47219'})


def test_mcp_job_stop_refuses_an_option_as_the_job(monkeypatch):
    from vf import mcp_server
    monkeypatch.setattr(mcp_server, '_vf', lambda *a, **k: dict(ok=True, exit=0, output='usage'))
    fn = getattr(mcp_server.job_stop, 'fn', mcp_server.job_stop)
    r = fn('-h')
    assert r['ok'] is False and r['exit'] == 2


def test_lint_checks_value_shapes_not_just_numbers(tmp_path):
    from vf import lint, spec
    sp = spec.load(_ep2(tmp_path, look=dict(exposure=[[0, 1], [1, 1.2]]), camera=dict(amount=[0.05, 0.1]),
                        shots=[dict(id='s1', dur=2, layers=[
                            dict(type='image', src='img.png', zoom=[1.0, 1.15], focus=0.5),
                            dict(type='text', text='Hi', opacity=[0.5, 1])])]))
    errs = ' | '.join(m for lvl, _, m in lint.lint(sp, formats=()) if lvl == 'error')
    for want in ('`exposure`', '`amount`', '`zoom`', '`focus`', '`opacity`'):
        assert want in errs, (want, errs)
    ok = spec.load(_ep2(tmp_path / 'ok', camera=dict(zoom=[[0, 1.0], [2, 1.1]], focus=[[0, [0.5, 0.5]], [2, [0.4, 0.5]]]),
                        shots=[dict(id='s1', dur=2, layers=[
                            dict(type='image', src='img.png', zoom=[[0, 1.0], [2, 1.15]], focus=[[0, [0.5, 0.5]]]),
                            dict(type='text', text='Hi', opacity=[[0, 0], [0.5, 1]])])]))
    assert not [m for m in lint.lint(ok, formats=()) if m[0] == 'error' and '`' in m[2]]


def test_lint_stops_a_font_that_cannot_be_found(tmp_path):
    from vf import lint, spec
    sp = spec.load(_ep2(tmp_path, watermark=dict(font='nofont-xyz.ttf'), shots=[dict(id='s1', dur=2, layers=[
        dict(type='text', text='Hi', font='Imapct-typo.ttf')])]))
    errs = [m for lvl, _, m in lint.lint(sp, formats=()) if lvl == 'error']
    assert any("'Imapct-typo.ttf' cannot be found" in m for m in errs), errs
    assert any("'nofont-xyz.ttf' cannot be found" in m for m in errs), errs
    ok = spec.load(_ep2(tmp_path / 'ok', shots=[dict(id='s1', dur=2, layers=[dict(type='text', text='Hi', font='title')])]))
    assert not [m for m in lint.lint(ok, formats=()) if m[0] == 'error' and 'cannot be found' in m[2]]


def test_spec_names_null_audio_values_and_bad_shapes(tmp_path):
    import pytest
    from vf import spec
    for i, ep in enumerate([dict(audio=dict(sfx=[dict(src='a.wav', at=None)])),
                            dict(dialogue=[dict(who='n', at=0, text='Hi', gain_db=None)]),
                            dict(captions=True, shots=[dict(id='s1', dur='2s')]),
                            dict(captions=3)]):
        with pytest.raises(ValueError) as e:
            spec.load(_ep2(tmp_path / str(i), **ep))
        assert 'episode problems' in str(e.value), str(e.value)
    sp = spec.load(_ep2(tmp_path / 'ok', captions=True, shots=[dict(id='s1', dur=2, layers=None)]))
    assert sp['shots'][0]['layers'] == [] and sp['captions']['short'] == 'shorts'


def test_cut_names_a_mistyped_intro_after_before_any_build(tmp_path, monkeypatch):
    import pytest, yaml
    from vf import cut, ui
    s = tmp_path / 'ser'
    (s / 'ep01').mkdir(parents=True)
    (s / 'series.yaml').write_text('{}')
    (s / 'ep01' / 'episode.yaml').write_text(yaml.safe_dump(dict(shots=[dict(id='open', dur=2)],
                                                                 release=dict(intro_after='opne'))))
    monkeypatch.setattr(cut, '_build', lambda *a, **k: pytest.fail('built before the check'))
    with pytest.raises(ui.UsageError) as e:
        cut.cut(str(s / 'ep01' / 'episode.yaml'), log=lambda *a: None, formats=('short',))
    assert "'opne'" in str(e.value)


def test_dip_window_is_a_time_not_a_frame_count(monkeypatch):
    """A 0.4 s dim-and-back (a text swap on a dark card) passes at 60 fps; it must pass at 30 fps too."""
    import numpy as np
    from vf import checks
    for fps in (60.0, 30.0):
        n = int(3 * fps)
        L = np.full(n, 20.0, np.float32)
        a = int(1.2 * fps)
        L[a:a + int(0.4 * fps)] = 16.0
        G = np.random.default_rng(0).random((n, 4, 4)).astype(np.float32) * 50
        monkeypatch.setattr(checks, '_series', lambda v, L=L, G=G, fps=fps: (fps, L, G))
        shot = dict(id='c', start=0.0, end=3.0, allow_black=False, allow_dip=False, gen=False, trans=0)
        assert checks.playback('x.mp4', [shot]) == [], fps


def test_text_values_yaml_reads_as_other_types(tmp_path):
    import pytest
    from vf import spec
    lay = lambda v: dict(id='s1', dur=2, layers=[dict(type='text', text=v)])
    p = _ep2(tmp_path, shots=[lay('PLACEHOLDER')])
    raw = open(p).read()
    for i, (word, want) in enumerate([('11:45', '11:45'), ('2026-01-01', '2026-01-01'), ('1984', '1984')]):
        q = _ep2(tmp_path / str(i), shots=[lay('PLACEHOLDER')])
        open(q, 'w').write(raw.replace("PLACEHOLDER", word))
        assert spec.load(q)['shots'][0]['layers'][0]['text'] == want, word
    q = _ep2(tmp_path / 'no', shots=[lay('PLACEHOLDER')])
    open(q, 'w').write(raw.replace("PLACEHOLDER", 'NO'))
    with pytest.raises(ValueError) as e:
        spec.load(q)
    assert 'put it in quotes' in str(e.value)


def test_dip_gate_ignores_a_title_swap_on_a_near_black_card(monkeypatch):
    import numpy as np
    from vf import checks
    fps, n = 60.0, 180
    L = np.full(n, 15.6, np.float32)
    L[80:95] = 11.9   # a title fades out and the next fades in: -3.7 levels of 255 (24 %)
    G = np.random.default_rng(0).random((n, 4, 4)).astype(np.float32) * 50
    monkeypatch.setattr(checks, '_series', lambda v: (fps, L, G))
    shot = dict(id='card', start=0.0, end=3.0, allow_black=False, allow_dip=False, gen=False, trans=0)
    assert checks.playback('x.mp4', [shot]) == []
    L2 = np.full(n, 70.0, np.float32)
    L2[80:92] = 40.0   # a real stutter on a lit shot is still caught, and the message names allow_dip
    monkeypatch.setattr(checks, '_series', lambda v: (fps, L2, G))
    f = checks.playback('x.mp4', [shot])
    assert [x['gate'] for x in f] == ['luma_dip'] and 'allow_dip' in f[0]['detail']


def test_fade_grades_the_outgoing_shot_with_its_own_look(monkeypatch):
    import numpy as np
    from vf import render
    seen = []
    monkeypatch.setattr(render, 'compose', lambda spec, shot, u, fmt, ctx: np.full((2, 2, 3), 0.5, np.float32))
    monkeypatch.setattr(render.gpu, 'grade', lambda img, look: seen.append(look['exposure']) or img * look['exposure'])
    spec = dict(look=dict(exposure=1.0), shots=[dict(id='a', dur=2.0, look=dict(exposure=0.4)),
                                                dict(id='b', dur=2.0, transition=dict(type='fade', dur=0.5))])
    look_b = dict(spec['look'])
    out = render.graded(spec, 1, 0.0, 'yt', {}, look_b)   # the fade's first frame shows only shot a, graded as a
    assert abs(float(out.mean()) - 0.2) < 1e-6 and 0.4 in seen
    seen.clear()
    spec['shots'][0]['look'] = None   # one look on both sides: the old single grade
    render.graded(spec, 1, 0.1, 'yt', {}, look_b)
    assert seen == [1.0]


def test_lint_checks_solid_colour_and_cut_rebases_frame_patterns(tmp_path):
    from vf import cut, lint, spec
    sp = spec.load(_ep2(tmp_path, shots=[dict(id='s1', dur=2, layers=[dict(type='solid', color='#000')])]))
    assert any('`color`' in m for lvl, _, m in lint.lint(sp, formats=()) if lvl == 'error')
    src = tmp_path / 'intro_src'
    (src / 'frames').mkdir(parents=True)
    (src / 'frames' / 'f001.png').write_bytes(b'x')
    dst = tmp_path / 'ep' / 'intro'
    dst.mkdir(parents=True, exist_ok=True)
    assert cut._rebase_path('frames/*.png', str(src), str(dst)) == '../../intro_src/frames/*.png'
    assert cut._rebase_path('frames/f%03d.png', str(src), str(dst)) == '../../intro_src/frames/f%03d.png'
    assert cut._rebase_path('nothing/*.png', str(src), str(dst)) == 'nothing/*.png'


def test_lint_catches_gen_inputs_and_synth_params_before_the_build(tmp_path):
    """Round 31m: a missing gen image, a bad image_from, a non-t2v shot without a first frame and bad synth
    parameters crashed after voices / clips; lint names each."""
    from vf import lint, spec
    shots = [dict(id='a', dur=2, gen=dict(image='kf/missing.png', motion='waves')),
             dict(id='b', dur=2, gen=dict(image_from='nosuch', motion='waves')),
             dict(id='c', dur=2, gen=dict(motion='waves')),                       # default k6: needs a frame
             dict(id='d', dur=2, gen=dict(engine='fastwan', motion='waves')),     # text-to-video: fine
             dict(id='e', dur=2, gen=dict(still=True, engine='fastwan', motion='waves')),
             dict(id='f', dur=2, gen=dict(keyframe='a harbour', motion='waves')),
             dict(id='g', dur=2, gen=dict(image_from='f', motion='waves'))]
    audio = dict(sfx=[dict(src='synth:rain?intensty=0.5'), dict(src='synth:piano?notes=A4'),
                      dict(src='synth:piano?notes=H4@0'), dict(src='synth:piano?dur=3&notes=A4@0;E5@0.5'),
                      dict(src='synth:ring?pattern=2,4')])
    sp = spec.load(_ep2(tmp_path, shots=shots, audio=audio))
    errs = [(w, m) for lvl, w, m in lint.lint(sp, formats=()) if lvl == 'error']
    by = lambda w: [m for x, m in errs if x == w]
    assert any('missing file kf/missing.png' in m for m in by('a'))
    assert any('image_from' in m for m in by('b'))
    assert any('needs `image:`' in m for m in by('c')) and any('still shot' in m for m in by('e'))
    assert not by('d') and not by('f') and not by('g')
    au = [m for m in by('audio')]
    assert any("sfx[0]" in m and 'intensty' in m for m in au)
    assert any("sfx[1]" in m for m in au) and any("sfx[2]" in m for m in au)
    assert not any("sfx[3]" in m or "sfx[4]" in m for m in au)


def test_t2v_keeps_the_chosen_takes_frame_dip_goes_through_graded_black_and_bracket_folders(tmp_path, monkeypatch):
    import inspect
    import numpy as np
    from vf import cut, render, stages, build
    src = inspect.getsource(stages.generate)
    assert "_first_frame(best[i]['raw'])" in src   # the kept take, not the last one made
    seen = []
    monkeypatch.setattr(render, 'compose', lambda spec, shot, u, fmt, ctx: np.full((2, 2, 3), 0.5, np.float32))
    monkeypatch.setattr(render.gpu, 'grade', lambda img, look: seen.append(float(img.mean())) or img + look['lift'])
    spec = dict(look=dict(lift=0.1), shots=[dict(id='a', dur=2.0, look=dict(lift=0.05)),
                                            dict(id='b', dur=2.0, transition=dict(type='dip', dur=1.0))])
    out = render.graded(spec, 1, 0.5, 'yt', {}, dict(lift=0.1))   # the dip's middle: this look's black, not 0
    assert abs(float(out.mean()) - 0.1) < 1e-6
    folder = tmp_path / 'intro [v2]'
    (folder / 'frames').mkdir(parents=True)
    (folder / 'frames' / 'f001.png').write_bytes(b'x')
    dst = tmp_path / 'ep'
    dst.mkdir()
    assert cut._rebase_path('frames/*.png', str(folder), str(dst)) == '../intro [v2]/frames/*.png'
    assert "encoding='utf-8'" in inspect.getsource(build.concat)


def test_round_31o_brackets_talk_image_from_synth_values_last_keyframe(tmp_path):
    import inspect
    import numpy as np
    from vf import layers, lint, spec, stages, synth, build
    # `[` in a folder name: the layer's frame pattern finds its files at render too
    d = tmp_path / 'show [v2]' / 'frames'
    d.mkdir(parents=True)
    (d / 'f000.png').write_bytes(b'x')
    assert layers._frame_files(str(d / '*.png')) == [str(d / 'f000.png')]
    assert spec._glob_in(str(tmp_path / 'show [v2]'), 'frames/f00?.png')
    # synth values that crash the mix
    for bad in ('synth:rain?dur=0', 'synth:rain?dur=-2', 'synth:rain?dur=nan', 'synth:rain?seed=-1'):
        assert synth.problem(bad), bad
    assert synth.problem('synth:rain?dur=3&seed=2') is None
    # talk shots, image_from as text and chains, last_keyframe
    shots = [dict(id='t', dur=2, gen=dict(image='portrait_typo.png', talk=dict(line='Hi'))),
             dict(id='u', dur=2, gen=dict(talk=dict(line='Hi'))),
             dict(id=1, dur=2, gen=dict(keyframe='harbour', motion='waves')),
             dict(id=2, dur=2, gen=dict(image_from='1', motion='waves')),
             dict(id='c', dur=2, gen=dict(image_from=2, keyframe='x', motion='waves')),
             dict(id='l', dur=2, gen=dict(engine='wan22', keyframe='x', motion='w', last_keyframe='door'))]
    sp = spec.load(_ep2(tmp_path / 'e', shots=shots, dialogue=[dict(who='n', text='Hi there', at=0)]))
    errs = [(str(w), m) for lvl, w, m in lint.lint(sp, formats=()) if lvl == 'error']
    by = lambda w: [m for x, m in errs if x == w]
    assert any('missing file portrait_typo.png' in m for m in by('t')) and any('talk shot' in m for m in by('u'))
    assert not by('2') and not by('c') and any('last_keyframe' in m for m in by('l'))
    # stages: `id: 1` / `image_from: "1"` and a chain resolve the same way lint reads them
    src = inspect.getsource(stages.keyframes)
    assert "str(s['id'])" in src and 'while src is not None' in src
    # synth music lasts the episode
    assert "syn(a['music'], True)" in inspect.getsource(build)


def test_round_31p_bracket_folders_everywhere_question_sprites_synth_item_dur(tmp_path):
    import inspect
    from vf import layers, lint, spec, synth, build, render, checks
    show = tmp_path / 'Show [2026]'
    fr = show / 'e1' / 'fr'
    fr.mkdir(parents=True)
    (fr / 'f_01.png').write_bytes(b'x')
    assert layers._frame_files(str(fr)) == [str(fr / 'f_01.png')]       # a frame folder under a [ folder
    assert layers.vglob(str(fr / 'f_??.png')) == [str(fr / 'f_01.png')]
    assert layers.is_seq(str(fr / 'f_??.png')) and not layers.is_seq(str(fr / 'f_01.png'))
    sp = dict(root=str(show / 'e1'), series_dir=str(show), shots=[dict(id='a', dur=1, layers=[
        dict(type='sprite', src='fr/f_*.png')])])
    assert render.shot_deps(sp, 0) == [str(fr / 'f_01.png')]   # frame content is in the segment key
    out = show / 'e1' / 'out'
    out.mkdir()
    assert "glob.escape(root)" in inspect.getsource(checks.check)
    # an item's `dur:` is checked as the mix renders it
    sp2 = spec.load(_ep2(tmp_path / 'x', audio=dict(sfx=[dict(src='synth:hit', at=0.5, dur=-2),
                                                         dict(src='synth:riser', dur=0.00001),
                                                         dict(src='synth:piano?notes=A3@-1'),
                                                         dict(src='synth:hit', dur=0.5)])))
    au = [m for lvl, w, m in lint.lint(sp2, formats=()) if lvl == 'error' and w == 'audio']
    assert any('sfx[0]' in m for m in au) and any('sfx[1]' in m for m in au) and any('sfx[2]' in m for m in au)
    assert not any('sfx[3]' in m for m in au)
    assert synth.sized('synth:drone', 5.0) == 'synth:drone?dur=5.000' and synth.sized('synth:x?dur=2', 5) == 'synth:x?dur=2'
    assert "float(x.get('start') or 0)" in inspect.getsource(build)   # music from `start:` is not looped short


def test_round_31q_gen_layer_values_talk_shapes_video_as_image_mask_patterns(tmp_path):
    import numpy as np
    from vf import cut, lint, spec, synth
    ep = _ep2(tmp_path / 'x', shots=[
        dict(id='z', dur=2, gen=dict(image='img.png', motion='w', zoom='1.2x', tint='orange', focus='center',
                                     sharpen='high')),
        dict(id='t', dur=2, gen=dict(image='img.png', talk='Hello there')),
        dict(id='l', dur=2, gen=dict(image='img.png', motion='w', lipsync='Hello there')),
        dict(id='v', dur=2, layers=[dict(type='sprite', src='img.mp4')]),
        dict(id='m', dur=2, layers=[dict(type='image', src='img.png', mask='masks/*.png')]),
        dict(id='ok', dur=2, gen=dict(image='img.png', motion='w', zoom=1.2, tint='#ff8800', focus=[0.5, 0.4]))])
    import os
    open(os.path.join(os.path.dirname(ep), 'img.mp4'), 'wb').write(b'x')
    errs = [(str(w), m) for lvl, w, m in lint.lint(spec.load(ep), formats=()) if lvl == 'error']
    joined = ' | '.join(m for _, m in errs)
    for k in ('`zoom`', '`tint`', '`focus`', '`sharpen`', '`talk` must be a block', '`lipsync` must be a block',
              'img.mp4 is a video', '`mask` must be one image file'):
        assert k in joined, k
    assert not [m for w, m in errs if w.startswith('ok')]
    # vf cut rebases a pattern under a [-named sub folder; heartbeat with a falling rate renders
    src = tmp_path / 'intro'
    (src / 'frames [v2]').mkdir(parents=True)
    (src / 'frames [v2]' / 'f001.png').write_bytes(b'x')
    (tmp_path / 'ep' / 'intro').mkdir(parents=True)
    assert cut._rebase_path('frames [v2]/*.png', str(src), str(tmp_path / 'ep' / 'intro')) == '../../intro/frames [v2]/*.png'
    assert synth.heartbeat(3, np.random.default_rng(1), bpm=60, rise=-200).shape[1] == 3 * synth.SR


def test_round_31r_judge_yes_k6_only_features_still_ink_voiceless_lines_image_sequences(tmp_path):
    import inspect
    from vf import lint, spec, stages
    shots = [
        dict(id='j', dur=2, gen=dict(engine='k6', image='img.png', motion='w',
                                     judge=[dict(q='Is the lamp lit?', expect='maybe')])),
        dict(id='p', dur=2, gen=dict(image='img.png', motion='w', lipsync=dict(line='Hello'))),   # default profile
        dict(id='s', dur=2, gen=dict(image='img.png', still=True, stamp=[dict(img='img.png')])),
        dict(id='n', dur=2, gen=dict(engine='k6', image='img.png', motion='w', ink=dict(text='OPEN', color='black',
                                                                                         style='engraved'))),
        dict(id='v', dur=2, gen=dict(engine='k6', image='img.png', motion='w', lipsync=dict(line='Later'))),
        dict(id='i', dur=2, layers=[dict(type='image', src='frames/*.png')]),
        dict(id='f', dur=2, gen=dict(engine='k6', image='img.png', motion='w', lipsync=False, talk=False)),
        dict(id='ok', dur=2, gen=dict(engine='k6', image='img.png', motion='w', lipsync=dict(line='Hello'),
                                      judge=[dict(q='Is the lamp lit?', expect=True)]))]
    dia = [dict(who='nar', text='Hello there', at=0), dict(who='Nar', text='Later that night', at=1)]
    import os
    ep = _ep2(tmp_path / 'x', shots=shots, dialogue=dia, voices=dict(nar='default'))
    os.makedirs(os.path.join(os.path.dirname(ep), 'frames'))
    open(os.path.join(os.path.dirname(ep), 'frames', 'f1.png'), 'wb').write(b'x')
    errs = [(str(w), m) for lvl, w, m in lint.lint(spec.load(ep), formats=()) if lvl == 'error']
    by = lambda w: ' | '.join(m for x, m in errs if x == w or x.startswith(w + ' '))
    assert 'expect' in by('j') and 'K6-path' in by('p') and 'still: true' in by('s')
    assert 'colour' in by('n') and 'ink style' in by('n')
    assert 'no voice' in by('v') and 'image layer reads one image file' in by('i')
    assert not by('f') and not by('ok')
    src = inspect.getsource(stages)
    assert "{True: 'yes', False: 'no'}" in src and "img = ink(g['_image'], g['ink'])[0]" in src


def test_round_31s_baked_ink_any_profile_edit_paths_profile_info_judge_mapping_still_lock(tmp_path):
    import os
    from vf import lint, spec, stages
    shots = [
        dict(id='b', dur=2, gen=dict(profile='fast', image='img.png', motion='w',
                                     ink=dict(text='NO 7', center=[.5, .5], bake=True))),
        dict(id='e', dur=2, gen=dict(engine='k6', image='img.png', motion='w', stamp=dict(img='nope.png', key='img.png',
                                                                                          box=[0, 0, 1, 1]))),
        dict(id='q', dur=2, gen=dict(engine='k6', image='img.png', motion='w', judge=dict(q='Lit?', expect='yes'))),
        dict(id='l', dur=2, gen=dict(still=True, image='img.png', lock=dict(keep=[0, 0, 1, 1]))),
        dict(id='d', dur=2, gen=dict(image='img.png', motion='w'))]
    ep = _ep2(tmp_path / 'x', shots=shots)
    items = lint.lint(spec.load(ep), formats=())
    by = lambda w, lvl='error': ' | '.join(m for l, x, m in items if l == lvl and (str(x) == w or str(x).startswith(w + ' ')))
    assert not by('b')
    assert 'gen.stamp.img: missing file nope.png' in by('e') and 'judge` must be a list' in by('q')
    assert '`lock`' in by('l') and "runs profile 'fast'" in by('d', 'info')
    sp = spec.load(ep)
    got = stages._edit_paths(sp, dict(img='img.png', key='img.png', box=[0, 0, 1, 1]))
    assert got['img'] == os.path.join(os.path.dirname(ep), 'img.png') and got['box'] == [0, 0, 1, 1]


def test_round_31t_t2v_baked_ink_image_from_smoke_bad_ink_entry_percent_pattern(tmp_path):
    import os
    from vf import lint, spec
    shots = [
        dict(id='t', dur=2, gen=dict(engine='fastwan', motion='w', ink=dict(text='ROOM 12', center=[.5, .5],
                                                                           bake=True))),
        dict(id='a', dur=2, gen=dict(keyframe='a burning cigarette in a glass ashtray', motion='w')),
        dict(id='b', dur=2, gen=dict(image_from='a', motion='Smoke curls up from the cigarette in the ashtray.')),
        dict(id='i', dur=2, gen=dict(engine='k6', image='img.png', motion='w', ink=['OPEN 9-5'])),
        dict(id='f', dur=2, layers=[dict(type='video', src='frames/f%04d.png')])]
    d = tmp_path / 'x' / 'ep' / 'frames'
    ep = _ep2(tmp_path / 'x', shots=shots)
    os.makedirs(d, exist_ok=True)
    (d / 'f0001.png').write_bytes(b'x')
    errs = [(str(w), m) for lvl, w, m in lint.lint(spec.load(ep), formats=()) if lvl == 'error']
    by = lambda w: ' | '.join(m for x, m in errs if x == w or x.startswith(w + ' '))
    assert 'bake: true' in by('t') and not by('b') and 'must be a block' in by('i') and not by('f')


def test_round_31u_numbered_patterns_everywhere_image_from_image_smoke_ink_text_types(tmp_path):
    import os
    from vf import layers, lint, render, spec
    d = tmp_path / 'f'
    d.mkdir()
    for i in (1, 2):
        (d / f's{i:04d}.png').write_bytes(b'x')
    pat = str(d / 's%04d.png')
    assert layers.is_seq(pat) and layers._frame_files(pat) == [str(d / 's0001.png'), str(d / 's0002.png')]
    sp = dict(root=str(tmp_path), series_dir=str(tmp_path), shots=[dict(id='a', dur=1, layers=[
        dict(type='video', src='f/s%04d.png')])])
    assert len(render.shot_deps(sp, 0)) == 2   # the frames are in the segment key
    mot = 'Steam rises slowly from the coffee cup on the table.'
    ep = _ep2(tmp_path / 'x', shots=[
        dict(id='a', dur=2, gen=dict(image='img.png', engine='fastwan', motion=mot)),
        dict(id='b', dur=2, gen=dict(image_from='a', engine='fastwan', seed=2, motion=mot)),
        dict(id='i', dur=2, layers=[dict(type='image', src='f/s%04d.png')]),
        dict(id='n', dur=2, gen=dict(engine='k6', image='img.png', motion='w', ink=dict(text=False, center=[.5, .5]))),
        dict(id='d', dur=2, gen=dict(engine='k6', image='img.png', motion='w',
                                     ink=dict(text=__import__('datetime').date(2026, 1, 1), center=[.5, .5])))])
    import shutil
    shutil.copytree(d, os.path.join(os.path.dirname(ep), 'f'))
    import pytest
    with pytest.raises(Exception, match='gen.ink: YAML read the text as False'):
        spec.load(ep)
    import yaml
    doc = yaml.safe_load(open(ep))
    doc['shots'] = [s for s in doc['shots'] if s['id'] != 'n']
    open(ep, 'w').write(yaml.safe_dump(doc))
    s = spec.load(ep)
    assert [x for x in s['shots'] if x['id'] == 'd'][0]['gen']['ink']['text'] == '2026-01-01'
    errs = [(str(w), m) for lvl, w, m in lint.lint(s, formats=()) if lvl == 'error']
    assert not [m for w, m in errs if w == 'b'] and any('image layer reads one image' in m for w, m in errs
                                                        if w.startswith('i'))


def test_round_31v_percent_names_octal_float_text_gc_brackets(tmp_path, monkeypatch):
    import os
    import pytest
    from vf import gc, layers, lint, spec
    f = tmp_path / 'teaser_100%done.mp4'
    f.write_bytes(b'x')
    assert not layers.is_pattern(str(f)) and layers.is_pattern(str(tmp_path / 'f%04d.png'))
    ep = _ep2(tmp_path / 'x', shots=[dict(id='a', dur=2, layers=[dict(type='image', src='sale_50%discount.png'),
                                                                  dict(type='text', text='x')])])
    open(os.path.join(os.path.dirname(ep), 'sale_50%discount.png'), 'wb').write(b'x')
    doc = open(ep).read().replace("text: x", "text: 0700")
    open(ep, 'w').write(doc)
    s = spec.load(ep)
    assert s['shots'][0]['layers'][1]['text'] == '0700'
    assert not [m for lvl, w, m in lint.lint(s, formats=()) if lvl == 'error']
    open(ep, 'w').write(doc.replace("text: '0700'", "text: 4.50").replace('text: 0700', 'text: 4.50'))
    with pytest.raises(Exception, match='put it in quotes'):
        spec.load(ep)
    root = tmp_path / 'repo [v2]'
    (root / 'series' / 's' / 'e').mkdir(parents=True)
    (root / 'series' / 's' / 'e' / 'episode.yaml').write_text('{}')
    monkeypatch.setattr(gc, 'ROOT', str(root))
    assert gc._episodes() == [str(root / 'series' / 's' / 'e' / 'episode.yaml')]
