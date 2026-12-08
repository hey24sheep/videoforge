"""AI generation control flow (vf/stages.py, vf/k6.py, vf/gen/bridge.py, vf/gen/k6_batch.py) with every model mocked.
CPU only, no network, no GPU."""
import contextlib, json, os, socket, subprocess, sys, threading, time, types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from vf import k6, lint, stages  # noqa: E402
from vf.gen import bridge  # noqa: E402


@pytest.fixture
def gen_env(monkeypatch, tmp_path):
    """No GPU lock file, no worker, no cast lock, no talk shots, keyframes already set."""
    from vf import gpulock, cast, talk
    calls = []
    monkeypatch.setattr(gpulock, 'gpu_lock', lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(bridge, 'stop_gen', lambda: calls.append('stop'))
    monkeypatch.setattr(bridge, 'park_gen', lambda: calls.append('park'))
    monkeypatch.setattr(cast, 'enabled', lambda spec: False)
    monkeypatch.setattr(talk, 'stage', lambda spec, shots, formats, log: [])
    monkeypatch.setattr(stages, 'keyframes', lambda spec, formats, log: None)
    monkeypatch.setattr(k6, 'finish', lambda clip, fps, ft, **kw: clip + '.fin')
    monkeypatch.setattr(k6, 'ROOT', str(tmp_path))
    monkeypatch.setattr(k6, '_nvidia', lambda: True)   # the GPU builds these tests model (judge runs, lip-sync allowed)
    return types.SimpleNamespace(calls=calls, tmp=tmp_path)


def _spec(tmp, shots, **kw):
    return dict(dict(style=None, series={}, gen={'judge': True}, root=str(tmp), fps=60, dialogue=[],
                     motion={'interpolate': False}, shots=shots), **kw)


def _shot(sid, **g):
    return dict(id=sid, dur=2.0, start=0, gen=dict(_image='/x/kf.png', motion='rain falls', profile='k6', **g))


class FakeClips:
    """k6.clips stand-in: plan[attempt][shot index in the batch] = file name, or None for a failed clip."""

    def __init__(self, tmp, plan, err='k6 clip failed (VRAM cap)'):
        self.tmp, self.plan, self.batches, self.err = tmp, plan, [], err

    def __call__(self, jobs, log=print, on_clip=None, errors=None):
        self.batches.append([j['seed'] for j in jobs])
        out = []
        for n, name in enumerate(self.plan[len(self.batches) - 1]):
            if name is None:
                if errors is not None:
                    errors[n] = self.err
                out.append((None, 24))
            else:
                p = os.path.join(str(self.tmp), name)
                open(p, 'w').close()
                out.append((p, 24))
        return out


def _qc(scores):
    """_qc_clip stand-in: score/fail by clip file name."""
    def f(path, hints):
        sc = scores.get(os.path.basename(path), 0.0)
        return path, dict(score=sc, fail=sc > 1, reasons=[f'qc {sc}'] if sc > 1 else [], frames=0)
    return f


def _judge(answers):
    """run_gen('judge') stand-in: answers[clip name] = list of failed questions, or 'error' / 'raise'."""
    def run_gen(module, jobs, check=True, **kw):
        assert module == 'judge'
        out = []
        for i, j in enumerate(jobs):
            a = answers.get(os.path.basename(j['clip']), [])
            if a == 'raise':
                raise ConnectionRefusedError('worker gone')
            if a == 'error':
                out.append(dict(i=i, ok=False, error='CUDA error: out of memory'))
                continue
            ans = [dict(q=q, answer='yes', expect='no', **{'pass': False}) for q in a]
            out.append(dict(i=i, ok=True, answers=ans, fail=bool(ans)))
        return out
    return run_gen


# ---------------------------------------------------------------- item 1: mixed profiles
def test_mixed_profiles_split_and_order(monkeypatch, gen_env):
    sent = {}

    def run_gen(module, jobs, check=True, **kw):
        sent['worker'] = [j['seed'] for j in jobs]
        assert module == 'video' and not check
        assert all('engine' not in j and j['profile'] != 'k6' for j in jobs)
        out = []
        for j in jobs:
            p = os.path.join(str(gen_env.tmp), f"w{j['seed']}.mp4")
            open(p, 'w').close()
            out.append(dict(ok=True, out=p, fps=24))
        return out

    def clips(jobs, log=print, on_clip=None, errors=None):
        sent['k6'] = [(j['seed'], j.get('engine')) for j in jobs]
        gen_env.calls.append('k6.clips')
        return [(os.path.join(str(gen_env.tmp), f"k{j['seed']}.mp4"), 16 if j.get('engine') == 'wan22' else 24)
                for j in jobs]

    monkeypatch.setattr(bridge, 'run_gen', run_gen)
    monkeypatch.setattr(k6, 'clips', clips)
    batch = [dict(seed=1, profile='k6'), dict(seed=2, profile='fast'), dict(seed=3, profile='k6', engine='wan22'),
             dict(seed=4, profile='quality')]
    res = stages._make_clips(bridge, batch, lambda *a: None)
    assert sent == {'worker': [2, 4], 'k6': [(1, None), (3, 'wan22')]}
    assert [os.path.basename(r['out']) for r in res] == ['k1.mp4', 'w2.mp4', 'k3.mp4', 'w4.mp4']
    assert [r['fps'] for r in res] == [24, 24, 16, 24]


def test_worker_failure_is_a_missing_clip_not_a_crash(monkeypatch, gen_env):
    monkeypatch.setattr(bridge, 'run_gen', lambda m, jobs, check=True, **kw: [dict(i=0, ok=False, error='OOM')])
    res = stages._make_clips(bridge, [dict(seed=1, profile='fast')], lambda *a: None)
    assert res == [dict(out=None, fps=24, error='OOM')]


# ---------------------------------------------------------------- item 2: worker freed before engine children
def _k6_fakes(monkeypatch, tmp, engine_ok=True, k6_exc=None):
    from vf import gpulock, proc
    order = []
    monkeypatch.setattr(gpulock, 'gpu_lock', lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(k6, 'ROOT', str(tmp))
    monkeypatch.setattr(k6, '_fhash', lambda p: f'H({p})')
    monkeypatch.setattr(bridge, 'stop_gen', lambda: order.append('stop'))

    def eng(E, jobs, log, errors):
        order.append(E.name)
        for j in jobs:
            if engine_ok:
                open(j['out'], 'w').close()
            else:
                errors[j['out']] = f'{E.name}: RuntimeError: no video'

    def run(cmd, name, log, on_line, env=None):   # k6._run_watched for the k6_batch child
        order.append('k6')
        if k6_exc:
            return f'exited 1 ({k6_exc!r})'
        for j in json.load(open(cmd[3])):
            open(j['out'], 'w').close()
    monkeypatch.setattr(k6, '_engine_clips', eng)
    monkeypatch.setattr(k6, '_run_watched', run)
    return order


JOB = dict(image='/x/a.png', prompt='p', seed=1, frames=121, width=384, height=672, profile='k6')


def test_worker_stopped_once_before_any_engine(monkeypatch, tmp_path):
    order = _k6_fakes(monkeypatch, tmp_path)
    res = k6.clips([dict(JOB, engine='ltx'), dict(JOB, engine='wan22'), dict(JOB)], log=lambda *a: None)
    assert order == ['stop', 'ltx', 'wan22', 'k6']
    assert all(p and os.path.exists(p) for p, _ in res)
    order.clear()
    k6.clips([dict(JOB, engine='ltx'), dict(JOB)], log=lambda *a: None)  # all cached now: nothing loads, no stop
    assert order == []


def test_engine_only_batch_frees_worker(monkeypatch, tmp_path):
    order = _k6_fakes(monkeypatch, tmp_path)
    k6.clips([dict(JOB, engine='ltx')], log=lambda *a: None)
    assert order == ['stop', 'ltx']


# ---------------------------------------------------------------- item 3: failed clips
def test_engine_failure_returns_none_with_reason(monkeypatch, tmp_path):
    _k6_fakes(monkeypatch, tmp_path, engine_ok=False)
    errs = {}
    res = k6.clips([dict(JOB, engine='ltx'), dict(JOB, seed=2)], log=lambda *a: None, errors=errs)
    assert res[0] == (None, 24) and res[1][0] and os.path.exists(res[1][0])
    assert 'no video' in errs[0] and 1 not in errs


def test_k6_batch_crash_returns_none(monkeypatch, tmp_path):
    _k6_fakes(monkeypatch, tmp_path, k6_exc=subprocess.CalledProcessError(1, ['k6_batch']))
    errs = {}
    res = k6.clips([dict(JOB)], log=lambda *a: None, errors=errs)
    assert res == [(None, 24)] and 'k6 batch failed' in errs[0]


def test_engine_runner_lines(monkeypatch, tmp_path):
    """_engine_clips: ok lines move the file, failed lines and a non-zero exit become reasons, never an exception."""
    from vf import gpulock, engines
    monkeypatch.setattr(gpulock, 'gpu_lock', lambda *a, **k: contextlib.nullcontext())
    jobs = [dict(JOB, out=str(tmp_path / 'a.mp4')), dict(JOB, out=str(tmp_path / 'b.mp4')),
            dict(JOB, out=str(tmp_path / 'c.mp4'))]

    class P:
        def __init__(self, args, **kw):
            open(jobs[0]['out'] + '.part.mp4', 'w').close()
            self.stdout = iter([json.dumps(dict(i=0, ok=True, out=jobs[0]['out'] + '.part.mp4', seconds=3)) + '\n',
                                json.dumps(dict(i=1, ok=False, error='OOM')) + '\n'])
            self.stderr = iter([])

        def wait(self, timeout=None):
            return 3
    monkeypatch.setattr(k6.subprocess, 'Popen', P)
    errs = {}
    k6._engine_clips(engines.get('ltx'), jobs, lambda *a: None, errs)
    assert os.path.exists(jobs[0]['out'])
    assert errs == {jobs[1]['out']: 'ltx: OOM', jobs[2]['out']: 'ltx runner exited 3'}


def test_failed_reroll_keeps_best_existing_take(monkeypatch, gen_env):
    fc = FakeClips(gen_env.tmp, [['a0.mp4'], [None]])
    monkeypatch.setattr(k6, 'clips', fc)
    monkeypatch.setattr(stages, '_qc_clip', _qc({'a0.mp4': 3.0}))
    monkeypatch.setattr(bridge, 'run_gen', _judge({}))
    spec = _spec(gen_env.tmp, [_shot('s1')])
    stages.generate(spec, ['short'], log=lambda *a: None, retries=1)
    take = spec['shots'][0]['gen']['_take']
    assert os.path.basename(take['raw']) == 'a0.mp4' and take['seed'] == 1
    assert fc.batches == [[1], [1001]]
    assert spec['shots'][0]['layers'][0]['src'].endswith('a0.mp4.fin')


def test_all_attempts_failed_one_clear_error(monkeypatch, gen_env):
    monkeypatch.setattr(k6, 'clips', FakeClips(gen_env.tmp, [[None, 'b0.mp4'], [None]]))
    monkeypatch.setattr(stages, '_qc_clip', _qc({}))
    monkeypatch.setattr(bridge, 'run_gen', _judge({}))
    spec = _spec(gen_env.tmp, [_shot('s1'), _shot('s2')])
    with pytest.raises(RuntimeError) as e:
        stages.generate(spec, ['short'], log=lambda *a: None, retries=1)
    msg = str(e.value)
    assert 'shot s1' in msg and 'VRAM cap' in msg and 's2' not in msg
    assert 'park' in gen_env.calls  # the worker is still handed back


# ---------------------------------------------------------------- item 5: judge errors
def test_judge_error_marks_unjudged(monkeypatch, gen_env):
    monkeypatch.setattr(k6, 'clips', FakeClips(gen_env.tmp, [['a0.mp4']]))
    monkeypatch.setattr(stages, '_qc_clip', _qc({}))
    monkeypatch.setattr(bridge, 'run_gen', _judge({'a0.mp4': 'error'}))
    logs = []
    spec = _spec(gen_env.tmp, [_shot('s1')])
    stages.generate(spec, ['short'], log=logs.append, retries=2)
    take = spec['shots'][0]['gen']['_take']
    assert take['unjudged'] is True and any('unjudged' in f for f in take['flags'])
    assert any('unjudged' in r for r in take['reasons'])
    assert any('FLAG take unjudged' in m for m in logs)


def test_judged_clean_take_beats_unjudged(monkeypatch, gen_env):
    monkeypatch.setattr(k6, 'clips', FakeClips(gen_env.tmp, [['a0.mp4'], ['a1.mp4']]))
    monkeypatch.setattr(stages, '_qc_clip', _qc({'a0.mp4': 3.0, 'a1.mp4': 0.5}))
    monkeypatch.setattr(bridge, 'run_gen', _judge({'a1.mp4': 'error'}))
    spec = _spec(gen_env.tmp, [_shot('s1')])
    stages.generate(spec, ['short'], log=lambda *a: None, retries=1)
    take = spec['shots'][0]['gen']['_take']
    assert os.path.basename(take['raw']) == 'a1.mp4' and take['unjudged']  # 0.5 + 1 < 3.0: kept, but flagged


def test_no_gpu_skips_the_judge_with_one_note(monkeypatch, gen_env):
    monkeypatch.setattr(k6, '_nvidia', lambda: False)
    monkeypatch.setattr(k6, 'clips', FakeClips(gen_env.tmp, [['a0.mp4', 'b0.mp4'], ['a1.mp4']]))
    monkeypatch.setattr(stages, '_qc_clip', _qc({'a0.mp4': 3.0}))
    monkeypatch.setattr(bridge, 'run_gen', lambda *a, **k: pytest.fail('judge worker started'))
    logs = []
    spec = _spec(gen_env.tmp, [_shot('s1'), _shot('s2')])
    stages.generate(spec, ['short'], log=logs.append, retries=1)
    assert sum('judge: skipped' in m for m in logs) == 1   # once per build, not per take or attempt
    for s in spec['shots']:
        assert s['gen']['_take']['unjudged'] and 'NVIDIA' in ' '.join(s['gen']['_take']['flags'])


def test_lipsync_without_nvidia_stops_before_keyframes(monkeypatch, gen_env):
    monkeypatch.setattr(k6, '_nvidia', lambda: False)
    monkeypatch.setattr(stages, 'keyframes', lambda *a: pytest.fail('keyframes made'))
    monkeypatch.setattr(k6, 'clips', lambda *a, **k: pytest.fail('clips made'))
    spec = _spec(gen_env.tmp, [_shot('s1'), _shot('s2', lipsync=dict(line='Hi')), _shot('s3', engine='fastwan')])
    with pytest.raises(ValueError, match=r'shot s2: gen.lipsync needs an NVIDIA GPU'):
        stages.generate(spec, ['short'], log=lambda *a: None)
    stages._check_lipsync_gpu(spec, [_shot('s4', lipsync=dict(line='Hi'), still=True),   # no clip: no lip-sync
                                     dict(id='s5', gen=dict(lipsync=dict(line='Hi'), profile='fast'))])
    monkeypatch.setattr(k6, '_nvidia', lambda: True)
    stages._check_lipsync_gpu(spec, spec['shots'])


def test_judge_worker_without_cuda_does_not_load(monkeypatch, tmp_path):
    from vf.gen import judge
    monkeypatch.setattr(judge, '_cuda', lambda: False)
    monkeypatch.setattr(judge, '_load', lambda *a, **k: pytest.fail('model loaded'))
    out = judge.run_jobs([dict(clip=str(tmp_path / 'a.mp4'), checklist=True)], emit=lambda r: None)
    assert out[0]['ok'] is False and 'no CUDA GPU' in out[0]['error']


def test_judge_exception_all_unjudged(monkeypatch):
    calls = []
    fake = types.SimpleNamespace(run_gen=_judge({'x.mp4': 'raise'}))
    monkeypatch.setattr(stages, '_judge_jobs', lambda spec, sc: [dict(clip='/t/x.mp4'), None])
    from vf import gpulock
    monkeypatch.setattr(gpulock, 'gpu_lock', lambda *a, **k: contextlib.nullcontext())
    out = stages._run_judge(fake, {'gen': {}}, [None, None], calls.append)
    assert out[0]['unjudged'] and 'worker gone' in out[0]['unjudged'] and not out[0]['fail']
    assert out[1]['unjudged'] is None


def test_judge_result_without_verdict_is_unjudged(monkeypatch):
    from vf import gpulock
    monkeypatch.setattr(gpulock, 'gpu_lock', lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(stages, '_judge_jobs', lambda spec, sc: [dict(clip='/t/a.mp4'), dict(clip='/t/b.mp4')])
    fake = types.SimpleNamespace(run_gen=lambda m, jobs, check=True: [dict(i=0, ok=False, error='boom'),
                                                                       dict(i=1, ok=True, answers=[], fail=False)])
    out = stages._run_judge(fake, {'gen': {}}, [None, None], print)
    assert out[0]['unjudged'] == 'boom' and out[1]['unjudged'] is None and not out[1]['fail']


# ---------------------------------------------------------------- item 7: early stop on a repeated judge failure
def test_same_judge_failure_twice_stops_rerolls(monkeypatch, gen_env):
    q = 'Is the lantern clearly visible in every one of these frames?'
    fc = FakeClips(gen_env.tmp, [['a0.mp4'], ['a1.mp4'], ['a2.mp4'], ['a3.mp4']])
    monkeypatch.setattr(k6, 'clips', fc)
    monkeypatch.setattr(stages, '_qc_clip', _qc({}))
    monkeypatch.setattr(bridge, 'run_gen', _judge({'a0.mp4': [q], 'a1.mp4': [q]}))
    logs = []
    spec = _spec(gen_env.tmp, [_shot('s1')])
    stages.generate(spec, ['short'], log=logs.append, retries=3)
    assert len(fc.batches) == 2  # not 4
    take = spec['shots'][0]['gen']['_take']
    assert any('keyframe suspect' in f for f in take['flags'])
    assert spec['shots'][0]['gen']['_image'] == '/x/kf.png'  # the keyframe itself is never changed
    assert any('FLAG keyframe suspect' in m for m in logs)


def test_different_judge_failures_keep_rerolling(monkeypatch, gen_env):
    fc = FakeClips(gen_env.tmp, [['a0.mp4'], ['a1.mp4'], ['a2.mp4']])
    monkeypatch.setattr(k6, 'clips', fc)
    monkeypatch.setattr(stages, '_qc_clip', _qc({}))
    monkeypatch.setattr(bridge, 'run_gen', _judge({'a0.mp4': ['q1'], 'a1.mp4': ['q2']}))
    spec = _spec(gen_env.tmp, [_shot('s1')])
    stages.generate(spec, ['short'], log=lambda *a: None, retries=3)
    assert len(fc.batches) == 3
    assert os.path.basename(spec['shots'][0]['gen']['_take']['raw']) == 'a2.mp4'
    assert 'flags' not in spec['shots'][0]['gen']['_take']


# ---------------------------------------------------------------- item 4: bridge timeout kills the worker
def test_bridge_timeout_kills_worker(monkeypatch, tmp_path):
    srv = socket.socket()
    srv.bind(('127.0.0.1', 0))
    srv.listen(1)
    held = []
    threading.Thread(target=lambda: held.append(srv.accept()), daemon=True).start()  # accepts, never answers
    killed = []
    monkeypatch.setattr(bridge, 'PORT', srv.getsockname()[1])
    monkeypatch.setattr(bridge, 'start_gen', lambda wait=120: True)
    monkeypatch.setattr(bridge, 'kill_gen', lambda: killed.append(1) or 4242)
    t = time.time()
    with pytest.raises(RuntimeError, match=r'no answer from the gen worker for 1 s; killed it \(pid 4242\)'):
        bridge.run_gen('video', [dict(image='/a.png')], timeout=1, persistent=True)
    assert killed == [1] and time.time() - t < 10
    srv.close()


def test_kill_gen_kills_the_worker_tree(monkeypatch, tmp_path):
    p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)', 'vf.gen.server'])
    try:
        pidf = tmp_path / 'gen_worker.pid'
        pidf.write_text(str(p.pid))
        monkeypatch.setattr(bridge, 'WORKER_PID', str(pidf))
        t = time.time()
        assert bridge.kill_gen() == p.pid
        p.wait(timeout=30)   # with psutil, kill_gen reaps it itself, so the exit code can read 0: check it ended early
        assert time.time() - t < 30 and not pidf.exists()
    finally:
        if p.poll() is None:
            p.kill()


def test_kill_gen_ignores_a_reused_pid(monkeypatch, tmp_path):
    p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])
    try:
        pidf = tmp_path / 'gen_worker.pid'
        pidf.write_text(str(p.pid))
        monkeypatch.setattr(bridge, 'WORKER_PID', str(pidf))
        assert bridge.kill_gen() is None and p.poll() is None
    finally:
        p.kill()


# ---------------------------------------------------------------- item 10: lipsync line prefix
def test_lipsync_line_prefix_errors():
    spec = dict(dialogue=[dict(text='Come alone.', at=1.0)], shots=[], gen={}, duration=5)
    s = dict(id='s9', dur=2.0, start=0, gen=dict(lipsync=dict(line='Come together')))
    with pytest.raises(ValueError, match=r"shot s9: gen.lipsync.line 'Come together'"):
        stages._lipsync_line(spec, s)
    assert stages._lipsync_line(spec, dict(s, gen=dict(lipsync=dict(line='Come')))) is spec['dialogue'][0]
    spec['shots'] = [s]
    assert any(l == 'error' and w == 's9' and 'lipsync' in m for l, w, m in lint.lint(spec))


def test_voicedir_tts_holds_gpu_lock():
    src = open(os.path.join(ROOT, 'vf', 'voicedir.py'), encoding='utf-8').read()
    import re
    calls = [m.start() for m in re.finditer(r"run_gen\('tts'", src)]
    assert len(calls) == 2   # the takes, and the kokoro: reference wavs
    for i in calls:
        assert re.search(r"with gpu_lock\('vf voicedir (tts|kokoro)'\)", src[i - 300:i])


# ---------------------------------------------------------------- item 8: k6_batch thermal guard
@pytest.fixture
def k6_batch(monkeypatch):
    """vf.gen.k6_batch imported with torch/PIL stubbed (no torch on this box)."""
    torch = types.ModuleType('torch')
    torch.set_num_threads = lambda n: None
    torch.device = lambda s: s
    pil = types.ModuleType('PIL')
    pil.Image = types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, 'torch', torch)
    monkeypatch.setitem(sys.modules, 'PIL', pil)
    monkeypatch.delitem(sys.modules, 'vf.gen.k6_batch', raising=False)
    import importlib
    m = importlib.import_module('vf.gen.k6_batch')
    yield m
    sys.modules.pop('vf.gen.k6_batch', None)


def test_k6_batch_thermal_fails_closed(monkeypatch, k6_batch):
    from vf import thermal
    waits = []
    monkeypatch.setattr(thermal, 'read', lambda: {})  # no sensor reads
    monkeypatch.setattr(thermal, 'wait_cool', lambda log=None, what='', start_at=None: waits.append(what) or 7.0)
    assert k6_batch.cool_down('step 1') == 7.0 and waits == ['k6 step 1']


def test_k6_batch_thermal_cool_reading_does_not_wait(monkeypatch, k6_batch):
    from vf import thermal
    monkeypatch.setattr(thermal, 'read', lambda: {'gpu': (55.0, 'nvidia-smi'), 'cpu': (60.0, 'amd')})
    monkeypatch.setattr(thermal, 'wait_cool', lambda **kw: pytest.fail('waited while cool'))
    k6_batch._THERMAL.append(k6_batch._Thermal())
    for _ in range(100):
        if k6_batch._THERMAL[0].last[1]:
            break
        time.sleep(0.02)
    assert k6_batch.cool_down('step 2') == 0.0 and k6_batch.gpu_temp() == 55


def test_k6_batch_hot_reading_waits(monkeypatch, k6_batch):
    from vf import thermal
    waits = []
    monkeypatch.setattr(thermal, 'read', lambda: {'gpu': (81.0, 'nvidia-smi')})
    monkeypatch.setattr(thermal, 'wait_cool', lambda log=None, what='', start_at=None: waits.append(what) or 30.0)
    k6_batch._THERMAL.append(k6_batch._Thermal())
    for _ in range(100):
        if k6_batch._THERMAL[0].last[1]:
            break
        time.sleep(0.02)
    assert k6_batch.cool_down('step 3') == 30.0 and waits == ['k6 step 3']


def test_k6_batch_single_clip_failure_exits_zero():
    src = open(os.path.join(ROOT, 'vf', 'gen', 'k6_batch.py'), encoding='utf-8').read()
    assert 'raise SystemExit(f\'k6: {len(failed)}' not in src
    assert 'K6_TEMP_HI' not in src and 'wait_cool(' in src


def _runner(monkeypatch, out_lines, rc=0, hang=False, err_lines=()):
    from vf import gpulock, proc
    monkeypatch.setattr(gpulock, 'gpu_lock', lambda *a, **k: contextlib.nullcontext())
    killed = []
    monkeypatch.setattr(proc, '_kill_tree', lambda p: killed.append(p))

    class P:
        def __init__(self, args, **kw):
            self.stdout = iter(out_lines)
            self.stderr = iter(err_lines)

        def wait(self, timeout=None):
            if hang:
                raise k6.subprocess.TimeoutExpired('runner', timeout)
            return rc
    monkeypatch.setattr(k6.subprocess, 'Popen', P)
    return killed


def test_engine_runner_odd_lines_never_crash(monkeypatch, tmp_path):
    """A runner's own log lines that start with '{' (a dict repr, a line without `i`, an index out of range) are
    logged, not parsed: one stray line used to kill the build and throw away earlier takes."""
    from vf import engines
    jobs = [dict(JOB, out=str(tmp_path / 'a.mp4'))]
    open(jobs[0]['out'] + '.part.mp4', 'w').close()
    lines = ["{'model': 'loaded'}\n", '{"ok": true}\n', '{"i": 7, "ok": true}\n', 'plain log\n',
             json.dumps(dict(i=0, ok=True, seconds=2)) + '\n']
    _runner(monkeypatch, lines)
    errs, logs = {}, []
    k6._engine_clips(engines.get('ltx'), jobs, logs.append, errs)
    assert errs == {} and os.path.exists(jobs[0]['out'])
    assert any("{'model': 'loaded'}" in m for m in logs)


def test_engine_runner_hung_teardown_is_killed(monkeypatch, tmp_path):
    from vf import engines
    jobs = [dict(JOB, out=str(tmp_path / 'a.mp4'))]
    killed = _runner(monkeypatch, [], hang=True)
    errs = {}
    k6._engine_clips(engines.get('ltx'), jobs, lambda *a: None, errs)
    assert killed and 'hung' in errs[jobs[0]['out']]


def test_engine_runner_part_files_removed(monkeypatch, tmp_path):
    from vf import engines
    jobs = [dict(JOB, out=str(tmp_path / 'a.mp4'))]
    open(jobs[0]['out'] + '.part.mp4', 'w').close()
    _runner(monkeypatch, [json.dumps(dict(i=0, ok=False, error='OOM')) + '\n'])
    k6._engine_clips(engines.get('ltx'), jobs, lambda *a: None, {})
    assert not os.path.exists(jobs[0]['out'] + '.part.mp4')


def test_engine_runner_idle_watchdog(monkeypatch, tmp_path):
    """Silent on stdout and stderr for ENGINE_IDLE_S: killed. (Thermal pauses print every 5 min, so they never trip it.)"""
    import threading
    from vf import engines, gpulock, proc
    monkeypatch.setattr(gpulock, 'gpu_lock', lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(k6, 'ENGINE_IDLE_S', 0)
    gone = threading.Event()
    monkeypatch.setattr(proc, '_kill_tree', lambda p: gone.set())

    def silent():
        gone.wait(30)   # stdout stays open until the watchdog kills the runner
        return iter([])

    class P:
        def __init__(self, args, **kw):
            self.stderr = iter([])

        @property
        def stdout(self):
            return silent()

        def wait(self, timeout=None):
            return -9
    monkeypatch.setattr(k6.subprocess, 'Popen', P)
    jobs = [dict(JOB, out=str(tmp_path / 'a.mp4'))]
    errs = {}
    k6._engine_clips(engines.get('ltx'), jobs, lambda *a: None, errs)
    assert gone.is_set() and 'silent' in errs[jobs[0]['out']]


def test_no_reroll_when_a_new_seed_cannot_help(monkeypatch, gen_env):
    """A runner that died / ran out of memory is not re-rolled with another seed (it would only fail again)."""
    fc = FakeClips(gen_env.tmp, [['a0.mp4'], [None], [None]], err='ltx runner exited 3')
    monkeypatch.setattr(k6, 'clips', fc)
    monkeypatch.setattr(stages, '_qc_clip', _qc({'a0.mp4': 3.0}))
    monkeypatch.setattr(bridge, 'run_gen', _judge({}))
    spec = _spec(gen_env.tmp, [_shot('s1')])
    stages.generate(spec, ['short'], log=lambda *a: None, retries=2)
    assert fc.batches == [[1], [1001]]   # QC re-roll once, then the runner failure stops re-rolling
    assert os.path.basename(spec['shots'][0]['gen']['_take']['raw']) == 'a0.mp4'


def test_gen_worker_crash_keeps_earlier_take(monkeypatch, gen_env):
    """profile fast/quality: the gen worker dying on a re-roll is a missing clip, not a dead build."""
    calls = []

    def run_gen(kind, jobs, check=True, **kw):
        if kind != 'video':
            return _judge({})(kind, jobs, check=check, **kw)
        calls.append(1)
        if len(calls) == 1:
            p = os.path.join(str(gen_env.tmp), 'w0.mp4')
            open(p, 'w').close()
            return [dict(ok=True, out=p, fps=24)]
        raise ConnectionResetError('worker died')
    monkeypatch.setattr(bridge, 'run_gen', run_gen)
    monkeypatch.setattr(stages, '_qc_clip', _qc({'w0.mp4': 3.0}))
    shot = _shot('s1')
    shot['gen']['profile'] = 'fast'
    spec = _spec(gen_env.tmp, [shot])
    stages.generate(spec, ['short'], log=lambda *a: None, retries=1)
    assert os.path.basename(spec['shots'][0]['gen']['_take']['raw']) == 'w0.mp4'


def test_engine_result_lines_cannot_poison_other_keys(monkeypatch, tmp_path):
    """A 1-based or negative `i`, an `out` naming another job's file, `seconds: null` or `i: "0"`: no clip lands under
    another job's key and nothing raises."""
    from vf import engines
    jobs = [dict(JOB, out=str(tmp_path / 'a.mp4')), dict(JOB, out=str(tmp_path / 'b.mp4'))]
    open(jobs[0]['out'] + '.part.mp4', 'w').write('A')
    lines = [json.dumps(dict(i=-1, ok=True)) + '\n', json.dumps(dict(i=2, ok=True)) + '\n',
             json.dumps(dict(i='0', ok=True)) + '\n',
             json.dumps(dict(i=1, ok=True, out=jobs[0]['out'] + '.part.mp4')) + '\n',
             json.dumps(dict(i=0, ok=True, seconds=None)) + '\n']
    _runner(monkeypatch, lines)
    errs = {}
    k6._engine_clips(engines.get('ltx'), jobs, lambda *a: None, errs)
    assert open(jobs[0]['out']).read() == 'A'
    assert not os.path.exists(jobs[1]['out']) and 'wrote no file' in errs[jobs[1]['out']]


def test_k6_failed_line_reason_reaches_reroll_decision(monkeypatch, tmp_path):
    from vf import gpulock
    monkeypatch.setattr(gpulock, 'gpu_lock', lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(k6, '_fhash', lambda p: f'H({p})')
    monkeypatch.setattr(bridge, 'stop_gen', lambda: None)

    def run(cmd, name, log, on_line, env=None):
        j = json.load(open(cmd[3]))[0]
        on_line(f"FAILED {j['id']}: 480x864x121 does not fit in the 6.9 GB sampling cap\n")
    monkeypatch.setattr(k6, '_run_watched', run)
    errs = {}
    res = k6.clips([dict(JOB)], log=lambda *a: None, errors=errs)
    assert res[0][0] is None and 'does not fit' in errs[0]
    assert not stages._seed_fixable(errs[0])
    assert stages._seed_fixable('k6 clip failed (see the FAILED line in the log)')
    assert stages._seed_fixable('render of room_zoom.png drifted') and not stages._seed_fixable('CUDA OOM')


def test_identical_jobs_made_once(monkeypatch, tmp_path):
    order = _k6_fakes(monkeypatch, tmp_path)
    seen = []
    real = k6._run_watched

    def run(cmd, *a, **k):
        seen.append(len(json.load(open(cmd[3]))))
        return real(cmd, *a, **k)
    monkeypatch.setattr(k6, '_run_watched', run)
    res = k6.clips([dict(JOB), dict(JOB)], log=lambda *a: None)
    assert seen == [1] and res[0][0] == res[1][0] and os.path.exists(res[0][0])


def test_k6_env_settings_key_only_when_changed(monkeypatch):
    for v in ('K6_DECODE', 'K6_PRELIFT', 'K6_ATTN', 'K6_STEPS'):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr(k6, '_fhash', lambda p: 'H')
    base = k6._clip_key(dict(JOB), 'bf16')
    monkeypatch.setenv('K6_DECODE', 'vae')
    assert k6._clip_key(dict(JOB), 'bf16') == base
    monkeypatch.setenv('K6_DECODE', 'tae')
    assert k6._clip_key(dict(JOB), 'bf16') != base
    monkeypatch.delenv('K6_DECODE')
    monkeypatch.setenv('K6_STEPS', '8')
    assert k6._clip_key(dict(JOB), 'bf16') == k6._clip_key(dict(JOB, steps=8), 'bf16') != base


def test_bool_engine_env(monkeypatch):
    from vf import engines
    E = engines.Engine('b', 'B', 'b|v1', 'batch', 'gen', 'm', 24, env=(('flag', 'VF_XFLAG', False),))
    monkeypatch.setenv('VF_XFLAG', '0')
    off = E.settings()['flag']
    monkeypatch.setenv('VF_XFLAG', '1')
    assert off is False and E.settings()['flag'] is True


def test_zimage_precision_is_validated():
    from vf.gen import image
    assert image._prec('int8') == 'int8' and image._prec('bf16') == 'bf16'
    assert image._prec('') == image._prec('fp8store') == 'fp8store'   # empty = fp8store, the same key
    with pytest.raises(ValueError, match='VF_ZIMAGE_PREC'):
        image._prec('int9')
    with pytest.raises(ValueError):
        image._prec('FP8')


@pytest.mark.parametrize('key', ['lip_sync', 'lipsync'])
def test_lip_synced_shots_do_not_fail_qc_for_mouth_motion(key):
    from vf import stages
    spec = dict(gen={}, shots=[])
    s = dict(gen={'keyframe': 'a woman at a desk', 'motion': 'she speaks', key: True})
    assert stages.qc_hints(spec, s)['faces_speaking']
