"""Jobs: the GPU job slot (one launch wins a race), unique ids, pid-reuse liveness, failure causes of the last attempt,
the restart cap, `vf stop` on a process tree, terminal-build evidence. Linux/macOS, no GPU; every path in tmp."""
import importlib.util, json, os, subprocess, sys, time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JW = os.path.join(ROOT, 'tools', 'jobwatch.py')
posix = pytest.mark.skipif(os.name == 'nt', reason='POSIX signals')


@pytest.fixture
def iso(tmp_path, monkeypatch):
    """State dirs in tmp (never the repo's jobs/ or cache/), thermal guard off (no sensors here), no inherited slot."""
    env = dict(VF_STATE_DIR=str(tmp_path / 'state'), VF_JOBS_DIR=str(tmp_path / 'jobs'), VF_THERMAL='0')
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    for k in ('VF_SLOT_PID', 'VF_JOB_ID', 'VF_JOB'):
        monkeypatch.delenv(k, raising=False)
    from vf import procid
    procid.release_slot()
    yield tmp_path
    procid.release_slot()


def jobwatch():
    spec = importlib.util.spec_from_file_location('jobwatch_t', JW)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def sleeper(secs=30, **kw):
    return subprocess.Popen([sys.executable, '-c', f'import time; time.sleep({secs})'], **kw)


def test_detach_race_one_wins(iso):
    """N launches at once: exactly one starts, the rest are refused (exit 2) naming it."""
    n = 5
    ps = [subprocess.Popen([sys.executable, JW, 'run', '--name', 'race', '--', sys.executable, '-c',
                            'import time; time.sleep(5)'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
          for _ in range(n)]
    res = [(p.wait(60), *p.communicate()) for p in ps]
    started = [r for r in res if r[0] == 0 and 'started' in r[1]]
    refused = [r for r in res if r[0] == 2 and 'FAIL another job' in r[2]]
    assert len(started) == 1 and len(refused) == n - 1, res
    jw = jobwatch()
    jobs = jw._recent(1)
    assert len(jobs) == 1 and jobs[0]['id'] in refused[0][2]
    assert jw.busy() == [jobs[0]['id']]
    r = subprocess.run([sys.executable, JW, 'stop', '--id', 'race', '--grace', '1'], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    j = jw._load(os.path.join(jw.JOBS, jobs[0]['id'] + '.json'))
    assert j['status'] == 'stopped' and not jw.classify(j, 12)['alive']
    assert jw.busy() == []


def test_unique_ids(iso):
    jw = jobwatch()
    ids = {jw._create(dict(id='20261207_120000_build_demo_ep01', log=None))['id'] for _ in range(20)}
    assert len(ids) == 20 and all(i.startswith('20261207_120000_build_demo_ep01_') for i in ids)


def test_pid_reuse_is_not_alive(iso):
    from vf import procid
    p = sleeper()
    try:
        assert procid.alive(p.pid) and procid.alive(p.pid, time.time())
        # a record written an hour ago names a process born after it: a reused pid
        assert not procid.alive(p.pid, time.time() - 3600)
        d = procid.builds_dir()
        os.makedirs(d)
        log = os.path.join(d, f'{p.pid}.log')
        open(log, 'w').write('render short 3/9\n')
        json.dump(dict(pid=p.pid, since=time.time() - 3600, cmd='build', log=log,
                       episode='/x/series/demo/ep01/episode.yaml'), open(os.path.join(d, f'{p.pid}.json'), 'w'))
        from vf import status
        assert status.busy() == []           # the stale record does not make the sleeper a running build
        assert status._shell(f'pid {p.pid}') is None   # so vf stop cannot kill it
        assert p.poll() is None
        jw = jobwatch()
        kept = jw._recent(2)                 # the dead record's log is kept as a KILLED job
        assert len(kept) == 1 and jw.classify(kept[0], 12)['status'] == 'KILLED'
        assert 'build_demo_ep01' in kept[0]['id'] and open(kept[0]['log']).read().startswith('render')
        assert not os.path.exists(log)
    finally:
        p.kill()
        p.wait()


def test_classify_uses_the_last_attempt(iso):
    jw = jobwatch()
    os.makedirs(jw.JOBS)
    log = os.path.join(jw.JOBS, 'j.log')
    open(log, 'w').write('=== jobwatch start 1\ntorch.OutOfMemoryError: CUDA out of memory\n'
                         '=== jobwatch start 2\nEncodeRefused: new prompts\n')
    j = dict(id='j', log=log, started=time.time(), rc=1, ended=time.time())
    assert jw.classify(j, 12)['cause']['label'] == 'new prompts need the text encoder'
    # within one attempt the latest match is the failure, not an earlier list entry
    open(log, 'w').write('=== jobwatch start 1\nBrokenPipeError\n...\nsubprocess.TimeoutExpired: x\n')
    assert jw.classify(j, 12)['cause']['label'] == 'a child process timed out'


def test_restart_cap_and_repeated_cause(iso, capsys):
    jw = jobwatch()
    os.makedirs(jw.JOBS)
    log = os.path.join(jw.JOBS, 'k.log')
    open(log, 'w').write('=== jobwatch start\nCUDA out of memory\n')
    base = dict(id='20261207_000000_build_demo_ep01_aaaa', name='build_demo_ep01', log=log, argv=['true'], cwd=ROOT,
                resumable=True, started=time.time(), rc=1, ended=time.time(), status='failed', env={})
    for extra, why in ((dict(restarts=3), 'restarted 3 times'),
                       (dict(restarts=1, restart_cause='GPU out of memory (another process on the card?)'), 'same cause')):
        j = dict(base, **extra)
        jw._save(j)
        c = jw.classify(j, 10 ** 9)
        assert jw._due(j, c) and why in jw._no_restart(j, c)

        class A:
            id, hours, force = '', 48, False
        jw.cmd_restart(A)
        out = capsys.readouterr().out
        assert 'not restarting' in out and 'nothing to restart' in out


@posix
def test_stop_escalates_on_a_stubborn_tree(iso):
    """A tree that ignores Ctrl+C and SIGTERM is killed after the grace time; the result says so."""
    from vf import procid
    code = ('import signal, subprocess, sys, time\n'
            'signal.signal(signal.SIGINT, signal.SIG_IGN); signal.signal(signal.SIGTERM, signal.SIG_IGN)\n'
            'c = subprocess.Popen([sys.executable, "-c", "import signal, time; '
            'signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"])\n'
            'print(c.pid, flush=True); time.sleep(60)\n')
    p = subprocess.Popen([sys.executable, '-c', code], stdout=subprocess.PIPE, text=True)
    child = int(p.stdout.readline())
    t = time.time()
    assert procid.kill_tree(p.pid, grace=1.0)
    assert time.time() - t < 10
    p.wait(5)
    assert not procid.alive(child)


@posix
def test_vf_stop_terminal_build_keeps_its_log(iso):
    from vf import procid, status
    p = sleeper()
    d = procid.builds_dir()
    os.makedirs(d)
    log = os.path.join(d, f'{p.pid}.log')
    open(log, 'w').write('render short 1/9\n')
    json.dump(dict(pid=p.pid, since=time.time(), cmd='keyframes', log=log), open(os.path.join(d, f'{p.pid}.json'), 'w'))
    assert status.busy() == [f'pid {p.pid}']
    assert status.stop_main([f'pid {p.pid}', '--grace', '1']) == 0
    p.wait(5)
    jw = jobwatch()
    kept = jw._recent(2)
    assert len(kept) == 1 and jw.classify(kept[0], 12)['status'] == 'STOPPED'
    assert os.listdir(d) == [] and status.busy() == []


def test_terminal_command_refused_while_slot_held(iso, monkeypatch):
    from vf import build, procid, ui
    holder = subprocess.Popen([sys.executable, '-c', 'import sys, time; sys.path.insert(0, sys.argv[1]); '
                               'from vf import procid; assert procid.take_slot(dict(cmd="build")) is None; '
                               'print("held", flush=True); time.sleep(30)', ROOT], stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == 'held'
        with pytest.raises(ui.UsageError, match=f'pid {holder.pid}'):
            build.gpu_slot('keyframes', 'series/demo/ep01/episode.yaml', ['short'])
        from vf import status
        assert f'pid {holder.pid}' in status.busy()
        monkeypatch.setenv('VF_SLOT_PID', str(holder.pid))   # a child of the holder runs inside its slot
        build.gpu_slot('build', 'series/demo/ep01/episode.yaml', ['short'])
        assert 'fd' not in procid._HELD
    finally:
        holder.kill()
        holder.wait()
    monkeypatch.delenv('VF_SLOT_PID')
    build.gpu_slot('build', 'series/demo/ep01/episode.yaml', ['short'])   # the OS released the dead holder's lock
    assert 'fd' in procid._HELD and procid.holder()['pid'] == os.getpid()


def test_detach_refused_without_sensors(iso, monkeypatch):
    from vf import thermal
    if thermal.read():
        pytest.skip('this machine has temperature sensors')
    monkeypatch.setenv('VF_THERMAL', '1')
    r = subprocess.run([sys.executable, JW, 'run', '--name', 'x', '--', sys.executable, '-c', 'pass'],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and 'VF_THERMAL=0' in r.stderr
    assert jobwatch()._recent(1) == []


def test_restart_keeps_the_launch_env(iso, monkeypatch):
    monkeypatch.setenv('VF_WATERMARK', '0')
    monkeypatch.setenv('VF_TEMP_MAX', '75')
    jw = jobwatch()
    env = jw._snapshot({'VF_GC': '0'})
    assert env['VF_WATERMARK'] == '0' and env['VF_GC'] == '0'
    assert 'VF_TEMP_MAX' not in env and 'VF_STATE_DIR' in env   # thermal limits are read fresh on a restart


def test_gpulock_never_breaks_a_live_lock(iso, monkeypatch):
    from vf import gpulock
    monkeypatch.setattr(gpulock, 'PATH', os.path.join(str(iso), 'gpu.lock'))
    p = sleeper()
    try:
        json.dump(dict(pid=p.pid, what='other', since=time.time()), open(gpulock.PATH, 'w'))
        with pytest.raises(TimeoutError):
            with gpulock.gpu_lock('t', wait=0.3, poll=0.1):
                pass
        assert gpulock.owner()['pid'] == p.pid
        json.dump(dict(pid=p.pid, what='stale', since=time.time() - 3600), open(gpulock.PATH, 'w'))   # reused pid
        with gpulock.gpu_lock('t', wait=1, poll=0.1):
            assert gpulock.owner()['pid'] == os.getpid()
        assert gpulock.owner() is None
    finally:
        p.kill()
        p.wait()


def _record(jw, jid, pid, started=None, **kw):
    os.makedirs(jw.JOBS, exist_ok=True)
    log = os.path.join(jw.JOBS, jid + '.log')
    open(log, 'w').write('=== jobwatch start\n')
    j = dict(id=jid, name=jid, log=log, argv=['x'], cwd=ROOT, resumable=True, started=started or time.time(),
             status='running', pid=pid, pid_since=time.time(), runner_pid=None, rc=None, ended=None, restarts=0, env={})
    j.update(kw)
    jw._save(j)
    return j


def test_job_ids_match_by_whole_parts_never_by_digits(iso):
    """`vf stop 1234` (no such terminal pid) once stopped a job whose id merely contained 1234."""
    from vf import status, ui
    jw = jobwatch()
    p = sleeper()
    try:
        jid = '20261207_101234_build_demo_ep01_ab12'
        _record(jw, jid, p.pid)
        for key in ('1234', 'pid 1234', '101234'):
            assert not jw.match_id(key, jid)
            with pytest.raises(ui.UsageError, match='terminal command'):
                status._find(jw, key, need_alive=True)
            with pytest.raises(ui.UsageError):
                status.stop_main([key, '--grace', '1'])
        assert p.poll() is None   # still running
        for key in ('build_demo', 'demo_ep01', 'ep01', jid, '20261207_1012', 'ab12'):
            assert jw.match_id(key, jid), key
        for key in ('uild', 'demo_ep0', 'emo'):
            assert not jw.match_id(key, jid), key
        assert status._find(jw, 'demo_ep01', need_alive=True)['id'] == jid
    finally:
        p.kill()
        p.wait()


def test_stop_marks_stopped_before_killing(iso, monkeypatch):
    """A survivor (exit 1) must not leave the record looking KILLED: it would be restarted automatically."""
    from types import SimpleNamespace
    from vf import procid
    jw = jobwatch()
    p = sleeper()
    try:
        j = _record(jw, '20261207_090000_build_demo_ep01_cd34', p.pid)
        jw._PROCID[:] = [SimpleNamespace(alive=procid.alive, kill_tree=lambda *a, **k: False)]   # a survivor
        with pytest.raises(SystemExit) as e:
            jw.cmd_stop(SimpleNamespace(id='demo_ep01', hours=48, grace=1))
        assert e.value.code == 1
        rec = jw._load(os.path.join(jw.JOBS, j['id'] + '.json'))
        assert rec['status'] == 'stopped' and rec['resumable'] is False
        p.kill()
        p.wait()
        c = jw.classify(rec, 10 ** 9)
        assert c['status'] == 'STOPPED' and not jw._due(rec, c)
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()


def test_stop_finds_a_job_older_than_48h(iso, monkeypatch):
    from types import SimpleNamespace
    from vf import status
    jw = jobwatch()
    monkeypatch.setattr(jw, '_boot_time', lambda: 0.0)   # the record predates this container's boot
    p = sleeper()
    try:
        j = _record(jw, '20261201_080000_build_demo_ep02_ef56', p.pid, started=time.time() - 100 * 3600)
        jw.cmd_stop(SimpleNamespace(id=j['id'], hours=48, grace=1))   # the exact id, default window
        p.wait(10)
        assert jw._load(os.path.join(jw.JOBS, j['id'] + '.json'))['status'] == 'stopped'
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
    seen = []
    monkeypatch.setattr(status, '_find', lambda *a, **k: dict(id='old_job'))
    monkeypatch.setattr(subprocess, 'run', lambda args, **k: seen.append(args) or SimpleNamespace(returncode=0))
    assert status.stop_main(['old_job']) == 0
    assert '--hours' in seen[0] and float(seen[0][seen[0].index('--hours') + 1]) > 10 ** 4


def test_run_detach_until_lint_takes_no_gpu_slot(iso, monkeypatch, tmp_path):
    from types import SimpleNamespace
    from vf import runner
    ep = tmp_path / 'series' / 'demo' / 'ep01'
    ep.mkdir(parents=True)
    (ep / 'episode.yaml').write_text('shots: []\n')
    seen = []
    monkeypatch.setattr(runner.subprocess, 'run', lambda args, **k: seen.append(args) or SimpleNamespace(returncode=0))
    for until in ('lint', 'gen'):
        assert runner.run(str(ep / 'episode.yaml'), until=until, detach=True) == 0
        assert '--no-slot' in seen[-1][:seen[-1].index('--')]
    assert runner.run(str(ep / 'episode.yaml'), until='voices', detach=True) == 0
    assert '--no-slot' not in seen[-1]


def test_runner_keeps_stopped_status(iso):
    """A job stopped on purpose stays STOPPED when its runner records the exit afterwards."""
    jw = jobwatch()
    import threading
    from types import SimpleNamespace
    j = _record(jw, '20261207_070000_cut_demo_ep01_aa11', None, status='starting', slot=False,
                argv=[sys.executable, '-c', 'import time; time.sleep(1.5); raise SystemExit(3)'])
    path = os.path.join(jw.JOBS, j['id'] + '.json')
    th = threading.Thread(target=jw.cmd_runner, args=(SimpleNamespace(id=j['id']),))
    th.start()
    t = time.time() + 10
    while jw._load(path)['status'] != 'running' and time.time() < t:
        time.sleep(0.05)
    rec = jw._load(path)
    rec.update(status='stopped', resumable=False)   # what `jobwatch stop` writes first
    jw._save(rec)
    th.join(20)
    rec = jw._load(path)
    assert rec['rc'] == 3 and rec['status'] == 'stopped'
