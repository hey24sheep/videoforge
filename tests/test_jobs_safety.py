"""Round-2 review fixes: a killed runner never leaves its job running unguarded, terminal GPU commands get a thermal
guard over their children, VF_JOBS_DIR from the settings file, loosening settings capped, VF_TEMP_FORCE cleared,
stopping dead / just-launched jobs, usage errors without tracebacks, atomic adoption, gpu.lock under VF_STATE_DIR.
Linux/macOS, no GPU; every path in tmp; read() mocked."""
import importlib.util, json, os, signal, subprocess, sys, threading, time
from types import SimpleNamespace

import pytest

from vf import config, procid, thermal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JW = os.path.join(ROOT, 'tools', 'jobwatch.py')
linux = pytest.mark.skipif(not sys.platform.startswith('linux'), reason='PR_SET_PDEATHSIG + /proc')
posix = pytest.mark.skipif(os.name == 'nt' or not os.path.isdir('/proc'), reason='POSIX signals + /proc')


@pytest.fixture
def iso(tmp_path, monkeypatch):
    env = dict(VF_STATE_DIR=str(tmp_path / 'state'), VF_JOBS_DIR=str(tmp_path / 'jobs'), VF_THERMAL='0',
               VF_CONFIG_FILE=str(tmp_path / 'cfg.json'))
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    for k in ('VF_SLOT_PID', 'VF_JOB_ID', 'VF_JOB', 'VF_RUNNER_PID'):
        monkeypatch.delenv(k, raising=False)
    procid.release_slot()
    yield tmp_path
    procid.release_slot()


def jobwatch():
    spec = importlib.util.spec_from_file_location('jobwatch_s', JW)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def until(cond, secs=10.0):
    t = time.time() + secs
    while time.time() < t:
        if cond():
            return True
        time.sleep(0.05)
    return False


def gone(pid):
    return not procid._exists(pid)


def _only_job(jw):
    jobs = jw._recent(1)
    assert len(jobs) == 1
    return jobs[0]


# ---------------------------------------------------------------- 1. kill -9 of the runner
GRANDCHILD = ('import subprocess, sys, time; {imp}g = subprocess.Popen(["sleep", "120"]); '
              'print("grandchild", g.pid, flush=True); time.sleep(120)')


@linux
@pytest.mark.parametrize('vf_child', [True, False])
def test_killed_runner_never_leaves_the_job_running(iso, vf_child):
    """kill -9 of the runner: a vf child stops its whole session at once (PDEATHSIG + watcher); a plain child dies on
    PDEATHSIG and the rest of its session is stopped by the next status call. Either way: KILLED, slot free."""
    imp = f'sys.path.insert(0, {ROOT!r}); import vf; ' if vf_child else ''
    r = subprocess.run([sys.executable, JW, 'run', '--name', 'hot', '--', sys.executable, '-c',
                        GRANDCHILD.format(imp=imp)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    jw = jobwatch()
    assert until(lambda: 'grandchild' in open(_only_job(jw)['log']).read())
    j = _only_job(jw)
    gpid = int(open(j['log']).read().split('grandchild ')[1].split()[0])
    assert jw.classify(j, 12)['status'] == 'running' and jw.busy() == [j['id']]
    os.kill(j['runner_pid'], signal.SIGKILL)
    assert until(lambda: gone(j['pid']))   # PR_SET_PDEATHSIG
    if vf_child:
        assert until(lambda: gone(gpid)), 'the vf child stops its session before it ends'
    c = jw.classify(_only_job(jw), 12)     # reaps whatever is left of the session
    assert c['status'] == 'KILLED' and not c['alive'] and until(lambda: gone(gpid))
    assert jw.busy() == [] and procid.holder() is None
    assert '=== THERMAL KILL' in open(j['log']).read()


@posix
def test_vf_process_stops_its_children_when_the_slot_holder_dies(iso):
    """Portable layer: a vf process whose holder (VF_SLOT_PID) dies stops its own children and exits."""
    holder = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
    code = (f'import sys; sys.path.insert(0, {ROOT!r}); import vf, subprocess, time; '
            'g = subprocess.Popen(["sleep", "60"]); print(g.pid, flush=True); time.sleep(60)')
    p = subprocess.Popen([sys.executable, '-c', code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         env=dict(os.environ, VF_SLOT_PID=str(holder.pid)))
    try:
        g = int(p.stdout.readline())
        holder.kill()
        holder.wait()
        assert p.wait(10) == 1 and until(lambda: gone(g))
        assert 'THERMAL KILL' in p.stderr.read()
    finally:
        for x in (holder, p):
            if x.poll() is None:
                x.kill()


def test_windows_runner_takes_a_kill_on_close_job_object(iso, monkeypatch):
    """Windows (mocked): the runner enters a KILL_ON_JOB_CLOSE Job Object before it starts the job; when it cannot,
    the log says the vf processes still watch it."""
    jw = jobwatch()
    real = jw._vf_module
    calls, notes = [], []
    monkeypatch.setattr(jw, '_vf_module', lambda name: SimpleNamespace(job_guard=lambda: calls.append(name) or True))
    assert jw._contain(notes.append, nt=True) == {} and calls == ['proc'] and notes == []
    monkeypatch.setattr(jw, '_vf_module', lambda name: SimpleNamespace(job_guard=lambda: False))
    jw._contain(notes.append, nt=True)
    assert 'no Windows Job Object' in notes[0]
    monkeypatch.setattr(jw, '_vf_module', real)
    kw = jw._contain(notes.append, nt=False)
    assert kw['start_new_session'] and callable(kw['preexec_fn'])


def test_watch_parent_ignores_itself(monkeypatch):
    monkeypatch.setattr(procid, '_WATCH', {})
    monkeypatch.setenv('VF_SLOT_PID', str(os.getpid()))
    monkeypatch.delenv('VF_RUNNER_PID', raising=False)
    assert procid.watch_parent() is None


# ---------------------------------------------------------------- 2. terminal GPU commands: guard over children
@pytest.fixture
def tenv(monkeypatch):
    for k in ('VF_TEMP_MAX', 'VF_TEMP_SOFT', 'VF_TEMP_RESUME', 'VF_TEMP_CRIT'):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv('VF_THERMAL', '1')
    monkeypatch.setenv('VF_TEMP_FORCE', '1')   # only for RECOVER 0 (looser); the rest is tighter than the defaults
    for k, v in dict(VF_TEMP_HOLD='0', VF_TEMP_CRIT_HOLD='0', VF_TEMP_FAST_POLL='0.5', VF_TEMP_BLIND='1',
                     VF_TEMP_POLL='2', VF_TEMP_RECOVER='0').items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(thermal, '_worker_pids', lambda: [])


class Temps:
    def __init__(self, **c):
        self.c = dict(c)

    def __call__(self):
        return {k: (v, 'test') for k, v in self.c.items()}


@posix
def test_terminal_guard_pauses_and_kills_children_then_exits(tenv, monkeypatch):
    temps = Temps(gpu=50.0)
    monkeypatch.setattr(thermal, 'read', temps)
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
    log, exits = [], []
    g = thermal.guard_children('vf build', log.append, exit=exits.append)
    try:
        temps.c['gpu'] = 82.0
        assert until(lambda: g.paused is not None), log
        assert os.getpid() not in g.paused[1] and child.pid in g.paused[1]   # never this process itself
        temps.c['gpu'] = 95.0   # past VF_TEMP_CRIT
        assert until(lambda: exits == [1]), log
        assert child.wait(10) != 0
        assert any('=== THERMAL KILL: vf build stops' in s for s in log)
    finally:
        g.close()
        if child.poll() is None:
            os.kill(child.pid, signal.SIGCONT)
            child.kill()


@posix
@pytest.mark.filterwarnings('ignore::pytest.PytestUnhandledThreadExceptionWarning')   # the crash is the point
def test_terminal_guard_that_dies_stops_children(tenv, monkeypatch):
    monkeypatch.setattr(thermal, 'read', Temps(gpu=50.0))
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
    log, exits = [], []
    g = thermal.guard_children('vf keyframes', log.append, exit=exits.append)

    def boom(st):
        raise SystemExit('thread crash outside the error handler')
    g._tick = boom   # the loop's own handler catches Exception, not this: the thread ends
    try:
        assert until(lambda: exits == [1]), log
        assert child.wait(10) != 0 and any('stopped working' in s for s in log)
        g.th.join(5)   # its crash is reported inside this test (filtered above), not in a later one
    finally:
        g.close()
        if child.poll() is None:
            child.kill()


def test_terminal_guard_refuses_without_sensors(tenv, monkeypatch):
    from vf import ui
    monkeypatch.setattr(thermal, 'read', lambda: {})
    with pytest.raises(ui.UsageError, match='VF_THERMAL=0'):
        thermal.guard_children('vf build')
    monkeypatch.setenv('VF_THERMAL', '0')
    assert thermal.guard_children('vf build') is None


def test_gpu_slot_starts_the_guard_only_when_it_takes_the_slot(iso, monkeypatch):
    from vf import build, ui
    seen = []
    monkeypatch.setattr(thermal, 'guard_children', lambda what: seen.append(what) or 'G')
    monkeypatch.setattr(build, '_GUARD', {})
    build.gpu_slot('build', 'series/demo/ep01/episode.yaml', ['short'])
    assert seen == ['vf build'] and build._GUARD['g'] == 'G'
    build.gpu_slot('build', 'series/demo/ep01/episode.yaml', ['short'])   # held already: no second guard
    assert seen == ['vf build']
    procid.release_slot()
    monkeypatch.setattr(build, '_GUARD', {})

    def refuse(what):
        raise ui.UsageError('no sensor')
    monkeypatch.setattr(thermal, 'guard_children', refuse)
    with pytest.raises(ui.UsageError):
        build.gpu_slot('cut', 'series/demo/ep01/episode.yaml', ['short'])
    assert 'fd' not in procid._HELD and procid.holder() is None   # refused: the slot is given back
    monkeypatch.setenv('VF_JOB', '1')   # a jobwatch job's own command: its runner guards it
    build.gpu_slot('build', 'series/demo/ep01/episode.yaml', ['short'])
    assert 'fd' in procid._HELD and 'g' not in build._GUARD


def test_check_and_judge_take_the_slot(iso, monkeypatch, tmp_path):
    from vf import build, judge
    ep = tmp_path / 'series' / 'demo' / 'ep01'
    ep.mkdir(parents=True)
    (ep / 'episode.yaml').write_text('shots:\n- {id: a, dur: 2, gen: {prompt: x, lipsync: true}}\n')   # SyncNet: GPU

    class Took(Exception):
        pass

    def take(cmd, *a, **k):
        raise Took(cmd)
    monkeypatch.setattr(build, 'gpu_slot', take)
    with pytest.raises(Took, match='check'):
        build.main(['check', str(ep / 'episode.yaml')])
    with pytest.raises(Took, match='judge'):
        judge.main(['clip', str(tmp_path / 'x.mp4')])


# ---------------------------------------------------------------- 3. VF_JOBS_DIR from the settings file
def test_jobs_dir_from_the_settings_file(iso, monkeypatch, tmp_path):
    want = tmp_path / 'cfg_jobs'
    (tmp_path / 'cfg.json').write_text(json.dumps({'VF_JOBS_DIR': str(want)}))
    env = {k: v for k, v in os.environ.items() if k != 'VF_JOBS_DIR'}
    r = subprocess.run([sys.executable, JW, 'run', '--name', 'cfg', '--', sys.executable, '-c', 'print("ran")'],
                       capture_output=True, text=True, timeout=60, env=env, cwd=str(tmp_path))
    assert r.returncode == 0, r.stderr
    logs = lambda: [want / f for f in os.listdir(want) if f.endswith('.log') and not f.endswith('runner.log')]
    assert until(lambda: any('jobwatch end' in open(f).read() for f in logs()))
    assert 'ran' in open(logs()[0]).read()
    monkeypatch.delenv('VF_JOBS_DIR')
    jw = jobwatch()
    assert jw.JOBS == str(want) and jw.classify(jw._recent(1)[0], 12)['status'] == 'ok'


def test_runner_without_its_record_fails_loudly(iso, monkeypatch):
    jw = jobwatch()
    with pytest.raises(SystemExit) as e:
        jw.cmd_runner(SimpleNamespace(id='nosuch'))
    assert e.value.code == 1
    real = jw._spawn
    monkeypatch.setattr(jw, '_spawn', lambda argv, log=None: real(argv[:-1] + ['nosuch'], log))   # another record
    job = dict(id='20261207_120000_x', name='x', argv=['true'], cwd=ROOT, log=None, env={}, resumable=False, slot=False,
               started=time.time(), status='starting', runner_pid=None, pid=None, rc=None, ended=None, restarts=0)
    with pytest.raises(SystemExit) as e:
        jw._launch(job, fresh=True)
    assert e.value.code == 1
    rec = jw._load(os.path.join(jw.jobs_dir(), job['id'] + '.json'))
    assert rec['status'] == 'failed' and 'no readable job record' in open(jw._runner_err(job['id'])).read()


# ---------------------------------------------------------------- 4 + 5. settings that loosen the guard
@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setenv('VF_CONFIG_FILE', str(tmp_path / 'vf.config.json'))
    for k in ('VF_TEMP_FORCE', 'VF_TEMP_CPU_OFFSET', 'VF_CPU_CORES', 'VF_JOB_PRIORITY', 'VF_TEMP_RECOVER',
              'VF_TEMP_CRIT', 'VF_TEMP_HOLD'):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(config, '_FROM_ENV', set())
    monkeypatch.setattr(config, '_APPLIED', [False])


@pytest.mark.parametrize('env,key,want', [
    ({'VF_TEMP_CPU_OFFSET': '0'}, 'cpu_offset', 8.0), ({'VF_TEMP_CPU_OFFSET': '12'}, 'cpu_offset', 12.0),
    ({'VF_TEMP_CPU_OFFSET': '0', 'VF_TEMP_FORCE': '1'}, 'cpu_offset', 0.0),
    ({'VF_JOB_PRIORITY': 'normal'}, 'priority', 'below_normal'), ({'VF_JOB_PRIORITY': 'idle'}, 'priority', 'idle'),
    ({'VF_JOB_PRIORITY': 'realtime', 'VF_TEMP_FORCE': '1'}, 'priority', 'below_normal'),
    ({'VF_JOB_PRIORITY': 'normal', 'VF_TEMP_FORCE': '1'}, 'priority', 'normal'),
    ({'VF_TEMP_RECOVER': '0'}, 'recover', 60.0), ({'VF_TEMP_RECOVER': '300'}, 'recover', 300.0),
    ({'VF_TEMP_RECOVER': '5', 'VF_TEMP_FORCE': '1'}, 'recover', 5.0)])
def test_limits_cap_offset_priority_recover(cfg, monkeypatch, env, key, want):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert thermal.limits()[key] == want


def test_limits_cap_cores(cfg, monkeypatch):
    monkeypatch.setattr(os, 'cpu_count', lambda: 16)
    assert thermal.limits()['cores'] == 4
    monkeypatch.setenv('VF_CPU_CORES', '12')
    assert thermal.limits()['cores'] == 4          # more than the default quarter: capped
    monkeypatch.setenv('VF_CPU_CORES', '2')
    assert thermal.limits()['cores'] == 2          # fewer: allowed
    monkeypatch.setenv('VF_CPU_CORES', '12')
    monkeypatch.setenv('VF_TEMP_FORCE', '1')
    assert thermal.limits()['cores'] == 12


def test_recover_needs_force(cfg):
    assert config._looser('VF_TEMP_RECOVER', '10') and not config._looser('VF_TEMP_RECOVER', '120')
    assert config.validate('VF_TEMP_RECOVER', '10') is not None and config.validate('VF_TEMP_RECOVER', '120') is None


def test_force_flag_cleared_when_nothing_loose_is_left(cfg):
    assert config.main(['set', 'VF_TEMP_CRIT', '90', '--force']) == 0
    assert config.main(['set', 'VF_TEMP_HOLD', '20', '--force']) == 0
    assert config.main(['unset', 'VF_TEMP_CRIT']) == 0
    assert json.load(open(config.path())) == {'VF_TEMP_HOLD': '20', 'VF_TEMP_FORCE': '1'}   # HOLD 20 still loose
    assert config.main(['set', 'VF_TEMP_HOLD', '5']) == 0   # back to a safe value
    assert json.load(open(config.path())) == {'VF_TEMP_HOLD': '5'}
    assert config.main(['set', 'VF_TEMP_CRIT', '90', '--force']) == 0
    assert config.main(['unset', 'VF_TEMP_CRIT']) == 0
    assert 'VF_TEMP_FORCE' not in json.load(open(config.path()))


# ---------------------------------------------------------------- 6. stopping dead or just-launched jobs
def _record(jw, jid, **kw):
    os.makedirs(jw.jobs_dir(), exist_ok=True)
    log = os.path.join(jw.jobs_dir(), jid + '.log')
    open(log, 'w').write('=== jobwatch start\n')
    j = dict(id=jid, name=jid, log=log, argv=[sys.executable, '-c', 'raise SystemExit(5)'], cwd=ROOT, resumable=True,
             started=time.time(), status='running', pid=None, pid_since=None, runner_pid=None, rc=None, ended=None,
             restarts=0, env={}, slot=False)
    j.update(kw)
    jw._save(j)
    return j


def test_stop_cancels_a_killed_job(iso, capsys):
    jw = jobwatch()
    j = _record(jw, '20261207_080000_build_demo_ep01_aa01')
    assert jw.classify(j, 12)['status'] == 'KILLED'
    jw.cmd_stop(SimpleNamespace(id='demo_ep01', hours=48, grace=1))
    assert 'marked stopped' in capsys.readouterr().out
    rec = jw._load(os.path.join(jw.jobs_dir(), j['id'] + '.json'))
    assert rec['status'] == 'stopped' and rec['resumable'] is False
    assert jw.classify(rec, 12)['status'] == 'STOPPED'
    with pytest.raises(SystemExit) as e:
        jw.cmd_check(SimpleNamespace(hours=48, stall_min=12))
    assert e.value.code == 0 and 'RESTART NEEDED' not in capsys.readouterr().out
    j2 = _record(jw, '20261207_080000_voices_demo_ep03_aa03')   # `vf stop` finds a job that is not running
    r = subprocess.run([sys.executable, '-m', 'vf', 'stop', 'demo_ep03'], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0 and 'marked stopped' in r.stdout, r.stderr
    assert jw._load(os.path.join(jw.jobs_dir(), j2['id'] + '.json'))['status'] == 'stopped'


def test_stop_right_after_launch_keeps_the_job_from_starting(iso):
    jw = jobwatch()
    j = _record(jw, '20261207_080001_build_demo_ep02_aa02', status='starting')
    t = time.time()
    jw.cmd_stop(SimpleNamespace(id=j['id'], hours=48, grace=1))
    assert time.time() - t < 10
    assert jw._load(os.path.join(jw.jobs_dir(), j['id'] + '.json'))['status'] == 'stopped'
    jw.cmd_runner(SimpleNamespace(id=j['id']))   # the runner arrives late: it does nothing
    rec = jw._load(os.path.join(jw.jobs_dir(), j['id'] + '.json'))
    assert rec['status'] == 'stopped' and rec['pid'] is None


# ---------------------------------------------------------------- LOW items
@pytest.mark.parametrize('args', [['watch', '--id', 'nosuch'], ['run', '--name', 'x', '--env', 'BAD', '--', 'true'],
                                  ['stop'], ['nosuch']])
def test_jobwatch_usage_errors_are_one_fail_line(iso, args):
    r = subprocess.run([sys.executable, JW] + args, capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and r.stderr.startswith('FAIL') and 'Traceback' not in r.stderr, r.stderr


@posix
def test_two_status_calls_adopt_a_dead_terminal_record_once(iso):
    from vf import status
    p = subprocess.Popen([sys.executable, '-c', 'pass'])
    p.wait()
    d = procid.builds_dir()
    os.makedirs(d)
    log = os.path.join(d, f'{p.pid}.log')
    open(log, 'w').write('render short 1/9\n')
    json.dump(dict(pid=p.pid, since=time.time() - 5, cmd='build', log=log), open(os.path.join(d, f'{p.pid}.json'), 'w'))
    go = threading.Barrier(6)

    def look():
        go.wait()
        status._shell_builds()
    ths = [threading.Thread(target=look) for _ in range(6)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    assert len(jobwatch()._recent(2)) == 1 and os.listdir(d) == []


def test_gpulock_lives_in_the_state_dir(iso):
    from vf import gpulock
    assert gpulock._path() == os.path.join(procid.state_dir(), 'gpu.lock')
    with gpulock.gpu_lock('t', wait=1):
        assert os.path.exists(os.path.join(str(iso), 'state', 'gpu.lock'))


def test_replace_retries_while_the_file_is_held(monkeypatch, tmp_path):
    calls = []
    real = os.replace

    def flaky(a, b):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError('in use')
        return real(a, b)
    monkeypatch.setattr(os, 'replace', flaky)
    (tmp_path / 'a').write_text('x')
    procid.replace(str(tmp_path / 'a'), str(tmp_path / 'b'), wait=0.01)
    assert (tmp_path / 'b').read_text() == 'x' and len(calls) == 3
