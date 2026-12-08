"""Thermal guard on POSIX (SIGSTOP / SIGCONT) with a mocked read(): pause at the limit, resume when cool, fail closed on
a lost sensor and on an error inside the guard, a bad fast-poll value, and the runner stopping a job whose guard died.
No GPU, no real sensors; owner rule: CPU, GPU and RAM never past 80 C."""
import importlib.util, os, subprocess, sys, threading, time

import pytest

from vf import thermal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
posix = pytest.mark.skipif(os.name == 'nt' or not os.path.isdir('/proc'), reason='POSIX signals + /proc')


@pytest.fixture
def env(monkeypatch):
    for k in ('VF_TEMP_MAX', 'VF_TEMP_SOFT', 'VF_TEMP_RESUME', 'VF_TEMP_CRIT', 'VF_TEMP_FORCE', 'VF_TEMP_POLL',
              'VF_TEMP_BLIND', 'VF_TEMP_RECOVER', 'VF_TEMP_ZONE'):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv('VF_THERMAL', '1')
    monkeypatch.setenv('VF_TEMP_HOLD', '0')        # tighter than the default: allowed without --force
    monkeypatch.setenv('VF_TEMP_CRIT_HOLD', '0')
    monkeypatch.setenv('VF_TEMP_FAST_POLL', '0.5')
    monkeypatch.setenv('VF_TEMP_BLIND', '1')
    monkeypatch.setenv('VF_TEMP_RECOVER', '0')     # shorter than the default (looser): needs the force flag
    monkeypatch.setenv('VF_TEMP_FORCE', '1')         # every other value here is tighter than its default
    monkeypatch.setenv('VF_TEMP_POLL', '2')          # the floor; faster than the 10 s default
    monkeypatch.setattr(thermal, '_worker_pids', lambda: [])   # never the real shared worker


class Temps:
    """A settable read(): {sensor: (C, source)}."""
    def __init__(self, **c):
        self.c = dict(c)

    def __call__(self):
        return {k: (v, 'test') for k, v in self.c.items()}


def state(pid):
    st = open(f'/proc/{pid}/stat').read()
    return st[st.rindex(')') + 2]


def until(cond, secs=8.0):
    t = time.time() + secs
    while time.time() < t:
        if cond():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def job():
    p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
    yield p
    try:
        os.kill(p.pid, 18)   # SIGCONT, so kill works on every kernel
    except OSError:
        pass
    p.kill()
    p.wait()


@posix
def test_guard_pauses_and_resumes_on_posix(env, monkeypatch, job):
    temps = Temps(cpu=50.0, gpu=50.0)
    monkeypatch.setattr(thermal, 'read', temps)
    log = []
    g = thermal.Guard(job.pid, log.append).start()
    try:
        assert g.started and g.alive() and g.expect == {'cpu', 'gpu'}
        temps.c['gpu'] = 82.0
        assert until(lambda: g.paused is not None and state(job.pid) == 'T'), log
        assert any('=== THERMAL pause' in s for s in log)
        temps.c['gpu'] = 60.0
        assert until(lambda: g.paused is None and state(job.pid) != 'T'), log
        assert any('=== THERMAL resume' in s for s in log)
    finally:
        g.close()


@posix
def test_lost_sensor_pauses_and_never_resumes_while_missing(env, monkeypatch, job):
    """The CPU reader goes away while the GPU still reads: fail closed like no sensor at all."""
    temps = Temps(cpu=50.0, gpu=50.0)
    monkeypatch.setattr(thermal, 'read', temps)
    log = []
    g = thermal.Guard(job.pid, log.append).start()
    try:
        del temps.c['cpu']
        assert until(lambda: g.paused is not None and state(job.pid) == 'T'), log
        assert 'cpu unreadable' in g.paused[2]
        time.sleep(2.5)   # a poll with the GPU cool: still paused, the CPU is still missing
        assert g.paused is not None and state(job.pid) == 'T'
        temps.c['cpu'] = 50.0
        assert until(lambda: g.paused is None and state(job.pid) != 'T'), log
    finally:
        g.close()


@posix
def test_guard_error_pauses_the_job(env, monkeypatch, job):
    monkeypatch.setattr(thermal, 'read', Temps(cpu=50.0))

    def boom(t):
        raise RuntimeError('sensor parser broke')
    log = []
    g = thermal.Guard(job.pid, log.append)
    monkeypatch.setattr(thermal, 'hottest', boom)
    g.start()
    try:
        assert until(lambda: g.paused is not None and state(job.pid) == 'T'), log
        assert 'sensor parser broke' in g.paused[2] and 'fail closed' in g.paused[2]
        assert g.alive()   # the thread keeps running (and keeps the job paused)
    finally:
        g.close()
    assert until(lambda: state(job.pid) != 'T')


def test_bad_fast_poll_never_kills_the_guard(env, monkeypatch):
    monkeypatch.setenv('VF_TEMP_FAST_POLL', 'abc')
    assert thermal.limits()['fast_poll'] == 2.0
    monkeypatch.setenv('VF_TEMP_FAST_POLL', '0')
    assert thermal.limits()['fast_poll'] == 0.5


def test_guard_waits_warm_with_a_bad_fast_poll(env, monkeypatch):
    """The fast poll used to be float(env) inside the loop: a bad value killed the thread silently."""
    monkeypatch.setenv('VF_TEMP_FAST_POLL', 'abc')
    monkeypatch.setattr(thermal, 'read', Temps(cpu=70.0))
    monkeypatch.setattr(thermal, 'cap_tree', lambda *a, **k: [])
    g = thermal.Guard(999999999, lambda s: None, sensors={'cpu'})
    assert g._tick(dict(last_note=0.0, throttle_s=0.0, since={})) is not None


def test_runner_stops_a_job_whose_guard_died():
    spec = importlib.util.spec_from_file_location('jw_th', os.path.join(ROOT, 'tools', 'jobwatch.py'))
    jw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(jw)
    p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])

    class Dead:
        killed = None
        th = threading.Thread(target=lambda: None)

        def alive(self):
            return False
    notes, killed = [], []

    class Th:
        @staticmethod
        def kill_tree(pid, worker=False):
            killed.append(pid)
    t = time.time()
    rc = jw._wait_guarded(p, Dead(), Th, notes.append, every=0.2)
    assert rc != 0 and time.time() - t < 10 and killed == [p.pid]
    assert any('=== THERMAL KILL' in n and 'fail closed' in n for n in notes)


def _zone(root, n, kind, milli):
    d = root / f'thermal_zone{n}'
    d.mkdir(parents=True)
    (d / 'type').write_text(kind + '\n')
    (d / 'temp').write_text(f'{milli}\n')


def _no_psutil_sensors(monkeypatch):
    import types
    monkeypatch.setitem(sys.modules, 'psutil', types.SimpleNamespace())   # no sensors_temperatures (macOS psutil)


@pytest.mark.skipif(os.name == 'nt', reason='the POSIX reader')
def test_posix_cpu_from_sysfs_thermal_zones(tmp_path, monkeypatch, env):
    _no_psutil_sensors(monkeypatch)
    monkeypatch.setattr(thermal, '_gpu', lambda: {})
    monkeypatch.setattr(thermal, '_lhm', lambda: {})
    monkeypatch.setattr(thermal, 'SYSFS_THERMAL', str(tmp_path))
    assert thermal.read() == {}   # nothing reads: empty, so the guard fails closed (unchanged)
    _zone(tmp_path, 0, 'iwlwifi_1', 95000)       # not the CPU: ignored
    _zone(tmp_path, 1, 'x86_pkg_temp', 61500)
    _zone(tmp_path, 2, 'INT3400 Thermal', 40000)
    t = thermal.read()
    assert t['cpu'][0] == 61.5 and 'x86_pkg_temp' in t['cpu'][1]
    assert not thermal.hot(t) and thermal.limits()['max'] == 80.0


@pytest.mark.skipif(os.name == 'nt', reason='the POSIX reader')
def test_posix_acpi_zone_gets_the_margin(tmp_path, monkeypatch):
    _no_psutil_sensors(monkeypatch)
    monkeypatch.setattr(thermal, 'SYSFS_THERMAL', str(tmp_path))
    _zone(tmp_path, 0, 'acpitz', 50000)
    assert thermal._posix_cpu(8)['cpu'][0] == 58.0


@pytest.mark.skipif(os.name == 'nt', reason='the POSIX reader')
def test_posix_cpu_prefers_psutil_core_sensors(tmp_path, monkeypatch):
    import types
    S = lambda label, cur: types.SimpleNamespace(label=label, current=cur, high=None, critical=None)  # noqa: E731
    fake = types.SimpleNamespace(sensors_temperatures=lambda: {
        'nvme': [S('Composite', 99.0)], 'k10temp': [S('Tctl', 73.0), S('Tccd1', 70.0)], 'acpitz': [S('', 40.0)]})
    monkeypatch.setitem(sys.modules, 'psutil', fake)
    monkeypatch.setattr(thermal, 'SYSFS_THERMAL', str(tmp_path / 'none'))
    c = thermal._posix_cpu(8)['cpu']
    assert c[0] == 73.0 and 'k10temp' in c[1] and 'psutil' in c[1]
    fake.sensors_temperatures = lambda: {}
    _zone(tmp_path / 'none', 0, 'cpu-thermal', 55000)   # psutil has nothing: the kernel zones
    assert thermal._posix_cpu(8)['cpu'][0] == 55.0


@posix
def test_a_job_paused_for_a_lost_sensor_is_still_killed_at_crit(env, monkeypatch, job):
    """Paused because the CPU reader went away, the GPU then reaches 99 C: the emergency kill still fires."""
    temps = Temps(cpu=50.0, gpu=50.0)
    monkeypatch.setattr(thermal, 'read', temps)
    log = []
    g = thermal.Guard(job.pid, log.append).start()
    try:
        del temps.c['cpu']
        assert until(lambda: g.paused is not None), log
        temps.c['gpu'] = 99.0
        assert until(lambda: g.killed is not None), log
        assert any('THERMAL KILL' in s for s in log)
    finally:
        g.close()
