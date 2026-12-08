"""Long-job runner + restart checker for videoforge (stdlib only, Windows).

Why (2026-11-06): builds were started from the Claude Code session's shell. When that session's process
exited at 18:34:51, Windows killed the whole process tree: ffmpeg died first, the K6 clip writer hit
`OSError: [Errno 22] Invalid argument` on the dead pipe, and the build crashed with nothing left to restart it.
2.7 h passed before anyone noticed.

  run     start a command fully detached (own process group, breaks away from the caller's job object), log to a file,
          record pid/exit code in jobs/<id>.json. The job survives the session, the terminal and the app closing.
          Its runner holds the GPU job slot (vf/procid.py) for life: a second launch, or a terminal vf build, is
          refused (exit 2) while it runs. --no-slot: a CPU job that may run beside it.
  check   report every recent job: running / STALLED / ok / FAILED (with the known cause of its last attempt and the
          fix) / KILLED (died without an exit code: session end, reboot, user). Prints the exact resume command. Exit 1
          when something needs action. Run by the SessionStart hook (startup, resume, compact) in ~/.claude/settings.json.
  restart re-launch KILLED or transient-FAILED resumable jobs (builds are cache-backed, so a rerun only redoes the
          missing work), only when the GPU is clear and no other job is running; at most MAX_RESTARTS times per job,
          and never again for the cause that ended the last restart (--force overrides both).
  stop    stop a job: Ctrl+C first, the whole tree by force after --grace s; exit 1 when a process survived.

  python tools/jobwatch.py run --name ep02_build --resumable -- python -m vf build series/.../episode.yaml --formats short
  python tools/jobwatch.py check [--hours 48] [--stall-min 12]
  python tools/jobwatch.py restart [--id ID]
  python tools/jobwatch.py watch --id ID   (run in the background after every launch: exits with one EVENT line on an
          error, abort, FLAG, QC warning, stage milestone, deadlock, stall (log quiet + GPU idle 5 min), end, or the
          30-min heartbeat; the session handles it, tells the user, and starts the next watch)
"""
import argparse
import ctypes
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _repo_path(v, default):
    """Relative VF_JOBS_DIR = relative to the repo folder, not the cwd (as vf/procid.py repo_path)."""
    v = os.path.expanduser(v or default)
    if os.sep == '/' and '\\' in v and not os.path.isabs(v):
        v = v.replace('\\', '/')
    return os.path.normpath(os.path.join(ROOT, v))


_CFG = []


def jobs_dir():
    """Job records and logs: VF_JOBS_DIR (tests, other checkouts), read AFTER vf.config.json is applied. It used to be
    computed at import, before the settings file: a VF_JOBS_DIR set there made the launcher write repo/jobs while the
    runner read the configured folder, so the job never ran and stayed 'starting', invisible (2026-12-07 review)."""
    if not _CFG:
        _CFG.append(True)
        try:   # a real environment variable still wins (config.apply only fills what is unset)
            _vf_module('config').apply()
        except Exception:
            pass
    return _repo_path(os.environ.get('VF_JOBS_DIR'), 'jobs')


def __getattr__(name):   # jobwatch.JOBS (vf/status.py, the GUI, tests): the folder as configured now
    if name == 'JOBS':
        return jobs_dir()
    raise AttributeError(name)


MAX_RESTARTS = 3   # automatic restarts of one job; past it (or the same cause twice) a person looks at the log
DETACHED_PROCESS = 0x00000008
CREATE_NEW_PROCESS_GROUP = 0x00000200
CREATE_BREAKAWAY_FROM_JOB = 0x01000000
CREATE_NO_WINDOW = 0x08000000

# (regex on the log tail, label, transient (safe to just rerun), fix hint)
CAUSES = [
    (r'OSError: \[Errno 22\] Invalid argument[\s\S]{0,400}|stdin\.write[\s\S]{0,200}Errno 22|BrokenPipeError',
     'encoder pipe died (ffmpeg was killed or crashed mid-clip)', True,
     'rerun: finished clips are cached. If no session ended at that time, read the ffmpeg log next to the clip.'),
    (r'did not fit in the VRAM cap|does not fit in the [0-9.]+ GB sampling',
     'clip too big for the 8 GB card (576x1024 holds ~93 frames)', False,
     'lower gen.speed so dur*speed <= 3.35 s, or a smaller k6_size, then rerun'),
    (r'EncodeRefused[^\n]*RAM free',
     'not enough free RAM for the text encoder (an idle gen worker holds ~8 GB)', True,
     'stop the gen worker (python -c "from vf.gen.bridge import stop_gen; stop_gen()") and rerun'),
    (r'EncodeRefused', 'new prompts need the text encoder', False, 'rerun with --allow-encode'),
    (r'OutOfMemoryError|CUDA out of memory', 'GPU out of memory (another process on the card?)', True,
     'check nvidia-smi for other GPU users, then rerun'),
    (r'\[talk\] ABORT', 'talk_video RAM guard aborted the InfiniteTalk run', True,
     'check what else holds RAM (gen worker, other python), then rerun'),
    (r'=== THERMAL KILL', 'thermal emergency stop (too hot, or no working thermal guard)', True,
     'let the machine cool (vf thermal), improve airflow, then rerun: finished work is cached'),
    (r'TimeoutExpired', 'a child process timed out', False, 'read the log: a model run hung; check GPU temp/driver'),
    (r'K6 encode pass failed|k6 encode pass failed', 'K6 prompt-encode pass failed', False, 'read the log above it'),
]


def _die(msg, code=2):
    """One FAIL line (the vf CLI contract: 2 = usage problem or busy, 1 = a gate failed) and exit."""
    print(f'FAIL {msg}', file=sys.stderr, flush=True)
    sys.exit(code)


_PROCID = []


def _p():
    """vf/procid.py (pid identity, tree stop, the GPU job slot), loaded by path once."""
    if not _PROCID:
        _PROCID.append(_vf_module('procid'))
    return _PROCID[0]


def _alive(pid, since=None):
    """pid runs and is the process the record meant (born by `since`): pids are reused."""
    return bool(pid) and _p().alive(pid, since)


def _load(path):
    try:
        return json.load(open(path, encoding='utf-8'))
    except Exception:
        return None


def _save(job):
    os.makedirs(jobs_dir(), exist_ok=True)
    tmp = os.path.join(jobs_dir(), f"{job['id']}.json.{os.getpid()}.tmp")   # runner and launcher may save at once
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(job, f, indent=1)
    dst = os.path.join(jobs_dir(), job['id'] + '.json')
    for i in range(20):   # Windows: PermissionError while another process (the GUI polling) has the record open
        try:
            os.replace(tmp, dst)
            return
        except PermissionError:
            if i == 19:
                raise
            time.sleep(0.05)


def _create(job):
    """Write a new job record under a unique id (O_EXCL: two launches in the same second never share one)."""
    import secrets
    os.makedirs(jobs_dir(), exist_ok=True)
    base = job['id']
    while True:
        job['id'] = f'{base}_{secrets.token_hex(2)}'
        try:
            fd = os.open(os.path.join(jobs_dir(), job['id'] + '.json'), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(job, f, indent=1)
        return job


def _tail(path, n=40000):
    try:
        with open(path, 'rb') as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - n))
            return f.read().decode('utf-8', 'replace').replace('\r', '\n')
    except OSError:
        return ''


def _spawn(argv, log=None):
    # hidden console (CREATE_NO_WINDOW), not DETACHED_PROCESS: console children of a console-less process (venv
    # launchers, ffmpeg) each opened an empty window on the desktop. Breakaway + own group still survive the session.
    flags = CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
    out = open(log, 'ab') if log else subprocess.DEVNULL
    kw = dict(stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, close_fds=True, cwd=ROOT)
    if os.name != 'nt':  # Linux/macOS (cloud, tests): own session survives the caller
        return subprocess.Popen(argv, start_new_session=True, **kw)
    try:  # leave the caller's job object so its teardown cannot kill us
        return subprocess.Popen(argv, creationflags=flags | CREATE_BREAKAWAY_FROM_JOB, **kw)
    except OSError:  # the caller's job forbids breakaway: still detached from the console/process group
        return subprocess.Popen(argv, creationflags=flags, **kw)


# per-process names a restart must not freeze; thermal limits always come from the current settings
_NO_SNAPSHOT = {'VF_JOB', 'VF_JOB_ID', 'VF_SLOT_PID', 'VF_RUNNER_PID', 'VF_CWD'}


def _snapshot(extra):
    """The launch environment kept in the job record: every VF_* (a restart keeps --no-watermark, --allow-encode ...)
    except the thermal group (safety limits are read fresh), then the --env values."""
    try:
        cfg = _vf_module('config')
        thermal = {n for n, d, g, h in cfg.SETTINGS if g == 'thermal'}
        # values vf.config.json (or the AI-root default) put in the environment are not frozen: a restart reads
        # the current settings, so a `vf config set` between a KILLED job and `vf restart` takes effect
        from_file = dict(cfg.load_file())
        if os.environ.get('VF_AI_ROOT') == cfg.DEFAULT_AI_ROOT:
            from_file.setdefault('VF_AI_ROOT', cfg.DEFAULT_AI_ROOT)
    except Exception:
        thermal, from_file = set(), {}
    env = {k: v for k, v in os.environ.items() if k.startswith('VF_') and k not in _NO_SNAPSHOT | thermal
           and not (k in from_file and from_file[k] == v)}
    env.update(extra)
    return env


def _sensors_or_die():
    """A guarded job on a machine where no temperature sensor reads would wait (fail closed) for ever holding the slot."""
    try:   # vf.config.json may turn the guard off (a real environment variable still wins)
        _vf_module('config').apply()
    except Exception:
        pass
    if os.environ.get('VF_THERMAL', '1') == '0':
        return
    try:
        ok = bool(_vf_module('thermal').read())
    except Exception:
        ok = False
    if not ok:
        _die('no temperature sensor reads on this machine, so a guarded job would wait for ever (fail closed). '
             'Check: vf thermal. On a machine without sensors run it with VF_THERMAL=0 '
             '(or vf config set VF_THERMAL 0 --force)')


def busy(exclude=None, hours=48):
    """Ids of live GPU jobs: the slot holder (vf/procid.py), plus jobwatch jobs and terminal builds whose records say
    they still run (jobs started by an older vf hold no slot). `exclude`: a job id to leave out (our own)."""
    P = _p()
    ids = []
    o = P.holder()
    if o is not None and o.get('pid') != os.getpid():
        ids.append(o.get('job') or (f"pid {o['pid']}" if o.get('pid') else 'a job that is starting'))
    for j in _recent(hours):
        c = classify(j, 10 ** 9) if j['id'] != exclude and j.get('slot', True) else None
        if c and (c['alive'] or c['orphan']):
            ids.append(j['id'])
    d = P.builds_dir()
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        b = _load(os.path.join(d, f)) if f.endswith(('.json', '.term')) else None
        if isinstance(b, dict) and not b.get('job') and b.get('pid') != os.getpid() and \
                _alive(b.get('pid'), b.get('since')):
            ids.append(f"pid {b['pid']}")
    return list(dict.fromkeys(ids))


def _launch(job, fresh):
    """Start the job's runner. A GPU job (slot on) goes through the launch gate: refused while the slot or any live job
    holds the GPU; else the record is written, the runner started, and the gate kept until the runner holds the slot,
    so a second launch can never slip in between (2026-12-07: two --detach launches in one second both started)."""
    P = _p()
    slot = job.get('slot', True)
    _sensors_or_die()
    gate = P.gate() if slot else None
    if slot and gate is None:
        _die('another job is starting: one GPU job at a time (vf status)')
    try:
        if slot:
            b = busy(exclude=job.get('id'))
            if b:
                _die(f"another job is running ({', '.join(b)}): one GPU job at a time. vf wait waits for it; "
                     'vf stop <id> stops it')
        if fresh:
            _create(job)
            job['log'] = job['log'] or os.path.join(jobs_dir(), job['id'] + '.log')
        _save(job)
        p = _spawn([sys.executable, os.path.abspath(__file__), '_runner', job['id']], _runner_err(job['id']))
        job.update(runner_pid=p.pid, runner_since=time.time())
        _save(job)
        t = time.time() + 120
        while slot and time.time() < t and p.poll() is None:   # hand the slot over before anyone else may look
            o = P.holder()
            if o and o.get('pid') == p.pid:
                break
            time.sleep(0.05)
        t = time.time() + 5
        while not slot and time.time() < t and p.poll() is None and _picked_up(job) is None:
            time.sleep(0.05)
        if p.poll() is not None and not _picked_up(job):   # the runner ended without taking the job: say so
            j = _load(os.path.join(jobs_dir(), job['id'] + '.json')) or job
            if j.get('rc') is None and j.get('status') != 'stopped':
                j.update(status='failed', rc=96, ended=time.time())
                _save(j)
            err = _tail(_runner_err(job['id']), 2000).strip()
            _die(f"the job runner exited (rc {p.returncode}) without starting {job['id']}"
                 + (f': {err.splitlines()[-1]}' if err else '') + f" (runner log: {_runner_err(job['id'])})", 1)
        return p
    finally:
        P.unlock(gate)


def _runner_err(jid):
    """The runner's own stderr (a record it cannot read, a crash before the job's log is open)."""
    return os.path.join(jobs_dir(), jid + '.runner.log')


def _picked_up(job):
    """True once the runner has taken the job (its record left 'starting' / 'restarting'), None while not yet, False
    when the record is gone."""
    j = _load(os.path.join(jobs_dir(), job['id'] + '.json'))
    if not isinstance(j, dict):
        return False
    return True if j.get('status') not in ('starting', 'restarting') or j.get('rc') is not None else None


def cmd_run(a):
    argv = a.argv[1:] if a.argv and a.argv[0] == '--' else a.argv
    if not argv:
        _die('nothing to run')
    bad = [e for e in a.env if '=' not in e or not e.split('=', 1)[0].strip()]
    if bad:
        _die(f"--env {bad[0]!r}: give KEY=VALUE (e.g. --env VF_GC=0)")
    env = {k: v for k, v in (e.split('=', 1) for e in a.env)}
    job = dict(id=time.strftime('%Y%m%d_%H%M%S') + '_' + re.sub(r'[^A-Za-z0-9_-]', '_', a.name), name=a.name,
               argv=argv, cwd=ROOT, log=os.path.abspath(a.log) if a.log else None, env=_snapshot(env),
               resumable=a.resumable, slot=not a.no_slot, started=time.time(), status='starting', runner_pid=None,
               pid=None, rc=None, ended=None, restarts=0)
    p = _launch(job, fresh=True)
    jid = job['id']
    print(f"started {jid} (runner pid {p.pid})\n  log: {job['log']}\n  follow: vf logs {jid} -f   status: vf status"
          f'   stop: vf stop {jid}')


def _vf_module(name):
    """Load vf/<name>.py by path (no package import: the runner stays light and stdlib-only)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('vf_' + name, os.path.join(ROOT, 'vf', name + '.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def cmd_runner(a):
    """Detached supervisor: run the job, wait, record the exit code (a killed runner leaves rc None = KILLED)."""
    path = os.path.join(jobs_dir(), a.id + '.json')
    job = _load(path)
    if not isinstance(job, dict) or not job.get('log') or not job.get('argv'):
        # the launcher checks for this line (stderr goes to <id>.runner.log) and reports the job as not started
        print(f'FAIL jobwatch runner: no readable job record at {path} (VF_JOBS_DIR {jobs_dir()}); job not started',
              file=sys.stderr, flush=True)
        sys.exit(1)
    if job.get('status') == 'stopped':   # `vf stop` right after the launch, before the runner got here
        return
    if job.get('slot', True):   # the launcher holds the gate: take the slot it hands over, keep it for life
        held = _p().take_slot(dict(job=job['id'], name=job.get('name'), cmd='job'), successor=True)
        if held:
            with open(job['log'], 'ab') as out:
                out.write(f"\n=== jobwatch: the GPU job slot is held by {', '.join(held)}; job not started\n".encode())
            job.update(rc=97, ended=time.time(), status='failed')
            _save(job)
            return
    env = dict(os.environ)
    env['PYTHONUNBUFFERED'] = '1'
    env['VF_JOB'] = '1'   # vf keeps full tracebacks in job logs: check/watch classify failures from them
    env['VF_JOB_ID'] = job['id']
    env['VF_RUNNER_PID'] = str(os.getpid())   # vf processes of the job stop when this runner is gone (vf/procid.py)
    try:   # thread pools match the thermal guard's core cap (torch/numpy default to every core and spin on fewer)
        n = str(_vf_module('thermal').limits()['cores'])
        for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
            env.setdefault(k, n)
    except Exception:
        pass
    env.update(job.get('env', {}))  # was dict(..., PYTHONUNBUFFERED='1', **env): TypeError when env also set it
    try:   # vf.config.json settings (VF_TEMP_MAX ...) for the thermal guard below; the child applies them itself
        os.environ.update(job.get('env', {}))
        _vf_module('config').apply()
    except Exception:
        pass
    with open(job['log'], 'ab') as out:
        out.write(f"\n=== jobwatch start {time.strftime('%Y-%m-%d %H:%M:%S')}: {' '.join(job['argv'])}\n".encode())
        out.flush()

        def note(s):
            out.write(('\n' + s + '\n').encode())
            out.flush()
        # thermal guard (vf/thermal.py): load caps, throttle, pause, emergency kill. Fail closed: no guard, no job
        # (unless VF_THERMAL=0 says so on purpose).
        thermal = None
        if os.environ.get('VF_THERMAL', '1') != '0':
            try:
                thermal = _vf_module('thermal')
            except Exception as e:
                note(f'=== THERMAL KILL: guard could not load ({e}); job not started (VF_THERMAL=0 runs unguarded)')
                job.update(rc=98, ended=time.time(), status='failed')
                _save(job)
                return
            thermal.wait_cool(log=note, what='job start')   # 2. start only on a cool machine
        if (_load(path) or {}).get('status') == 'stopped':   # stopped while it waited
            note('=== jobwatch: stopped before it started')
            return
        # the job's tree must never outlive this runner (it carries the thermal guard): Windows Job Object with
        # KILL_ON_JOB_CLOSE around the runner (children inherit it); Linux PR_SET_PDEATHSIG on the child in a session
        # of its own; every vf process of the job also watches VF_RUNNER_PID (vf/procid.py watch_parent)
        kw = _contain(note)
        p = subprocess.Popen(job['argv'], cwd=job['cwd'], env=env, stdin=subprocess.DEVNULL, stdout=out,
                             stderr=subprocess.STDOUT, **kw)
        job = _load(path) or job   # keep fields the launcher wrote meanwhile
        job.update(pid=p.pid, pid_since=time.time(), runner_pid=os.getpid(), session=os.name != 'nt',
                   status='stopped' if job.get('status') == 'stopped' else 'running',
                   runner_since=job.get('runner_since') or time.time())
        _save(job)
        guard = None
        if thermal:
            try:
                guard = thermal.Guard(p.pid, note).start()
            except Exception as e:   # fail closed: an unguarded job is stopped
                note(f'=== THERMAL KILL: guard failed to start ({e}); job stopped')
                p.kill()
        try:
            rc = _wait_guarded(p, guard, thermal, note)
        finally:
            if guard:
                guard.close()
        out.write(f"\n=== jobwatch end {time.strftime('%Y-%m-%d %H:%M:%S')} rc={rc}\n".encode())
    job = _load(path) or job
    job.update(rc=rc, ended=time.time(), status='stopped' if job.get('status') == 'stopped' else
               'ok' if rc == 0 else 'failed')
    _save(job)


def _contain(note, nt=None):
    """Popen arguments (and, on Windows, this runner's Job Object) so the job's tree dies with this runner."""
    nt = os.name == 'nt' if nt is None else nt
    if not nt:
        return dict(start_new_session=True, preexec_fn=_p().child_preexec(os.getpid()))
    try:   # KILL_ON_JOB_CLOSE: children started from now on are in it; the OS kills them all when the runner ends
        if not _vf_module('proc').job_guard():
            note("[jobwatch] no Windows Job Object (a parent job forbids it): the job's vf processes still stop "
                 'when this runner is gone (they watch it)')
    except Exception as e:
        note(f"[jobwatch] Job Object failed ({e}); the job's vf processes still watch this runner")
    return {}


def _wait_guarded(p, guard, thermal, note, every=5.0):
    """Wait for the job; if its thermal guard thread dies (it never returns but after a thermal kill), the job is
    unguarded: stop it (fail closed) instead of letting it run on."""
    while True:
        try:
            return p.wait(timeout=every)
        except subprocess.TimeoutExpired:
            pass
        if guard is not None and not guard.alive() and not guard.killed:
            note('=== THERMAL KILL: the thermal guard stopped working; job stopped (fail closed). Cached work is kept: '
                 'rerun it (vf restart)')
            guard.killed = 'guard thread died'
            try:
                thermal.kill_tree(p.pid)
            except Exception:
                pass
            try:
                p.kill()
            except OSError:
                pass


def _boot_time():
    """Unix time of the last boot."""
    if os.name != 'nt':
        try:
            return time.time() - float(open('/proc/uptime').read().split()[0])
        except (OSError, ValueError):
            return 0.0
    ctypes.windll.kernel32.GetTickCount64.restype = ctypes.c_ulonglong
    return time.time() - ctypes.windll.kernel32.GetTickCount64() / 1000.0


def _cause(tail):
    """The failure cause of the LAST attempt: the log is appended across restarts, so only text after the last
    `=== jobwatch start` counts, and the cause matched latest in it wins (an early warning is not the failure)."""
    i = tail.rfind('=== jobwatch start')
    txt = tail[i:] if i >= 0 else tail   # no marker in the tail: the whole tail is the last attempt
    best = None
    for rx, label, transient, hint in CAUSES:
        m = None
        for m in re.finditer(rx, txt):
            pass
        if m and (best is None or m.start() > best[0]):
            best = (m.start(), dict(label=label, transient=transient, hint=hint))
    return best[1] if best else None


def classify(job, stall_min):
    # a job started before the last boot cannot be alive: after a reboot Windows hands its old pids to other
    # processes (2026-11-08: audiodg/svchost made two dead jobs look 'running' and blocked the restart)
    # a recorded exit code + end time is final: Windows reuses pids, so a new process could make it look alive
    finished = job.get('rc') is not None and job.get('ended')
    alive = orphan = False
    if not finished and job.get('started', 0) > _boot_time():
        child = _alive(job.get('pid'), job.get('pid_since'))
        if not child and job.get('session') and job.get('pid') and not _p()._exists(job['pid']):
            child = _p().group_alive(job['pid'])   # its direct child ended, others of its session still run
        runner = _alive(job.get('runner_pid'), job.get('runner_since'))
        if child and job.get('runner_pid') and not runner and not job.get('terminal'):
            # its runner (and with it the thermal guard) is gone: the job must not run on unguarded. Stopped here;
            # shown as KILLED. `orphan` stays True only if a process survived (busy() still counts it then).
            orphan = not _reap(job)
        else:
            alive = child or runner
    tail = _tail(job['log'])
    age = (time.time() - os.path.getmtime(job['log'])) / 60 if os.path.exists(job['log']) else None
    cause = None
    if job.get('rc') not in (None, 0) or (not alive and job.get('rc') is None):
        cause = _cause(tail)
    if alive:
        st = 'STALLED' if age is not None and age > stall_min and not _working(job) else 'running'
    elif job.get('status') == 'stopped':
        st = 'STOPPED'   # `vf stop` / `jobwatch stop`: on purpose, never restarted
    elif job.get('rc') == 0:
        st = 'ok'
    elif job.get('rc') is None:
        st = 'KILLED'  # no exit code recorded: the runner itself died (session end, reboot, user)
    else:
        st = 'FAILED'
    last = [ln for ln in tail.splitlines() if ln.strip() and 'it/s]' not in ln][-3:]
    return dict(status=st, alive=alive, orphan=orphan, log_age_min=round(age, 1) if age is not None else None,
                cause=cause, last=last)


def _reap(job):
    """Stop a job whose runner died (killed, crashed) while the job itself still runs: nothing guards its temperature
    any more (rule: fail closed). True when every process of it has ended."""
    try:
        with open(job['log'], 'ab') as out:
            out.write(f"\n=== THERMAL KILL: the jobwatch runner (pid {job.get('runner_pid')}) is gone, so the job (pid "
                      f"{job.get('pid')}) ran without its thermal guard: stopped (fail closed). Cached work is kept: "
                      f"vf restart\n".encode())
    except OSError:
        pass
    ok = _p().kill_tree(job['pid'], grace=3.0, interrupt=False)
    if job.get('session') and os.name != 'nt':   # the rest of its session (children whose parent died first)
        import signal
        try:
            os.killpg(int(job['pid']), signal.SIGKILL)
        except OSError:
            pass
        t = time.time() + 3
        while _p().group_alive(job['pid']) and time.time() < t:
            time.sleep(0.05)
        ok = ok and not _p().group_alive(job['pid'])
    return ok


def _recent(hours):
    d = jobs_dir()
    if not os.path.isdir(d):
        return []
    out = []
    for f in sorted(os.listdir(d)):
        if f.endswith('.json'):
            j = _load(os.path.join(d, f))
            # a half-written record (a crash mid-start) is skipped, so one bad file cannot break status/stop/restart
            if isinstance(j, dict) and j.get('id') and j.get('log') and time.time() - j.get('started', 0) < hours * 3600:
                out.append(j)
    return out


def match_id(key, jid):
    """Does `key` name job `jid`? The exact id, a prefix of it, or whole underscore-separated parts in a row
    (`build_demo_ep01`, `ep01`), never an arbitrary substring: `vf stop 1234` once stopped a job whose id held
    those digits. A short all-digit key never names a job (it is a terminal build's pid); an 8-digit one is the
    start date that opens every id (`20261202`)."""
    key = (key or '').strip()
    if not key or (key.isdigit() and len(key) <= 7):
        return False
    if jid == key or jid.startswith(key):
        return True
    k, parts = key.strip('_').split('_'), jid.split('_')
    return any(parts[i:i + len(k)] == k for i in range(len(parts) - len(k) + 1))


def _orphan_builds():
    """vf builds not started through jobwatch (e.g. from a shell): list them so the checker sees every heavy job."""
    try:
        r = subprocess.run(['powershell', '-NoProfile', '-Command',
                            "Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^python' -and $_.CommandLine -match ' -m vf (build|keyframes|voices)' } "
                            "| ForEach-Object { \"$($_.ProcessId)`t$($_.CommandLine)\" }"],
                           capture_output=True, text=True, timeout=20)
        return [ln for ln in r.stdout.splitlines() if ln.strip()]
    except Exception:
        return []


def cmd_check(a):
    jobs = _recent(a.hours)
    need = 0
    print(f'== jobwatch: {len(jobs)} job(s) in the last {a.hours} h ==')
    for j in jobs:
        c = classify(j, a.stall_min)
        tag = c['status']
        print(f"[{tag}] {j['id']}  log {j['log']} (last write {c['log_age_min']} min ago)")
        if tag in ('STALLED', 'FAILED', 'KILLED'):
            need += 1
            if c['cause']:
                print(f"   cause: {c['cause']['label']}\n   fix:   {c['cause']['hint']}")
            elif tag == 'KILLED':
                print('   cause: died without an exit code (session/app exit, reboot or a manual kill)')
            elif tag == 'STALLED':
                print(f'   no log output for {c["log_age_min"]} min: check GPU (nvidia-smi), temps, newest cache files')
            for ln in c['last']:
                print('   | ' + ln[:200])
            if j.get('resumable') and tag != 'STALLED':
                why = _no_restart(j, c, jobs)
                print('   ' + (f'NO AUTO RESTART: {why}; read the log, fix the cause, then restart it by hand with --force'
                               if why else 'RESTART NEEDED: python tools/jobwatch.py restart --id ' + j['id']))
    others = _orphan_builds()
    known = {str(j.get('pid')) for j in jobs}
    others = [o for o in others if o.split('\t')[0] not in known and 'jobwatch' not in o]
    if others:
        print('vf jobs running outside jobwatch (they die if the session that started them ends):')
        for o in others:
            print('   ' + o[:200])
    if not jobs and not others:
        print('nothing running, nothing to restart')
    sys.exit(1 if need else 0)


def _gpu_used_mib():
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=20)
        return int(r.stdout.strip().splitlines()[0])
    except Exception:
        return None


def _due(j, c):
    """A resumable job that died (KILLED) or failed on a transient cause."""
    return j.get('resumable') and (c['status'] == 'KILLED' or (c['status'] == 'FAILED' and c['cause']
                                                                and c['cause']['transient']))


def _no_restart(j, c, jobs=()):
    """Why an automatic restart must not happen (endless restart loops, a newer run of the same job), or None."""
    newer = [o['id'] for o in jobs if o.get('name') == j.get('name') and o.get('started', 0) > j.get('started', 0)]
    if newer:
        return f'a newer run of it exists ({newer[-1]})'
    if j.get('restarts', 0) >= MAX_RESTARTS:
        return f"restarted {j['restarts']} times already"
    label = c['cause']['label'] if c['cause'] else None
    if label and label == j.get('restart_cause'):
        return f'the same cause as before the last restart ({label})'
    return None


def cmd_restart(a):
    # an explicit id is looked up in all of jobs/ (vf restart <id> finds older jobs too); the newest-due scan keeps the window
    jobs = _recent(a.hours if not a.id else 24 * 365 * 10)
    due, refused = [], False
    for j in reversed(jobs):   # newest first: a restart without an id takes the most recent job that needs it
        if a.id and not match_id(a.id, j['id']):
            continue
        c = classify(j, 10 ** 9)
        if not _due(j, c):
            continue
        why = None if a.force else _no_restart(j, c, jobs)
        if why:
            print(f"not restarting {j['id']}: {why} (read the log; vf restart <job> --force restarts it anyway)")
            refused = True
            continue
        due.append((j, c))
    if not due:
        print('nothing to restart: no killed or transient-failed resumable job' + (f' {a.id}' if a.id else ''))
        if a.id and refused:
            sys.exit(1)   # the job you named needs a restart but was refused (the line above says why)
        return   # a no-op, not a failure (exit 0)
    gpu = _gpu_used_mib()
    if gpu is None:
        print('note: no nvidia-smi here, so the GPU memory cannot be checked; the job slot decides')
    elif gpu > 600 and not a.force:
        _die(f'GPU not clear ({gpu} MiB used): not restarting (--force restarts anyway; the job slot still decides)', 2)
    j, c = due[0]
    if c['cause'] and 'gen worker' in c['cause']['hint']:
        subprocess.run([sys.executable, '-c', 'from vf.gen.bridge import stop_gen; stop_gen()'], cwd=ROOT)
    j.update(status='restarting', restarts=j.get('restarts', 0) + 1, rc=None, ended=None, started=time.time(),
             pid=None, pid_since=None, restart_cause=c['cause']['label'] if c['cause'] else None)
    p = _launch(j, fresh=False)   # refused (exit 2) while another job holds the GPU
    print(f"restarted {j['id']} (runner pid {p.pid}); log {j['log']}")


def cmd_stop(a):
    """Stop a job on purpose: the job's tree first, gracefully (Ctrl+C), by force after --grace s, then the runner (it
    holds the GPU slot until the tree is gone). Cached work is kept; the job is marked stopped and `restart` leaves it
    alone. Exit 1 when a process survived."""
    exact = _load(os.path.join(jobs_dir(), os.path.basename(a.id) + '.json'))   # an exact id: found at any age (vf stop)
    if isinstance(exact, dict) and exact.get('id') == a.id and exact.get('log'):
        jobs = [exact]
    else:
        jobs = [j for j in _recent(a.hours) if match_id(a.id, j['id'])]
    if len(jobs) != 1:
        _die(f"{'no job' if not jobs else 'several jobs'} matching {a.id!r} in the last {a.hours:g} h"
             + (': ' + ', '.join(j['id'] for j in jobs) if jobs else ''))
    j = jobs[0]
    path = os.path.join(jobs_dir(), j['id'] + '.json')
    c = classify(j, 10 ** 9)
    t = time.time() + 5
    while not c['alive'] and j.get('status') in ('starting', 'restarting') and j.get('rc') is None \
            and time.time() < t and time.time() - j.get('started', 0) < 120:
        time.sleep(0.1)   # just launched: the runner may not be recorded yet
        j = _load(path) or j
        c = classify(j, 10 ** 9)
    if not c['alive']:
        if c['status'] in ('ok', 'STOPPED'):
            print(f"{j['id']} is not running ({c['status']}): nothing to stop")
            return
        # KILLED / FAILED (or a launch whose runner has not started): cancel it, so check stops asking for a restart and
        # a runner that starts late exits at once
        j = _load(path) or j
        j.update(status='stopped', resumable=False, rc=j.get('rc') if j.get('rc') is not None else 130,
                 ended=j.get('ended') or time.time())
        _save(j)
        print(f"{j['id']} was not running ({c['status']}): marked stopped, so it will not be restarted")
        return
    P = _p()
    # marked stopped BEFORE anything is killed: if a process survives (exit 1 below), the record still says stopped,
    # so the job never shows KILLED and is never restarted automatically
    j = _load(os.path.join(jobs_dir(), j['id'] + '.json')) or j
    j.update(status='stopped', resumable=False)
    _save(j)
    gone = True
    if _alive(j.get('pid'), j.get('pid_since')):
        gone = P.kill_tree(j['pid'], grace=a.grace)
    if _alive(j.get('runner_pid'), j.get('runner_since')):
        gone = P.kill_tree(j['runner_pid'], grace=min(a.grace, 2.0), interrupt=False) and gone
    if not gone:
        _die(f"{j['id']}: some of its processes are still running (pid {j.get('pid')}, runner {j.get('runner_pid')}); "
             'end them in the task manager', 1)
    j = _load(os.path.join(jobs_dir(), j['id'] + '.json')) or j   # the runner may have recorded the exit meanwhile
    j.update(status='stopped', rc=130, ended=time.time(), resumable=False)
    _save(j)
    with open(j['log'], 'ab') as out:
        out.write(f"\n=== jobwatch stop {time.strftime('%Y-%m-%d %H:%M:%S')}: stopped by the user\n".encode())
    print(f"stopped {j['id']} (cached work is kept; a warm gen worker parks itself after 2 min idle)")


EVENTS = [  # (regex on NEW log lines, kind) - the first match ends `watch` so the session wakes up and acts
    (r'Traceback \(most recent call last\)', 'ERROR'),
    (r'\[talk\] ABORT|ABORT:', 'ABORT'),
    (r'=== THERMAL (KILL|still paused)', 'THERMAL'),   # routine pause/resume lines are not events
    (r'\bFLAG\b', 'FLAG'),
    (r'QC (error|warning)', 'QC'),
    (r'voicedir: acted|talk: \d+ shot\(s\) in|k6: generating|ai stage:|^short: ', 'MILESTONE'),
]


def _gpu_util():
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=20)
        return int(r.stdout.strip().splitlines()[0])
    except Exception:
        return None


def _working(job):
    """Is a quiet job still working? The GPU busy (>= 10 %), or its process tree using the CPU (>= 20 % of a core
    over 1 s): a CPU render prints nothing for many minutes, and with no nvidia-smi the GPU reads as unknown, not idle."""
    g = _gpu_util()
    if g is not None and g >= 10:
        return True
    try:
        import psutil
        root = psutil.Process(int(job.get('pid')))
        procs = [root] + root.children(recursive=True)
        for q in procs:
            q.cpu_percent(None)
        time.sleep(1.0)
        return sum(q.cpu_percent(None) for q in procs if q.is_running()) >= 20
    except Exception:
        return False


def _parents(pid):
    """pid and its ancestors (Windows), to spot a child waiting on a lock its own parent holds."""
    out = set()
    try:
        r = subprocess.run(['powershell', '-NoProfile', '-Command',
                            'Get-CimInstance Win32_Process | ForEach-Object { "$($_.ProcessId) $($_.ParentProcessId)" }'],
                           capture_output=True, text=True, timeout=30)
        par = dict(tuple(map(int, l.split())) for l in r.stdout.splitlines() if l.strip())
        while pid and pid not in out:
            out.add(pid)
            pid = par.get(pid)
    except Exception:
        pass
    return out


def cmd_watch(a):
    """Block until something needs the session: job ended, error/abort/flag/QC line, a stage milestone, a deadlock
    (waiting for a GPU lock held by its own ancestor), a stall (log quiet AND GPU idle), or the heartbeat. Prints one
    'EVENT <kind>: ...' line and exits. Why: without it a stuck build went unnoticed until someone looked."""
    path = os.path.join(jobs_dir(), os.path.basename(a.id) + '.json')
    j = _load(path)
    if not isinstance(j, dict) or not j.get('log'):
        _die(f'no job {a.id!r} in {jobs_dir()} (give the exact id: vf status lists them)')
    off = j.get('watch_offset', 0) if not a.from_start else 0
    t0 = time.time()
    lock_seen = None

    def out(kind, msg):
        j2 = _load(path) or j
        if os.path.exists(j2['log']):
            j2['watch_offset'] = os.path.getsize(j2['log'])
        _save(j2)
        print(f'EVENT {kind}: {msg}')
        sys.exit(0)
    while True:
        j = _load(path) or j
        log = j['log']
        if os.path.exists(log):
            with open(log, 'rb') as f:
                f.seek(off)
                got = f.read()   # offsets count the bytes read: re-encoding invalid UTF-8 grew them and skipped lines
            new = got.decode('utf-8', 'replace')
            hits = []
            for raw in new.replace('\r', '\n').splitlines():
                for rx, kind in EVENTS:
                    if re.search(rx, raw):
                        hits.append((kind, raw.strip()))
                        break
            # a FLAG line the build prints again at every stage (cast table, voice report) is reported once per job
            seen_flags = set(j.get('seen_flags', []))
            hits = [(k, l) for k, l in hits if k != 'FLAG' or re.sub(r'\s+', ' ', l) not in seen_flags]
            j['seen_flags'] = sorted(seen_flags | {re.sub(r'\s+', ' ', l) for k, l in hits if k == 'FLAG'})[-500:]
            if hits:   # report EVERY event in the new output (the first version reported one and skipped the rest)
                j['watch_offset'] = off + len(got)
                _save(j)
                order = [k for _, k in EVENTS]
                kinds = sorted({k for k, _ in hits}, key=order.index)
                print(f'EVENT {kinds[0]}: {len(hits)} event(s) ({", ".join(kinds)})')
                seen = set()
                for k, l in hits:
                    if l not in seen:
                        seen.add(l)
                        print(f'   {k:9s} {l[:300]}')
                sys.exit(0)
            off += len(got)
            age = (time.time() - os.path.getmtime(log)) / 60
            last = [l for l in _tail(log, 4000).replace('\r', '\n').splitlines() if l.strip()][-1:] or ['']
            m = re.search(r'\[gpu-lock\] waiting for pid (\d+)', last[0])
            if m and age > 1.0:
                if lock_seen is None:
                    lock_seen = _parents(j.get('pid'))
                if int(m.group(1)) in lock_seen:
                    out('DEADLOCK', f'waits for GPU lock held by its own parent pid {m.group(1)}: {last[0][:200]}')
            if age > a.stall_min and not _working(j):
                out('STALL', f'no log output for {age:.0f} min, GPU and CPU idle: {last[0][:200]}')
        c = classify(j, 10 ** 9)
        if not c['alive']:
            out('DONE', f"{c['status']} rc={j.get('rc')}" + (f" cause: {c['cause']['label']}" if c['cause'] else ''))
        if a.heartbeat and time.time() - t0 > a.heartbeat * 60:
            last = [l for l in _tail(j['log'], 6000).replace('\r', '\n').splitlines() if l.strip()][-2:]
            out('HEARTBEAT', ' | '.join(l.strip()[:160] for l in last))
        time.sleep(15)


def main():
    try:   # log lines carry tqdm bar characters; the Windows console codec (cp1252) crashed `watch` on them
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass
    class Parser(argparse.ArgumentParser):   # a usage mistake: one FAIL line + hint, exit 2 (the vf CLI contract)
        def error(self, message):
            _die(f'{self.prog}: {message} (python tools/jobwatch.py {{run,check,restart,watch,stop}} -h)')
    ap = Parser(prog='jobwatch')
    sub = ap.add_subparsers(dest='cmd', required=True, metavar='{run,check,restart,watch,stop}',
                            parser_class=Parser)
    r = sub.add_parser('run')
    r.add_argument('--name', required=True)
    r.add_argument('--log', default=None)
    r.add_argument('--env', action='append', default=[], help='KEY=VALUE (repeatable)')
    r.add_argument('--resumable', action='store_true', help='safe to rerun after a crash (cache-backed vf builds)')
    r.add_argument('--no-slot', action='store_true', help='a CPU job: runs beside a GPU job (no GPU job slot)')
    r.add_argument('argv', nargs=argparse.REMAINDER)
    rn = sub.add_parser('_runner')
    rn.add_argument('id')
    c = sub.add_parser('check')
    c.add_argument('--hours', type=float, default=48)
    c.add_argument('--stall-min', type=float, default=12)
    rs = sub.add_parser('restart')
    rs.add_argument('--id', default=None)
    rs.add_argument('--hours', type=float, default=48)
    rs.add_argument('--force', action='store_true', help=f'restart past the cap ({MAX_RESTARTS}), a repeated cause, a newer run or used GPU memory')
    w = sub.add_parser('watch')
    w.add_argument('--id', required=True)
    w.add_argument('--stall-min', type=float, default=5)
    w.add_argument('--heartbeat', type=float, default=30, help='minutes; 0 = off')
    w.add_argument('--from-start', action='store_true')
    sp = sub.add_parser('stop', help='stop a running job (id or a unique part of it)')
    sp.add_argument('--id', required=True)
    sp.add_argument('--hours', type=float, default=48)
    sp.add_argument('--grace', type=float, default=10.0, help='seconds for a clean stop before the tree is killed')
    a = ap.parse_args()
    if a.cmd == '_runner':   # the detached runner: anything unexpected goes to <id>.runner.log with a FAIL line
        try:
            return cmd_runner(a)
        except SystemExit:
            raise
        except BaseException as e:
            print(f'FAIL jobwatch runner: {type(e).__name__}: {e}', file=sys.stderr, flush=True)
            raise
    dict(run=cmd_run, _runner=cmd_runner, check=cmd_check, restart=cmd_restart, watch=cmd_watch, stop=cmd_stop)[a.cmd](a)


if __name__ == '__main__':
    main()
