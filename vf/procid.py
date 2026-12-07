"""Process identity, stopping a process tree, and the one GPU job slot (standard library only: tools/jobwatch.py loads
this file by path).

    alive(pid, since)     the pid runs AND was born before `since` (the time its record was written). Windows and
                          Linux reuse pids: a bare pid check let a stale record make an unrelated process look like a
                          running build (and `vf stop` kill it).
    kill_tree(pid)        graceful stop first, then the whole tree by force; returns whether everything is gone.
    take_slot(info)       hold the GPU job slot for this process's whole life: an OS file lock (cache/gpu_job.lock),
                          released by the OS when the process dies. Two launches can no longer both pass a
                          check-then-start; a crash can never leave it held.

The slot (2026-12-07): every new holder first takes a short-lived gate lock (cache/gpu_job.gate), then the slot. A
launcher (jobwatch run / restart) holds the gate while its runner takes the slot as the designated successor, so no
other launch can slip in between. Children of the holder (a job's `vf build`, `vf run`'s stages) inherit
VF_SLOT_PID and run inside the holder's slot.
"""
import atexit, json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ------------------------------------------------------------------ identity
def repo_path(v, default):
    """A path setting: a relative value is relative to the REPO folder, never the working directory (two processes
    started from different folders resolved a relative VF_STATE_DIR to two different slot locks)."""
    v = os.path.expanduser(v or default)
    if os.sep == '/' and '\\' in v and not os.path.isabs(v):
        v = v.replace('\\', '/')   # `.\cache` from a Windows config file
    return os.path.normpath(os.path.join(ROOT, v))


def state_dir():
    """Where the slot lock, its owner record and terminal-build records live (VF_STATE_DIR: tests, other checkouts)."""
    return repo_path(os.environ.get('VF_STATE_DIR'), 'cache')


def builds_dir():
    return os.path.join(state_dir(), 'builds')


def _win_exists(pid):
    import ctypes
    k = ctypes.windll.kernel32
    h = k.OpenProcess(0x1000, False, int(pid))   # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    code = ctypes.c_ulong()
    ok = k.GetExitCodeProcess(h, ctypes.byref(code))
    k.CloseHandle(h)
    return bool(ok) and code.value == 259   # STILL_ACTIVE


def _exists(pid):
    if os.name == 'nt':
        return _win_exists(pid)
    try:
        os.kill(pid, 0)
    except PermissionError:   # someone else's process: it exists
        pass
    except OSError:
        return False
    try:   # a zombie (ended, not yet reaped) still answers kill 0
        return 'Z' not in open(f'/proc/{pid}/stat').read().rsplit(')', 1)[1].split()[:1]
    except (OSError, IndexError):
        return True


def ctime(pid):
    """Process creation time (unix seconds), or None when it cannot be read."""
    try:
        import psutil
        return psutil.Process(int(pid)).create_time()
    except ImportError:
        pass
    except Exception:
        return None
    try:
        if os.name == 'nt':
            import ctypes
            from ctypes import wintypes
            k = ctypes.windll.kernel32
            h = k.OpenProcess(0x1000, False, int(pid))
            if not h:
                return None
            try:
                t = [wintypes.FILETIME() for _ in range(4)]
                if not k.GetProcessTimes(h, *[ctypes.byref(x) for x in t]):
                    return None
                return ((t[0].dwHighDateTime << 32) | t[0].dwLowDateTime) / 1e7 - 11644473600.0
            finally:
                k.CloseHandle(h)
        if os.path.exists('/proc/stat'):
            start = int(open(f'/proc/{int(pid)}/stat').read().rsplit(')', 1)[1].split()[19])   # field 22: starttime
            btime = next(float(l.split()[1]) for l in open('/proc/stat') if l.startswith('btime'))
            return btime + start / os.sysconf('SC_CLK_TCK')
    except Exception:
        return None
    return None


def alive(pid, since=None, slack=2.0):
    """True when `pid` runs and, given `since` (unix time its record was written, after it started), was born by then.
    A process born later holds a reused pid. Unknown creation time: trust the pid (old behaviour)."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0 or not _exists(pid):
        return False
    if since is None:
        return True
    c = ctime(pid)
    try:
        return c is None or c <= float(since) + slack
    except (TypeError, ValueError):
        return True


# ------------------------------------------------------------------ stopping a tree
def _children_map():
    """{parent pid: [child pids]} for every process."""
    kids = {}
    try:
        import psutil
        for p in psutil.process_iter(['pid', 'ppid']):
            kids.setdefault(p.info['ppid'], []).append(p.info['pid'])
        return kids
    except ImportError:
        pass
    if os.name == 'nt':   # Toolhelp snapshot (no admin, no powershell start-up time)
        import ctypes
        from ctypes import wintypes

        class PE(ctypes.Structure):
            _fields_ = [('dwSize', wintypes.DWORD), ('cntUsage', wintypes.DWORD), ('th32ProcessID', wintypes.DWORD),
                        ('th32DefaultHeapID', ctypes.c_void_p), ('th32ModuleID', wintypes.DWORD),
                        ('cntThreads', wintypes.DWORD), ('th32ParentProcessID', wintypes.DWORD),
                        ('pcPriClassBase', ctypes.c_long), ('dwFlags', wintypes.DWORD),
                        ('szExeFile', ctypes.c_char * 260)]
        k = ctypes.windll.kernel32
        k.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        snap = k.CreateToolhelp32Snapshot(0x2, 0)
        try:
            e = PE()
            e.dwSize = ctypes.sizeof(PE)
            ok = k.Process32First(snap, ctypes.byref(e))
            while ok:
                kids.setdefault(e.th32ParentProcessID, []).append(e.th32ProcessID)
                ok = k.Process32Next(snap, ctypes.byref(e))
        finally:
            k.CloseHandle(snap)
        return kids
    try:
        out = subprocess.run(['ps', '-A', '-o', 'pid=,ppid='], capture_output=True, text=True, timeout=20).stdout
        for line in out.splitlines():
            p, pp = map(int, line.split())
            kids.setdefault(pp, []).append(p)
    except Exception:
        pass
    return kids


def tree(pid):
    """pid and every descendant (parents first). Children born after the parent only: a reused parent id on Windows
    must not pull in unrelated processes."""
    kids, out, todo = _children_map(), [], [int(pid)]
    born = {}
    while todo:
        p = todo.pop(0)
        if p in out:
            continue
        out.append(p)
        b = born.setdefault(p, ctime(p))
        todo.extend(c for c in kids.get(p, []) if c != p and (b is None or (ctime(c) or b) >= b - 1))
    return out


def _signal(pids, sig):
    for p in pids:
        try:
            os.kill(p, sig)
        except OSError:
            pass


def _wait_gone(pids, secs):
    t = time.time() + secs
    while time.time() < t:
        if not any(_exists(p) for p in pids):
            return True
        time.sleep(0.1)
    return not any(_exists(p) for p in pids)


def kill_tree(pid, grace=10.0, interrupt=True):
    """Stop pid and its descendants: a graceful request first (POSIX SIGINT to the root like Ctrl+C when `interrupt`,
    then SIGTERM to the tree; Windows taskkill /T), the whole tree by force after `grace` s (SIGKILL / taskkill /F).
    Returns True when every process of the tree has ended."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return True
    if not _exists(pid):
        return True
    pids = tree(pid)   # before anything dies: an orphaned child loses its parent link
    if os.name == 'nt':
        r = subprocess.run(['taskkill', '/PID', str(pid), '/T'], capture_output=True)
        if r.returncode == 0 and _wait_gone(pids, grace):
            return True
        args = ['taskkill', '/F', '/T'] + [x for p in pids if _exists(p) for x in ('/PID', str(p))]
        subprocess.run(args, capture_output=True)
        return _wait_gone(pids, 5)
    import signal
    if interrupt:
        _signal([pid], signal.SIGINT)
        if _wait_gone(pids, grace / 2):
            return True
    _signal(pids, signal.SIGTERM)
    if _wait_gone(pids, grace / 2 if interrupt else grace):
        return True
    _signal([p for p in pids if _exists(p)], signal.SIGKILL)
    return _wait_gone(pids, 5)


# ------------------------------------------------------------------ file locks
def _lock_fd(fd):
    """Non-blocking exclusive lock on byte 0; True when taken."""
    if os.name == 'nt':
        import msvcrt
        os.lseek(fd, 0, 0)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    import fcntl
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def try_lock(path):
    """An fd holding an exclusive OS lock on `path`, or None when another holder has it (another fd of this process
    counts as another holder)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    if _lock_fd(fd):
        return fd
    os.close(fd)
    return None


def wait_lock(path, wait, poll=0.05):
    t = time.time() + wait
    while True:
        fd = try_lock(path)
        if fd is not None or time.time() >= t:
            return fd
        time.sleep(poll)


def unlock(fd):
    if fd is None:
        return
    try:
        if os.name == 'nt':
            import msvcrt
            os.lseek(fd, 0, 0)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    except OSError:
        pass
    try:
        os.close(fd)
    except OSError:
        pass


def locked(path):
    """True while some process holds the lock on `path` (polled briefly: another probe holds it for microseconds)."""
    fd = wait_lock(path, 0.2, 0.02)
    unlock(fd)
    return fd is None


# ------------------------------------------------------------------ the GPU job slot
def slot_path(kind='lock'):
    return os.path.join(state_dir(), f'gpu_job.{kind}')


def holder():
    """The slot holder's record {pid, since, job, cmd, episode, formats, log, ...} while the slot is held, else None.
    The record may lag a just-taken slot by a moment: then {}."""
    if not locked(slot_path()):
        return None
    return read_owner() or {}


def read_owner():
    try:
        with open(slot_path('json'), encoding='utf-8') as f:
            d = json.load(f)
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def replace(tmp, dst, tries=20, wait=0.05):
    """os.replace that retries: on Windows it raises PermissionError while another process (the GUI polling a record)
    has the target open for a moment."""
    for i in range(tries):
        try:
            return os.replace(tmp, dst)
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(wait)


def _write_owner(info):
    p = slot_path('json')
    tmp = f'{p}.{os.getpid()}.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(info, f)
    replace(tmp, p)


_HELD = {}


def nested():
    """True when an ancestor holds the slot (VF_SLOT_PID, set by the holder for its children) and still does."""
    pid = os.environ.get('VF_SLOT_PID')
    if not pid or 'fd' in _HELD:
        return False
    o = holder()
    return bool(o) and str(o.get('pid')) == pid and alive(o.get('pid'), o.get('since'))


def take_slot(info=None, successor=False, wait=120.0, extra=None):
    """Hold the GPU job slot until this process ends. Returns None when it is ours (taken now, held already, or held by
    the ancestor this process runs for), else a non-empty list naming what holds it. successor=True: the launcher
    holding the gate hands it to us, so wait for the slot without the gate. extra(): ids of live jobs the lock cannot
    see (records of jobs started by an older vf); checked under the gate, refusing when not empty."""
    if 'fd' in _HELD or nested():
        return None
    gate = None
    if not successor:
        gate = wait_lock(slot_path('gate'), wait)
        if gate is None:
            o = holder()
            return [_name(o)] if o is not None else ['a job that is starting']
    try:
        # a holder keeps the lock; a busy() probe (locked()) holds it for microseconds: poll briefly past those
        fd = wait_lock(slot_path(), wait if successor else 1.0)
        if fd is None:
            return [_name(holder() or read_owner() or {})]
        _HELD['fd'] = fd
        _write_owner(dict(info or {}, pid=os.getpid(), since=time.time()))   # before extra(): it must see us
        others = [x for x in (extra() if extra else []) if x]
        if others:
            release_slot()
            return others
        os.environ['VF_SLOT_PID'] = str(os.getpid())   # children (a job's vf build, vf run's stages) run inside it
        atexit.register(release_slot)
        return None
    finally:
        unlock(gate)


def update_slot(**kw):
    """Add fields (e.g. the log path) to this process's slot record."""
    if 'fd' in _HELD:
        o = read_owner() or {}
        if o.get('pid') == os.getpid():
            o.update(kw)
            _write_owner(o)


def release_slot():
    """Give the slot back (normally the OS does it when the process ends; a killed holder's stale record is ignored:
    holder() reads it only while the slot is locked)."""
    fd = _HELD.pop('fd', None)
    if fd is None:
        return
    o = read_owner()
    if o and o.get('pid') == os.getpid():
        try:
            os.remove(slot_path('json'))
        except OSError:
            pass
    unlock(fd)
    if os.environ.get('VF_SLOT_PID') == str(os.getpid()):
        os.environ.pop('VF_SLOT_PID', None)


def _name(o):
    return (o or {}).get('job') or (f"pid {o['pid']}" if (o or {}).get('pid') else 'a job that is starting')


def gate():
    """The launch gate, held while a launcher checks the slot, starts its runner and waits for it to take the slot."""
    return wait_lock(slot_path('gate'), 120)


# ------------------------------------------------------------------ a job's children never outlive its guard
# 2026-12-07 review: `kill -9` of a jobwatch runner left its job running at 95 C with no thermal guard, the slot free and
# vf status still saying running. Three layers stop the job's tree when the process that guards it (the runner, or the
# terminal command holding the slot) is gone:
#   Windows  the runner sits in a Job Object with KILL_ON_JOB_CLOSE (vf/proc.py job_guard): when it dies, for any
#            reason, Windows closes the handle and kills every process of the job.
#   Linux    the runner's direct child gets PR_SET_PDEATHSIG = SIGHUP (child_preexec) in a session of its own: a
#            plain program ends on it; a vf process catches it and stops its whole session first (below).
#   any OS   every vf process whose environment names a guarding pid (VF_RUNNER_PID, else VF_SLOT_PID) polls it
#            (watch_parent, started by vf/__init__.py); when it is gone it kills its own descendants and, inside a
#            jobwatch job's session, the whole session's process group, then exits.
def child_preexec(parent=None):
    """preexec_fn for a job's direct child on Linux: SIGHUP when the runner dies (PR_SET_PDEATHSIG). Not SIGKILL: a vf
    child must live long enough to stop its own children (watch_parent). If the runner died before the call, the child
    ends at once. Elsewhere a no-op (Windows has the Job Object)."""
    parent = parent or os.getpid()

    def pre():
        if sys.platform.startswith('linux'):
            import ctypes, signal
            try:
                ctypes.CDLL(None, use_errno=True).prctl(1, int(signal.SIGHUP), 0, 0, 0)   # PR_SET_PDEATHSIG
            except Exception:
                pass
        if os.getppid() != parent:   # the runner is already gone
            os._exit(97)
    return pre


_WATCH = {}


def _gone_since(pid, born):
    if not _exists(pid):
        return True
    c = ctime(pid)
    return born is not None and c is not None and abs(c - born) > 1.0   # the pid now names a newer process


def orphaned(pid, log=None, exit=None):
    """The process guarding us (pid) is gone: stop our descendants and, inside a jobwatch job's own session (POSIX),
    the session's whole process group; then exit. Never returns unless `exit` is a test stub."""
    import signal
    if _WATCH.setdefault('fired', pid) != pid or _WATCH.get('done'):
        return   # the signal handler and the watch thread both noticed: act once
    _WATCH['done'] = True
    log = log or (lambda s: print(s, file=sys.stderr, flush=True))
    log(f'\n=== THERMAL KILL: pid {pid}, which runs the thermal guard for this job, is gone: the job stops instead of '
        f'running unguarded (fail closed). Cached work is kept: rerun it (vf restart)')
    sig = getattr(signal, 'SIGKILL', signal.SIGTERM)
    me = os.getpid()
    for p in reversed(tree(me)):
        if p != me:
            try:
                os.kill(p, sig)
            except OSError:
                pass
    if os.name != 'nt' and os.environ.get('VF_RUNNER_PID'):
        try:   # the runner starts the job in a session of its own: its group holds the job's whole tree (also
            g = os.getpgrp()   # children whose parent was killed first), never the runner or anything else
            if g == os.getsid(0):
                os.killpg(g, sig)   # ends us too
        except OSError:
            pass
    (exit or os._exit)(1)


def group_alive(pgid):
    """POSIX: some process is still in process group `pgid` (a job started in a session of its own keeps its id as the
    group id; the kernel does not hand that id to a new process while the group lives)."""
    if os.name == 'nt':
        return False
    try:
        os.killpg(int(pgid), 0)
        return True
    except PermissionError:
        return True
    except (OSError, ValueError):
        return False


def watch_parent(poll=1.0, exit=None):
    """Start a daemon thread that calls orphaned() when the guarding process (VF_RUNNER_PID, else VF_SLOT_PID) ends.
    No-op when neither names another process. Returns the thread, or None."""
    if 'th' in _WATCH:
        return _WATCH['th']
    pid = None
    for k in ('VF_RUNNER_PID', 'VF_SLOT_PID'):
        try:
            pid = int(os.environ.get(k) or 0)
        except ValueError:
            pid = 0
        if pid:
            break
    if not pid or pid == os.getpid():
        return None
    import threading
    born = ctime(pid)
    if os.name != 'nt' and os.environ.get('VF_RUNNER_PID') == str(pid) and os.getppid() == pid and \
            threading.current_thread() is threading.main_thread():
        import signal   # the runner's direct child: its PDEATHSIG (SIGHUP) arrives the moment the runner dies

        def hup(*_):
            if _gone_since(pid, born):
                orphaned(pid, exit=exit)
        try:
            signal.signal(signal.SIGHUP, hup)
        except (ValueError, OSError):
            pass

    def loop():
        while not _gone_since(pid, born):
            time.sleep(poll)
        orphaned(pid, exit=exit)
    th = threading.Thread(target=loop, name='vf-guard-watch', daemon=True)
    _WATCH['th'] = th
    th.start()
    return th


if __name__ == '__main__':   # python vf/procid.py: who holds the slot
    print(json.dumps(holder(), indent=1), file=sys.stdout)
