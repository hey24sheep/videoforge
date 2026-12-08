"""Thermal guard: keep CPU, GPU and RAM under a hard limit (default 80 C) with margin for a hot room (45 C ambient).

    vf thermal                 current temperatures, their sensors, the limits
    vf thermal --watch [SEC]   refresh until Ctrl+C
    vf thermal --json

Layers (tools/jobwatch.py runs every job under `Guard`; settings in `vf config`, group `thermal`):
  1. load caps     the job's whole process tree runs at below-normal priority on VF_CPU_CORES logical cores (default a
                   quarter: GPU jobs only feed the card; half let one talk run spike the CPU 69 -> 88 C in 2 s), and the
                   runner sets OMP/MKL/torch thread counts to match, so the CPU never runs flat out. Re-applied every poll, so new children get it too.
  2. cool start    a job starts only when every sensor is at or below VF_TEMP_RESUME.
  (hold) every limit acts only after the reading stays at or above it for VF_TEMP_HOLD s in a row (10; the emergency
                   stop VF_TEMP_CRIT_HOLD, 3): the ACPI zone jumps 15 C for a second or two and settles again.
  3. soft limit    from VF_TEMP_SOFT (72 C) the tree is duty-cycled: suspended for a rest that grows from 0 to 100 %
                   of each poll period as the temperature climbs to the hard limit. Logged as `[thermal] throttle`.
  4. hard limit    reads every VF_TEMP_FAST_POLL s (2) once within 6 C of the soft limit. At VF_TEMP_MAX (80 C) the
                   tree is suspended until every sensor is at or below VF_TEMP_RESUME (70 C):
                   `=== THERMAL pause` / `=== THERMAL resume` (a jobwatch watch event).
                   After a pause the job runs at half speed for VF_TEMP_RECOVER s (60) before full speed.
  5. emergency     at VF_TEMP_CRIT (88 C), or over VF_TEMP_MAX for VF_TEMP_HOT_MIN minutes while paused, the tree is
                   killed: `=== THERMAL KILL` (jobwatch reports FAILED with the cause; builds are cached, rerun when cool).
  6. fail closed   when no sensor can be read, or a sensor that read when the job started is gone, for VF_TEMP_BLIND
                   polls in a row, the tree is paused until every one reads again. An error inside the guard pauses
                   the job too, and the runner stops a job whose guard thread has died.
Process control: Windows (NtSuspendProcess / NtResumeProcess) and POSIX (SIGSTOP / SIGCONT / SIGKILL, nice, affinity).
Settings that loosen the guard (higher limits, slower polls, longer holds, more blind polls, VF_TEMP_ZONE=watch) are
capped at their defaults unless VF_TEMP_FORCE=1 (`vf config set ... --force`).
gpu_lock (vf/gpulock.py) also waits for a cool machine (below VF_TEMP_SOFT) before a GPU step, so runs outside jobwatch
are covered between steps.

Sensors on Linux/macOS: gpu as below; cpu from psutil.sensors_temperatures() (core sensors as is, an ACPI zone + the
margin), else /sys/class/thermal/thermal_zone*/temp. Nothing readable (e.g. macOS without a GPU) = fail closed.
Sensors (Windows, no admin rights):
  gpu   nvidia-smi temperature.gpu (and the VRAM temperature when the card reports it)
  cpu   the ACPI thermal zone + VF_TEMP_CPU_OFFSET (default 8 C): the zone reads lower than the cores under load, so it
        is shifted up to stay on the safe side (UNVERIFIED margin: no core sensor to calibrate against without admin)
  ram   no sensor without a driver. Exact CPU core and DIMM temperatures: run LibreHardwareMonitor with its web server on
        (port 8085); VF_TEMP_LHM is read when it answers and replaces the ACPI zone (no offset).
Nothing here changes system, power or driver settings: it only slows, pauses or stops videoforge's own processes.
Standard library only: the runner and the gen venvs import it.
"""
import json, math, os, re, subprocess, sys, time, urllib.request

NO_WINDOW = 0x08000000 if os.name == 'nt' else 0


# Safe defaults (C, and minutes for HOT_MIN). limits() never goes above them unless VF_TEMP_FORCE=1 (what
# `vf config set ... --force` stores): an env value or a hand-edited file cannot quietly loosen the guard.
SAFE = dict(VF_TEMP_MAX=80.0, VF_TEMP_SOFT=72.0, VF_TEMP_RESUME=70.0, VF_TEMP_CRIT=88.0, VF_TEMP_HOT_MIN=20.0)


def _num(name, default, lo=None, hi=None, cast=float):
    """A finite setting within [lo, hi]; anything else (NaN, inf, text, out of range) is the default. NaN once
    disabled every comparison: no pause, no kill."""
    try:
        x = cast(float(os.environ.get(name, default)))
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(x) or (lo is not None and x < lo) or (hi is not None and x > hi):
        return default
    return x


def limits():
    """The guard's limits from the settings, sanitised at run time whatever their source: resume < soft < max < crit."""
    e = os.environ.get
    forced = e('VF_TEMP_FORCE') == '1'

    def cap(x, default):   # slower polls, longer holds, more blind polls loosen the guard too: same --force rule
        return x if forced else min(x, default)

    def floor(x, default):   # here a LOWER value loosens the guard (a cooler CPU estimate, a shorter recovery)
        return x if forced else max(x, default)

    def safe(name, lo, hi):
        return cap(_num(name, SAFE[name], lo, hi), SAFE[name])
    mx = safe('VF_TEMP_MAX', 30, 110)
    soft = min(safe('VF_TEMP_SOFT', 25, 110), mx - 1)
    cores = os.cpu_count() or 2
    quarter = max(2, cores // 4)   # the default: a quarter of the logical cores, at least 2
    want_cores = _num('VF_CPU_CORES', 0, 0, 4096, int) or quarter
    pri = e('VF_JOB_PRIORITY', 'below_normal')
    if pri not in PRIORITY or (pri == 'normal' and not forced):
        pri = 'below_normal'
    return dict(on=e('VF_THERMAL', '1') != '0', max=mx, soft=soft,
                resume=min(safe('VF_TEMP_RESUME', 20, 110), soft - 1),
                crit=max(safe('VF_TEMP_CRIT', 30, 120), mx + 1), hot_min=safe('VF_TEMP_HOT_MIN', 0.5, 240),
                poll=max(2.0, cap(_num('VF_TEMP_POLL', 10.0, 0, 600), 10.0)),
                fast_poll=max(0.5, cap(_num('VF_TEMP_FAST_POLL', 2.0, 0, 600), 2.0)),   # a bad value once killed the guard
                blind=cap(_num('VF_TEMP_BLIND', 3, 1, 1000, int), 3),
                # a smaller CPU margin, more cores, a shorter half-speed recovery or normal priority also loosen the
                # guard: the same --force rule (2026-12-07 review: an env value or a hand-edited file got past them)
                cpu_offset=floor(_num('VF_TEMP_CPU_OFFSET', 8.0, 0, 40), 8.0),
                cores=max(2, min(cores, want_cores if forced else min(want_cores, quarter))),
                recover=floor(_num('VF_TEMP_RECOVER', 60.0, 0, 3600), 60.0),
                hold=cap(_num('VF_TEMP_HOLD', 10.0, 0, 600), 10.0),
                crit_hold=cap(_num('VF_TEMP_CRIT_HOLD', 3.0, 0, 600), 3.0),
                zone=e('VF_TEMP_ZONE', 'limit') if forced else 'limit',
                priority=pri)


def _run(argv, timeout=15):
    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=timeout, creationflags=NO_WINDOW).stdout
    except Exception:
        return ''


def _gpu():
    out = {}
    q = _run(['nvidia-smi', '--query-gpu=temperature.gpu,temperature.memory', '--format=csv,noheader,nounits'])
    for i, line in enumerate(l for l in q.splitlines() if l.strip()):
        parts = [p.strip() for p in line.split(',')]
        tag = 'gpu' if i == 0 else f'gpu{i}'
        try:
            out[tag] = (float(parts[0]), 'nvidia-smi')
        except (ValueError, IndexError):
            pass
        try:
            out[tag.replace('gpu', 'vram')] = (float(parts[1]), 'nvidia-smi memory')
        except (ValueError, IndexError):
            pass   # consumer cards report [N/A]
    return out


def _acpi_cpu(offset):
    ps = ('Get-CimInstance Win32_PerfFormattedData_Counters_ThermalZoneInformation | '
          'ForEach-Object { "$($_.Name)=$($_.HighPrecisionTemperature)" }')
    vals = []
    for line in _run(['powershell', '-NoProfile', '-Command', ps]).splitlines():
        m = re.match(r'(.+)=(\d+)$', line.strip())
        if m and int(m.group(2)) > 0:
            vals.append(int(m.group(2)) / 10.0 - 273.15)   # tenths of a kelvin
    if not vals:
        return {}
    return {'cpu': (round(max(vals) + offset, 1), f'ACPI thermal zone {max(vals):.0f} C + {offset:g} C margin')}


_ADL = {}


def _amd_cpu():
    """CPU die temperature from the AMD Radeon driver (atiadlxx.dll, user mode, no admin): on Ryzen APUs its PMLog
    sensor PMLOG_TEMPERATURE_CPU (index 32) is the SMU's CPU reading. Measured 2026-11-14 on a Ryzen 9 8945H: follows
    load (54 -> 73 C under 4 busy cores, back in 2 s) while the ACPI zone read 87-90 C. {} when unavailable."""
    if os.name != 'nt' or os.environ.get('VF_TEMP_AMD', '1') == '0' or _ADL.get('dead'):
        return {}
    try:
        import ctypes
        from ctypes import c_int, c_void_p, c_char, Structure, byref, CFUNCTYPE
        if 'ctx' not in _ADL:
            adl = ctypes.CDLL('atiadlxx.dll')
            crt = ctypes.CDLL('msvcrt')
            crt.malloc.restype = c_void_p
            cb = CFUNCTYPE(c_void_p, c_int)(lambda n: crt.malloc(n))

            class Info(Structure):
                _fields_ = [('iSize', c_int), ('iAdapterIndex', c_int), ('strUDID', c_char * 256), ('iBus', c_int),
                            ('iDev', c_int), ('iFunc', c_int), ('iVendorID', c_int), ('name', c_char * 256),
                            ('disp', c_char * 256), ('iPresent', c_int), ('iExist', c_int), ('p1', c_char * 256),
                            ('p2', c_char * 256), ('pnp', c_char * 256), ('iOS', c_int)]

            class Sensor(Structure):
                _fields_ = [('supported', c_int), ('value', c_int)]

            class PMLog(Structure):
                _fields_ = [('size', c_int), ('sensors', Sensor * 256)]
            ctx = c_void_p()
            if adl.ADL2_Main_Control_Create(cb, 1, byref(ctx)) != 0:
                raise OSError('ADL init failed')
            n = c_int()
            adl.ADL2_Adapter_NumberOfAdapters_Get(ctx, byref(n))
            arr = (Info * max(1, n.value))()
            for a in arr:
                a.iSize = ctypes.sizeof(Info)
            adl.ADL2_Adapter_AdapterInfo_Get(ctx, byref(arr), ctypes.sizeof(arr))
            idx = None
            for a in arr:
                if a.iExist and a.iVendorID == 1002:
                    o = PMLog()
                    o.size = ctypes.sizeof(PMLog)
                    if adl.ADL2_New_QueryPMLogData_Get(ctx, a.iAdapterIndex, byref(o)) == 0 and o.sensors[32].supported:
                        idx = a.iAdapterIndex
                        break
            if idx is None:
                raise OSError('no AMD adapter with a CPU sensor')
            _ADL.update(ctx=ctx, adl=adl, cb=cb, idx=idx, PMLog=PMLog)
        o = _ADL['PMLog']()
        o.size = ctypes.sizeof(o)
        if _ADL['adl'].ADL2_New_QueryPMLogData_Get(_ADL['ctx'], _ADL['idx'], ctypes.byref(o)) != 0:
            return {}
        v = o.sensors[32].value
        return {'cpu': (float(v), 'AMD driver CPU sensor')} if 0 < v < 130 else {}
    except Exception:
        _ADL['dead'] = True
        return {}


SYSFS_THERMAL = '/sys/class/thermal'
# sensor (psutil) / zone type (sysfs) names that are the CPU; anything else is used only when none of these reads
_CPU_NAMES = re.compile(r'coretemp|k10temp|zenpower|x86_pkg|cpu|soc|tctl|tdie|package|acpitz', re.I)
_NOT_CPU = re.compile(r'nvme|drivetemp|iwlwifi|wifi|bat|amdgpu|nouveau|radeon|nvidia|pch|ambient|skin', re.I)


def _posix_cpu(offset):
    """Linux (and any POSIX with psutil sensors): CPU temperature from psutil.sensors_temperatures(), else from the
    kernel's /sys/class/thermal/thermal_zone*/temp (millidegrees). A generic ACPI zone (acpitz) gets the same margin
    as the Windows ACPI zone; core sensors are read as is. {} when nothing reads (the guard then fails closed)."""
    if os.name == 'nt':
        return {}
    found = []   # (celsius, name, is_cpu)
    try:
        import psutil
        st = psutil.sensors_temperatures() if hasattr(psutil, 'sensors_temperatures') else {}
        for name, rows in (st or {}).items():
            for r in rows or []:
                v = getattr(r, 'current', None)
                label = f"{name} {getattr(r, 'label', '') or ''}".strip()
                if isinstance(v, (int, float)) and 0 < v < 150 and not _NOT_CPU.search(name):
                    found.append((float(v), label, bool(_CPU_NAMES.search(label)), 'psutil'))
    except Exception:
        found = []
    if not found:
        try:
            zones = sorted(os.listdir(SYSFS_THERMAL))
        except OSError:
            zones = []
        for z in zones:
            if not z.startswith('thermal_zone'):
                continue
            d = os.path.join(SYSFS_THERMAL, z)
            try:
                v = int(open(os.path.join(d, 'temp')).read().strip()) / 1000.0
            except (OSError, ValueError):
                continue
            try:
                kind = open(os.path.join(d, 'type')).read().strip()
            except OSError:
                kind = z
            if 0 < v < 150 and not _NOT_CPU.search(kind):
                found.append((v, kind, bool(_CPU_NAMES.search(kind)), 'thermal zone'))
    if not found:
        return {}
    cpu = [f for f in found if f[2]] or found
    v, label, _, src = max(cpu)
    if re.search(r'acpitz', label, re.I):
        return {'cpu': (round(v + offset, 1), f'{src} {label} {v:.0f} C + {offset:g} C margin')}
    return {'cpu': (round(v, 1), f'{src} {label}')}


def _lhm():
    """LibreHardwareMonitor web server: exact CPU core + DIMM temperatures when it runs."""
    url = os.environ.get('VF_TEMP_LHM', 'http://localhost:8085/data.json')
    if not url or url == '0':
        return {}
    try:
        with urllib.request.urlopen(url, timeout=1.5) as r:
            tree = json.load(r)
    except Exception:
        return {}
    found = {'cpu': [], 'ram': []}

    def walk(n, hw):
        text = str(n.get('Text', ''))
        if re.search(r'ryzen|intel|core i|cpu', text, re.I) and n.get('Children'):
            hw = 'cpu'
        elif re.search(r'dimm|memory|ram', text, re.I) and n.get('Children') and hw != 'cpu':
            hw = 'ram'
        v = re.match(r'\s*([\d.]+)\s*°C', str(n.get('Value', '')))
        if v and hw in found:
            found[hw].append(float(v.group(1)))
        for c in n.get('Children', []) or []:
            walk(c, hw)
    walk(tree, None)
    return {k: (max(v), 'LibreHardwareMonitor') for k, v in found.items() if v}


def read():
    """{sensor: (celsius, source)}; sensors that cannot be read are absent. CPU includes the safety margin."""
    t = _gpu()
    lhm = _lhm()
    if 'cpu' not in lhm:
        amd = _amd_cpu()
        if amd:   # a real CPU sensor: the ACPI zone becomes its own sensor, read as is (no margin)
            t.update(amd)
            z = _acpi_cpu(0).get('cpu')
            if z and limits()['zone'] != 'watch':   # `watch` (ignore the zone) only with VF_TEMP_FORCE=1
                t['zone'] = (z[0], z[1].replace(' + 0 C margin', ''))
        elif os.name != 'nt':   # Linux / macOS: psutil sensors, else the kernel's thermal zones
            t.update(_posix_cpu(limits()['cpu_offset']))
        else:
            t.update(_acpi_cpu(limits()['cpu_offset']))
    t.update(lhm)
    return t


def hottest(temps):
    return max((v[0] for v in temps.values()), default=None)


def hot(temps=None, limit=None):
    """[(sensor, celsius)] at or above the limit."""
    lim = limits()['max'] if limit is None else limit
    temps = read() if temps is None else temps
    return [(k, v[0]) for k, v in sorted(temps.items()) if v[0] >= lim]


def describe(temps):
    return ', '.join(f'{k} {v[0]:.0f} C' for k, v in sorted(temps.items())) or 'no sensors'


def wait_cool(log=None, what='', start_at=None):
    """Block while any sensor is at/above `start_at` (default VF_TEMP_SOFT), or while no sensor reads, until every
    sensor is at/below VF_TEMP_RESUME. Returns seconds waited."""
    L = limits()
    if not L['on']:
        return 0.0
    log = log or (lambda s: print(s, file=sys.stderr, flush=True))
    gate = L['soft'] if start_at is None else start_at
    t = read()
    if t and not hot(t, gate):
        return 0.0
    t0 = last = time.time()
    log(f"[thermal] {what or 'next step'} waits: {describe(t)} (start below {gate:.0f} C, resume at {L['resume']:.0f} C)")
    if not t:
        log('[thermal] no temperature sensor reads, so this waits until one does (fail closed). Check: vf thermal. '
            'On a machine with no sensors at all, VF_THERMAL=0 for that run turns the guard off.')
    while True:
        time.sleep(L['poll'])
        t = read()
        if t and not hot(t, L['resume'] + 1e-6):
            log(f"[thermal] cool again after {time.time() - t0:.0f} s: {describe(t)}")
            return time.time() - t0
        if not t and sys.stdin.isatty() and time.time() - t0 > 120:
            # a person at a terminal, and no sensor has read for 2 min: stop (still closed: nothing ran hot) and say
            # how to fix it, instead of waiting for ever. Background jobs keep waiting (a sensor may come back).
            from .ui import UsageError
            raise UsageError('no temperature sensor read for 2 min, so nothing was started (fail closed). '
                             'Check with vf thermal; on a machine with no sensors at all, rerun with VF_THERMAL=0')
        if time.time() - last > 300:
            log(f"[thermal] still waiting ({time.time() - t0:.0f} s): {describe(t)}")
            last = time.time()


# ---------------------------------------------------------------- process tree control
# Windows: Toolhelp snapshot + NtSuspendProcess / NtResumeProcess / TerminateProcess.
# POSIX (Linux, macOS): /proc (or ps) for the tree, SIGSTOP / SIGCONT / SIGKILL, nice + sched_setaffinity.
POSIX = os.name != 'nt'


def _posix_children():
    """{parent pid: [child pids]} of every process (Linux /proc, else `ps`)."""
    kids = {}
    if os.path.isdir('/proc'):
        for d in os.listdir('/proc'):
            if not d.isdigit():
                continue
            try:
                with open(f'/proc/{d}/stat') as f:
                    st = f.read()
                ppid = int(st[st.rindex(')') + 2:].split()[1])   # "pid (comm) state ppid ...": comm may hold spaces
            except (OSError, ValueError, IndexError):
                continue
            kids.setdefault(ppid, []).append(int(d))
        return kids
    for line in _run(['ps', '-A', '-o', 'pid=', '-o', 'ppid=']).splitlines():
        try:
            pid, ppid = (int(x) for x in line.split())
        except ValueError:
            continue
        kids.setdefault(ppid, []).append(pid)
    return kids


def _tree(root):
    """root pid and all its descendants, never this process. root = this process (a terminal command's guard): its
    descendants only."""
    if POSIX:
        kids, me, root = _posix_children(), os.getpid(), int(root)
        out, seen, todo = [], set(), [root]
        while todo:
            p = todo.pop()
            if p in seen or (p == me and p != root):
                continue
            seen.add(p)
            if p != me:
                out.append(p)
            todo.extend(kids.get(p, []))
        return out
    return _tree_nt(root)


def _tree_nt(root):
    """root pid and all its descendants (Toolhelp snapshot; works for DETACHED children, they keep their parent id)."""
    import ctypes
    from ctypes import wintypes

    class PE(ctypes.Structure):
        _fields_ = [('dwSize', wintypes.DWORD), ('cntUsage', wintypes.DWORD), ('th32ProcessID', wintypes.DWORD),
                    ('th32DefaultHeapID', ctypes.c_void_p), ('th32ModuleID', wintypes.DWORD),
                    ('cntThreads', wintypes.DWORD), ('th32ParentProcessID', wintypes.DWORD),
                    ('pcPriClassBase', ctypes.c_long), ('dwFlags', wintypes.DWORD), ('szExeFile', ctypes.c_char * 260)]
    k32 = ctypes.windll.kernel32
    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    snap = k32.CreateToolhelp32Snapshot(0x2, 0)
    kids = {}
    try:
        e = PE()
        e.dwSize = ctypes.sizeof(PE)
        ok = k32.Process32First(snap, ctypes.byref(e))
        while ok:
            if e.th32ProcessID != e.th32ParentProcessID:
                kids.setdefault(e.th32ParentProcessID, []).append(e.th32ProcessID)
            ok = k32.Process32Next(snap, ctypes.byref(e))
    finally:
        k32.CloseHandle(snap)
    # Windows reuses pids and keeps a dead parent's pid in its children's records: a new process can get the pid an
    # unrelated older process names as its parent (2026-11-14: the guard counted its own jobwatch runner as a child
    # and suspended itself, freezing the whole job). A real child starts after its parent, and never is this process.
    me, root = os.getpid(), int(root)
    out, seen, todo = [], set(), [root]
    while todo:
        p = todo.pop()
        if p in seen or (p == me and p != root):
            continue
        seen.add(p)
        if p != me:
            out.append(p)
        born = _born(p)
        todo.extend(c for c in kids.get(p, []) if born is None or (_born(c) or 0) >= born)
    return out


def _born(pid):
    """Process creation time (100 ns ticks), or None when unreadable."""
    import ctypes
    from ctypes import wintypes
    k32 = _api()[0]
    h = k32.OpenProcess(0x1000, False, int(pid))
    if not h:
        return None
    try:
        t = [wintypes.FILETIME() for _ in range(4)]
        if not k32.GetProcessTimes(h, *[ctypes.byref(x) for x in t]):
            return None
        return (t[0].dwHighDateTime << 32) | t[0].dwLowDateTime
    finally:
        k32.CloseHandle(h)


_API = None


def _api():
    """kernel32 / ntdll with 64-bit handle types. Without argtypes ctypes passes a HANDLE as a 32-bit int: a resume
    could silently fail and leave a job suspended with the GPU idle (2026-11-14: 29 of 31 talk threads stayed
    suspended after a pause)."""
    global _API
    if _API is None:
        import ctypes
        from ctypes import wintypes
        k32, nt = ctypes.windll.kernel32, ctypes.windll.ntdll
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
        k32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
        k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
        k32.GetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t),
                                               ctypes.POINTER(ctypes.c_size_t)]
        for f in (nt.NtSuspendProcess, nt.NtResumeProcess):
            f.argtypes, f.restype = [wintypes.HANDLE], ctypes.c_long
        _API = (k32, nt)
    return _API


def _each(pids, access, fn):
    k32 = _api()[0]
    done = []
    for pid in pids:
        h = k32.OpenProcess(access, False, int(pid))
        if h:
            try:
                if fn(h):
                    done.append(pid)
            finally:
                k32.CloseHandle(h)
    return done


def _worker_pids():
    """The shared GPU worker (vf.gen.server) and its children: it runs the job's GPU work but may have been started by
    an earlier job, so it is not in the job's process tree (2026-11-15: a pause stopped only the script while the worker
    kept the GPU at 73 C)."""
    try:
        pid = int(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'cache',
                                    'gen_worker.pid')).read().strip())
    except (OSError, ValueError):
        return []
    return _tree(pid) if _alive(pid) and 'python' in _exe(pid).lower() else []   # a reused pid is someone else


def _exe(pid):
    if POSIX:
        try:
            return os.readlink(f'/proc/{int(pid)}/exe')
        except OSError:
            return _run(['ps', '-p', str(int(pid)), '-o', 'comm=']).strip()
    import ctypes
    from ctypes import wintypes
    k32 = _api()[0]
    h = k32.OpenProcess(0x1000, False, int(pid))
    if not h:
        return ''
    try:
        buf, n = ctypes.create_unicode_buffer(1024), wintypes.DWORD(1024)
        k32.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                                   ctypes.POINTER(wintypes.DWORD)]
        return buf.value if k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(n)) else ''
    finally:
        k32.CloseHandle(h)


def _signal(pids, sig):
    done = []
    for pid in pids:
        try:
            os.kill(int(pid), sig)
            done.append(pid)
        except OSError:
            pass
    return done


def suspend_tree(root):
    pids = list(dict.fromkeys(_tree(root) + _worker_pids()))
    if POSIX:
        import signal
        return _signal(pids, signal.SIGSTOP)
    return _each(pids, 0x0800, lambda h: _api()[1].NtSuspendProcess(h) == 0)


def resume_tree(pids, log=None):
    """Resume every pid suspend_tree returned; retry a failed one, and say which could not be resumed."""
    pids = list(pids)
    if POSIX:
        import signal
        go = lambda ps: _signal(ps, signal.SIGCONT)
    else:
        go = lambda ps: _each(ps, 0x0800, lambda h: _api()[1].NtResumeProcess(h) == 0)
    done = go(pids)
    for _ in range(3):
        left = [p for p in pids if p not in done and _alive(p)]
        if not left:
            break
        time.sleep(0.2)
        done += go(left)
    left = [p for p in pids if p not in done and _alive(p)]
    if left and log:
        log(f'=== THERMAL resume FAILED for pid(s) {left}: the job may stay suspended')
    return done


def _alive(pid):
    if POSIX:
        try:
            os.kill(int(pid), 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except (OSError, ValueError):
            return False
        try:
            with open(f'/proc/{int(pid)}/stat') as f:
                st = f.read()
            return st[st.rindex(')') + 2] != 'Z'   # a zombie has ended
        except (OSError, ValueError, IndexError):
            return True
    k32 = _api()[0]
    h = k32.OpenProcess(0x1000, False, int(pid))   # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    k32.CloseHandle(h)
    return True


def kill_tree(root, worker=False):
    """Stop the job's tree; worker=True also stops the shared GPU worker (thermal kill: it holds the GPU busy)."""
    pids = list(reversed(_tree(root))) + (list(reversed(_worker_pids())) if worker else [])
    if POSIX:
        import signal
        return _signal(pids, signal.SIGKILL)
    return _each(pids, 0x0001, lambda h: _api()[0].TerminateProcess(h, 99) != 0)


PRIORITY = {'idle': 0x40, 'below_normal': 0x4000, 'normal': 0x20}
NICE = {'idle': 19, 'below_normal': 10, 'normal': 0}


def limit_self(cores, label='job'):
    """Pin this process to its first `cores` logical cores with that many math threads (call before importing torch
    for the env vars to count). The jobwatch guard keeps a narrower mask it finds. Returns the core count or None."""
    try:
        n = max(1, min(os.cpu_count() or 2, int(cores)))
    except (TypeError, ValueError):
        return None
    for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[k] = str(n)
    if os.name == 'nt':
        import ctypes
        k32 = _api()[0]
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        if not k32.SetProcessAffinityMask(k32.GetCurrentProcess(), (1 << n) - 1):
            print(f'[{label}] CPU cap NOT set', flush=True)
            return None
    print(f'[{label}] CPU: {n} of {os.cpu_count()} cores', flush=True)
    return n


def cap_tree(root, cores, priority='below_normal', seen=None):
    """Below-normal priority + the first `cores` logical cores for every process of the tree not capped yet."""
    seen = set() if seen is None else seen
    if POSIX:
        new = [p for p in _tree(root) if p not in seen]
        done = []
        for p in new:
            try:
                if os.getpriority(os.PRIO_PROCESS, p) < NICE.get(priority, 10):
                    os.setpriority(os.PRIO_PROCESS, p, NICE.get(priority, 10))
                if hasattr(os, 'sched_setaffinity'):   # Linux; macOS has no affinity call
                    cur = os.sched_getaffinity(p)
                    want = set(sorted(cur)[:cores]) or cur
                    if len(cur) > cores:   # keep a narrower set a stage chose itself
                        os.sched_setaffinity(p, want)
                done.append(p)
            except OSError:
                pass
        seen.update(new)
        return done
    import ctypes
    k32 = _api()[0]
    mask = (1 << cores) - 1
    pri = PRIORITY.get(priority, 0x4000)
    new = [p for p in _tree(root) if p not in seen]

    def cap(h):
        k32.SetPriorityClass(h, pri)
        cur, sysm = ctypes.c_size_t(), ctypes.c_size_t()
        if k32.GetProcessAffinityMask(h, ctypes.byref(cur), ctypes.byref(sysm)) and cur.value and not cur.value & ~mask:
            return True   # already inside the cap (a stage that set fewer cores itself, e.g. the talk stage): keep it
        k32.SetProcessAffinityMask(h, mask)
        return True
    done = _each(new, 0x0200 | 0x0400, cap)   # PROCESS_SET_INFORMATION | PROCESS_QUERY_INFORMATION
    seen.update(new)
    return done


class Guard:
    """Background thread for tools/jobwatch.py: load caps, soft throttle, hard pause, emergency kill, fail closed.
    Windows and POSIX (SIGSTOP / SIGCONT). Fail closed everywhere: no sensor, a sensor that was there at the start
    and is gone, or an error inside the guard pauses the job; the runner stops a job whose guard thread died."""

    def __init__(self, pid, log, sensors=None, on_end=None):
        import threading
        self.pid, self.log, self.stop = pid, log, threading.Event()
        self.on_end = on_end        # called from the guard thread when it ends on its own (a kill, or a crash)
        self.paused = None          # (since, pids, reason)
        self.over_since = None      # first time over the hard limit in this pause
        self.blind = 0
        self.capped = set()
        self.killed = None
        self.recover_until = 0.0
        self.expect = None if sensors is None else set(sensors)   # the sensors that must keep reading
        self.errors = 0
        self.started = False
        self.th = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        L = limits()
        if L['on']:
            try:
                cap_tree(self.pid, L['cores'], L['priority'], self.capped)
            except Exception as e:
                self.log(f'[thermal] load caps failed: {e}')
            if self.expect is None:
                try:
                    self.expect = set(read())
                except Exception:
                    self.expect = set()
            self.log(f"[thermal] guard on: {L['cores']} of {os.cpu_count()} cores, {L['priority']} priority; "
                     f"acts after {L['hold']:.0f} s high (critical {L['crit_hold']:.0f} s); "
                     f"throttle from {L['soft']:.0f} C, pause at {L['max']:.0f} C, resume at {L['resume']:.0f} C, "
                     f"kill at {L['crit']:.0f} C or {L['hot_min']:.0f} min over {L['max']:.0f} C; "
                     f"sensors {', '.join(sorted(self.expect)) or 'none yet'} (any of them lost = pause)")
            self.th.start()
            self.started = True
        return self

    def alive(self):
        """False once a started guard thread has ended (after a thermal kill, or a crash): the job is unguarded."""
        return not self.started or self.th.is_alive()

    def _pause(self, reason):
        pids = suspend_tree(self.pid)
        self.paused = (time.time(), pids, reason)
        self.log(f"=== THERMAL pause: {reason}; {len(pids)} process(es) suspended")

    def _resume(self, t):
        since, pids, _ = self.paused
        resume_tree(pids, self.log)
        self.paused, self.over_since = None, None
        self.recover_until = time.time() + limits()['recover']   # come back at half speed, not flat out
        self.log(f"=== THERMAL resume after {time.time() - since:.0f} s: {describe(t)}; half speed for "
                 f"{limits()['recover']:.0f} s")

    def _loop(self):
        st = dict(last_note=0.0, throttle_s=0.0, since={})
        try:
            while not self.stop.is_set():
                try:
                    wait = self._tick(st)
                    self.errors = 0
                except Exception as e:   # fail closed: an error in the guard pauses the job, it never runs unguarded
                    wait = self._failed(e)
                if wait is None:
                    return
                self.stop.wait(wait)
        finally:
            if self.on_end is not None and not self.stop.is_set():
                self.on_end(self)

    def _failed(self, e):
        """An exception inside the guard: pause the job (kill it if even that fails). Seconds to wait, or None."""
        self.errors += 1
        why = f'{type(e).__name__}: {e}'
        if self.paused is None:
            try:
                self._pause(f'thermal guard error ({why}) (fail closed)')
            except Exception as e2:
                try:
                    kill_tree(self.pid, worker=True)
                finally:
                    self.killed = f'guard error ({why}) and the pause failed ({e2})'
                    self.log(f'=== THERMAL KILL: {self.killed}; job stopped (fail closed)')
                return None
        elif self.errors == 1 or self.errors % 30 == 0:
            self.log(f'[thermal] guard error ({why}); the job stays paused (fail closed)')
        try:
            return limits()['poll']
        except Exception:
            return 10.0

    def _tick(self, st):
        """One poll. Returns the seconds to wait before the next, or None when the guard is done (killed the job)."""
        since = st['since']   # level -> first time of the current unbroken run at or above it (spikes shorter than
                              # the hold are ignored: the ACPI zone jumps 15 C for a second or two)

        def held(level, secs, hi, now):
            if hi < level:
                since.pop(level, None)
                return False
            since.setdefault(level, now)
            return now - since[level] >= secs
        L = limits()
        try:
            cap_tree(self.pid, L['cores'], L['priority'], self.capped)
        except Exception:
            pass
        try:
            t = read()
        except Exception:
            t = {}
        hi = hottest(t)
        now = time.time()
        # 6. fail closed: no sensor, or one that read at the start is gone -> pause until every one reads again
        missing = sorted((self.expect or set()) - set(t))
        if hi is None or missing:
            self.blind += 1
            if self.blind >= L['blind'] and self.paused is None:
                what = ("no temperature sensor readable" if hi is None else
                        f"sensor {', '.join(missing)} unreadable (others: {describe(t)})")
                self._pause(f"{what} for {self.blind} polls (fail closed)")
            if hi is None:
                return L['poll']
            # the sensors that still read keep the kill limits below in force, paused or not (a job paused for a
            # lost sensor was never killed at 88 C); it is not resumed while one is missing
        else:
            self.blind = 0
        # warm: read every VF_TEMP_FAST_POLL s (a 10 s poll let a CPU spike pass 80 C between two reads)
        poll = min(L['poll'], L['fast_poll']) if hi >= L['soft'] - 6 else L['poll']
        crit_held = held(L['crit'], L['crit_hold'], hi, now)
        max_held = held(L['max'], L['hold'], hi, now)
        soft_held = held(L['soft'], L['hold'], hi, now)
        if self.paused and hi < L['max']:
            self.over_since = None   # the VF_TEMP_HOT_MIN clock counts time over the limit, not time paused
        # 5. emergency kill (crit for VF_TEMP_CRIT_HOLD s, or over the limit for VF_TEMP_HOT_MIN while paused)
        if crit_held or (self.over_since and now - self.over_since > L['hot_min'] * 60):
            why = (f"{describe(t)} >= {L['crit']:.0f} C" if hi >= L['crit'] else
                   f"over {L['max']:.0f} C for {(now - self.over_since) / 60:.1f} min while paused ({describe(t)})")
            if self.paused:
                resume_tree(self.paused[1])   # a suspended process cannot die cleanly on every Windows build
            n = kill_tree(self.pid, worker=True)
            self.killed = why
            self.log(f"=== THERMAL KILL: {why}; {len(n)} process(es) stopped. Let the machine cool, then rerun "
                     f"(builds are cached)")
            return None
        if self.paused:
            st['last_note'] = max(st['last_note'], self.paused[0])
            if hi >= L['max'] and self.over_since is None:
                self.over_since = now
            if hi <= L['resume'] and not missing:   # never resume while a sensor is missing
                self._resume(t)
            elif now - st['last_note'] > 300:
                st['last_note'] = now
                self.log(f"=== THERMAL still paused ({now - self.paused[0]:.0f} s): {describe(t)}")
            return poll
        # 4. hard limit: at or above VF_TEMP_MAX for VF_TEMP_HOLD s in a row
        if max_held:
            self.over_since = now
            self._pause(f"{', '.join(f'{k} {c:.0f} C' for k, c in hot(t, L['max']))} >= {L['max']:.0f} C for "
                        f"{now - since[L['max']]:.0f} s ({describe(t)}), resume at {L['resume']:.0f} C")
            return poll
        # 3. soft limit: duty cycle, rest share grows from 0 to 1 between soft and max
        recovering = now < self.recover_until
        if soft_held or recovering:
            share = min(1.0, max(0.5 if recovering else 0.0,
                                 (hi - L['soft']) / max(1.0, L['max'] - L['soft']) + 0.2))
            rest = poll * share
            pids = suspend_tree(self.pid)
            try:
                self.stop.wait(rest)
            finally:
                resume_tree(pids, self.log)
            st['throttle_s'] += rest
            if now - st['last_note'] > 120:
                st['last_note'] = now
                self.log(f"[thermal] throttle: {describe(t)}, resting {share * 100:.0f} % "
                         f"({st['throttle_s']:.0f} s of rest so far)")
            return max(0.0, poll - rest)
        return poll

    def close(self):
        self.stop.set()
        if self.paused:
            resume_tree(self.paused[1])
            self.paused = None


def guard_children(what='this command', log=None, exit=None):
    """Thermal guard for a GPU command run straight in a terminal (vf build / cut / run / voices / keyframes / check /
    judge without --detach), started when it takes the GPU job slot. Returns the Guard, or None when VF_THERMAL=0.

    Design: jobwatch guards a job's whole tree from its runner, a separate process. A terminal command has no runner,
    and it cannot suspend itself (it holds the slot, its records and the guard thread), so the Guard watches this
    process's CHILDREN: the heavy work runs there (the gen worker, the clip/talk/engine runners, voice takes, ffmpeg).
    They get the load caps, the throttle, the pause and, at the kill limit, the kill; then this process exits 1 with a
    `=== THERMAL KILL` line, as the work it waits for is gone. Work in this process itself (the compositor) is covered
    between steps only (gpu_lock waits for a cool machine before each GPU step). Fail closed as in jobwatch: no
    sensor at the start = refused (UsageError); a guard that cannot start = refused; a guard thread that dies stops
    the children and exits 1."""
    L = limits()
    if not L['on']:
        return None
    from .ui import UsageError
    log = log or (lambda s: print(s, file=sys.stderr, flush=True))
    try:
        t = read()
    except Exception:
        t = {}
    if not t:
        raise UsageError('no temperature sensor reads on this machine, so a guarded GPU command would wait for ever '
                         '(fail closed). Check: vf thermal. On a machine without sensors run it with VF_THERMAL=0 '
                         '(or vf config set VF_THERMAL 0 --force)')
    wait_cool(log=log, what=f'{what} start')
    me = os.getpid()

    def end(g):
        try:
            if g.killed:
                log(f'=== THERMAL KILL: {what} stops: its child processes were killed ({g.killed}). Let the machine '
                    'cool (vf thermal), then rerun: finished work is cached')
            else:
                g.killed = 'guard thread died'
                kill_tree(me, worker=True)
                log(f'=== THERMAL KILL: the thermal guard stopped working, so {what} stops (fail closed); its child '
                    'processes were killed. Finished work is cached: rerun it')
        finally:
            (exit or os._exit)(1)
    try:
        return Guard(me, log, sensors=set(t), on_end=end).start()
    except Exception as e:
        raise UsageError(f'the thermal guard could not start ({type(e).__name__}: {e}), so nothing was started (fail '
                         'closed). VF_THERMAL=0 runs unguarded on purpose')


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog='vf thermal', description='CPU / GPU / RAM temperatures and the thermal limits')
    ap.add_argument('--watch', nargs='?', type=_seconds, const=5, default=None, metavar='SECONDS',
                    help='refresh until Ctrl+C (default every 5 s)')
    ap.add_argument('--json', action='store_true', help='machine-readable output')
    a = ap.parse_args(argv)
    while True:
        t, L = read(), limits()
        if a.json:
            print(json.dumps(dict(limits=L, temps={k: dict(c=v[0], source=v[1]) for k, v in t.items()}), indent=1))
            return 1 if hot(t, L['max']) else 0   # as the table: exit 1 = too hot
        print(f"thermal guard {'on' if L['on'] else 'OFF'}: throttle {L['soft']:.0f} C, pause {L['max']:.0f} C, "
              f"resume {L['resume']:.0f} C, kill {L['crit']:.0f} C; jobs use {L['cores']} of {os.cpu_count()} cores")
        for k in ('cpu', 'zone', 'gpu', 'vram', 'ram'):
            if k in t:
                c, src = t[k]
                flag = 'HOT ' if c >= L['max'] else 'warm' if c >= L['soft'] else 'ok  '
                print(f'  {flag} {k:5s} {c:5.1f} C   {src}')
            elif k in ('cpu', 'gpu', 'ram'):
                print(f'  --   {k:5s}   n/a    no readable sensor' + (' (LibreHardwareMonitor web server gives RAM)'
                                                                       if k == 'ram' else ''))
        if not t and L['on']:
            print('  no sensor reads: builds and --detach jobs are refused at once (fail closed), and a running job\n'
                  '  whose sensor stops reading pauses until it reads again. Fix: ' + ('run LibreHardwareMonitor with its web server on (port 8085), or\n'
                  '  turn the guard off on purpose' if os.name == 'nt' else
                  ('psutil and /sys/class/thermal read nothing here (many VMs expose no sensor); turn\n'
                   '  the guard off on purpose' if sys.platform.startswith('linux') else
                   'no CPU sensor reader on macOS yet; for CPU-only work turn\n  the guard off on purpose'))
                  + ': vf config set VF_THERMAL 0 --force')
        if a.watch is None:
            return 1 if hot(t, L['max']) else 0   # exit 1 = too hot; no sensor is a warning (as in vf doctor)
        time.sleep(a.watch)
        print()


def _seconds(v):
    """--watch SECONDS: a refresh interval above 0 (0 spun a tight sensor loop, -1 crashed in sleep)."""
    import argparse
    try:
        s = float(v)
    except ValueError:
        s = 0
    if not s > 0:
        raise argparse.ArgumentTypeError(f'--watch needs seconds above 0, not {v!r}')
    return s


if __name__ == '__main__':
    sys.exit(main())
