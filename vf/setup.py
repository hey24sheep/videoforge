"""vf setup: scan this machine, say what videoforge can do on it, and suggest the settings that make it work.

    vf setup                 scan + report (nothing is written)
    vf setup --apply         also save the suggested settings (vf config, same checks; vf.config.json.bak kept)
    vf setup --apply --last  save the last scan's suggestions without scanning again (the GUI's Apply button)
    vf setup --json          machine-readable (the GUI Setup tab uses it)
    vf setup --deep          search for AI folders further down (depth 4 instead of 2 under drive roots)

The scan only reads: hardware (OS, CPU, RAM, GPUs, free disk), ffmpeg and which encoders work, temperature sensors and
the parts `vf doctor` checks. No GPU test runs while a GPU job is running. The AI-folder search looks in likely places
(VF_AI_ROOT, its default, the repo's parent, your home folder, %LOCALAPPDATA%, the roots of fixed local drives) for
tools/envs/<venv> and models/hf. It never follows links or junctions, skips network, removable and cloud-sync folders
(OneDrive, Dropbox, Google Drive, iCloud), never opens files, and stops after 20 s. Suggestions never touch the thermal
limits or the watermark. The last scan is kept in cache/setup.json.
"""
import json, os, platform, re, shutil, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAST = os.path.join(ROOT, 'cache', 'setup.json')
VENVS = ('gen', 'tts', 'talk', 'voice', 'judge', 'music')
SKIP = {'windows', 'program files', 'program files (x86)', 'programdata', 'appdata', '$recycle.bin', 'system volume information',
        'node_modules', '.git', '.cache', 'proc', 'sys', 'dev', 'run', 'snap', 'usr', 'lib', 'lib64', 'bin', 'sbin', 'boot',
        'etc', 'var', 'tmp', 'library', 'applications', 'system', 'private', 'recovery', 'perflogs', 'msocache'}
CLOUD = ('onedrive', 'dropbox', 'google drive', 'googledrive', 'icloud', 'box sync', 'mega')
NW = 0x08000000 if os.name == 'nt' else 0   # CREATE_NO_WINDOW


def _run(args, timeout=20):
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=timeout, creationflags=NW, errors='replace')
        return p.returncode, (p.stdout or '') + (p.stderr or '')
    except (OSError, subprocess.TimeoutExpired) as e:
        return -1, str(e)


# ------------------------------------------------------------------ machine
def _ram():
    """(total GB, free GB) or (None, None)."""
    try:
        if os.name == 'nt':
            import ctypes

            class M(ctypes.Structure):
                _fields_ = [('l', ctypes.c_ulong), ('load', ctypes.c_ulong), ('tot', ctypes.c_ulonglong),
                            ('avail', ctypes.c_ulonglong), ('a', ctypes.c_ulonglong), ('b', ctypes.c_ulonglong),
                            ('c', ctypes.c_ulonglong), ('d', ctypes.c_ulonglong), ('e', ctypes.c_ulonglong)]
            m = M()
            m.l = ctypes.sizeof(M)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.tot / 2 ** 30, m.avail / 2 ** 30
        if os.path.exists('/proc/meminfo'):
            d = dict(re.findall(r'(\w+):\s+(\d+)', open('/proc/meminfo').read()))
            return int(d['MemTotal']) / 2 ** 20, int(d.get('MemAvailable', d['MemFree'])) / 2 ** 20
        if sys.platform == 'darwin':
            rc, out = _run(['sysctl', '-n', 'hw.memsize'])
            return (int(out.strip()) / 2 ** 30, None) if rc == 0 else (None, None)
    except Exception:
        pass
    return None, None


def _cpu():
    name = ''
    if os.name == 'nt':
        rc, out = _run(['powershell', '-NoProfile', '-Command', '(Get-CimInstance Win32_Processor).Name'])
        name = out.strip().splitlines()[0] if rc == 0 and out.strip() else ''
    elif os.path.exists('/proc/cpuinfo'):
        m = re.search(r'model name\s*:\s*(.+)', open('/proc/cpuinfo').read())
        name = m.group(1).strip() if m else ''
    elif sys.platform == 'darwin':
        name = _run(['sysctl', '-n', 'machdep.cpu.brand_string'])[1].strip()
    return name or platform.processor() or platform.machine(), os.cpu_count() or 0


def _gpus():
    """[{name, vendor, vram_gb, driver}] NVIDIA from nvidia-smi; other cards by name only."""
    out = []
    smi = shutil.which('nvidia-smi')
    if smi:
        rc, s = _run([smi, '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader,nounits'])
        if rc == 0:
            for line in s.strip().splitlines():
                p = [x.strip() for x in line.split(',')]
                if len(p) >= 3:
                    try:
                        out.append(dict(name=p[0], vendor='NVIDIA', vram_gb=round(float(p[1]) / 1024, 1), driver=p[2]))
                    except ValueError:
                        pass
    names = []
    if os.name == 'nt':
        rc, s = _run(['powershell', '-NoProfile', '-Command', '(Get-CimInstance Win32_VideoController).Name'])
        names = [x.strip() for x in s.splitlines() if x.strip()] if rc == 0 else []
    elif shutil.which('lspci'):
        rc, s = _run(['lspci'])
        names = [l.split(': ', 1)[-1] for l in s.splitlines() if re.search(r'VGA|3D controller|Display', l)] if rc == 0 else []
    elif sys.platform == 'darwin':
        rc, s = _run(['system_profiler', 'SPDisplaysDataType'])
        names = re.findall(r'Chipset Model:\s*(.+)', s) if rc == 0 else []
    for n in names:
        if not any(g['name'].lower() in n.lower() or n.lower() in g['name'].lower() for g in out):
            v = 'NVIDIA' if 'nvidia' in n.lower() else 'AMD' if re.search(r'amd|radeon', n, re.I) else \
                'Intel' if 'intel' in n.lower() else 'Apple' if 'apple' in n.lower() else ''
            out.append(dict(name=n, vendor=v, vram_gb=None, driver=None))
    return out


def _disks():
    if os.name == 'nt':
        roots = [f'{c}:\\' for c in 'CDEFGHIJKLMNOPQRSTUVWXYZ' if os.path.exists(f'{c}:\\')]
    else:
        roots = sorted({'/', os.path.expanduser('~'), ROOT})
    seen, out = set(), []
    for r in roots:
        try:
            u = shutil.disk_usage(r)
        except OSError:
            continue
        if (u.total, u.free) in seen and os.name != 'nt':
            continue
        seen.add((u.total, u.free))
        out.append(dict(path=r, free_gb=round(u.free / 2 ** 30), total_gb=round(u.total / 2 ** 30),
                        repo=os.path.splitdrive(ROOT)[0].upper() + '\\' == r.upper() if os.name == 'nt' else r == ROOT))
    return out


def _encoders(gpu_probe=True):
    """{encoder: works} by a 0.2 s test encode each (hevc_nvenc comes from vf doctor's own test)."""
    if not shutil.which('ffmpeg'):
        return None, {}
    ver = _run(['ffmpeg', '-version'])[1].splitlines()
    ver = ver[0].replace('ffmpeg version ', '').split(' Copyright')[0] if ver else '?'
    res = {}
    for e in (('h264_nvenc',) if gpu_probe else ()) + ('libx264',):
        rc, _ = _run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=c=black:s=256x256:d=0.2', '-c:v', e,
                      '-f', 'null', '-'], timeout=30)
        res[e] = rc == 0
    return ver, res


def _sensors():
    try:
        from .thermal import read
        return {k: round(v[0]) for k, v in read().items()}
    except Exception:
        return {}


# ------------------------------------------------------------------ AI folders
def _venv_py(base, k):
    for rel in (('Scripts', 'python.exe'), ('bin', 'python')):
        p = os.path.join(base, 'tools', 'envs', k, *rel)
        if os.path.exists(p):
            return p
    return None


def _ai_root_info(d):
    venvs = {k: bool(_venv_py(d, k)) for k in VENVS}
    hf = os.path.join(d, 'models', 'hf')
    models = sorted(x for x in os.listdir(hf) if not x.startswith('.')) if os.path.isdir(hf) else []
    return dict(path=d, venvs=venvs, models=models, has_models=os.path.isdir(hf))


def _looks_like_root(d):
    return os.path.isdir(os.path.join(d, 'tools', 'envs')) or os.path.isdir(os.path.join(d, 'models', 'hf'))


def _fixed_drives():
    """Roots of fixed local disks (no network, removable or optical drives)."""
    if os.name == 'nt':
        import ctypes
        out = []
        for c in 'CDEFGHIJKLMNOPQRSTUVWXYZ':
            r = f'{c}:\\'
            if os.path.exists(r) and ctypes.windll.kernel32.GetDriveTypeW(r) == 3:   # DRIVE_FIXED
                out.append(r)
        return out
    return [d for d in ('/', '/mnt', '/data', '/srv', '/opt') if os.path.isdir(d)]


def _is_link(entry):
    try:
        if entry.is_symlink():
            return True
        if os.name == 'nt':
            st = entry.stat(follow_symlinks=False)
            return bool(getattr(st, 'st_file_attributes', 0) & 0x400)   # reparse point: junction, cloud placeholder
    except OSError:
        return True
    return False


def search_ai_roots(cap_s=20.0, deep=False):
    """Folders that hold tools/envs/<venv> or models/hf. Likely places first (depth 2 under each), then fixed drive
    roots (depth 2, or 4 with deep). Never follows links/junctions; skips system, cloud-sync and hidden folders."""
    t0 = time.time()
    near = [os.environ.get('VF_AI_ROOT'), os.path.dirname(ROOT),
            os.path.expanduser('~'), os.environ.get('LOCALAPPDATA')]
    starts = [(d, 2) for d in near if d] + [(d, 4 if deep else 2) for d in _fixed_drives()]
    found, seen, looked, timed_out, searched = [], set(), 0, False, []
    for start, depth in starts:
        start = os.path.normpath(start)
        if not os.path.isdir(start) or os.path.normcase(start) in (os.path.normcase(x) for x in searched):
            continue
        searched.append(start)
        queue = [(start, 0)]
        while queue:
            if time.time() - t0 > cap_s:
                timed_out = True
                break
            d, lvl = queue.pop(0)
            key = os.path.normcase(d)
            if key in seen:
                continue
            seen.add(key)
            looked += 1
            if _looks_like_root(d):
                if not any(os.path.normcase(f['path']) == key for f in found):
                    found.append(_ai_root_info(d))
                continue
            if lvl >= depth:
                continue
            try:
                with os.scandir(d) as it:
                    subs = [e.path for e in it if e.is_dir(follow_symlinks=False) and not _is_link(e)
                            and e.name.lower() not in SKIP and not e.name.startswith(('.', '$'))
                            and not any(c in e.name.lower() for c in CLOUD)]
            except OSError:
                continue
            queue += [(x, lvl + 1) for x in sorted(subs)]
        if timed_out:
            break
    return dict(found=found, searched=searched, folders_looked=looked, seconds=round(time.time() - t0, 1),
                timed_out=timed_out)


# ------------------------------------------------------------------ what it can do
# feature, venvs, VRAM GB, RAM GB (total), what it uses. Measured on an RTX 4060 8 GB laptop
# (CLAUDE.md "AI stages", docs/lab-notes/model_research.md); other cards are untested. A card up to 2 GB under the VRAM need is
# 'partial' (it may spill into system RAM and run several times slower).
NEEDS = [
    ('Keyframes (Z-Image)', ['gen'], 8, 16, 'Z-Image-Turbo INT8, ~7 GB VRAM peak'),
    ('AI clips (Kandinsky 6, default)', ['gen'], 8, 16, 'sampling capped at 6.9 GB VRAM, ~1.3 min per clip'),
    ('AI clips (LTX-2.5)', ['talk'], 4, 16, '~2 GB VRAM peak, ~47 s per clip'),
    ('AI clips (Wan2.2 A14B)', ['talk'], 8, 32, 'int8 experts, ~5 min per clip'),
    ('Talking shots (InfiniteTalk)', ['talk'], 6, 16, '~3.3-5 GB VRAM, 9 GB RAM working set, ~7-8 min per window'),
    ('Voices (Chatterbox)', ['tts'], 4, 8, 'Chatterbox + faster-whisper word check'),
    ('Directed voices (act + judge)', ['tts', 'voice', 'judge'], 8, 16, 'the judge peaks ~6.7 GB VRAM'),
    ('Cast lock (FLUX.2 Klein)', ['gen'], 8, 32, 'a new prompt needs 20 GB free RAM to encode'),
    ('Music (ACE-Step, optional)', ['music'], 6, 16, 'optional'),
    ('AI clips (FastWan, CPU engine)', ['gen'], 0, 16, 'gen: {engine: fastwan}, ~2.5 min per 2 s clip on 4 AMX threads'),
]
CPU_OK = ('Voices (Chatterbox)', 'AI clips (FastWan, CPU engine)')   # also run without an NVIDIA GPU (slowly)


def capabilities(m, doc):
    """[{feature, status yes|partial|no, why, fix}] from the scan and the doctor rows."""
    ok = {r['what']: r['status'] == 'ok' for r in doc}
    nv = [g for g in m['gpus'] if g['vendor'] == 'NVIDIA' and g.get('vram_gb')]
    vram = max((g['vram_gb'] for g in nv), default=0)
    ram = m['ram_gb'] or 0
    win = os.name == 'nt'
    core = all(r['status'] != 'FAIL' for r in doc if r['tier'] == 'core')
    rows = []

    def row(feature, status, why, fix=''):
        rows.append(dict(feature=feature, status=status, why=why, fix='' if status == 'yes' else fix))

    row('Render (compositor + encode)', 'yes' if core else 'no',
        'Python, ffmpeg and the core libraries are in place' if core else 'a core part is missing',
        'vf doctor shows the missing part and its fix')
    gpu_c = core and ok.get('import cupy', False) and bool(nv)
    row('GPU compositing (fast renders)', 'yes' if gpu_c else 'no',
        f'{nv[0]["name"]} + CuPy' if gpu_c else ('no NVIDIA GPU: renders run on the CPU (~70x slower)' if not nv
                                                 else 'CuPy is not installed'),
        'pip install -e ".[gpu]"' if nv else 'an NVIDIA card is needed for GPU compositing')
    nvenc = ok.get('NVENC encoder') or m['encoders'].get('h264_nvenc')
    untested = any(r['what'] == 'NVENC encoder' and 'not tested' in r['detail'] for r in doc)
    row('Hardware video encode (NVENC)', 'yes' if nvenc else 'partial' if untested else 'no',
        'NVENC test encode worked' if nvenc else 'not tested: a GPU job is running' if untested else
        'NVENC test encode failed: x264/x265 on the CPU are used instead (automatic)',
        'run vf setup again when the job ends' if untested else 'needs an NVIDIA GPU and an ffmpeg built with NVENC')
    for feature, venvs, need_v, need_r, uses in NEEDS:
        miss = [k for k in venvs if not ok.get(f'{k} venv', False)]
        if feature in CPU_OK and (not nv or not win):
            row(feature, 'no' if miss else 'partial',
                f'venv not found: {", ".join(miss)}' if miss else f'on the CPU (slow): {uses}',
                'a CPU venv: docs/setup.md "CPU only"' if miss else 'an NVIDIA GPU is faster')
        elif not win:
            row(feature, 'no', 'the GPU AI venvs and tools are Windows builds',
                'run it on a Windows NVIDIA machine' + ('' if sys.platform == 'darwin' else
                                                         ' (CPU voices and fastwan clips work here)'))
        elif not nv:
            row(feature, 'no', 'needs an NVIDIA GPU', f'an NVIDIA card with {need_v}+ GB VRAM')
        elif vram < need_v - 2:
            row(feature, 'no', f'{vram:g} GB VRAM; needs {need_v}+ GB', 'a card with more VRAM')
        elif miss:
            row(feature, 'no', f'venv not found: {", ".join(miss)}',
                'setup/install.ps1; or point VF_AI_ROOT at the folder that has it (vf setup lists the ones it found)')
        elif vram < need_v:
            row(feature, 'partial', f'{vram:g} GB VRAM, {need_v} GB measured: may spill to RAM and run slowly',
                'expect slow steps; smaller sizes help (gen.size)')
        elif ram and ram < need_r * 0.9:   # a 32 GB machine reports ~31.3 GB
            row(feature, 'partial', f'{ram:.0f} GB RAM; {need_r}+ GB measured', 'close other apps while it runs')
        else:
            row(feature, 'yes', uses)
    t = m['sensors']
    off = os.environ.get('VF_THERMAL', '1') == '0'   # vf config set VF_THERMAL 0 --force
    row('Background jobs (thermal guard)', 'yes' if t or off else 'partial',
        ('reads ' + ', '.join(f'{k} {v} C' for k, v in t.items())) if t else
        'no temperature sensor readable; the guard is off (VF_THERMAL=0), builds run' if off else
        'no temperature sensor readable: builds and --detach jobs are refused (fail closed)',
        ('the AMD/NVIDIA drivers, or LibreHardwareMonitor with its web server (port 8085)' if win else
         ('psutil and /sys/class/thermal read nothing here (many VMs expose none)' if sys.platform.startswith('linux')
          else 'no CPU sensor reader on macOS yet') + '; CPU-only work: vf config set VF_THERMAL 0 --force'))
    return rows


_PY = ('Scripts', 'python.exe') if os.name == 'nt' else ('bin', 'python')
DERIVED = [('VF_GEN_PYTHON', ('tools', 'envs', 'gen') + _PY),
           ('VF_TTS_PYTHON', ('tools', 'envs', 'tts') + _PY),
           ('VF_HF_HOME', ('models', 'hf')), ('VF_RIFE', ('tools', 'rife')), ('VF_ESRGAN', ('tools', 'esrgan'))]


def suggestions(m, search, tier=None):
    """[{name, current, value, why, also}] safe settings only. Never thermal limits, the watermark or caches.
    tier: the hw.Tier of this machine; a tier above gpu8 suggests its larger VRAM cap per model process."""
    from .config import DEFAULT_AI_ROOT
    out = []
    cur_ai = os.environ.get('VF_AI_ROOT', DEFAULT_AI_ROOT)
    found = (search or {}).get('found') or []
    score = lambda f: sum(f['venvs'].values()) + (2 if f['has_models'] else 0)
    if found:
        here = next((f for f in found if os.path.normcase(os.path.normpath(f['path'])) ==
                     os.path.normcase(os.path.normpath(cur_ai))), None)
        best = sorted(found, key=score, reverse=True)
        if (here is None or score(here) < score(best[0])) and (len(best) == 1 or score(best[0]) > score(best[1])):
            real = {'VF_GEN_PYTHON': _venv_py(best[0]['path'], 'gen'), 'VF_TTS_PYTHON': _venv_py(best[0]['path'], 'tts')}
            also = [f'{n} follows: {real.get(n) or os.path.join(best[0]["path"], *rel)}' for n, rel in DERIVED
                    if n not in os.environ]
            out.append(dict(name='VF_AI_ROOT', current=cur_ai, value=best[0]['path'], also=also,
                            why=f"holds {sum(best[0]['venvs'].values())} venv(s)"
                                + (' and models/hf' if best[0]['has_models'] else '')))
    nv = [g['vram_gb'] for g in m['gpus'] if g['vendor'] == 'NVIDIA' and g.get('vram_gb')]
    cap = os.environ.get('VF_PROC_VRAM_GB', '7.2')
    if nv and max(nv) < 8:
        v = f'{max(2.0, round(max(nv) - 0.8, 1)):g}'
        if v != cap:
            out.append(dict(name='VF_PROC_VRAM_GB', current=cap, value=v, also=[],
                            why=f'{max(nv):g} GB card: a cap under the card size makes overflow an error instead of a '
                                'slow spill into RAM (the 7.2 default was measured on 8 GB; untested on this card)'))
    elif tier is not None and tier.name not in ('cpu', 'gpu8') and cap == '7.2' and tier.proc_vram_gb > 7.2:
        out.append(dict(name='VF_PROC_VRAM_GB', current=cap, value=f'{tier.proc_vram_gb:g}', also=[],
                        why=f'tier {tier.name}: a {tier.proc_vram_gb:g} GB cap lets a model process use the bigger '
                            'card and still turns overflow into an error (vf doctor shows the tier)'))
    return out


def download(sets, log=print):
    """Fetch the given vf/gen/fetch_models.py sets in the gen venv. Returns its exit code."""
    from .venvs import python
    py = python('gen')
    if not py or not os.path.exists(py):
        from . import ui
        raise ui.UsageError(f'the gen venv is not there ({py}): run setup/install.ps1 first (docs/setup.md step 3)')
    log(f"downloading: {', '.join(sets)} (into VF_HF_HOME; already downloaded files are skipped)")
    return subprocess.run([py, '-m', 'vf.gen.fetch_models', *sets], cwd=ROOT, creationflags=NW).returncode


# ------------------------------------------------------------------ scan
def scan(search=True, deep=False, log=None):
    say = log or (lambda *_: None)
    from .runner import doctor_rows
    from .status import busy
    running = busy()
    steps = ['machine', 'graphics', 'disks', 'ffmpeg encoders', 'temperature sensors', 'installed parts'] + \
        (['AI folders (up to 20 s)'] if search else [])
    n = len(steps)
    step = lambda i: say(f'progress setup {i}/{n} {steps[i - 1]}')
    step(1)
    cpu, cores = _cpu()
    ram, ram_free = _ram()
    m = dict(os=f'{platform.system()} {platform.release()}', os_detail=platform.platform(), cpu=cpu, cores=cores,
             ram_gb=round(ram, 1) if ram else None, ram_free_gb=round(ram_free, 1) if ram_free else None,
             python=f'{platform.python_version()} {sys.executable}', busy=running)
    step(2)
    m['gpus'] = _gpus()
    step(3)
    m['disks'] = _disks()
    step(4)
    m['ffmpeg'], m['encoders'] = _encoders(gpu_probe=not running)
    step(5)
    m['sensors'] = _sensors()
    step(6)
    doc, verdict = doctor_rows(gpu_probe=not running)
    s = None
    if search:
        step(7)
        s = search_ai_roots(deep=deep)
    from . import hw
    try:   # the hardware tier never stops the scan (a bad VF_TIER in the environment is reported, as in vf doctor)
        t, t_err = hw.tier(p=hw.probe(m['gpus'], m['ram_gb'], cores)), None
    except Exception as e:
        t, t_err = None, f'{type(e).__name__}: {e}'
    res = dict(when=time.time(), machine=m, search=s, doctor=doc, ready=verdict,
               can=capabilities(m, doc), suggest=suggestions(m, s, t),
               tier=dict(t.as_dict(), implies=hw.lines(t), next=hw.next_up(t), next_adds=hw.unlocks(t),
                         download=hw.downloads(t), offer=hw.offer(t)) if t else dict(error=t_err))
    try:
        os.makedirs(os.path.dirname(LAST), exist_ok=True)
        with open(LAST + '.tmp', 'w', encoding='utf-8') as f:
            json.dump(res, f, indent=1)
        os.replace(LAST + '.tmp', LAST)
    except OSError:
        pass
    return res


def apply(sugg):
    """Save suggestions through vf config's checks; keep vf.config.json.bak. Returns [{name, value, error, note}]."""
    from . import config
    d = config.load_file()
    done = []
    for s in sugg:
        err = config.validate(s['name'], s['value'])
        note = None
        if err is None and s['name'] in config._FROM_ENV:
            note = f"the environment sets {s['name']}={os.environ[s['name']]}, which wins over the file: unset it there"
        if err is None:
            d[s['name']] = s['value']
        done.append(dict(name=s['name'], value=s['value'], error=err, note=note))
    if any(x['error'] is None for x in done):
        if os.path.exists(config.path()) and not os.path.exists(config.path() + '.bak'):   # keep the first original
            shutil.copyfile(config.path(), config.path() + '.bak')
        config._save(d)
    return done


# ------------------------------------------------------------------ CLI


def main(argv):
    import argparse
    from . import ui
    ap = argparse.ArgumentParser(prog='vf setup', description=ui.COMMANDS['setup'][0], epilog=ui.examples('setup'),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--apply', action='store_true', help='save the suggested settings (vf config, same checks)')
    ap.add_argument('--last', action='store_true', help='with --apply: use the last scan (cache/setup.json), no new scan')
    ap.add_argument('--json', action='store_true', help='machine-readable output')
    ap.add_argument('--no-search', action='store_true', help='skip the AI-folder search (hardware and installs only)')
    ap.add_argument('--deep', action='store_true', help='search further down under drive roots (depth 4, still 20 s max)')
    ap.add_argument('--download', action='store_true',
                    help="fetch this hardware tier's video models now (else they download on first use); no scan")
    ap.add_argument('--bigger', action='store_true',
                    help="with --download: also the next tier's larger models (vf doctor lists them)")
    a = ap.parse_args(argv)
    if a.last and not a.apply:
        raise ui.UsageError('--last goes with --apply (vf setup --apply --last)')
    if a.bigger and not a.download:
        raise ui.UsageError('--bigger goes with --download (vf setup --download --bigger)')
    if a.download:
        from . import hw
        try:
            t = hw.tier()
        except ValueError as e:   # a bad VF_TIER / tier: value is the user's to fix
            raise ui.UsageError(f'hardware tier: {e} (vf config set VF_TIER auto)')
        sets = hw.downloads(t, bigger=a.bigger)
        if a.bigger and not hw.offer(t):
            ui.info(f'tier {t.name}: the next tier adds no models to download')
        ui.info(f"tier {t.name}: {', '.join(f'{x} ({hw.FETCH[x]})' for x in sets)}")
        if a.bigger and t.slow:
            ui.warn(f'{t.ram_gb:g} GB RAM: the Wan2.2 A14B paths were measured with 32 GB and may run slowly here')
        return 1 if download(sets) else 0
    if a.last:
        try:
            res = json.load(open(LAST, encoding='utf-8'))
        except (OSError, ValueError):
            raise ui.UsageError('no earlier scan in cache/setup.json: run vf setup first')
        if time.time() - res.get('when', 0) > 24 * 3600:
            raise ui.UsageError('the last scan is over a day old: run vf setup --apply to scan again')
    elif a.json:
        res = scan(search=not a.no_search, deep=a.deep, log=lambda s: print(s, file=sys.stderr, flush=True))
    else:
        n = 6 + (not a.no_search)
        with ui.progress(n, 'scan') as adv:
            seen = []

            def prog(s):
                if seen:
                    adv(1, note=s.split(' ', 3)[-1])
                seen.append(s)
            res = scan(search=not a.no_search, deep=a.deep, log=prog)
            adv(1, note='done')
    applied = apply(res['suggest']) if a.apply and res['suggest'] else []
    if a.json:
        res['applied'] = applied
        print(json.dumps(res, indent=1))
        return 0 if all(x['error'] is None for x in applied) else 1
    m = res['machine']
    gpu = '; '.join(g['name'] + (f" {g['vram_gb']:g} GB" if g.get('vram_gb') else '') for g in m['gpus']) or 'none found'
    ui.table(['', ''], [('OS', m['os']), ('CPU', f"{m['cpu']} ({m['cores']} threads)"),
                        ('RAM', f"{m['ram_gb']} GB" + (f", {m['ram_free_gb']} GB free" if m['ram_free_gb'] else '')),
                        ('GPU', gpu),
                        ('Disk', ', '.join(f"{d['path']} {d['free_gb']} GB free" + (' (repo)' if d['repo'] else '')
                                           for d in m['disks'])),
                        ('ffmpeg', (m['ffmpeg'] or 'not found') + ('  works: ' + ', '.join(
                            k for k, v in m['encoders'].items() if v) if m['encoders'] else '')),
                        ('Python', m['python']),
                        ('Sensors', ', '.join(f'{k} {v} C' for k, v in m['sensors'].items()) or 'none readable')],
             title='This machine')
    if m.get('busy'):
        ui.warn(f"a GPU job is running ({', '.join(m['busy'])}): GPU tests skipped")
    s = res['search']
    if s is not None:
        rows = [(f['path'], ', '.join(k for k, v in f['venvs'].items() if v) or '-',
                 f"{len(f['models'])} model folder(s)" if f['has_models'] else '-') for f in s['found']]
        if rows:
            ui.table(['AI folder', 'venvs', 'models/hf'], rows, title='AI folders found')
        ui.info(f"AI folders: looked in {s['folders_looked']} folders under {', '.join(s['searched'])} "
                f"in {s['seconds']} s" + (' (stopped at 20 s: --deep or a narrower VF_AI_ROOT)' if s['timed_out'] else '')
                + ('' if rows else '; none found'))
    print()
    print('What this machine can do')
    groups = []   # rows with the same verdict, reason and fix print once (e.g. every AI stage on a non-Windows box)
    for c in res['can']:
        if groups and (groups[-1][0]['status'], groups[-1][0]['why'], groups[-1][0]['fix']) == (c['status'], c['why'], c['fix']):
            groups[-1].append(c)
        else:
            groups.append([c])
    for g in groups:
        c = g[0]
        names = ', '.join(x['feature'] for x in g)
        ui.mark_line(c['status'], f"{names}  ({c['why']})")
        if c['fix']:
            print(f"       fix: {c['fix']}")
    t = res.get('tier')
    if t and t.get('error'):
        print()
        ui.mark_line('partial', f"Hardware tier: could not be read ({t['error']}); check VF_TIER (vf config get VF_TIER)")
    elif t:   # an old cache/setup.json (--last) has no tier
        print()
        print(f"Hardware tier: {t['name']}" + (f"  ({t['source']}; the probe says {t['detected']})"
                                                if t['source'] != 'probe' else ''))
        for x in ([t['note']] if t['note'] else []) + t['implies']:
            print(f'  {x}')
        print('  the models download on first use; vf setup --download fetches them now')
        if t['offer']:
            print(f"  bigger tier {t['next']} also uses: {', '.join(t['offer'])} "
                  f"(only on request: vf setup --download --bigger)")
    print()
    if res['suggest']:
        print('Suggested settings')
        for x in res['suggest']:
            print(f"  {x['name']}: {x['current']} -> {x['value']}  ({x['why']})")
            for t in x.get('also') or []:
                print(f'       {t}')
        for x in applied:
            if x['error']:
                ui.warn(f"{x['name']} not saved: {x['error']}")
            else:
                ui.ok(f"saved {x['name']} = {x['value']}  (vf.config.json; the file before the first --apply is vf.config.json.bak)")
            if x['note']:
                ui.warn(x['note'])
        if applied:
            ui.info('new vf commands use it; a running vf gui picks it up on its next action')
        else:
            ui.next_step('vf setup --apply --last  saves these')
    else:
        ui.ok('settings: nothing to change')
    yes = sum(c['status'] == 'yes' for c in res['can'])
    ui.info(f"{yes} of {len(res['can'])} features ready here")
    return 0 if all(x['error'] is None for x in applied) else 1
