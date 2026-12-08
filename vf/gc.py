"""Cache garbage collection: every re-roll, version bump and finishing change leaves its superseded outputs (clips,
finishes, stamps) in the cache; gc moves the ones no recent build used out of it.

    python -m vf gc            dry run: what would go, and how much
    python -m vf gc --apply    move it to the Recycle Bin (never a permanent delete)

Every run of an episode records the cache files it read or wrote in a usage manifest (vf/manifests.py:
<cache>/manifests/<episode id>/<run>.json, written progressively, finalized by a successful build). Safety rules
(removing a shot or swapping a pick must not bin approved clips, and a crashed build's new clips must survive the next
episode's build):
  - only the folders in GC_DIRS (written by the build process itself). Folders the gen worker writes (t2i keyframes,
    i2v, depth_maps, say, embeddings) and hand-made assets are never collected;
  - a file is KEPT when it was used within the grace period (VF_GC_DAYS, default 30 days): it is in any manifest of
    any episode written within it, or it was itself written within it. Beyond that, the newest successful build of
    every episode (per format) and a newer partial (crashed) run keep theirs too;
  - every episode that ever built is known from its manifests (series kept outside series/, nested
    intro/outro episodes); <episode>/.vfcache/manifest.json (written by every build) counts too;
  - any path written in an episode's or series' yaml files is kept (absolute Windows or POSIX paths, and relative ones
    resolved against the yaml's folder, its series folder and the repo);
  - manifests (v4) name cache files relative to the cache root, so a moved repo or cache keeps its protection; an
    older (absolute) manifest naming a path outside the current cache root and its episode blocks the run;
  - an episode with AI shots but no manifest at all blocks the whole run (its files would look unused); nothing runs
    while another build is live or another process holds the GPU lock;
  - removal = Recycle Bin, after checking the bin has room (Windows deletes over-quota files for good). If it hasn't,
    files are moved to videoforge/_trash/<date>/ instead.
Each build runs it automatically at the end (build.py), so regeneration cleans up after itself.
"""
import glob, json, os, re, shutil, time

from . import fhash, manifests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = fhash.CACHE_ROOT
# build-process writers only (memo qualname folders + vf/k6.py's own). _resmoke: removed tool, no producer left.
GC_DIRS = ('k6', 'k6fin', '_stamp', '_lock', '_swing', '_erase', '_erase_plate', '_retex', '_repair', '_analyze',
           'retime', 'upscale_clip', '_resmoke', '_face_tone', '_measure_extra')
STRAY = re.compile(r'(\.[\w-]+\.tmp(\.\w+)?|\.part\.mp4)$')  # crashed-run leftovers anywhere in GC_DIRS


def grace_s():
    try:
        return max(0.0, float(os.environ.get('VF_GC_DAYS', 30))) * 86400
    except ValueError:
        return 30 * 86400.0


def _norm(p):
    return os.path.normcase(os.path.abspath(p))


def _episodes():
    """episode.yaml files under series/ at any depth (nested intro/outro episodes too)."""
    return sorted(glob.glob(os.path.join(glob.escape(ROOT), 'series', '**', 'episode.yaml'), recursive=True))


_WIN_ABS = re.compile(r'^[A-Za-z]:[\\/]')


def _candidates(s, bases):
    """Absolute paths a yaml string may name (normcased)."""
    s = s.strip().strip('"\'')
    if not s or len(s) > 400 or '\n' in s or not ('/' in s or '\\' in s) or '://' in s:
        return []
    if _WIN_ABS.match(s):
        return [_norm(s)] if os.name == 'nt' else [s]
    if os.name != 'nt':
        s = s.replace('\\', '/')
    if os.path.isabs(s):
        return [_norm(s)]
    return [_norm(os.path.join(b, s)) for b in bases]


def _strings(x, out):
    if isinstance(x, str):
        out.append(x)
    elif isinstance(x, dict):
        for k, v in x.items():
            _strings(k, out)
            _strings(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _strings(v, out)
    return out


def _yaml_paths(yamls=None):
    """Paths pinned in yaml files (gen.image, video src, ...): absolute Windows/POSIX, or relative to the yaml's folder,
    its parent (the series folder), the repo or the cache root (picks.yaml src/raw of a pinned take)."""
    keep = set()
    if yamls is None:
        yamls = glob.glob(os.path.join(glob.escape(ROOT), 'series', '**', '*.yaml'), recursive=True)
    for y in yamls:
        try:
            txt = open(y, encoding='utf-8', errors='ignore').read()
        except OSError:
            continue
        try:
            import yaml
            strs = _strings(yaml.safe_load(txt), [])
        except Exception:   # not valid yaml: every path-looking token
            strs = re.findall(r'[^\s\'",{}\[\]]+', txt)
        base = os.path.dirname(os.path.abspath(y))
        for s in strs:
            for c in _candidates(s, (base, os.path.dirname(base), ROOT, fhash.CACHE_ROOT)):
                keep.add(c)
    return keep


def _project_manifest(ep):
    """<episode>/.vfcache/manifest.json (written by build.py) as a final manifest, or None."""
    mp = os.path.join(ep, '.vfcache', 'manifest.json')
    if not os.path.exists(mp):
        return None
    m = json.load(open(mp, encoding='utf-8'))
    paths = [x for v in m.values() if isinstance(v, list) for x in v]
    return dict(_v=m.get('_v'), episode=ep, written=os.path.getmtime(mp), final=True, label='_project_manifest',
                paths=paths, _file=None)


def _has_gen(y):
    try:
        return bool(re.search(r'^\s*gen:', open(y, encoding='utf-8', errors='ignore').read(), re.M))
    except OSError:
        return False


def plan(log=print, now=None):
    """-> (junk [(path, bytes)], reason-if-refused or None). Also sets plan.stale = manifest files safe to prune."""
    plan.stale = []
    now = time.time() if now is None else now
    grace = grace_s()
    CACHE = fhash.CACHE_ROOT
    if not any(os.path.isdir(os.path.join(CACHE, d)) and os.listdir(os.path.join(CACHE, d)) for d in GC_DIRS):
        return [], None   # nothing collectable exists (a fresh clone): no need to judge any episode
    why = _live_build()
    if why:
        return [], why
    manifests.flush()   # this process's own run so far
    eps = {}
    for m in manifests.load_all():
        if m.get('episode'):
            eps.setdefault(_norm(m['episode']), []).append(m)
    roots = {_norm(os.path.dirname(y)): os.path.dirname(y) for y in _episodes()}
    for n, lst in eps.items():
        roots.setdefault(n, lst[0]['episode'])
    for n, ep in sorted(roots.items()):
        try:
            lm = _project_manifest(ep)
        except (OSError, ValueError):
            lm = None
        y = os.path.join(ep, 'episode.yaml')
        if lm is not None and (lm.get('_v') or 0) < 2 and _has_gen(y) and n not in eps:
            # v1 manifests list only render segments: trusting one would recycle every AI clip of that episode
            return [], f'{_rel(ep)} has an old-format manifest: rebuild it once first'
        if lm is not None:
            eps.setdefault(n, []).append(lm)
        if n not in eps and _has_gen(y):
            return [], f'{_rel(ep)} has AI shots but no manifest yet: build it once first'
    keep, newest, foreign = set(), 0.0, []
    for n, lst in eps.items():
        finals = [m for m in lst if m.get('final')]
        last_final = max((m['written'] for m in finals), default=0.0)
        latest = {}
        for m in finals:
            if m['written'] >= latest.get(m.get('label'), {'written': -1})['written']:
                latest[m.get('label')] = m
        for m in lst:
            newest = max(newest, m['written'])
            if (m['written'] >= now - grace or any(m is x for x in latest.values())
                    or (not m.get('final') and m['written'] >= last_final)):
                paths, unknown = manifests.entries(m)
                if unknown:
                    foreign.append((m, unknown))
                keep |= {_norm(x) for x in paths}
            elif m.get('_file'):
                plan.stale.append(m['_file'])
    if foreign:   # absolute paths outside the current cache root: what they protect here is unknown -> do nothing
        m, unknown = foreign[0]
        where = _rel(m['_file']) if m.get('_file') else os.path.join(_rel(m['episode']), '.vfcache', 'manifest.json')
        return [], (f'{len(foreign)} manifest(s) name cache files outside the current cache root {CACHE} (e.g. '
                    f'{unknown[0]} in {where}): the repo or the cache moved, or VF_GLOBAL_CACHE changed, so gc '
                    f'cannot tell which files they protect. Rebuild those episodes (every format), then remove the old '
                    f'manifests named here, or point VF_GLOBAL_CACHE back')
    yamls = set(glob.glob(os.path.join(glob.escape(ROOT), 'series', '**', '*.yaml'), recursive=True))
    for ep in roots.values():
        yamls |= set(glob.glob(os.path.join(glob.escape(ep), '**', '*.yaml'), recursive=True))
        yamls |= set(glob.glob(os.path.join(glob.escape(os.path.dirname(ep)), '*.yaml')))
    keep |= _yaml_paths(sorted(yamls))
    junk = []

    def recent(t):
        return t >= now - grace or t >= newest - 5

    def consider(p):
        n = _norm(p)
        try:
            st = os.stat(p)
        except OSError:
            return
        if STRAY.search(p):   # before the keep test: <kept>.part.mp4 / <kept>.<pid>...tmp.mp4 are not sidecars
            if st.st_mtime < now - 3600:
                junk.append((p, st.st_size))   # crash leftovers after 1 h
            return
        if n in keep or any(n.startswith(k + '.') for k in _prefixes(n, keep)):
            return  # kept, or a sidecar (<file>.qc.json ...) of a kept file
        if recent(st.st_mtime):
            return  # used/written within the grace period, or after the newest manifest (a build in progress)
        junk.append((p, st.st_size))
    for d in GC_DIRS:
        base = os.path.join(CACHE, d)
        if not os.path.isdir(base):
            continue
        for e in os.scandir(base):
            if e.is_dir():  # memo_file('/') outputs are folders: one unit
                if _norm(e.path) not in keep and not recent(os.path.getmtime(e.path)):
                    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(e.path) for f in fs)
                    junk.append((e.path, size))
            else:
                consider(e.path)
    for n in eps:  # project tier: shot segments / mixes no recent build of this episode uses
        d = os.path.join(roots.get(n, n), '.vfcache')
        for r, _, fs in os.walk(d):
            for f in fs:
                p = os.path.join(r, f)
                if f == 'manifest.json' or f.endswith('.npy') or f.endswith('.pkl'):
                    continue  # small memo values: cheap to keep, costly to recompute
                consider(p)
    return junk, None


def _rel(p):
    try:
        return os.path.relpath(p, ROOT)
    except ValueError:
        return p


def _prefixes(n, keep):
    """kept paths that n could be a sidecar of (n = kept + '.something'): check by stripping extensions."""
    out, q = [], n
    while True:
        q2, ext = os.path.splitext(q)
        if not ext:
            return out
        if q2 in keep:
            out.append(q2)
        q = q2


def _bin_room(drive):
    """Bytes the drive's Recycle Bin can still take, or None if unknown."""
    try:
        import ctypes, winreg
        from ctypes import wintypes
        buf = ctypes.create_unicode_buffer(64)
        if not ctypes.windll.kernel32.GetVolumeNameForVolumeMountPointW(drive + '\\', buf, 64):
            return None
        guid = re.search(r'\{[^}]+\}', buf.value).group(0)
        k = winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                           rf'Software\Microsoft\Windows\CurrentVersion\Explorer\BitBucket\Volume\{guid}')
        cap = winreg.QueryValueEx(k, 'MaxCapacity')[0] * 2**20
        nuke = winreg.QueryValueEx(k, 'NukeOnDelete')[0]
        if nuke:
            return 0

        class Q(ctypes.Structure):
            _fields_ = [('cbSize', wintypes.DWORD), ('i64Size', ctypes.c_longlong), ('i64NumItems', ctypes.c_longlong)]
        q = Q()
        q.cbSize = ctypes.sizeof(Q)
        if ctypes.windll.shell32.SHQueryRecycleBinW(drive + '\\', ctypes.byref(q)) != 0:
            return None
        return cap - q.i64Size
    except Exception:
        return None


def _recycle(paths):
    """Send to the Recycle Bin (undoable). Returns True on success."""
    import ctypes
    from ctypes import wintypes

    class SHFILEOPSTRUCTW(ctypes.Structure):
        _fields_ = [('hwnd', wintypes.HWND), ('wFunc', ctypes.c_uint), ('pFrom', wintypes.LPCWSTR),
                    ('pTo', wintypes.LPCWSTR), ('fFlags', ctypes.c_ushort), ('fAnyOperationsAborted', wintypes.BOOL),
                    ('hNameMappings', ctypes.c_void_p), ('lpszProgressTitle', wintypes.LPCWSTR)]
    FO_DELETE, FOF_SILENT, FOF_NOCONFIRMATION, FOF_ALLOWUNDO, FOF_NOERRORUI = 3, 4, 16, 64, 1024
    op = SHFILEOPSTRUCTW(wFunc=FO_DELETE, pFrom=''.join(os.path.abspath(p) + '\0' for p in paths) + '\0',
                         fFlags=FOF_SILENT | FOF_NOCONFIRMATION | FOF_ALLOWUNDO | FOF_NOERRORUI)
    rc = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
    return rc == 0 and not op.fAnyOperationsAborted


def _live_build():
    """Why gc must not run now (another build or GPU job is live: its new files are in no manifest yet), or None."""
    from .gpulock import owner, _alive
    from .procid import builds_dir
    for b in glob.glob(os.path.join(builds_dir(), '*.json')):  # other builds running: their new files are unlisted
        try:
            r = json.load(open(b))
            if int(r['pid']) != os.getpid() and _alive(int(r['pid']), r.get('since')):
                return f'another build is running (pid {r["pid"]})'
            if int(r['pid']) != os.getpid():
                os.remove(b)  # dead build's registration
        except (OSError, ValueError, KeyError):
            pass
    o = owner()
    if o and int(o.get('pid', -1)) != os.getpid() and _alive(int(o.get('pid', -1)), o.get('since')):
        return f'GPU lock held by pid {o.get("pid")} ({o.get("what")}): a build is running'
    return None


def collect(apply=False, log=print, quiet=False):
    junk, why = plan(log)
    if apply and not why:
        for f in getattr(plan, 'stale', []):   # manifests past the grace period that protect nothing any more
            try:
                os.remove(f)
            except OSError:
                pass
    if why:
        log(f'gc: skipped - {why}')
        return -1
    total = sum(b for _, b in junk)
    if not junk:
        if not quiet:
            log('gc: nothing to remove')
        return 0
    if not apply:
        by = {}
        for p, b in junk:
            try:
                d = os.path.relpath(p, fhash.CACHE_ROOT).split(os.sep)
                k = os.sep.join(['cache'] + d[:1]) if d[0] != '..' else os.sep.join(_rel(p).split(os.sep)[:4])
            except ValueError:
                k = os.path.dirname(p)
            by[k] = (by.get(k, (0, 0))[0] + 1, by.get(k, (0, 0))[1] + b)
        for k, (n, b) in sorted(by.items(), key=lambda x: -x[1][1]):
            log(f'  {k:40s} {n:5d} file(s) {b / 2**30:7.2f} GB')
        to = 'the Recycle Bin' if os.name == 'nt' else os.path.join(ROOT, '_trash')
        log(f'gc: {len(junk)} unused file(s), {total / 2**30:.2f} GB (dry run; --apply moves them to {to})')
        return total
    why = _live_build()   # again just before moving: a build that started while gc was planning may use these files
    if why:
        log(f'gc: skipped - {why}')
        return -1
    room = _bin_room(os.path.splitdrive(ROOT)[0]) if os.name == 'nt' else None
    paths = [p for p, _ in junk]
    if os.name == 'nt' and room is not None and room > total * 1.1 and _recycle(paths):
        left = [p for p in paths if os.path.exists(p)]
        log(f'gc: moved {len(paths) - len(left)} unused file(s), {total / 2**30:.2f} GB to the Recycle Bin'
            + (f' ({len(left)} in use, kept)' if left else ''))
        return total
    dst = os.path.join(ROOT, '_trash', time.strftime('%Y%m%d_%H%M%S'))
    moved = 0
    for p in paths:  # bin full / unknown / not Windows: same-drive move, nothing deleted
        r = _rel(p)
        q = os.path.join(dst, r if not os.path.isabs(r) and not r.startswith('..') else
                         os.path.splitdrive(os.path.abspath(p))[1].lstrip('\\/'))
        os.makedirs(os.path.dirname(q), exist_ok=True)
        try:
            shutil.move(p, q)
            moved += 1
        except OSError:
            pass
    why = ('Recycle Bin has no room for' if os.name == 'nt' and room is not None and room <= total * 1.1 else
           'could not use the Recycle Bin for' if os.name == 'nt' else 'no Recycle Bin on this system for')
    log(f'gc: {why} {total / 2**30:.2f} GB: moved {moved} unused file(s) to {dst} instead '
        f'(nothing deleted; delete that folder when sure)')
    return total
