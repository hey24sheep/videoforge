"""Usage manifests: which cache files each run of an episode read or wrote (vf/gc.py keeps them).

Every process that sets an episode (memo.set_project) records the cache paths it touches (memo.touch) in
<cache>/manifests/<episode id>/<run id>.json. The file is written PROGRESSIVELY (every FLUSH_S seconds of activity and
at exit), so a build that crashes still leaves a partial manifest that protects what it made; a successful build
FINALIZES it with its label (format, preview). Every manifest names its episode folder, so gc knows every episode
that ever built, wherever it lives (private series outside series/, nested intro/outro episodes).

Standard library only (the AI venvs import vf.memo).
"""
import atexit, hashlib, json, os, threading, time, uuid

from . import fhash

FLUSH_S = 20.0
VERSION = 4   # v4 (2026-12-07): entries relative to the cache root ('@cache/...') or the episode ('@ep/...')
_L = threading.RLock()
_RUN = dict(root=None, id=None, paths=set(), started=0.0, last=0.0, dirty=False)


def episode_id(root):
    return hashlib.blake2b(os.path.normcase(os.path.abspath(root)).encode(), digest_size=8).hexdigest()


def folder():
    return fhash.cache_dir('manifests')


def begin(root):
    """Start recording for episode folder `root` (no-op when it is already the current one)."""
    root = os.path.abspath(root)
    with _L:
        if _RUN['root'] == root:
            return
        flush()
        _RUN.update(root=root, id=time.strftime('%Y%m%d_%H%M%S_') + f'{os.getpid()}_{uuid.uuid4().hex[:6]}',
                    paths=set(), started=time.time(), last=time.time(), dirty=False)


def note(p):
    with _L:
        if _RUN['root'] is None:
            return
        if p not in _RUN['paths']:
            _RUN['paths'].add(p)
            _RUN['dirty'] = True
        if _RUN['dirty'] and time.time() - _RUN['last'] > FLUSH_S:
            flush()


def _under(a, base):
    """'/'-relative path of absolute `a` inside `base`, or None."""
    if not base:
        return None
    nb = os.path.normcase(os.path.normpath(os.path.abspath(base)))
    if os.path.normcase(a).startswith(nb + os.sep):
        return a[len(nb) + 1:].replace(os.sep, '/')
    return None


def to_entry(p, root):
    """A path as stored in a v4 manifest: '@cache/<rel>' under the cache root, '@ep/<rel>' under the episode folder,
    else absolute. A moved repo or cache then still resolves to the right files."""
    a = os.path.normpath(os.path.abspath(p))
    for tag, base in (('@cache/', fhash.CACHE_ROOT), ('@ep/', root)):
        r = _under(a, base)
        if r is not None:
            return tag + r
    return a


def _map(x, m):
    """An absolute path of an older manifest -> where that file is now: under the manifest's own cache_root -> the
    current cache root; under the recorded pre-move cache root / repo (vf/fhash.recorded_roots) -> the current ones."""
    cr = m.get('cache_root')
    if cr:
        y = fhash._swap_prefix(x, ((cr, fhash.CACHE_ROOT),))
        if y != x:
            return y
    return fhash.to_current(x)


def entries(m):
    """-> (absolute paths, unknown entries) of a manifest. v4: '@cache/' resolves against the CURRENT cache root,
    '@ep/' against the manifest's episode; an absolute v4 entry was outside both when written (not a cache file).
    Older manifests hold absolute paths only: they are mapped through the recorded old repo/cache folders (a moved
    repo or cache). One still outside the current cache root, its episode folder and the old cache roots
    (fhash.legacy_roots, never collected) is UNKNOWN: gc can't tell which current file it protects."""
    ep = m.get('episode') or ''
    out, unknown = [], []
    v4 = (m.get('_v') or 0) >= 4
    for x in m.get('paths') or []:
        if not isinstance(x, str):
            continue
        if x.startswith('@cache/'):
            out.append(os.path.join(fhash.CACHE_ROOT, *x[7:].split('/')))
        elif x.startswith('@ep/'):
            out.append(os.path.join(ep, *x[4:].split('/')))
        elif v4:
            out.append(x)
        else:
            y = _map(x, m)
            out.append(y)
            a = os.path.normpath(os.path.abspath(y))
            if all(_under(a, b) is None for b in [fhash.CACHE_ROOT, ep] + fhash.legacy_roots()):
                unknown.append(x)
    return out, unknown


def _path(root, rid):
    return os.path.join(folder(), episode_id(root), rid + '.json')


def flush(final=False, label=None, extra=()):
    """Write the current run's manifest (partial unless final)."""
    with _L:
        root = _RUN['root']
        if root is None or (not _RUN['dirty'] and not final and not extra):
            return None
        paths = set(_RUN['paths']) | {os.path.abspath(x) for x in extra}
        p = _path(root, _RUN['id'] + (f'_{label}' if final and label else ''))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        try:
            fhash.atomic_write_json(p, dict(_v=VERSION, episode=root, cache_root=fhash.CACHE_ROOT,
                                            started=_RUN['started'], written=time.time(), final=bool(final),
                                            label=label, pid=os.getpid(),
                                            paths=sorted({to_entry(x, root) for x in paths})), indent=0)
        except OSError:
            return None
        if final:   # the final manifest holds every path of the partial one: drop it (manifests add up otherwise)
            try:
                os.remove(_path(root, _RUN['id']))
            except OSError:
                pass
        _RUN['last'] = time.time()
        _RUN['dirty'] = False
        return p


def finalize(root, label, paths):
    """A successful build: one final manifest per label (format [+ _preview]) holding every path it used."""
    with _L:
        if _RUN['root'] != os.path.abspath(root):
            begin(root)
        return flush(final=True, label=label, extra=paths)


def load_all():
    """Every manifest on disk -> [dict(+ _file)] (unreadable ones skipped)."""
    out = []
    base = folder()
    if not os.path.isdir(base):
        return out
    for d in os.scandir(base):
        if not d.is_dir():
            continue
        for f in os.scandir(d.path):
            if not f.name.endswith('.json'):
                continue
            try:
                m = json.load(open(f.path, encoding='utf-8'))
                if isinstance(m.get('episode'), str):   # an episode of a moved repo: where it is now
                    m['episode'] = fhash.to_current(m['episode'])
                m['_file'] = f.path
                m.setdefault('written', os.path.getmtime(f.path))
                out.append(m)
            except (OSError, ValueError):
                pass
    return out


atexit.register(flush)
