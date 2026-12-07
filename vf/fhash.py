"""Content keys for files, the one cache root, legacy-key adoption, atomic writes and per-key locks (2026-12-07).

Cache keys used to hash a file input as (absolute path, size, mtime): moving the repo, a drive-letter case change, a git
checkout of archived takes, copying the cache or rewriting identical bytes all changed the key, so approved clips,
keyframes and voice takes were made again (and came out different). Keys now hash file CONTENT:

    content_hash(path)   blake2b-128 of the bytes; a folder = its sorted relative paths + each file's content hash.
                         A stat cache (sqlite, <cache>/_fhash.sqlite3, shared by every process and venv) maps
                         (path, size, mtime_ns, inode) -> hash, so a hit costs one os.stat + one lookup.

Legacy keys: every keyed cache looks up the new key first, then the key the old code would have made. A hit under
the old key is ADOPTED: adopt(old, new) hard-links the file (and its sidecars <stem>.*) under the new name - the
old path stays valid for yaml pins - and records an ALIAS new -> old path. legacy_abspath(new) returns the old path,
so a downstream legacy key (which hashed the input's absolute path) is reproduced exactly even though the input was
adopted under a new name. Nothing is regenerated. Adoptions are logged to <cache>/_adopted.log.
The alias is stored BEFORE the new name exists (table, else a <new>.legacy text file); if neither can be written the
new name is not made and adopt_or_old() hands back the old path to use as it is. A file inside an adopted folder
resolves through the folder's alias. Old entries are searched in CACHE_ROOT and in the old roots (legacy_roots():
<repo>/cache, where k6/k6fin/voicedir/talk/ink always lived, and VF_GLOBAL_CACHE as the old memo read it).
To retire the legacy layer later: delete the legacy lookups (vf/memo_legacy.py, the *_legacy functions in k6,
voicedir, talk and cast, inktext's old key); the content keys stand on their own.

Standard library only: the AI venvs import vf.memo, which imports this.
"""
import contextlib, glob, hashlib, json, os, shutil, sqlite3, threading, time, uuid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ------------------------------------------------------------------ the one cache root
def _resolve_root(v=None):
    """VF_GLOBAL_CACHE (default `cache` in the repo). A relative value is relative to the REPO folder, not the working
    directory (the config default `.\\cache` used to land wherever a command ran)."""
    v = v if v is not None else os.environ.get('VF_GLOBAL_CACHE') or 'cache'
    if os.sep == '/' and '\\' in v and not os.path.isabs(v):
        v = v.replace('\\', '/')   # `.\cache` from a Windows config file
    if not os.path.isabs(v):
        v = os.path.join(ROOT, v)
    return os.path.normpath(v)


CACHE_ROOT = _resolve_root()


def cache_root():
    return CACHE_ROOT


def cache_dir(*parts):
    """<cache root>/<parts> (not created)."""
    return os.path.join(CACHE_ROOT, *parts)


def set_cache_root(path):
    """Tests and tools: point every cache at another folder (closes the stat-cache connection)."""
    global CACHE_ROOT
    CACHE_ROOT = os.path.normpath(os.path.abspath(path))
    _DB.update(conn=None, pid=None, path=None)
    _MEM.clear()


# ------------------------------------------------------------------ where the OLD code kept its caches
# Before 2026-12-07 the caches did not share one root: k6, k6fin, voicedir, talk, check, ink and the gen worker's
# default lived in <repo>/cache; memo (and cast, which uses memo's tier) used VF_GLOBAL_CACHE as given, a relative
# value meaning the WORKING directory. Legacy lookups search these too and adopt what they find into CACHE_ROOT.
LEGACY_ROOTS = None   # None = computed (legacy_roots); tests set a list (never the real cache/)


def legacy_roots():
    """Old cache roots other than CACHE_ROOT that exist: <repo>/cache and VF_GLOBAL_CACHE seen from the cwd."""
    if LEGACY_ROOTS is not None:
        cand = list(LEGACY_ROOTS)
    else:
        cand = [os.path.join(ROOT, 'cache')]
        v = os.environ.get('VF_GLOBAL_CACHE')
        if v:
            cand.append(os.path.abspath(v))
    out, seen = [], {os.path.normcase(CACHE_ROOT)}
    for c in cand:
        n = os.path.normcase(os.path.normpath(os.path.abspath(c)))
        if n not in seen and os.path.isdir(c):
            seen.add(n)
            out.append(os.path.normpath(os.path.abspath(c)))
    return out


def find_legacy(*parts):
    """First existing <root>/<parts> over CACHE_ROOT, then the old roots; None when there is none."""
    for r in [CACHE_ROOT] + legacy_roots():
        p = os.path.join(r, *parts)
        if os.path.exists(p):
            return p
    return None


def legacy_candidates(path):
    """`path` (under CACHE_ROOT) and the same relative path under every old root (existing or not)."""
    out = [path]
    try:
        rel = os.path.relpath(path, CACHE_ROOT)
    except ValueError:
        return out
    if rel.startswith('..'):
        return out
    return out + [os.path.join(r, rel) for r in legacy_roots()]


# ------------------------------------------------------------------ stat cache (sqlite)
_DB = dict(conn=None, pid=None, path=None)
_DBLOCK = threading.RLock()
_MEM = {}          # normcase(abspath) -> ((size, mtime_ns, ino), hash): this process's view
RACY_S = 2.0       # a file modified this recently is hashed every time (it may still be written in the same tick)


def _db():
    """One connection per process (re-opened after a fork); None when sqlite is unusable (everything still works,
    hashes are just recomputed)."""
    path = os.path.join(CACHE_ROOT, '_fhash.sqlite3')
    if _DB['conn'] is not None and _DB['pid'] == os.getpid() and _DB['path'] == path:
        return _DB['conn']
    try:
        os.makedirs(CACHE_ROOT, exist_ok=True)
        c = sqlite3.connect(path, timeout=60, check_same_thread=False, isolation_level=None)
        c.execute('PRAGMA busy_timeout=60000')
        try:
            c.execute('PRAGMA journal_mode=WAL')
        except sqlite3.Error:
            pass
        c.execute('CREATE TABLE IF NOT EXISTS stat(path TEXT PRIMARY KEY, size INTEGER, mtime_ns INTEGER, '
                  'ino INTEGER, hash TEXT)')
        c.execute('CREATE TABLE IF NOT EXISTS alias(path TEXT PRIMARY KEY, legacy TEXT, made REAL)')
    except sqlite3.Error:
        c = None
    _DB.update(conn=c, pid=os.getpid(), path=path)
    return c


def _q(sql, args=(), write=False, tries=5):
    """Run one statement; retries on a locked database. Returns rows (read) or None."""
    for i in range(tries):
        with _DBLOCK:
            c = _db()
            if c is None:
                return None
            try:
                cur = c.execute(sql, args)
                return None if write else cur.fetchall()
            except sqlite3.OperationalError:
                if i == tries - 1:
                    raise
        time.sleep(0.2 * (i + 1))


def _norm(p):
    return os.path.normcase(os.path.abspath(p))


def _hash_bytes(p):
    h = hashlib.blake2b(digest_size=16)
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def file_hash(p, st=None):
    """Content hash of one file (stat-cached)."""
    st = st or os.stat(p)
    n = _norm(p)
    sig = (st.st_size, st.st_mtime_ns, st.st_ino or 0)
    m = _MEM.get(n)
    if m is not None and m[0] == sig:
        return m[1]
    try:
        r = _q('SELECT size, mtime_ns, ino, hash FROM stat WHERE path=?', (n,))
    except sqlite3.Error:
        r = None
    if r and tuple(r[0][:3]) == sig:
        _MEM[n] = (sig, r[0][3])
        return r[0][3]
    h = _hash_bytes(p)
    st2 = os.stat(p)
    if (st2.st_size, st2.st_mtime_ns, st2.st_ino or 0) == sig and time.time() - st.st_mtime > RACY_S:
        _MEM[n] = (sig, h)
        try:
            _q('INSERT OR REPLACE INTO stat(path, size, mtime_ns, ino, hash) VALUES (?,?,?,?,?)', (n,) + sig + (h,),
               write=True)
        except sqlite3.Error:
            pass
    return h


def content_hash(p):
    """'f:<hash>' for a file, 'd:<hash>' for a folder (sorted '/'-relative paths + content hashes). The path itself is
    not part of it."""
    if os.path.isdir(p):
        h = hashlib.blake2b(digest_size=16)
        for root, dirs, files in os.walk(p):
            dirs.sort()
            for f in sorted(files):
                q = os.path.join(root, f)
                rel = os.path.relpath(q, p).replace(os.sep, '/')
                h.update(f'{rel}\0{file_hash(q)}\n'.encode())
        return 'd:' + h.hexdigest()
    return 'f:' + file_hash(p)


# ------------------------------------------------------------------ legacy aliases + adoption
LEGACY_SUFFIX = '.legacy'   # <new>.legacy: a text file naming the old path, written when the alias table can't be


def _alias_of(a):
    """The stored old path of exactly `a` (alias table, else the <a>.legacy sidecar), or None."""
    try:
        r = _q('SELECT legacy FROM alias WHERE path=?', (os.path.normcase(a),))
    except sqlite3.Error:
        r = None
    if r:
        return r[0][0]
    side = a + LEGACY_SUFFIX
    if os.path.isfile(side):
        try:
            v = open(side, encoding='utf-8').read().strip()
            return v or None
        except OSError:
            return None
    return None


def legacy_abspath(p):
    """The absolute path the OLD key code saw for this file: its own, unless it was adopted from an old cache path.
    A file inside an adopted folder (a memo_file('/') output) resolves through the folder's alias."""
    a = os.path.abspath(p)
    r = _alias_of(a)
    if r:
        return r
    root = os.path.normcase(CACHE_ROOT)
    d, rel = a, []
    while True:   # parents inside the cache root only (a few lookups, on legacy-key paths only)
        d, tail = os.path.split(d)
        if not tail or not os.path.normcase(d).startswith(root + os.sep):
            return a
        rel.insert(0, tail)
        r = _alias_of(d)
        if r:
            return os.path.join(r, *rel)


def legacy_fh(p):
    """The old k6/voicedir/talk file key: 'abspath|size|int(mtime)' (frozen; old path through the alias table)."""
    st = os.stat(p)
    return f'{legacy_abspath(p)}|{st.st_size}|{int(st.st_mtime)}'


def _alias(new, old_legacy):
    """Record new -> old path. True when it is stored (alias table, else a <new>.legacy sidecar file)."""
    try:
        if _db() is not None:
            _q('INSERT OR REPLACE INTO alias(path, legacy, made) VALUES (?,?,?)',
               (os.path.normcase(os.path.abspath(new)), old_legacy, time.time()), write=True)
            return True
    except sqlite3.Error:
        pass
    try:
        atomic_write_bytes(os.path.abspath(new) + LEGACY_SUFFIX, old_legacy.encode('utf-8'))
        return True
    except OSError:
        return False


def _link_or_copy(src, dst):
    tmp = tmp_name(dst)
    try:
        os.link(src, tmp)
    except OSError:
        shutil.copy2(src, tmp)   # no hard links on this volume: a copy keeps size + mtime
    os.replace(tmp, dst)


def _log(msg, log):
    try:
        with open(os.path.join(CACHE_ROOT, '_adopted.log'), 'a', encoding='utf-8') as f:
            f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + msg + '\n')
    except OSError:
        pass
    if log:
        log(msg)


def _sidecars(old):
    """Files that travel with `old`: <stem>.* next to it (e.g. clip.mp4.qc.json, clip.mouth.json)."""
    d, b = os.path.split(old)
    stem = os.path.splitext(b)[0] if '.' in b else b
    out = []
    for q in glob.glob(os.path.join(glob.escape(d), glob.escape(stem) + '.*')):
        n = os.path.basename(q)
        if q == old or n.endswith(('.tmp', '.part.mp4', '.lock', LEGACY_SUFFIX)) or '.tmp.' in n or os.path.isdir(q):
            continue
        out.append((q, n[len(stem):]))
    return stem, out


def adopt(old, new, log=print, what='cache'):
    """Make the legacy entry `old` reachable as `new` without regenerating it: hard link (copy if the volume has no
    links, e.g. an old root on another drive) of the file or of every file in a folder, its sidecars too, plus an
    alias new -> old for legacy keys further down the chain. The alias is stored FIRST: when it can't be (neither in
    the table nor as a <new>.legacy file) `new` is not created and OSError is raised - callers then use `old` as it
    is (a new name without its alias would break every downstream legacy key for good). The old path keeps working.
    Returns new."""
    if os.path.exists(new):
        return new
    os.makedirs(os.path.dirname(new) or '.', exist_ok=True)
    old_legacy = legacy_abspath(old)
    if not _alias(new, old_legacy):
        raise OSError(f'adopt: cannot record the alias of {new}')
    try:
        if os.path.isdir(old):
            tmp = tmp_name(new)
            for root, _, files in os.walk(old):
                for f in files:
                    q = os.path.join(root, f)
                    t = os.path.join(tmp, os.path.relpath(q, old))
                    os.makedirs(os.path.dirname(t), exist_ok=True)
                    try:
                        os.link(q, t)
                    except OSError:
                        shutil.copy2(q, t)
            os.makedirs(tmp, exist_ok=True)
            try:
                os.replace(tmp, new)
            except OSError:
                shutil.rmtree(tmp, ignore_errors=True)
                if not os.path.exists(new):
                    raise
        else:
            _link_or_copy(old, new)
    except BaseException:
        if not os.path.exists(new):
            _unalias(new)
        raise
    if not os.path.isdir(old):
        stem, side = _sidecars(old)
        nstem = os.path.splitext(os.path.basename(new))[0] if '.' in os.path.basename(new) else os.path.basename(new)
        for q, rest in side:
            t = os.path.join(os.path.dirname(new), nstem + rest)
            if not os.path.exists(t):
                try:
                    if _alias(t, legacy_abspath(q)):
                        _link_or_copy(q, t)
                except OSError:
                    pass   # a sidecar (qc report, mouth track) is remade cheaply; the media itself is adopted
    _log(f'{what}: kept {_short(old)} as {os.path.basename(new)} (old key; nothing regenerated)', log)
    return new


def adopt_or_old(old, new, log=print, what='cache'):
    """adopt(), but on any I/O error the OLD path itself (it exists and its legacy keys are its own): never a
    regeneration because a link or the alias could not be written."""
    try:
        return adopt(old, new, log=log, what=what)
    except OSError as e:
        _log(f'{what}: could not adopt {_short(old)} ({type(e).__name__}: {e}); using it where it is', log)
        return old


def _unalias(new):
    a = os.path.abspath(new)
    try:
        _q('DELETE FROM alias WHERE path=?', (os.path.normcase(a),), write=True)
    except sqlite3.Error:
        pass
    _rm(a + LEGACY_SUFFIX)


def _short(p):
    try:
        return os.path.relpath(p, CACHE_ROOT)
    except ValueError:
        return p


# ------------------------------------------------------------------ atomic writes
def tmp_name(path):
    """A temporary name next to `path`, unique per process, thread and call (out.<pid>.tmp collided between threads)."""
    return f'{path}.{os.getpid()}t{threading.get_ident() % 100000}r{uuid.uuid4().hex[:6]}.tmp'


def atomic_write_bytes(path, data):
    tmp = tmp_name(path)
    try:
        with open(tmp, 'wb') as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        _rm(tmp)
        raise
    return path


def atomic_write_json(path, obj, **kw):
    """json.dump to a temporary file, then os.replace: a crash never leaves a half-written JSON behind."""
    kw.setdefault('indent', 1)
    return atomic_write_bytes(path, json.dumps(obj, **kw).encode('utf-8'))


def atomic_copy(src, dst):
    """Copy to a temporary name, then os.replace: `dst` is either the old file, or the whole new one."""
    tmp = tmp_name(dst)
    try:
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    except BaseException:
        _rm(tmp)
        raise
    return dst


def _rm(p):
    try:
        os.remove(p)
    except OSError:
        pass


# ------------------------------------------------------------------ per-key lock (threads + processes)
_TLOCKS = {}
_TLOCKS_LOCK = threading.Lock()


@contextlib.contextmanager
def key_lock(name, timeout=None, log=None):
    """Exclusive lock for one cache key across threads and processes (OS file lock: released by the OS when a holder
    dies, so there are no stale locks). The second writer waits, then finds the first one's result.
    timeout (s, default VF_MEMO_LOCK_WAIT or 4 h): after that it goes on WITHOUT the lock (never hangs a build)."""
    timeout = float(os.environ.get('VF_MEMO_LOCK_WAIT', 4 * 3600)) if timeout is None else timeout
    h = hashlib.blake2b(_norm(name).encode(), digest_size=12).hexdigest()
    with _TLOCKS_LOCK:
        tl = _TLOCKS.setdefault(h, threading.Lock())
    t0 = time.time()
    if not tl.acquire(timeout=timeout):
        yield False
        return
    try:
        d = os.path.join(CACHE_ROOT, '.locks')
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, h + '.lock')
        fd = os.open(p, os.O_RDWR | os.O_CREAT, 0o666)
        got, said = False, False
        try:
            while True:
                try:
                    _flock(fd)
                    got = True
                    break
                except OSError:
                    if time.time() - t0 > timeout:
                        break
                    if log and not said and time.time() - t0 > 5:
                        log(f'  cache: waiting for another process making the same entry ({os.path.basename(name)})')
                        said = True
                    time.sleep(0.1)
            yield got
        finally:   # the lock file is never removed: on POSIX a waiter that opened it before an unlink would lock
            if got:  # the orphaned inode while a newcomer locks a fresh file (two holders of one key)
                _funlock(fd)
            os.close(fd)
    finally:
        tl.release()


if os.name == 'nt':
    import msvcrt

    def _flock(fd):
        os.lseek(fd, 0, 0)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)

    def _funlock(fd):
        os.lseek(fd, 0, 0)
        try:
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
else:
    import fcntl

    def _flock(fd):
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _funlock(fd):
        fcntl.flock(fd, fcntl.LOCK_UN)
