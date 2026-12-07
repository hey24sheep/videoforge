"""Content keys for files, the one cache root, atomic writes and per-key locks.

Cache keys hash a file input by its CONTENT, never by its path, size or mtime: moving the repo, copying the cache, a
git checkout of archived takes or rewriting identical bytes keeps every key.

    content_hash(path)   blake2b-128 of the bytes; a folder = its sorted relative paths + each file's content hash.
                         A stat cache (sqlite, <cache>/_fhash.sqlite3, shared by every process and venv, rebuildable)
                         maps (path, size, mtime_ns, inode) -> hash, so a hit costs one os.stat + one lookup.

Standard library only: the AI venvs import vf.memo, which imports this.
"""
import contextlib, hashlib, json, os, shutil, sqlite3, threading, time, uuid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ------------------------------------------------------------------ the one cache root
def _resolve_root(v=None):
    """VF_GLOBAL_CACHE (default `cache` in the repo). A relative value is relative to the REPO folder, not the working
    directory, so a config value such as `.\\cache` names one folder wherever a command runs."""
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


# ------------------------------------------------------------------ atomic writes
def tmp_name(path):
    """A temporary name next to `path`, unique per process, thread and call (a per-process name collides between
    threads)."""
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
# One lock FILE for every key (<cache>/.locks/keys.lock): each key locks one byte of it, at an offset from the key's
# hash (byte-range locks: fcntl on POSIX, msvcrt on Windows). The file count stays at one (a file per key would grow forever);
# two keys only share a byte on a 31-bit hash collision. The file is opened once per process and never closed: POSIX
# drops ALL of a process's locks on a file when any descriptor of it is closed. Never removed (a waiter that opened it
# before an unlink would lock the orphaned inode while a newcomer locks a fresh file).
LOCK_FILE = 'keys.lock'
_LFD = {}
_LFD_LOCK = threading.Lock()


def _lock_fd():
    p = os.path.join(CACHE_ROOT, '.locks', LOCK_FILE)
    with _LFD_LOCK:
        k = (os.getpid(), p)
        if k not in _LFD:
            os.makedirs(os.path.dirname(p), exist_ok=True)
            _LFD[k] = os.open(p, os.O_RDWR | os.O_CREAT | getattr(os, 'O_BINARY', 0), 0o666)
        return _LFD[k]


@contextlib.contextmanager
def key_lock(name, timeout=None, log=None):
    """Exclusive lock for one cache key across threads and processes (OS byte-range lock: released by the OS when a
    holder dies, so there are no stale locks). The second writer waits, then finds the first one's result.
    timeout (s, default VF_MEMO_LOCK_WAIT or 4 h): after that it goes on WITHOUT the lock (never hangs a build).
    Not re-entrant: one thread must not take the same key twice."""
    timeout = float(os.environ.get('VF_MEMO_LOCK_WAIT', 4 * 3600)) if timeout is None else timeout
    h = hashlib.blake2b(_norm(name).encode(), digest_size=12).hexdigest()
    off = int(h[:8], 16) & 0x7fffffff
    with _TLOCKS_LOCK:
        tl = _TLOCKS.setdefault(h, threading.Lock())
    t0 = time.time()
    if not tl.acquire(timeout=timeout):
        yield False
        return
    try:
        fd = _lock_fd()
        got, said = False, False
        while True:
            try:
                _flock(fd, off)
                got = True
                break
            except OSError:
                if time.time() - t0 > timeout:
                    break
                if log and not said and time.time() - t0 > 5:
                    log(f'  cache: waiting for another process making the same entry ({os.path.basename(name)})')
                    said = True
                time.sleep(0.1)
        try:
            yield got
        finally:
            if got:
                _funlock(fd, off)
    finally:
        tl.release()


if os.name == 'nt':
    import msvcrt
    _SEEK = threading.Lock()   # lseek + locking must not interleave between threads (one shared descriptor)

    def _flock(fd, off):
        with _SEEK:
            os.lseek(fd, off, 0)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)

    def _funlock(fd, off):
        with _SEEK:
            os.lseek(fd, off, 0)
            try:
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
else:
    import fcntl

    def _flock(fd, off):
        fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB, 1, off, 0)

    def _funlock(fd, off):
        fcntl.lockf(fd, fcntl.LOCK_UN, 1, off, 0)
