"""Three-tier memoisation: if a function's code and inputs didn't change, its output didn't either.

    @memo('mem')      in-process LRU only (per-frame helpers: text bitmaps, resized sprites, gradients)
    @memo('project')  on disk inside the episode folder (.vfcache): shot segments, audio stems, layouts
    @memo('global')   on disk shared by every series/episode (videoforge/cache): AI clips, upscales, mattes,
                      TTS lines, key art — anything whose inputs (prompt, seed, model, source file) recur

Key = BLAKE2(function qualname + NORMALISED source (no comments, docstrings or blank lines) of the function and of
            every videoforge function it reaches (module constants holding absolute paths left out) + fingerprint of
            the arguments, bound by name, an argument equal to its default left out).
            Arrays hash by content; existing file/dir paths hash by CONTENT (vf/fhash.py: stat-cached, the path is not
            part of it); numbers by value (1 == 1.0); sets sorted; dicts/lists recursively.

Old keys (path + mtime, raw source, until 2026-12-07) stay reachable: on a miss the key the old code made is computed
(vf/memo_legacy.py, frozen) and a hit there is adopted under the new key (hard link + alias, vf/fhash.adopt).

Functions that produce FILES use @memo_file(tier, suffix): the decorator passes `out=<cache path>` and returns
that path; the call is skipped when the path already exists for the same key. Writes are atomic (unique tmp +
rename), so a crashed run never leaves a half-written cache entry, and a per-key lock makes a second writer of the
same key (thread or process) wait for the first and reuse its result.
"""
import functools, hashlib, inspect, math, os, pickle, re, sys, types, threading
from collections import OrderedDict
import numpy as np

from . import fhash, manifests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GLOBAL_DIR = fhash.CACHE_ROOT   # informational: tier_dir() reads fhash.CACHE_ROOT (one cache root for every module)
_project = {'dir': None}
_mem = OrderedDict()
_MEM_MAX = 512
_lock = threading.Lock()
STATS = {'hit': 0, 'miss': 0, 'adopted': 0}
# Every disk-cache path this process read or wrote. vf/manifests.py records them per run (progressively) and vf/gc.py
# keeps what any recent run used (2026-11-03: superseded takes/finishes/stamps were never removed and grew to ~14 GB).
TOUCHED = set()


def touch(p):
    a = os.path.abspath(p)
    TOUCHED.add(a)
    manifests.note(a)
    return p


SALT = 'vf2'  # bump to invalidate every cache entry after a semantic change of this module (vf1 = vf/memo_legacy.py)


def set_project(path):
    """Episode folder: project-tier entries live in <path>/.vfcache. Also starts this run's usage manifest."""
    _project['dir'] = os.path.abspath(path)
    manifests.begin(_project['dir'])


def tier_dir(tier):
    if tier == 'global':
        d = fhash.CACHE_ROOT
    elif tier == 'project':
        if not _project['dir']:
            raise RuntimeError('memo: set_project() before using project-tier caches')
        d = os.path.join(_project['dir'], '.vfcache')
    else:
        raise ValueError(tier)
    os.makedirs(d, exist_ok=True)
    return d


# ------------------------------------------------------------------ code fingerprint
_code_h = {}
_src_h = {}


def _vf_module(m):
    f = getattr(m, '__file__', None)
    return bool(f) and os.path.abspath(f).startswith(os.path.join(ROOT, 'vf'))


def _is_vf_obj(o):
    return _vf_module(sys.modules.get(getattr(o, '__module__', None) or ''))


_ABS = re.compile(r'^(?:[A-Za-z]:[\\/]|\\\\|/)')   # C:\ or C:/, \\server, /posix


def _has_path(o, depth=0):
    """True when a constant holds an absolute filesystem path (FONT_DIRS = [r'C:\\Windows\\Fonts', <repo>/fonts]):
    such a value names WHERE things are, not what the code does, and a moved repo must not re-key every function
    that reads it (render segments)."""
    if isinstance(o, str):
        return bool(_ABS.match(o))
    if depth < 4 and isinstance(o, (list, tuple)):
        return any(_has_path(v, depth + 1) for v in o)
    if depth < 4 and isinstance(o, dict):
        return any(_has_path(k, depth + 1) or _has_path(v, depth + 1) for k, v in o.items())
    return False


def _const_repr(o):
    """repr of a module constant, or None when it isn't stable data (objects print their address) or names a
    location (an absolute path, see _has_path)."""
    if _has_path(o):
        return None
    if isinstance(o, (int, float, str, tuple, bool)):
        return repr(o)
    if isinstance(o, (dict, list)):
        r = repr(o)
        return None if ' at 0x' in r or len(r) > 20000 else r
    return None


def _module_by_name(name):
    """Import a vf module by absolute name; None when it can't be imported in this interpreter (e.g. a torch-only
    module seen from the render venv): the caller then hashes its file text, so the key stays deterministic."""
    m = sys.modules.get(name)
    if m is not None:
        return m
    try:
        import importlib
        return importlib.import_module(name)
    except Exception:
        return None


def _referenced_modules(c, g, fn_module):
    """vf modules a code object can reach: globals bound to modules + its own (function-local) imports.
    Only these are searched for `mod.attr` / `from .mod import attr` names. (The old walk searched EVERY loaded
    vf module for a matching name, so keys changed with whatever else happened to be imported.)"""
    import dis, importlib.util
    mods, files = [], []
    for name in c.co_names:
        o = g.get(name)
        if isinstance(o, types.ModuleType) and _vf_module(o):
            mods.append(o)
    pkg = fn_module.rpartition('.')[0] if fn_module else ''
    level = 0
    for ins in dis.get_instructions(c):
        if ins.opname == 'LOAD_CONST' and isinstance(ins.argval, int):
            level = ins.argval
        elif ins.opname == 'IMPORT_NAME':
            try:
                full = importlib.util.resolve_name('.' * level + ins.argval if level else ins.argval, pkg)
            except Exception:
                full = ins.argval
            level = 0
            if not (full == 'vf' or full.startswith('vf.')):
                continue
            m = _module_by_name(full)
            if m is not None and _vf_module(m):
                mods.append(m)
            elif m is None:
                files.append(os.path.join(ROOT, *full.split('.')) + '.py')
    return mods, files


def norm_source(src):
    """Source text without comments, docstrings, blank lines and trailing spaces (indentation kept): editing a comment
    or a docstring no longer re-runs code-hashed functions (render segments, mixes, upscales). Text based, so the
    result is the same on every Python version (ast.dump is not)."""
    import ast, io, textwrap, tokenize
    src = textwrap.dedent(src.replace('\r\n', '\n'))
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return src
    lines = src.split('\n')
    spans = []   # (line0, byte col0, line1, byte col1), lines 1-based, end exclusive
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)) and node.body:
            b = node.body[0]
            if isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant) and isinstance(b.value.value, str):
                spans.append((b.lineno, b.col_offset, b.end_lineno, b.end_col_offset))
    try:
        for t in tokenize.generate_tokens(io.StringIO(src).readline):
            if t.type == tokenize.COMMENT:
                ln = lines[t.start[0] - 1]
                spans.append((t.start[0], len(ln[:t.start[1]].encode()), t.end[0], len(ln[:t.end[1]].encode())))
    except (tokenize.TokenError, SyntaxError):
        pass
    bl = [ln.encode() for ln in lines]
    for l0, c0, l1, c1 in sorted(spans, reverse=True):   # later spans first: earlier offsets stay valid
        if l0 == l1:
            bl[l0 - 1] = bl[l0 - 1][:c0] + bl[l0 - 1][c1:]
        else:
            bl[l0 - 1] = bl[l0 - 1][:c0]
            for i in range(l0, l1 - 1):
                bl[i] = b''
            bl[l1 - 1] = bl[l1 - 1][c1:]
    return '\n'.join(x for x in (b.decode('utf-8', 'replace').rstrip() for b in bl) if x.strip())


def _src(o):
    k = id(o)
    if k not in _src_h:
        _src_h[k] = norm_source(inspect.getsource(o))
    return _src_h[k]


def _walk(fn, h, seen):
    if id(fn) in seen:
        return
    seen.add(id(fn))
    try:
        h.update(_src(fn).encode())
    except (OSError, TypeError):
        h.update(getattr(getattr(fn, '__code__', None), 'co_code', b''))
    co = getattr(fn, '__code__', None)
    if co is None:
        return
    g = getattr(fn, '__globals__', {})

    def visit(c):
        for name in c.co_names:
            o = g.get(name)
            if isinstance(o, types.ModuleType):
                continue  # attribute access is resolved below through the referenced modules
            o = getattr(o, '__wrapped__', o)
            if isinstance(o, types.FunctionType) and _is_vf_obj(o):
                _walk(o, h, seen)
            elif isinstance(o, type) and _is_vf_obj(o):
                try:
                    h.update(_src(o).encode())
                except (OSError, TypeError):
                    pass
            elif not name.startswith('_') and name in g:
                r = _const_repr(o)
                if r is not None:
                    h.update(f'{name}={r}'.encode())  # module constants it reads (incl. dicts such as PROFILES)
        for k in c.co_consts:
            if isinstance(k, types.CodeType):
                visit(k)
        mods, files = _referenced_modules(c, g, getattr(fn, '__module__', ''))
        for m in mods:  # module.attr and function-local `from .m import attr`
            for name in c.co_names:
                if name in m.__dict__:
                    o = getattr(m.__dict__[name], '__wrapped__', m.__dict__[name])
                    if isinstance(o, types.FunctionType) and _is_vf_obj(o):
                        _walk(o, h, seen)
        for p in files:
            if p not in seen:
                seen.add(p)
                try:
                    h.update(norm_source(open(p, encoding='utf-8', errors='replace').read()).encode())
                except OSError:
                    pass
    visit(co)


def code_hash(fn):
    k = id(fn)
    if k not in _code_h:
        h = hashlib.blake2b(digest_size=16)
        h.update(SALT.encode())
        _walk(fn, h, set())
        _code_h[k] = h.hexdigest()
    return _code_h[k]


# ------------------------------------------------------------------ argument fingerprint
def _num(x):
    """Numbers by value: 1, 1.0 and np.float32(1) give the same key; floats rounded to 9 places."""
    if isinstance(x, float):
        if not math.isfinite(x):
            return repr(x)
        r = round(x, 9)
        return str(int(r)) if r == int(r) and abs(r) < 2 ** 63 else repr(r)
    return str(int(x))


def fingerprint(x, h=None):
    top = h is None
    h = h or hashlib.blake2b(digest_size=16)
    if isinstance(x, np.generic) and not isinstance(x, (np.str_, np.bytes_)):
        x = x.item()   # numpy scalars by value (np.int64(3) printed its type into the key before)
    if isinstance(x, np.ndarray):
        h.update(f'nd{x.dtype}{x.shape}'.encode())
        h.update(np.ascontiguousarray(x).tobytes())
    elif hasattr(x, '__cuda_array_interface__'):
        import cupy as cp
        fingerprint(cp.asnumpy(x), h)
    elif isinstance(x, (str, os.PathLike)):
        s = os.fspath(x)
        if len(s) < 400 and (os.sep in s or '/' in s) and os.path.exists(s):
            h.update(b'c' + fhash.content_hash(s).encode())  # content, not location: a moved repo keeps its keys
        else:
            h.update(b's' + s.encode())
    elif isinstance(x, dict):
        h.update(f'd{len(x)}'.encode())
        for k in sorted(x, key=repr):
            h.update(repr(k).encode())
            fingerprint(x[k], h)
    elif isinstance(x, (set, frozenset)):
        h.update(f'S{len(x)}'.encode())
        for f in sorted(fingerprint(v) for v in x):   # hash-seed independent order
            h.update(f.encode())
    elif isinstance(x, (list, tuple)):
        h.update(f'l{len(x)}'.encode())
        for v in x:
            fingerprint(v, h)
    elif isinstance(x, bool) or x is None or isinstance(x, bytes):
        h.update(repr(x).encode())
    elif isinstance(x, (int, float)):
        h.update(b'n' + _num(x).encode())
    elif callable(x):
        h.update(code_hash(x).encode())
    else:
        h.update(repr(x).encode())
    return h.hexdigest() if top else h


_VERSIONS = {}
_KIND = {}   # unwrapped fn -> (tier, extensions or suffix) of its disk entries: lets key_for adopt legacy entries
_SIG = {}


def _code_part(fn):
    v = _VERSIONS.get(fn)
    if v is None:
        return code_hash(fn)
    return 'v:' + (v() if callable(v) else str(v))


def _is_default(v, d):
    """v equals the parameter's default (numbers by value; arrays and objects never count as equal)."""
    if d is inspect.Parameter.empty:
        return False
    if v is d:
        return True
    num = (int, float)
    if isinstance(v, num) and isinstance(d, num) and not isinstance(v, bool) and not isinstance(d, bool):
        return v == d
    if type(v) is not type(d) or not isinstance(v, (str, bytes, bool, tuple, list, dict)):
        return False
    try:
        return fingerprint(v) == fingerprint(d)
    except Exception:
        return False


def _canon(fn, args, kwargs):
    """Arguments bound to parameter names; an argument equal to its parameter's default is LEFT OUT: f(1), f(a=1)
    and f(1, b=2) (b's default) give one key, and adding a new optional parameter keeps every existing key
    (CLAUDE.md: omit unset optionals). Falls back to the raw (args, kwargs) when the call can't be bound."""
    kw = {k: v for k, v in kwargs.items() if not k.startswith('_')}
    try:
        sig = _SIG.get(fn)
        if sig is None:
            sig = _SIG[fn] = inspect.signature(fn)
        P = inspect.Parameter
        if any(p.kind == P.VAR_POSITIONAL for p in sig.parameters.values()):
            raise TypeError
        b = sig.bind_partial(*args, **kwargs)
        d = {}
        for name, v in b.arguments.items():
            prm = sig.parameters[name]
            if prm.kind == P.VAR_KEYWORD:
                d.update({k: x for k, x in v.items() if not k.startswith('_')})
            elif name != 'out' and not name.startswith('_') and not _is_default(v, prm.default):
                d[name] = v
        return ['bound', d]
    except (TypeError, ValueError):
        return [list(args), kw]


def _dflt_repr(v, depth=0):
    """Stable text of a parameter default: plain data by value; an absolute path, an object or a function by kind
    only (a location or an address must not re-key anything; paths are not content-hashed here)."""
    if v is None or isinstance(v, (bool, bytes)):
        return repr(v)
    if isinstance(v, str):
        return '<path>' if _ABS.match(v) else repr(v)
    if isinstance(v, (int, float)):
        return _num(v)
    if depth < 4 and isinstance(v, (list, tuple)):
        return '[' + ','.join(_dflt_repr(x, depth + 1) for x in v) + ']'
    if depth < 4 and isinstance(v, dict):
        return '{' + ','.join(f'{k!r}:{_dflt_repr(x, depth + 1)}' for k, x in sorted(v.items(), key=lambda t: repr(t[0]))) + '}'
    if isinstance(v, types.FunctionType):
        return 'fn:' + v.__qualname__
    return '<' + type(v).__qualname__ + '>'


def _defaults_part(fn, canon):
    """`version=` functions only: the defaults of the parameters the call left out. An omitted argument is not in the
    key, and their code is not hashed either, so without this a changed default (steps=6 -> 8) with no version bump
    served the old output. '' when nothing was left out (functions keyed on code see a changed default in the code)."""
    if fn not in _VERSIONS or canon[0] != 'bound':
        return ''
    P = inspect.Parameter
    try:
        sig = _SIG.get(fn) or inspect.signature(fn)
    except (TypeError, ValueError):
        return ''
    d = [f'{n}={_dflt_repr(p.default)}' for n, p in sig.parameters.items()
         if p.default is not P.empty and p.kind not in (P.VAR_POSITIONAL, P.VAR_KEYWORD)
         and n != 'out' and not n.startswith('_') and n not in canon[1]]
    return ('|dflt:' + ';'.join(d)) if d else ''


def new_key(fn, args, kwargs):
    """The content key alone (no legacy lookup)."""
    c = _canon(fn, args, kwargs)
    return hashlib.blake2b(f'{SALT}|{fn.__module__}.{fn.__qualname__}|{_code_part(fn)}{_defaults_part(fn, c)}|'
                           f'{fingerprint(c)}'.encode(), digest_size=16).hexdigest()


def legacy_key(fn, args, kwargs):
    """The key vf/memo.py made before 2026-12-07 (frozen algorithm)."""
    from . import memo_legacy
    return memo_legacy.key_for(fn, args, kwargs, _VERSIONS)


def _entries(fn, k, root=None):
    tier, exts = _KIND[fn]
    d = os.path.join(root if root else tier_dir(tier), fn.__qualname__)
    return [os.path.join(d, k + e) for e in exts]


_OLD_AT = {}   # new key -> an old entry in ANOTHER cache root that could not be adopted: read/returned where it is


def _adopt_legacy(fn, k, args, kwargs):
    """No entry under the new key: look for the old key's entry (this cache root, then, for the global tier, the old
    roots of vf/fhash.legacy_roots) and adopt it (hard link + alias). Returns the key to use: k, or the OLD key when
    its entry is in this cache root but could not be adopted (it is then read where it is - never regenerated). An
    entry in another root that could not be adopted is used where it is too (_OLD_AT[k]).
    Cheap: only runs on a miss; a miss of genuinely new work costs one stat-based legacy key + a few exists checks
    (twice when an old path had a drive letter: fhash.legacy_try)."""
    if fn not in _KIND or os.environ.get('VF_NO_CACHE') == '1':
        return k
    try:
        new = _entries(fn, k)
        if any(os.path.exists(p) for p in new):
            return k
        roots = [None] + (fhash.legacy_roots() if _KIND[fn][0] == 'global' else [])

        def look():
            lk = legacy_key(fn, args, kwargs)
            if lk == k:
                return None
            for r in roots:
                for o, n in zip(_entries(fn, lk, r), new):
                    if os.path.exists(o):
                        got = fhash.adopt_or_old(o, n, what=f'cache {fn.__qualname__}')
                        if got == n:
                            STATS['adopted'] += 1
                            return k
                        if r is None:
                            return lk   # same folder: the old name serves as the key
                        _OLD_AT[k] = o  # another root: use the old file itself
                        return k
            return None
        return fhash.legacy_try(look) or k
    except Exception as e:   # the legacy layer must never break a build: worst case is a regeneration
        print(f'  cache: legacy lookup for {fn.__qualname__} failed ({type(e).__name__}: {e})')
    return k


def key_for(fn, args, kwargs):
    """Keyword arguments named `_xxx` are passed through but NOT part of the key (context objects, progress
    callbacks, QC collectors): everything that decides the output must be a normal argument.
    Functions decorated with `version=` key on that explicit version instead of their code (AI generators: their
    loaders/speed code change often but must not throw away minutes of generated media; bump the version when
    the OUTPUT would change).
    For a disk-tier function an entry cached under the OLD key is adopted under this key before it returns, so callers
    that only test a path (gen/*.cached_path) find it too."""
    k = new_key(fn, args, kwargs)
    if fn in _KIND:
        k = _adopt_legacy(fn, k, args, kwargs)
    return k


# ------------------------------------------------------------------ decorators
def _mem_get(k):
    with _lock:
        if k in _mem:
            _mem.move_to_end(k)
            return True, _mem[k]
    return False, None


def _mem_put(k, v):
    with _lock:
        _mem[k] = v
        while len(_mem) > _MEM_MAX:
            _mem.popitem(last=False)


def _rm(q):
    import shutil
    if os.path.isdir(q):
        shutil.rmtree(q, ignore_errors=True)
    elif os.path.exists(q):
        try:
            os.remove(q)
        except OSError:
            pass


def memo(tier='mem', version=None):
    """Cache the RETURN VALUE. Disk tiers store numpy arrays as .npy (memory-mapped on read), else pickle.
    version: explicit key version (str or zero-arg callable) instead of the code fingerprint."""
    def deco(fn):
        if version is not None:
            _VERSIONS[fn] = version
        if tier != 'mem':
            _KIND[fn] = (tier, ('.npy', '.pkl'))

        @functools.wraps(fn)
        def wrap(*args, **kwargs):
            k = key_for(fn, args, kwargs)
            ok, v = _mem_get(k)  # VF_NO_CACHE skips only the disk tiers: in-process reuse is always safe
            if ok:
                STATS['hit'] += 1
                return v
            if tier == 'mem':
                STATS['miss'] += 1
                v = fn(*args, **kwargs)
                _mem_put(k, v)
                return v
            no_cache = os.environ.get('VF_NO_CACHE') == '1'
            d = os.path.join(tier_dir(tier), fn.__qualname__)
            paths = [os.path.join(d, k + e) for e in ('.npy', '.pkl')]
            if k in _OLD_AT and os.path.exists(_OLD_AT[k]):
                paths.append(_OLD_AT[k])   # an old entry in another cache root that could not be adopted

            def read():
                for p in paths:
                    if os.path.exists(p):
                        touch(p)
                        # pickle: this tool's own cache files, written by memo() below (local, not downloaded)
                        return True, (np.load(p, mmap_mode='r') if p.endswith('.npy') else pickle.load(open(p, 'rb')))
                return False, None
            if not no_cache:
                ok, v = read()
                if ok:
                    _mem_put(k, v)
                    STATS['hit'] += 1
                    return v
            with fhash.key_lock(os.path.join(d, k)):
                if not no_cache:
                    ok, v = read()   # another thread/process made it while this one waited
                    if ok:
                        _mem_put(k, v)
                        STATS['hit'] += 1
                        return v
                STATS['miss'] += 1
                v = fn(*args, **kwargs)
                os.makedirs(d, exist_ok=True)
                ext = '.npy' if isinstance(v, np.ndarray) else '.pkl'
                p = os.path.join(d, k + ext)
                tmp = fhash.tmp_name(p)
                try:
                    with open(tmp, 'wb') as f:
                        np.save(f, v) if ext == '.npy' else pickle.dump(v, f, protocol=pickle.HIGHEST_PROTOCOL)
                    os.replace(tmp, p)
                except BaseException:
                    _rm(tmp)
                    raise
                touch(p)
            _mem_put(k, v)
            return v
        wrap.memo_tier = tier
        return wrap
    return deco


def memo_file(tier='global', suffix='', version=None):
    """Cache a function that WRITES its result to `out` (a file path, or a directory if suffix == '/').
    version: explicit key version (str or zero-arg callable) instead of the code fingerprint."""
    def deco(fn):
        if version is not None:
            _VERSIONS[fn] = version
        _KIND[fn] = (tier, (suffix if suffix != '/' else '',))

        @functools.wraps(fn)
        def wrap(*args, **kwargs):
            k = key_for(fn, args, kwargs)
            d = os.path.join(tier_dir(tier), fn.__qualname__)
            os.makedirs(d, exist_ok=True)
            out = os.path.join(d, k + (suffix if suffix != '/' else ''))
            no_cache = os.environ.get('VF_NO_CACHE') == '1'
            if os.path.exists(out) and not no_cache:
                STATS['hit'] += 1
                return touch(out)
            if not no_cache and k in _OLD_AT and os.path.exists(_OLD_AT[k]):
                STATS['hit'] += 1   # an old entry in another cache root that could not be adopted: used where it is
                return touch(_OLD_AT[k])
            import glob as _g
            with fhash.key_lock(out):
                if os.path.exists(out) and not no_cache:   # another thread/process made it while this one waited
                    STATS['hit'] += 1
                    return touch(out)
                STATS['miss'] += 1
                tmp = fhash.tmp_name(out) + (suffix if suffix not in ('/', '') else '')
                if suffix == '/':
                    os.makedirs(tmp, exist_ok=True)
                try:
                    fn(*args, out=tmp, **kwargs)
                except BaseException:  # a failed/aborted step must not leave its partial output in the cache
                    _rm(tmp)
                    for s in _g.glob(_g.escape(tmp) + '.*'):
                        _rm(s)
                    raise
                sidecars = _g.glob(_g.escape(tmp) + '.*')  # e.g. <segment>.qc.json travels with its segment
                if os.path.exists(out) and not no_cache:  # made by a writer that did not take the lock (timeout)
                    _rm(tmp)
                    for s in sidecars:
                        _rm(s)
                else:
                    if os.path.exists(out):  # --no-cache: the fresh result REPLACES the old one
                        _rm(out)
                    os.replace(tmp, out)
                    for s in sidecars:
                        os.replace(s, out + s[len(tmp):])
            return touch(out)
        wrap.memo_tier = tier
        return wrap
    return deco
