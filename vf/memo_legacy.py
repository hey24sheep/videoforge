"""FROZEN copy of the memo key algorithm used until 2026-12-07 (vf/memo.py before content keys).

vf/memo.py looks a cache entry up under its new key first, then under the key computed here; a hit here is adopted
under the new key (vf/fhash.adopt), so nothing approved is regenerated. Do NOT change the behaviour of anything in
this file: tests/test_cache.py checks it against the original code and frozen values. The only difference from the
original: a file path is seen through vf.fhash.legacy_abspath (the path the file had when its key was made, if it was
adopted since). Delete this module (and memo's legacy lookup) once every cache entry has been adopted.
"""
import hashlib, inspect, os, sys, types

import numpy as np

from . import fhash

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SALT = 'vf1'
_code_h = {}


def _vf_module(m):
    f = getattr(m, '__file__', None)
    return bool(f) and os.path.abspath(f).startswith(os.path.join(ROOT, 'vf'))


def _is_vf_obj(o):
    return _vf_module(sys.modules.get(getattr(o, '__module__', None) or ''))


def _const_repr(o):
    if isinstance(o, (int, float, str, tuple, bool)):
        return repr(o)
    if isinstance(o, (dict, list)):
        r = repr(o)
        return None if ' at 0x' in r or len(r) > 20000 else r
    return None


def _module_by_name(name):
    m = sys.modules.get(name)
    if m is not None:
        return m
    try:
        import importlib
        return importlib.import_module(name)
    except Exception:
        return None


def _referenced_modules(c, g, fn_module):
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


def _walk(fn, h, seen):
    if id(fn) in seen:
        return
    seen.add(id(fn))
    try:
        h.update(inspect.getsource(fn).encode())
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
                continue
            o = getattr(o, '__wrapped__', o)
            if isinstance(o, types.FunctionType) and _is_vf_obj(o):
                _walk(o, h, seen)
            elif isinstance(o, type) and _is_vf_obj(o):
                try:
                    h.update(inspect.getsource(o).encode())
                except (OSError, TypeError):
                    pass
            elif not name.startswith('_') and name in g:
                r = _const_repr(o)
                if r is not None:
                    h.update(f'{name}={r}'.encode())
        for k in c.co_consts:
            if isinstance(k, types.CodeType):
                visit(k)
        mods, files = _referenced_modules(c, g, getattr(fn, '__module__', ''))
        for m in mods:
            for name in c.co_names:
                if name in m.__dict__:
                    o = getattr(m.__dict__[name], '__wrapped__', m.__dict__[name])
                    if isinstance(o, types.FunctionType) and _is_vf_obj(o):
                        _walk(o, h, seen)
        for p in files:
            if p not in seen:
                seen.add(p)
                try:
                    h.update(open(p, 'rb').read())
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


def _path_fp(p, h):
    g = hashlib.blake2b(digest_size=16)
    _path_fp_raw(p, g)
    h.update(g.digest())


def _path_fp_raw(p, h):
    if os.path.isdir(p):
        for root, _, files in sorted(os.walk(p)):
            for f in sorted(files):
                q = os.path.join(root, f)
                st = os.stat(q)
                h.update(f'{os.path.relpath(q, p)}|{st.st_size}|{st.st_mtime_ns}'.encode())
    else:
        st = os.stat(p)
        h.update(f'{fhash.legacy_abspath(p)}|{st.st_size}|{st.st_mtime_ns}'.encode())


def fingerprint(x, h=None):
    top = h is None
    h = h or hashlib.blake2b(digest_size=16)
    if isinstance(x, np.ndarray):
        h.update(f'nd{x.dtype}{x.shape}'.encode())
        h.update(np.ascontiguousarray(x).tobytes())
    elif hasattr(x, '__cuda_array_interface__'):
        import cupy as cp
        fingerprint(cp.asnumpy(x), h)
    elif isinstance(x, (str, os.PathLike)):
        s = os.fspath(x)
        if len(s) < 400 and (os.sep in s or '/' in s) and os.path.exists(s):
            h.update(b'p' + fhash.legacy_abspath(s).encode())
            _path_fp(s, h)
        else:
            h.update(b's' + s.encode())
    elif isinstance(x, dict):
        h.update(b'd')
        for k in sorted(x, key=repr):
            h.update(repr(k).encode())
            fingerprint(x[k], h)
    elif isinstance(x, (list, tuple)):
        h.update(f'l{len(x)}'.encode())
        for v in x:
            fingerprint(v, h)
    elif isinstance(x, float):
        h.update(repr(round(x, 9)).encode())
    elif x is None or isinstance(x, (int, bool, bytes)):
        h.update(repr(x).encode())
    elif callable(x):
        h.update(code_hash(x).encode())
    else:
        h.update(repr(x).encode())
    return h.hexdigest() if top else h


def _code_part(fn, versions):
    v = versions.get(fn)
    if v is None:
        return code_hash(fn)
    return 'v:' + (v() if callable(v) else str(v))


def key_for(fn, args, kwargs, versions):
    """The key the old vf/memo.py made for this call. `versions` = memo._VERSIONS (explicit key versions)."""
    kw = {k: v for k, v in kwargs.items() if not k.startswith('_')}
    return hashlib.blake2b(f'{fn.__module__}.{fn.__qualname__}|{_code_part(fn, versions)}|'
                           f'{fingerprint([list(args), kw])}'.encode(), digest_size=16).hexdigest()
