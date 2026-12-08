"""Cache keys: content keys, locks, atomic writes (vf/fhash.py, vf/memo.py, k6/voicedir/talk)."""
import json, os, shutil, subprocess, sys, threading, time

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vf import fhash, manifests, memo  # noqa: E402
import cache_fixture_fns as F  # noqa: E402


@pytest.fixture
def vfc(tmp_path, monkeypatch):
    """Every cache in a temporary folder (never the real cache/)."""
    old = fhash.CACHE_ROOT
    root = tmp_path / 'vfcache'
    fhash.set_cache_root(str(root))
    monkeypatch.delenv('VF_NO_CACHE', raising=False)
    manifests._RUN.update(root=None, id=None, paths=set(), dirty=False)
    memo._mem.clear()
    yield root
    manifests._RUN.update(root=None, id=None, paths=set(), dirty=False)
    fhash.set_cache_root(old)


def _write(p, data=b'x', mtime=None):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'wb') as f:
        f.write(data)
    if mtime is not None:
        os.utime(p, (mtime, mtime))
    return str(p)


# ------------------------------------------------------------------ content keys
def test_content_key_ignores_location_and_mtime(vfc, tmp_path):
    a = _write(tmp_path / 'one' / 'clip.mp4', b'frames' * 1000, mtime=1_600_000_000)
    k = memo.key_for(F.fx_file, (a,), {'gain': 2})
    moved = tmp_path / 'elsewhere' / 'deeper' / 'renamed.mp4'
    os.makedirs(moved.parent)
    shutil.move(a, moved)
    assert memo.key_for(F.fx_file, (str(moved),), {'gain': 2}) == k   # moved repo / renamed
    cp = shutil.copy(moved, tmp_path / 'copy.mp4')
    assert memo.key_for(F.fx_file, (str(cp),), {'gain': 2}) == k      # copied cache
    os.utime(moved, (time.time(), time.time()))
    assert memo.key_for(F.fx_file, (str(moved),), {'gain': 2}) == k   # touched / identical rewrite
    _write(moved, b'frames' * 1000)
    assert memo.key_for(F.fx_file, (str(moved),), {'gain': 2}) == k
    up = str(moved).upper() if os.name == 'nt' else str(moved)         # drive-letter / case (Windows paths)
    assert memo.key_for(F.fx_file, (up,), {'gain': 2}) == k
    _write(moved, b'frames' * 999 + b'FRAMES')                          # same size, other bytes
    assert memo.key_for(F.fx_file, (str(moved),), {'gain': 2}) != k


def test_content_hash_of_folders_and_k6_voicedir_talk(vfc, tmp_path):
    from vf import k6, voicedir, talk
    d1, d2 = tmp_path / 'a', tmp_path / 'b'
    for d in (d1, d2):
        _write(d / 'f0.png', b'0')
        _write(d / 'sub' / 'f1.png', b'1')
    assert fhash.content_hash(str(d1)) == fhash.content_hash(str(d2))
    _write(d2 / 'sub' / 'f1.png', b'2')
    assert fhash.content_hash(str(d1)) != fhash.content_hash(str(d2))
    a = _write(tmp_path / 'p' / 'k.png', b'still')
    b = _write(tmp_path / 'q' / 'k2.png', b'still', mtime=1_000_000_000)
    assert k6._fhash(a) == k6._fhash(b) == voicedir._fh(a) == talk._fh(b)


def test_numbers_by_value_and_sets_sorted(vfc):
    fp = memo.fingerprint
    assert fp(1) == fp(1.0) == fp(np.float32(1)) == fp(np.int64(1))
    assert fp(1.5) != fp(1) and fp(True) != fp(1) and fp(None) != fp(0)
    assert fp([1, 2.0]) == fp((1.0, 2))
    assert memo.key_for(F.fx_plain, (1,), {}) == memo.key_for(F.fx_plain, (), {'a': 1.0, 'b': 2})  # defaults filled
    assert memo.key_for(F.fx_plain, (1,), {}) != memo.key_for(F.fx_plain, (1,), {'b': 3})
    code = ('import sys; sys.path.insert(0, %r); from vf import memo; '
            'print(memo.fingerprint({"alpha", "beta", "gamma", "delta", 3, 4.0}))' % ROOT)
    outs = {subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True,
                           env=dict(os.environ, PYTHONHASHSEED=str(s), VF_GLOBAL_CACHE=str(vfc))).stdout
            for s in (1, 2, 3, 4)}
    assert len(outs) == 1


def test_norm_source_ignores_comments_and_docstrings():
    a = 'def f(x):\n    """Doc."""\n    # note\n    y = x + 1  # why\n\n    return y\n'
    b = 'def f(x):\n    """Other doc,\n    two lines."""\n    y = x + 1\n    return y   \n'
    c = 'def f(x):\n    y = x + 2\n    return y\n'
    assert memo.norm_source(a) == memo.norm_source(b) != memo.norm_source(c)
    assert '#' in memo.norm_source('def f():\n    return "#not a comment"\n')


# ------------------------------------------------------------------ concurrency + atomic writes
def test_concurrent_writers_threads_compute_once(vfc, tmp_path, monkeypatch):
    import cache_worker
    counter = tmp_path / 'count.txt'
    monkeypatch.setenv('VF_TEST_COUNTER', str(counter))
    res = []
    ts = [threading.Thread(target=lambda: res.append(cache_worker.slow_make('same'))) for _ in range(6)]
    ts += [threading.Thread(target=lambda: res.append(cache_worker.slow_value('same'))) for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    lines = open(counter).read().split()
    assert lines.count('x') == 1 and lines.count('v') == 1
    assert len({r for r in res if isinstance(r, str)}) == 1


def test_concurrent_writers_processes_compute_once(vfc, tmp_path):
    counter = tmp_path / 'count.txt'
    code = 'import cache_worker; print(cache_worker.slow_make("proc"))'
    env = dict(os.environ, VF_TEST_COUNTER=str(counter), VF_GLOBAL_CACHE=str(vfc),
               PYTHONPATH=os.pathsep.join([os.path.dirname(os.path.abspath(__file__)), ROOT]))
    ps = [subprocess.Popen([sys.executable, '-c', code], env=env, stdout=subprocess.PIPE, text=True) for _ in range(4)]
    outs = {p.communicate(timeout=60)[0].strip() for p in ps}
    assert all(p.returncode == 0 for p in ps)
    assert len(outs) == 1 and open(counter).read().split().count('x') == 1


def test_atomic_copy_leaves_no_partial_file(vfc, tmp_path, monkeypatch):
    src = _write(tmp_path / 'take.wav', b'A' * 100000)
    dst = str(tmp_path / 'pick.wav')

    def crash(a, b):
        with open(b, 'wb') as f:
            f.write(b'A' * 10)   # half written, then the process "dies"
        raise KeyboardInterrupt
    monkeypatch.setattr(shutil, 'copyfile', crash)
    with pytest.raises(KeyboardInterrupt):
        fhash.atomic_copy(src, dst)
    assert not os.path.exists(dst) and os.listdir(tmp_path) == ['take.wav']
    monkeypatch.undo()
    fhash.atomic_copy(src, dst)
    assert open(dst, 'rb').read() == b'A' * 100000
    p = str(tmp_path / 'x.json')
    fhash.atomic_write_json(p, {'a': 1})
    assert json.load(open(p)) == {'a': 1}


def test_memo_file_failure_leaves_nothing(vfc):
    def boom(x, out=None):
        with open(out, 'w') as f:
            f.write('partial')
        with open(out + '.qc.json', 'w') as f:
            f.write('{}')
        raise RuntimeError('crash')
    boom.__qualname__ = 'boom_stage'
    w = memo.memo_file('global', '.mp4', version='1')(boom)
    with pytest.raises(RuntimeError):
        w(1)
    assert os.listdir(os.path.join(str(vfc), 'boom_stage')) == []


# ------------------------------------------------------------------ K6 keys
def _k6_job(tmp_path, **kw):
    img = _write(tmp_path / 'kf' / 'still.png', b'keyframe-pixels', mtime=1_700_000_100)
    return dict(dict(image=img, prompt='a man walks', seed=5, frames=121, width=384, height=672), **kw)


def test_k6_precision_in_key(vfc, tmp_path, monkeypatch):
    from vf import k6
    j = _k6_job(tmp_path)
    d = str(vfc / 'k6')
    assert len({k6._clip_key(j, p) for p in ('fp8store', 'bf16', 'int8')}) == 3
    for p in ('fp8store', 'bf16', 'int8'):
        monkeypatch.setattr(k6, 'K6_PREC', p)
        assert k6._clip_out(j, d) == os.path.join(d, k6._clip_key(j, p) + '.mp4')


def test_engine_settings_in_key(vfc, tmp_path, monkeypatch):
    from vf import k6, engines
    j = _k6_job(tmp_path, engine='wan22')
    k = k6._clip_key(j)
    assert k6._clip_key(j, 'int8') == k                    # the K6 precision is not part of another engine's key
    wgp = dict(k6._WAN22_WGP, num_inference_steps=8)
    monkeypatch.setitem(engines.ENGINES['wan22'].extra, 'wgp', wgp)
    assert k6._clip_key(j) != k                            # new settings: a new key
    jl = dict(j, engine='ltx')
    assert k6._clip_key(jl) != k6._clip_key(dict(jl, engine='wan'))


def test_k6_finish_key_survives_moves(vfc, tmp_path, monkeypatch):
    from vf import k6
    monkeypatch.setattr(k6, '_fin_code', lambda engine=None: ())
    raw = _write(tmp_path / 'raw.mp4', b'raw clip', mtime=1_700_000_000)
    a = k6._fin_key(raw, 24, 60.0, True, None, 0.36, None)
    assert a == k6._fin_key(raw, 24.0, 60, True, None, 0.36, None)
    moved = shutil.copy(raw, tmp_path / 'moved.mp4')
    assert k6._fin_key(moved, 24, 60.0, True, None, 0.36, None) == a


def test_k6_finish_code_in_key():
    from vf import k6
    core = k6._fin_code()
    assert len(core) == 1                                  # the finishing code itself, always
    assert k6._fin_code('musetalk')[:1] == core and len(k6._fin_code('musetalk')) == 2
    assert k6._fin_code('musetalk') != k6._fin_code('latentsync')


# ------------------------------------------------------------------ voicedir + talk
def test_voicedir_line_key_is_content_keyed(vfc, tmp_path):
    from vf import voicedir
    anchor = _write(tmp_path / 'voices' / 'anchor.wav', b'anchor', mtime=1_690_000_000)
    takes = [dict(engine='cbox', seed=s, text='Come alone.', direction='', voice=anchor, ref='voices/a.wav')
             for s in (1, 2)]
    k = voicedir.line_key('Come alone.', '', anchor, ['fear'], ['happy'], 'tired', takes)
    moved = shutil.copy(anchor, tmp_path / 'moved.wav')
    takes2 = [dict(t, voice=moved, ref='elsewhere/a.wav') for t in takes]
    assert voicedir.line_key('Come alone.', '', moved, ['fear'], ['happy'], 'tired', takes2) == k
    assert voicedir.line_key('Come alone!', '', anchor, ['fear'], ['happy'], 'tired', takes) != k


def test_talk_paths_are_content_keyed(vfc, tmp_path):
    from vf import talk
    wav = _write(tmp_path / 'pick.wav', b'voice take', mtime=1_700_000_000)
    img = _write(tmp_path / 'kf.png', b'keyframe', mtime=1_700_000_000)
    wav2 = shutil.copy(wav, tmp_path / 'copy.wav')
    assert talk._tight_path(wav) == talk._tight_path(wav2)
    assert talk._track_path(0.2, 3.0, [dict(_wav=wav, at=1.5)]) == talk._track_path(0.2, 3, [dict(_wav=wav2, at=1.5)])
    ca = (img, wav, 'speaks', 7, 4, 2.0, '', 1.5)
    assert talk._clip_path(*ca) == talk._clip_path(img, wav2, 'speaks', 7, 4, 2, '', 1.5)
    assert talk._clip_path(*ca) != talk._clip_path(img, wav, 'speaks', 8, 4, 2.0, '', 1.5)


# ------------------------------------------------------------------ version= functions and defaults
def test_version_function_default_change_rekeys(vfc):
    @memo.memo_file('global', '.txt', version='g1')
    def gen(prompt, steps=6, out=None):
        open(out, 'w').write(f'{prompt} steps={steps}')
    assert open(gen('cat')).read() == 'cat steps=6'

    @memo.memo_file('global', '.txt', version='g1')
    def gen(prompt, steps=8, out=None):   # noqa: F811 - the default changed, the version was not bumped
        open(out, 'w').write(f'{prompt} steps={steps}')
    assert open(gen('cat', steps=8)).read() == 'cat steps=8'
    assert open(gen('cat')).read() == 'cat steps=8'


def test_code_keyed_keys_have_no_defaults_part(vfc):
    import hashlib

    def f(a, b=2, out=None):
        return a
    f.__qualname__ = 'r3_f'
    c = memo._canon(f, (1,), {})
    want = hashlib.blake2b(f'{memo.SALT}|{f.__module__}.r3_f|{memo._code_part(f)}|{memo.fingerprint(c)}'.encode(),
                           digest_size=16).hexdigest()
    assert memo.key_for(f, (1,), {}) == want                        # no defaults part without version=
    memo._VERSIONS[f] = 'v1'
    try:
        assert memo.key_for(f, (1,), {}) != memo.key_for(f, (1,), {'b': 3})
        assert '|dflt:b=2' in memo._defaults_part(f, c)
        assert memo._defaults_part(f, memo._canon(f, (1, 3), {})) == ''   # nothing left out
    finally:
        memo._VERSIONS.pop(f)


def test_defaults_part_ignores_paths_and_objects():
    def g(a, model='/abs/models/x', obj=object(), n=1.0, out=None):
        return a
    memo._VERSIONS[g] = 'v'
    try:
        d = memo._defaults_part(g, ['bound', {'a': 1}])
        assert d == "|dflt:model=<path>;obj=<object>;n=1"
    finally:
        memo._VERSIONS.pop(g)


# ------------------------------------------------------------------ key locks (one file, two builds)
def test_key_lock_one_file_for_any_number_of_keys(vfc):
    for i in range(50):
        with fhash.key_lock(f'key-{i}') as got:
            assert got
    with fhash.key_lock('outer') as a:                              # nested different keys in one thread
        with fhash.key_lock('inner') as b:
            assert a and b
    assert os.listdir(os.path.join(str(vfc), '.locks')) == [fhash.LOCK_FILE]


def test_k6_clips_waits_for_the_other_build_and_reuses_its_clip(vfc, monkeypatch):
    from vf import k6
    img = _write(vfc / 't2i' / 'kf.png', b'still', mtime=1_690_000_000)
    j = dict(image=img, prompt='a man walks', seed=5, frames=121, width=384, height=672)
    d = fhash.cache_dir('k6')
    os.makedirs(d)
    out = k6._clip_out(j, d)
    monkeypatch.setattr(k6, '_free_worker', lambda log: None)
    monkeypatch.setattr(k6, '_run_watched', lambda *a, **k: (_ for _ in ()).throw(AssertionError('generated twice')))
    held = threading.Event()

    def other_build():
        with fhash.key_lock(out):
            held.set()
            time.sleep(0.5)
            _write(out, b'made by the other build')
    t = threading.Thread(target=other_build)
    t.start()
    held.wait(5)
    res = k6.clips([j], log=lambda m: None)
    t.join()
    assert res[0][0] == out and open(out, 'rb').read() == b'made by the other build'


def test_finish_waits_for_the_other_build(vfc, monkeypatch):
    from vf import k6
    raw = _write(vfc / 'k6' / 'raw.mp4', b'raw', mtime=1_690_000_000)
    monkeypatch.setattr(k6, '_finish_make', lambda *a, **kw: (_ for _ in ()).throw(AssertionError('finished twice')))
    k = k6._fin_key(raw, 24, 60.0, True, None, 0.36, None)   # after the patch: _finish_make is part of the key
    out = os.path.join(fhash.cache_dir('k6fin'), k + '.mp4')
    held = threading.Event()

    def other_build():
        with fhash.key_lock(out):
            held.set()
            time.sleep(0.5)
            _write(out, b'finished')
    t = threading.Thread(target=other_build)
    t.start()
    held.wait(5)
    assert k6.finish(raw, 24, 60.0, log=lambda m: None) == out
    t.join()


def test_module_caches_follow_the_cache_root(vfc, tmp_path):
    from vf import checks, talk, voicedir
    assert voicedir.CACHE == os.path.join(str(vfc), 'voicedir') and talk.CACHE == os.path.join(str(vfc), 'talk')
    assert checks._check_dir() == os.path.join(str(vfc), 'check')
    fhash.set_cache_root(str(tmp_path / 'other'))
    assert voicedir.CACHE == str(tmp_path / 'other' / 'voicedir') and talk._C() == str(tmp_path / 'other' / 'talk')
    assert checks._check_dir() == str(tmp_path / 'other' / 'check')
    assert talk._tight_path(_write(tmp_path / 'w.wav', b'w')).startswith(str(tmp_path / 'other'))


# ------------------------------------------------------------------ manifests + cache root
def test_cache_root_relative_to_repo(monkeypatch):
    assert fhash._resolve_root('cache') == os.path.normpath(os.path.join(ROOT, 'cache'))
    assert fhash._resolve_root('.\\cache') == os.path.normpath(os.path.join(ROOT, 'cache'))
    assert fhash._resolve_root('/abs/where') == os.path.normpath('/abs/where')


def test_touch_writes_partial_manifest(vfc, tmp_path, monkeypatch):
    monkeypatch.setattr(manifests, 'FLUSH_S', 0.0)
    ep = tmp_path / 'series' / 's' / 'ep01'
    os.makedirs(ep)
    memo.set_project(str(ep))
    p = _write(vfc / 'k6' / 'a.mp4', b'1')
    memo.touch(p)
    ms = [m for m in manifests.load_all() if m['episode'] == str(ep)]
    assert ms and not ms[0]['final'] and '@cache/k6/a.mp4' in ms[0]['paths']
    assert os.path.abspath(p) in manifests.entries(ms[0])[0]


def test_manifest_entries_resolve_against_the_current_root(vfc, tmp_path):
    ep = str(tmp_path / 'series' / 's' / 'ep01')
    m4 = dict(_v=4, episode=ep, paths=['@cache/k6/a.mp4', '@ep/out/x.mp4', '/somewhere/else/y.mp4'])
    assert manifests.entries(m4) == ([os.path.join(fhash.CACHE_ROOT, 'k6', 'a.mp4'), os.path.join(ep, 'out', 'x.mp4'),
                                      '/somewhere/else/y.mp4'], [])
    clip = _write(vfc / 'k6' / 'used.mp4', b'c')
    m2 = dict(_v=2, episode=ep, paths=[clip, '/somewhere/else/x.mp4'])   # an older manifest: absolute paths only
    assert manifests.entries(m2) == ([clip, '/somewhere/else/x.mp4'], ['/somewhere/else/x.mp4'])


# ------------------------------------------------------------------ performance
def test_perf_content_hash_stat_cache(vfc, tmp_path):
    d = tmp_path / 'blobs'
    os.makedirs(d)
    rng = np.random.default_rng(0)
    paths = []
    for i in range(200):
        p = d / f'{i:03d}.bin'
        p.write_bytes(rng.integers(0, 255, 1 << 20, dtype=np.uint8).tobytes())
        os.utime(p, (time.time() - 60, time.time() - 60))
        paths.append(str(p))
    t = time.perf_counter()
    cold = [fhash.content_hash(p) for p in paths]
    t_cold = time.perf_counter() - t
    t = time.perf_counter()
    warm = [fhash.content_hash(p) for p in paths]
    t_warm = time.perf_counter() - t
    fhash._MEM.clear()   # a new process: the sqlite stat cache answers
    t = time.perf_counter()
    db = [fhash.content_hash(p) for p in paths]
    t_db = time.perf_counter() - t
    print(f'\n[perf] cold hash 200 MB in {t_cold:.2f}s = {200 / t_cold:.0f} MB/s; warm (in-process) {t_warm * 1000:.1f} ms;'
          f' new process (sqlite stat cache) {t_db * 1000:.1f} ms')
    assert cold == warm == db
    assert t_warm < 0.5 and t_db < 0.5
