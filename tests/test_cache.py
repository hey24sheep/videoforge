"""Cache keys: content keys, frozen legacy keys, adoption, locks, atomic writes (vf/fhash.py, vf/memo.py, k6/voicedir/talk).

The FROZEN_* values below were computed from the ORIGINAL code (git 95e645c, before content keys) on the fixtures
built here; the legacy functions must keep reproducing them, or approved cache entries become unreachable."""
import importlib.util, json, os, shutil, subprocess, sys, tempfile, threading, time

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vf import fhash, manifests, memo, memo_legacy  # noqa: E402
import cache_fixture_fns as F  # noqa: E402

FIX = '/tmp/vf_cache_legacy_fixture'
MT = 1700000000_123456789
FROZEN_FP = {
    'str': ('a prompt', 'bd55d56cdc86dca13e20bce441b16146'),
    'int': (7, '9e287f590d2dcbbf387bfb70928e621d'),
    'float': (1.0, '5f8a2d42fe0030845fc28162720f81ef'),
    'float2': (0.123456789123, '1850856f75317b5eef904f7c4d2e3781'),
    'bool': (True, '67a34e7aa67ef9f4bbcde13778b22ee8'),
    'none': (None, '9781e576fbd9086ba1e97c87f1bd1575'),
    'list': ([1, 'x', (2.5, None)], '2fc2909f834398dc61fb307c122aa8d3'),
    'dict': ({'b': 1, 'a': [1, 2]}, '78be135444c48f3e0dfdcd2f438d2dc7'),
    'bytes': (b'xy', 'af17788f0bed73932488b89408d5dfc3'),
    'nested': ({'k': {'z': [1.0, 2]}}, 'f4d5ddd3c87824e9f2ee231db9fe919b'),
}
FROZEN = {
    'fp_arr': '8efdc321dfb5dafa5d091367c0c4f8ed', 'fp_file': 'e6d20d2b1431aa12ac6a8d1175c66556',
    'fp_dir': '28ad875d8d83bab138365125b268f8f2', 'code_plain': '0955cac2c72dabcad765e858ad1f22e4',
    'code_const': 'ee0b73787601b9cd1f2e4a1b5d07b7ee', 'key_plain': 'a3434ec0d0e6e386680aeef8259d7eaf',
    'key_plain_kw': '5b405ba2545bee3cc52851d2dfab175d', 'key_const': 'fd343ccd9e84ea21721e5a190eb0bd91',
    'key_file': '8bc3ca6f3de2d63ec1765b4be07e5406', 'key_const_v7': '81ac58df46a9b4d1c0df2636c5e1b1ca',
    'k6_fhash': '/tmp/vf_cache_legacy_fixture/a.bin|11|1700000000', 'k6_key': '5427ee453a093de7a2a8f302',
    'vd_key': '5e4d91c96008e54c7635', 'talk_key': 'ec80b55f89f6b046fc8eb7cc',
    'clip_k6_fp8': '57a9fe63a608bfa3ae4eed05', 'clip_k6_bf16': 'af2ec67a543f95bbafc8facc',
    'clip_wan': '033bbac4f750a502cce4fcd8', 'clip_ltx': '7fe6a2e0b5c3a36b8f3d393d',
    'clip_wan22': '0b752c5b414ce7856137c467', 'clip_wan22_last': '5ade9b196f654af9a0f5d6c6',
    'fin': '9edf43edcf13dfc17cf6124a', 'fin_ls': '86182e95cd9886660a0c4f98',
}
posix_only = pytest.mark.skipif(os.name != 'posix' or not os.access('/tmp', os.W_OK),
                                reason='frozen path values were made under /tmp')


@pytest.fixture
def vfc(tmp_path, monkeypatch):
    """Every cache in a temporary folder (never the real cache/)."""
    from vf import voicedir, talk, checks
    old = fhash.CACHE_ROOT
    root = tmp_path / 'vfcache'
    fhash.set_cache_root(str(root))
    monkeypatch.setattr(voicedir, 'CACHE', str(root / 'voicedir'))
    monkeypatch.setattr(talk, 'CACHE', str(root / 'talk'))
    monkeypatch.setattr(checks, 'CHECK_CACHE', str(root / 'check'))
    monkeypatch.delenv('VF_NO_CACHE', raising=False)
    manifests._RUN.update(root=None, id=None, paths=set(), dirty=False)
    memo._mem.clear()
    yield root
    manifests._RUN.update(root=None, id=None, paths=set(), dirty=False)
    fhash.set_cache_root(old)


def _fixture_files():
    os.makedirs(os.path.join(FIX, 'frames', 'sub'), exist_ok=True)
    for rel, data in [('a.bin', b'hello world'), ('frames/f0.png', b'\x89PNG0'), ('frames/sub/f1.png', b'\x89PNG1')]:
        p = os.path.join(FIX, rel)
        with open(p, 'wb') as f:
            f.write(data)
        os.utime(p, ns=(MT, MT))
    return os.path.join(FIX, 'a.bin'), os.path.join(FIX, 'frames')


def _write(p, data=b'x', mtime=None):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'wb') as f:
        f.write(data)
    if mtime is not None:
        os.utime(p, (mtime, mtime))
    return str(p)


# ------------------------------------------------------------------ frozen legacy keys
@posix_only
def test_legacy_memo_keys_match_frozen_values(vfc):
    A, D = _fixture_files()
    for name, (v, want) in FROZEN_FP.items():
        assert memo_legacy.fingerprint(v) == want, name
    assert memo_legacy.fingerprint(np.arange(12, dtype=np.float32).reshape(3, 4)) == FROZEN['fp_arr']
    assert memo_legacy.fingerprint(A) == FROZEN['fp_file']
    assert memo_legacy.fingerprint(D) == FROZEN['fp_dir']
    assert memo_legacy.code_hash(F.fx_plain) == FROZEN['code_plain']
    assert memo_legacy.code_hash(F.fx_const) == FROZEN['code_const']
    assert memo_legacy.key_for(F.fx_plain, (1,), {'b': 3}, {}) == FROZEN['key_plain']
    assert memo_legacy.key_for(F.fx_plain, (), {'a': 1, '_ctx': object()}, {}) == FROZEN['key_plain_kw']
    assert memo_legacy.key_for(F.fx_const, (2.0,), {}, {}) == FROZEN['key_const']
    assert memo_legacy.key_for(F.fx_file, (A,), {'gain': 2}, {}) == FROZEN['key_file']
    assert memo_legacy.key_for(F.fx_const, (2,), {'mode': 'slow'}, {F.fx_const: 'v7'}) == FROZEN['key_const_v7']


@posix_only
def test_legacy_k6_voicedir_talk_keys_match_frozen_values(vfc, monkeypatch):
    from vf import k6, voicedir, talk
    A, _ = _fixture_files()
    assert k6._fhash_legacy(A) == voicedir._fh_legacy(A) == talk._fh_legacy(A) == FROZEN['k6_fhash']
    assert k6._key('v', 'x|1|2', 'prompt', 3, 121, 384, 672, 6) == FROZEN['k6_key']
    assert voicedir._key('voicedir|v1', 'text', '', 'a|1|2', [], ['happy'], 'c',
                         [{'seed': 1, 'engine': 'cbox'}]) == FROZEN['vd_key']
    assert talk._key('talk|x', 'a', 'b', 'p', 7, 4, 2.0) == FROZEN['talk_key']
    j = dict(image=A, prompt='a man walks', seed=5, frames=121, width=384, height=672)
    assert k6._clip_key_legacy(j, 'fp8store') == FROZEN['clip_k6_fp8']
    assert k6._clip_key_legacy(j, 'bf16') == FROZEN['clip_k6_bf16']
    assert k6._clip_key_legacy(dict(j, engine='wan')) == FROZEN['clip_wan']
    assert k6._clip_key_legacy(dict(j, engine='ltx')) == FROZEN['clip_ltx']
    assert k6._clip_key_legacy(dict(j, engine='wan22')) == FROZEN['clip_wan22']
    assert k6._clip_key_legacy(dict(j, engine='wan22', last_image=A)) == FROZEN['clip_wan22_last']
    if k6.FIN_VERSION == 'fin|denoise-med|expo-filmic|vfg-high|vsr2-high|v3':   # default VF_UP / VF_UPQ / VF_EXPO
        monkeypatch.setattr(k6, '_fin_code', lambda engine=None: ())
        assert k6._fin_key(A, 24, 60.0, True, None, 0.36, None, legacy=True) == FROZEN['fin']
        assert k6._fin_key(A, 16, 59.94, True, dict(engine='latentsync', wav=A, offset=0.1), 0.36, dict(ref=A),
                           legacy=True) == FROZEN['fin_ls']


def _orig_memo():
    """The original vf/memo.py (git copy in tests/legacy_orig), loaded as its own module."""
    spec = importlib.util.spec_from_file_location('memo_orig_copy', os.path.join(ROOT, 'tests', 'legacy_orig',
                                                                                 'memo_orig.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.ROOT = ROOT   # its walk must see vf/ as the real package
    return m


def test_legacy_memo_equals_original_code(vfc, tmp_path):
    """Same results as the untouched original module, on files at a random place and on real code-hashed functions."""
    orig = _orig_memo()
    a = _write(tmp_path / 'in' / 'x.wav', b'abc' * 100)
    d = tmp_path / 'in' / 'seq'
    for i in range(3):
        _write(d / f'{i:03d}.png', bytes([i]) * 10)
    vals = [a, str(d), 'plain', 3, 2.5, {'k': [a, 1.0, None]}, (True, b'z'), np.ones((2, 2), np.uint8), {'s': 'x/y'}]
    for v in vals:
        assert memo_legacy.fingerprint(v) == orig.fingerprint(v), v
    from vf import audio, upscale, synth
    for fn in (audio.mix, upscale.upscale_clip, synth.render):
        assert memo_legacy.code_hash(fn.__wrapped__) == orig.code_hash(fn.__wrapped__), fn.__qualname__
    assert memo_legacy.key_for(F.fx_file, (a,), {'gain': 3.0}, {}) == orig.key_for(F.fx_file, (a,), {'gain': 3.0})


# ------------------------------------------------------------------ content keys
def test_content_key_ignores_location_and_mtime(vfc, tmp_path):
    a = _write(tmp_path / 'one' / 'clip.mp4', b'frames' * 1000, mtime=1_600_000_000)
    k = memo.new_key(F.fx_file, (a,), {'gain': 2})
    moved = tmp_path / 'elsewhere' / 'deeper' / 'renamed.mp4'
    os.makedirs(moved.parent)
    shutil.move(a, moved)
    assert memo.new_key(F.fx_file, (str(moved),), {'gain': 2}) == k   # moved repo / renamed
    cp = shutil.copy(moved, tmp_path / 'copy.mp4')
    assert memo.new_key(F.fx_file, (str(cp),), {'gain': 2}) == k      # copied cache
    os.utime(moved, (time.time(), time.time()))
    assert memo.new_key(F.fx_file, (str(moved),), {'gain': 2}) == k   # touched / identical rewrite
    _write(moved, b'frames' * 1000)
    assert memo.new_key(F.fx_file, (str(moved),), {'gain': 2}) == k
    up = str(moved).upper() if os.name == 'nt' else str(moved)         # drive-letter / case (Windows paths)
    assert memo.new_key(F.fx_file, (up,), {'gain': 2}) == k
    _write(moved, b'frames' * 999 + b'FRAMES')                          # same size, other bytes
    assert memo.new_key(F.fx_file, (str(moved),), {'gain': 2}) != k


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
    assert memo.new_key(F.fx_plain, (1,), {}) == memo.new_key(F.fx_plain, (), {'a': 1.0, 'b': 2})  # defaults filled
    assert memo.new_key(F.fx_plain, (1,), {}) != memo.new_key(F.fx_plain, (1,), {'b': 3})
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


# ------------------------------------------------------------------ legacy hit adoption
def test_memo_file_legacy_hit_is_adopted_with_sidecars(vfc, tmp_path, monkeypatch):
    src = _write(tmp_path / 'assets' / 'in.bin', b'payload')
    calls = []

    def fx_file(src, gain=1.0, out=None):
        calls.append(src)
        raise AssertionError('must not run: the legacy entry is reused')
    fx_file.__module__, fx_file.__qualname__ = F.fx_file.__module__, F.fx_file.__qualname__
    wrapped = memo.memo_file('global', '.mp4', version='t1')(fx_file)
    lk = memo_legacy.key_for(fx_file, (src,), {'gain': 2}, memo._VERSIONS)
    d = os.path.join(str(vfc), fx_file.__qualname__)
    old = _write(os.path.join(d, lk + '.mp4'), b'approved clip', mtime=1_650_000_000)
    _write(os.path.join(d, lk + '.mp4.qc.json'), b'{"ok": true}')
    out = wrapped(src, gain=2)
    assert calls == [] and os.path.exists(out) and os.path.basename(out) != os.path.basename(old)
    assert open(out, 'rb').read() == b'approved clip'
    assert os.path.exists(out + '.qc.json') and os.path.exists(old)           # sidecar adopted, old path still valid
    assert os.path.getmtime(out) == os.path.getmtime(old)                     # same file (hard link): legacy keys hold
    assert fhash.legacy_abspath(out) == os.path.abspath(old)                  # alias for downstream legacy keys
    assert memo.STATS['adopted'] >= 1
    assert wrapped(src, gain=2.0) == out                                      # 2 == 2.0 under the new key


def test_downstream_legacy_key_follows_adopted_input(vfc, tmp_path):
    """Chain: stage 1 output (adopted under a new name) feeds stage 2, whose OLD key hashed stage 1's OLD path."""
    def stage1(x, out=None):
        raise AssertionError('stage1 must not run')

    def stage2(src, out=None):
        raise AssertionError('stage2 must not run')
    stage1.__qualname__, stage2.__qualname__ = 'chain_stage1', 'chain_stage2'
    s1 = memo.memo_file('global', '.wav', version='a')(stage1)
    s2 = memo.memo_file('global', '.mp4', version='b')(stage2)
    lk1 = memo_legacy.key_for(stage1, ('line',), {}, memo._VERSIONS)
    old1 = _write(os.path.join(str(vfc), 'chain_stage1', lk1 + '.wav'), b'voice', mtime=1_650_000_000)
    lk2 = memo_legacy.key_for(stage2, (old1,), {}, memo._VERSIONS)   # what the old build keyed stage 2 on
    _write(os.path.join(str(vfc), 'chain_stage2', lk2 + '.mp4'), b'talk clip')
    new1 = s1('line')
    assert new1 != old1
    new2 = s2(new1)
    assert open(new2, 'rb').read() == b'talk clip'


def test_memo_value_legacy_code_hash_fallback(vfc):
    """A code-hashed value memo whose entry was made under the OLD (raw source) code hash is adopted."""
    calls = []

    def fx_plain(a, b=2):
        calls.append(a)
        return a + b
    fx_plain.__module__ = F.fx_plain.__module__
    lk = memo_legacy.key_for(F.fx_plain, (5,), {}, {})
    d = os.path.join(str(vfc), 'fx_plain')
    os.makedirs(d)
    import pickle
    with open(os.path.join(d, lk + '.pkl'), 'wb') as f:
        pickle.dump(41, f)
    wrapped = memo.memo('global')(F.fx_plain)
    try:
        assert wrapped(5) == 41      # the cached (old-key) value, not a recomputation (5 + 2)
        assert memo.new_key(F.fx_plain, (5,), {}) != lk
        assert os.path.exists(os.path.join(d, memo.new_key(F.fx_plain, (5,), {}) + '.pkl'))
    finally:
        memo._KIND.pop(F.fx_plain, None)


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
    os.makedirs(d)
    assert len({k6._clip_key_new(j, p) for p in ('fp8store', 'bf16', 'int8')}) == 3
    old_fp8 = _write(os.path.join(d, k6._clip_key_legacy(j, 'fp8store') + '.mp4'), b'approved fp8 clip')
    j2 = dict(j, prompt='made with int8 before 2026-12-07')
    old_i8 = _write(os.path.join(d, k6._clip_key_legacy(j2, 'fp8store') + '.mp4'), b'approved int8 clip')
    monkeypatch.setattr(k6, 'K6_PREC', 'int8')   # the old code wrote int8 clips under the fp8 key: adopted as int8
    k = k6._clip_key(j2, d)
    assert k == k6._clip_key_new(j2, 'int8')
    assert open(os.path.join(d, k + '.mp4'), 'rb').read() == b'approved int8 clip' and os.path.exists(old_i8)
    assert fhash.legacy_abspath(os.path.join(d, k + '.mp4')) == old_i8
    assert k6._clip_key(dict(j2, prompt='new'), d) == k6._clip_key_new(dict(j2, prompt='new'), 'int8')
    monkeypatch.setattr(k6, 'K6_PREC', 'bf16')            # bf16: an fp8 clip is reused first, as before
    k = k6._clip_key(j, d)
    assert k == k6._clip_key_new(j, 'fp8store')
    assert open(os.path.join(d, k + '.mp4'), 'rb').read() == b'approved fp8 clip' and os.path.exists(old_fp8)
    monkeypatch.setattr(k6, 'K6_PREC', 'fp8store')
    assert k6._clip_key(j, d) == k


def test_k6_bf16_legacy_lookup_unchanged(vfc, tmp_path, monkeypatch):
    from vf import k6
    j = _k6_job(tmp_path)
    d = str(vfc / 'k6')
    os.makedirs(d)
    monkeypatch.setattr(k6, 'K6_PREC', 'bf16')
    _write(os.path.join(d, k6._clip_key_legacy(j, 'bf16') + '.mp4'), b'bf16 clip')
    k = k6._clip_key(j, d)
    assert k == k6._clip_key_new(j, 'bf16') and open(os.path.join(d, k + '.mp4'), 'rb').read() == b'bf16 clip'
    assert k6._clip_key(dict(j, prompt='other'), d) == k6._clip_key_new(dict(j, prompt='other'), 'bf16')


def test_engine_settings_in_key(vfc, tmp_path, monkeypatch):
    from vf import k6
    j = _k6_job(tmp_path, engine='wan22')
    d = str(vfc / 'k6')
    os.makedirs(d)
    _write(os.path.join(d, k6._clip_key_legacy(j) + '.mp4'), b'wan22 clip')
    k = k6._clip_key(j, d)
    assert os.path.exists(os.path.join(d, k + '.mp4'))                     # legacy reused once, adopted
    wgp = dict(k6._WAN22_WGP, num_inference_steps=8)
    from vf import engines
    monkeypatch.setitem(engines.ENGINES['wan22'].extra, 'wgp', wgp)
    k2 = k6._clip_key(j, d)
    assert k2 != k and not os.path.exists(os.path.join(d, k2 + '.mp4'))   # new settings: a real miss
    assert k6._clip_key_legacy(j) is None                                  # and no legacy reuse
    monkeypatch.setenv('VF_LTX_STEPS', '12')
    jl = dict(j, engine='ltx')
    assert k6._clip_key_legacy(jl) is None
    monkeypatch.setenv('VF_LTX_STEPS', '8')
    assert k6._clip_key_legacy(jl) is not None and k6._clip_key_new(jl) != k6._clip_key_new(dict(jl, engine='wan'))


def test_k6_finish_key_adopts_legacy_and_survives_moves(vfc, tmp_path, monkeypatch):
    from vf import k6
    monkeypatch.setattr(k6, '_fin_code', lambda engine=None: ())
    raw = _write(tmp_path / 'raw.mp4', b'raw clip', mtime=1_700_000_000)
    a = k6._fin_key(raw, 24, 60.0, True, None, 0.36, None)
    assert a == k6._fin_key(raw, 24.0, 60, True, None, 0.36, None)
    moved = shutil.copy(raw, tmp_path / 'moved.mp4')
    assert k6._fin_key(moved, 24, 60.0, True, None, 0.36, None) == a
    assert k6._fin_key(raw, 24, 60.0, True, None, 0.36, None, legacy=True) != \
        k6._fin_key(moved, 24, 60.0, True, None, 0.36, None, legacy=True)


# ------------------------------------------------------------------ voicedir + picks
def test_voicedir_legacy_line_adopted_with_pins(vfc, tmp_path):
    from vf import voicedir, picks
    anchor = _write(tmp_path / 'voices' / 'anchor.wav', b'anchor', mtime=1_690_000_000)
    takes = [dict(engine='cbox', seed=s, text='Come alone.', direction='', voice=anchor) for s in (1, 2)]
    args = ('Come alone.', '', anchor, ['fear'], ['happy'], 'tired', takes)
    # the ORIGINAL plan() formula, verbatim
    old_formula = voicedir._key(voicedir.VERSION, 'Come alone.', '', voicedir._fh_legacy(anchor), ['fear'], ['happy'],
                                'tired', [{k: (voicedir._fh_legacy(x) if k in ('voice', 'ref_wav') else x)
                                           for k, x in tj.items()} for tj in takes])
    lk, k = voicedir.line_key(*args, legacy=True), voicedir.line_key(*args)
    assert lk == old_formula and k != lk
    C = voicedir.CACHE
    for i in range(2):
        _write(os.path.join(C, 'takes', f'{lk}_{i:02d}.wav'), b'take%d' % i)
    _write(os.path.join(C, f'{lk}_pick_{lk}_01.wav'), b'take1', mtime=1_700_000_000)
    fhash.atomic_write_json(os.path.join(C, lk + '.json'), dict(text='Come alone.', takes=[
        dict(wav=f'D:/old/place/cache/voicedir/takes/{lk}_{i:02d}.wav', engine='cbox', seed=i + 1) for i in range(2)]))
    ep = tmp_path / 'ep'
    os.makedirs(ep)
    picks._save(str(ep), {'takes': {lk: f'{lk}_01.wav'}})
    assert voicedir._adopt_line(k, lk, log=lambda m: None)
    r = json.load(open(os.path.join(C, k + '.json')))
    assert [os.path.basename(t['wav']) for t in r['takes']] == [f'{k}_00.wav', f'{k}_01.wav']
    assert all(os.path.exists(voicedir._take_path(t['wav'])) for t in r['takes'])
    new_pick = os.path.join(C, f'{k}_pick_{k}_01.wav')
    assert os.path.exists(new_pick)
    assert fhash.legacy_abspath(new_pick) == os.path.abspath(os.path.join(C, f'{lk}_pick_{lk}_01.wav'))
    picks.rekey_take(str(ep), lk, k, f'{k}_01.wav')
    assert picks.load(str(ep))['takes'] == {k: f'{k}_01.wav'}


def test_talk_chain_adopts_through_aliases(vfc, tmp_path):
    from vf import talk
    os.makedirs(talk.CACHE, exist_ok=True)
    wav = _write(tmp_path / 'pick.wav', b'voice take', mtime=1_700_000_000)
    img = _write(tmp_path / 'kf.png', b'keyframe', mtime=1_700_000_000)
    old_tight = _write(talk._tight_path(wav, legacy=True), b'tight voice', mtime=1_700_000_100)
    lines_old = [dict(_wav=old_tight, at=1.5)]
    old_track = _write(talk._track_path(0.2, 3.0, lines_old, legacy=True), b'track', mtime=1_700_000_200)
    ca_old = (img, old_track, 'speaks', 7, 4, 2.0, '', 1.5)
    old_clip = _write(talk._clip_path(*ca_old, legacy=True), b'acted clip')
    _write(old_clip[:-4] + '.mouth.json', b'{}')
    # old formula of the clip key, verbatim from the original _generate()
    assert os.path.basename(old_clip)[:-4] == talk._key(talk.VERSION, talk._fh_legacy(img), talk._fh_legacy(old_track),
                                                        'speaks', 7, 4, 2.0)
    tight = talk._cached(talk._tight_path(wav), lambda: talk._tight_path(wav, legacy=True), 't')
    assert tight != old_tight and open(tight, 'rb').read() == b'tight voice'
    lines = [dict(_wav=tight, at=1.5)]
    track = talk._cached(talk._track_path(0.2, 3.0, lines), lambda: talk._track_path(0.2, 3.0, lines, legacy=True), 'g')
    assert open(track, 'rb').read() == b'track'
    ca = (img, track, 'speaks', 7, 4, 2.0, '', 1.5)
    clip = talk._cached(talk._clip_path(*ca), lambda: talk._clip_path(*ca, legacy=True), 'c')
    assert open(clip, 'rb').read() == b'acted clip' and os.path.exists(clip[:-4] + '.mouth.json')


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
