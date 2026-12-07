"""Second review of the cache upgrade: full old chains (keyframe -> cast Klein frame -> ink -> K6 clip -> finish),
old cache roots, gc after a move, alias-first adoption, lock files, defaults, path constants."""
import hashlib, json, os, subprocess, sys, textwrap, time

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vf import fhash, manifests, memo, memo_legacy  # noqa: E402


@pytest.fixture
def vfc(tmp_path, monkeypatch):
    from vf import voicedir, talk, checks
    old = fhash.CACHE_ROOT
    root = tmp_path / 'vfcache'
    fhash.set_cache_root(str(root))
    monkeypatch.setattr(fhash, 'LEGACY_ROOTS', [])
    monkeypatch.setattr(voicedir, 'CACHE', str(root / 'voicedir'))
    monkeypatch.setattr(talk, 'CACHE', str(root / 'talk'))
    monkeypatch.setattr(checks, 'CHECK_CACHE', str(root / 'check'))
    monkeypatch.delenv('VF_NO_CACHE', raising=False)
    manifests._RUN.update(root=None, id=None, paths=set(), dirty=False)
    memo._mem.clear()
    yield root
    manifests._RUN.update(root=None, id=None, paths=set(), dirty=False)
    fhash.set_cache_root(old)


def _write(p, data=b'x', mtime=None):
    p = str(p)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'wb') as f:
        f.write(data)
    if mtime is not None:
        os.utime(p, (mtime, mtime))
    return p


def _old_fk(p):
    """cast._file_key as the OLD code wrote it (verbatim)."""
    st = os.stat(p)
    return f'{os.path.abspath(p)}|{st.st_size}|{st.st_mtime_ns}'


def _h16(s):
    return hashlib.blake2b(s.encode(), digest_size=16).hexdigest()


# ------------------------------------------------------------------ CRITICAL 1: the full old chain
def test_old_chain_keyframe_cast_ink_clip_finish_nothing_regenerates(vfc, tmp_path, monkeypatch):
    """Old files only (made by the pre-2026-12-07 code at their old paths): Z-Image still -> Klein frame (refs = old
    face crop) -> baked ink -> K6 clip -> finish; and Klein frame -> K6 clip directly. Every stage must find its old
    output; any regeneration attempt fails the test."""
    import cv2
    from vf import cast, inktext, k6
    old_root = tmp_path / 'repo_cache'          # <repo>/cache of the old code (ink, k6, k6fin always lived there)
    monkeypatch.setattr(fhash, 'LEGACY_ROOTS', [str(old_root)])
    monkeypatch.setattr(k6, 'K6_PREC', 'int8')
    monkeypatch.setattr(k6, '_fin_code', lambda engine=None: ())
    monkeypatch.setattr(k6, '_gen', lambda *a, **k: (_ for _ in ()).throw(AssertionError('finish must not run')))
    monkeypatch.setattr(cast, '_detect', lambda img: [(8, 8, 16, 16)])
    monkeypatch.setattr(cv2, 'imwrite', lambda *a, **k: (_ for _ in ()).throw(AssertionError('crop redrawn')))
    monkeypatch.delenv('VF_KLEIN_PREC', raising=False)

    # 1. Z-Image still: old key name, adopted by memo under its new name (hard link + alias)
    kf_old = _write(vfc / 'zimage_t2i' / 'oldkey.png', b'still', mtime=1_690_000_000)
    kf_new = fhash.adopt(kf_old, str(vfc / 'zimage_t2i' / 'newkey.png'), log=None)
    # 2. reference face crop (series file -> cache/cast_refs/<stem>_<old key>.png)
    ref = str(tmp_path / 'series' / 'cast' / 'ada.png')
    os.makedirs(os.path.dirname(ref))
    cv2.imencode('.png', np.full((48, 48, 3), 120, np.uint8))[1].tofile(ref)
    st = os.stat(ref)
    ko = hashlib.blake2b(f'{ref}|{st.st_size}|{st.st_mtime_ns}|crop2'.encode(), digest_size=10).hexdigest()
    crop_old = _write(vfc / 'cast_refs' / f'ada_{ko}.png', b'old crop', mtime=1_690_000_100)
    # 3. Klein frame keyed (old) on the OLD still path + the old crop, int8 precision
    prompt, style = 'Ada at the dock', None
    base = '|'.join([cast.VERSION, _old_fk(kf_old), _old_fk(crop_old), prompt, '7', '64', '64', cast.KLEIN_STYLE])
    kl_old = _write(vfc / 'cast_kf' / (_h16(base + '|int8') + '.png'), b'klein frame', mtime=1_690_000_200)
    # 4. baked ink on the Klein frame (old: <repo>/cache/ink, key = old path + getmtime)
    notes = [dict(text='DOCK 3', center=[0.5, 0.5], bake=True)]
    ho = hashlib.sha1(json.dumps([kl_old, os.path.getmtime(kl_old), notes], sort_keys=True).encode()).hexdigest()[:20]
    ink_old = _write(old_root / 'ink' / f'{ho}.png', b'inked frame', mtime=1_690_000_300)
    _write(ink_old + '.json', json.dumps(dict(box=[0.1, 0.1, 0.9, 0.9])).encode())
    # 5. K6 clips (old: int8 wrote under the fp8 key) on the inked frame and on the plain Klein frame
    job = dict(prompt='she waits', seed=5, frames=121, width=384, height=672)
    clip_ink_old = _write(old_root / 'k6' / (k6._clip_key_legacy(dict(job, image=ink_old), 'fp8store') + '.mp4'),
                          b'approved clip A', mtime=1_690_000_400)
    clip_kl_old = _write(old_root / 'k6' / (k6._clip_key_legacy(dict(job, image=kl_old), 'fp8store') + '.mp4'),
                         b'approved clip B', mtime=1_690_000_500)
    # 6. finish of clip A
    fin_old = _write(old_root / 'k6fin' / (k6._fin_key(clip_ink_old, 24, 60.0, True, None, 0.36, None, legacy=True)
                                           + '.mp4'), b'finished A')

    # --- the new code, stage by stage
    crop = cast.face_crop(ref)
    assert crop != crop_old and open(crop, 'rb').read() == b'old crop'
    assert fhash.legacy_abspath(crop) == crop_old
    j = cast.klein_job(kf_new, [crop], prompt, 7, 64, 64, style, log=lambda m: None)
    assert j['out'] != kl_old and open(j['out'], 'rb').read() == b'klein frame'
    assert os.path.getmtime(j['out']) == os.path.getmtime(kl_old)
    assert cast.run_klein([j]) == {j['out']}                    # nothing to draw (no Klein process started)
    assert cast.klein_job(kf_new, [crop], prompt, 7, 64, 64, style)['out'] == j['out']   # new key now hits
    inked, box = inktext.ink(j['out'], notes)
    assert inked.startswith(str(vfc)) and open(inked, 'rb').read() == b'inked frame' and box == [0.1, 0.1, 0.9, 0.9]
    d = fhash.cache_dir('k6')
    os.makedirs(d, exist_ok=True)
    ka = k6._clip_key(dict(job, image=inked), d)
    kb = k6._clip_key(dict(job, image=j['out']), d)
    clip_a, clip_b = os.path.join(d, ka + '.mp4'), os.path.join(d, kb + '.mp4')
    assert open(clip_a, 'rb').read() == b'approved clip A' and open(clip_b, 'rb').read() == b'approved clip B'
    assert ka == k6._clip_key_new(dict(job, image=inked), 'int8')
    fin = k6.finish(clip_a, 24, 60.0, log=lambda m: None)
    assert open(fin, 'rb').read() == b'finished A' and fin.startswith(str(vfc))
    for p in (kf_old, crop_old, kl_old, ink_old, clip_ink_old, clip_kl_old, fin_old):
        assert os.path.exists(p)                                # old paths keep working (yaml pins)


def test_cast_fp8store_frame_serves_every_precision(vfc, tmp_path, monkeypatch):
    from vf import cast
    src = _write(tmp_path / 'kf.png', b'still', mtime=1_690_000_000)
    ref = _write(tmp_path / 'crop.png', b'crop', mtime=1_690_000_000)
    base = '|'.join([cast.VERSION, _old_fk(src), _old_fk(ref), 'p', '3', '32', '48', cast.KLEIN_STYLE])
    old = _write(vfc / 'cast_kf' / (_h16(base) + '.png'), b'fp8 frame')
    for prec in ('int8', 'fp8store', 'bf16'):
        monkeypatch.setenv('VF_KLEIN_PREC', prec)
        out = cast.klein_job(src, [ref], 'p', 3, 32, 48, log=lambda m: None)['out']
        assert out != old and open(out, 'rb').read() == b'fp8 frame'
    assert cast.klein_job(src, [ref], 'other', 3, 32, 48)['out'] != out   # new work: a new name, no file


def test_cast_and_ink_keys_are_content_keys(vfc, tmp_path):
    from vf import cast, inktext
    import shutil
    a = _write(tmp_path / 'a' / 'kf.png', b'same pixels', mtime=1_690_000_000)
    b = shutil.copy(a, tmp_path / 'kf_moved.png')
    os.utime(b, (1_700_000_000, 1_700_000_000))
    r = _write(tmp_path / 'r.png', b'ref')
    assert cast.klein_job(a, [r], 'p', 1, 32, 32)['out'] == cast.klein_job(b, [r], 'p', 1, 32, 32)['out']
    assert inktext._out_path(a, {'text': 'x'}) == inktext._out_path(b, {'text': 'x'})


def test_adopt_failure_uses_old_path(vfc, tmp_path, monkeypatch):
    """k6._adopt / cast / ink: an I/O error while adopting falls back to the OLD file, never to a regeneration."""
    from vf import k6
    d = fhash.cache_dir('k6')
    old = _write(os.path.join(d, 'oldkey.mp4'), b'clip')
    monkeypatch.setattr(fhash, '_link_or_copy', lambda s, t: (_ for _ in ()).throw(OSError('disk full')))
    assert k6._adopt(d, 'oldkey', 'newkey', 'clip') == 'oldkey'
    assert not os.path.exists(os.path.join(d, 'newkey.mp4'))
    assert fhash.legacy_abspath(os.path.join(d, 'newkey.mp4')) == os.path.join(d, 'newkey.mp4')   # alias undone
    assert k6._adopt(d, 'missing', 'newkey', 'clip') is None


# ------------------------------------------------------------------ HIGH 3: old cache roots
def test_legacy_roots_from_env_and_repo(tmp_path, monkeypatch):
    monkeypatch.setattr(fhash, 'LEGACY_ROOTS', None)
    repo = tmp_path / 'repo'
    os.makedirs(repo / 'cache')
    os.makedirs(tmp_path / 'work' / 'mycache')
    monkeypatch.setattr(fhash, 'ROOT', str(repo))
    monkeypatch.chdir(tmp_path / 'work')
    monkeypatch.setenv('VF_GLOBAL_CACHE', 'mycache')          # old memo: relative to the WORKING directory
    old = fhash.CACHE_ROOT
    try:
        fhash.set_cache_root(str(tmp_path / 'elsewhere'))
        assert fhash.legacy_roots() == [str(repo / 'cache'), str(tmp_path / 'work' / 'mycache')]
        fhash.set_cache_root(str(repo / 'cache'))              # the current root is never a legacy root
        assert fhash.legacy_roots() == [str(tmp_path / 'work' / 'mycache')]
    finally:
        fhash.set_cache_root(old)


def test_old_root_entries_adopted_into_cache_root(vfc, tmp_path, monkeypatch):
    """VF_GLOBAL_CACHE pointed elsewhere: k6, k6fin, voicedir and talk entries in <repo>/cache, memo entries in the
    old VF_GLOBAL_CACHE folder: all found and adopted (copied when the old root is on another volume)."""
    from vf import k6, voicedir, talk
    old_repo, old_memo = tmp_path / 'repo_cache', tmp_path / 'old_memo'
    monkeypatch.setattr(fhash, 'LEGACY_ROOTS', [str(old_repo), str(old_memo)])
    img = _write(tmp_path / 'kf.png', b'still', mtime=1_690_000_000)
    j = dict(image=img, prompt='p', seed=1, frames=121, width=384, height=672)
    monkeypatch.setattr(k6, 'K6_PREC', 'fp8store')
    _write(old_repo / 'k6' / (k6._clip_key_legacy(j, 'fp8store') + '.mp4'), b'clip')
    real_link = os.link
    monkeypatch.setattr(os, 'link', lambda a, b: (_ for _ in ()).throw(OSError(18, 'cross-device')))  # EXDEV: copy
    d = fhash.cache_dir('k6')
    os.makedirs(d)
    k = k6._clip_key(j, d)
    assert open(os.path.join(d, k + '.mp4'), 'rb').read() == b'clip'
    monkeypatch.setattr(os, 'link', real_link)
    # memo global-tier entry in the old memo root
    def stage(x, out=None):
        raise AssertionError('must not run')
    stage.__qualname__ = 'old_root_stage'
    w = memo.memo_file('global', '.wav', version='z')(stage)
    lk = memo_legacy.key_for(stage, ('line',), {}, memo._VERSIONS)
    _write(old_memo / 'old_root_stage' / (lk + '.wav'), b'voice')
    out = w('line')
    assert out.startswith(str(vfc)) and open(out, 'rb').read() == b'voice'
    # voicedir line in <repo>/cache/voicedir
    anchor = _write(tmp_path / 'anchor.wav', b'a', mtime=1_690_000_000)
    takes = [dict(engine='cbox', seed=1, text='Go.', direction='', voice=anchor)]
    args = ('Go.', '', anchor, None, None, '', takes)
    lk, k = voicedir.line_key(*args, legacy=True), voicedir.line_key(*args)
    _write(old_repo / 'voicedir' / 'takes' / f'{lk}_00.wav', b'take')
    fhash.atomic_write_json(str(old_repo / 'voicedir' / f'{lk}.json'),
                            dict(text='Go.', takes=[dict(wav=f'C:/x/{lk}_00.wav', seed=1)]))
    assert voicedir._adopt_line(k, lk, log=lambda m: None)
    r = json.load(open(os.path.join(voicedir.CACHE, k + '.json')))
    assert open(voicedir._take_path(r['takes'][0]['wav']), 'rb').read() == b'take'
    # talk tight take in <repo>/cache/talk
    wav = _write(tmp_path / 'pick.wav', b'v', mtime=1_690_000_000)
    rel = os.path.relpath(talk._tight_path(wav, legacy=True), str(vfc))
    _write(old_repo / rel, b'tight')
    t = talk._cached(talk._tight_path(wav), lambda: talk._tight_path(wav, legacy=True), 't')
    assert t.startswith(str(vfc)) and open(t, 'rb').read() == b'tight'


# ------------------------------------------------------------------ HIGH 2: gc after a move
def _gcenv(tmp_path, monkeypatch, cache):
    from vf import gc
    import vf.gpulock as gl
    repo = tmp_path / 'repo'
    os.makedirs(repo / 'series', exist_ok=True)
    fhash.set_cache_root(str(cache))
    monkeypatch.setattr(gc, 'ROOT', str(repo))
    monkeypatch.setenv('VF_STATE_DIR', str(tmp_path / 'state'))
    monkeypatch.setattr(gl, 'owner', lambda: None)
    return repo, gc


def test_gc_manifest_relative_survives_cache_move(vfc, tmp_path, monkeypatch):
    import shutil
    repo, gc = _gcenv(tmp_path, monkeypatch, vfc)
    ep = repo / 'series' / 's' / 'ep01'
    os.makedirs(ep)
    (ep / 'episode.yaml').write_text('shots:\n  - id: s1\n    gen: {prompt: x}\n')
    old_t = time.time() - 90 * 86400
    clip = _write(vfc / 'k6' / 'approved.mp4', b'clip', mtime=old_t)
    _write(vfc / 'k6' / 'unused.mp4', b'junk', mtime=old_t)
    memo.set_project(str(ep))
    memo.touch(clip)
    p = manifests.finalize(str(ep), 'short', [clip])
    m = json.load(open(p))
    assert m['_v'] == 4 and m['paths'] == ['@cache/k6/approved.mp4']
    os.utime(p, (old_t, old_t))
    manifests._RUN.update(root=None, id=None, paths=set(), dirty=False)
    moved = tmp_path / 'moved_cache'                         # the cache folder moves (or VF_GLOBAL_CACHE changes)
    shutil.copytree(str(vfc), str(moved), copy_function=shutil.copy2)
    fhash.set_cache_root(str(moved))
    junk, why = gc.plan(log=lambda m: None, now=time.time() + 60 * 86400)
    assert why is None and {os.path.basename(x) for x, _ in junk} == {'unused.mp4'}


def test_gc_refuses_absolute_manifest_outside_cache_root(vfc, tmp_path, monkeypatch):
    repo, gc = _gcenv(tmp_path, monkeypatch, vfc)
    ep = repo / 'series' / 's' / 'ep02'
    os.makedirs(ep)
    (ep / 'episode.yaml').write_text('shots:\n  - id: s1\n    gen: {prompt: x}\n')
    _write(vfc / 'k6' / 'approved.mp4', b'clip', mtime=time.time() - 90 * 86400)
    d = os.path.join(manifests.folder(), manifests.episode_id(str(ep)))
    os.makedirs(d)
    json.dump(dict(_v=3, episode=str(ep), written=time.time(), final=True, label='short',   # an old v3 manifest
                   paths=[str(tmp_path / 'old_repo' / 'cache' / 'k6' / 'approved.mp4')]), open(os.path.join(d, 'r.json'), 'w'))
    junk, why = gc.plan(log=lambda m: None)
    assert junk == [] and 'outside the current cache root' in why and 'old_repo' in why


# ------------------------------------------------------------------ MEDIUM 5: alias first
def test_adopt_with_broken_alias_db_writes_sidecar(vfc, tmp_path, monkeypatch):
    old = _write(vfc / 'stage' / 'old.mp4', b'clip', mtime=1_690_000_000)
    monkeypatch.setattr(fhash, '_db', lambda: None)          # sqlite unusable
    new = fhash.adopt(old, str(vfc / 'stage' / 'new.mp4'), log=None)
    assert open(new + fhash.LEGACY_SUFFIX).read() == old
    assert fhash.legacy_abspath(new) == old
    assert fhash.legacy_fh(new) == f'{old}|4|1690000000'


def test_adopt_without_any_alias_creates_nothing(vfc, tmp_path, monkeypatch):
    old = _write(vfc / 'stage' / 'old.mp4', b'clip')
    new = str(vfc / 'stage' / 'new.mp4')
    monkeypatch.setattr(fhash, '_alias', lambda n, o: False)
    with pytest.raises(OSError):
        fhash.adopt(old, new, log=None)
    assert not os.path.exists(new)
    assert fhash.adopt_or_old(old, new, log=None) == old


def test_file_in_adopted_folder_resolves_through_parent_alias(vfc):
    old = vfc / 'depth' / 'oldkey'
    _write(old / 'f0.png', b'a')
    _write(old / 'sub' / 'f1.png', b'b')
    new = fhash.adopt(str(old), str(vfc / 'depth' / 'newkey'), log=None)
    assert fhash.legacy_abspath(os.path.join(new, 'sub', 'f1.png')) == str(old / 'sub' / 'f1.png')
    assert memo_legacy.fingerprint(os.path.join(new, 'f0.png')) == memo_legacy.fingerprint(str(old / 'f0.png'))


# ------------------------------------------------------------------ MEDIUM 6: lock files are never removed
def test_key_lock_three_processes_never_overlap(vfc, tmp_path):
    log = tmp_path / 'spans.txt'
    code = textwrap.dedent(f'''
        import sys, time
        sys.path.insert(0, {ROOT!r})
        from vf import fhash
        fhash.set_cache_root({str(vfc)!r})
        time.sleep(float(sys.argv[1]))
        with fhash.key_lock('same-key') as got:
            t0 = time.time()
            time.sleep(0.8)
            open({str(log)!r}, 'a').write(f'{{t0}} {{time.time()}} {{got}}\\n')
    ''')
    # P1 holds; P2 waits on the same lock file; P3 arrives after P1 released while P2 holds (the unlink race)
    ps = [subprocess.Popen([sys.executable, '-c', code, str(t)]) for t in (0.0, 0.3, 1.2)]
    for p in ps:
        assert p.wait(timeout=60) == 0
    spans = sorted(tuple(float(x) for x in ln.split()[:2]) for ln in open(log).read().splitlines())
    assert len(spans) == 3 and all(ln.endswith('True') for ln in open(log).read().splitlines())
    assert all(a[1] <= b[0] + 0.01 for a, b in zip(spans, spans[1:])), spans
    assert os.listdir(os.path.join(str(vfc), '.locks'))      # the lock file stays


# ------------------------------------------------------------------ MEDIUM 4 + LOW: key stability
def test_new_optional_parameter_keeps_keys(vfc):
    def f(a, b=2):
        return a
    f.__qualname__ = 'opt_f'
    k = memo.new_key(f, (1,), {})
    assert memo.new_key(f, (1,), {'b': 2}) == k and memo.new_key(f, (1,), {'b': 2.0}) == k

    def f(a, b=2, c=None, d='x'):   # same function, two optional parameters added later
        return a
    f.__qualname__ = 'opt_f'
    memo._SIG.clear()
    assert memo._canon(f, (1,), {}) == memo._canon(f, (1,), {'c': None, 'd': 'x'}) == ['bound', {'a': 1}]
    assert memo._canon(f, (1,), {'c': 3}) == ['bound', {'a': 1, 'c': 3}]
    assert memo._canon(f, (np.zeros(2),), {})[1]['a'] is not None


def test_path_constants_not_in_new_code_hash(vfc):
    import types
    g = {'FONT_DIRS': [r'C:\Windows\Fonts', '/repo/a/fonts'], 'SCALE': 3, '__name__': 'vf.fake'}
    src = 'def uses(x):\n    return (FONT_DIRS, SCALE, x)\n'
    exec(compile(src, '<fake>', 'exec'), g)
    fn = g['uses']
    h1 = memo.code_hash(fn)
    memo._code_h.clear()
    g['FONT_DIRS'] = [r'C:\Windows\Fonts', '/moved/repo/fonts']
    assert memo.code_hash(fn) == h1
    memo._code_h.clear()
    g['SCALE'] = 4
    assert memo.code_hash(fn) != h1
    assert memo._has_path(r'\\server\share') and not memo._has_path('cache/k6') and not memo._has_path(3)
