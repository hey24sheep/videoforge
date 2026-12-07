"""Third review of the cache upgrade: a moved repo/cache, K6 precision switches after gc, the alias log, version=
defaults, Windows drive-letter case, old entries in another root, key locks (one file, two builds), modules that follow
set_cache_root, old absolute manifests after a move."""
import json, os, shutil, sqlite3, sys, threading, time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from vf import fhash, manifests, memo  # noqa: E402


@pytest.fixture
def vfc(tmp_path, monkeypatch):
    old = fhash.CACHE_ROOT
    root = tmp_path / 'repo' / 'cache'
    fhash.set_cache_root(str(root))
    monkeypatch.setattr(fhash, 'LEGACY_ROOTS', [])
    monkeypatch.delenv('VF_NO_CACHE', raising=False)
    manifests._RUN.update(root=None, id=None, paths=set(), dirty=False)
    memo._mem.clear()
    yield root
    manifests._RUN.update(root=None, id=None, paths=set(), dirty=False)
    fhash.set_cache_root(old)


def _write(p, data=b'x', mtime=1_690_000_000):
    p = str(p)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'wb') as f:
        f.write(data)
    if mtime is not None:
        os.utime(p, (mtime, mtime))
    return p


def _k6_job(img):
    return dict(image=img, prompt='a man walks', seed=5, frames=121, width=384, height=672)


def _move(src_root, dst_root):
    """The repo (with its cache) copied elsewhere, times kept; the cache root follows."""
    shutil.copytree(src_root, dst_root, copy_function=shutil.copy2)
    fhash.set_cache_root(os.path.join(dst_root, 'cache'))


# ------------------------------------------------------------------ HIGH 1: repo / cache moved or renamed
def test_moved_repo_keeps_adopted_and_unadopted_legacy_paths(vfc, tmp_path):
    from vf import k6
    fhash.recorded_roots()                                         # the first run records where the cache is
    kf_old = _write(vfc / 't2i' / 'OLD.png', b'still')
    want_adopted = f'{kf_old}|5|1690000000'
    kf_new = fhash.adopt(kf_old, str(vfc / 't2i' / 'NEW.png'), log=None)
    plain = _write(vfc / 'k6' / 'never_adopted.png', b'img')       # a file the old code keyed where it is
    want_plain = f'{plain}|3|1690000000'
    old_clip_key = k6._clip_key_legacy(_k6_job(plain), 'fp8store')
    _write(vfc / 'k6' / (old_clip_key + '.mp4'), b'approved clip')
    _move(str(tmp_path / 'repo'), str(tmp_path / 'renamed'))
    new_root = tmp_path / 'renamed' / 'cache'
    assert fhash.legacy_fh(str(new_root / 't2i' / 'NEW.png')) == want_adopted
    assert fhash.legacy_fh(str(new_root / 'k6' / 'never_adopted.png')) == want_plain
    d = str(new_root / 'k6')
    out = k6._clip_out(_k6_job(str(new_root / 'k6' / 'never_adopted.png')), d)
    assert open(out, 'rb').read() == b'approved clip'               # the old clip, not a regeneration
    assert kf_new                                                   # (the adopted still was found above)


def test_alias_rows_written_with_absolute_keys_still_read(vfc, tmp_path):
    fhash.recorded_roots()
    new = _write(vfc / 'k6' / 'n.mp4', b'c')
    fhash._q('INSERT OR REPLACE INTO alias(path, legacy, made) VALUES (?,?,?)',
             (os.path.normcase(new), '/old/place/o.mp4', time.time()), write=True)   # a row of the previous round
    assert fhash.legacy_abspath(new) == '/old/place/o.mp4'
    fhash._DB['conn'].close()
    _move(str(tmp_path / 'repo'), str(tmp_path / 'moved'))       # its absolute key is from before the move
    assert fhash.legacy_abspath(str(tmp_path / 'moved' / 'cache' / 'k6' / 'n.mp4')) == '/old/place/o.mp4'


# ------------------------------------------------------------------ HIGH 2: precision switch after gc
@pytest.mark.parametrize('first,then', [('bf16', 'int8'), ('int8', 'bf16'), ('int8', 'fp8store'), ('fp8store', 'bf16')])
def test_k6_precision_switch_after_old_name_binned(vfc, monkeypatch, first, then):
    from vf import k6
    d = fhash.cache_dir('k6')
    img = _write(vfc / 't2i' / 'kf.png', b'still')
    j = _k6_job(img)
    old = _write(os.path.join(d, k6._clip_key_legacy(j, 'fp8store') + '.mp4'), b'approved clip')
    monkeypatch.setattr(k6, 'K6_PREC', first)
    a = k6._clip_out(j, d)
    os.remove(old)                                                 # gc binned the old name
    monkeypatch.setattr(k6, 'K6_PREC', then)
    b = k6._clip_out(j, d)
    assert a == b and open(b, 'rb').read() == b'approved clip'


def test_gc_keeps_old_name_while_new_name_is_used(vfc, monkeypatch):
    from vf import gc
    import vf.gpulock as gl
    monkeypatch.setattr(gl, 'owner', lambda: None)
    monkeypatch.setattr(gc, 'ROOT', str(vfc.parent))
    monkeypatch.setenv('VF_STATE_DIR', str(vfc))
    now = time.time()
    old = _write(vfc / 'k6' / 'OLD.mp4', b'clip', mtime=now - 200 * 86400)
    lone = _write(vfc / 'k6' / 'LONE.mp4', b'other', mtime=now - 200 * 86400)
    new = fhash.adopt(old, str(vfc / 'k6' / 'NEW.mp4'), log=None)
    lone_new = fhash.adopt(lone, str(vfc / 'k6' / 'LONE_NEW.mp4'), log=None)
    ep = vfc.parent / 'series' / 's' / 'ep01'
    os.makedirs(ep)
    (ep / 'episode.yaml').write_text('shots:\n  - id: s1\n    gen: {prompt: x}\n')
    md = os.path.join(manifests.folder(), manifests.episode_id(str(ep)))
    os.makedirs(md)
    json.dump(dict(_v=4, episode=str(ep), written=now - 10, final=True, label='short',
                   paths=[manifests.to_entry(new, str(ep))]), open(os.path.join(md, 'r.json'), 'w'))
    junk = lambda: {os.path.basename(p) for p, _ in gc.plan(log=lambda m: None, now=time.time() + 2)[0]}
    assert 'OLD.mp4' not in junk() and 'LONE.mp4' not in junk()    # adopted just now: grace period from adoption
    monkeypatch.setenv('VF_GC_DAYS', '0')
    j = junk()
    assert 'OLD.mp4' not in j and 'NEW.mp4' not in j               # its new name is kept, so is the old one
    assert {'LONE.mp4', 'LONE_NEW.mp4'} <= j                        # nothing uses either name any more
    assert os.path.exists(lone_new)


# ------------------------------------------------------------------ MEDIUM 3: aliases survive the sqlite file
def test_alias_survives_deleting_the_sqlite(vfc):
    old = _write(vfc / 'k6' / 'old.mp4', b'clip')
    new = fhash.adopt(old, str(vfc / 'k6' / 'new.mp4'), log=None)
    fhash._DB['conn'].close()
    os.remove(os.path.join(str(vfc), '_fhash.sqlite3'))
    fhash.set_cache_root(str(vfc))                                 # a fresh process: empty table, alias log only
    assert fhash.legacy_abspath(new) == old
    fhash._unalias(new)                                            # undone adoptions are undone in the log too
    fhash.set_cache_root(str(vfc))
    assert fhash.legacy_abspath(new) == new


def test_alias_log_reads_incrementally(vfc):
    a = fhash.adopt(_write(vfc / 'x' / 'a0.png', b'a'), str(vfc / 'x' / 'a1.png'), log=None)
    assert fhash.legacy_abspath(a).endswith('a0.png')
    with open(os.path.join(str(vfc), fhash.ALIAS_LOG), 'a') as f:   # another process appends
        f.write(json.dumps(dict(p='@cache/x/b1.png', l='/old/b0.png', s=None, t=1.0)) + '\n')
        f.write('{"p": "@cache/x/c1.png", "l": "/old/c0')             # half a line: ignored until finished
    idx = fhash._alias_log()
    assert idx['@cache/x/b1.png'][0] == '/old/b0.png' and '@cache/x/c1.png' not in idx


# ------------------------------------------------------------------ MEDIUM 4: version= functions and defaults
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


def test_code_keyed_new_keys_unchanged(vfc):
    import hashlib

    def f(a, b=2, out=None):
        return a
    f.__qualname__ = 'r3_f'
    c = memo._canon(f, (1,), {})
    want = hashlib.blake2b(f'{memo.SALT}|{f.__module__}.r3_f|{memo._code_part(f)}|{memo.fingerprint(c)}'.encode(),
                           digest_size=16).hexdigest()
    assert memo.new_key(f, (1,), {}) == want                        # no defaults part without version=
    memo._VERSIONS[f] = 'v1'
    try:
        assert memo.new_key(f, (1,), {}) != memo.new_key(f, (1,), {'b': 3})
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


# ------------------------------------------------------------------ MEDIUM 5: drive-letter case (Windows paths)
def test_drive_letter_case_swapped_on_a_legacy_miss(vfc, monkeypatch):
    from vf import k6
    d = fhash.cache_dir('k6')
    img = _write(vfc / 't2i' / 'kf.png', b'still')
    rel = os.path.relpath(img, str(vfc))
    rec = lambda drive: dict(repo=drive + '\\vf', cache=drive + '\\vf\\cache')
    monkeypatch.setattr(fhash, 'recorded_roots', lambda: rec('D:'))   # the old build ran as D:\vf ...
    j = _k6_job(img)
    assert fhash.legacy_abspath(img) == 'D:\\vf\\cache' + os.sep + rel
    old_key = k6._clip_key_legacy(j, 'fp8store')
    _write(os.path.join(d, old_key + '.mp4'), b'approved clip')
    monkeypatch.setattr(fhash, 'recorded_roots', lambda: rec('d:'))   # ... this one sees d:\vf
    out = k6._clip_out(j, d)
    assert open(out, 'rb').read() == b'approved clip'
    assert fhash.legacy_abspath(img).startswith('d:')               # the swap is only inside legacy_try
    assert fhash._legacy_raw(out).startswith('d:')                  # stored raw: the variant applies on reading


def test_drive_swap_never_on_paths_without_a_drive(vfc):
    calls = []
    assert fhash.legacy_try(lambda: calls.append(fhash.legacy_abspath(str(vfc / 'a'))) or None) is None
    assert len(calls) == 1                                          # POSIX path: no second pass


# ------------------------------------------------------------------ MEDIUM 6: old entry in another root, not adoptable
def test_old_entry_in_other_root_used_where_it_is(vfc, tmp_path, monkeypatch):
    from vf import k6
    other = tmp_path / 'old_repo_cache'
    monkeypatch.setattr(fhash, 'LEGACY_ROOTS', [str(other)])
    d = fhash.cache_dir('k6')
    os.makedirs(d)
    old = _write(other / 'k6' / 'oldkey.mp4', b'clip')
    monkeypatch.setattr(fhash, '_link_or_copy', lambda s, t: (_ for _ in ()).throw(OSError('read-only')))
    assert k6._adopt_out(d, 'oldkey', 'newkey', 'clip') == old
    assert k6._adopt(d, 'oldkey', 'newkey', 'clip') == old

    calls = []

    @memo.memo_file('global', '.txt')
    def made(x, out=None):
        calls.append(x)
        open(out, 'w').write('new')
    k = memo.new_key(made.__wrapped__, (1,), {})
    lk = memo.legacy_key(made.__wrapped__, (1,), {})
    assert k != lk
    o = _write(other / made.__wrapped__.__qualname__ / (lk + '.txt'), b'old')
    assert made(1) == o and calls == []


# ------------------------------------------------------------------ LOW 7 + 8: key locks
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
    img = _write(vfc / 't2i' / 'kf.png', b'still')
    j = _k6_job(img)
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
    raw = _write(vfc / 'k6' / 'raw.mp4', b'raw')
    k = k6._fin_key(raw, 24, 60.0, True, None, 0.36, None)
    out = os.path.join(fhash.cache_dir('k6fin'), k + '.mp4')
    monkeypatch.setattr(k6, '_finish_make', lambda *a, **kw: (_ for _ in ()).throw(AssertionError('finished twice')))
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


# ------------------------------------------------------------------ LOW 9: old absolute manifests after a move
def test_old_absolute_manifest_mapped_after_move(vfc, tmp_path, monkeypatch):
    monkeypatch.setattr(fhash, 'ROOT', str(tmp_path / 'repo'))     # the repo the old code ran in
    fhash.recorded_roots()
    clip = _write(vfc / 'k6' / 'used.mp4', b'c')
    ep = str(tmp_path / 'repo' / 'series' / 's' / 'ep01')
    m = dict(_v=2, episode=ep, paths=[clip, '/somewhere/else/x.mp4'])
    _move(str(tmp_path / 'repo'), str(tmp_path / 'moved'))
    monkeypatch.setattr(fhash, 'ROOT', str(tmp_path / 'moved'))
    paths, unknown = manifests.entries(m)
    assert paths[0] == str(tmp_path / 'moved' / 'cache' / 'k6' / 'used.mp4')
    assert unknown == ['/somewhere/else/x.mp4']                    # outside every old and new root: still refused
    assert fhash.to_current(ep) == str(tmp_path / 'moved' / 'series' / 's' / 'ep01')
    m2 = dict(_v=3, episode=ep, cache_root='/elsewhere/cache', paths=['/elsewhere/cache/k6/a.mp4'])
    assert manifests.entries(m2) == ([os.path.join(fhash.CACHE_ROOT, 'k6', 'a.mp4')], [])


def test_sqlite_without_src_column_is_upgraded(vfc):
    os.makedirs(str(vfc), exist_ok=True)
    c = sqlite3.connect(os.path.join(str(vfc), '_fhash.sqlite3'))
    c.execute('CREATE TABLE alias(path TEXT PRIMARY KEY, legacy TEXT, made REAL)')   # the previous round's table
    c.commit()
    c.close()
    fhash.set_cache_root(str(vfc))
    old = _write(vfc / 'k6' / 'o.mp4', b'c')
    new = fhash.adopt(old, str(vfc / 'k6' / 'n.mp4'), log=None)
    assert fhash.legacy_abspath(new) == old
    assert any(s == old for n, s, _ in fhash.aliases() if n == new)
