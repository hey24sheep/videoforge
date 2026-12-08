"""vf/gc.py: grace period, progressive/partial manifests, any-manifest protection, episode discovery, yaml pins."""
import json, os, sys, time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from vf import fhash, gc, manifests, memo  # noqa: E402

DAY = 86400.0


@pytest.fixture
def gcenv(tmp_path, monkeypatch):
    """A fake repo (series/) + cache in tmp; no live builds, no GPU lock."""
    old = fhash.CACHE_ROOT
    repo = tmp_path / 'repo'
    cache = repo / 'cache'
    os.makedirs(repo / 'series')
    fhash.set_cache_root(str(cache))
    monkeypatch.setattr(gc, 'ROOT', str(repo))
    monkeypatch.setenv('VF_STATE_DIR', str(repo / 'cache'))
    import vf.gpulock as gl
    monkeypatch.setattr(gl, 'owner', lambda: None)
    monkeypatch.delenv('VF_GC_DAYS', raising=False)
    manifests._RUN.update(root=None, id=None, paths=set(), dirty=False)
    yield repo
    manifests._RUN.update(root=None, id=None, paths=set(), dirty=False)
    fhash.set_cache_root(old)


def _f(path, age_days, now, data=b'x'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(data)
    t = now - age_days * DAY
    os.utime(path, (t, t))
    return str(path)


def _episode(repo, rel, gen=True):
    ep = repo / rel
    os.makedirs(ep, exist_ok=True)
    (ep / 'episode.yaml').write_text('shots:\n  - id: s1\n' + ('    gen: {prompt: x}\n' if gen else ''))
    return str(ep)


def _manifest(ep, paths, written, final=True, label='short', name=None):
    d = os.path.join(manifests.folder(), manifests.episode_id(ep))
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, (name or f'run_{written:.0f}_{label}') + '.json')
    json.dump(dict(_v=3, episode=os.path.abspath(ep), written=written, final=final, label=label,
                   paths=[os.path.abspath(x) for x in paths]), open(p, 'w'))
    return p


def _junk(now=None):
    junk, why = gc.plan(log=lambda m: None, now=now)
    assert why is None, why
    return {os.path.basename(p) for p, _ in junk}


def test_grace_period_by_last_use(gcenv, monkeypatch):
    now = time.time()
    ep = _episode(gcenv, 'series/s/ep01')
    k6 = fhash.cache_dir('k6')
    old_unused = _f(os.path.join(k6, 'old.mp4'), 40, now)
    recent_unused = _f(os.path.join(k6, 'recent.mp4'), 5, now)
    old_but_used = _f(os.path.join(k6, 'used.mp4'), 200, now)
    _manifest(ep, [old_but_used], now - 3 * DAY, label='short')
    _manifest(ep, [], now - 1 * DAY, label='short')   # latest build no longer uses it: still used 3 days ago
    assert _junk(now) == {'old.mp4'}
    monkeypatch.setenv('VF_GC_DAYS', '2')
    assert _junk(now) == {'old.mp4', 'recent.mp4', 'used.mp4'}


def test_removed_shot_then_put_back_keeps_clip(gcenv):
    """(a) remove a shot / swap a pick and build -> the old clip stays for the grace period."""
    now = time.time()
    ep = _episode(gcenv, 'series/s/ep01')
    clip = _f(os.path.join(fhash.cache_dir('k6fin'), 'shot3.mp4'), 60, now)
    _manifest(ep, [clip], now - 2 * DAY)
    _manifest(ep, [], now - 1 * DAY)
    assert 'shot3.mp4' not in _junk(now)


def test_crashed_build_partial_manifest_protects(gcenv):
    """(b) ep A crashes after new clips (partial manifest), ep B succeeds later -> A's clips stay."""
    now = time.time()
    a = _episode(gcenv, 'series/s/epA')
    b = _episode(gcenv, 'series/s/epB')
    new_a = _f(os.path.join(fhash.cache_dir('k6'), 'a_new.mp4'), 45, now)   # old mtime on purpose (a hard-linked copy)
    _manifest(a, [], now - 100 * DAY, label='short')
    _manifest(a, [new_a], now - 90 * DAY, final=False, label=None)          # partial, newer than A's last success
    _manifest(b, [], now, label='short')
    assert 'a_new.mp4' not in _junk(now)


def test_latest_final_and_newer_partial_beyond_grace(gcenv):
    now = time.time()
    ep = _episode(gcenv, 'series/s/ep01')
    d = fhash.cache_dir('k6')
    A, B, C, D = (_f(os.path.join(d, n + '.mp4'), 100, now) for n in 'ABCD')
    old_final = _manifest(ep, [C], now - 90 * DAY, label='short')
    _manifest(ep, [A], now - 60 * DAY, label='short')
    _manifest(ep, [B], now - 50 * DAY, final=False, label=None)
    assert _junk(now) == {'C.mp4', 'D.mp4'}
    assert old_final in gc.plan.stale


def test_progressive_manifest_from_touch(gcenv, monkeypatch):
    monkeypatch.setattr(manifests, 'FLUSH_S', 0.0)
    now = time.time()
    ep = _episode(gcenv, 'series/s/ep01')
    clip = _f(os.path.join(fhash.cache_dir('k6'), 'live.mp4'), 50, now)
    memo.set_project(ep)
    memo.touch(clip)   # no final manifest at all: the build is still running (or crashed)
    assert 'live.mp4' not in _junk(now)


def test_episode_without_manifest_blocks(gcenv):
    now = time.time()
    _f(os.path.join(fhash.cache_dir('k6'), 'x.mp4'), 50, now)
    _episode(gcenv, 'series/s/ep09')
    junk, why = gc.plan(log=lambda m: None, now=now)
    assert junk == [] and 'no manifest' in why


def test_live_build_refuses(gcenv):
    now = time.time()
    _f(os.path.join(fhash.cache_dir('k6'), 'x.mp4'), 50, now)
    from vf.procid import builds_dir
    os.makedirs(builds_dir(), exist_ok=True)
    import subprocess
    p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
    try:
        json.dump(dict(pid=p.pid, since=time.time()), open(os.path.join(builds_dir(), f'{p.pid}.json'), 'w'))
        junk, why = gc.plan(log=lambda m: None, now=now)
        assert junk == [] and 'another build' in why
    finally:
        p.kill()


def test_nested_relative_posix_pins_and_private_series(gcenv, tmp_path):
    now = time.time()
    d = fhash.cache_dir('k6')
    rel_pin = _f(os.path.join(d, 'rel.mp4'), 90, now)
    posix_pin = _f(os.path.join(d, 'posix.mp4'), 90, now)
    priv_pin = _f(os.path.join(d, 'private.mp4'), 90, now)
    _f(os.path.join(d, 'free.mp4'), 90, now)
    ep = _episode(gcenv, 'series/s/ep01')
    intro = _episode(gcenv, 'series/s/ep01/intro')                       # nested episode
    rel = os.path.relpath(rel_pin, intro)
    with open(os.path.join(intro, 'episode.yaml'), 'a') as f:
        f.write(f'    image: {rel}\n')
    with open(os.path.join(ep, 'episode.yaml'), 'a') as f:
        f.write(f'    video: "{posix_pin}"\n')
    priv = _episode(tmp_path, 'elsewhere/myshow/ep02')               # outside series/: known from its manifest
    with open(os.path.join(priv, 'episode.yaml'), 'a') as f:
        f.write(f'    image: {os.path.relpath(priv_pin, priv)}\n')
    for e in (ep, intro, priv):
        _manifest(e, [], now - 40 * DAY)
    assert _junk(now) == {'free.mp4'}


def test_old_project_manifest_still_counts(gcenv):
    now = time.time()
    ep = _episode(gcenv, 'series/s/ep01')
    clip = _f(os.path.join(fhash.cache_dir('k6'), 'v2.mp4'), 90, now)
    os.makedirs(os.path.join(ep, '.vfcache'))
    json.dump({'_v': 2, 'short': [clip]}, open(os.path.join(ep, '.vfcache', 'manifest.json'), 'w'))
    os.utime(os.path.join(ep, '.vfcache', 'manifest.json'), (now - 80 * DAY, now - 80 * DAY))
    assert _junk(now) == set()


def test_stray_temp_files_go_after_an_hour(gcenv):
    now = time.time()
    ep = _episode(gcenv, 'series/s/ep01')
    _manifest(ep, [], now)
    d = fhash.cache_dir('k6')
    p = _f(os.path.join(d, 'abc.mp4.1234t5678rabcdef.tmp'), 0, now)
    os.utime(p, (now - 7200, now - 7200))
    _f(os.path.join(d, 'fresh.mp4.99t1r000000.tmp'), 0, now)
    assert _junk(now) == {'abc.mp4.1234t5678rabcdef.tmp'}


def test_project_manifest_survives_a_moved_repo(gcenv, tmp_path, monkeypatch):
    """build.project_manifest writes '@cache/' / '@ep/' entries: after the repo (and its cache) moved, gc still knows
    which files the build used instead of refusing forever on absolute paths."""
    import shutil
    from vf import build
    now = time.time()
    ep = _episode(gcenv, 'series/s/ep01')
    clip = _f(os.path.join(fhash.cache_dir('k6'), 'used.mp4'), 90, now)
    _f(os.path.join(fhash.cache_dir('k6'), 'unused.mp4'), 90, now)
    seg = _f(os.path.join(ep, '.vfcache', 'seg', 'a.mp4'), 90, now)
    monkeypatch.setattr(memo, 'TOUCHED', {clip})
    m, made = build.project_manifest(ep, {'short': {'parts': [seg]}}, None)
    assert m['_v'] == manifests.VERSION and '@cache/k6/used.mp4' in m['short'] and '@ep/.vfcache/seg/a.mp4' in m['short']
    assert clip in made['short'] and made['audio'] == []
    mp = os.path.join(ep, '.vfcache', 'manifest.json')
    os.utime(mp, (now - 80 * DAY, now - 80 * DAY))
    moved = tmp_path / 'moved'
    shutil.move(str(gcenv), str(moved))
    fhash.set_cache_root(str(moved / 'cache'))
    monkeypatch.setattr(gc, 'ROOT', str(moved))
    assert _junk(now) == {'unused.mp4'}


def test_project_manifest_upgrades_a_v2_one(gcenv, monkeypatch):
    from vf import build
    now = time.time()
    ep = _episode(gcenv, 'series/s/ep01')
    yt = _f(os.path.join(fhash.cache_dir('k6'), 'yt.mp4'), 1, now)
    os.makedirs(os.path.join(ep, '.vfcache'))
    gone = os.path.join(os.path.dirname(str(gcenv)), 'elsewhere', 'x.mp4')
    json.dump({'_v': 2, 'yt': [yt], 'gone': [gone]}, open(os.path.join(ep, '.vfcache', 'manifest.json'), 'w'))
    monkeypatch.setattr(memo, 'TOUCHED', set())
    m, _ = build.project_manifest(ep, {'short': {'parts': []}}, None)
    assert m['yt'] == ['@cache/k6/yt.mp4'] and 'gone' not in m and m['short'] == []


@pytest.mark.skipif(os.name == 'nt', reason='the non-Windows move to _trash')
def test_apply_off_windows_says_where_files_went(gcenv):
    now = time.time()
    ep = _episode(gcenv, 'series/s/ep01')
    _manifest(ep, [], now - 40 * DAY)
    old = _f(os.path.join(fhash.cache_dir('k6'), 'old.mp4'), 90, now)
    logs = []
    gc.collect(log=logs.append)
    assert any(os.path.join(str(gcenv), '_trash') in m for m in logs) and os.path.exists(old)
    logs.clear()
    assert gc.collect(apply=True, log=logs.append) > 0
    assert not os.path.exists(old)
    msg = logs[-1]
    assert 'Recycle Bin has no room' not in msg and 'no Recycle Bin on this system' in msg
    assert os.path.join(str(gcenv), '_trash') in msg and 'moved 1 unused file(s)' in msg


def test_stray_leftovers_of_a_kept_clip_are_collected(gcenv):
    """A hard-killed make leaves <kept>.part.mp4 / <kept>.<pid>...tmp.mp4 beside the kept clip: not its sidecars."""
    now = time.time()
    ep = _episode(gcenv, 'series/s/ep01')
    d = fhash.cache_dir('k6')
    kept = _f(os.path.join(d, 'key.mp4'), 0, now)
    _manifest(ep, [kept], now)
    for n in ('key.mp4.part.mp4', 'key.mp4.12t34r5678ab.tmp.mp4'):
        p = _f(os.path.join(d, n), 0, now)
        os.utime(p, (now - 7200, now - 7200))
    _f(os.path.join(d, 'key.mp4.qc.json'), 40, now)   # a real sidecar stays
    assert _junk(now) == {'key.mp4.part.mp4', 'key.mp4.12t34r5678ab.tmp.mp4'}
