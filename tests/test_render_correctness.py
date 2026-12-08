"""Render correctness: the segment key covers everything that decides the pixels, video stays on the audio's frame
grid, shared layer caches survive parallel shots, and a QC-stopped build is not reported as done."""
import os, shutil, subprocess, sys, threading, time

import numpy as np
import pytest

from vf import build, camera, cut, gpu, layers, memo, render


def _spec(tmp_path, shots, cam=None):
    t, out = 0.0, []
    for i, s in enumerate(shots):
        s = dict(s, id=s.get('id', f'shot{i + 1:02d}'), start=t)
        t += s['dur']
        out.append(s)
    return dict(root=str(tmp_path), series_dir=str(tmp_path), shots=out, look={}, fonts={}, _captions={},
                camera=cam or {}, duration=t, watermark=False)


def _key(spec, i):
    return memo.fingerprint(render.shot_key(spec, i, 'short'))


def test_episode_camera_default_is_in_the_render_key(tmp_path):
    shots = [dict(dur=2.0), dict(dur=2.0, transition=dict(type='fade', dur=0.5))]
    a = _spec(tmp_path, shots, cam=dict(move='push_in', amount=0.06))
    b = _spec(tmp_path, shots, cam=dict(move='push_in', amount=0.12))
    assert camera.settings(a, a['shots'][0]) != camera.settings(b, b['shots'][0])
    assert _key(a, 0) != _key(b, 0)
    assert _key(a, 1) != _key(b, 1)
    # a shot with its own full camera ignores the default; a locked shot too
    own = dict(move='drift', amount=0.02)
    a2 = _spec(tmp_path, [dict(dur=2.0, camera=own)], cam=dict(move='push_in', amount=0.06))
    b2 = _spec(tmp_path, [dict(dur=2.0, camera=own)], cam=dict(move='push_in', amount=0.06, ease='lin'))
    assert _key(a2, 0) != _key(b2, 0)   # ease is not in the shot's own dict: the default fills it
    a3 = _spec(tmp_path, [dict(dur=2.0, camera=False)], cam=dict(move='push_in'))
    b3 = _spec(tmp_path, [dict(dur=2.0, camera=False)], cam=dict(move='pull_out'))
    assert _key(a3, 0) == _key(b3, 0)


class _Writer:
    frames = []

    def __init__(self, path, W, H, fps, **kw):
        self.n = 0

    def write(self, nv12):
        self.n += 1

    def close(self):
        _Writer.frames.append(self.n)

    def kill(self):
        pass


@pytest.mark.parametrize('dur,fps', [(0.99, 60), (1.45, 30), (0.7333, 24)])
def test_segment_frames_follow_the_episode_frame_grid(tmp_path, monkeypatch, dur, fps):
    monkeypatch.setattr(render, 'Writer', _Writer)
    _Writer.frames = []
    spec = _spec(tmp_path, [dict(dur=dur) for _ in range(12)])
    for i in range(len(spec['shots'])):
        out = str(tmp_path / f'{i}.mp4')
        render.render_segment.__wrapped__(None, i, 'short', fps, 0.05, 'x', [], out=out, _spec=spec)
    assert sum(_Writer.frames) == round(spec['duration'] * fps)   # rounding each shot alone drifted 0.27-0.67 s


def test_mask_and_sequence_files_are_render_inputs(tmp_path):
    (tmp_path / 'masks').mkdir()
    (tmp_path / 'masks' / 'sign.png').write_bytes(b'm')
    (tmp_path / 'depth.png').write_bytes(b'd')
    (tmp_path / 'seq').mkdir()
    for k in range(3):
        (tmp_path / 'seq' / f'f{k}.png').write_bytes(bytes([k]))
    spec = _spec(tmp_path, [dict(dur=1.0, layers=[
        dict(type='image', src='seq/f0.png', mask='masks/sign.png', depth='depth.png'),
        dict(type='sprite', src='seq/*.png'),
        dict(type='grade', short=dict(mask='masks/sign.png'))])])
    deps = render.shot_deps(spec, 0)
    want = ['masks/sign.png', 'depth.png', 'seq/f0.png', 'seq/f1.png', 'seq/f2.png']
    assert deps == sorted(os.path.abspath(tmp_path / w) for w in want)


def test_cpu_and_gpu_compositing_have_their_own_key(monkeypatch):
    try:
        monkeypatch.setattr(gpu, 'GPU', True)
        render.renderer_code.cache_clear()
        a = render.renderer_code()
        monkeypatch.setattr(gpu, 'GPU', False)
        render.renderer_code.cache_clear()
        b = render.renderer_code()
    finally:
        render.renderer_code.cache_clear()
    assert a != b and b.endswith('.np')


def test_layer_cache_is_thread_safe(monkeypatch):
    sw = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    c = layers._LRU(4, max_bytes=10 * 40)
    errs = []

    def work(seed):
        rng = np.random.default_rng(seed)
        try:
            for _ in range(3000):
                k = int(rng.integers(0, 12))
                v = c.get(k, lambda: np.zeros(10, np.float32))
                assert v.nbytes == 40
        except Exception as e:   # noqa: BLE001
            errs.append(e)
    try:
        ts = [threading.Thread(target=work, args=(s,)) for s in range(6)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    finally:
        sys.setswitchinterval(sw)
    assert not errs
    assert c.bytes == sum(v.nbytes for v in c.d.values()) and len(c.d) <= 4


@pytest.mark.skipif(not shutil.which('ffmpeg'), reason='needs ffmpeg')
def test_concat_path_with_a_quote(tmp_path):
    d = tmp_path / "O'Brien's eps"
    d.mkdir()
    parts = []
    for k in range(2):
        p = str(d / f'seg {k}.mp4')
        subprocess.run(['ffmpeg', '-y', '-v', 'error', '-f', 'lavfi', '-i', 'color=c=gray:s=64x64:r=10:d=0.5',
                        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', p], check=True)
        parts.append(p)
    out = str(d / 'out.mp4')
    build.concat(parts, None, out)
    r = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0', '-show_entries',
                        'stream=nb_read_frames', '-of', 'csv=p=0', out], capture_output=True, text=True)
    assert r.stdout.strip() == '10'


def test_build_exits_1_when_qc_stops_an_output(tmp_path, monkeypatch, capsys):
    ep = tmp_path / 'episode.yaml'
    ep.write_text('title: x\n')
    monkeypatch.setattr(build, 'gpu_slot', lambda *a, **k: None)
    monkeypatch.setattr(build, 'build', lambda *a, **k: {'short': dict(out=None, qc=[], parts=[]),
                                                         'yt': dict(out=str(tmp_path / 'x_yt.mp4'))})
    with pytest.raises(SystemExit) as e:
        build.main(['build', str(ep), '--formats', 'short,yt'])
    assert e.value.code == 1
    assert 'short' in capsys.readouterr().out
    monkeypatch.setattr(build, 'build', lambda *a, **k: {'short': dict(out=str(tmp_path / 'x_short.mp4'))})
    build.main(['build', str(ep), '--formats', 'short'])   # every output written: returns (exit 0)


def test_cut_refuses_a_stale_render(tmp_path, monkeypatch):
    ep = tmp_path / 'ep01'
    (ep / 'out').mkdir(parents=True)
    old = ep / 'out' / 'x_short.mp4'
    old.write_bytes(b'old')
    t = time.time() - 3600
    os.utime(old, (t, t))
    monkeypatch.setattr(cut.subprocess, 'run', lambda *a, **k: subprocess.CompletedProcess(a, 0))
    with pytest.raises(SystemExit, match='no new short'):
        cut._build(str(ep / 'episode.yaml'), ['short'], lambda m: None)
    os.utime(old, None)   # a build that rewrote it
    assert cut._build(str(ep / 'episode.yaml'), ['short'], lambda m: None) == {'short': str(old)}


def test_render_key_does_not_depend_on_cwd_or_cast_records(tmp_path, monkeypatch):
    os.makedirs(tmp_path / 'ep' / 'assets')
    (tmp_path / 'ep' / 'assets' / 'bg.png').write_bytes(b'png')
    spec = _spec(tmp_path / 'ep', [dict(dur=1.0, layers=[dict(type='image', src='assets/bg.png')])])
    monkeypatch.chdir(tmp_path)
    a = _key(spec, 0)
    monkeypatch.chdir(tmp_path / 'ep')   # assets/bg.png now also exists relative to the cwd
    assert _key(spec, 0) == a
    spec['shots'][0]['gen'] = dict(prompt='x', _cast=dict(chosen=str(tmp_path / 'c1.png'), scores=[0.5]))
    b = _key(spec, 0)
    spec['shots'][0]['gen']['_cast'] = dict(chosen=str(tmp_path / 'c2.png'), scores=[0.7])
    assert _key(spec, 0) == b
