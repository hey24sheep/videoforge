"""VF_RENDER_JOBS > 1 renders the same bytes as one job at a time (shots share layer caches across threads)."""
import hashlib, os, shutil, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EP = """title: Par
dialogue: []
shots:
- id: a
  dur: 0.4
  layers:
  - {type: gradient, top: '#203040', bottom: '#000000'}
  - {type: text, text: One, size: 0.06}
- id: b
  dur: 0.4
  transition: {type: fade, dur: 0.2}
  camera: {move: push_in, amount: 0.05}
  layers:
  - {type: gradient, top: '#402010', bottom: '#000000', glow: '#ff9a4a'}
  - {type: rain}
- id: c
  dur: 0.4
  layers:
  - {type: gradient, top: '#103020', bottom: '#000000'}
  - {type: text, text: Three, size: 0.06}
"""


def _build(tmp, name, jobs):
    ep = tmp / 'series' / 'par' / name
    os.makedirs(ep)
    (tmp / 'series' / 'par' / 'series.yaml').write_text('name: par\n')
    (ep / 'episode.yaml').write_text(EP)
    env = dict(os.environ, VF_GPU='0', VF_ENCODER='cpu', VF_THERMAL='0', VF_GC='0', VF_RENDER_JOBS=str(jobs),
               VF_GLOBAL_CACHE=str(tmp / f'cache_{name}'), PYTHONPATH=ROOT)
    r = subprocess.run([sys.executable, '-m', 'vf', 'build', str(ep / 'episode.yaml'), '--formats', 'short',
                        '--preview'], cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    outs = [f for f in os.listdir(ep / 'out') if f.endswith('.mp4')]
    assert len(outs) == 1, outs
    return hashlib.md5(open(ep / 'out' / outs[0], 'rb').read()).hexdigest()


def test_parallel_render_matches_serial(tmp_path):
    if not shutil.which('ffmpeg'):
        import pytest
        pytest.skip('ffmpeg missing')
    assert _build(tmp_path, 'serial', 1) == _build(tmp_path, 'par3', 3)
