"""The CPU clip engine `fastwan` (vf/gen/fastwan_batch.py): registry entry, cache key, runner helpers."""
import json, os, shutil, subprocess

import numpy as np
import pytest

from vf import engines, k6
from vf.gen import fastwan_batch as fw

BASE = dict(image='a.png', prompt='candles flicker', seed=1, frames=49, width=480, height=832)


def test_registered_and_runs_in_gen_venv():
    e = engines.get('fastwan')
    assert e.runner == 'batch' and e.module == 'vf.gen.fastwan_batch' and e.venv == 'gen' and e.fps == 24
    assert e.portrait_size({}) == (480, 832)
    assert e.portrait_size({'k6_size': [384, 672]}) == (384, 672)


def test_device_and_vae_settings_are_in_the_key(monkeypatch):
    monkeypatch.setattr(k6, '_fhash', lambda p: f'H({os.path.basename(p)})')
    j = dict(BASE, profile='k6', engine='fastwan')
    for v in ('VF_FASTWAN_DEVICE', 'VF_FASTWAN_VAE'):
        monkeypatch.delenv(v, raising=False)
    a = k6._clip_key(j)
    assert a != k6._clip_key(dict(j, engine='wan'))
    monkeypatch.setenv('VF_FASTWAN_DEVICE', 'cuda')
    assert k6._clip_key(j) != a
    monkeypatch.setenv('VF_FASTWAN_DEVICE', 'cpu')
    assert k6._clip_key(j) == a
    monkeypatch.setenv('VF_FASTWAN_VAE', 'tiny')       # the default
    assert k6._clip_key(j) == a
    monkeypatch.setenv('VF_FASTWAN_VAE', 'bf16')
    assert k6._clip_key(j) != a


def test_frames_and_sizes_snap_to_the_model_grid():
    assert [fw.frames_4k1(n) for n in (1, 2, 5, 48, 49, 50)] == [1, 5, 5, 49, 49, 53]
    assert (fw.snap32(480), fw.snap32(500), fw.snap32(10)) == (480, 480, 32)


def test_keyframe_is_cover_cropped(tmp_path):
    from PIL import Image
    p = tmp_path / 'k.png'
    Image.new('RGB', (1080, 1920), (200, 10, 10)).save(p)
    im = fw._load_image(str(p), 480, 832)
    assert im.size == (480, 832) and im.getpixel((240, 416)) == (200, 10, 10)
    Image.new('RGB', (1920, 1080)).save(p)
    assert fw._load_image(str(p), 480, 832).size == (480, 832)


@pytest.mark.skipif(not shutil.which('ffmpeg'), reason='needs ffmpeg')
def test_write_mp4_frame_count(tmp_path):
    out = str(tmp_path / 'c.mp4')
    fw._write_mp4(np.zeros((9, 64, 32, 3), np.uint8), out)
    n = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0', '-show_entries',
                        'stream=nb_read_frames,width,height', '-of', 'json', out], capture_output=True, text=True)
    s = json.loads(n.stdout)['streams'][0]
    assert (int(s['nb_read_frames']), s['width'], s['height']) == (9, 32, 64)


def test_module_imports_without_torch():
    # the main interpreter imports engines; the runner itself loads torch only inside main()
    src = open(fw.__file__, encoding='utf-8').read().split('def main')[0]
    assert 'import torch' not in src and 'import diffusers' not in src


def test_engine_implies_the_k6_profile():
    from vf.stages import profile_of
    assert profile_of({}, {'engine': 'fastwan'}) == 'k6'
    assert profile_of({'models': {'video_profile': 'fast'}}, {'engine': 'ltx'}) == 'k6'
    assert profile_of({}, {'engine': 'ltx', 'profile': 'fast'}) == 'fast'   # an explicit profile wins
    assert profile_of({}, {}) == 'fast'
    assert profile_of({}, {'_last': 'b.png'}) == 'quality'
    assert profile_of({'models': {'video_profile': 'k6'}}, {}) == 'k6'


def test_lint_warns_only_for_an_explicit_other_profile():
    from vf import lint
    spec = {'gen': {}, 'models': {}, 'dialogue': []}
    rules = lambda g: lint._engine_rules(spec, {'id': 's1', 'gen': g}, g)
    assert not [w for w in rules({'engine': 'fastwan'}) if 'only acts' in w[2]]
    assert [w for w in rules({'engine': 'fastwan', 'profile': 'fast'}) if 'only acts' in w[2]]


def test_match_first_undoes_a_grade_jump():
    from vf.gen.fastwan_batch import match_first
    rng = np.random.default_rng(1)
    f0 = rng.integers(40, 200, (16, 16, 3)).astype(np.float32)
    hot = np.clip((f0 - 120) * 1.4 + 130, 0, 255)          # frames 1.. graded harder (contrast + brightness)
    fr = np.stack([f0] + [hot] * 5).round().astype(np.uint8)
    out = match_first(fr)
    assert (out[0] == fr[0]).all()                          # the keyframe is kept as is
    assert np.abs(out[1:].astype(int) - fr[0].astype(int)).mean() < 2
    flat = np.full((3, 4, 4, 3), 90, np.uint8)              # no spread to match: left alone, no blow-up
    assert (match_first(flat) == flat).all()


@pytest.mark.skipif(not shutil.which('ffmpeg'), reason='needs ffmpeg')
def test_finish_without_nvidia_gpu_holds_frames(tmp_path, monkeypatch):
    raw = str(tmp_path / 'raw.mp4')
    fw._write_mp4(np.full((25, 64, 32, 3), 90, np.uint8), raw)    # 25 frames at 24 fps
    monkeypatch.setattr(k6, '_nvidia', lambda: True)
    gpu_key = k6._fin_key(raw, 24, 60, True, None, 0.36, None)
    monkeypatch.setattr(k6, '_nvidia', lambda: False)
    assert k6._fin_key(raw, 24, 60, True, None, 0.36, None) != gpu_key   # a CPU finish never stands in for a GPU one
    monkeypatch.setattr(k6, '_gen', lambda *a, **k: pytest.fail(f'GPU step called: {a[0][0]}'))
    out = k6.finish(raw, 24, 60, expo=0.36, log=lambda *a: None)
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-count_frames', '-show_entries',
                        'stream=nb_read_frames,r_frame_rate,width', '-of', 'csv=p=0', out], capture_output=True, text=True)
    w, rate, n = r.stdout.strip().split(',')
    assert (w, rate) == ('32', '60/1') and abs(int(n) - 63) <= 2   # same time span at 60 fps, not upscaled
