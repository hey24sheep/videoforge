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
    monkeypatch.setenv('VF_FASTWAN_VAE', 'fp32')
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
