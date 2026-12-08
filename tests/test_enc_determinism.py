"""CPU encodes are bit-identical run to run (libx264 with a VBV cap and threads was not)."""
import hashlib, shutil, subprocess

import numpy as np
import pytest

from vf import enc


@pytest.mark.skipif(not shutil.which('ffmpeg'), reason='needs ffmpeg')
@pytest.mark.parametrize('args', ['master', 'intermediate', 'join'])
def test_cpu_encode_is_deterministic(tmp_path, monkeypatch, args):
    monkeypatch.setenv('VF_ENCODER', 'cpu')
    enc.nvenc.cache_clear()
    try:
        a = {'master': lambda: enc.master(320, 240, 30), 'intermediate': enc.intermediate, 'join': enc.join}[args]()
        rng = np.random.default_rng(0)
        raw = (rng.random((40, 320 * 240 * 3 // 2)) * 255).astype(np.uint8).tobytes()
        hs = set()
        for k in range(3):
            out = str(tmp_path / f'{k}.mp4')
            subprocess.run(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'nv12', '-s', '320x240', '-r',
                            '30', '-i', '-'] + a + ['-an', out], input=raw, check=True)
            hs.add(hashlib.md5(subprocess.run(['ffmpeg', '-v', 'error', '-i', out, '-f', 'framemd5', '-'],
                                              capture_output=True).stdout).hexdigest())
        assert len(hs) == 1
    finally:
        enc.nvenc.cache_clear()


def test_cpu_master_has_no_vbv_cap(monkeypatch):
    # random frames do not always show it: VBV + threads gave a different file on real footage 1 run in 3
    monkeypatch.setenv('VF_ENCODER', 'cpu')
    enc.nvenc.cache_clear()
    try:
        a = enc.master(1080, 1920, 30)
        assert '-maxrate' not in a and '-bufsize' not in a
    finally:
        enc.nvenc.cache_clear()
