"""vf check result cache keys: the checker's code is part of the key; a failed decode is never cached."""
import os, sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from vf import checks, fhash  # noqa: E402


@pytest.fixture
def chk(tmp_path, monkeypatch):
    old = fhash.CACHE_ROOT
    fhash.set_cache_root(str(tmp_path / 'cache'))
    monkeypatch.setattr(checks, 'CHECK_CACHE', str(tmp_path / 'cache' / 'check'))
    yield tmp_path
    fhash.set_cache_root(old)


def test_check_key_changes_with_checker_source(chk, monkeypatch):
    src = chk / 'fake_checker.py'
    src.write_text('THRESHOLD = 1\n')
    monkeypatch.setitem(checks.CHECKER_SRC, 'silent_mouth', (str(src),))   # absolute: os.path.join keeps it
    shot = chk / 'shot.mp4'
    shot.write_bytes(b'frames')
    k1 = checks._ckey('silent_mouth_v1', str(shot), code=checks._checker('silent_mouth'))
    assert k1 == checks._ckey('silent_mouth_v1', str(shot), code=checks._checker('silent_mouth'))
    src.write_text('THRESHOLD = 2\n')
    k2 = checks._ckey('silent_mouth_v1', str(shot), code=checks._checker('silent_mouth'))
    assert k1 != k2
    src.write_text('THRESHOLD = 2\r\n')   # a CRLF checkout of the same code: same key
    assert checks._ckey('silent_mouth_v1', str(shot), code=checks._checker('silent_mouth')) == k2


def test_real_checker_sources_exist():
    for gate, files in checks.CHECKER_SRC.items():
        for f in files:
            assert os.path.exists(os.path.join(ROOT, f)), (gate, f)


def test_props_key_includes_question_text():
    a = checks._checker('props', '["Is a lantern visible?"]')
    b = checks._checker('props', '["Is a lantern held?"]')
    assert a != b and a == checks._checker('props', '["Is a lantern visible?"]')


def test_failed_decode_is_not_cached(chk):
    k = checks._fkey('props_v1_lantern', str(chk / 'missing.mp4'), 0.0, 1.0, code='abc')
    assert k is None
    checks._cput(k, {'ok': True})          # no shared "empty md5" entry is written
    assert checks._cget(k) is None
    assert not os.path.exists(checks.CHECK_CACHE) or os.listdir(checks.CHECK_CACHE) == []


def test_decoded_frames_key(chk):
    import shutil, subprocess
    if not shutil.which('ffmpeg'):
        pytest.skip('ffmpeg not installed')
    v = str(chk / 'v.mp4')
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc=size=96x64:rate=10', '-t', '1',
                    '-pix_fmt', 'yuv420p', v], check=True)
    k1 = checks._fkey('props_v1_x', v, 0.0, 0.5, code='c1')
    k2 = checks._fkey('props_v1_x', v, 0.0, 0.5, code='c2')
    assert k1 and k2 and k1 != k2 and k1 == checks._fkey('props_v1_x', v, 0.0, 0.5, code='c1')
    checks._cput(k1, {'ok': True, 'answers': []})
    assert checks._cget(k1) == {'ok': True, 'answers': []}
