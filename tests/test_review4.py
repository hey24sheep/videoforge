"""Review 4 fixes: dispatch tables in code keys, duplicate formats, atomic final files, one render pick, talk keys."""
import os, subprocess, time

import pytest

from vf import build, framecheck, memo, synth, talk
from vf.ui import UsageError


def test_synth_render_key_follows_the_generators_in_its_dispatch_table(monkeypatch):
    memo._code_h.clear()
    a = memo.code_hash(synth.render.__wrapped__)
    real = memo._src
    monkeypatch.setattr(memo, '_src', lambda o: real(o) + ('\n# changed' if o is synth.rain else ''))
    memo._code_h.clear()
    assert memo.code_hash(synth.render.__wrapped__) != a   # editing rain() re-makes rain wavs
    memo._code_h.clear()


def test_duplicate_formats_collapse():
    from vf import mcp_server
    assert build.check_formats('short,short,yt') == ['short', 'yt']
    assert mcp_server._fmts('short, short') == 'short'


def test_failed_join_leaves_no_final_file(tmp_path, monkeypatch):
    out = str(tmp_path / 'ep_short.mp4')

    def killed(cmd, **kw):   # ffmpeg wrote part of its output, then died
        open(cmd[-1], 'wb').write(b'trunc')
        raise subprocess.CalledProcessError(1, cmd)
    monkeypatch.setattr(build.subprocess, 'run', killed)
    with pytest.raises(subprocess.CalledProcessError):
        build.concat([str(tmp_path / 'a.mp4')], None, out)
    assert not os.path.exists(out)


def test_renders_prefer_a_final_and_framecheck_matches(tmp_path):
    o = tmp_path / 'out'
    o.mkdir()
    for i, n in enumerate(['ep_short.mp4', 'ep_short_preview.mp4', 'ep_short_FULL.mp4', 'ep_short.part.mp4']):
        (o / n).write_bytes(b'x')
        os.utime(o / n, (time.time() + i, time.time() + i))   # the preview is newer than the final
    assert build.renders(str(o)) == [('short', str(o / 'ep_short.mp4'))]
    (tmp_path / 'episode.yaml').write_text('shots: []\n')
    assert framecheck._video(str(tmp_path / 'episode.yaml'), None) == str(o / 'ep_short.mp4')
    for f in o.iterdir():
        f.unlink()
    with pytest.raises(UsageError):   # exit 2, not an internal error
        framecheck._video(str(tmp_path / 'episode.yaml'), None)


def test_talk_settings_key_only_when_changed(tmp_path, monkeypatch):
    img = tmp_path / 'kf.png'
    img.write_bytes(b'png')
    monkeypatch.setattr(talk, '_C', lambda: str(tmp_path))
    a = talk._clip_path(str(img), str(img), 'p', 1, 8, 2.0, None, 1.5)
    assert talk._changed(size=talk.SIZE, pad=talk.PAD, ws_cap=talk.WS_CAP, shift=talk.SHIFT) == []
    monkeypatch.setattr(talk, 'SIZE', '512x896')
    assert talk._clip_path(str(img), str(img), 'p', 1, 8, 2.0, None, 1.5) != a
