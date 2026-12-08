"""`vf cut` (vf/cut.py) and `vf check`'s default file pick: which render is the episode, the refusal when only release
files are on disk, and the cold-open order with a finished intro video. CPU only (tiny ffmpeg-made clips)."""
import json, os, subprocess

import pytest
import yaml

from vf import cut as C, enc
from vf.ui import UsageError


def _touch(d, names):
    os.makedirs(d, exist_ok=True)
    for i, n in enumerate(names):
        p = os.path.join(d, n)
        open(p, 'wb').close()
        os.utime(p, (1000 + i, 1000 + i))   # later in the list = newer


def test_newest_skips_release_files(tmp_path):
    # the release files `vf cut` writes are newer than the render and end with the same _<fmt>.mp4
    _touch(tmp_path / 'out', ['my_ep_yt.mp4', 'my_ep_short.mp4', 'my_ep_yt_preview.mp4', 'Demo_ep02_MyEp_FULL.mp4',
                              'Demo_ep02_MyEp_FULL_phone.mp4', 'Demo_ep02_MyEp_FULL_yt.mp4',
                              'Demo_ep02_MyEp_FULL_yt_phone.mp4'])
    assert os.path.basename(C._newest(str(tmp_path), 'yt')) == 'my_ep_yt.mp4'
    assert os.path.basename(C._newest(str(tmp_path), 'short')) == 'my_ep_short.mp4'


def test_newest_refuses_when_only_a_release_is_on_disk(tmp_path):
    _touch(tmp_path / 'out', ['Demo_ep02_MyEp_FULL_yt.mp4', 'Demo_ep02_MyEp_FULL_yt_phone.mp4', 'my_ep_yt_preview.mp4'])
    with pytest.raises(UsageError, match='no yt render'):
        C._newest(str(tmp_path), 'yt')


def test_check_default_pick_keeps_a_title_with_phone(tmp_path, monkeypatch):
    # slug() lowercases the title: "The Phone Booth" renders the_phone_booth_yt.mp4; only cut's copies are skipped
    ep = tmp_path / 'ep01' / 'episode.yaml'
    _touch(tmp_path / 'ep01' / 'out', ['the_phone_booth_yt.mp4', 'Demo_ep01_ThePhoneBooth_FULL_yt.mp4',
                                       'Demo_ep01_ThePhoneBooth_FULL_yt_phone.mp4', 'check.json'])
    ep.write_text('title: The Phone Booth\n')
    seen = []

    def fake_check(yaml_path, video, do_sync, log=print):
        seen.append(os.path.basename(video))
        return dict(pass_=True, video=video)
    import vf.checks
    monkeypatch.setattr(vf.checks, 'check', fake_check)
    from vf import build
    with pytest.raises(SystemExit) as e:
        build.main(['check', str(ep), '--formats', 'yt', '--no-sync'])
    assert e.value.code == 0
    assert seen == ['the_phone_booth_yt.mp4']


def _clip(path, colours, seconds=0.5):
    """A 160x90 clip of solid colour runs (each `seconds` long) with a silent audio track."""
    n = len(colours)
    ins = sum([['-f', 'lavfi', '-i', f'color=c={c}:s=160x90:r=30:d={seconds}'] for c in colours], [])
    fc = ''.join(f'[{i}:v]' for i in range(n)) + f'concat=n={n}:v=1:a=0[v]'
    subprocess.run(['ffmpeg', '-v', 'error', '-y'] + ins + ['-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=stereo',
                    '-filter_complex', fc, '-map', '[v]', '-map', f'{n}:a', '-t', str(n * seconds),
                    '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p', '-c:a', 'aac', str(path)],
                   check=True)


def _rgb_at(path, t):
    r = subprocess.run(['ffmpeg', '-v', 'error', '-ss', str(t), '-i', str(path), '-frames:v', '1', '-vf',
                        'crop=64:64:(iw-64)/2:(ih-64)/2,scale=1:1', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                       capture_output=True, check=True)
    return tuple(r.stdout[:3])


def test_cut_cold_open_with_a_finished_intro_and_a_rerun(tmp_path, monkeypatch):
    monkeypatch.setenv('VF_ENCODER', 'cpu')
    monkeypatch.setenv('VF_ARCHIVE', '0')
    monkeypatch.setattr(enc, 'join', lambda: ['-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '30'])
    monkeypatch.setattr(enc, 'phone', lambda kbps: ['-c:v', 'libx264', '-preset', 'ultrafast', '-b:v', f'{kbps}k'])
    sdir = tmp_path / 'demo'
    (sdir / 'titles').mkdir(parents=True)
    (sdir / 'series.yaml').write_text(yaml.safe_dump({'intro': 'titles/intro.mp4', 'release': {'name': 'Demo'}}))
    _clip(sdir / 'titles' / 'intro.mp4', ['green'])
    root = sdir / 'ep02'
    (root / 'out').mkdir(parents=True)
    ep = root / 'episode.yaml'
    ep.write_text(yaml.safe_dump({'title': 'My Ep', 'episode': {'no': 2, 'title': 'My Ep'},
                                  'release': {'intro_after': 'a'}}))
    (root / 'out' / 'timeline.json').write_text(json.dumps([{'id': 'a', 'start': 0, 'dur': 0.5},
                                                            {'id': 'b', 'start': 0.5, 'dur': 0.5}]))
    _clip(root / 'out' / 'my_ep_yt.mp4', ['red', 'blue'])
    for _ in range(2):   # the second run must join the render again, not the first run's release file
        r = C.cut(str(ep), skip_build=True, no_check=True, formats=('yt',), log=lambda s: None)
        assert os.path.basename(r['full']) == 'Demo_ep02_MyEp_FULL_yt.mp4'
        assert r['dur'] == pytest.approx(1.5, abs=0.1)
    # episode up to the end of shot a, then the intro, then the rest
    red, green, blue = (_rgb_at(r['full'], t) for t in (0.25, 0.75, 1.25))
    assert red[0] > 150 and red[1] < 80 and red[2] < 80
    assert green[1] > 80 and green[0] < 80 and green[2] < 80
    assert blue[2] > 150 and blue[0] < 80 and blue[1] < 80


def test_framecheck_default_pick_keeps_a_title_with_phone(tmp_path):
    from vf import framecheck
    d = tmp_path / 'phone_tales' / 'ep01'   # a series folder named "phone..." must not hide every render
    _touch(d / 'out', ['the_phone_booth_yt.mp4', 'Demo_ep01_ThePhoneBooth_FULL_yt.mp4',
                       'Demo_ep01_ThePhoneBooth_FULL_yt_phone.mp4'])
    assert os.path.basename(framecheck._video(str(d / 'episode.yaml'), None)) == 'the_phone_booth_yt.mp4'


def test_join_gives_a_part_without_audio_silence(tmp_path):
    talk, title = tmp_path / 'talk.mp4', tmp_path / 'title.mp4'
    _clip(talk, ['red'])
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'color=c=blue:s=160x90:r=30:d=0.5',
                    '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p', str(title)], check=True)
    assert not C._has_audio(str(title)) and C._has_audio(str(talk))
    out = tmp_path / 'full.mp4'
    C._join([str(title), str(talk), (str(talk), ['-ss', '0.2'])], 160, 90, str(out), log=lambda m: None)
    assert C._has_audio(str(out))
    assert abs(C._dur(str(out)) - 1.3) < 0.15


@pytest.mark.parametrize('flags', [dict(no_check=True), dict(skip_build=True)])
def test_unchecked_or_skip_build_release_pins_nothing(tmp_path, monkeypatch, flags):
    """pins come only from a checked release of a build made by this cut (review 9)"""
    from vf import picks
    monkeypatch.setenv('VF_ENCODER', 'cpu')
    monkeypatch.setenv('VF_ARCHIVE', '0')
    monkeypatch.setattr(enc, 'join', lambda: ['-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '30'])
    monkeypatch.setattr(enc, 'phone', lambda kbps: ['-c:v', 'libx264', '-preset', 'ultrafast', '-b:v', f'{kbps}k'])
    root = tmp_path / 'demo' / 'ep01'
    (root / 'out').mkdir(parents=True)
    (tmp_path / 'demo' / 'series.yaml').write_text('{}')
    ep = root / 'episode.yaml'
    ep.write_text(yaml.safe_dump({'title': 'E'}))
    _clip(root / 'out' / 'e_yt.mp4', ['red'])
    calls, logs = [], []
    monkeypatch.setattr(picks, 'pin_takes', lambda *a, **k: calls.append(a))
    monkeypatch.setattr(C, '_build', lambda y, formats, log, mark=True: {f: str(root / 'out' / 'e_yt.mp4') for f in formats})
    monkeypatch.setattr(C.subprocess, 'run', _ok_check(C.subprocess.run))
    r = C.cut(str(ep), formats=('yt',), log=logs.append, **flags)
    assert r['ok'] and calls == [] and any('takes not pinned' in x for x in logs)


def _ok_check(run):
    """subprocess.run that passes `vf check` without running it and runs ffmpeg as usual"""
    class R:
        returncode = 0
    return lambda cmd, *a, **k: R() if 'check' in cmd else run(cmd, *a, **k)


def test_checked_cut_pins_the_outro_takes_too(tmp_path, monkeypatch):
    """review 12: a series outro episode with AI shots is released too: its takes are pinned in its own picks.yaml"""
    from vf import picks
    monkeypatch.setenv('VF_ENCODER', 'cpu')
    monkeypatch.setenv('VF_ARCHIVE', '0')
    monkeypatch.setattr(enc, 'join', lambda: ['-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '30'])
    monkeypatch.setattr(enc, 'phone', lambda kbps: ['-c:v', 'libx264', '-preset', 'ultrafast', '-b:v', f'{kbps}k'])
    sdir = tmp_path / 'demo'
    root, outro = sdir / 'ep01', sdir / 'outro'
    for d in (root / 'out', outro / 'out'):
        d.mkdir(parents=True)
    (sdir / 'series.yaml').write_text(yaml.safe_dump({'outro': 'outro/episode.yaml'}))
    (root / 'episode.yaml').write_text(yaml.safe_dump({'title': 'E'}))
    (outro / 'episode.yaml').write_text(yaml.safe_dump({'title': 'O'}))
    _clip(root / 'out' / 'e_yt.mp4', ['red'])
    _clip(outro / 'out' / 'o_yt.mp4', ['blue'])
    calls = []
    monkeypatch.setattr(picks, 'pin_takes', lambda r, log=None: calls.append(os.path.realpath(r)) or [])
    monkeypatch.setattr(C, '_build', lambda y, formats, log, mark=True: {
        f: str((outro if 'outro' in str(y) else root) / 'out' / ('o_yt.mp4' if 'outro' in str(y) else 'e_yt.mp4'))
        for f in formats})
    monkeypatch.setattr(C.subprocess, 'run', _ok_check(C.subprocess.run))
    r = C.cut(str(root / 'episode.yaml'), formats=('yt',), log=lambda s: None)
    assert r['ok'] and calls == [os.path.realpath(root), os.path.realpath(outro)]
