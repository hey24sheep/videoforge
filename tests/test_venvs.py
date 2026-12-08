import os

from vf import venvs


def test_env_override_wins(monkeypatch):
    monkeypatch.setenv('VF_GEN_PYTHON', '/x/python')
    assert venvs.python('gen') == '/x/python'


def test_existing_layout_wins(tmp_path, monkeypatch):
    monkeypatch.delenv('VF_TTS_PYTHON', raising=False)
    p = tmp_path / 'tools' / 'envs' / 'tts' / 'bin'
    p.mkdir(parents=True)
    (p / 'python').write_text('')
    assert venvs.python('tts', ai=str(tmp_path)) == str(p / 'python')
    w = tmp_path / 'tools' / 'envs' / 'music' / 'Scripts'
    w.mkdir(parents=True)
    (w / 'python.exe').write_text('')
    assert venvs.python('music', ai=str(tmp_path)) == str(w / 'python.exe')


def test_missing_venv_gets_this_os_layout(tmp_path, monkeypatch):
    monkeypatch.delenv('VF_JUDGE_PYTHON', raising=False)
    got = venvs.python('judge', ai=str(tmp_path))
    assert got.endswith(os.path.join('Scripts', 'python.exe') if os.name == 'nt' else os.path.join('bin', 'python'))
