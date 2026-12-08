"""The interpreter of an AI venv, `<VF_AI_ROOT>/tools/envs/<name>`.

VF_<NAME>_PYTHON (e.g. VF_GEN_PYTHON) overrides it. Windows venvs keep python in Scripts\\python.exe, Linux/macOS
venvs in bin/python: the one that exists wins (this OS's layout first), else this OS's layout is returned.
"""
import os


def python(name, ai=None):
    v = os.environ.get(f'VF_{name.upper()}_PYTHON')
    if v:
        return v
    base = os.path.join(ai or os.environ.get('VF_AI_ROOT', r'C:\videoforge-ai'), 'tools', 'envs', name)
    win, posix = os.path.join(base, 'Scripts', 'python.exe'), os.path.join(base, 'bin', 'python')
    order = (win, posix) if os.name == 'nt' else (posix, win)
    return next((p for p in order if os.path.exists(p)), order[0])
