import sys

from .ui import run_main


def _main():
    # light commands start without the render stack (cupy, opencv): instant, and no CUDA import warnings
    from . import ui
    a = ui.help_argv(sys.argv[1:])   # `vf help <command>` works for every command
    if not a or a[0] in ('-h', '--help'):
        ui.overview()
    elif a[0] in ui.LIGHT:
        from importlib import import_module
        mod, fn = ui.OWN[a[0]]
        sys.exit(getattr(import_module('.' + mod, 'vf'), fn)(a[1:]))
    elif a[0] == '--version':
        print(f'videoforge {ui.version()}')
    else:
        from .build import main
        main(a)


def _cwd_args(argv, cwd, root):
    """vf.cmd runs from the repo root: paths the user typed are read from where they typed them (VF_CWD). Only path
    arguments move (ui.cwd_args: positional paths, path option values): `--formats short` stays `short` even when a
    file called short exists there. A path that exists there, or a new one (an output, not in the repo root either),
    joins VF_CWD; a repo-relative path the user meant (series/demo/ep01) stays."""
    import os
    from .ui import cwd_args

    def fix(x, new_ok):
        if not x or os.path.isabs(x):
            return x
        here = os.path.join(cwd, x)
        if os.path.exists(here) or (new_ok and not os.path.exists(os.path.join(root, x))):
            return here
        return x
    return cwd_args(argv, fix)


def cli():
    """The `vf` console script (pyproject.toml) and `python -m vf`."""
    import os
    cwd = os.environ.get('VF_CWD')
    if cwd and os.path.abspath(cwd) != os.getcwd():
        sys.argv[1:] = _cwd_args(sys.argv[1:], cwd, os.getcwd())
    for f in (sys.stdout, sys.stderr):   # piped output (| tail, a GUI, MCP) shows each line as it happens
        try:
            f.reconfigure(line_buffering=True)
        except (AttributeError, ValueError):
            pass
    run_main(_main)


if __name__ == '__main__':
    cli()
