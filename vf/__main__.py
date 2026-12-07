import sys

from .ui import run_main


def _main():
    # light commands start without the render stack (cupy, opencv): instant, and no CUDA import warnings
    a = sys.argv[1:]
    if not a:
        from .ui import overview
        overview()
    elif a[0] in ('status', 'config', 'thermal', 'logs', 'stop', 'restart', 'wait'):
        from importlib import import_module
        if a[0] in ('logs', 'stop', 'restart', 'wait'):
            sys.exit(getattr(import_module('.status', 'vf'), a[0] + '_main')(a[1:]))
        sys.exit(import_module('.' + a[0], 'vf').main(a[1:]))
    elif a[0] == '--version':
        from .ui import version
        print(f'videoforge {version()}')
    else:
        from .build import main
        main()


def cli():
    """The `vf` console script (pyproject.toml) and `python -m vf`."""
    import os
    cwd = os.environ.get('VF_CWD')   # vf.cmd runs from the repo root: read relative paths from where the user typed
    if cwd and os.path.abspath(cwd) != os.getcwd():
        sys.argv[1:] = [os.path.join(cwd, x) if x and not x.startswith('-') and not os.path.isabs(x)
                        and os.path.exists(os.path.join(cwd, x)) else x for x in sys.argv[1:]]
    run_main(_main)


if __name__ == '__main__':
    cli()
