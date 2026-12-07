import sys

from .ui import run_main


def _main():
    # light commands start without the render stack (cupy, opencv): instant, and no CUDA import warnings
    a = sys.argv[1:]
    if not a:
        from .ui import overview
        overview()
    elif a[0] in ('status', 'config', 'thermal', 'logs', 'stop', 'restart', 'wait', 'pick', 'setup'):
        from importlib import import_module
        if a[0] in ('logs', 'stop', 'restart', 'wait'):
            sys.exit(getattr(import_module('.status', 'vf'), a[0] + '_main')(a[1:]))
        sys.exit(import_module('.' + ('picks' if a[0] == 'pick' else a[0]), 'vf').main(a[1:]))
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
    for f in (sys.stdout, sys.stderr):   # piped output (| tail, a GUI, MCP) shows each line as it happens
        try:
            f.reconfigure(line_buffering=True)
        except (AttributeError, ValueError):
            pass
    run_main(_main)


if __name__ == '__main__':
    cli()
