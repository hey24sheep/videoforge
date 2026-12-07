"""vf gui: the pipeline in a local web page (checkpoints with previews, jobs with progress, setup).
Same commands and rules as the CLI; see vf/gui/server.py."""


def main(argv=None):
    import argparse
    from .server import serve
    ap = argparse.ArgumentParser(prog='vf gui', description='open the pipeline in a local web page (127.0.0.1 only); '
                                 'jobs it starts are the same background jobs as --detach')
    ap.add_argument('--port', type=int, default=8765, help='port on 127.0.0.1 (default 8765)')
    ap.add_argument('--no-open', action='store_true', help="don't open a browser tab")
    a = ap.parse_args(argv)
    return serve(a.port, not a.no_open)
