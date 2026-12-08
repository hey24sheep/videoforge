"""One-shot gen-worker child (VF_GEN_PERSIST=0, vf/gen/bridge.py _run_child): runs a module's jobs the way the warm
worker (vf/gen/server.py) does, with the module imported under its real name.

`python -m vf.gen.video jobs.json` would run the module as `__main__`, so its memo keys (vf/memo.py key_for names the
module) would differ from the warm worker's: every cached clip, key frame and prompt embedding would be made again.

    python -m vf.gen.oneshot video jobs.json      (a dotted name: that module)
Prints one JSON line per finished job, as the module's own runner does."""
import importlib, json, sys


def main(module, path):
    m = importlib.import_module(module if '.' in module else f'vf.gen.{module}')
    with open(path) as f:
        m.run_jobs(json.load(f))   # exactly what each module's own `__main__` block did


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('usage: python -m vf.gen.oneshot MODULE jobs.json')
    main(sys.argv[1], sys.argv[2])
