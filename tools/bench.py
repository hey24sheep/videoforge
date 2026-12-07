"""Benchmark this machine: render speed (cold, warm, one-shot edit), cache hashing, CLI start-up, tests.

    python tools/bench.py                 # measure, print a table, append it to docs/benchmarks.md
    python tools/bench.py --no-append     # print only
    python tools/bench.py --skip-tests    # leave out the test-suite timing
    python tools/bench.py --mode final --keep DIR   # full-quality render on any machine; keep the video

Uses a copy of series/demo in a temp folder and its own empty cache, so your caches and renders are not touched.
Mode: a final render when CuPy and an NVIDIA GPU are present, a preview (half-res, 30 fps) otherwise; the table says
which. The demo has no AI shots: AI stage timings are in docs/model_research.md.
"""
import argparse, datetime, json, os, platform, re, shutil, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOC = os.path.join(ROOT, 'docs', 'benchmarks.md')


def _sh(cmd, **kw):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30, **kw).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ''


def machine():
    cpu = platform.processor() or ''
    if os.path.exists('/proc/cpuinfo'):
        m = re.search(r'model name\s*:\s*(.+)', open('/proc/cpuinfo').read())
        cpu = m.group(1).strip() if m else cpu
    elif os.name == 'nt':
        cpu = _sh(['powershell', '-NoProfile', '-Command', '(Get-CimInstance Win32_Processor).Name']) or cpu
    try:
        import psutil
        ram = psutil.virtual_memory().total / 2 ** 30
    except ImportError:
        ram = int(re.search(r'MemTotal:\s*(\d+)', open('/proc/meminfo').read()).group(1)) / 2 ** 20 \
            if os.path.exists('/proc/meminfo') else 0
    gpu = _sh(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader']).splitlines()
    try:
        import cupy  # noqa: F401
        has_cupy = True
    except Exception:
        has_cupy = False
    commit = _sh(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT)
    return dict(os=f'{platform.system()} {platform.release()}', cpu=cpu, threads=os.cpu_count(), ram_gb=round(ram),
                gpu=gpu[0] if gpu else 'none', cupy=has_cupy, python=platform.python_version(), commit=commit)


def _build(ep, env, mode):
    cmd = [sys.executable, '-m', 'vf', 'build', ep, '--formats', 'short'] + (['--preview'] if mode == 'preview' else [])
    t = time.time()
    p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    dt = time.time() - t
    if p.returncode:
        raise SystemExit(f'build failed (exit {p.returncode}):\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}')
    m = re.search(r'cache hits (\d+), misses (\d+)', p.stdout + p.stderr)
    return dt, (int(m.group(1)), int(m.group(2))) if m else (None, None)


def renders(mode, keep=None):
    tmp = tempfile.mkdtemp(prefix='vf_bench_')
    try:
        shutil.copytree(os.path.join(ROOT, 'series', 'demo'), os.path.join(tmp, 'demo'),
                        ignore=shutil.ignore_patterns('out', '.vfcache'))
        ep = os.path.join(tmp, 'demo', 'ep01', 'episode.yaml')
        env = dict(os.environ, VF_GLOBAL_CACHE=os.path.join(tmp, 'cache'), VF_GC='0', PYTHONUNBUFFERED='1')
        out = {}
        out['cold'] = _build(ep, env, mode)
        out['warm'] = _build(ep, env, mode)
        if keep:
            os.makedirs(keep, exist_ok=True)
            for f in os.listdir(os.path.join(tmp, 'demo', 'ep01', 'out')):
                if f.endswith('.mp4'):
                    shutil.copy2(os.path.join(tmp, 'demo', 'ep01', 'out', f), keep)
        src = open(ep, encoding='utf-8').read()
        assert 'text: "light travels"' in src
        open(ep, 'w', encoding='utf-8').write(src.replace('text: "light travels"', 'text: "light moves"'))
        out['edit'] = _build(ep, env, mode)
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def cache_hash():
    sys.path.insert(0, ROOT)
    tmp = tempfile.mkdtemp(prefix='vf_bench_h_')
    try:
        os.environ['VF_GLOBAL_CACHE'] = os.path.join(tmp, 'cache')
        from vf import fhash
        f = os.path.join(tmp, 'clip.bin')
        with open(f, 'wb') as fh:
            for _ in range(256):
                fh.write(os.urandom(1 << 20))
        t = time.perf_counter(); fhash.content_hash(f); cold = time.perf_counter() - t
        t = time.perf_counter()
        for _ in range(1000):
            fhash.content_hash(f)
        warm = (time.perf_counter() - t) / 1000
        return cold, warm
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def startup():
    best = 1e9
    for _ in range(3):
        t = time.time()
        subprocess.run([sys.executable, '-m', 'vf', '--help'], cwd=ROOT, capture_output=True)
        best = min(best, time.time() - t)
    return best


def tests():
    t = time.time()
    p = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider'], cwd=ROOT, capture_output=True,
                       text=True)
    tail = (p.stdout.strip().splitlines() or [''])[-1]
    return time.time() - t, tail


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--no-append', action='store_true', help='print only; do not append to docs/benchmarks.md')
    ap.add_argument('--skip-tests', action='store_true', help='do not time the test suite')
    ap.add_argument('--keep', metavar='DIR', help='copy the rendered video(s) here')
    ap.add_argument('--mode', choices=('final', 'preview'), help='default: final with CuPy + NVIDIA GPU, else preview')
    a = ap.parse_args()
    m = machine()
    mode = a.mode or ('final' if m['cupy'] and m['gpu'] != 'none' else 'preview')
    print(f"machine: {m['cpu']} ({m['threads']} threads), {m['ram_gb']} GB RAM, GPU {m['gpu']}, mode {mode}", flush=True)
    r = renders(mode, a.keep)
    hc, hw = cache_hash()
    st = startup()
    tt = None if a.skip_tests else tests()
    video = 60.0   # the demo episode is 60 s
    rows = [('render, cold (empty cache)', r['cold']), ('render, warm (no change)', r['warm']),
            ('render, one text layer edited', r['edit'])]
    lines = [f"### {datetime.date.today()} · {m['gpu'] if m['gpu'] != 'none' else 'CPU only'} · {mode}", '',
             f"{m['os']}; {m['cpu']}, {m['threads']} threads, {m['ram_gb']} GB RAM; GPU: {m['gpu']}; CuPy: "
             f"{'yes' if m['cupy'] else 'no'}; Python {m['python']}; commit {m['commit']}", '',
             '| Measure | Time | Notes |', '|---|---|---|']
    for name, (dt, (hit, miss)) in rows:
        lines.append(f'| {name} | {dt:.1f} s | {dt / video:.2f} s per video second; cache hits {hit}, misses {miss} |')
    lines += [f'| content hash, 256 MB file, first time | {hc:.2f} s | {256 / hc:.0f} MB/s |',
              f'| content hash, same file again | {hw * 1e6:.0f} µs | stat cache hit |',
              f'| `vf --help` start-up | {st:.2f} s | best of 3 |']
    if tt:
        lines.append(f'| test suite | {tt[0]:.1f} s | {tt[1]} |')
    table = '\n'.join(lines) + '\n'
    print('\n' + table)
    json.dump(dict(machine=m, mode=mode, renders=r, hash=[hc, hw], startup=st, tests=tt),
              sys.stdout if a.no_append else open(os.devnull, 'w'))
    if not a.no_append:
        head = '' if os.path.exists(DOC) else (
            '# Benchmarks\n\nMeasured with `python tools/bench.py` (60 s demo episode, short format, its own empty '
            'cache). Add your machine: run it and open a pull request with the new section.\n\n')
        with open(DOC, 'a', encoding='utf-8') as f:
            f.write(head + table + '\n')
        print(f'appended to {os.path.relpath(DOC, ROOT)}')


if __name__ == '__main__':
    main()
