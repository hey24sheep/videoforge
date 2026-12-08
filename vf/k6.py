"""`profile: k6` video path (render-side orchestration; heavy work runs in the gen venv as separate processes so
each model's RAM is returned before the next starts - running them together can hang the GPU driver).

  generate:  Kandinsky 6.0 Lite distill (MIT), bf16 DiT (block-offloaded, K6_PREC) + SageAttention, 6 steps,
             full VAE decode, 384x672 (~1.3 min / 5 s clip) or `gen: {hires: true}` 480x864 (~4.3 min) for
             close-ups of faces
  finish:    [lip-sync] -> denoise (RTX VSR 1x DENOISE_MEDIUM) -> exposure match -> NVIDIA frame generation to
             fps/speed -> RTX VSR upscale (VF_UP, default 2x HIGH: camera push-ins then DOWN-sample, staying sharp)

Both stages are content-cached (global tier, cache/k6 and cache/k6fin): a shot regenerates only when its first frame,
prompt, seed, size, frames, steps or finishing options change.
shot gen options: hires, steps, lipsync: {engine: musetalk|latentsync, mask: lips|face}, expo: false | target L.
"""
import hashlib, json, os, shutil, subprocess, tempfile, time
_AI = os.environ.get('VF_AI_ROOT', r'C:\videoforge-ai')  # root of the AI venvs, tools and models (docs/setup.md: Configuration)
from . import venvs as _venvs
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN_PY = _venvs.python('gen')
K6_VERSION = 'k6lite-distill|fp8|sage1|vae-tiled-cap6.5|prelift2|v3'  # full VAE decode (TAEHV gave blocky skin)
# Precision of the DiT (part of the clip key). bf16 (default), block-offloaded, is faster than the fp8-stored resident
# DiT (13.3 vs 16.9 s/step: layerwise fp8 casting costs more than streaming) and is the model's own precision
# (docs/lab-notes/model_optimization_plan.md). VF_K6_PREC=fp8store | int8 select the quantised paths.
K6_PREC = os.environ.get('VF_K6_PREC', 'bf16')
EXPO_MODE = os.environ.get('VF_EXPO', 'filmic')  # filmic | linear (v9)
SIZE = {False: (384, 672), True: (480, 864)}  # portrait (W, H); landscape swaps
# `gen: {engine: wan}`: Wan 2.2 TI2V 5B (fast profile, vf/gen/video.py) makes the raw clip instead; everything after
# (QC, start trim, lip-sync, finishing) is shared. ~32 s/clip at 480x832, sharper faces.
WAN_SIZE = (480, 832)
WAN_VERSION = 'wan22-ti2v5b-fast|v1'
# `gen: {engine: fastwan}`: FastWan2.2-TI2V-5B, 3-step DMD (vf/gen/fastwan_batch.py, gen venv): the CPU engine.
FASTWAN_SIZE = (480, 832)
FASTWAN_VERSION = 'fastwan22-ti2v5b-dmd3|v2'
# `gen: {engine: ltx}`: LTX-2.5 distilled 22B int8 through WanGP (vf/gen/ltx_batch.py, talk venv) makes the raw clip.
# Blind A/B on 5 hard shots (hands, walk, pour, grab, face), same keyframes: LTX 5.4 vs K6 3.0 mean critic
# score, LTX won 4 of 5; ~47 s/clip vs ~78 s. Sizes are multiples of 64 (LTX snaps others down).
LTX_SIZE = tuple(int(x) for x in os.environ.get('VF_LTX_SIZE', '384x704').split('x'))
LTX_VERSION = 'ltx25-22b-distilled|int8|8step|v1'
TALK_PY = _venvs.python('talk')
# `gen: {engine: wan22}`: Wan2.2-I2V-A14B (Apache-2.0) through WanGP (vf/gen/ltx_batch.py, talk venv): int8 quanto
# high + low experts, fused int8 kernels, SageAttention 2, profile-4 weight streaming, one model load per batch, and the
# lightx2v Lightning Seko-V1 4-step LoRAs (high on phase 1, low on phase 2, guidance 1, shift 5, switch at 900 = the
# diffusers `quality` profile's settings). 16 fps native; finishing does frame generation to the output rate.
# A/B against the diffusers GGUF Q4 path (vf/gen/video.py `quality`): docs/lab-notes/model_research.md.
WAN22_SIZE = tuple(int(x) for x in os.environ.get('VF_WAN22_SIZE', '480x832').split('x'))
WAN22_VERSION = 'wan22-i2v-a14b|wgp-int8|lightning-seko-v1|4step|v1'
_WAN22_WGP = dict(num_inference_steps=4, guidance_phases=2, switch_threshold=900, guidance_scale=1,
                  guidance2_scale=1, flow_shift=5, sample_solver='euler',
                  activated_loras=['wan22_i2v_lightning_seko_v1_high.safetensors',
                                   'wan22_i2v_lightning_seko_v1_low.safetensors'],
                  loras_multipliers='1;0 0;1')
# engine facts (runner module, venv, fps, sizes, extra runner args): vf/engines.py
UP = int(os.environ.get('VF_UP', 2))  # final RTX VSR scale: 2x HIGH beats 4x ULTRA on faces (pores vs paint)
UPQ = os.environ.get('VF_UPQ', 'HIGH')  # RTX VSR quality for that pass
FIN_VERSION = f'fin|denoise-med|expo-{EXPO_MODE}|vfg-high|vsr{UP}-{UPQ.lower()}|v3'


# Finish keys hash the finishing code itself: these files, the k6 finishing functions (_fin_fns) and, for a lip-synced
# clip, its lip-sync script (only clips that use it), so an edit re-finishes exactly the clips it affects.
# vf/gen/finish_run.py is NOT part of it: it only runs the same rtx_vsr / framegen functions with the same arguments in
# one process, and the per-step fallback (_gen) must make the same key.
_FIN_SRC = ('vf/gen/rtx_vsr.py', 'vf/gen/framegen.py')
_LS_SRC = {'musetalk': 'vf/gen/lipsync.py', 'latentsync': 'vf/gen/latentsync_run.py'}


def _src_hash(files, fns=()):
    import inspect
    h = hashlib.sha1()
    for f in files:
        try:
            h.update(open(os.path.join(ROOT, f), 'rb').read().replace(bytes([13, 10]), bytes([10])))  # CRLF-proof
        except OSError:
            pass
    if fns:
        from .memo import norm_source   # comments and docstrings are not part of the key
        for fn in fns:
            h.update(norm_source(inspect.getsource(fn)).encode())
    return h.hexdigest()[:16]


def _fin_code(engine=None):
    core = (_src_hash(_FIN_SRC, _fin_fns()),)
    if engine not in _LS_SRC:
        return core
    return core + (_src_hash([_LS_SRC[engine]]),)


def _fin_fns():
    """The k6 functions whose code decides a finished clip's pixels (tests/test_fastwan.py checks that every k6
    function they call is here or named harmless there)."""
    return (_expo, _grade, _mid_frame, _stream_lossless, _lab_stats, _finish_make)


def _fhash(p):
    """A file input of a key = its CONTENT (vf/fhash.py, stat-cached): moving or copying the repo keeps every key."""
    from .fhash import content_hash
    return content_hash(p)


def _key(*parts):
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:24]


def _num(x):
    """Numbers by value (24 == 24.0), floats to 9 places; recursive through lists and dicts."""
    if isinstance(x, bool) or x is None:
        return x
    if isinstance(x, float):
        r = round(x, 9)
        return int(r) if r == int(r) else r
    if isinstance(x, (list, tuple)):
        return [_num(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _num(v) for k, v in x.items()}
    return x


ENGINE_IDLE_S = int(os.environ.get('VF_ENGINE_IDLE', 2700))  # engine runner silent this long = hung
CLIP_KEY = 'clip|v2'   # clip keys: content of the stills, engine settings and precision are part of the key


def _batch_engine(j):
    """The job's engine when it is not K6 (a batch-runner engine from vf/engines.py), else None."""
    from .engines import of_job
    E = of_job(j)
    return None if E.runner == 'k6' else E


def _clip_key(j, prec=None):
    """Cache key of one raw clip. prec: the K6 DiT precision (K6 jobs only)."""
    E = _batch_engine(j)
    if E is not None:   # every registered engine, built-in or new: its own name, version and settings
        return _key(CLIP_KEY, E.name, E.version, _num(E.settings()), _fhash(j['image']) if j['image'] else '', j['prompt'],
                    _num(j['seed']), _num(j['frames']), _num(j['width']), _num(j['height']),
                    _fhash(j['last_image']) if j.get('last_image') and E.last_image else None)
    env = _k6_env()
    steps = j.get('steps', env.pop('steps', 6))
    parts = (CLIP_KEY, 'k6', K6_VERSION, dict(prec=prec), _fhash(j['image']), j['prompt'], _num(j['seed']),
             _num(j['frames']), _num(j['width']), _num(j['height']), _num(steps))
    return _key(*parts, _num(env)) if env else _key(*parts)   # all defaults: the key is the same as without them


# vf/gen/k6_batch.py settings that change the clip; a key carries only the ones set away from these defaults
_K6_ENV = (('decode', 'K6_DECODE', 'vae'), ('prelift', 'K6_PRELIFT', 2.0), ('attn', 'K6_ATTN', 'sage'),
           ('steps', 'K6_STEPS', 6))


def _k6_env():
    out = {}
    for name, var, default in _K6_ENV:
        v = os.environ.get(var)
        if v is None:
            continue
        try:
            v = type(default)(v)
        except ValueError:
            continue   # k6_batch would refuse it too
        if v != default:
            out[name] = v
    return out


def _clip_out(j, d):
    """Path of one raw clip in folder d."""
    return os.path.join(d, _clip_key(j, K6_PREC) + '.mp4')


def _nvidia():
    """RTX VSR and NVIDIA frame generation need an NVIDIA GPU. Without one (a CPU engine such as fastwan) finishing keeps
    the exposure and grade steps, holds frames to fps_out and leaves the scaling to the compositor."""
    return bool(shutil.which('nvidia-smi'))


LIPSYNC_NEEDS_GPU = ('gen.lipsync needs an NVIDIA GPU (MuseTalk / LatentSync run on CUDA); this machine has none. '
                     'Remove `lipsync:` from the shot or build on a machine with an NVIDIA GPU.')


def _hold_fps(src, fps_out, out):
    """Clip -> fps_out by repeating frames (no interpolation without the GPU)."""
    from .render import ffmpeg   # the PATH or WinGet ffmpeg, as every other step
    subprocess.run([ffmpeg(), '-y', '-v', 'error', '-i', src, '-vf', f'fps={fps_out}', '-c:v', 'libx264', '-crf', '12',
                    '-preset', 'fast', '-pix_fmt', 'yuv420p', '-an', out], check=True)


def _fin_key(raw, fps_in, fps_out, portrait, lipsync, expo, grade):
    """Key of one finished clip."""
    f = _fhash
    ls = dict(lipsync, wav=f(lipsync['wav'])) if lipsync else None
    gr = (f(grade['ref']), float(grade.get('strength', 0.35))) if grade else None
    code = _fin_code(lipsync.get('engine', 'musetalk') if lipsync else None)
    cpu = () if _nvidia() else ('cpu', _src_hash((), (_hold_fps,)))   # GPU keys stay as they were
    return _key('fin|v2', FIN_VERSION, f(raw), _num(fps_in), _num(round(fps_out, 4)), _num(ls), _num(expo), portrait,
                _num(gr), *code, *cpu)


def _gen(args, timeout=1800, **env):
    """One finishing step in the gen venv. Holds the GPU lock (finishing next to the judge or the next K6 batch spills
    out of VRAM) and a timeout (a hung step must not block the build forever)."""
    from .gpulock import gpu_lock
    from .proc import run
    e = dict(os.environ, **{k: str(v) for k, v in env.items()})
    with gpu_lock('vf finish ' + args[0]):
        run([GEN_PY, '-m'] + args, timeout=timeout, cwd=ROOT, env=e)


class _Finisher:
    """Runs the NVIDIA finishing steps of one clip (RTX VSR denoise, frame generation, RTX VSR upscale) in ONE gen-venv
    process (vf/gen/finish_run.py) instead of one process each: torch, CUDA and the NVIDIA SDK start once. Called
    with the same argument list as _gen. The process holds the GPU lock from its start until close() (the expo/grade
    steps between denoise and frame generation run here meanwhile, a few seconds), and each step has _gen's
    timeout. If the runner fails in any way, it is stopped, one line says why, and this step and the rest run as
    separate processes (_gen) as before. VF_FINISH_ONE=0 always uses separate processes."""
    MODULE, TAG = 'vf.gen.finish_run', 'FINISH '

    def __init__(self, log, timeout=1800):
        self.log, self.timeout = log, timeout
        self.on = os.environ.get('VF_FINISH_ONE', '1') != '0'
        self.p = self.lock = self.q = None

    def __call__(self, args):
        if self.on:
            try:
                return self._run(args)
            except Exception as e:
                self.on = False
                self.close()
                self.log(f'    finish: one-process runner failed ({type(e).__name__}: {e}); '
                         'running the steps as separate processes')
        _gen(args, timeout=self.timeout)

    def _start(self):
        import queue, sys, threading
        from .gpulock import gpu_lock
        lock = gpu_lock('vf finish')
        lock.__enter__()   # held only once entered: a failed wait must not release a lock it never took
        self.lock = lock
        self.q = queue.Queue()
        self.p = subprocess.Popen([GEN_PY, '-m', self.MODULE], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, cwd=ROOT, env=dict(os.environ))

        def read(f, q):
            for line in f:
                if line.startswith(self.TAG):
                    q.put(line[len(self.TAG):])
                else:
                    sys.stdout.write(line)
            q.put(None)   # end of output: the runner exited
        threading.Thread(target=read, args=(self.p.stdout, self.q), daemon=True).start()

    def _run(self, args):
        import queue
        if self.p is None:
            self._start()
        self.p.stdin.write(json.dumps([str(a) for a in args]) + '\n')
        self.p.stdin.flush()
        try:
            line = self.q.get(timeout=self.timeout)
        except queue.Empty:
            raise TimeoutError(f'{args[0]}: no answer in {self.timeout} s') from None
        if line is None:
            raise RuntimeError(f'runner exited ({self.p.poll()})')
        r = json.loads(line)
        if not r.get('ok'):
            raise RuntimeError(r.get('error') or 'step failed')
        print(r.get('msg', ''), flush=True)   # the line `python -m <step>` printed

    def close(self):
        p, lock, self.p, self.lock = self.p, self.lock, None, None
        if p is not None:
            try:
                p.stdin.close()
                p.wait(timeout=30)
            except Exception:
                from .proc import _kill_tree
                _kill_tree(p)
        if lock is not None:
            lock.__exit__(None, None, None)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _engine_clips(E, jobs, log, errors):
    """Raw clips from another engine's batch runner (one JSON line per finished clip on stdout). A clip that fails, or
    a runner that dies, leaves that job's `out` missing and its reason in errors[out]; it never raises for that."""
    log(f"  {E.name}: generating {len(jobs)} clip(s) ({E.title}, {jobs[0]['width']}x{jobs[0]['height']})")
    tdir = tempfile.mkdtemp(prefix=f'vf_{E.name}_')
    jf = os.path.join(tdir, 'jobs.json')
    # job frames are counted at 24 fps (stages._clip_frames); an engine with another native rate gets the same length
    fr = lambda n: int(round((int(n) - 1) * E.fps / 24)) + 1
    json.dump([dict(image=j['image'], prompt=j['prompt'], seed=j['seed'], frames=fr(j['frames']), width=j['width'],
                    height=j['height'], out=j['out'] + '.part.mp4', **E.extra,
                    **({'last_image': j['last_image']} if j.get('last_image') and E.last_image else {}))
               for j in jobs], open(jf, 'w'))
    from .gpulock import gpu_lock

    def on_line(line):
        """One stdout line: a result for one job (JSON with a valid integer `i`), else the runner's own log."""
        try:
            r = json.loads(line) if line.startswith('{') else None
            i = r.get('i') if isinstance(r, dict) else None
            ok_i = isinstance(i, int) and not isinstance(i, bool) and 0 <= i < len(jobs)
        except ValueError:
            r, ok_i = None, False
        if not ok_i:
            if line.strip():
                log(f'    {E.name}: {line.rstrip()}')
            return
        j = jobs[i]
        part = j['out'] + '.part.mp4'
        try:
            secs = float(r.get('seconds') or 0)
        except (TypeError, ValueError):
            secs = 0.0
        if r.get('ok'):
            # only the job's own file counts: an `out` naming another job's file must never land under this key
            src = r.get('out') if r.get('out') in (part, j['out']) else part
            if src and os.path.exists(src):
                os.replace(src, j['out'])
                errors.pop(j['out'], None)
                log(f"    {E.name} clip {i + 1}/{len(jobs)} {secs:.0f}s")
            else:
                errors[j['out']] = f'{E.name} reported ok but wrote no file'
                log(f"    {E.name} clip {i + 1} failed: reported ok but wrote no file")
            # no finishing in parallel: the generator holds the GPU (both would crawl)
        else:
            errors[j['out']] = f"{E.name}: {r.get('error')}"
            log(f"    {E.name} clip {i + 1} failed: {r.get('error')}")

    try:
        with gpu_lock(f'vf {E.name}'):
            # vf.gen.video runs through oneshot: as `__main__` its memo keys missed the warm worker's embeddings and clips
            rc = _run_watched([E.python, '-m', *E.module.split(), jf], E.name, log, on_line)
    except (OSError, TimeoutError) as e:   # the venv is missing, or the GPU lock never came free
        rc = f'did not start ({type(e).__name__}: {e})'
    finally:
        shutil.rmtree(tdir, ignore_errors=True)
        for j in jobs:  # a killed runner's half-written clip: the next attempt has another key, nothing reuses it
            try:
                os.remove(j['out'] + '.part.mp4')
            except OSError:
                pass
    if rc:
        log(f'    {E.name}: runner {rc}')
        for j in jobs:
            if not os.path.exists(j['out']):
                errors.setdefault(j['out'], f'{E.name} runner {rc}')


def _run_watched(cmd, name, log, on_line, env=None):
    """Run a generator child, feed each stdout line to on_line, copy stderr through. Idle watchdog, not a wall clock:
    a thermal pause prints a line every 5 min (vf.thermal.wait_cool), so only a child silent on stdout AND stderr for
    ENGINE_IDLE_S is hung (a clip takes ~1-10 min). Returns None on exit 0, else a reason ('exited 3', 'silent for
    ... (killed)', ...). Raises OSError when the child cannot start; kills the child on any exception."""
    import sys, threading
    from .proc import _kill_tree
    # the models live under the AI root (VF_HF_HOME, as vf/gen/bridge.py): without it a runner downloads them again
    env = dict(os.environ if env is None else env, HF_HOME=os.environ.get('VF_HF_HOME', os.path.join(_AI, 'models', 'hf')))
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors='replace',
                         env=env)
    last = [time.time()]
    done = threading.Event()
    killed = []

    def pump_err():
        for line in p.stderr:
            last[0] = time.time()
            sys.stderr.write(line)

    def dog():
        while not done.wait(min(10.0, max(ENGINE_IDLE_S / 10, 0.05))):
            if time.time() - last[0] > ENGINE_IDLE_S:
                killed.append(1)
                log(f'    {name}: no output for {ENGINE_IDLE_S} s: killed')
                _kill_tree(p)
                return
    for t in (threading.Thread(target=pump_err, daemon=True), threading.Thread(target=dog, daemon=True)):
        t.start()
    try:
        for line in p.stdout:
            last[0] = time.time()
            try:
                on_line(line)
            except Exception as e:   # one odd line must never cost the rest of the batch
                log(f'    {name}: could not read a line ({type(e).__name__}: {e}): {line.rstrip()[:200]}')
        try:
            rc = p.wait(timeout=600)
        except subprocess.TimeoutExpired:  # stdout closed but the process hangs on teardown
            _kill_tree(p)
            return 'hung after its last clip (killed)'
        if killed:
            return f'silent for {ENGINE_IDLE_S} s (killed)'
        return f'exited {rc}' if rc else None
    except BaseException:
        _kill_tree(p)  # never leave a generator child running after the lock is released
        raise
    finally:
        done.set()


def _free_worker(log):
    """Stop the shared gen worker before an engine child loads: the keyframe stage / judge leave Z-Image, Klein or the
    VLM in it (VRAM, or ~8 GB of RAM when parked), and gpu_lock only serialises users, it does not mean VRAM is free.
    Stopped, not parked: a parked worker's RAM can make the K6 encode pass refuse to run (it needs ~20 GB free). The
    worker reloads its models in ~6 s."""
    try:
        from .gen import bridge as _br
        from .gpulock import gpu_lock
        with gpu_lock('vf clips: stop the gen worker'):   # never while another process uses the worker for a job
            _br.stop_gen()
    except Exception as e:
        log(f'  clips: could not stop the gen worker ({type(e).__name__}: {e})')


def clips(jobs, log=print, on_clip=None, errors=None):
    """jobs: [{image, prompt, seed, frames, width, height, steps?, engine?}] -> [(path or None, fps)] (cached).
    A clip that could not be made is None (its reason in errors[i] when an `errors` dict is given); the caller decides
    (stages keeps the best existing take). on_clip(i, path) is called as soon as each clip exists (cached ones first)."""
    from . import engines
    from .memo import touch
    from .fhash import cache_dir
    d = cache_dir('k6')
    os.makedirs(d, exist_ok=True)
    engs = [engines.of_job(j) for j in jobs]  # unknown engine names raise here, before any GPU work
    todo, outs = [], []
    for j in jobs:
        out = _clip_out(j, d)
        k = os.path.splitext(os.path.basename(out))[0]
        outs.append(out)
        touch(out)  # vf/gc.py: raw takes of this build (re-roll decisions replay from them) are kept
        if not os.path.exists(out) and all(t['out'] != out for t in todo):   # two identical jobs: made once
            todo.append(dict(j, id=k, out=out))
    import contextlib
    from .fhash import key_lock
    held = contextlib.ExitStack()
    # Two builds at once must not make the same clip twice: a key lock per missing clip, taken in sorted order BEFORE
    # the GPU lock and never while it is held (so no cycle: whoever holds the GPU never waits for a clip key), then
    # the missing list is checked again: a clip the other build made meanwhile is used.
    for o in sorted(t['out'] for t in todo):
        held.enter_context(key_lock(o, log=log))
    todo = [t for t in todo if not os.path.exists(t['out'])]
    with held:
        return _clips_make(jobs, todo, outs, engs, log, on_clip, errors)


def _clips_make(jobs, todo, outs, engs, log, on_clip, errors):
    """clips(), part 2: generate the missing raw clips (todo) under their key locks."""
    from . import engines
    told = set()
    why = {}  # out path -> reason it is missing

    def tell():
        for i, o in enumerate(outs):
            if i not in told and os.path.exists(o):
                told.add(i)
                if on_clip:
                    on_clip(i, o)
    if not todo:
        tell()
    else:
        _free_worker(log)  # once, before the first engine child starts
    for E in engines.ENGINES.values():
        sub = [j for j in todo if E.runner == 'batch' and engines.of_job(j) is E]
        if sub:
            _engine_clips(E, sub, log, why)
            tell()
    todo = [j for j in todo if engines.of_job(j).runner == 'k6']
    if todo:
        log(f'  k6: generating {len(todo)} clip(s) ({sum(1 for j in todo if j["width"] > 400)} hi-res)')
        tdir = tempfile.mkdtemp(prefix='vf_k6_')
        jf = os.path.join(tdir, 'jobs.json')
        json.dump(todo, open(jf, 'w'))
        from .gpulock import gpu_lock
        import sys
        ids = {j['id']: j['out'] for j in todo}

        def on_k6(line):
            sys.stdout.write(line)   # the build log keeps k6_batch's lines as they were (vf/progress.py reads them)
            sys.stdout.flush()
            if line.startswith('FAILED '):   # "FAILED <id>: <reason>": the reason decides whether a re-roll can help
                cid, _, msg = line[7:].partition(': ')
                if cid in ids:
                    why[ids[cid]] = f'k6: {msg.strip()}'
        try:
            with gpu_lock('vf k6'):
                # no tell() while generating: the full-VAE decode reserves ~6.3 GB, so finishing a clip (VSR + frame
                # generation) on the GPU at the same time overflows the 8 GB card and both stall
                rc = _run_watched([GEN_PY, '-m', 'vf.gen.k6_batch', jf], 'k6', log, on_k6,
                                  env=dict(os.environ, K6_PREC=K6_PREC))
        except (OSError, TimeoutError) as e:
            rc = f'did not start ({type(e).__name__}: {e})'
        finally:
            shutil.rmtree(tdir, ignore_errors=True)
        if rc:
            # k6_batch exits 0 when single clips fail (FAILED lines); anything else = the whole batch (encode refused,
            # model load, crash). Its clips are missing; the caller keeps earlier takes or stops with the shot names.
            log(f'  k6: batch failed ({rc})')
            for j in todo:
                why.setdefault(j['out'], f'k6 batch failed ({rc})')
        for j in todo:
            if not os.path.exists(j['out']):
                why.setdefault(j['out'], 'k6 clip failed (see the FAILED line in the log)')
        tell()
    res = []
    for i, (o, E) in enumerate(zip(outs, engs)):
        if os.path.exists(o):
            res.append((o, E.fps))
        else:
            res.append((None, E.fps))
            if errors is not None:
                errors[i] = why.get(o, 'clip missing')
    return res


def _expo(src, out, target_l=0.36, strength=0.6):
    """Shift the clip's median luminance toward target_l (Lab L/100), keeping contrast and colour: one dark shot
    no longer reads as 'murky' next to its neighbours. Measured on the clip's middle frame, applied uniformly."""
    import cv2
    mid, fps = _mid_frame(src)
    L = cv2.cvtColor(mid, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32) / 255
    cur = float(np.median(L))
    if EXPO_MODE == 'linear':  # v9: linear-light gain, clipped at white (amplifies the noise floor)
        gain = float(np.clip((target_l / max(cur, 0.02)) ** strength, 0.8, 1.8))
        lut = (np.clip((np.arange(256) / 255.0) ** 2.2 * gain, 0, 1) ** (1 / 2.2) * 255).round().astype(np.uint8)
    else:  # filmic lift y = (1+k)x/(1+kx) after a small black point: mids up, highlights roll off, never clip,
        # and the noise floor under the black point stays black
        black = 0.012
        mb = max((cur - black) / (1 - black), 1e-3)
        gain = float(np.clip((target_l - mb) / (mb * (1 - target_l)), 0, 3.0))  # k; y(mb) = target_l
        x = np.clip((np.arange(256) / 255.0 - black) / (1 - black), 0, 1)
        lut = ((1 + gain) * x / (1 + gain * x) * 255).round().astype(np.uint8)
    _stream_lossless(src, out, mid.shape, fps, lambda f: cv2.LUT(f, lut))
    return cur, gain


def _mid_frame(src):
    """Middle frame + fps without holding the clip in RAM (291 frames at 960x1728 = 1.4 GB as uint8)."""
    import cv2
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fr = [None]
    for i in range(n // 2 + 1):  # decode forward (seeking lossless NVENC h264 is not frame-exact)
        ok, f = cap.read()
        if not ok:
            break
        fr[0] = f
    cap.release()
    return fr[0], fps


def _stream_lossless(src, out, shape, fps, fn):
    import cv2
    from .render import ffmpeg
    from .proc import writer
    H, W = shape[:2]
    cap = cv2.VideoCapture(src)
    cmd = [ffmpeg(), '-v', 'error', '-y', '-threads', '4', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}',
           '-r', f'{fps}', '-i', '-'] + (['-c:v', 'h264_nvenc', '-tune', 'lossless'] if _nvidia()
                                         else ['-c:v', 'libx264', '-preset', 'fast', '-qp', '0']) + ['-pix_fmt', 'yuv420p', out]
    try:
        with writer(cmd, out) as p:
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                p.stdin.write(np.ascontiguousarray(fn(f)).tobytes())
    finally:
        cap.release()


def _lab_stats(img_bgr):
    import cv2
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    m = lab.reshape(-1, 3)
    lum = m[:, 0]
    keep = (lum > 8) & (lum < 247)  # ignore crushed blacks and clipped practicals (bulbs, neon cores)
    m = m[keep] if keep.sum() > 1000 else m
    return m.mean(0), m.std(0) + 1e-3


def _grade(src, out, ref, strength=0.35):
    """Shot matching: move the clip's Lab mean/std (measured on its middle frame) toward the reference frame's,
    `strength` of the way (Reinhard transfer). One palette across the episode, each shot keeps its own key light."""
    import cv2
    mid, fps = _mid_frame(src)
    rm, rs = _lab_stats(cv2.imread(ref))
    sm, ss = _lab_stats(mid)
    # partial move of the colour cast; only half as far on the spread (matching a muted reference's spread fully
    # desaturated every shot and read as darker)
    tm, ts = sm + (rm - sm) * strength, ss * (rs / ss) ** (strength * 0.5)

    def fn(f):  # colour only (a, b): brightness is the exposure step's job (matching L darkened every shot)
        lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab[..., 1:] = (lab[..., 1:] - sm[1:]) * (ts[1:] / ss[1:]) + tm[1:]
        return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    _stream_lossless(src, out, mid.shape, fps, fn)


def finish(raw, fps_in, fps_out, portrait=True, lipsync=None, expo=0.36, grade=None, log=print):
    """raw clip -> [lipsync] -> denoise -> exposure -> frame generation (fps_out) -> upscale [-> lipsync]. Cached.
    lipsync `late: true` (MuseTalk only) runs it LAST, on the upscaled fps_out clip: frame generation otherwise blends
    two mouth shapes into a doubled "ghost" mouth, and the 4x upscale magnifies a mouth drawn at 480p."""
    if lipsync and not _nvidia():   # MuseTalk / LatentSync need CUDA; never cache a mouthless clip as lip-synced
        raise RuntimeError(LIPSYNC_NEEDS_GPU)
    from .fhash import cache_dir
    d = cache_dir('k6fin')
    os.makedirs(d, exist_ok=True)
    k = _fin_key(raw, fps_in, fps_out, portrait, lipsync, expo, grade)
    out = os.path.join(d, k + '.mp4')
    from .memo import touch
    touch(out)
    if os.path.exists(out):
        return out
    from .fhash import key_lock
    # a second build finishing the same clip waits here (before any GPU step: no cycle with the GPU lock), then
    # finds the first one's result
    with key_lock(out, log=log):
        if os.path.exists(out):
            return out
        return _finish_make(raw, out, fps_in, fps_out, lipsync, expo, grade, log)


def _finish_make(raw, out, fps_in, fps_out, lipsync, expo, grade, log):
    t = time.time()
    work = tempfile.mkdtemp(prefix='vf_fin_')
    try:
        src = raw
        late = bool(lipsync and lipsync.get('late'))
        if lipsync and not late:
            p = os.path.join(work, 'ls.mp4')
            if lipsync.get('engine', 'musetalk') == 'latentsync':
                _gen(['vf.gen.latentsync_run', src, lipsync['wav'], str(lipsync.get('offset', 0)), p, '8', '1.0',
                      str(lipsync.get('rate', 1.0))])
                fps_in = 25.0  # LatentSync resamples to 25 fps
            else:
                _gen(['vf.gen.lipsync', src, lipsync['wav'], str(lipsync.get('offset', 0)), p, str(lipsync.get('rate', 1.0))],
                     LS_MASK=lipsync.get('mask', ''))
            src = p
        import cv2
        c = cv2.VideoCapture(src)
        w, h = int(c.get(3)), int(c.get(4))
        c.release()
        gpu = _nvidia()
        with _Finisher(log) as step:   # denoise, frame generation and upscale: one process (or _gen per step)
            p = os.path.join(work, 'deblur.mp4')
            # DENOISE_MEDIUM, not DEBLUR: measured on 3 clips, deblur + exposure gain doubled the
            # high-frequency energy (Laplacian 3.7 -> 7.3) = crunchy, posterised "pixelated" faces; denoise kept detail
            if gpu:
                step(['vf.gen.rtx_vsr', src, p, str(w), str(h), 'DENOISE_MEDIUM'])
                src = p
            if expo:
                p = os.path.join(work, 'expo.mp4')
                cur, gain = _expo(src, p, target_l=float(expo))
                src = p
            if grade:
                p = os.path.join(work, 'grade.mp4')
                _grade(src, p, grade['ref'], float(grade.get('strength', 0.35)))
                src = p
            if not gpu:
                _hold_fps(src, fps_out, out + '.part.mp4')
            else:
                p = os.path.join(work, 'fg.mp4')
                step(['vf.gen.framegen', src, str(fps_in), str(fps_out), p, 'HIGH'])
                src = p
                p = os.path.join(work, 'up.mp4') if late else out + '.part.mp4'
                step(['vf.gen.rtx_vsr', src, p, str(w * UP), str(h * UP), UPQ])
        if gpu and late:   # after the runner is closed: MuseTalk loads next
            _gen(['vf.gen.lipsync', p, lipsync['wav'], str(lipsync.get('offset', 0)), out + '.part.mp4',
                  str(lipsync.get('rate', 1.0))],
                 LS_MASK=lipsync.get('mask', ''))
        os.replace(out + '.part.mp4', out)
        log(f'    finished {os.path.basename(raw)[:10]} in {time.time() - t:.0f}s'
            + (f' (exposure x{gain:.2f})' if expo else '')
            + ('' if gpu else ' (no NVIDIA GPU: no denoise, frame generation or upscale)'))
        return out
    finally:
        shutil.rmtree(work, ignore_errors=True)
        if os.path.exists(out + '.part.mp4'):  # a failed step must not leave a 100+ MB partial in k6fin
            try:
                os.remove(out + '.part.mp4')
            except OSError:
                pass
