"""`profile: k6` video path (render-side orchestration; heavy work runs in the gen venv as separate processes so
each model's RAM is returned before the next starts - running them together hung the GPU driver on 2026-11-02).

  generate:  Kandinsky 6.0 Lite distill (MIT), fp8 DiT resident + SageAttention, 6 steps, TAEHV decode
             384x672 (~1.3 min / 5 s clip) or `gen: {hires: true}` 480x864 (~4.3 min) for close-ups of faces
  finish:    [lip-sync] -> denoise (RTX VSR 1x DENOISE_MEDIUM) -> exposure match -> NVIDIA frame generation to
             fps/speed -> RTX VSR 4x ULTRA (1536x2688: camera push-ins then DOWN-sample, staying sharp)

Both stages are content-cached (global tier, cache/k6 and cache/k6fin): a shot regenerates only when its first frame,
prompt, seed, size, frames, steps or finishing options change. Measured numbers: memory/film-pipeline-performance.
shot gen options: hires, steps, lipsync: {engine: musetalk|latentsync, mask: lips|face}, expo: false | target L.
"""
import hashlib, json, os, shutil, subprocess, tempfile, time
_AI = os.environ.get('VF_AI_ROOT', r'C:\videoforge-ai')  # root of the AI venvs, tools and models (README: Configuration)
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN_PY = os.path.join(_AI, 'tools', 'envs', 'gen', 'Scripts', 'python.exe')
K6_VERSION = 'k6lite-distill|fp8|sage1|vae-tiled-cap6.5|prelift2|v3'  # 2026-11-02: full VAE decode (TAEHV caused blocky skin)
# 2026-11-10 A/B (docs/model_optimization_plan.md): the DiT in full bf16, block-offloaded, is FASTER than the fp8-stored
# resident one (13.3 vs 16.9 s/step: layerwise fp8 casting costs more than streaming) and it IS the model's own precision
# (fp8store vs bf16: SSIM 0.959-0.984). New clips use bf16; a clip already cached under the fp8 key is reused (approved
# episodes stay identical). VF_K6_PREC=fp8store brings the old path back.
K6_PREC = os.environ.get('VF_K6_PREC', 'bf16')
K6_VERSION_BF16 = 'k6lite-distill|bf16-offload|sage1|vae-tiled-cap6.5|prelift2|v3'
EXPO_MODE = os.environ.get('VF_EXPO', 'filmic')  # filmic | linear (v9)
SIZE = {False: (384, 672), True: (480, 864)}  # portrait (W, H); landscape swaps
# `gen: {engine: wan}`: Wan 2.2 TI2V 5B (fast profile, vf/gen/video.py) makes the raw clip instead; everything after
# (QC, start trim, lip-sync, finishing) is shared. Measured 2026-11-02: ~32 s/clip at 480x832, sharper faces.
WAN_SIZE = (480, 832)
WAN_VERSION = 'wan22-ti2v5b-fast|v1'
# `gen: {engine: ltx}`: LTX-2.5 distilled 22B int8 through WanGP (vf/gen/ltx_batch.py, talk venv) makes the raw clip.
# Blind A/B 2026-11-11 on 5 hard shots (hands, walk, pour, grab, face), same keyframes: LTX 5.4 vs K6 3.0 mean critic
# score, LTX won 4 of 5; ~47 s/clip vs ~78 s. Sizes are multiples of 64 (LTX snaps others down).
LTX_SIZE = tuple(int(x) for x in os.environ.get('VF_LTX_SIZE', '384x704').split('x'))
LTX_VERSION = 'ltx25-22b-distilled|int8|8step|v1'
TALK_PY = os.path.join(_AI, 'tools', 'envs', 'talk', 'Scripts', 'python.exe')
# `gen: {engine: wan22}`: Wan2.2-I2V-A14B (Apache-2.0) through WanGP (vf/gen/ltx_batch.py, talk venv): int8 quanto
# high + low experts, fused int8 kernels, SageAttention 2, profile-4 weight streaming, one model load per batch, and the
# lightx2v Lightning Seko-V1 4-step LoRAs (high on phase 1, low on phase 2, guidance 1, shift 5, switch at 900 = the
# diffusers `quality` profile's settings). 16 fps native; finishing does frame generation to the output rate.
# A/B against the diffusers GGUF Q4 path (vf/gen/video.py `quality`): docs/model_research.md.
WAN22_SIZE = tuple(int(x) for x in os.environ.get('VF_WAN22_SIZE', '480x832').split('x'))
WAN22_VERSION = 'wan22-i2v-a14b|wgp-int8|lightning-seko-v1|4step|v1'
_WAN22_WGP = dict(num_inference_steps=4, guidance_phases=2, switch_threshold=900, guidance_scale=1,
                  guidance2_scale=1, flow_shift=5, sample_solver='euler',
                  activated_loras=['wan22_i2v_lightning_seko_v1_high.safetensors',
                                   'wan22_i2v_lightning_seko_v1_low.safetensors'],
                  loras_multipliers='1;0 0;1')
# engine facts (runner module, venv, fps, sizes, extra runner args): vf/engines.py
UP = int(os.environ.get('VF_UP', 2))  # 2x HIGH beat 4x ULTRA on faces (2026-11-02: pores vs paint)  # final RTX VSR scale
UPQ = os.environ.get('VF_UPQ', 'HIGH')  # RTX VSR quality for that pass
FIN_VERSION = f'fin|denoise-med|expo-{EXPO_MODE}|vfg-high|vsr{UP}-{UPQ.lower()}|v3'


_FIN_SRC = ('vf/gen/rtx_vsr.py', 'vf/gen/framegen.py')
_LS_SRC = {'musetalk': 'vf/gen/lipsync.py', 'latentsync': 'vf/gen/latentsync_run.py'}
# Source hash of the finishing code when this was introduced (2026-11-03). Finishes made before then were made by
# this code, so they keep their keys; any later edit of these files or of _expo/_grade changes the key (the audit
# found k6fin keyed on FIN_VERSION only: code edits silently served stale finishes). Note: finishes written before
# 2026-11-03 13:00 are lossless h264, later ones near-lossless cq13 (rtx_vsr final pass) under the same keys: visually
# identical after the compositor's own re-encode, so they were not invalidated.
# 2026-11-03 (Q5): the lip-sync scripts only key clips that use them (editing lipsync.py re-finished all 15 clips).
# _FIN_BASE = core hash (rtx_vsr + framegen + _expo/_grade helpers) at that split, so existing keys are unchanged.
_FIN_BASE = '7cbeb4189b6a7aeb'


def _src_hash(files, fns=()):
    import inspect
    h = hashlib.sha1()
    for f in files:
        try:
            h.update(open(os.path.join(ROOT, f), 'rb').read().replace(bytes([13, 10]), bytes([10])))  # CRLF-proof
        except OSError:
            pass
    for fn in fns:
        h.update(inspect.getsource(fn).encode())
    return h.hexdigest()[:16]


# 2026-11-10: lipsync.py / latentsync_run.py got the VF_AI_ROOT path change (same default paths, no behaviour change);
# their new file hashes map back to the old ones so finished lip-sync clips stay cached.
# 2026-12-07: the default AI folder changed again (C:\videoforge-ai); same mapping.
_LS_SAME = {'5ae0136235a4a682': '57fb48deb476cd83', '5ccb33d3659b6379': 'bc79a69324d53ee7',
            'd73363f2a6c6f73f': '57fb48deb476cd83', 'e3398f2ccd920bc6': 'bc79a69324d53ee7'}


def _fin_code(engine=None):
    d = _src_hash(_FIN_SRC, (_expo, _grade, _mid_frame, _stream_lossless))
    core = () if d == _FIN_BASE else (d,)
    if engine not in _LS_SRC:
        return core
    ls = _src_hash([_LS_SRC[engine]])
    return core + (_LS_SAME.get(ls, ls),)


def _fhash(p):
    """A file input of a key = its CONTENT (vf/fhash.py, stat-cached): moving or copying the repo keeps every key."""
    from .fhash import content_hash
    return content_hash(p)


def _fhash_legacy(p):
    """FROZEN (keys made before 2026-12-07): absolute path | size | whole-second mtime, the old path of an adopted file."""
    from .fhash import legacy_fh
    return legacy_fh(p)


def _key(*parts):
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:24]


def _num(x):
    """New keys: numbers by value (24 == 24.0), floats to 9 places; recursive through lists and dicts."""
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


def _legacy_src(d, old_k):
    """The old key's file: in folder d, else in the same-named folder of an old cache root (before 2026-12-07 k6 and
    k6fin always lived in <repo>/cache, whatever VF_GLOBAL_CACHE said: vf/fhash.legacy_roots). None when absent."""
    from .fhash import legacy_roots
    p = os.path.join(d, old_k + '.mp4')
    if os.path.exists(p):
        return p
    for r in legacy_roots():
        q = os.path.join(r, os.path.basename(d), old_k + '.mp4')
        if os.path.exists(q):
            return q
    return None


def _adopt_out(d, old_k, new_k, what):
    """Old entry -> the clip path to use: <d>/<new_k>.mp4 once it is adopted (hard link or copy + alias); the OLD file
    itself when it could not be adopted (an I/O error: it is used where it is, in this folder or in an old cache root;
    nothing regenerated); None when there is no old entry (or old_k is None)."""
    from .fhash import adopt_or_old
    src = _legacy_src(d, old_k) if old_k else None
    if src is None:
        return None
    try:
        return adopt_or_old(src, os.path.join(d, new_k + '.mp4'), what=what)
    except Exception:   # never let the legacy layer break a build
        return src


def _adopt(d, old_k, new_k, what):
    """_adopt_out as a key in folder d (new_k, or old_k when the old file is used where it is in d), the old file's
    path when it stays in another cache root, None when there is no old entry."""
    got = _adopt_out(d, old_k, new_k, what)
    if got is None:
        return None
    if os.path.normcase(os.path.abspath(os.path.dirname(got))) == os.path.normcase(os.path.abspath(d)):
        return os.path.splitext(os.path.basename(got))[0]
    return got


def _legacy_out(d, old_key_fn, new_k, what):
    """fhash.legacy_try around one old-key lookup (old_key_fn() -> old key or None): the drive-letter variant of the
    old paths is tried too."""
    from .fhash import legacy_try
    return legacy_try(lambda: _adopt_out(d, old_key_fn(), new_k, what))


ENGINE_IDLE_S = int(os.environ.get('VF_ENGINE_IDLE', 2700))  # engine runner silent this long = hung
CLIP_KEY = 'clip|v2'   # new clip keys: content of the stills, engine settings and precision are part of the key
# What the old (pre 2026-12-07) clip keys implied about the engine settings: an old entry is only reused when the
# current settings are still these (the old keys held no settings: a changed LoRA / step count would have hit them).
_LEGACY_SETTINGS = {
    'wan': dict(extra=dict(profile='fast'), fps=24),
    'ltx': dict(extra={}, fps=24, model='ltx2_25_22B_distilled', steps=8),
    'wan22': dict(extra=dict(model='i2v_2_2', round=4, fps=16, wgp=dict(
        num_inference_steps=4, guidance_phases=2, switch_threshold=900, guidance_scale=1, guidance2_scale=1,
        flow_shift=5, sample_solver='euler', activated_loras=['wan22_i2v_lightning_seko_v1_high.safetensors',
                                                            'wan22_i2v_lightning_seko_v1_low.safetensors'],
        loras_multipliers='1;0 0;1')), fps=16),
}
_ENGINE_VERSION = {'wan': WAN_VERSION, 'ltx': LTX_VERSION, 'wan22': WAN22_VERSION}   # FROZEN: legacy keys only


def _engine_settings(eng):
    """Everything that changes an engine's output besides the job itself (vf/engines.py Engine.settings)."""
    from .engines import get
    return get(eng).settings()


def _batch_engine(j):
    """The job's engine when it is not K6 (a batch-runner engine from vf/engines.py), else None."""
    from .engines import of_job
    E = of_job(j)
    return None if E.runner == 'k6' else E


def _clip_key_new(j, prec=None):
    E = _batch_engine(j)
    if E is not None:   # every registered engine, built-in or new: its own name, version and settings
        return _key(CLIP_KEY, E.name, E.version, _num(E.settings()), _fhash(j['image']), j['prompt'],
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


def _clip_key_legacy(j, prec=None):
    """FROZEN: the key the old clips() block made (k6: the fp8 key, or the bf16 one for prec='bf16'). None when the
    current engine settings differ from what the old key stood for."""
    E = _batch_engine(j)
    eng = E.name if E is not None else None
    f = _fhash_legacy
    if E is not None:
        if eng not in _ENGINE_VERSION or _engine_settings(eng) != _LEGACY_SETTINGS[eng]:
            return None   # an engine added after 2026-12-07 has no old keys
        if eng == 'wan22':
            return _key(WAN22_VERSION, f(j['image']), j['prompt'], j['seed'], j['frames'], j['width'], j['height'],
                        f(j['last_image']) if j.get('last_image') else None)
        return _key(_ENGINE_VERSION[eng], f(j['image']), j['prompt'], j['seed'], j['frames'], j['width'], j['height'])
    args = (f(j['image']), j['prompt'], j['seed'], j['frames'], j['width'], j['height'], j.get('steps', 6))
    return _key(K6_VERSION_BF16 if prec == 'bf16' else K6_VERSION, *args)


def _prec_order():
    """New-key precisions a K6 clip is looked up under, in order. Before 2026-12-07 bf16 read the fp8 key, then its
    own; every OTHER precision (int8, the default since 2026-11-10, and fp8store) read and WROTE the fp8 key. The new
    fp8store key stands for that old fp8 key: an old fp8-key clip is adopted under it, and every precision looks it up
    as the old code read the fp8 key, so switching VF_K6_PREC never regenerates an approved clip (even after gc binned
    the old name). New clips of int8 (or any other) are made under their own key."""
    return {'bf16': ['fp8store', 'bf16'], 'fp8store': ['fp8store']}.get(K6_PREC, [K6_PREC, 'fp8store'])


def _clip_out(j, d):
    """Path of one raw clip (folder d, or an old file used where it is). New key first; then the old key, adopted
    under the new one (hard link, nothing regenerated)."""
    has = lambda k: os.path.exists(os.path.join(d, k + '.mp4'))
    if _batch_engine(j) is not None:
        k = _clip_key_new(j)
        if not has(k):
            got = _legacy_out(d, lambda: _clip_key_legacy(j), k, f"clip {j['engine']}")
            if got:
                return got
        return os.path.join(d, k + '.mp4')
    for p in _prec_order():
        k = _clip_key_new(j, p)
        if has(k):
            return os.path.join(d, k + '.mp4')
    # old keys: the fp8 one (read by every precision) under the fp8store key; bf16 also its own bf16 key
    for p in (['fp8store', 'bf16'] if K6_PREC == 'bf16' else ['fp8store']):
        got = _legacy_out(d, lambda: _clip_key_legacy(j, p), _clip_key_new(j, p), f'clip k6 {p}')
        if got:
            return got
    return os.path.join(d, _clip_key_new(j, K6_PREC) + '.mp4')


def _clip_key(j, d):
    """Cache key of one raw clip in folder d (the stem of _clip_out)."""
    return os.path.splitext(os.path.basename(_clip_out(j, d)))[0]


def _fin_key(raw, fps_in, fps_out, portrait, lipsync, expo, grade, legacy=False):
    """Key of one finished clip. legacy=True: FROZEN old key (path + mtime of raw, the wav and the grade reference)."""
    f = _fhash_legacy if legacy else _fhash
    ls = dict(lipsync, wav=f(lipsync['wav'])) if lipsync else None
    gr = (f(grade['ref']), float(grade.get('strength', 0.35))) if grade else None
    code = _fin_code(lipsync.get('engine', 'musetalk') if lipsync else None)
    if legacy:
        return _key(FIN_VERSION, f(raw), fps_in, round(fps_out, 4), ls, expo, portrait, gr, *code)
    return _key('fin|v2', FIN_VERSION, f(raw), _num(fps_in), _num(round(fps_out, 4)), _num(ls), _num(expo), portrait,
                _num(gr), *code)


def _gen(args, timeout=1800, **env):
    """One finishing step in the gen venv. Holds the GPU lock (2026-11-03 audit: finishing ran next to the judge and
    the next K6 batch -> spill) and a timeout (a hung step used to block the build forever)."""
    from .gpulock import gpu_lock
    from .proc import run
    e = dict(os.environ, **{k: str(v) for k, v in env.items()})
    with gpu_lock('vf finish ' + args[0]):
        run([GEN_PY, '-m'] + args, timeout=timeout, cwd=ROOT, env=e)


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
            # no finishing in parallel: the generator holds the GPU (2026-11-02: both crawl)
        else:
            errors[j['out']] = f"{E.name}: {r.get('error')}"
            log(f"    {E.name} clip {i + 1} failed: {r.get('error')}")

    try:
        with gpu_lock(f'vf {E.name}'):
            rc = _run_watched([E.python, '-m', E.module, jf], E.name, log, on_line)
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
    Stopped, not parked: 2026-11-06 (an outro build) the parked worker's RAM made the K6 encode pass refuse to run
    (14.2 GB free, needs 20). The worker reloads its models in ~6 s."""
    try:
        from .gen import bridge as _br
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
                # generation) on the GPU at the same time overflows the 8 GB card and both stall (2026-11-02, 30 min)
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
        # and the noise floor under the black point stays black (2026-11-02 Phase 1)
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
           '-r', f'{fps}', '-i', '-', '-c:v', 'h264_nvenc', '-tune', 'lossless', '-pix_fmt', 'yuv420p', out]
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
    """raw clip -> [lipsync] -> deblur -> exposure -> frame generation (fps_out) -> 4x upscale [-> lipsync]. Cached.
    lipsync `late: true` (MuseTalk only) runs it LAST, on the upscaled fps_out clip: frame generation otherwise blends
    two mouth shapes into a doubled "ghost" mouth, and the 4x upscale magnifies a mouth drawn at 480p (2026-11-03)."""
    from .fhash import cache_dir
    d = cache_dir('k6fin')
    os.makedirs(d, exist_ok=True)
    k = _fin_key(raw, fps_in, fps_out, portrait, lipsync, expo, grade)
    out = os.path.join(d, k + '.mp4')
    if not os.path.exists(out):   # made before 2026-12-07: adopt the old key's finish (nothing is re-finished)
        out = _legacy_out(d, lambda: _fin_key(raw, fps_in, fps_out, portrait, lipsync, expo, grade, legacy=True), k,
                          'finish') or out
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
        p = os.path.join(work, 'deblur.mp4')
        # DENOISE_MEDIUM, not DEBLUR: measured 2026-11-02 on 3 clips, deblur + exposure gain doubled the
        # high-frequency energy (Laplacian 3.7 -> 7.3) = crunchy, posterised "pixelated" faces; denoise kept detail
        _gen(['vf.gen.rtx_vsr', src, p, str(w), str(h), 'DENOISE_MEDIUM'])
        src = p
        if expo:
            p = os.path.join(work, 'expo.mp4')
            cur, gain = _expo(src, p, target_l=float(expo))
            src = p
        if grade:
            p = os.path.join(work, 'grade.mp4')
            _grade(src, p, grade['ref'], float(grade.get('strength', 0.35)))
            src = p
        p = os.path.join(work, 'fg.mp4')
        _gen(['vf.gen.framegen', src, str(fps_in), str(fps_out), p, 'HIGH'])
        src = p
        if late:
            p = os.path.join(work, 'up.mp4')
            _gen(['vf.gen.rtx_vsr', src, p, str(w * UP), str(h * UP), UPQ])
            _gen(['vf.gen.lipsync', p, lipsync['wav'], str(lipsync.get('offset', 0)), out + '.part.mp4',
                  str(lipsync.get('rate', 1.0))],
                 LS_MASK=lipsync.get('mask', ''))
        else:
            _gen(['vf.gen.rtx_vsr', src, out + '.part.mp4', str(w * UP), str(h * UP), UPQ])
        os.replace(out + '.part.mp4', out)
        log(f'    finished {os.path.basename(raw)[:10]} in {time.time() - t:.0f}s'
            + (f' (exposure x{gain:.2f})' if expo else ''))
        return out
    finally:
        shutil.rmtree(work, ignore_errors=True)
        if os.path.exists(out + '.part.mp4'):  # a failed step must not leave a 100+ MB partial in k6fin
            try:
                os.remove(out + '.part.mp4')
            except OSError:
                pass
