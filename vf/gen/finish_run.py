"""The NVIDIA finishing steps of one clip in ONE process (vf/k6.py `_finish_make`): RTX VSR denoise, frame generation
and the RTX VSR upscale run here one after another, so torch, CUDA and the NVIDIA SDK start once per clip instead of
once per step. Each step calls the same function with the same arguments as `python -m vf.gen.rtx_vsr ...` /
`python -m vf.gen.framegen ...` (their __main__ blocks), so the output is the same; vf/k6.py falls back to those
separate processes when this runner fails.

    <gen venv python> -m vf.gen.finish_run

stdin: one JSON list per line, the old command line after `-m`: ["vf.gen.rtx_vsr", src, out, W, H, QUALITY] or
["vf.gen.framegen", src, fps_in, fps_out, out, MODE]. stdout: one answer line per request,
`FINISH {"ok": true, "msg": ...}` or `FINISH {"ok": false, "error": ...}`; other output goes to stderr. Exits at the
end of its input. The parent holds the GPU lock and the per-step timeout.
"""
import json, sys

TAG = 'FINISH '


def step(a):
    """One old command line (module name first) -> the line its __main__ printed."""
    mod, x = a[0], [str(v) for v in a[1:]]
    if mod == 'vf.gen.rtx_vsr':
        from .rtx_vsr import upscale
        W, H = (int(x[2]), int(x[3])) if len(x) >= 4 else (1080, 1920)
        q = x[4] if len(x) >= 5 else 'ULTRA'
        n, dt = upscale(x[0], x[1], W, H, q)
        return f'RTX VSR {q} {W}x{H}: {n} frames in {dt:.1f}s ({n / max(dt, 1e-9):.0f} fps) -> {x[1]}'
    if mod == 'vf.gen.framegen':
        from .framegen import retime
        n, m, dt = retime(x[0], float(x[1]), float(x[2]), x[3], x[4] if len(x) > 4 else 'HIGH')
        return f'FRAMEGEN {n} -> {m} frames in {dt:.1f}s -> {x[3]}'
    raise ValueError(f'not a finishing step: {mod!r}')


def serve(inp, out):
    for line in inp:
        if not line.strip():
            continue
        try:
            r = dict(ok=True, msg=step(json.loads(line)))
        except Exception as e:
            import traceback
            traceback.print_exc()
            r = dict(ok=False, error=f'{type(e).__name__}: {e}')
        out.write(TAG + json.dumps(r) + '\n')
        out.flush()


if __name__ == '__main__':
    answers = sys.stdout
    sys.stdout = sys.stderr   # a library print must not land between the answers
    serve(sys.stdin, answers)
