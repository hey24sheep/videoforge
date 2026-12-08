"""Image-to-video (or text-to-video) with FastWan2.2-TI2V-5B, a 3-step DMD distill of Wan2.2-TI2V-5B (FastVideo,
Apache-2.0). Made for machines without an NVIDIA GPU: it runs on the CPU in bf16 (fast on CPUs with AMX / AVX-512
bf16). Called by vf/k6.py for shots with `gen: {engine: fastwan}`; the parent holds the GPU lock, so this child must
not take it.

    <gen venv python> -m vf.gen.fastwan_batch jobs.json

jobs.json: [{image, prompt, seed, frames, width, height, out}]. `image` may be empty: text-to-video. Prints one JSON
line per clip: {"i", "ok", "out", "seconds", "frames"} or {"i", "ok": false, "error"}.
Frames are rounded up to 4k+1; width and height are snapped down to multiples of 32.
Settings (part of the clip key, vf/engines.py): VF_FASTWAN_DEVICE cpu (default) | cuda (needs ~12 GB VRAM: the 5B
model is not offloaded), VF_FASTWAN_VAE tiny (default: the TAEHV taew2_2 decoder, vf/gen/taehv.py) | bf16 | fp32 (the
full Wan VAE: a little sharper, 75x slower on the CPU). VF_FASTWAN_THREADS sets the CPU threads (default
OMP_NUM_THREADS, the thermal guard's core cap under jobwatch, else all).
The first run downloads the model (~23 GB) into VF_HF_HOME. Prompt encodings are cached (memo global tier, keyed by
prompt, model and device): the 11 GB text encoder loads only for prompts not encoded before.
Measured 2026-12-08 (Xeon, 4 threads with AMX, 15 GB RAM, no GPU): 480x832, 49 frames: 3 steps ~40-50 s each (~155 s a clip, re-measured the same day); decode
5.2 s tiny, 388 s full VAE in bf16 (660 s in fp32; tiny vs full 27 dB PSNR, slightly softer, same clip QC); peak RSS
~3.6 GB (the weights are memory-mapped). Image-to-video keeps the keyframe as
frame 0; the model grades the frames after it harder (measured: contrast x1.37, chroma x1.5 from frame 1 on), so
match_first() pulls them back to the keyframe's colour with one transform per clip.
"""
import gc, json, math, os, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vf.memo import memo

REPO = 'FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers'
SIGMAS = (1.0, 0.757, 0.522)      # the model's DMD denoising steps (timesteps 1000, 757, 522)
DEVICE = os.environ.get('VF_FASTWAN_DEVICE', 'cpu')
VAE_DTYPE = os.environ.get('VF_FASTWAN_VAE', 'tiny')


def threads():
    """CPU threads: VF_FASTWAN_THREADS, else OMP_NUM_THREADS (jobwatch sets it to the thermal guard's core cap), else
    every core."""
    for v in ('VF_FASTWAN_THREADS', 'OMP_NUM_THREADS'):
        try:
            n = int(os.environ.get(v) or 0)
        except ValueError:
            n = 0
        if n > 0:
            return n
    return os.cpu_count() or 4


_PRE = {}   # prompt -> encoding made by embeddings() in this run, stored by fastwan_prompt_emb


@memo('global', version=lambda: f'fastwan-umt5|{REPO}|{DEVICE}|v1')
def fastwan_prompt_emb(prompt):
    """UMT5 last hidden state of one prompt up to its length (the rest is zeros): float32 [L, 4096]. Filled by
    embeddings(); a cache hit never gets here."""
    return _PRE.pop(prompt)


def _emb_cached(prompt):
    from vf.memo import key_for, tier_dir
    fn = fastwan_prompt_emb.__wrapped__
    p = os.path.join(tier_dir('global'), fn.__qualname__, key_for(fn, (prompt,), {}) + '.npy')
    return os.path.exists(p) and os.environ.get('VF_NO_CACHE') != '1'


def embeddings(prompts, encode):
    """{prompt: float32 [L, 4096]} for every prompt. encode(prompts) -> one array each is called once, with the
    prompts not in the cache only, and not at all when every prompt is cached (the encoder never loads). Returns
    (encodings, number encoded now)."""
    import numpy as np
    want = list(dict.fromkeys(prompts))
    miss = [p for p in want if not _emb_cached(p)]
    try:
        if miss:
            _PRE.update(zip(miss, encode(miss)))
        return {p: np.array(fastwan_prompt_emb(p), np.float32) for p in want}, len(miss)
    finally:
        _PRE.clear()


def frames_4k1(n):
    """Wan needs 4k+1 frames: round up."""
    n = max(1, int(n))
    return 4 * math.ceil((n - 1) / 4) + 1


def snap32(x):
    return max(32, int(x) // 32 * 32)


def _log(s):
    print(s, file=sys.stderr, flush=True)


def _load_image(path, w, h):
    """The keyframe, scaled to cover w x h and centre-cropped."""
    from PIL import Image
    im = Image.open(path).convert('RGB')
    s = max(w / im.width, h / im.height)
    im = im.resize((max(w, round(im.width * s)), max(h, round(im.height * s))), Image.LANCZOS)
    l, t = (im.width - w) // 2, (im.height - h) // 2
    return im.crop((l, t, l + w, t + h))


def match_first(frames, n_est=4):
    """Colour of frames 1.. matched to frame 0 (the keyframe): one affine per YCbCr channel (mean and spread), estimated
    from frames 1..n_est, where the content is still close to frame 0, and applied to every frame so it cannot
    flicker. frames: uint8 [N, H, W, 3] RGB; returns the same shape."""
    import numpy as np
    if len(frames) < 2:
        return frames
    M = np.float32([[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5], [0.5, -0.418688, -0.081312]])
    ycc = frames.astype(np.float32) @ M.T
    ref, est = ycc[0].reshape(-1, 3), ycc[1:1 + n_est].reshape(-1, 3)
    mr, sr, me, se = ref.mean(0), ref.std(0), est.mean(0), est.std(0)
    gain = np.where(se > 1e-3, sr / np.maximum(se, 1e-3), 1.0).astype(np.float32)
    out = frames.copy()
    out[1:] = np.clip(((ycc[1:] - me) * gain + mr) @ np.linalg.inv(M).T, 0, 255).round().astype(np.uint8)
    return out


def _write_mp4(frames, out, fps=24):
    """frames: uint8 [N, H, W, 3] -> near-lossless H.264 for the finishing chain."""
    n, h, w, _ = frames.shape
    p = subprocess.Popen([os.environ.get('VF_FFMPEG') or 'ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}',
                          '-r', str(fps), '-i', '-', '-c:v', 'libx264', '-crf', '12', '-preset', 'fast',
                          '-pix_fmt', 'yuv420p', out], stdin=subprocess.PIPE)
    p.stdin.write(frames.tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError(f'ffmpeg exited {p.returncode}')


def main():
    jobs = json.load(open(sys.argv[1]))
    from vf import thermal
    import numpy as np
    import torch
    torch.set_num_threads(threads())
    from huggingface_hub import snapshot_download
    from diffusers import AutoencoderKLWan, WanTransformer3DModel
    from transformers import AutoTokenizer, UMT5EncoderModel
    dev = torch.device(DEVICE)
    vdt = torch.float32 if VAE_DTYPE == 'fp32' else torch.bfloat16   # the full VAE also encodes the keyframe
    M = snapshot_download(REPO)

    # 1. every prompt not encoded before through the text encoder (~11 GB in bf16), then free it before the DiT loads
    t = time.time()

    def encode(prompts):
        # the same gate as every other text encoder: only with --allow-encode (VF_ALLOW_ENCODE=1) and enough free RAM
        # (VF_ENCODE_MIN_RAM), checked before the 11 GB of weights load
        from vf.gen.guard import allow_encoder
        allow_encoder('fastwan text encoder (UMT5-XXL, 11 GB)', len(prompts), park=False, what=prompts)
        tok = AutoTokenizer.from_pretrained(M, subfolder='tokenizer')
        te = UMT5EncoderModel.from_pretrained(M, subfolder='text_encoder', torch_dtype=torch.bfloat16).to(dev)
        out = []
        with torch.no_grad():
            for p in prompts:
                ids = tok([p], padding='max_length', max_length=512, truncation=True, return_tensors='pt')
                e = te(ids.input_ids.to(dev), attention_mask=ids.attention_mask.to(dev)).last_hidden_state
                out.append(e[0, :int(ids.attention_mask.sum())].float().cpu().numpy())   # bf16 -> f32: exact
        del te
        gc.collect()
        return out
    enc, n_new = embeddings([j['prompt'] for j in jobs], encode)
    embs = []
    for j in jobs:   # zero-padded to 512 tokens in bf16, as the encoder's output was
        a = enc[j['prompt']]
        e = torch.zeros(1, 512, a.shape[1], dtype=torch.bfloat16)
        e[0, :len(a)] = torch.from_numpy(a).to(torch.bfloat16)
        embs.append(e.to(dev))
    _log(f'[fastwan] {len(enc)} prompt(s): {n_new} encoded, {len(enc) - n_new} cached, {time.time() - t:.0f}s '
         f'on {DEVICE}')

    vae = AutoencoderKLWan.from_pretrained(M, subfolder='vae', torch_dtype=vdt).to(dev)
    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).to(dev)
    std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).to(dev)
    tiny = None
    if VAE_DTYPE == 'tiny':
        from vf.gen.taehv import TinyWanDecoder
        tiny = TinyWanDecoder.load('taew2_2', device=dev, dtype=torch.float32)
    tr = WanTransformer3DModel.from_pretrained(M, subfolder='transformer', torch_dtype=torch.bfloat16).to(dev)
    zc = tr.config.in_channels

    for i, j in enumerate(jobs):
        thermal.wait_cool(log=_log, what=f'fastwan clip {i + 1}')
        t0 = time.time()
        try:
            w, h, n = snap32(j['width']), snap32(j['height']), frames_4k1(j['frames'])
            lf, lh, lw = (n - 1) // 4 + 1, h // 16, w // 16
            g = torch.Generator().manual_seed(int(j['seed']))
            mask = torch.ones(1, 1, lf, lh, lw, device=dev)
            cond = None
            if j.get('image'):
                im = np.array(_load_image(j['image'], w, h))   # writable: torch warns on a read-only array
                x = (torch.from_numpy(im).permute(2, 0, 1)[None, :, None].float() / 127.5 - 1).to(dev, vdt)
                with torch.no_grad():
                    cond = (vae.encode(x).latent_dist.mode().float() - mean) / std
                mask[:, :, 0] = 0          # frame 0 is the keyframe: kept as is, timestep 0
            x0 = None
            for k, s in enumerate(SIGMAS):
                noise = torch.randn(1, zc, lf, lh, lw, generator=g).to(dev)
                xt = noise if x0 is None else (1 - s) * x0 + s * noise
                if cond is not None:
                    xt = (1 - mask) * cond + mask * xt
                ts = (mask[0, 0][:, ::2, ::2] * (s * 1000)).flatten()[None]
                with torch.no_grad():
                    v = tr(hidden_states=xt.to(torch.bfloat16), timestep=ts, encoder_hidden_states=embs[i],
                           return_dict=False)[0].float()
                x0 = xt - s * v            # flow prediction: v = noise - x0
                if cond is not None:
                    x0 = (1 - mask) * cond + mask * x0
                _log(f'[fastwan] clip {i + 1} step {k + 1}/{len(SIGMAS)} {time.time() - t0:.0f}s')
            if tiny is not None:     # takes the normalised latents; [1, N, 3, H, W] in [0, 1]
                fr = (tiny.decode(x0)[0] * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
            else:
                with torch.no_grad():
                    vid = vae.decode((x0 * std + mean).to(vdt)).sample.float()
                fr = ((vid[0].clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 3, 0).cpu().numpy()
            if cond is not None:
                fr = match_first(fr)
            _write_mp4(fr, j['out'])
            print(json.dumps(dict(i=i, ok=True, out=j['out'], seconds=round(time.time() - t0, 1), frames=n)),
                  flush=True)
        except Exception as e:
            print(json.dumps(dict(i=i, ok=False, error=f'{type(e).__name__}: {e}')), flush=True)


if __name__ == '__main__':
    main()
