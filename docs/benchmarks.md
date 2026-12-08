# Benchmarks

Measured with `python tools/bench.py` (60 s demo episode, short format, its own empty cache) unless a section says
otherwise. Add your machine: run it and open a pull request with the new section.

## 2026-12-07 · CPU only (no GPU) · full pipeline with vf only

Machine: Linux 6.18 cloud VM; Intel Xeon (Sapphire Rapids class: AVX-512, AMX bf16/int8), 4 threads, 15 GB RAM, no
GPU, no temperature sensor (`VF_THERMAL=0`). Python 3.13 (main), ffmpeg 6.1.1, libx264.
Voices: tts venv with Python 3.12, torch 2.6.0+cpu, chatterbox-tts 0.1.7, faster-whisper 1.2.1, kokoro 0.9.4.
AI clips: gen venv with Python 3.12, torch 2.15.0+cpu, diffusers 0.43.0, transformers 5.27.0.
Time, peak RAM (whole process tree) and CPU use (all threads) sampled every 0.5 s.

**Episode:** a 45 s, 9:16 test episode made with vf only: script judged by blind critics (`vf judge critics`,
`vf judge table`), two voices (Chatterbox's built-in voice and a `kokoro:af_heart` reference, 8 lines), synthesised
music and effects (`synth:` drone, rain, ring, heartbeat, hit, riser), bundled demo plates, text cards and captions. No
key frames or AI clips (those need the GPU, except `fastwan` below).

| Stage | Time | Peak RAM | CPU use | Notes |
|---|---|---|---|---|
| Script, blind critics (3 rounds) | n/a | n/a | n/a | 6.61 -> 6.78 -> 7.06 (gate 7); lowest criterion: originality 5 |
| Voices, first run (8 lines) | 221.7 s | 5.71 GB | 64 % | includes the model downloads; every line 0 % word error |
| Voices, one line changed | 26.1 s | 5.69 GB | 58 % | the other 7 lines come from the cache |
| Audio mix | 13.1 s | | | music, rain bed, 6 effects, 8 lines, ducking, loudness |
| Preview render (540x960, 30 fps), empty cache, one shot at a time | 751.7 s | 0.70 GB | 30 % | 16.7 s per video second |
| Same, `VF_RENDER_JOBS=4` | 263.2 s | 1.87 GB | 81 % | 2.9x faster; 5.8 s per video second |
| series/demo ep01 preview (60 s, no AI shots), one job, measured twice later | 624-634 s | | | 10.4-10.6 s per video second (`vf plan` uses 10.5) |
| Same, `VF_RENDER_JOBS=4` (a review run) | 231.6 s | | | 3.9 s per video second (`vf plan`: 10.5 / 2.9 = 3.6) |
| Final render (1080x1920, 60 fps), one shot | 1336.9 s for 6 s | | | ~223 s per video second, ~2.6 h for the episode one shot at a time; stopped |

CPU renders were not bit-identical run to run (two-shot test: four renders, four different video checksums, the
audio identical; 46 dB PSNR between two runs, so invisible). The composited frames were identical; libx264 with a
VBV cap (`-maxrate`/`-bufsize`) and any threading (frame or sliced) was not: the same raw frames encoded six times
gave two different files. Plain CRF is deterministic and faster, so CPU segments no longer carry the cap (NVENC keeps
it). Two renders of the test episode now give the same file.

Findings that changed vf (CHANGELOG "Unreleased"): the compositor kept one of 4 threads busy (now `VF_RENDER_JOBS`);
the thermal guard waited for ever without a sensor (Linux sensors now read; the setting is documented); the AI venvs
were only found in their Windows layout (vf/venvs.py); fonts, `vf gc` and a speaking-rate message assumed Windows; a
text card outside the Shorts safe area was only caught by `vf build` (now `vf lint` too); no female voice without a
recording (now `kokoro:` refs).

### AI video on the CPU: `gen: {engine: fastwan}`

FastWan2.2-TI2V-5B (3-step DMD, Apache-2.0), bf16 on the CPU, 480x832, 49 frames (2 s at 24 fps), same machine,
first measured 2026-12-07 with the full VAE decode:

| Step | Text-to-video | Image-to-video |
|---|---|---|
| Prompt encoding (UMT5-XXL, bf16) | 7.7 s | 151.6 s (cold disk) |
| 3 denoising steps | 120.9 s (41.8, 38.3, 40.8 s) | 247.2 s (172.3 cold, 39.0, 35.9 s) |
| VAE decode | 660.5 s (fp32) | 388.1 s (bf16, now the default) |
| Peak RSS | 3.55 GB | 3.27 GB |

That was about 8.5 minutes per 2 s clip with a warm disk, the decode the slow part. Since then (2026-12-08):

| Change | Per 2 s clip (I2V, 480x832, 49 frames) |
|---|---|
| Full Wan VAE decode, bf16 | 388 s decode, ~510 s per clip |
| Tiny decoder (TAEHV `taew2_2`, MIT; `VF_FASTWAN_VAE=tiny`, now the default) | 5.2 s decode, 125.3 s per clip (139 s wall with model loading) |
| Same, re-measured later the same day (nothing else running) | 5.3 s decode, 154.1 s per clip (steps 65, 45, 37 s; 158.7 s wall); 57 frames: 164-191 s. The shared cloud VM varies ~20 %: plan on ~2.5 min per 2 s clip |

The tiny decoder is 27 dB PSNR from the full VAE on the same latents (a little softer up close) and passes the same
clip QC (jitter 0.15 px rms, no smears after the 4 skipped start frames, smear baseline 1.12 % vs 2.6 %).
`VF_FASTWAN_VAE=bf16` keeps the full decoder for a final.

Colour: image-to-video graded every frame after the keyframe harder (contrast x1.37, chroma x1.5 from frame 1 on,
at 256x448 too, with 3 or 8 steps and with noise on the conditioning frame, so not the distillation). The runner
now matches frames 1.. to the keyframe with one YCbCr transform per clip: x1.05 contrast, x1.09 chroma. The model
also jumps closer between frame 0 and frame 2; the 4 start frames vf cuts from every k6-profile clip cover it.

Speed floor on this machine: a DiT step costs 46.6 s at 13 latent frames (49 video frames) and 15.0 s at 7 (25
frames), so about 5.5 ms per latent token per step for short clips. 30 s of 24 fps footage is ~70 000 tokens x 3
steps: ~19 min at best on 4 threads, ~10 min at 12 fps (which needs frame interpolation; vf's RIFE needs a Vulkan
GPU). The 5-6 min target for 30 s does not fit 4 CPU threads; it needs roughly 4x the compute (a 16-core CPU with
AMX) or a GPU. Below 480x832 the model breaks down (256x448 gave melted faces in text-to-video too).

End to end: `vf build` of a one-shot episode (`gen: {image: ..., engine: fastwan}`, 1.6 s, `--formats short
--preview`) on this machine: the clip 139 s, then (clip cached) finishing 2 s without the GPU steps and the whole
build 40.7 s. The Qwen3-VL take judge needs CUDA, so CPU takes are marked unjudged; clip QC still runs.

Not measured here: the GPU stages (no GPU in this machine). Run `python tools/bench.py` on a GPU machine to add a
section.
