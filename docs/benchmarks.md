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

FastWan2.2-TI2V-5B (3-step DMD, Apache-2.0), bf16 on the CPU, 480x832, 49 frames (2 s at 24 fps), same machine.

| Step | Text-to-video | Image-to-video |
|---|---|---|
| Prompt encoding (UMT5-XXL, bf16) | 7.7 s | 151.6 s (cold disk) |
| 3 denoising steps | 120.9 s (41.8, 38.3, 40.8 s) | 247.2 s (172.3 cold, 39.0, 35.9 s) |
| VAE decode | 660.5 s (fp32) | 388.1 s (bf16, now the default) |
| Peak RSS | 3.55 GB | 3.27 GB |

About 8.5 minutes per 2 s clip with a warm disk, so a 30 s piece of AI footage is roughly 2 hours on 4 threads. The
decode is the slow part; a CPU without AMX or AVX-512 bf16 will be several times slower.

Not measured here: the GPU stages (no GPU in this machine). Run `python tools/bench.py` on a GPU machine to add a
section.
