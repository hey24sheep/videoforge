# videoforge reference

Details behind the README and the [episodes guide](episodes.md): the episode spec, the cast lock, styles, camera, caching, quality gates and models.
Start with the README; come here for the full field list.

## Episode format (episode.yaml)
```yaml
title: My Episode
style: papercraft            # optional; else the series style
genre: "cozy mystery"        # optional; named by the script and review judges (episode > series > style > "drama")
fps: 60
look: {bloom: 0.3}           # overrides style/series grade
gen: {size: [832, 480], retries: 2}    # defaults for every shot's gen: block
camera: {move: push_in, amount: 0.05, handheld: 0.2}   # default virtual camera (style/series/episode)
audio:
  music: {src: ../assets/music.wav, gain_db: -9, duck_db: -8, fade_in: 1, fade_out: 2}
  beds: [{src: "synth:rain?dur=60", gain_db: -17}]          # ambience, never ducked
  sfx: [{src: ../assets/hit.wav, at: 12.4, gain_db: -3}, {src: "synth:ring?dur=3", at: 0.2}]
  # src may be a file or synth:<rain|drone|piano|ring|heartbeat|thunder|hit|riser|tick|chip|pluck|arp|pad>?key=value (vf/synth.py)
dialogue:                    # wav: file, or text spoken by the series voice (TTS stage), or dur: for silent captions
  - {who: narrator, at: 1.0, text: "Line.", wav: ../voice/l1.wav, note: "delivery notes"}
  - {who: caller, at: 4.0, text: "2:40.", say: "Two forty.", fx: phone, exaggeration: 0.7}
shots:
  - id: ai_shot              # AI footage: key frame (text->image) -> clip (image->video), cached
    dur: 5
    gen: {keyframe: "the complete first frame: every prop/state the motion uses, {name} from series characters",
          motion: "what moves inside a still frame (no camera words)", seed: 1, keyframe_seed: 1,
          keyframe_candidates: 3, image_from: other_shot_id, speed: 1.0, profile: fast, sharpen: 0.35,
          still: false,      # true = no AI motion: the keyframe moved by the camera (2.5D parallax) - see director.md
          judge: [{q: "Is a coffee cup held in the woman's hands in the last frames?", expect: yes}],
          qc: {locked: true, people: true, smoke: false, water: false}, lip_sync: false}
    camera: {move: dolly_zoom, amount: 0.12, handheld: 0.1, parallax: 1.0, ease: io}   # vf/camera.py
  - id: open                 # optional
    dur: 5
    transition: {type: fade, dur: 0.5}     # cut | fade | dip | dip_white | flash
    # moves: push_in pull_out pan_left/right tilt_up/down truck_left/right drift crash_zoom dolly_zoom
    #        orbit_left/right rise settle none; + handheld, blur (180-degree shutter), parallax (depth), focus,
    #        start/end, ease; legacy keyframes zoom/roll/shake stack on top. `camera: false` = locked off (shot,
    #        episode or series; vf/autolayout.py shots carry their own camera: pass cam=False to lock one).
    camera: {move: push_in, amount: 0.06, handheld: 0.15, blur: 1.0, zoom: [[0, 1.0], [5, 1.02]]}
    flash: [[2.4, 0.6]]                     # impact flashes [time, strength]
    allow_black: false                      # silence the black-frame QC for intended blacks
    caption_y: 0.42                         # move this shot's captions off a clue (Shorts safe y 0.10-0.78)
    layers:                                 # drawn bottom to top
      - {type: video, src: clips/open.mp4, fit: cover, focus: [0.5, 0.5], zoom: 1.0, speed: 1, loop: false}
      - {type: image, src: ../assets/bg.png, zoom: [[0, 1], [5, 1.1]], focus: [[0, [0.4, 0.5]], [5, [0.6, 0.5]]]}
      - {type: sprite, src: cutout_frames/, x: 0.3, y: 0.92, h: 0.7, fps: 16, anchor: [0.5, 1.0], mirror: false}
      - {type: text, text: "TITLE", font: title, size: 0.08, x: 0.5, y: 0.4, at: 0.5, until: 4.5,
         anim: fade|pop|slide|type, stroke: 0.04, plate: 0.0, short: {y: 0.3}}   # per-format override
      - {type: gradient, top: '#101820', bottom: '#000000', glow: '#ff9a4a', glow_at: [0.5, 0.6]}
      - {type: text, in_scene: true, text: "1205", font: segoepr.ttf, rotate: -4, soft: 0.05, blend: screen}
        # in-scene props the model can't draw: writing in fog, ink in a ledger (blend: multiply), a stamp
      - {type: rain, intensity: 0.75, angle: 7, speed: 1.0, opacity: 0.14, layers: 3}   # procedural depth rain
      - {type: solid, color: '#000000', radial: {center: [0.5, 0.42], radius: 0.28}, opacity: [[0, 0], [2, 0.9]]}
        # a light source dying: darken the bulb and its glow, not the whole frame (invert: true = all but it)
```
Any value can be keyframed `[[t, v], ...]` (shot-local seconds, eased). Any layer can override settings per
format with `yt: {...}` / `short: {...}` (yt4k inherits `yt:`); 9:16 uses the same normalised coordinates on a
vertical frame, so move the focus / text for vertical framing there. Text must stay in the platform safe area
(QC error otherwise): 9:16 x 0.06-0.88 (the right strip holds the like/comment buttons), y 0.10-0.78.

**Text is an overlay by default:** titles and captions are drawn after grading and camera moves, so white stays
white and text never shakes. Add `in_scene: true` to a text layer to make it part of the scene (graded, moved by
the camera). **Colour:** sources are display images; the default `tonemap: knee` keeps them exact and only rolls
off highlights (bloom, flashes); `tonemap: aces` gives a filmic curve. Output is BT.709-tagged H.264 with dither.

## Cast lock: the same face in every shot and every episode (vf/cast.py)
Add a cast sheet to `series.yaml` once; every episode of the series then uses it with no per-shot work:
```yaml
cast_lock: true                # whole series; cast_lock_except: [ep01] keeps listed episodes on the old path
cast_threshold: 0.40           # SFace cosine: same person ~0.55-0.89, different people ~0.02-0.33
cast:
  mara:
    name: Mara Vale            # name words ("Mara", "Vale") tag shots whose prompt mentions them
    description: "..."         # optional: defaults to characters.mara ({mara} in prompts)
    refs: [cast/mara_ref1.png]  # 1-3 clear images of the face (series folder relative)
    aliases: [the courier]     # optional extra words that tag a shot
```
**Add a character:** generate or pick 1-3 clear, frontal-ish images of the face, put them in `series/<name>/cast/`,
add an entry like the one above (plus `characters.<key>` if prompts use `{key}`), then check the tagging with
`python -m vf.cast plan <episode.yaml>`. Per episode: `cast_lock: true|false` and `cast: {key: {refs: [...]}}`
override the series (new wardrobe, ageing, a guest). Per shot: `cast: [mara, rival]` (explicit), `cast: []`
(nobody), `gen: {cast_candidates: 2, cast_rerolls: 1, cast_klein: true, cast_refine: false, cast_seed: 7}`.

For each cast shot the keyframe stage draws Z-Image candidates, redraws each with FLUX.2 Klein using the
references' face crops, scores every face with SFace (2x upscale and rotated passes catch small and tilted
faces), keeps the best one above the threshold and re-rolls new seeds below it (bounded), keeping the best take
and flagging it. The report `out/cast_qc.json` (also printed) scores each cast shot's keyframe and four sampled
frames of its finished clip; `python -m vf.cast qc <episode.yaml>` writes it for any episode without generating.

## Styles
`styles/styles.yaml`: anime, neo_noir, comic, realistic, realistic_scenic, clay3d, isometric, cyberpunk, ink_wash,
papercraft, pixel (`vf styles` lists them).
Each sets prompt wrapping, negatives, grade, motion timing (stepped vs interpolated) and model defaults, plus an
"8 GB artifact risk" rating. Precedence: default < style < series < episode.

### Look
`look:` is the final grade, set by the style and overridden key by key by the series, then the episode
(`talk_look:` overrides it on `gen.talk` shots). Keys: `exposure`, `contrast`, `black`, `lift`, `saturation`,
`temp`, `hue_sat`, `shadows` / `highlights` (split-tone colours) with `split` (strength), `bloom` with
`bloom_threshold`, `halation`, `vignette`, `grain` with `grain_luma`, `tonemap` (`knee` default, `aces`) with `knee`.
Defaults: `vf/spec.py` `DEFAULT_LOOK`; the maths: `vf/gpu.py`.

## Camera and motion (vf/camera.py, vf/interp.py)
The AI model always films with a steady camera (moving it makes structures wobble); every shot then gets a real
camera move in the compositor: eased presets, organic handheld sway, motion blur from a 180-degree shutter and 2.5D
parallax from a depth map of the keyframe. Clips are RIFE-interpolated to exactly `fps / speed` frames per second,
so 24 fps AI footage plays smoothly at 60 fps, slow motion included (no 2:3 judder). ~1 ms/frame.

## Caching (why re-renders are fast)
`vf/memo.py`, three tiers, key = function code (+ every videoforge function it calls) + inputs (arrays and files by
content: `vf/fhash.py`, so a moved repo or a copied cache keeps every key). AI generators (i2v, t2i, TTS, prompt embeddings, clip QC, retime, identity) key on
an explicit `GEN_VERSION`/`version=` instead of their code: editing loaders or speed code never throws away
generated media; bump the version when the output would change.
- `mem`: per process (decoded sources, text bitmaps, GPU frames)
- `project`: `<episode>/.vfcache` (shot segments, audio mix)
- `global`: `videoforge/cache` (AI clips, upscales, TTS lines, key art: reused across every series)
Change a shot -> only its segment re-renders. Change renderer code -> all segments re-render (still ~32 s/format).

## Quality gates (vf/qc.py)
Every frame: black / blown-out frames, flicker spikes not at cuts/flashes (stored with each cached segment, so
cache hits still report them). Layout: each text's rendered box inside the safe area (checked before rendering).
Sources: straight-edged matte slabs in cut-outs. Layout errors stop the build unless `--force`; frame findings are
warnings, listed in `out/qc_<fmt>.json` (`vf check` is the gate that blocks a release).

## Models
Tuned for an 8 GB RTX 4060; measurements in [lab-notes/video_model.md](lab-notes/video_model.md) and
[lab-notes/model_optimization_plan.md](lab-notes/model_optimization_plan.md). Everything runs
locally; nothing calls a paid API. Licences were checked on 2026-12-07 from each model card or LICENSE file: read the
current one before commercial use, since they can change.

| Stage | Model | Notes | Licence |
|---|---|---|---|
| Video, K6 path (`profile: k6`, or any `engine:`; `vf new` writes it) | Kandinsky 6.0 Lite distill | 6 steps, BF16 block-offloaded; `hires: true` for face close-ups. A gen block with no `profile:` / `engine:` (and no `models: {video_profile}`) runs `fast` below, or `quality` with an end frame | MIT |
| Video, LTX (`gen: {engine: ltx}`) | LTX-2.5 distilled 22B INT8 via Wan2GP (`vf/gen/ltx_batch.py`) | 8 steps, 384x704 (`VF_LTX_SIZE`), ~50 s per clip; beat K6 on hands, walking and grabs in a blind A/B (5.4 vs 3.0) | LTX-2.x Community License: commercial use only under $10M yearly revenue |
| Video, fast | Wan2.2-TI2V-5B-Turbo (`profile: fast`) | ~50 s per 5 s clip at 832x480 | Apache-2.0 |
| Video, CPU (`gen: {engine: fastwan}`) | FastWan2.2-TI2V-5B-FullAttn (FastVideo, 3-step DMD), `vf/gen/fastwan_batch.py` | runs on the CPU in bf16: ~2.5 min per 2 s clip at 480x832 on 4 Xeon threads with AMX, tiny TAEHV decode (`VF_FASTWAN_VAE=bf16` full VAE, +6.5 min); `VF_FASTWAN_DEVICE`, `VF_FASTWAN_VAE` | Apache-2.0 |
| Video decode, fast / CPU | TAEHV `taew2_2` tiny Wan 2.2 decoder (Ollin Boer Bohan; weights lightx2v/Autoencoders), `vf/gen/taehv.py` | 5 s instead of 388 s for a 2 s clip on the CPU, a little softer | MIT |
| Video, quality | Wan2.2-I2V-A14B GGUF Q4 + lightx2v Lightning LoRAs (`profile: quality`, `engine: wan22`) | ~5-10 min per clip | Apache-2.0 (model and LoRAs) |
| Key frames | Z-Image-Turbo (W8A8 INT8) | best-of-N by face identity | Apache-2.0 |
| Key-frame edits, cast lock | FLUX.2 Klein 4B (W8A8 INT8) | redraws with reference faces; also used for prop edits | Apache-2.0 |
| Talking shots | InfiniteTalk via Wan2GP (INT8) | audio-driven acting, cut points chosen so no mouth moves without voice | Apache-2.0 |
| Lip-sync (older path) | MuseTalk, LatentSync | LatentSync at 8 steps / guidance 1.0 | MuseTalk MIT; LatentSync code Apache-2.0, weights OpenRAIL++ (use restrictions) |
| Voices | Chatterbox, Qwen3-TTS, Kokoro-82M | directed takes, best take kept | Chatterbox MIT; Qwen3-TTS, Kokoro Apache-2.0 |
| Voice checks | faster-whisper (Whisper weights), ECAPA, Step-Audio-2-mini | words, voice match, acting judge | faster-whisper MIT, Whisper weights Apache-2.0, Step-Audio-2-mini Apache-2.0 |
| Music | ACE-Step 1.5 turbo | `tools/make_music.py`, ranked with CLAP (`tools/clap_rank.py`) | MIT |
| Checks | Qwen3-VL-4B judge, YuNet + SFace, SyncNet, Depth-Anything-V2-Small | yes/no frame questions, identity, sync, parallax depth | Qwen3-VL, Depth-Anything-V2-Small Apache-2.0; SyncNet: vf loads the LatentSync repo's eval code (Apache-2.0) with `auxiliary/syncnet_v2.model` and `auxiliary/sfd_face.pth` from the ByteDance/LatentSync-1.6 Hugging Face repo, which is tagged OpenRAIL++; the same file names are the weights of joonson/syncnet_python, whose MIT licence covers its code and does not mention the weights |
| Finishing | RIFE (ncnn), Real-ESRGAN anime (ncnn), NVIDIA RTX VSR + frame generation | interpolation and upscaling | RIFE MIT, Real-ESRGAN BSD-3-Clause; NVIDIA RTX SDK (nvidia-vfx): free, not open source |

Tools: **Wan2GP** (runs LTX, Wan2.2 and InfiniteTalk) is under the WanGP Community License 2.0: free to use locally,
also at a company, and you may sell what you make with it, but not resell, embed or host Wan2GP itself as a paid
product or service. Depth-Anything-V2 Base/Large are non-commercial: videoforge uses only Small. Never use a model
whose licence you have not read for paid work.

### Video engines (`gen: {profile: k6, engine: NAME}`)
`vf/engines.py` lists every engine that can make the raw clip of a K6-path shot: `k6` (the default, no `engine:` key),
`wan`, `ltx`, `wan22`, `fastwan` (the CPU engine). An unknown name is a `vf lint` error and stops the build (it used
to fall back to K6). Clip QC, start trim, lip-sync and finishing are shared by all engines. Before an engine child
starts, `vf/k6.clips` stops the shared gen worker once (Z-Image, Klein or the judge would otherwise still hold VRAM or
RAM). A clip that fails leaves no file: the build keeps the shot's best earlier take, and stops with the shot names
only when a shot has no take at all.

### Adding an engine
1. Write a batch runner module (`python -m <module> jobs.json`) for the engine's venv. Input: a list of
   `{image, prompt, seed, frames, width, height, out, [last_image], **extra}`; `frames` is already converted to the
   engine's native rate. Print one JSON line per clip: `{"i", "ok": true, "out", "seconds"}` or
   `{"i", "ok": false, "error"}`; exit 0 even when single clips fail. Wait for a cool machine with
   `vf.thermal.wait_cool` before each clip; do not take `gpu_lock` (the parent holds it). `vf/gen/ltx_batch.py` is
   the example.
2. Add one `Engine(...)` entry to `ENGINES` in `vf/engines.py`: name, title, version string, `runner='batch'`, venv,
   module, native fps, default portrait size, whether `k6_size` overrides it, whether it pins `last_image`, and the
   fixed `extra` arguments.
   If the runner reads settings from environment variables, list them in `env=((name, VF_VAR, default), ...)`: they
   become part of the cache key.
3. Nothing else: the clip cache key is built from the engine's name, `version`, `extra`, fps and `env` settings
   (`k6._clip_key`). Bump `version` whenever the runner's output changes; never change an existing engine's
   version without meaning to regenerate its clips.
4. Run `python -m pytest -q tests` (`test_new_engine_gets_its_own_key` checks the key rules).

A runner line that is not a result JSON object is shown in the build log, not parsed. A runner that prints nothing on
stdout or stderr for `VF_ENGINE_IDLE` seconds (2700) is killed; `vf.thermal.wait_cool` prints a line every 5 min,
so thermal pauses never trip it. A clip that fails because of memory or a dead runner is not re-rolled with
another seed: the shot keeps its best earlier take, or the build stops naming it.
