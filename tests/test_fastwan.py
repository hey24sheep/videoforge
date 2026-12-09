"""The CPU clip engine `fastwan` (vf/gen/fastwan_batch.py): registry entry, cache key, runner helpers."""
import inspect, json, os, shutil, subprocess

import numpy as np
import pytest

from vf import engines, k6
from vf.gen import fastwan_batch as fw

BASE = dict(image='a.png', prompt='candles flicker', seed=1, frames=49, width=480, height=832)


def test_registered_and_runs_in_gen_venv():
    e = engines.get('fastwan')
    assert e.runner == 'batch' and e.module == 'vf.gen.fastwan_batch' and e.venv == 'gen' and e.fps == 24
    assert e.portrait_size({}) == (480, 832)
    assert e.portrait_size({'k6_size': [384, 672]}) == (384, 672)


def test_device_and_vae_settings_are_in_the_key(monkeypatch):
    monkeypatch.setattr(k6, '_fhash', lambda p: f'H({os.path.basename(p)})')
    j = dict(BASE, profile='k6', engine='fastwan')
    for v in ('VF_FASTWAN_DEVICE', 'VF_FASTWAN_VAE'):
        monkeypatch.delenv(v, raising=False)
    a = k6._clip_key(j)
    assert a != k6._clip_key(dict(j, engine='wan'))
    monkeypatch.setenv('VF_FASTWAN_DEVICE', 'cuda')
    assert k6._clip_key(j) != a
    monkeypatch.setenv('VF_FASTWAN_DEVICE', 'cpu')
    assert k6._clip_key(j) == a
    monkeypatch.setenv('VF_FASTWAN_VAE', 'tiny')       # the default
    assert k6._clip_key(j) == a
    monkeypatch.setenv('VF_FASTWAN_VAE', 'bf16')
    assert k6._clip_key(j) != a


def test_frames_and_sizes_snap_to_the_model_grid():
    assert [fw.frames_4k1(n) for n in (1, 2, 5, 48, 49, 50)] == [1, 5, 5, 49, 49, 53]
    assert (fw.snap32(480), fw.snap32(500), fw.snap32(10)) == (480, 480, 32)


def test_keyframe_is_cover_cropped(tmp_path):
    from PIL import Image
    p = tmp_path / 'k.png'
    Image.new('RGB', (1080, 1920), (200, 10, 10)).save(p)
    im = fw._load_image(str(p), 480, 832)
    assert im.size == (480, 832) and im.getpixel((240, 416)) == (200, 10, 10)
    Image.new('RGB', (1920, 1080)).save(p)
    assert fw._load_image(str(p), 480, 832).size == (480, 832)


@pytest.mark.skipif(not shutil.which('ffmpeg'), reason='needs ffmpeg')
def test_write_mp4_frame_count(tmp_path):
    out = str(tmp_path / 'c.mp4')
    fw._write_mp4(np.zeros((9, 64, 32, 3), np.uint8), out)
    n = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0', '-show_entries',
                        'stream=nb_read_frames,width,height', '-of', 'json', out], capture_output=True, text=True)
    s = json.loads(n.stdout)['streams'][0]
    assert (int(s['nb_read_frames']), s['width'], s['height']) == (9, 32, 64)


def test_module_imports_without_torch():
    # the main interpreter imports engines; the runner itself loads torch only inside main()
    src = open(fw.__file__, encoding='utf-8').read().split('def main')[0]
    assert 'import torch' not in src and 'import diffusers' not in src


def test_engine_implies_the_k6_profile():
    from vf.stages import profile_of
    assert profile_of({}, {'engine': 'fastwan'}) == 'k6'
    assert profile_of({'models': {'video_profile': 'fast'}}, {'engine': 'ltx'}) == 'k6'
    assert profile_of({}, {'engine': 'ltx', 'profile': 'fast'}) == 'fast'   # an explicit profile wins
    assert profile_of({}, {}) == 'fast'
    assert profile_of({}, {'_last': 'b.png'}) == 'quality'
    assert profile_of({'models': {'video_profile': 'k6'}}, {}) == 'k6'


def test_lint_warns_only_for_an_explicit_other_profile():
    from vf import lint
    spec = {'gen': {}, 'models': {}, 'dialogue': []}
    rules = lambda g: lint._engine_rules(spec, {'id': 's1', 'gen': g}, g)
    assert not [w for w in rules({'engine': 'fastwan'}) if 'only acts' in w[2]]
    assert [w for w in rules({'engine': 'fastwan', 'profile': 'fast'}) if 'only acts' in w[2]]


def test_match_first_undoes_a_grade_jump():
    from vf.gen.fastwan_batch import match_first
    rng = np.random.default_rng(1)
    f0 = rng.integers(40, 200, (16, 16, 3)).astype(np.float32)
    hot = np.clip((f0 - 120) * 1.4 + 130, 0, 255)          # frames 1.. graded harder (contrast + brightness)
    fr = np.stack([f0] + [hot] * 5).round().astype(np.uint8)
    out = match_first(fr)
    assert (out[0] == fr[0]).all()                          # the keyframe is kept as is
    assert np.abs(out[1:].astype(int) - fr[0].astype(int)).mean() < 2
    flat = np.full((3, 4, 4, 3), 90, np.uint8)              # no spread to match: left alone, no blow-up
    assert (match_first(flat) == flat).all()


@pytest.mark.skipif(not shutil.which('ffmpeg'), reason='needs ffmpeg')
def test_finish_without_nvidia_gpu_holds_frames(tmp_path, monkeypatch):
    raw = str(tmp_path / 'raw.mp4')
    fw._write_mp4(np.full((25, 64, 32, 3), 90, np.uint8), raw)    # 25 frames at 24 fps
    monkeypatch.setattr(k6, '_nvidia', lambda: True)
    gpu_key = k6._fin_key(raw, 24, 60, True, None, 0.36, None)
    monkeypatch.setattr(k6, '_nvidia', lambda: False)
    assert k6._fin_key(raw, 24, 60, True, None, 0.36, None) != gpu_key   # a CPU finish never stands in for a GPU one
    monkeypatch.setattr(k6, '_gen', lambda *a, **k: pytest.fail(f'GPU step called: {a[0][0]}'))
    out = k6.finish(raw, 24, 60, expo=0.36, log=lambda *a: None)
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-count_frames', '-show_entries',
                        'stream=nb_read_frames,r_frame_rate,width', '-of', 'csv=p=0', out], capture_output=True, text=True)
    w, rate, n = r.stdout.strip().split(',')
    assert (w, rate) == ('32', '60/1') and abs(int(n) - 63) <= 2   # same time span at 60 fps, not upscaled


def test_cpu_finish_never_starts_the_runner(tmp_path, monkeypatch):
    raw = str(tmp_path / 'raw.mp4')
    fw._write_mp4(np.full((5, 64, 32, 3), 90, np.uint8), raw)
    monkeypatch.setattr(k6, '_nvidia', lambda: False)
    monkeypatch.setattr(k6._Finisher, '_start', lambda self: pytest.fail('runner started'))
    monkeypatch.setattr(k6, '_gen', lambda *a, **k: pytest.fail(f'GPU step called: {a[0][0]}'))
    assert os.path.exists(k6.finish(raw, 24, 60, expo=0.36, log=lambda *a: None))


def test_threads_follow_the_thermal_cap(monkeypatch):
    for v in ('VF_FASTWAN_THREADS', 'OMP_NUM_THREADS'):
        monkeypatch.delenv(v, raising=False)
    assert fw.threads() == (os.cpu_count() or 4)
    monkeypatch.setenv('OMP_NUM_THREADS', '2')        # jobwatch's core cap
    assert fw.threads() == 2
    monkeypatch.setenv('VF_FASTWAN_THREADS', '3')     # an explicit setting still wins
    assert fw.threads() == 3
    monkeypatch.setenv('VF_FASTWAN_THREADS', 'x')
    assert fw.threads() == 2


def test_prompt_encodings_are_cached(monkeypatch):
    from vf import memo
    memo._mem.clear()
    monkeypatch.delenv('VF_NO_CACHE', raising=False)
    calls = []

    def encode(ps):
        calls.append(list(ps))
        return [np.full((len(p), 4), i, np.float32) for i, p in enumerate(ps)]
    enc, n = fw.embeddings(['rain falls', 'a cat', 'rain falls'], encode)
    assert calls == [['rain falls', 'a cat']] and n == 2
    assert enc['a cat'].shape == (5, 4) and (enc['a cat'] == 1).all()
    memo._mem.clear()                                 # a new process: only the disk cache is left
    enc2, n2 = fw.embeddings(['a cat', 'rain falls'], lambda ps: pytest.fail('encoder loaded'))
    assert n2 == 0 and all((enc2[p] == enc[p]).all() for p in enc)
    fw.embeddings(['a cat', 'new prompt'], encode)
    assert calls[-1] == ['new prompt']                # only the missing one is encoded
    monkeypatch.setattr(fw, 'DEVICE', 'cuda')         # another device: its own encodings
    fw.embeddings(['a cat'], encode)
    assert calls[-1] == ['a cat']


def test_finish_with_lipsync_needs_nvidia(tmp_path, monkeypatch):
    raw = str(tmp_path / 'raw.mp4')
    open(raw, 'wb').write(b'raw')
    monkeypatch.setattr(k6, '_nvidia', lambda: False)
    monkeypatch.setattr(k6, '_finish_make', lambda *a, **k: pytest.fail('finished without a GPU'))
    for ls in (dict(engine='musetalk', wav=raw), dict(engine='musetalk', wav=raw, late=True)):
        with pytest.raises(RuntimeError, match='NVIDIA GPU'):
            k6.finish(raw, 24, 60, lipsync=ls, log=lambda *a: None)


def test_finish_key_covers_the_finishing_code(monkeypatch):
    import dis
    fns = k6._fin_fns()
    # k6 functions the finishing code calls that are not hashed: orchestration (_gen and _Finisher run hashed
    # files), the GPU test (its outcome is in the key) and _hold_fps (in the key's cpu part)
    harmless = {'_gen', '_Finisher', '_nvidia', '_hold_fps'}
    seen, todo = set(), list(fns)
    while todo:
        f = todo.pop()
        for ins in dis.get_instructions(f):
            n = ins.argval if ins.opname in ('LOAD_GLOBAL', 'LOAD_NAME') else None
            o = getattr(k6, n, None) if isinstance(n, str) else None
            if callable(o) and getattr(o, '__module__', '') == 'vf.k6' and n not in seen:
                seen.add(n)
                if inspect.isfunction(o):
                    todo.append(o)
    names = {f.__name__ for f in fns}
    assert seen - harmless <= names, f'not in the finish key: {sorted(seen - harmless - names)}'
    assert {'_lab_stats', '_finish_make'} <= names
    a = k6._fin_code()
    monkeypatch.setattr(k6, '_lab_stats', lambda img: (0, 1))
    assert k6._fin_code() != a


def _norm(calls, out):
    import re
    return [[re.sub(r'.*vf_fin_[^/\\]*', '<work>', str(a)).replace(out + '.part.mp4', '<out>') for a in c]
            for c in calls]


@pytest.mark.skipif(not shutil.which('ffmpeg'), reason='needs ffmpeg')
@pytest.mark.parametrize('late', [False, True])
def test_finisher_runs_the_old_chain_in_order(tmp_path, monkeypatch, late):
    raw = str(tmp_path / 'raw.mp4')
    fw._write_mp4(np.full((5, 64, 32, 3), 90, np.uint8), raw)
    wav = str(tmp_path / 'v.wav')
    open(wav, 'wb').write(b'w')
    steps, gens = [], []

    class F(k6._Finisher):
        def _run(self, args):
            steps.append(list(args))
            shutil.copy(args[1], args[2] if args[0] == 'vf.gen.rtx_vsr' else args[4])

    def gen(args, timeout=1800, **env):
        gens.append(list(args))
        shutil.copy(args[1], args[4])
    monkeypatch.setattr(k6, '_Finisher', F)
    monkeypatch.setattr(k6, '_gen', gen)
    monkeypatch.setattr(k6, '_nvidia', lambda: True)
    monkeypatch.setattr(k6, '_expo', lambda src, out, target_l: (shutil.copy(src, out), (0.3, 1.0))[1])
    ls = dict(engine='musetalk', wav=wav, late=True) if late else None
    out = k6.finish(raw, 24, 60, lipsync=ls, expo=0.36, log=lambda *a: None)
    up = '<work>/up.mp4' if late else '<out>'
    old = [['vf.gen.rtx_vsr', raw, '<work>/deblur.mp4', '32', '64', 'DENOISE_MEDIUM'],   # the chain before this change
           ['vf.gen.framegen', '<work>/expo.mp4', '24', '60', '<work>/fg.mp4', 'HIGH'],
           ['vf.gen.rtx_vsr', '<work>/fg.mp4', up, str(32 * k6.UP), str(64 * k6.UP), k6.UPQ]]
    assert _norm(steps, out) == old                   # one runner: the same steps, arguments and order
    assert _norm(gens, out) == ([['vf.gen.lipsync', '<work>/up.mp4', wav, '0', '<out>', '1.0']] if late else [])
    assert os.path.exists(out)


def _runner(tmp_path, monkeypatch, body):
    """Point _Finisher at a fake runner module (finish_run.serve with a fake step) in tmp_path."""
    import contextlib, sys
    from vf import gpulock
    (tmp_path / 'fakefin.py').write_text(
        'import os, shutil, sys\nfrom vf.gen import finish_run\n' + body +
        '\nfinish_run.step = step\nfinish_run.serve(sys.stdin, sys.stdout)\n')
    monkeypatch.setattr(k6, 'GEN_PY', sys.executable)
    monkeypatch.setattr(k6._Finisher, 'MODULE', 'fakefin')
    monkeypatch.setenv('PYTHONPATH', os.pathsep.join([str(tmp_path), k6.ROOT]))
    monkeypatch.delenv('VF_FINISH_ONE', raising=False)
    monkeypatch.setattr(gpulock, 'gpu_lock', lambda *a, **k: contextlib.nullcontext())


def test_finisher_one_process_for_every_step(tmp_path, monkeypatch):
    _runner(tmp_path, monkeypatch, 'def step(a):\n    open(a[2], "w").write(str(os.getpid()))\n    return "ok"\n')
    monkeypatch.setattr(k6, '_gen', lambda *a, **k: pytest.fail('fell back'))
    with k6._Finisher(lambda *a: pytest.fail('logged')) as step:
        for n in range(3):
            step(['vf.gen.rtx_vsr', 'src', str(tmp_path / f'{n}.txt'), '1', '2', 'HIGH'])
    pids = {open(tmp_path / f'{n}.txt').read() for n in range(3)}
    assert len(pids) == 1 and pids != {str(os.getpid())}


@pytest.mark.parametrize('body', ['def step(a):\n    raise RuntimeError("no nvvfx")\n',
                                  'def step(a):\n    os._exit(3)\n',
                                  'sys.exit(1)\ndef step(a):\n    pass\n'])
def test_finisher_falls_back_to_separate_processes(tmp_path, monkeypatch, body):
    _runner(tmp_path, monkeypatch, body)
    gens, logs = [], []
    monkeypatch.setattr(k6, '_gen', lambda args, timeout=1800, **e: gens.append(args))
    a, b = ['vf.gen.rtx_vsr', 's', 'o', '1', '2', 'HIGH'], ['vf.gen.framegen', 's', '24', '60', 'o', 'HIGH']
    with k6._Finisher(logs.append) as step:
        step(a)
        step(b)
    assert gens == [a, b]                              # the failed step again, then the rest
    assert len(logs) == 1 and 'separate processes' in logs[0]


def test_finisher_switch_off(monkeypatch):
    monkeypatch.setenv('VF_FINISH_ONE', '0')
    gens = []
    monkeypatch.setattr(k6, '_gen', lambda args, timeout=1800, **e: gens.append(args))
    monkeypatch.setattr(k6._Finisher, '_start', lambda self: pytest.fail('runner started'))
    with k6._Finisher(lambda *a: pytest.fail('logged')) as step:
        step(['vf.gen.framegen', 's', '24', '60', 'o', 'HIGH'])
    assert gens == [['vf.gen.framegen', 's', '24', '60', 'o', 'HIGH']]


def test_finish_run_calls_the_step_functions_like_their_main(monkeypatch):
    import sys, types
    from vf.gen import finish_run
    got = []
    monkeypatch.setitem(sys.modules, 'vf.gen.rtx_vsr',
                        types.SimpleNamespace(upscale=lambda *a: (got.append(a), (3, 1.0))[1]))
    monkeypatch.setitem(sys.modules, 'vf.gen.framegen',
                        types.SimpleNamespace(retime=lambda *a: (got.append(a), (3, 7, 1.0))[1]))
    finish_run.step(['vf.gen.rtx_vsr', 's.mp4', 'o.mp4', '960', '1728', 'HIGH'])
    finish_run.step(['vf.gen.framegen', 's.mp4', '24.0', '59.94', 'o.mp4', 'HIGH'])
    assert got == [('s.mp4', 'o.mp4', 960, 1728, 'HIGH'), ('s.mp4', 24.0, 59.94, 'o.mp4', 'HIGH')]
    with pytest.raises(ValueError):
        finish_run.step(['vf.gen.lipsync', 'x'])


def test_text_to_video_shot_needs_no_keyframe(tmp_path):
    """fastwan is text-to-video too: a shot with only a motion prompt makes a job with an empty image and a key;
    an engine without t2v still asks for an image."""
    import cv2
    from vf import stages
    spec = dict(shots=[], series={}, style=None, root=str(tmp_path), look={})
    shot = dict(id='a', dur=2.0, gen=dict(engine='fastwan', motion='lanterns sway over a miniature street'))
    j = stages._video_jobs(spec, [shot], ['yt'])[0]
    assert j['image'] == '' and j['engine'] == 'fastwan' and (j['width'], j['height']) == (832, 480)
    assert k6._clip_key(j) != k6._clip_key(dict(j, prompt='other'))
    with pytest.raises(ValueError, match='image'):
        stages._video_jobs(spec, [dict(id='b', dur=2.0, gen=dict(engine='ltx', motion='x'))], ['yt'])
    clip = str(tmp_path / 'c.mp4')
    w = cv2.VideoWriter(clip, cv2.VideoWriter_fourcc(*'mp4v'), 24, (64, 32))
    for v in (200, 10):
        w.write(np.full((32, 64, 3), v, np.uint8))
    w.release()
    kf = stages._first_frame(clip)
    assert kf == clip + '.kf.png' and abs(int(cv2.imread(kf).mean()) - 200) < 8


def test_engine_runners_read_models_from_the_ai_root(monkeypatch, tmp_path):
    """A clip runner gets HF_HOME = VF_HF_HOME (or <AI root>/models/hf), like the bridge: else it downloads ~23 GB of
    models again into ~/.cache."""
    import sys
    monkeypatch.setenv('VF_HF_HOME', str(tmp_path / 'hf'))
    monkeypatch.setenv('HF_HOME', '/elsewhere')
    seen = []
    rc = k6._run_watched([sys.executable, '-c', 'import os; print(os.environ["HF_HOME"])'], 't', lambda *a: None,
                         seen.append)
    assert rc is None and seen and seen[0].strip() == str(tmp_path / 'hf')


def test_lint_reads_a_text_to_video_prompt_as_the_scene(tmp_path):
    """No keyframe and no image: the motion prompt is the whole scene, so steam from the noodle stall it names is not
    'from nowhere'; a keyframe that shows no source still is."""
    import yaml
    from vf import spec as S
    from vf.lint import lint
    ep = tmp_path / 's' / 'e'
    ep.mkdir(parents=True)
    (tmp_path / 's' / 'series.yaml').write_text('name: s\n')
    mot = 'steam rises from a noodle stall kettle, lanterns sway'
    def errs(g):
        (ep / 'episode.yaml').write_text(yaml.safe_dump(dict(title='t', shots=[dict(id='a', dur=2.0, gen=g)])))
        return [m for lvl, w, m in lint(S.load(str(ep / "episode.yaml"))) if lvl == 'error' and 'nowhere' in m]
    assert not errs(dict(engine='fastwan', motion=mot))
    assert errs(dict(engine='fastwan', keyframe='a dark street at night', motion='steam rises, lanterns sway'))


def test_text_to_video_prompt_uses_the_style_look_and_names_no_person_or_rig(tmp_path):
    """A t2v shot has no keyframe: its prompt carries the style's look (t2v_prefix / prompt_prefix) and a neutral
    motion phrase. The image-to-video suffix (tripod, wardrobe, anatomy, lips) drew a tripod and a person into empty
    scenes; an image-to-video prompt keeps it."""
    from vf import stages
    from vf.styles import wrap_prompt
    st = dict(prompt_prefix='papercraft diorama, rigid paper figures, ', t2v_prefix='papercraft diorama, ',
              motion_prefix='cinematic live-action footage, ', motion_suffix=', steady on a tripod, consistent wardrobe')
    t = wrap_prompt(st, 'a paper fox sits under the moon', kind='t2v')
    assert t.startswith('papercraft diorama, a paper fox') and not any(w in t for w in ('tripod', 'wardrobe', 'figures'))
    assert 'tripod' in wrap_prompt(st, 'x', kind='motion')
    assert 'identity' in wrap_prompt(st, '{mara} waits', {'mara': 'a tall woman'}, kind='t2v')
    from vf.styles import get as style_get
    spec = dict(shots=[], series={}, style=style_get('papercraft'), root=str(tmp_path), look={})
    j = stages._video_jobs(spec, [dict(id='a', dur=2.0, gen=dict(engine='fastwan', motion='a paper fox'))], ['yt'])[0]
    assert 'tripod' not in j['prompt'] and 'figures' not in j['prompt'] and 'papercraft' in j['prompt']
