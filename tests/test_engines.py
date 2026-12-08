"""Engine registry (vf/engines.py) and cache-key stability of the clip jobs. CPU only, no models."""
import glob, json, os, re, sys

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from vf import engines, k6, lint, stages  # noqa: E402

# Clip keys of these jobs (fake _fhash, K6 precision bf16): a change here regenerates every cached clip, so it must be
# deliberate (bump CLIP_KEY or an engine version instead of changing the formula silently).
BASE = dict(image='/x/kf1.png', prompt='rain on glass, steady camera', seed=3, frames=121, width=384, height=672)
KEY_TABLE = [
    (dict(BASE), 'ab3d901ce5ffe180e99a0103'),
    (dict(BASE, steps=8), 'fbb438f7a3c2e047ea62321e'),
    (dict(BASE, engine='wan', width=480, height=832), '5670d8953d57762dbe8c79b4'),
    (dict(BASE, engine='ltx', width=384, height=704, frames=97), '516771a2bd1a35b34d3f5c12'),
    (dict(BASE, engine='wan22', width=480, height=832, frames=81), 'fdc0be2a9b90af3b5655ebab'),
    (dict(BASE, engine='wan22', width=480, height=832, frames=81, last_image='/x/kf2.png'), '32351b0244dc18a0c3bf9a6d'),
]
# The runner payloads (jobs.json minus `out`) of the same jobs.
WGP = {'activated_loras': ['wan22_i2v_lightning_seko_v1_high.safetensors',
                           'wan22_i2v_lightning_seko_v1_low.safetensors'],
       'flow_shift': 5, 'guidance2_scale': 1, 'guidance_phases': 2, 'guidance_scale': 1, 'loras_multipliers': '1;0 0;1',
       'num_inference_steps': 4, 'sample_solver': 'euler', 'switch_threshold': 900}
_P = dict(image='/x/kf1.png', prompt='rain on glass, steady camera', seed=3)
PAYLOADS = [
    ('vf.gen.oneshot vf.gen.video', [dict(_P, frames=121, height=832, width=480, profile='fast')]),
    ('vf.gen.ltx_batch', [dict(_P, frames=97, height=704, width=384)]),
    ('vf.gen.ltx_batch', [dict(_P, fps=16, frames=54, height=832, width=480, model='i2v_2_2', round=4, wgp=WGP),
                          dict(_P, fps=16, frames=54, height=832, width=480, model='i2v_2_2', round=4, wgp=WGP,
                               last_image='/x/kf2.png')]),
    ('vf.gen.k6_batch', [dict(_P, frames=121, height=672, width=384, id='ab3d901ce5ffe180e99a0103', profile='k6'),
                         dict(_P, frames=121, height=672, width=384, id='fbb438f7a3c2e047ea62321e', profile='k6',
                              steps=8)]),
]


@pytest.fixture
def eng_fakes(monkeypatch, tmp_path):
    import contextlib
    from vf import gpulock
    from vf.gen import bridge
    monkeypatch.delenv('VF_K6_PREC', raising=False)
    monkeypatch.setattr(k6, 'K6_PREC', 'bf16')
    monkeypatch.setattr(k6, 'ROOT', str(tmp_path))
    monkeypatch.setattr(k6, '_fhash', lambda p: f'H({os.path.basename(p)})')
    monkeypatch.setattr(gpulock, 'gpu_lock', lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(bridge, 'stop_gen', lambda: None)
    monkeypatch.setattr(bridge, 'park_gen', lambda: None)
    return tmp_path


def test_clip_keys_unchanged(eng_fakes):
    for job, key in KEY_TABLE:
        assert k6._clip_key(dict(job, profile='k6'), 'bf16') == key, job


def test_clip_out_uses_the_k6_precision(eng_fakes, monkeypatch):
    d = os.path.join(str(eng_fakes), 'k6')
    j = dict(BASE, profile='k6')
    assert k6._clip_out(j, d) == os.path.join(d, KEY_TABLE[0][1] + '.mp4')
    monkeypatch.setattr(k6, 'K6_PREC', 'int8')
    assert k6._clip_out(j, d) == os.path.join(d, k6._clip_key(j, 'int8') + '.mp4') != \
        os.path.join(d, KEY_TABLE[0][1] + '.mp4')


def test_runner_payloads_unchanged(eng_fakes, monkeypatch):
    from vf import proc
    cap = []

    class FakePopen:
        def __init__(self, args, **kw):
            cap.append((' '.join(args[2:-1]), json.load(open(args[-1]))))   # module (+ its argument), jobs
            self.stdout = iter([])
            self.stderr = iter([])
            self.returncode = 0

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(k6.subprocess, 'Popen', FakePopen)
    monkeypatch.setattr(proc, 'run', lambda args, **kw: cap.append((args[2], json.load(open(args[3])))))
    res = k6.clips([dict(j, profile='k6') for j, _ in KEY_TABLE], log=lambda *a: None)
    for _, js in cap:
        for j in js:
            j.pop('out')   # the k6 job id is the clip key
    assert cap == PAYLOADS
    assert [f for _, f in res] == [24, 24, 24, 24, 16, 16]
    assert all(p is None for p, _ in res)  # nothing was written: failures, not crashes


def _spec(shots, **kw):
    return dict(dict(style=None, series={'characters': {'mara': 'a tall woman in a grey coat'}}, gen={}, shots=shots),
                **kw)


def _shot(sid, dur, **g):
    return dict(id=sid, dur=dur, start=0, gen=dict(_image='/x/kf1.png', **g))


# _video_jobs output before the refactor (prompt left out: it comes from styles.yaml, checked via _wrap)
JOB_SHOTS = [
    (_shot('s1', 3.0, motion='{mara} breathes, rain falls', profile='k6', seed=2),
     dict(seed=2, frames=81, size=(384, 672), profile='k6')),
    (_shot('s2', 2.0, motion='steam rises', profile='k6', engine='ltx'),
     dict(seed=1, frames=57, size=(384, 704), profile='k6', engine='ltx')),
    (_shot('s3', 4.0, motion='still', profile='k6', engine='wan22', last_image='same', speed=0.8),
     dict(seed=1, frames=89, size=(480, 832), profile='k6', engine='wan22', last_image='/x/kf1.png')),
    (_shot('s4', 2.5, motion='waves', profile='k6', engine='wan', k6_size=[576, 1024]),
     dict(seed=1, frames=69, size=(480, 832), profile='k6', engine='wan')),
    (_shot('s5', 2.5, motion='waves', profile='k6', hires=True, steps=7),
     dict(seed=1, frames=69, size=(480, 864), profile='k6', steps=7)),
    (_shot('s6', 2.5, motion='waves', profile='fast', size=[1024, 576]),
     dict(seed=1, frames=69, size=(576, 1024), profile='fast')),
    (_shot('s7', 2.5, motion='waves', profile='k6', engine='k6', k6_size=[576, 1024]),
     dict(seed=1, frames=69, size=(576, 1024), profile='k6')),
]


@pytest.mark.parametrize('formats', [['short'], ['yt']])
def test_video_jobs_unchanged(formats):
    spec = _spec([s for s, _ in JOB_SHOTS])
    jobs = stages._video_jobs(spec, spec['shots'], formats)
    for (s, want), j in zip(JOB_SHOTS, jobs):
        w, h = want['size']
        exp = dict(image='/x/kf1.png', seed=want['seed'], frames=want['frames'],
                   width=w if formats == ['short'] else h, height=h if formats == ['short'] else w,
                   profile=want['profile'],
                   prompt=stages._wrap(spec, s['gen']['motion'], kind='motion'),
                   **{k: want[k] for k in ('engine', 'steps', 'last_image') if k in want})
        if want['profile'] == 'fast':
            exp['width'], exp['height'] = (w, h) if formats == ['short'] else (h, w)
        assert j == exp, s['id']


def test_unknown_engine_runtime_error():
    spec = _spec([_shot('bad1', 2.0, motion='waves', profile='k6', engine='ltx2')])
    with pytest.raises(ValueError, match=r"shot bad1: unknown video engine 'ltx2'"):
        stages._video_jobs(spec, spec['shots'], ['short'])
    with pytest.raises(ValueError, match='unknown video engine'):
        engines.get('kandinsky')
    with pytest.raises(ValueError):
        k6.clips([dict(BASE, engine='nope', profile='k6')], log=lambda *a: None)


def test_unknown_engine_lint_error():
    spec = _spec([_shot('bad1', 2.0, motion='waves', profile='k6', engine='ltx2'),
                  _shot('ok1', 2.0, motion='waves', profile='k6', engine='wan22', keyframe='a harbour'),
                  _shot('fast1', 2.0, motion='waves', profile='fast', engine='ltx'),
                  _shot('implied', 2.0, motion='waves', engine='ltx', keyframe='a harbour')], duration=10, dialogue=[])
    items = lint.lint(spec)
    assert any(l == 'error' and w == 'bad1' and 'ltx2' in m for l, w, m in items)
    assert not any(w == 'ok1' for _, w, _ in items)
    assert any(l == 'warn' and w == 'fast1' and 'profile: k6' in m for l, w, m in items)
    assert not any(w == 'implied' for _, w, _ in items)   # an engine implies profile k6
    # episode-level gen defaults count too
    spec2 = _spec([_shot('a', 2.0, motion='waves', profile='k6')], duration=10, dialogue=[], gen={'engine': 'wan23'})
    assert any(l == 'error' and w == 'a' for l, w, _ in lint.lint(spec2))


def test_registry_facts():
    assert engines.get(None) is engines.ENGINES['k6'] and engines.get('') is engines.ENGINES['k6']
    assert engines.get('wan22').fps == 16 and engines.get('wan22').last_image
    assert not engines.get('ltx').last_image
    assert engines.get('k6').version == k6.K6_VERSION
    assert engines.get('wan').version == k6.WAN_VERSION
    assert engines.get('ltx').version == k6.LTX_VERSION
    assert engines.get('wan22').version == k6.WAN22_VERSION
    assert engines.get('ltx').python == k6.TALK_PY and engines.get('wan').python == k6.GEN_PY
    for e in engines.ENGINES.values():
        assert e.runner in ('k6', 'batch')
        assert e.size is None or (len(e.size) == 2 and all(int(x) > 0 for x in e.size))


def _gen_engines(node, in_gen=False):
    """`engine` values under a `gen:` block of a YAML tree (not lipsync/talk/voice engines)."""
    out = set()
    if isinstance(node, dict):
        for k, v in node.items():
            if k == 'engine' and in_gen and isinstance(v, str):
                out.add(v)
            elif k in ('lipsync', 'talk', 'voices', 'direct'):
                continue
            else:
                out |= _gen_engines(v, in_gen or k == 'gen')
    elif isinstance(node, list):
        for v in node:
            out |= _gen_engines(v, in_gen)
    return out


def test_every_engine_in_use_is_registered():
    used = set()
    for p in glob.glob(os.path.join(ROOT, 'styles', '*.yaml')) + glob.glob(os.path.join(ROOT, 'series', '**', '*.yaml'),
                                                                          recursive=True):
        try:
            used |= _gen_engines(yaml.safe_load(open(p, encoding='utf-8')))
        except yaml.YAMLError:
            pass
    for p in glob.glob(os.path.join(ROOT, 'vf', '**', '*.py'), recursive=True):
        src = open(p, encoding='utf-8').read()
        if os.path.basename(p) in ('voicedir.py', 'framecheck.py'):  # other `engine` meanings (voices, frame checks)
            continue
        used |= set(re.findall(r"get\('engine'\) == '(\w+)'", src))
    for p in [os.path.join(ROOT, 'CLAUDE.md'), os.path.join(ROOT, 'README.md')] + glob.glob(os.path.join(ROOT, 'docs', '*.md')):
        used |= set(re.findall(r'gen: \{engine: (\w+)', open(p, encoding='utf-8').read()))
    used.discard('NAME')
    assert used, 'scan found nothing: the patterns are stale'
    assert used <= set(engines.ENGINES), used - set(engines.ENGINES)
    assert {'ltx', 'wan22'} <= used


def test_new_engine_gets_its_own_key(eng_fakes, monkeypatch):
    """An engine added only to vf/engines.py (no k6.py change) never shares K6's cache keys."""
    new = engines.Engine('foo', 'Foo', 'foo|v1', 'batch', 'gen', 'vf.gen.foo', 24, size=(384, 672))
    monkeypatch.setitem(engines.ENGINES, 'foo', new)
    j = dict(BASE, profile='k6')
    jf = dict(j, engine='foo')
    assert k6._clip_key(jf) != k6._clip_key(j, 'bf16')
    d = os.path.join(str(eng_fakes), 'k6')
    k1 = k6._clip_key(jf)
    assert k6._clip_out(jf, d) == os.path.join(d, k1 + '.mp4')
    bumped = engines.Engine('foo', 'Foo', 'foo|v2', 'batch', 'gen', 'vf.gen.foo', 24, size=(384, 672))
    monkeypatch.setitem(engines.ENGINES, 'foo', bumped)
    assert k6._clip_key(jf) != k1   # a version bump is a new key


def test_engine_env_settings_in_key(eng_fakes, monkeypatch):
    jl = dict(BASE, profile='k6', engine='ltx')
    a = k6._clip_key(jl)
    monkeypatch.setenv('VF_LTX_STEPS', '12')
    assert k6._clip_key(jl) != a
    monkeypatch.setenv('VF_LTX_STEPS', '8')
    assert k6._clip_key(jl) == a
