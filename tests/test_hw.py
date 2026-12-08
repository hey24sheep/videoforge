"""Hardware tiers (vf/hw.py), `vf plan` (vf/plan.py), the tier in `vf doctor` and `vf setup`. Probes are mocked:
CPU only, no models, no network, no downloads."""
import json, os, sys

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from vf import config, hw, k6, plan, setup, ui  # noqa: E402
from vf import spec as S  # noqa: E402

CPU = dict(vram_gb=0.0, ram_gb=15.7, cores=4, amx=True, nvidia=False)
GPU8 = dict(vram_gb=8.0, ram_gb=31.3, cores=16, amx=False, nvidia=True)
GPU8_LOWRAM = dict(GPU8, ram_gb=15.7)
GPU12 = dict(vram_gb=11.99, ram_gb=31.3, cores=16, amx=False, nvidia=True)
GPU16 = dict(vram_gb=15.99, ram_gb=62.7, cores=24, amx=False, nvidia=True)
GPU24 = dict(vram_gb=23.99, ram_gb=62.7, cores=32, amx=False, nvidia=True)


@pytest.fixture(autouse=True)
def _no_tier_env(monkeypatch):
    monkeypatch.delenv('VF_TIER', raising=False)


@pytest.mark.parametrize('p,name', [(CPU, 'cpu'), (GPU8, 'gpu8'), (GPU8_LOWRAM, 'gpu8'), (GPU12, 'gpu12'),
                                    (dict(GPU12, ram_gb=15.7), 'gpu8'), (GPU16, 'gpu16'), (GPU24, 'gpu24'),
                                    (dict(GPU24, ram_gb=31.3), 'gpu16'), (dict(GPU8, vram_gb=6.0), 'gpu8')])
def test_detect(p, name):
    assert hw.tier(p=p).name == name


def test_gpu8_is_todays_defaults():
    t = hw.tier(p=GPU8)
    assert (t.engine, t.hires, t.judge, t.budget_s, t.proc_vram_gb) == ('k6', 'closeups', 'Qwen3-VL-4B', 900, 7.2)
    assert t.models == ('base', 'fast') and not t.wan22_static and t.slow == ()
    assert set(t.engines) >= {'k6', 'ltx', 'wan', 'wan22', 'fastwan'}
    assert hw.tier(p=GPU8_LOWRAM).slow == ('wan22', 'quality')   # A14B measured with 32 GB RAM


def test_cpu_tier():
    t = hw.tier(p=CPU)
    assert (t.engine, t.engines, t.judge, t.budget_s, t.proc_vram_gb, t.hires) == \
        ('fastwan', ('fastwan',), '', 600, 0.0, 'never')
    assert any('talking shots' in x for x in hw.lines(t))


def test_bigger_tiers_only_raise():
    ts = [hw.tier(p=p) for p in (GPU8, GPU12, GPU16, GPU24)]
    assert [t.name for t in ts] == ['gpu8', 'gpu12', 'gpu16', 'gpu24']
    for a, b in zip(ts, ts[1:]):
        assert b.budget_s > a.budget_s and b.proc_vram_gb > a.proc_vram_gb
        assert set(a.models) <= set(b.models) and set(a.engines) <= set(b.engines)
    assert ts[-1].proc_vram_gb < 24 and ts[0].proc_vram_gb < 8   # every cap stays under its card
    assert all(t.judge == hw.JUDGE for t in ts)                  # no larger judge in the code: none is named


def test_override_precedence(monkeypatch, tmp_path):
    ep = tmp_path / 'episode.yaml'
    ep.write_text('title: x\n')
    spec = dict(path=str(ep), series={'tier': 'gpu12'})
    monkeypatch.setenv('VF_TIER', 'gpu8')
    t = hw.tier(spec, p=GPU24)
    assert (t.name, t.source, t.detected) == ('gpu12', 'series', 'gpu24')   # series beats VF_TIER
    ep.write_text('title: x\ntier: gpu16\n')
    assert (hw.tier(spec, p=GPU24).name, hw.tier(spec, p=GPU24).source) == ('gpu16', 'episode')
    ep.write_text('title: x\ntier: auto\n')                    # auto: ask the next level
    assert hw.tier(spec, p=GPU24).source == 'series'
    assert (hw.tier(None, p=GPU24).name, hw.tier(None, p=GPU24).source) == ('gpu8', 'VF_TIER')
    monkeypatch.setenv('VF_TIER', 'gpu24')                    # never above the probe
    t = hw.tier(None, p=GPU8)
    assert t.name == 'gpu8' and 'above this machine' in t.note
    assert hw.tier(None, p=CPU).name == 'cpu'
    monkeypatch.setenv('VF_TIER', 'cpu')                      # lowering works, also on a GPU machine
    assert hw.tier(None, p=GPU24).engines == ('fastwan',)
    monkeypatch.setenv('VF_TIER', 'auto')
    assert hw.tier(None, p=GPU12).source == 'probe'
    monkeypatch.setenv('VF_TIER', 'gpu9')
    with pytest.raises(ValueError):
        hw.tier(None, p=GPU12)


def test_vf_tier_is_a_validated_setting():
    assert 'VF_TIER' in config.NAMES
    assert config.validate('VF_TIER', 'gpu12') is None and config.validate('VF_TIER', 'auto') is None
    assert config.validate('VF_TIER', 'gpu9') is not None
    assert config.KINDS['VF_TIER'][1:] == hw.CHOICES


def test_unlocks():
    assert any('K6' in x for x in hw.unlocks(hw.tier(p=CPU)))
    up = hw.unlocks(hw.tier(p=GPU8))
    assert any('lora' in x for x in up) and any('1350' in x for x in up)
    assert hw.unlocks(hw.tier(p=GPU24)) == [] and hw.next_up(hw.tier(p=GPU24)) is None


# ------------------------------------------------------------------ doctor
def _doctor(monkeypatch, capsys, p, as_json=False):
    from vf import runner
    monkeypatch.setattr(runner, 'doctor_rows', lambda gpu_probe=True: (
        [dict(tier='core', status='ok', what='python', detail='', fix='')],
        dict(render=True, gpu_render=True, ai=True, jobs=True, encoder='cpu', jobs_running=0)))
    monkeypatch.setattr(hw, 'probe', lambda *a, **k: p)
    out = []
    rc = runner.doctor(log=out.append, as_json=as_json)
    return rc, (capsys.readouterr().out if as_json else '\n'.join(out))


def test_doctor_reports_tier_and_next(monkeypatch, capsys):
    rc, out = _doctor(monkeypatch, capsys, GPU12)
    assert rc == 0
    assert 'hardware tier gpu12' in out and 'heal/retry budget: 1350 s' in out
    assert 'next tier gpu16 (16+ GB VRAM and 32+ GB RAM) adds:' in out and 'hires on every K6 shot' in out
    rc, out = _doctor(monkeypatch, capsys, CPU)
    assert 'hardware tier cpu' in out and 'next tier gpu8' in out
    rc, out = _doctor(monkeypatch, capsys, GPU24, as_json=True)
    t = json.loads(out)['tier']
    assert (t['name'], t['next'], t['budget_s']) == ('gpu24', None, 2700)


def test_doctor_survives_a_failed_probe(monkeypatch, capsys):
    from vf import runner
    monkeypatch.setattr(hw, 'tier', lambda *a, **k: (_ for _ in ()).throw(OSError('no probe')))
    monkeypatch.setattr(runner, 'doctor_rows', lambda gpu_probe=True: (
        [], dict(render=True, gpu_render=True, ai=True, jobs=True, encoder='cpu', jobs_running=0)))
    out = []
    assert runner.doctor(log=out.append) == 0
    assert any('not probed' in x for x in out)


# ------------------------------------------------------------------ setup
def test_setup_download_list_per_tier():
    assert hw.downloads(hw.tier(p=CPU)) == ['base', 'fast']
    assert hw.downloads(hw.tier(p=CPU), bigger=True) == ['base', 'fast']   # GPU models are no use on the CPU
    assert hw.downloads(hw.tier(p=GPU8)) == ['base', 'fast']
    assert hw.downloads(hw.tier(p=GPU8), bigger=True) == ['base', 'fast', 'lora', 'gguf']
    assert hw.downloads(hw.tier(p=GPU12)) == ['base', 'fast', 'lora', 'gguf']
    assert hw.downloads(hw.tier(p=GPU24), bigger=True) == ['base', 'fast', 'lora', 'gguf']
    assert all(m in hw.FETCH for p in (CPU, GPU8, GPU24) for m in hw.downloads(hw.tier(p=p), True))
    import vf.gen  # every set is one fetch_models understands (read as text: it imports huggingface_hub)
    src = open(os.path.join(os.path.dirname(vf.gen.__file__), 'fetch_models.py'), encoding='utf-8').read()
    assert all(f"'{m}' in what" in src for m in hw.FETCH)


def test_setup_download_runs_fetch_models_only_on_request(monkeypatch, tmp_path):
    from vf import venvs
    calls = []
    py = tmp_path / 'python'
    py.write_text('')
    monkeypatch.setattr(venvs, 'python', lambda name, ai=None: str(py))
    monkeypatch.setattr(setup.subprocess, 'run', lambda args, **k: calls.append(args) or
                        type('R', (), {'returncode': 0})())
    monkeypatch.setattr(hw, 'probe', lambda *a, **k: GPU8)
    assert setup.main(['--download']) == 0
    assert calls[-1][1:] == ['-m', 'vf.gen.fetch_models', 'base', 'fast']
    assert setup.main(['--download', '--bigger']) == 0
    assert calls[-1][3:] == ['base', 'fast', 'lora', 'gguf']
    with pytest.raises(ui.UsageError):
        setup.main(['--bigger'])
    assert len(calls) == 2


def test_setup_suggests_the_tier_vram_cap(monkeypatch):
    monkeypatch.delenv('VF_PROC_VRAM_GB', raising=False)
    m = lambda v: dict(gpus=[dict(name='x', vendor='NVIDIA', vram_gb=v, driver='1')])
    s = setup.suggestions(m(23.99), None, hw.tier(p=GPU24))
    assert [(x['name'], x['value']) for x in s] == [('VF_PROC_VRAM_GB', '21.6')]
    assert setup.suggestions(m(8.0), None, hw.tier(p=GPU8)) == []          # gpu8: today's 7.2 stays
    assert setup.suggestions(m(8.0), None) == []
    assert setup.suggestions(m(6.0), None, hw.tier(p=dict(GPU8, vram_gb=6.0)))[0]['value'] == '5.2'
    monkeypatch.setenv('VF_PROC_VRAM_GB', '9')                              # a value the user set stays
    assert setup.suggestions(m(23.99), None, hw.tier(p=GPU24)) == []


# ------------------------------------------------------------------ cache keys
def test_tier_never_changes_clip_or_finish_keys(monkeypatch):
    sys.path.insert(0, os.path.join(ROOT, 'tests'))
    from test_engines import KEY_TABLE
    monkeypatch.setattr(k6, '_fhash', lambda p: f'H({os.path.basename(p)})')
    monkeypatch.delenv('VF_K6_PREC', raising=False)
    fin = lambda: k6._fin_key('/x/raw.mp4', 24, 60.0, True, None, 0.36, None)
    monkeypatch.setattr(k6, '_nvidia', lambda: True)
    before = [k6._clip_key(dict(j, profile='k6'), 'bf16') for j, _ in KEY_TABLE], fin()
    for v, p in (('gpu24', GPU24), ('gpu12', GPU12), ('cpu', GPU8), ('auto', GPU8)):
        monkeypatch.setenv('VF_TIER', v)
        hw.tier(p=p)
        assert ([k6._clip_key(dict(j, profile='k6'), 'bf16') for j, _ in KEY_TABLE], fin()) == before
    assert before[0] == [key for _, key in KEY_TABLE]


# ------------------------------------------------------------------ vf plan
def _episode(tmp_path, shots, gen=None, series=None):
    d = tmp_path / 'ser' / 'ep01'
    d.mkdir(parents=True)
    (tmp_path / 'ser' / 'series.yaml').write_text(yaml.safe_dump(dict(name='t', characters={'ann': 'a woman'},
                                                                      **(series or {}))))
    for s in shots:
        if s.get('gen', {}).get('image'):
            (d / s['gen']['image']).write_bytes(s['id'].encode() * 50)
    (d / 'episode.yaml').write_text(yaml.safe_dump(dict(title='T', gen=gen or {}, shots=shots)))
    return str(d / 'episode.yaml')


SHOTS = [
    dict(id='sea', dur=2.0, gen=dict(image='sea.png', motion='Waves roll in. No people.')),
    dict(id='ann', dur=2.0, gen=dict(image='ann.png', keyframe='Close-up of {ann}, rain on her face',
                                     motion='She blinks slowly.')),
    dict(id='stillife', dur=2.0, gen=dict(image='cup.png', motion='Nothing moves.')),
    dict(id='talk', dur=3.0, gen=dict(image='t.png', talk={'line': 'Hi'})),
    dict(id='pinned', dur=2.0, gen=dict(image='p.png', motion='Steam rises.', engine='k6', hires=False)),
    dict(id='loop', dur=2.0, gen=dict(image='l.png', motion='Fog drifts.', last_image='same')),
]


def test_plan_cpu(tmp_path):
    sp = S.load(_episode(tmp_path, SHOTS))
    p = plan.plan(sp, ['short'], hw.tier(p=CPU))
    sh = p['shots']
    assert (sh['sea']['engine'], sh['sea']['device'], sh['sea']['hires']) == ('fastwan', 'cpu', None)
    assert sh['stillife']['still'] is True and sh['stillife']['engine'] is None
    assert sh['talk']['engine'] is None and sh['pinned']['engine'] is None   # never an engine the CPU cannot run
    errs = {(n['shot'], n['level']) for n in p['notes'] if n['level'] == 'error'}
    assert ('talk', 'error') in errs and ('pinned', 'error') in errs
    assert all(r['engine'] in (None, 'fastwan') for r in sh.values())
    assert sh['sea']['seconds'] == 2.38 and sh['sea']['eta_s'] > 60   # dur + QC tail, 4k+1 frames; ~2 min a clip
    assert p['machine']['tier'] == 'cpu' and p['eta_s']['total'] == sum(v for k, v in p['eta_s'].items()
                                                                        if k != 'total')


def test_plan_gpu8_and_user_keys_win(tmp_path):
    sp = S.load(_episode(tmp_path, SHOTS))
    sh = plan.plan(sp, ['short'], hw.tier(p=GPU8))['shots']
    assert (sh['sea']['engine'], sh['sea']['hires'], sh['sea']['device']) == ('k6', False, 'cuda')
    assert sh['ann']['hires'] is True                     # cast close-up on gpu8
    assert (sh['pinned']['engine'], sh['pinned']['hires']) == ('k6', False)   # explicit keys win
    assert sh['pinned']['user'] == ['engine', 'hires']
    assert sh['stillife']['engine'] == 'k6' and sh['stillife']['still'] is False   # still only suggested on CPU
    assert sh['loop']['engine'] == 'wan22'                # the engine that pins the end frame
    assert sh['talk']['engine'] == 'talk'
    sh = plan.plan(sp, ['short'], hw.tier(p=GPU8_LOWRAM))['shots']
    assert sh['loop']['engine'] == 'k6'                   # wan22 is never suggested where it runs slowly


def test_plan_bigger_tiers(tmp_path):
    sp = S.load(_episode(tmp_path, SHOTS))
    sh = plan.plan(sp, ['short'], hw.tier(p=GPU12))['shots']
    assert sh['ann']['hires'] is True and sh['sea']['hires'] is False
    sh = plan.plan(sp, ['short'], hw.tier(p=GPU16))['shots']
    assert sh['sea']['engine'] == 'k6' and sh['sea']['hires'] is True    # motion asked: k6, hires on every K6 shot
    assert sh['stillife']['engine'] == 'wan22'                           # static, no people
    assert sh['ann']['engine'] == 'k6' and sh['pinned']['hires'] is False


def test_plan_with_cached_clips(tmp_path):
    from vf import stages
    from vf.fhash import cache_dir
    shots = [dict(id='sea', dur=2.0, gen=dict(image='sea.png', motion='Waves roll in. No people.')),
             dict(id='sky', dur=2.0, gen=dict(image='sky.png', motion='Clouds drift. No people.'))]
    ep = _episode(tmp_path, shots, gen=dict(profile='k6'))
    sp = S.load(ep)
    p0 = plan.plan(sp, ['short'], hw.tier(p=GPU16))
    assert p0['shots']['sea']['cached'] == dict(clip=False, finish=False) and p0['shots']['sea']['hires'] is True
    # the clip a build makes today (no hires) is cached for `sea`: the plan keeps it and costs no clip time
    s = S.load(ep)['shots'][0]
    g = S._merge(sp['gen'], s['gen'])
    job = stages._video_jobs(sp, [dict(s, gen=dict(g, _image=S.resolve(sp, g['image'])))], ['short'])[0]
    out = k6._clip_out(job, cache_dir('k6'))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, 'wb').close()
    p1 = plan.plan(S.load(ep), ['short'], hw.tier(p=GPU16))
    sea = p1['shots']['sea']
    assert sea['cached']['clip'] is True and sea['hires'] is False and sea['engine'] == 'k6'
    assert sea['eta_s'] == plan.ETA['finish_gpu'] and p1['eta_s']['clip'] < p0['eta_s']['clip']
    assert p1['shots']['sky']['cached']['clip'] is False
    # the finished take of the last build is cached too: nothing left for the shot
    take = str(tmp_path / 'take.mp4')
    open(take, 'wb').close()
    os.makedirs(os.path.join(sp['root'], 'out'))
    json.dump({'sea': {'clip': take}}, open(os.path.join(sp['root'], 'out', 'clip_qc.json'), 'w'))
    o = stages._k6_finish_opts(sp, s, ['short'])
    fk = k6._fin_key(take, 24, 60.0, o['portrait'], None, o['expo'], o['grade'])
    os.makedirs(cache_dir('k6fin'), exist_ok=True)
    open(os.path.join(cache_dir('k6fin'), fk + '.mp4'), 'wb').close()
    sea = plan.plan(S.load(ep), ['short'], hw.tier(p=GPU16))['shots']['sea']
    assert sea['cached'] == dict(clip=True, finish=True) and sea['eta_s'] == 0


def test_plan_finish_probe_uses_the_take_fps_and_speed(tmp_path):
    """A 16 fps take the build slowed to 0.9375 (out/clip_qc.json `fps`, `speed`, written by stages.generate): the
    finish key is probed with those, so the cached finish is found."""
    from vf import stages
    from vf.fhash import cache_dir
    from vf.interp import target_fps
    ep = _episode(tmp_path, [dict(id='sea', dur=2.0, gen=dict(image='sea.png', motion='Waves roll in. No people.'))],
                  gen=dict(profile='k6'))
    sp = S.load(ep)
    s = sp['shots'][0]
    g = S._merge(sp['gen'], s['gen'])
    job = stages._video_jobs(sp, [dict(s, gen=dict(g, _image=S.resolve(sp, g['image'])))], ['short'])[0]
    out = k6._clip_out(job, cache_dir('k6'))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, 'wb').close()
    take = str(tmp_path / 'take16.mp4')
    open(take, 'wb').close()
    os.makedirs(os.path.join(sp['root'], 'out'))
    json.dump({'sea': {'clip': take, 'fps': 16, 'speed': 0.9375}},
              open(os.path.join(sp['root'], 'out', 'clip_qc.json'), 'w'))
    o = stages._k6_finish_opts(sp, s, ['short'])
    fk = k6._fin_key(take, 16, round(target_fps(60, 0.9375), 4), o['portrait'], None, o['expo'], o['grade'])
    os.makedirs(cache_dir('k6fin'), exist_ok=True)
    open(os.path.join(cache_dir('k6fin'), fk + '.mp4'), 'wb').close()
    sea = plan.plan(S.load(ep), ['short'], hw.tier(p=GPU16))['shots']['sea']
    assert sea['cached'] == dict(clip=True, finish=True) and sea['eta_s'] == 0


def test_plan_finish_probe_uses_the_heal_grade(tmp_path):
    """an act-mode regraded take (clip_qc.json `heal_applied.grade`) is finished with the keyframe grade: probed so"""
    from vf import heal, stages
    from vf.fhash import cache_dir
    ep = _episode(tmp_path, [dict(id='sea', dur=2.0, gen=dict(image='sea.png', motion='Waves roll in. No people.'))],
                  gen=dict(profile='k6'))
    sp = S.load(ep)
    s = sp['shots'][0]
    g = S._merge(sp['gen'], s['gen'])
    img = S.resolve(sp, g['image'])
    job = stages._video_jobs(sp, [dict(s, gen=dict(g, _image=img))], ['short'])[0]
    out = k6._clip_out(job, cache_dir('k6'))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, 'wb').close()
    take = str(tmp_path / 'take_rg.mp4')
    open(take, 'wb').close()
    os.makedirs(os.path.join(sp['root'], 'out'))
    json.dump({'sea': {'clip': take, 'heal_applied': {'grade': {'ref': 'keyframe', 'strength': heal.STRENGTH}}}},
              open(os.path.join(sp['root'], 'out', 'clip_qc.json'), 'w'))
    o = stages._k6_finish_opts(sp, s, ['short'])
    fk = k6._fin_key(take, 24, 60.0, o['portrait'], None, o['expo'], dict(ref=img, strength=heal.STRENGTH))
    os.makedirs(cache_dir('k6fin'), exist_ok=True)
    open(os.path.join(cache_dir('k6fin'), fk + '.mp4'), 'wb').close()
    sea = plan.plan(S.load(ep), ['short'], hw.tier(p=GPU16))['shots']['sea']
    assert sea['cached'] == dict(clip=True, finish=True) and sea['eta_s'] == 0


def test_plan_cli_writes_plan_yaml(tmp_path, monkeypatch, capsys):
    from vf import build
    monkeypatch.setattr(hw, 'probe', lambda *a, **k: GPU8)
    ep = _episode(tmp_path, SHOTS[:2])
    with pytest.raises(SystemExit) as e:
        build.main(['plan', ep, '--formats', 'short', '--json'])
    assert e.value.code == 0
    p = yaml.safe_load(open(os.path.join(os.path.dirname(ep), 'plan.yaml'), encoding='utf-8'))
    assert set(p['shots']) == {'sea', 'ann'} and p['machine']['tier'] == 'gpu8'
    assert json.loads(capsys.readouterr().out)['path'].endswith('plan.yaml')
    with pytest.raises(SystemExit) as e:   # --formats is required, like every render command
        build.main(['plan', ep])
    assert e.value.code == 2
    monkeypatch.setattr(hw, 'probe', lambda *a, **k: CPU)
    ep2 = _episode(tmp_path / 'b', SHOTS)
    with pytest.raises(SystemExit) as e:   # a talking shot on the CPU is an error-level note: exit 1
        build.main(['plan', ep2, '--formats', 'short'])
    assert e.value.code == 1


def test_plan_missing_image_and_unknown_engine_are_notes(tmp_path):
    shots = [dict(id='gone', dur=2.0, gen=dict(image='nope.png', motion='Waves.')),
             dict(id='odd', dur=2.0, gen=dict(image='o.png', motion='Waves.', engine='foo'))]
    ep = _episode(tmp_path, shots[1:])
    y = yaml.safe_load(open(ep))
    y['shots'].insert(0, shots[0])   # its image is never written
    open(ep, 'w').write(yaml.safe_dump(y))
    p = plan.plan(S.load(ep), ['short'], hw.tier(p=GPU8))
    msgs = {n['shot']: n['msg'] for n in p['notes'] if n['level'] == 'error'}
    assert 'gen.image not found' in msgs['gone']
    assert "unknown engine 'foo'" in msgs['odd'] and p['shots']['odd']['engine'] is None


def test_bad_vf_tier_never_crashes_setup(monkeypatch):
    monkeypatch.setenv('VF_TIER', 'gpu99')
    monkeypatch.setattr(hw, 'probe', lambda *a, **k: GPU8)
    with pytest.raises(ui.UsageError):
        setup.main(['--download'])


def test_plan_uses_the_learned_fail_rate(tmp_path):
    from vf import tune
    sp = S.load(_episode(tmp_path, SHOTS[:1]))
    base = plan.plan(sp, ['short'], hw.tier(p=CPU))['shots']['sea']['eta_s']
    yaml.safe_dump(dict(reroll=dict(fastwan=0.9)), open(tune.path(sp['series_dir']), 'w'))
    more = plan.plan(sp, ['short'], hw.tier(p=CPU))['shots']['sea']['eta_s']
    yaml.safe_dump(dict(reroll=dict(k6=0.9)), open(tune.path(sp['series_dir']), 'w'))
    assert more > base and plan.plan(sp, ['short'], hw.tier(p=CPU))['shots']['sea']['eta_s'] == base


def test_cpu_render_eta_follows_render_jobs(tmp_path, monkeypatch):
    """measured: 10.5 s per video second with one job (default), 2.9x faster with VF_RENDER_JOBS=4"""
    sp = S.load(_episode(tmp_path, SHOTS[:1]))
    monkeypatch.delenv('VF_RENDER_JOBS', raising=False)
    one = plan.plan(sp, ['short'], hw.tier(p=CPU), preview=True)['eta_s']['render']
    monkeypatch.setenv('VF_RENDER_JOBS', '4')
    four = plan.plan(sp, ['short'], hw.tier(p=CPU), preview=True)['eta_s']['render']
    assert one == round(2.0 * 10.5) and four == round(2.0 * 10.5 / 2.9)   # whole seconds
