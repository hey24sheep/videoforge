"""`kokoro:<voice>` references: passed through as strings (keys, directed voices, archive), checked by `vf lint`."""
import contextlib, json, os

import yaml

from vf import spec as S, voicedir


def _ep(tmp_path, voices, dialogue=None):
    sdir = tmp_path / 's'
    (sdir / 'ep01').mkdir(parents=True)
    yaml.safe_dump({'name': 'S', 'voices': voices}, open(sdir / 'series.yaml', 'w'))
    ep = sdir / 'ep01' / 'episode.yaml'
    yaml.safe_dump({'title': 'x', 'shots': [{'id': 'a', 'dur': 2}],
                    'dialogue': dialogue or [{'at': 0.2, 'who': 'nar', 'text': 'Hello there.'}]}, open(ep, 'w'))
    return str(ep)


def test_voice_ref_passes_kokoro_through(tmp_path):
    spec = S.load(_ep(tmp_path, {'nar': 'kokoro:af_heart'}))
    assert S.voice_ref(spec, 'kokoro:af_heart') == 'kokoro:af_heart'
    assert S.voice_ref(spec, 'default') == 'default'
    assert os.path.isabs(S.voice_ref(spec, 'voices/x.wav'))
    from vf.build import _tts_job, voice_of
    d = spec['dialogue'][0]
    assert _tts_job(spec, d, voice_of(spec, d))['voice'] == 'kokoro:af_heart'


def _directed(anchor='kokoro:af_heart'):
    d = {'at': 0.2, 'who': 'nar', 'text': 'Hello there.'}
    v = {'ref': 'kokoro:af_heart', 'direct': {'anchor': anchor, 'seeds': [1],
                                              'takes': [{'engine': 'cbox'}, {'engine': 'qclone'}]}}
    return d, v


def test_voicedir_plan_keys_kokoro_by_string(tmp_path):
    def resolve(p):
        raise AssertionError(f'a kokoro: ref was resolved as a path: {p}')
    P = voicedir.plan({}, [_directed()], resolve)
    (_, key, takes, meta), = P
    assert takes[0]['voice'] == 'kokoro:af_heart'
    assert takes[1]['ref_wav'] == 'kokoro:af_heart' and takes[1].get('ref_text') is None
    assert meta['anchor'] == 'kokoro:af_heart'
    assert key == voicedir.plan({}, [_directed()], resolve)[0][1]   # stable
    d, v = _directed()
    v['ref'] = 'kokoro:bf_emma'
    v['direct']['takes'] = [{'engine': 'cbox'}]
    assert voicedir.plan({}, [(d, v)], resolve)[0][1] != voicedir.plan(
        {}, [(dict(d), dict(v, ref='kokoro:af_heart'))], resolve)[0][1]


def test_voicedir_makes_kokoro_files_for_qwen_and_judge(tmp_path, monkeypatch):
    import vf.gen.bridge as bridge, vf.gpulock as gl
    wav = tmp_path / 'af_heart.wav'
    wav.write_bytes(b'RIFF')
    calls = []

    def fake_run_gen(module, jobs, **kw):
        calls.append((module, jobs))
        return [dict(ok=True, out=str(wav), text='spoken words') for _ in jobs]
    monkeypatch.setattr(bridge, 'run_gen', fake_run_gen)
    monkeypatch.setattr(gl, 'gpu_lock', lambda *a, **k: contextlib.nullcontext())
    qwen = [{'mode': 'clone', 'ref_wav': 'kokoro:af_heart'}, {'mode': 'design_xvec', 'ref_wav': '/x/real.wav'}]
    judge = [{'anchor': 'kokoro:af_heart'}]
    voicedir._kokoro_refs(qwen, judge)
    assert calls == [('tts', [{'kokoro': 'af_heart'}])]
    assert qwen[0] == {'mode': 'clone', 'ref_wav': os.path.abspath(str(wav)), 'ref_text': 'spoken words'}
    assert qwen[1]['ref_wav'] == '/x/real.wav'
    assert judge[0]['anchor'] == os.path.abspath(str(wav))


def test_archive_records_kokoro_ref_as_string(tmp_path):
    from vf.archive import archive
    ep = _ep(tmp_path, {'nar': 'kokoro:af_heart', 'cop': {'ref': 'default'}})
    out = os.path.join(os.path.dirname(ep), 'out')
    os.makedirs(out)
    json.dump([], open(os.path.join(out, 'voices.json'), 'w'))
    json.dump({'shots': {}, 'takes': {}}, open(os.path.join(out, 'shots.json'), 'w'))
    dst = str(tmp_path / 'arch')
    archive(ep, dst, log=lambda *a: None)
    lock = json.load(open(os.path.join(dst, 'lock.json'), encoding='utf-8'))
    assert lock['voice_refs'] == {'nar': 'kokoro:af_heart', 'cop': 'default'}


def test_lint_checks_kokoro_voice_names(tmp_path):
    from vf.lint import lint
    ep = _ep(tmp_path, {'nar': 'kokoro:af_heart', 'cop': {'ref': 'kokoro:zf_xiaobei'},
                        'boss': {'direct': {'anchor': 'kokoro:bm_george', 'takes': [{'engine': 'cbox', 'ref': 'kokoro:heart'}]}}})
    msgs = [(w, m) for lvl, w, m in lint(S.load(ep)) if lvl == 'error' and 'Kokoro' in m]
    assert sorted(w for w, _ in msgs) == ['voices.boss', 'voices.cop']
    assert any("'kokoro:zf_xiaobei'" in m for _, m in msgs) and any("'kokoro:heart'" in m for _, m in msgs)


def test_tts_qc_reason_names_the_real_failure():
    from vf.gen.tts import qc_reason
    assert qc_reason(dict(ok=True, wer=0.0, rate=2.5, text='a b c d')) is None
    fast = qc_reason(dict(ok=False, wer=0.0, rate=5.31, heard='we go out at dawn', text='we go out at dawn'))
    assert 'mis-heard' not in fast and 'too fast' in fast and '5.31 w/s' in fast
    slow = qc_reason(dict(ok=False, wer=0.0, rate=0.6, text='we go out at dawn'))
    assert 'too slow' in slow and '0.60 w/s' in slow
    short = qc_reason(dict(ok=False, wer=0.0, rate=0.5, text='No.'))
    assert 'too slow' in short and '(2.0 s)' in short
    garbled = qc_reason(dict(ok=False, wer=0.4, rate=2.0, heard='on to tree', text='one two three'))
    assert 'mis-heard' in garbled and 'on to tree' in garbled


def test_build_warning_uses_the_reason(tmp_path, monkeypatch, capsys):
    import vf.build as B, vf.gen.bridge as bridge
    monkeypatch.setenv('VF_THERMAL', '0')   # the voice step takes the GPU lock, which waits for a sensor (none here)
    monkeypatch.setenv('VF_STATE_DIR', str(tmp_path / 'state'))
    spec = S.load(_ep(tmp_path, {'nar': 'default'}))
    monkeypatch.setattr(bridge, 'run_gen', lambda m, jobs, **k: [dict(out='x.wav', checked=False, heard='Hello there.',
                                                                       why='speaking rate too fast: 5.00 w/s')] * len(jobs))
    monkeypatch.setattr(B.captions, 'line_timings', lambda spec: [])
    B.dialogue_files(spec)
    out = capsys.readouterr().out
    assert 'speaking rate too fast: 5.00 w/s' in out and 'mis-heard' not in out
