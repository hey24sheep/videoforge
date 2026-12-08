"""Directed voices with a strict pass: flat, over-dramatic or inconsistent takes never reach the mix. Every line is acted
several times, every take is measured by open models, and only a take that passes every gate is used.

A voice opts in with `direct:` in its `voices:` entry (series or episode):

  narrator:
    direct:
      anchor: voices/narrator_ref.wav        # the character's voice: every take must sound like it (ECAPA >= 0.6)
      character: "Male, late forties, weary radio host; low, quiet, restrained."   # judge + design prompt
      banned: [excited, happy, surprise, joy, panic]   # emotions the judge must NOT hear (blind, pass 1)
      takes:                                  # each entry x every seed = one take
        - {engine: cbox, exaggeration: 0.35, cfg_weight: 0.45}        # Chatterbox (MIT) cloning `ref` (default anchor)
        - {engine: xvec, xvec_ref: voices/walt_xvec.wav}              # Qwen3-TTS VoiceDesign + speaker embedding
        - {engine: qclone}                                           # Qwen3-TTS Base clone of `ref`
      seeds: [1, 2, 3]
  dialogue line: `direction:` (how to act it; the judge scores the take against it blind) and `emotion: [fear, ...]`
  (optional: the judge's emotion word must be one of these).

Gates per take (all must hold): words exact (faster-whisper, WER 0), naturalness >= 9.3 (Step-Audio-2-mini judge),
emotion not banned (and in `emotion` if given), same voice as the anchor >= 0.6. Pick = passing take with the highest
judge score; if none pass, the take with the fewest failed gates is used and the line is FLAGGED in out/voices.json.

Models: Qwen3-TTS 1.7B (Apache-2.0, voice venv), Chatterbox (MIT, tts venv via the gen bridge), faster-whisper small.en
(MIT) + SpeechBrain ECAPA (Apache-2.0) in tools/voice_qc.py, Step-Audio-2-mini (Apache-2.0, 4-bit) in tools/judge_voice.py.
Cached per line in cache/voicedir/<key>.wav (+ .json with the scores of every take).
"""
import hashlib, json, os, shutil, time
_AI = os.environ.get('VF_AI_ROOT', r'C:\videoforge-ai')  # root of the AI venvs, tools and models (docs/setup.md: Configuration)
from . import venvs as _venvs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = {k: _venvs.python(k) for k in ('voice', 'tts', 'judge')}
from .fhash import cache_dir as _cache_dir


def _C():
    """<cache root>/voicedir, read on every use: follows fhash.set_cache_root (a constant fixed at import did not)."""
    return _cache_dir('voicedir')


def __getattr__(name):   # voicedir.CACHE still reads as the folder
    if name == 'CACHE':
        return _C()
    raise AttributeError(name)


VERSION = 'voicedir|v1'
GATES = dict(naturalness=9.3, anchor=0.6, wer=0.0)
QWEN_MODE = {'xvec': 'design_xvec', 'qclone': 'clone', 'design': 'design', 'qclone_instruct': 'clone_instruct'}


def _fh(p):
    """A file input of a line key = its CONTENT (vf/fhash.py): a moved repo or a restored archive keeps every take.
    A `kokoro:<voice>` reference is not a file: the string itself is the key (the tts venv makes the same wav)."""
    from .spec import is_kokoro
    if is_kokoro(p):
        return p
    from .fhash import content_hash
    return content_hash(p)


def _path(resolve, p):
    """A yaml reference -> absolute path; `kokoro:<voice>` passes through (made in the tts venv, see _kokoro_refs)."""
    from .spec import is_kokoro
    return p if is_kokoro(p) else os.path.abspath(resolve(p))


def _num(x):
    if isinstance(x, float) and not isinstance(x, bool):
        r = round(x, 9)
        return int(r) if r == int(r) else r
    return x


def line_key(text, direction, anchor, emotion, banned, character, takes):
    """Cache key of one directed line. It hashes file CONTENT; the yaml's own ref/xvec_ref path strings are left out
    (their content is in voice/ref_wav). The order of `takes` stays in the key: take files are numbered by it and it
    breaks rank ties."""
    return _key('voicedir|v2', text, direction, _fh(anchor), sorted(emotion or []), sorted(banned or []), character,
                [{k: (_fh(x) if k in ('voice', 'ref_wav') else _num(x)) for k, x in tj.items()
                  if k not in ('ref', 'xvec_ref')} for tj in takes])


def _take_path(w):
    """A take as stored in a line's JSON (absolute when written) -> where it is now (the cache may have moved)."""
    q = os.path.join(_C(), 'takes', os.path.basename(w))
    return q if os.path.exists(q) or not os.path.exists(w) else w


def _key(*parts):
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:20]


def _run(args, log, timeout=3600):
    """One stage in its own venv/process (the models never share a process: switching Qwen modes in one run OOMed)."""
    from .gpulock import gpu_lock
    from .proc import run
    with gpu_lock('vf voicedir ' + os.path.basename(args[1])):
        run(args, timeout=timeout, cwd=ROOT, env=dict(os.environ, PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8'))


def _ref_text(path):
    if path.startswith('kokoro:'):
        return None   # filled in with the text Kokoro spoke (_kokoro_refs)
    j = path + '.txt'
    return open(j, encoding='utf-8').read().strip() if os.path.exists(j) else None


def plan(spec, lines, resolve):
    """lines: [(dialogue dict, voice dict)] -> [(d, key, takes)] with takes = list of job dicts (not yet made)."""
    out = []
    for d, v in lines:
        dv = dict(v['direct'], **(d.get('direct') or {}))   # a line may override seeds/takes (more tries for a hard line)
        anchor = _path(resolve, dv['anchor'])
        ref = _path(resolve, dv.get('ref') or v.get('ref') or dv['anchor'])
        text = d.get('say', d['text'])
        direction = d.get('direction') or dv.get('direction') or ''
        takes = []
        for t in dv.get('takes') or [{'engine': 'cbox'}]:
            for seed in dv.get('seeds') or [1, 2, 3]:
                tj = dict(t, seed=int(seed), text=text, direction=direction)
                if t['engine'] == 'cbox':
                    tj['voice'] = _path(resolve, t.get('ref') or ref)
                elif t['engine'] in QWEN_MODE:
                    tj['mode'] = QWEN_MODE[t['engine']]
                    tj['character_voice'] = dv.get('character_voice', '') if t['engine'] in ('xvec', 'design') else ''
                    r = _path(resolve, t.get('xvec_ref') or t.get('ref') or ref)
                    tj['ref_wav'] = r
                    if t['engine'] == 'qclone':
                        tj['ref_text'] = t.get('ref_text') or _ref_text(r)
                else:
                    raise ValueError(f"voices.{d.get('who')}.direct: unknown engine {t['engine']}")
                takes.append(tj)
        ka = (text, direction, anchor, d.get('emotion'), dv.get('banned'), dv.get('character', ''), takes)
        key = line_key(*ka)
        out.append((d, key, takes, dict(anchor=anchor, banned=[b.lower() for b in dv.get('banned') or []],
                                          avoid=[a.lower() for a in (dv.get('avoid') or []) + (d.get('avoid') or [])],
                                          emotion=[e.lower() for e in d.get('emotion') or []],
                                          character=dv.get('character', ''), direction=direction, text=text)))
    return out


_ONES = 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen '         'seventeen eighteen nineteen'.split()
_TENS = 'x x twenty thirty forty fifty sixty seventy eighty ninety'.split()


def _n2w(n):
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ('' if n % 10 == 0 else _ONES[n % 10])
    if n < 10000:   # clock / badge style: 320 -> three twenty, 1205 -> twelve oh five
        hi, lo = divmod(n, 100)
        return _n2w(hi) + ('hundred' if lo == 0 else ('oh' + _ONES[lo] if lo < 10 else _n2w(lo)))
    return str(n)


def _compact(t):
    """Spelling-independent form: digits as words, no spaces/punctuation ('Tideboard ... 320' == 'Tide board ... three-twenty')."""
    import re
    t = re.sub(r'\d+', lambda m: _n2w(int(m.group(0))), str(t).lower())
    t = t.replace("'s", 's').replace('kohl', 'cole')
    return re.sub(r'[^a-z]', '', t)


def _fails(r, meta):
    """Gate a take from its stored measurements (re-run on every build: changing `avoid` re-picks, never re-acts)."""
    emo = str(r.get('emotion', '')).lower().strip('. ')
    no = meta['banned'] + meta.get('avoid', [])
    fails = []
    words_ok = r.get('wer') is not None and r['wer'] <= GATES['wer']
    if not words_ok and r.get('heard') and _compact(r['heard']) == _compact(meta['text']):
        words_ok = True
    if not words_ok:
        fails.append(f"words (heard '{r.get('heard')}')")
    if (r.get('naturalness') or 0) < GATES['naturalness']:
        fails.append(f"naturalness {r.get('naturalness')}")
    if emo in no or any(b in emo for b in no):
        fails.append(f'emotion {emo} (not wanted)')
    if meta['emotion'] and not any(e in emo for e in meta['emotion']):
        fails.append(f"emotion {emo} not in {meta['emotion']}")
    if (r.get('anchor') or 0) < GATES['anchor']:
        fails.append(f"voice match {r.get('anchor')}")
    return fails


def _rank(r):
    """Fewest failed gates, then how well it plays the written direction + how human it sounds. NOT intensity: ranking
    on intensity picks the most dramatic take every time (a narrator comes out angry/urgent on quiet lines)."""
    # a wrong voice is the worst failure (a stranger speaking), then wrong words, then a wrong emotion / naturalness
    w = sum(3 if f.startswith('voice match') else 2 if f.startswith('words') else 1 for f in r['fails'])
    return (w, -((r.get('matches_direction') or 0) + (r.get('naturalness') or 0)))


def _kokoro_refs(qwen, judge):
    """Qwen takes and the judge read reference FILES: make each `kokoro:<voice>` wav once in the tts venv (cached by
    vf/gen/tts.kokoro_ref) and put its path in place. A Qwen clone of it gets the text Kokoro spoke as ref_text."""
    from .spec import is_kokoro
    names = sorted({j[k] for j in qwen + judge for k in ('ref_wav', 'anchor') if is_kokoro(j.get(k))})
    if not names:
        return {}
    from .gen.bridge import run_gen
    from .gpulock import gpu_lock
    with gpu_lock('vf voicedir kokoro'):
        res = run_gen('tts', [{'kokoro': n.split(':', 1)[1]} for n in names], check=False)   # failures: below, named
    made = {}
    for n, r in zip(names, res):
        if not r.get('ok', True) or not r.get('out'):
            raise RuntimeError(f"voicedir: could not make the {n} reference: {r.get('error')}")
        made[n] = (os.path.abspath(r['out']), r.get('text'))
    for q in qwen:
        if q.get('ref_wav') in made:
            path, text = made[q['ref_wav']]
            q['ref_wav'] = path
            if str(q.get('mode', '')).startswith('clone') and not q.get('ref_text'):
                q['ref_text'] = text
    for j in judge:
        if j.get('anchor') in made:
            j['anchor'] = made[j['anchor']][0]
    return made


def direct(spec, lines, resolve, log=print):
    """Make, measure and pick a take for every directed line. Sets d['_wav']; returns the report rows."""
    from .fhash import atomic_copy, atomic_write_json
    os.makedirs(os.path.join(_C(), 'takes'), exist_ok=True)
    P = plan(spec, lines, resolve)
    def _tries(k):   # runs that left the line short of takes (`incomplete`; True from older runs = 1)
        try:
            return int(json.load(open(os.path.join(_C(), k + '.json'))).get('incomplete') or 0)
        except (OSError, ValueError, TypeError, AttributeError):
            return None

    def _done(k):   # every take made and judged, or a failing take already retried once: not acted again every build
        n = _tries(k)
        return n is not None and (n == 0 or n >= 2)
    todo = [(d, k, takes, meta) for d, k, takes, meta in P if not _done(k)]
    rows = []
    if todo:
        log(f'  voicedir: {len(todo)} line(s), {sum(len(t) for _, _, t, _ in todo)} take(s) to act and judge')
        work = os.path.join(_C(), 'work_' + time.strftime('%Y%m%d_%H%M%S'))
        os.makedirs(work)
        qwen, cbox, judge = [], [], []
        for d, k, takes, meta in todo:
            for i, tj in enumerate(takes):
                wav = os.path.join(_C(), 'takes', f'{k}_{i:02d}.wav')
                tj['out'] = wav
                if os.path.exists(wav):
                    pass
                elif tj['engine'] == 'cbox':
                    cbox.append(tj)
                else:
                    qwen.append({x: tj[x] for x in ('text', 'character_voice', 'direction', 'seed', 'mode', 'ref_wav',
                                                    'ref_text', 'out') if tj.get(x) is not None})
                judge.append(dict(wav=wav, text=tj['text'], direction=meta['direction'] or meta['character'],
                                  who=d.get('who'), anchor=meta['anchor']))
        t0 = time.time()
        _kokoro_refs(qwen, judge)
        for mode in sorted({q['mode'] for q in qwen}):   # one Qwen model per process
            jf = os.path.join(work, f'qwen_{mode}.json')
            json.dump([q for q in qwen if q['mode'] == mode], open(jf, 'w'), indent=1)
            _run([PY['voice'], os.path.join(ROOT, 'tools', 'act_voice.py'), '--jobs', jf, '--skip-existing'], log)
        if cbox:
            from .gen.bridge import run_gen, stop_gen
            from .gpulock import gpu_lock
            with gpu_lock('vf voicedir tts'):  # Chatterbox on the GPU, like every other voicedir step (_run)
                res = run_gen('tts', [{x: tj[x] for x in ('text', 'voice', 'exaggeration', 'cfg_weight', 'temperature',
                                                          'seed') if tj.get(x) is not None} for tj in cbox],
                              check=False)   # one failed take must not drop the good ones: a missing take is re-made
            for tj, r in zip(cbox, res):
                if r.get('ok', True) and r.get('out'):
                    atomic_copy(r['out'], tj['out'])   # a take file is reused whenever it exists: never half-written
            try:
                stop_gen()   # the judge needs ~6.7 GB of the card next
            except Exception:
                pass
        judge = [j for j in judge if os.path.exists(j['wav'])]
        jf = os.path.join(work, 'judge.json')
        json.dump(judge, open(jf, 'w'), indent=1)
        _run([PY['tts'], '-I', os.path.join(ROOT, 'tools', 'voice_qc.py'), '--jobs', jf, '--out',
              os.path.join(work, 'qc.json')], log)
        _run([PY['judge'], os.path.join(ROOT, 'tools', 'judge_voice.py'), '--jobs', jf, '--out',
              os.path.join(work, 'judge_out.json')], log)
        qc = {os.path.abspath(r['wav']): r for r in json.load(open(os.path.join(work, 'qc.json')))}
        jd = {os.path.abspath(r['wav']): r for r in json.load(open(os.path.join(work, 'judge_out.json')))}
        log(f'  voicedir: acted + judged in {time.time() - t0:.0f}s')
        for d, k, takes, meta in todo:
            scored = []
            for tj in takes:
                w = os.path.abspath(tj['out'])
                if w not in jd:
                    continue
                q, j = qc.get(w, {}), jd[w]
                scored.append(dict(wav=w, engine=tj['engine'], seed=tj['seed'], fails=[],
                                   score=j.get('judge_score', 0), emotion=j.get('emotion_word'),
                                   intensity=j.get('intensity'), naturalness=j.get('naturalness'),
                                   matches_direction=j.get('matches_direction'), wer=q.get('wer'),
                                   anchor=q.get('anchor_sim'), heard=q.get('heard')))
            if not scored:
                raise RuntimeError(f"voicedir: no take was made for line '{meta['text']}'")
            short = len(scored) < len(takes)
            atomic_write_json(os.path.join(_C(), k + '.json'),
                              dict(text=meta['text'], who=d.get('who'), direction=meta['direction'], takes=scored,
                                   **({'incomplete': (_tries(k) or 0) + 1} if short else {})))
        shutil.rmtree(work, ignore_errors=True)   # the run's job lists; every result is in the line JSONs
    from .picks import load as _load_picks
    pins = _load_picks(spec['root']).get('takes') or {}   # picks.yaml: a take kept by hand ("Use this take")
    for d, k, takes, meta in P:
        r = json.load(open(os.path.join(_C(), k + '.json')))
        for t in r['takes']:
            t['wav'] = _take_path(t['wav'])
            t['fails'] = _fails(t, meta)
        r['takes'].sort(key=_rank)
        pin = pins.get(k)
        pinned = any(os.path.basename(t['wav']) == pin for t in r['takes'])
        if pinned:
            r['takes'].sort(key=lambda t: os.path.basename(t['wav']) != pin)   # stable: the rest keep their rank
        p = r['pick'] = r['takes'][0]
        pick_wav = os.path.join(_C(), f"{k}_pick_{os.path.basename(p['wav'])}")   # name changes with the pick
        if not os.path.exists(pick_wav):
            atomic_copy(p['wav'], pick_wav)   # reused whenever it exists: a crash mid-copy must not leave half a take
        d['_wav'] = pick_wav
        atomic_write_json(os.path.join(_C(), k + '.json'), r)
        flag = bool(p['fails'])
        rows.append(dict(at=d.get('at'), who=d.get('who'), text=meta['text'], wav=d['_wav'], flagged=flag, direction=meta['direction'],
                         matches_direction=p.get('matches_direction'),
                         fails=p['fails'], emotion=p['emotion'], intensity=p['intensity'], naturalness=p['naturalness'],
                         anchor=p['anchor'], wer=p['wer'], takes=len(r['takes']),
                         passing=sum(1 for t in r['takes'] if not t['fails']),
                         key=k, pinned=pinned, auto=os.path.basename(min(r['takes'], key=_rank)['wav']),
                         all=[dict(file=os.path.basename(t['wav']), wav=t['wav'], engine=t['engine'], seed=t['seed'],
                                   fails=t['fails'], emotion=t.get('emotion'), naturalness=t.get('naturalness'),
                                   anchor=t.get('anchor'), matches_direction=t.get('matches_direction'))
                              for t in r['takes']]))
        log(f"    {'FLAG' if flag else 'pass'}{' (kept)' if pinned else ''} {d.get('who', ''):9s} {meta['text'][:44]:44s} {p['emotion']} "
            f"nat {p['naturalness']} voice {p['anchor']} ({rows[-1]['passing']}/{len(r['takes'])} takes pass)"
            + (f" -> {'; '.join(p['fails'])}" if flag else ''))
    return rows
