"""videoforge CLI.

    python -m vf build <episode.yaml> --formats yt,short [--preview] [--force] [--no-cache]
    python -m vf formats                      list output formats

Final renders go to <episode>/out/<title>_<fmt>.mp4 (previews: _<fmt>_preview.mp4, half-res 30 fps).
"""
import argparse, json, os, re, subprocess, sys, tempfile, time
from . import memo, spec as S
from .render import render_segment, renderer_code, shot_key, shot_deps, ffmpeg
from . import captions, audio, qc as QCmod


def slug(s):
    return re.sub(r'[^a-z0-9]+', '_', s.lower()).strip('_') or 'episode'


def voice_of(spec, d):
    """series/episode `voices:` entry for a line: a ref path / 'default', or a dict (ref, exaggeration, cfg_weight,
    temperature, seed, fx, gain_db)."""
    v = spec['voices'].get(d.get('who')) if d.get('who') else None
    if v is None:
        return None
    return {'ref': v} if isinstance(v, str) else dict(v)


def _tts_job(spec, d, v):
    ref = v.get('ref', 'default')
    job = dict(text=d.get('say', d['text']),  # `say:` = spoken wording when it differs from the caption
               voice=S.voice_ref(spec, ref))
    for k in ('exaggeration', 'cfg_weight', 'temperature', 'seed'):
        val = d.get(k, v.get(k))
        if val is not None:  # only pass what's set: the cache keys on the arguments actually given
            job[k] = val
    return job


def dialogue_files(spec):
    """Resolve voice files. Lines with `wav:` use it; lines with only text are spoken by TTS (vf.gen.tts, checked by
    ASR and re-taken when garbled) when the speaker has a voice, else they become timed captions without audio."""
    todo, directed = [], []
    for d in spec['dialogue']:
        if d.get('wav'):
            d['_wav'] = S.resolve(spec, d['wav'])
        elif voice_of(spec, d) is not None and voice_of(spec, d).get('direct'):
            directed.append((d, voice_of(spec, d)))   # vf/voicedir.py: acted takes + strict judge pass
        elif voice_of(spec, d) is not None:
            todo.append(d)
    if directed:
        from .voicedir import direct
        rows = direct(spec, directed, lambda p: S.resolve(spec, p))
        os.makedirs(os.path.join(spec['root'], 'out'), exist_ok=True)
        json.dump(rows, open(os.path.join(spec['root'], 'out', 'voices.json'), 'w'), indent=1)
    if todo:
        from .gen.bridge import run_gen
        from .gpulock import gpu_lock
        with gpu_lock('vf voices tts'):   # Chatterbox on CUDA: one heavy model process at a time (as vf/voicedir.py)
            res = run_gen('tts', [_tts_job(spec, d, voice_of(spec, d)) for d in todo])
        for d, r in zip(todo, res):
            d['_wav'] = r['out']
            if not r.get('checked', True):
                why = r.get('why') or f"mis-heard: \"{r.get('heard')}\""
                print(f"  QC warning: line at {d['at']}s still fails after retakes: {why}")
    # a line that runs into the next one is a script/timing error
    lines = sorted(captions.line_timings(spec))
    for (a0, a1, ta, _), (b0, _, tb, _) in zip(lines, lines[1:]):
        if a1 > b0 + 0.05:
            print(f'  QC warning: line at {a0:.2f}s ends {a1:.2f}s, overlapping the line at {b0:.2f}s: "{tb[:40]}"')
    over = [l for l in lines if l[1] > spec['duration']]
    for l in over:
        print(f'  QC warning: line at {l[0]:.2f}s runs past the end ({l[1]:.2f}s > {spec["duration"]:.2f}s)')


def concat(parts, wav, out):
    lst = tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False, encoding='utf-8')   # ffmpeg reads UTF-8
    try:
        for p in parts:
            q = p.replace("'", "'\\''")   # ffmpeg concat list: end the quote, an escaped ', reopen it
            lst.write(f"file '{q}'\n")
        lst.close()
        cmd = [ffmpeg(), '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', lst.name]
        if wav:
            cmd += ['-i', wav, '-map', '0:v', '-map', '1:a', '-c:a', 'aac', '-b:a', '320k', '-shortest']
        part = out[:-4] + '.part.mp4'   # a failed or killed join must not leave a newest, truncated render
        cmd += ['-c:v', 'copy', '-movflags', '+faststart', part]
        subprocess.run(cmd, check=True, timeout=600)
        os.replace(part, out)
    finally:
        lst.close()
        os.unlink(lst.name)



def render_jobs():
    """Shots rendered at once: VF_RENDER_JOBS, else 1 (the GPU compositor keeps one stream busy)."""
    try:
        return max(1, int(os.environ.get('VF_RENDER_JOBS') or 1))
    except ValueError:
        return 1


def _record_manifest(spec, results, wav, preview=False):
    """Remember every cache file the latest build of each format read or wrote (vf/gc.py keeps exactly these).
    Keyed per format AND preview/full (a preview build used to overwrite the full build's entry, so `vf clean` then
    deleted the full-resolution segments)."""
    from . import manifests
    m, used = project_manifest(spec['root'], results, wav, preview)
    # usage manifests (vf/manifests.py): this run was written progressively; a successful build finalizes it per format
    for fmt in results:
        manifests.finalize(spec['root'], fmt + ('_preview' if preview else ''), used[fmt] + used['audio'])


def project_manifest(root, results, wav, preview=False):
    """Write <episode>/.vfcache/manifest.json: {label: [entry]} in the usage-manifest form (vf/manifests.py to_entry:
    '@cache/...', '@ep/...'), so it still names the right files after the repo or the cache moved (absolute v2 paths
    made gc refuse forever). -> (manifest, {format: [absolute paths]} of this build, plus 'audio')."""
    import json
    from . import manifests
    from .fhash import atomic_write_json
    p = os.path.join(root, '.vfcache', 'manifest.json')
    try:
        old = json.load(open(p, encoding='utf-8')) if os.path.exists(p) else {}
    except (OSError, ValueError):
        old = {}
    old = old if isinstance(old, dict) else {}
    m = {}
    if (old.get('_v') or 0) >= manifests.VERSION:
        m = {k: v for k, v in old.items() if isinstance(v, list)}
    elif old.get('_v') == 2:   # absolute paths: keep another format's list only if every path is still under a root
        for k, v in old.items():
            if isinstance(v, list):
                e = [manifests.to_entry(x, root) for x in v if isinstance(x, str)]
                if all(x.startswith('@') for x in e):
                    m[k] = e
    used = set(memo.TOUCHED)
    made = {}
    for fmt, r in results.items():
        made[fmt] = sorted(used | {os.path.abspath(x) for x in r['parts']}
                           | {os.path.abspath(x) + '.qc.json' for x in r['parts']})
        m[fmt + ('_preview' if preview else '')] = sorted({manifests.to_entry(x, root) for x in made[fmt]})
    made['audio'] = [os.path.abspath(wav)] if wav else []
    m['audio'] = [manifests.to_entry(x, root) for x in made['audio']]
    m['_v'] = manifests.VERSION   # every touched cache path, as usage-manifest entries (v1 listed only segments)
    atomic_write_json(p, m)
    return m, made


class _Tee:
    """A stream that also writes to a log file (the terminal keeps its colours; the log gets the same text)."""
    def __init__(self, s, f):
        self._s, self._f = s, f

    def write(self, x):
        try:
            self._f.write(x)
        except (OSError, ValueError):
            pass
        return self._s.write(x)

    def flush(self):
        self._s.flush()

    def __getattr__(self, k):
        return getattr(self._s, k)


_REG = {}


def _register_build(path=None, formats=None, preview=False, cmd='build'):
    """cache/builds/<pid>.json while a GPU command runs: vf/gc.py refuses to collect while any OTHER build is live (its
    new files are in no manifest yet); vf status / the GUI name a terminal command from its episode and formats.
    vf cut / vf run write <pid>.term instead: gc must not wait for them (their child builds register themselves).
    Returns False when this process is registered already (the caller then leaves the record alone)."""
    if _REG:
        return False
    from .procid import builds_dir
    d = builds_dir()
    os.makedirs(d, exist_ok=True)
    log = None
    if not os.environ.get('VF_JOB'):   # a terminal command: copy vf's own lines to a log `vf logs pid N` can follow
        log = os.path.join(d, f'{os.getpid()}.log')
        f = open(log, 'w', encoding='utf-8', buffering=1)
        for name in ('stdout', 'stderr'):
            setattr(sys, name, _Tee(getattr(sys, name), f))
    _REG['path'] = os.path.join(d, f"{os.getpid()}.{'term' if cmd in ('cut', 'run') else 'json'}")
    with open(_REG['path'], 'w') as f:
        json.dump(dict(pid=os.getpid(), since=time.time(), cmd=cmd, episode=os.path.abspath(path) if path else None,
                       formats=formats, preview=preview, job=bool(os.environ.get('VF_JOB')), log=log), f)
    return True


def _unregister_build():
    p = _REG.pop('path', None)
    if not p:
        return
    for x in (p, os.path.splitext(p)[0] + '.log'):
        try:
            os.remove(x)
        except OSError:
            pass


def renders(o, formats=None):
    """[(format, newest render)] under out/ o: final or preview, never a release (_FULL), phone copy or .part file."""
    files = [f for f in (os.listdir(o) if os.path.isdir(o) else []) if f.endswith('.mp4')
             and not f.endswith('_phone.mp4') and not f.endswith('.part.mp4') and '_FULL' not in f]
    vids = []
    for fmt in (formats or S.FORMATS):
        pick = [f for f in files if f.endswith(f'_{fmt}.mp4') or f.endswith(f'_{fmt}_preview.mp4')]   # newest: a
        # preview built after a final is what the edit changed (and what out/timeline.json now describes)
        if pick:
            vids.append((fmt, os.path.join(o, max(pick, key=lambda f: os.path.getmtime(os.path.join(o, f))))))
    return vids


def check_formats(formats):
    """['yt', 'short'] from 'yt,short' or a list; SystemExit on an unknown name, before any GPU work (a typo used to
    run the whole AI stage, then crash at the first render, and `shrot` made landscape clips)."""
    fs = [f.strip() for f in (formats.split(',') if isinstance(formats, str) else formats) if f and f.strip()]
    bad = [f for f in fs if f not in S.FORMATS]
    if not fs or bad:
        from .ui import UsageError
        raise UsageError(f"unknown format {', '.join(map(repr, bad)) or '(none)'}: choose from {', '.join(S.FORMATS)}"
                         " (comma list, e.g. yt,short)")
    return list(dict.fromkeys(fs))   # short,short is short (a repeat rendered twice and made landscape clips)


def _formats_arg(s):
    """argparse type= for --formats: the same check, as a usage error."""
    try:
        return check_formats(s)
    except SystemExit as e:
        raise argparse.ArgumentTypeError(str(e))


def _episode_arg(p):
    """argparse type= for an episode: an episode.yaml or its folder; a clear usage error when it is not there."""
    q = os.path.join(p, 'episode.yaml') if os.path.isdir(p) else p
    if not os.path.isfile(q):
        gens = [f for f in (os.listdir(p) if os.path.isdir(p) else []) if f.endswith('_gen.py')]
        if gens:   # a fresh `vf new` folder: the generator has not written episode.yaml yet
            raise argparse.ArgumentTypeError(f'{p} has {gens[0]} but no episode.yaml yet: run '
                                             f'vf run {os.path.join(p, gens[0])} --until lint  (writes it)')
        raise argparse.ArgumentTypeError(f'no episode file at {p} (expected series/<series>/<ep>/episode.yaml '
                                         'or that folder)')
    return q


GPU_CMDS = ('build', 'keyframes', 'voices', 'cut', 'run', 'check')   # check: SyncNet (not with --no-sync), as MCP
_GUARD = {}


_UNREADABLE = ('a text layer value cannot be read', 'captions cannot be timed')


def _check_needs_gpu(episode):
    from .checks import needs_gpu
    return needs_gpu(episode)


def gpu_slot(cmd, episode=None, formats=None, preview=False):
    """One GPU job at a time, terminal commands included: hold the GPU job slot (vf/procid.py) for this process's life,
    or refuse (exit 2) naming the job that has it. A job's own vf commands and vf run's stages run inside their
    parent's slot (VF_SLOT_PID). A terminal command that takes the slot itself also gets the thermal guard over its
    child processes (vf/thermal.py guard_children: why children only, and how it fails closed); inside a jobwatch job
    or a parent's slot the parent's guard covers it already."""
    from . import procid
    from .status import _jobwatch
    from .ui import UsageError
    me = os.environ.get('VF_JOB_ID')
    had = 'fd' in procid._HELD
    held = procid.take_slot(dict(cmd=cmd, job=me, episode=os.path.abspath(episode) if episode else None,
                                 formats=formats, preview=preview),
                            extra=lambda: _jobwatch().busy(exclude=me))
    if held:
        raise UsageError(f"another job is running ({', '.join(held)}): one GPU job at a time. "
                         'vf wait waits for it; vf stop <id> stops it')
    if 'fd' in procid._HELD and not had and not os.environ.get('VF_JOB') and 'g' not in _GUARD:
        from . import thermal
        try:
            _GUARD['g'] = thermal.guard_children(f'vf {cmd}')
        except BaseException:
            procid.release_slot()   # refused (no sensor, guard broken): nothing ran, nothing holds the GPU
            raise


def one_job():
    """One GPU job at a time on the 8 GB card (the GUI and MCP refuse the same way). A quick check before a detached
    launch; tools/jobwatch.py decides atomically under the launch gate."""
    from .status import busy
    from .ui import UsageError
    b = busy()
    if b:
        raise UsageError(f"another job is running ({', '.join(b)}): one GPU job at a time. "
                         'vf wait waits for it; vf stop <id> stops it')


def _detach(argv):
    """`vf build|keyframes|voices|cut ... --detach`: the same command as a jobwatch job (survives the terminal, thermal
    guard on, cache-backed so `vf restart` can resume it). Arguments are checked here first, so a typo fails now."""
    rest = [x for x in argv if x != '--detach']
    a = main(rest + ['--check-only'])   # parse only: exits 2 on a bad argument
    one_job()
    epdir = os.path.dirname(os.path.abspath(a.episode))
    from .ui import cwd_args
    paths = cwd_args(rest, lambda x, new_ok: os.path.abspath(x))   # the job runs from the repo root
    name = '_'.join([rest[0], os.path.basename(os.path.dirname(epdir)), os.path.basename(epdir)])   # cmd_series_ep
    env = ['--env', 'VF_GC=0', '--env', 'PYTHONIOENCODING=utf-8'] + \
          (['--env', 'VF_ALLOW_ENCODE=1'] if '--allow-encode' in rest else []) + \
          (['--env', 'VF_WATERMARK=0'] if '--no-watermark' in rest else [])
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return subprocess.run([sys.executable, os.path.join(root, 'tools', 'jobwatch.py'), 'run', '--name', name,
                           '--resumable'] + env + ['--', sys.executable, '-m', 'vf'] +
                          paths, cwd=root).returncode


def build(path, formats, preview=False, force=False):
    formats = check_formats(formats)
    from . import gpu as _gpu
    if not _gpu.GPU:   # say it before 10+ minutes of silence (measured: demo 60 s preview = 701 s on CPU)
        print('note: no CuPy/NVIDIA GPU, so the compositor runs on the CPU: ~10.5 s of work per second of video for a '
              'preview, more for a final (vf doctor shows why)', flush=True)
    from .proc import job_guard
    mine = _register_build(path, formats, preview)
    if not os.environ.get('VF_JOB'):
        from .ui import info
        info('runs in this terminal: closing it stops the build (--detach runs it as a background job)')
    job_guard()  # every child (ffmpeg, gen steps, the gen worker) dies with this build, even on a crash
    try:
        return _build(path, formats, preview, force)
    finally:
        # the gen worker held torch + a CUDA context + 5-7 GB of parked weights in RAM for up to an hour after builds
        try:
            from .gen import bridge
            if bridge.STARTED[0]:  # only the worker this build started (another agent may be using its own)
                bridge.stop_gen()
        except Exception:
            pass
        if mine:
            _unregister_build()


def _step(i, n, name):
    """Build step marker: `--- [i/n] name` in logs (vf status shows it as the build's progress), a rule on a terminal."""
    from . import ui
    if ui.live():
        ui.CON.rule(f'[bold cyan][{i}/{n}] {name}[/]', align='left', style='cyan')
    else:
        print(f'--- [{i}/{n}] {name}', flush=True)


def _build(path, formats, preview=False, force=False):
    t_all = time.time()
    n_steps = 3 + len(formats)
    spec = S.load(path)
    memo.set_project(spec['root'])
    fps = 30 if preview else spec['fps']
    scale = 0.5 if preview else 1.0
    from .lint import report as lint_report
    lerrs = lint_report(spec, formats=())  # authoring mistakes that cause artifacts: stop before GPU time
    # (the safe-area layout check runs below for the formats being built)
    from .lint import layout as _layout   # values the layout cannot read stop here, not after voices and clips
    lerrs += [i for i in _layout(spec, formats) if i[0] == 'error' and i[2].startswith(_UNREADABLE)]
    for lvl, where, msg in lerrs[len(lerrs) - sum(1 for i in lerrs if i[2].startswith(_UNREADABLE)):]:
        print(f'  [{lvl}] {where}: {msg}')
    if lerrs and not force:
        sys.exit(f'{len(lerrs)} lint error(s): fix the episode (or rebuild with --force)')
    _step(1, n_steps, 'voices' + ('' if any(d.get('wav') or voice_of(spec, d) for d in spec['dialogue'])
                                  else ' (none in this episode: captions only)'))
    dialogue_files(spec)  # before the AI stage: lip-synced shots need the voice takes
    _step(2, n_steps, 'ai clips' + ('' if any(s.get('gen') for s in spec['shots']) else ' (none in this episode)'))
    if any(s.get('gen') for s in spec['shots']):
        from .stages import generate
        g = [s for s in spec['shots'] if s.get('gen')]
        talk = sum(bool(s['gen'].get('talk')) for s in g)
        still = sum(bool(s['gen'].get('still')) for s in g)
        print(f'plan: {len(g)} AI shot(s): {len(g) - talk - still} clip(s), {talk} talking, {still} still; cached ones '
              'return at once. Uncached: ~1-2 min per clip, ~8 min per talking shot (vf status shows progress + eta)',
              flush=True)
        t = time.time()
        n = generate(spec, formats)
        from .picks import write_keyframes
        write_keyframes(spec, spec['shots'])
        print(f'ai stage: {n} shot(s) in {time.time() - t:.1f}s (cached results return instantly)')
        takes = {s['id']: s['gen'].get('_take') for s in spec['shots'] if s.get('gen')}
        os.makedirs(os.path.join(spec['root'], 'out'), exist_ok=True)
        with open(os.path.join(spec['root'], 'out', 'clip_qc.json'), 'w', encoding='utf-8') as f:
            json.dump(takes, f, indent=1, default=str)
        from .tune import record   # out/take_history.jsonl: what vf tune learns `words:` / `reroll:` from
        record(spec)
        # what made each shot (still, seeds, prompts, kept take): `vf archive` keeps it with the episode in git
        shots = {s['id']: {k: v for k, v in s['gen'].items() if not k.startswith('_') or k in ('_image', '_last')}
                 for s in spec['shots'] if s.get('gen')}
        with open(os.path.join(spec['root'], 'out', 'shots.json'), 'w', encoding='utf-8') as f:
            json.dump(dict(shots=shots, takes=takes), f, indent=1, default=str)
    # the timeline as rendered (vf/talk.py moves cut points): `vf check` reads it instead of the yaml durations
    os.makedirs(os.path.join(spec['root'], 'out'), exist_ok=True)
    tl = os.path.join(spec['root'], 'out', 'timeline.json')
    txt = json.dumps([dict(id=s['id'], start=round(s['start'], 4), dur=round(s['dur'], 4),
                           talk=bool((s.get('gen') or {}).get('talk'))) for s in spec['shots']], indent=1)
    old = open(tl, encoding='utf-8').read() if os.path.exists(tl) else None
    if txt != old:   # rewritten only on a change: vf check skips renders older than the current timeline
        with open(tl, 'w', encoding='utf-8') as f:
            f.write(txt)
    spec['_captions'] = captions.build(spec)
    for fmt in formats:  # layout errors (text outside the safe area) stop the build before any rendering
        q = QCmod.QC(spec, fmt)
        q.layout()
        errs = [i for i in q.items if i['severity'] == 'error']
        if errs and not force:
            for it in errs:
                print(f"  QC error: {it['where']}: {it['msg']}")
            sys.exit(f'{len(errs)} layout error(s): fix the episode or rebuild with --force')
    _step(3, n_steps, 'audio mix')
    t = time.time()
    a = spec['audio']
    from . import synth
    src = lambda p: synth.resolve(p) if str(p).startswith('synth:') else S.resolve(spec, p)
    # ambience layers, never ducked. Played once from `at`: a synth bed without `dur=` lasts the episode (it was 4 s);
    # a file bed should be as long as the episode
    # music too (a 4 s synth looped with a dip at every seam); an item's own `dur:` sets a synth's length
    def syn(x, whole):   # music played from `start:` needs that much more (it was looped with a seam)
        d = x.get('dur')
        return synth.sized(x['src'], d if d is not None else
                           spec['duration'] + float(x.get('start') or 0) if whole else None)
    beds = [dict(x, src=syn(x, True)) for x in a.get('beds') or []]
    music = dict(a['music'], src=src(syn(a['music'], True))) if a.get('music') else None
    sfx = [(src(x['src']), float(x.get('at', 0)), float(x.get('gain_db', 0)))
           for x in [dict(x, src=syn(x, False)) for x in a.get('sfx', [])] + beds]
    dlg = []
    for d in spec['dialogue']:
        if d.get('_wav'):
            v = voice_of(spec, d) or {}
            dlg.append((d['_wav'], float(d['at']), float(d.get('gain_db', v.get('gain_db', 0))),
                        d.get('fx', v.get('fx'))))
    # `audio: {lufs: -18}` = own loudness target (a music-only intro at the dialogue target of -14 is too loud);
    # omitted = mix default, same cache key as before
    lk = {'target_lufs': float(a['lufs'])} if a.get('lufs') is not None else {}
    wav = audio.mix(spec['duration'], dlg, music, sfx, **lk) if (dlg or music or sfx) else None
    if dlg:   # dialogue-only stem: `vf check` judges open-mouth-without-voice against it (the music bed reads as sound)
        os.makedirs(os.path.join(spec['root'], 'out'), exist_ok=True)
        import shutil   # audio.mix is memo-cached: it picks its own output path and returns it
        shutil.copyfile(audio.mix(spec['duration'], dlg, None, []), os.path.join(spec['root'], 'out', 'dialogue_stem.wav'))
    print(f'audio {time.time() - t:.1f}s')
    outdir = os.path.join(spec['root'], 'out')
    os.makedirs(outdir, exist_ok=True)
    code = renderer_code()
    results = {}
    for fi, fmt in enumerate(formats):
        _step(4 + fi, n_steps, f'render {fmt}' + (' (preview)' if preview else ''))
        q = QCmod.QC(spec, fmt)
        q.layout()
        q.sources()
        t = time.time()
        parts, fresh = [], 0
        from . import ui
        seg = lambda i: render_segment(shot_key(spec, i, fmt), i, fmt, fps, scale, code, shot_deps(spec, i),
                                       _spec=spec, _qc=q)
        nj = render_jobs()
        with ui.progress(len(spec['shots']), f'render {fmt}') as step:
            if nj == 1:
                for i, shot in enumerate(spec['shots']):
                    before = memo.STATS['miss']
                    ts = time.time()
                    p = seg(i)
                    if memo.STATS['miss'] > before:
                        fresh += 1
                        print(f'  {fmt} {shot["id"]}: rendered {shot["dur"]:.1f}s in {time.time() - ts:.1f}s')
                    parts.append(p)
                    step(note=shot['id'])
            else:   # CPU compositing: shots render side by side (each segment is its own cached file)
                from concurrent.futures import ThreadPoolExecutor

                def timed(i):
                    ts = time.time()
                    return seg(i), time.time() - ts
                before = memo.STATS['miss']
                with ThreadPoolExecutor(nj) as ex:
                    for shot, (p, dt) in zip(spec['shots'], ex.map(timed, range(len(spec['shots'])))):
                        if dt > 0.5:   # a cache hit takes milliseconds
                            print(f'  {fmt} {shot["id"]}: rendered {shot["dur"]:.1f}s in {dt:.1f}s')
                        parts.append(p)
                        step(note=shot['id'])
                fresh = memo.STATS['miss'] - before
        items = q.report(outdir, parts)
        errs = [i for i in items if i['severity'] == 'error']
        for it in items[:12]:
            print(f"  QC {it['severity']}: {it['where']}: {it['msg']}")
        name = f"{slug(spec['title'])}_{fmt}{'_preview' if preview else ''}.mp4"
        out = os.path.join(outdir, name)
        if errs and not force:
            print(f'{fmt}: {len(errs)} QC error(s), final file NOT written: fix them or rebuild with --force')
            out = None
        else:
            concat(parts, wav, out)
            print(f'{fmt}: {len(parts)} shots ({fresh} rendered, {len(parts) - fresh} cached), '
                  f'{time.time() - t:.1f}s -> {out}')
        results[fmt] = dict(out=out, qc=items, parts=parts)
    _record_manifest(spec, results, wav, preview)
    print(f'total {time.time() - t_all:.1f}s for {spec["duration"]:.1f}s of video '
          f'(cache hits {memo.STATS["hit"]}, misses {memo.STATS["miss"]})')
    if os.environ.get('VF_GC', '1') == '1' and not any(r['out'] is None for r in results.values()):
        from .gc import collect  # regeneration cleans up after itself: superseded takes/finishes -> Recycle Bin
        try:
            collect(apply=True, quiet=True)
        except Exception as e:
            print(f'gc: skipped ({type(e).__name__}: {e})')
    return results


def runner_stages():
    from .runner import STAGES
    return STAGES


def _detachable(p):
    p.add_argument('--detach', action='store_true', help='run as a background job: survives the terminal; '
                   'follow with vf logs -f, stop with vf stop')
    p.add_argument('--check-only', action='store_true', help=argparse.SUPPRESS)


def main(argv=None):
    from . import ui
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv:
        ui.overview()
        return
    argv = ui.help_argv(argv)   # `vf help` / `vf help <any command>`
    if argv[0] in ui.OWN:   # these parse their own arguments, so `vf judge -h` shows judge's help
        from importlib import import_module
        mod, fn = ui.OWN[argv[0]]
        if argv[0] in ('archive', 'script-judge'):   # an episode folder means its episode.yaml, as everywhere else
            argv = [os.path.join(x, 'episode.yaml') if os.path.isfile(os.path.join(x, 'episode.yaml')) else x
                    for x in argv]
        rc = getattr(import_module('.' + mod, 'vf'), fn)(argv[1:])
        sys.exit(rc if isinstance(rc, int) else 0)
    if '--detach' in argv and argv[0] in ('build', 'keyframes', 'voices', 'cut'):
        sys.exit(_detach(argv))
    if argv[0] in ('-h', '--help'):
        ui.overview()
        return
    if not argv[0].startswith('-') and argv[0] not in ui.COMMANDS and argv[0] != 'clean':
        near = ui.suggest(argv[0])
        ui.fail(f"vf: no command {argv[0]!r}" + (f" - did you mean {' / '.join(near)}?" if near else ''))
        print('run vf for the list of commands')
        sys.exit(2)
    if argv[0] == 'clean':   # old name: now the same as gc (a dry run unless --apply)
        ui.warn('vf clean is now vf gc (a dry run unless --apply)')
        argv = ['gc'] + argv[1:]
    fmt = ui.help_formatter()
    ap = argparse.ArgumentParser(prog='vf', formatter_class=fmt, add_help=False, allow_abbrev=False,
                                 description='videoforge: cached local GPU pipeline for AI series episodes.')
    ap.add_argument('--version', action='version', version=f'videoforge {ui.version()}')
    sub = ap.add_subparsers(dest='cmd', required=True, metavar='<command>')

    def cmd(name):
        h, _ = ui.COMMANDS[name]
        # no abbreviations: --detach / --allow-encode / --no-watermark are also read as exact words (_detach)
        return sub.add_parser(name, help=h, description=h, epilog=ui.examples(name), formatter_class=fmt,
                              allow_abbrev=False)

    def episode(p):
        p.add_argument('episode', type=_episode_arg, help='episode.yaml, or its folder')

    def formats(p, required=True, extra=''):
        p.add_argument('--formats', type=_formats_arg, required=required, default=None, metavar='F',
                       help=f"comma list of {', '.join(S.FORMATS)} (vf formats){extra}")

    enc_help = ('let text encoders load for new or changed prompts (~20 GB free RAM). Off: a run whose prompts are '
                'not all cached stops before anything heavy loads and says so')
    wm_help = 'leave out the small corner mark (see README: Watermark)'

    b = cmd('build')
    episode(b)
    formats(b)
    b.add_argument('--preview', action='store_true', help='half size, 30 fps: a quick review render')
    b.add_argument('--force', action='store_true',
                   help='write the video even with lint, layout or QC errors (they are still printed)')
    b.add_argument('--no-cache', action='store_true', help='ignore the memo disk caches: renders, mixes, voices and every cached step are recomputed (hours if AI steps go through it; K6 clips, finished K6 clips and InfiniteTalk takes already on disk are kept)')
    b.add_argument('--no-watermark', action='store_true', help=wm_help)
    b.add_argument('--allow-encode', action='store_true', help=enc_help)
    _detachable(b)
    cmd('formats').add_argument('--json', action='store_true', help='machine-readable output')
    cmd('styles').add_argument('--json', action='store_true', help='machine-readable output')
    g = cmd('gc')
    g.add_argument('--apply', action='store_true',
                   help='move the files to the Recycle Bin (default: only list them, a dry run)')
    k = cmd('keyframes')
    episode(k)
    formats(k, extra='; clip aspect follows it: short = 9:16')
    k.add_argument('--allow-encode', action='store_true', help=enc_help)
    _detachable(k)
    pl = cmd('plan')
    episode(pl)
    formats(pl, extra='; clip aspect and render ETA follow it')
    pl.add_argument('--preview', action='store_true', help='render ETA for a preview build (half size, 30 fps)')
    pl.add_argument('--json', action='store_true', help='print the plan as JSON (plan.yaml is written either way)')
    v = cmd('voices')
    episode(v)
    _detachable(v)
    li = cmd('lint')
    li.add_argument('--json', action='store_true', help='print the findings as JSON ([{level, where, message}])')
    li.add_argument('--rewrite', action='store_true',
                    help='propose prompt rewrites (fixed table) in <episode>/out/lint_rewrites.yaml and print a diff; '
                         'episode.yaml is not changed')
    episode(li)
    ck = cmd('check')
    episode(ck)
    ck.add_argument('--video', default=None, help='one video to check (default: the newest render of each format)')
    ck.add_argument('--formats', type=_formats_arg, default=None,
                    help='formats to check (default: every format rendered in <episode>/out, the newest render of each)')
    ck.add_argument('--json', action='store_true', help='print the results as JSON (also in out/check_<fmt>.json)')
    ck.add_argument('--no-sync', action='store_true', help='skip the SyncNet lip-sync model (no GPU needed)')
    ru = cmd('run')
    ru.add_argument('target', help='<ep>_gen.py (regenerates episode.yaml), an episode.yaml, or the episode folder')
    ru.add_argument('--until', default='keyframes', choices=runner_stages(), metavar='STAGE',
                    help=f"last stage: {', '.join(runner_stages())} (default keyframes: stop for the sheet review)")
    formats(ru, required=False, extra='; needed from keyframes on')
    ru.add_argument('--allow-encode', action='store_true', help=enc_help)
    ru.add_argument('--preview', action='store_true', help='half size, 30 fps; the cut stage becomes a preview build')
    ru.add_argument('--detach', action='store_true', help='run as a background job: survives the terminal; '
                    'follow with vf logs -f, stop with vf stop')
    ru.add_argument('--no-watermark', action='store_true', help=wm_help)
    dr = cmd('doctor')
    dr.add_argument('--json', action='store_true', help='machine-readable output')
    nw = cmd('new')
    nw.add_argument('series', help='series folder name under series/ (made if new)')
    nw.add_argument('ep', help='episode folder name, e.g. ep02')
    nw.add_argument('--no', type=int, required=True, help='episode number (shown as "EPISODE 2: ...")')
    nw.add_argument('--title', required=True, help='episode title')
    nw.add_argument('--force', action='store_true', help='scaffold even next to a hand-written episode.yaml')
    cu = cmd('cut')
    episode(cu)
    formats(cu, extra='; one release file + phone copy each')
    cu.add_argument('--allow-encode', action='store_true', help=enc_help)
    _detachable(cu)
    cu.add_argument('--skip-build', action='store_true', help='join the newest renders on disk, build nothing')
    cu.add_argument('--no-check', action='store_true', help='skip vf check on the episode (not recommended)')
    cu.add_argument('--phone-mb', type=float, default=28.0, metavar='MB',
                    help='size limit of the phone copy (default 28)')
    cu.add_argument('--no-watermark', action='store_true', help=wm_help)
    sq = cmd('script-qa')
    sq.add_argument('scripts', nargs='+', help='script draft files')
    sq.add_argument('--bible', required=True, help='series bible text file (series/<name>/bible.md)')
    sq.add_argument('--ref', default=None, help='an approved script scored alongside: drafts must reach its mean')
    sq.add_argument('--json', default=None, metavar='FILE', help='also write the scores to FILE')
    sq.add_argument('--genre', default=None, help='genre the rubric names (default: series.yaml `genre:` next to the '
                    'bible, else "drama")')
    a = ap.parse_args(argv)
    if getattr(a, 'check_only', False):
        return a
    if getattr(a, 'no_watermark', False):
        os.environ['VF_WATERMARK'] = '0'   # read by vf/render.py; inherited by every child build
    if a.cmd == 'run' and a.until not in ('gen', 'lint', 'voices') and not a.formats:
        ru.error(f'--until {a.until} needs --formats (e.g. --formats short or yt,short)')
    if a.cmd == 'run' and not os.path.exists(a.target):   # before the GPU slot and the thermal guard
        ru.error(f'no such file or folder: {a.target!r} (an episode folder, episode.yaml or <ep>_gen.py)')
    if a.cmd in GPU_CMDS and not (a.cmd == 'run' and (a.detach or a.until in ('gen', 'lint'))) and \
            not (a.cmd == 'check' and (a.no_sync or not _check_needs_gpu(a.episode))):
        gpu_slot(a.cmd, getattr(a, 'episode', None) or getattr(a, 'target', None), getattr(a, 'formats', None),
                 getattr(a, 'preview', False))
    if getattr(a, 'allow_encode', False):
        os.environ['VF_ALLOW_ENCODE'] = '1'  # read by vf/gen/guard.py in every gen child and the gen worker
    if a.cmd == 'check':
        from .checks import check
        import shutil
        if a.video:
            if not os.path.isfile(a.video) or os.path.getsize(a.video) == 0:
                raise ui.UsageError(f'no such video (or an empty file): {a.video}')
            vids = [(None, a.video)]
        else:
            o = os.path.join(os.path.dirname(os.path.abspath(a.episode)), 'out')
            vids = renders(o, a.formats)
            tl = os.path.join(o, 'timeline.json')
            if not a.formats and os.path.exists(tl) and len(vids) > 1:   # every format on disk: only the ones built
                # with the current timeline (an older render of another format is checked against shots it lacks)
                now = [(f, v) for f, v in vids if os.path.getmtime(v) >= os.path.getmtime(tl) - 1]
                for f, v in vids:
                    if (f, v) not in now and now:
                        ui.warn(f'{f}: skipped, rendered before the current edit ({os.path.basename(v)}); '
                                f'vf build {a.episode} --formats {f} renders it again')
                vids = now or vids
            for fmt in (a.formats or []):
                if fmt not in dict(vids):
                    raise ui.UsageError(f'no {fmt} render under {o}: vf build {a.episode} --formats {fmt}')
            if not vids:
                raise ui.UsageError(f'nothing rendered yet under {o}: run vf build first, or pass --video <file.mp4>')
        res = []
        for fmt, v in vids:
            r = check(a.episode, v, not a.no_sync, log=(lambda s: None) if a.json else print)
            if fmt:
                c = os.path.join(os.path.dirname(v), 'check.json')
                shutil.copyfile(c, os.path.join(os.path.dirname(v), f'check_{fmt}.json'))
            res.append(dict(format=fmt, **r))
        if a.json:
            print(json.dumps(res, indent=1, default=str))
        elif len(res) > 1 or res[0]['format']:
            print('checked: ' + ', '.join(f"{r['format'] or os.path.basename(r['video'])} "
                                         f"{'PASS' if r['pass_'] else 'BLOCK'}" for r in res))
        sys.exit(0 if all(r['pass_'] for r in res) else 1)
    if a.cmd in ('run', 'doctor', 'new'):
        from . import runner
        if a.cmd == 'run':
            mine = not a.detach and _register_build(a.target, a.formats, a.preview, cmd='run')
            try:
                rc = runner.run(a.target, a.until, a.preview, a.detach, formats=a.formats)
            finally:
                if mine:
                    _unregister_build()
            sys.exit(rc)
        if a.cmd == 'doctor':
            sys.exit(runner.doctor(log=ui.doctor_line, as_json=a.json))
        sys.exit(runner.new(a.series, a.ep, a.no, a.title, force=a.force))
    if a.cmd == 'cut':
        from .cut import cut
        mine = _register_build(a.episode, a.formats, cmd='cut')
        try:
            r = cut(a.episode, a.skip_build, a.no_check, a.phone_mb, formats=a.formats)
        finally:
            if mine:
                _unregister_build()
        sys.exit(0 if r['ok'] else 1)
    if a.cmd == 'script-qa':
        from .checks import script_qa
        script_qa(a.scripts, a.bible, a.ref, out_json=a.json, genre=a.genre)
        return
    if a.cmd == 'plan':
        from .plan import run
        sys.exit(run(a.episode, a.formats, a.preview, a.json))
    if a.cmd == 'lint':
        from .lint import lint, write_rewrites
        try:
            spec = S.load(a.episode)
            items = lint(spec)
        except ValueError as e:   # the spec itself is broken: list its problems like any other lint error
            items = [('error', 'spec', p.strip()) for p in re.split(r'[;\n]', str(e).split('episode problems:')[-1]) if p.strip()]
            spec = dict(shots=[])
        if a.rewrite and spec.get('root'):   # proposals only: episode.yaml is never written
            write_rewrites(spec, log=(lambda *x: None) if a.json else print)
        if a.json:
            print(json.dumps([dict(level=l, where=w, message=m) for l, w, m in items], indent=1))
            sys.exit(1 if any(i[0] == 'error' for i in items) else 0)
        for lvl, where, msg in items:
            if ui.live():
                {'error': ui.fail, 'info': ui.info}.get(lvl, ui.warn)(f'{where}: {msg}')
            else:
                print(f'[{lvl}] {where}: {msg}')
        errs = sum(i[0] == 'error' for i in items)
        infos = sum(i[0] == 'info' for i in items)
        summary = f"{errs} error(s), {sum(i[0] == 'warn' for i in items)} warning(s)" + (f', {infos} info' if infos else '')
        if not ui.live():
            print(summary)
        elif errs:
            ui.fail(summary)
        else:
            ui.ok(summary)
            ui.next_step(f'vf keyframes {a.episode} --formats short' if any(x.get('gen') for x in spec['shots'])
                         else f'vf build {a.episode} --formats short --preview')
        sys.exit(1 if errs else 0)
    if a.cmd in ('keyframes', 'voices') and _register_build(a.episode, getattr(a, 'formats', None), cmd=a.cmd):
        import atexit   # registered like a build: vf status lists it, vf logs pid N follows it; a kill leaves the record
        atexit.register(_unregister_build)
    if a.cmd == 'keyframes':
        from .stages import keyframes, contact_sheet
        spec = S.load(a.episode)
        if not any(s.get('gen') for s in spec['shots']):
            ui.info('this episode has no AI shots (gen:), so there are no keyframes to make')
            ui.next_step(f'vf build {a.episode} --formats {",".join(a.formats)} --preview')
            return
        got = keyframes(spec, a.formats)
        out = os.path.join(spec['root'], 'out', 'keyframes_sheet.jpg')
        os.makedirs(os.path.dirname(out), exist_ok=True)
        contact_sheet([(s['id'], p) for s, p in got], out)
        from .picks import write_keyframes
        write_keyframes(spec, [s for s, _ in got])   # GUI: per-shot re-roll cards
        ui.table(['shot', 'keyframe'], [(s['id'], p) for s, p in got])
        from . import checks   # a keyframe far off its scene's colour: re-roll it now, before any clip is made
        try:
            odd = [r for r in checks.keyframe_outliers(checks.shots_of(a.episode), spec['root'],
                                                       {str(s['id']): p for s, p in got}) if not r['ok']]
        except Exception as e:   # advice only: never stops the keyframes stage
            odd = []
            ui.warn(f'keyframe colour check skipped: {e}')
        for r in odd:
            ui.warn(f"{r['shot']}: {r['detail']}")
        ui.ok(f'sheet: {out}')
        ui.next_step(f'look at the sheet; re-roll a frame with keyframe_seed:, then '
                     f'vf build {a.episode} --formats {",".join(a.formats)} --preview')
        return
    if a.cmd == 'voices':
        spec = S.load(a.episode)
        dialogue_files(spec)
        rows = captions.line_timings(spec)
        if ui.live():
            ui.table(['start', 'end', 'secs', 'who', 'line'],
                     [(f'{t0:.2f}', f'{t1:.2f}', f'{t1 - t0:.2f}', who, text) for t0, t1, text, who in rows])
            ui.next_step('set each line\'s at: from these timings, then vf keyframes')
        else:
            for (t0, t1, text, who) in rows:
                print(f'{t0:6.2f}-{t1:6.2f} ({t1 - t0:4.2f}s) {who}: {text}')
        return
    if a.cmd == 'gc':
        from .gc import collect
        sys.exit(1 if collect(apply=a.apply) == -1 else 0)
    if a.cmd == 'styles':
        from .styles import listing
        if a.json:
            print(json.dumps([dict(style=k, look=n, risk=r) for k, n, r in listing()], indent=1, default=str))
            return
        ui.table(['style', 'look', 'artifact risk (8 GB)'], [(k, name, str(risk).replace('_', ' '))
                                                             for k, name, risk in listing()])
        return
    if a.cmd == 'formats':
        if a.json:
            print(json.dumps({k: dict(width=v['W'], height=v['H'], label=v['label']) for k, v in S.FORMATS.items()}, indent=1))
            return
        ui.table(['format', 'size', 'for'], [(k, f'{v["W"]}x{v["H"]}', v['label']) for k, v in S.FORMATS.items()])
        return
    if a.no_cache:
        os.environ['VF_NO_CACHE'] = '1'
    res = build(a.episode, a.formats, a.preview, a.force)
    if res and all(r.get('out') for r in res.values()):
        ui.next_step(f'vf check {a.episode}' + ('' if a.preview else f'   then: vf cut {a.episode} --formats '
                                                                   f'{",".join(a.formats)}'))
    elif res:   # a QC gate stopped an output: exit 1, so jobwatch, MCP and vf cut do not take it as done
        ui.fail('not written: ' + ', '.join(f for f, r in res.items() if not r.get('out')))
        sys.exit(1)


if __name__ == '__main__':
    main()
