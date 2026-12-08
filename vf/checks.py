"""Post-render and script gates, run as pipeline steps (see docs/workflow.md).

    python -m vf check <episode.yaml> [--video out/x_short.mp4] [--no-sync]      post-render playback + lip-sync gates
    python -m vf script-qa <script.md ...> --bible bible.md [--ref REF.md]       script gate (local model rubric)

check:
  - luma_dip     a shot's brightness drops > 18 % within 14 frames and recovers (a "bulb stutter": viewers read
                 one as a video glitch). A shot that really wants it says `allow_dip: true`.
  - frozen       >= 6 identical frames in a row inside an AI (gen) shot (not on `allow_black` shots). Exact facts, so formulas.
  - lipsync      SyncNet (vf/gen/syncnet.py) audio-video offset of every lip-synced or talking shot: |offset| > 4 frames
                 (160 ms) or confidence < 4 fails. Calibrated on three test takes: approved -3, bad +11, fixed +2.
  - silent_mouth tools/silent_mouth.py on every talking shot of the FINAL video: the mouth open while no voice plays
                 for more than 100 ms fails (the most common lip-sync complaint; whole-clip SyncNet passed such shots).
  - props        (WARN, review) per series `check_props: [lamp, ...]` (default: none): Qwen3-VL asks per TALK shot
                 whether the prop is visible, held by a hand, or hung/standing on something; visible + neither = it may
                 float (a test take had a lamp hanging in mid-air at a character's chest). Tested on 9 test shots: caught
                 the floating one, 3 false alarms (a lamp on a wall, a lamp on a crate), so it flags for a human look:
                 out/prop_review.jpg holds a frame of every flagged shot.
  - loudness     (WARN) integrated LUFS and true peak of the whole video (ffmpeg ebur128): true peak > -1 dBTP warns.
  - colour_jump  (WARN) mean Lab colour across a cut between two shots of one scene run moves > 10 dE (est).
  - keyframe_colour (WARN) a keyframe > 8 dE from its scene's median keyframe colour (est; scenes of 3+ stills):
                 the approved still is never changed, re-roll it (`vf pick keyframe`) or restage.
                 Scene run = explicit `scene:` key, else consecutive gen shots with no card between, joined by
                 `image_from` links (docs/design/smart-harness.md).
  Shot times come from out/timeline.json (the build writes it; vf/talk.py moves cut points), else the yaml.
script-qa: Qwen3.5-9B answers a yes/no rubric about each script (vf/gen/scriptqa.py); a script must reach the mean of the
  reference script minus 0.25 (0-10 scale) to go on. Blind Opus + Sonnet critics (prompts/script_critic.md) are the second gate.
"""
import glob, json, os, subprocess, sys, tempfile
_AI = os.environ.get('VF_AI_ROOT', r'C:\videoforge-ai')  # root of the AI venvs, tools and models (docs/setup.md: Configuration)
from . import venvs as _venvs

import numpy as np
import yaml

GATES = dict(dip_drop=0.18, dip_min=6.0, dip_frames=14, frozen_run=6, frozen_diff=0.03, sync_frames=4, sync_conf=4.0,
             script_margin=0.25, silent_mouth_ms=100,
             colour_jump_de=10.0, keyframe_outlier_de=8.0)   # WARN only, estimates (calibrate on the GPU PC)
TALK_PY = _venvs.python('talk')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _series_yaml(ep_root):
    """series.yaml next to the episode folder (series/<name>/series.yaml), {} if none."""
    p = os.path.join(os.path.dirname(ep_root), 'series.yaml')
    return (yaml.safe_load(open(p, encoding='utf-8')) or {}) if os.path.exists(p) else {}


def shots_of(yaml_path):
    ep = yaml.safe_load(open(yaml_path, encoding='utf-8')) or {}
    out, t = [], 0.0
    for i, s in enumerate(ep.get('shots', [])):
        d = float(s.get('dur', 0))
        g = s.get('gen') or {}
        tr = s.get('transition')
        out.append(dict(id=str(s.get('id', f'shot{i + 1:02d}')), start=t, end=t + d, allow_black=bool(s.get('allow_black')),
                        allow_dip=bool(s.get('allow_dip')), lipsync=bool(g.get('lipsync') or g.get('talk')),
                        talk=bool(g.get('talk')), gen=bool(g), clip=bool(g) and not g.get('still'), scene=s.get('scene') or g.get('scene'),
                        image_from=g.get('image_from'), image=g.get('image'),
                        trans=float(tr.get('dur', 0) or 0) if isinstance(tr, dict) else 0.0))
        t += d
    tl = os.path.join(os.path.dirname(os.path.abspath(yaml_path)), 'out', 'timeline.json')
    if os.path.exists(tl):
        T = {str(r['id']): r for r in json.load(open(tl))}
        if set(T) == {s['id'] for s in out}:
            for s in out:
                s['start'], s['end'] = T[s['id']]['start'], T[s['id']]['start'] + T[s['id']]['dur']
    return out


from .fhash import cache_dir as _cache_dir
CHECK_CACHE = None   # None = <cache root>/check, read on every use (follows fhash.set_cache_root); tests may set a path


def _check_dir():
    """Per-shot results keyed on the shot's own frames + audio + the checker's code."""
    return CHECK_CACHE or _cache_dir('check')
# The code that produces each gate's measurement: a cached verdict is only reused while it is unchanged (2026-12-07:
# keys held the shot only, so a fixed checker kept serving its old PASS/BLOCK).
CHECKER_SRC = {'silent_mouth': ('tools/silent_mouth.py', 'tools/mouth_sync.py'),
               'syncnet': ('vf/gen/syncnet.py',),
               'props': ('vf/gen/judge.py',),
               'colour': ('vf/checks.py',)}   # colour_jump + keyframe outliers: the per-frame Lab series lives here


def _checker(gate, extra=''):
    """Short hash of the checker's source files (CRLF-proof) + `extra` (e.g. the questions asked)."""
    import hashlib
    h = hashlib.sha1(gate.encode())
    for f in CHECKER_SRC.get(gate, ()):
        try:
            h.update(open(os.path.join(ROOT, f), 'rb').read().replace(bytes([13, 10]), bytes([10])))
        except OSError:
            h.update(f'missing:{f}'.encode())
    h.update(extra.encode())
    return h.hexdigest()[:10]


def _ckey(gate, *files, code=''):
    """sha1 over the extracted shot files: an unchanged shot (same render) is never measured twice (2026-11-09: a
    cached release spent ~7 of its 10.5 min re-measuring identical talk shots). `code` = _checker(...)."""
    import hashlib
    h = hashlib.sha1((gate + ('|' + code if code else '')).encode())
    for f in files:
        with open(f, 'rb') as fh:
            for b in iter(lambda: fh.read(1 << 20), b''):
                h.update(b)
    return os.path.join(_check_dir(), f'{gate}_{h.hexdigest()[:24]}.json')


def _fkey(gate, video, start, dur, code=''):
    """Key on the DECODED frames of a segment (md5 of a small decode): stable even when a re-encode is not.
    None when the decode failed (an empty md5 gave every failing shot ONE shared key and verdict): not cached."""
    try:
        r = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{start:.3f}', '-t', f'{dur:.3f}', '-i', video, '-an',
                            '-vf', 'scale=96:-2', '-f', 'md5', '-'], capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.SubprocessError):
        return None
    md5 = r.stdout.strip().split('=')[-1].strip() if r.stdout.strip().startswith('MD5=') else ''
    if r.returncode != 0 or len(md5) < 24:
        return None
    return os.path.join(_check_dir(), f"{gate}{'_' + code if code else ''}_{md5[:24]}.json")


def _cget(path):
    if not path:
        return None
    try:
        return json.load(open(path)) if os.path.exists(path) else None
    except Exception:
        return None


def _cput(path, obj):
    if not path:
        return
    os.makedirs(_check_dir(), exist_ok=True)
    from .fhash import atomic_write_json
    atomic_write_json(path, obj, indent=None)


def silent_mouth(video, shots, log=print):
    """Open mouth without voice inside every talking shot of the final video (frame level)."""
    todo = [s for s in shots if s.get('talk')]
    out, tmp = [], tempfile.mkdtemp(prefix='vf_sm_')
    stem = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(video))), 'out', 'dialogue_stem.wav')
    stem = stem if os.path.exists(stem) else None   # the mix's music bed reads as 'sound' in every frame
    for s in todo:
        p = os.path.join(tmp, s['id'] + '.mp4')
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', f"{s['start']:.3f}", '-t', f"{s['end'] - s['start']:.3f}",
                        '-i', video, '-c:v', 'libx264', '-crf', '14'] + (['-an'] if stem else ['-c:a', 'aac']) + [p], check=True)
        args = [p]
        if stem:
            a = os.path.join(tmp, s['id'] + '.wav')
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', f"{s['start']:.3f}", '-t', f"{s['end'] - s['start']:.3f}",
                            '-i', stem, a], check=True)
            args = ['--audio', a, p]
        else:
            log('  silent_mouth: no out/dialogue_stem.wav, judging against the full mix (music hides silences)')
        ck = _ckey('silent_mouth_v1', *[x for x in args if x != '--audio'], code=_checker('silent_mouth'))
        m = _cget(ck)
        if m is None:
            r = subprocess.run([TALK_PY, os.path.join(ROOT, 'tools', 'silent_mouth.py')] + args, capture_output=True,
                               text=True, timeout=900)
            line = next((l for l in r.stdout.splitlines() if l.startswith('{')), None)
            if not line:
                out.append(dict(gate='silent_mouth', shot=s['id'], t=round(s['start'], 2), ok=False,
                                detail='unmeasured: ' + (r.stderr or '')[-200:]))
                continue
            m = json.loads(line)
            _cput(ck, m)
        else:
            log(f"  silent_mouth {s['id']}: unchanged shot, cached result")
        ms = m['worst_run_frames'] * 1000.0 / m['fps']
        out.append(dict(gate='silent_mouth', shot=s['id'], t=round(s['start'], 2), ok=ms <= GATES['silent_mouth_ms'],
                        worst_ms=round(ms), runs=m['open_silent_runs'],
                        detail=f"mouth open without voice for {ms:.0f} ms at worst"))
    return out


def _series(video):
    """Per-frame mean luma + a 54x96 blurred grey copy. ffmpeg decodes and shrinks to 108x192 grey itself (NVDEC when
    available): ~4x faster than decoding full 1080x1920 frames into Python (2026-11-09)."""
    import cv2
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    cap.release()
    W, H = 108, 192
    raw = None
    for hw in (['-hwaccel', 'cuda'], []):
        r = subprocess.run(['ffmpeg', '-v', 'error'] + hw + ['-i', video, '-an', '-vf', f'scale={W}:{H}:flags=area,format=gray',
                            '-f', 'rawvideo', '-'], capture_output=True)
        if r.returncode == 0 and r.stdout:
            raw = r.stdout
            break
    fr = np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(np.float32)
    luma = fr.mean((1, 2))
    low = np.array([cv2.GaussianBlur(cv2.resize(g, (54, 96), interpolation=cv2.INTER_AREA), (0, 0), 1.0) for g in fr])
    return fps, luma, low


def playback(video, shots):
    """-> list of dict(gate, shot, t, detail) for luma dips and frozen runs inside shots."""
    fps, L, G = _series(video)
    flags = []
    d = np.abs(np.diff(G, axis=0)).mean((1, 2)) if len(G) > 1 else np.zeros(0)
    # the dip window is a time (GATES counts 60 fps frames): at 30 fps 14 frames spanned a whole text swap on a card
    dw, bw = max(2, round(GATES['dip_frames'] * fps / 60)), max(2, round(6 * fps / 60))
    for s in shots:
        a, b = int(round((s['start'] + 0.1) * fps)), int(round((s['end'] - 0.1) * fps))
        b = min(b, len(L))
        if b - a < 30:
            continue
        if not (s['allow_black'] or s['allow_dip']):
            # the shot's own transition in (a requested dip / fade) is not a defect: scan after it
            i = max(a, int(round((s['start'] + s.get('trans', 0) + 0.1) * fps))) + bw
            while i < b - dw - 1:
                base = float(np.median(L[i - bw:i]))
                if base > 3:
                    w = L[i:i + dw]
                    k = int(np.argmin(w))
                    after = L[min(i + dw, b - 1)]
                    # dip_min (levels of 255): on a near-black card a title swap is a large share of a tiny mean
                    if w[k] < (1 - GATES['dip_drop']) * base and base - w[k] >= GATES['dip_min'] \
                            and abs(after - base) < 0.12 * base:
                        flags.append(dict(gate='luma_dip', shot=s['id'], t=round(i / fps, 2),
                                          detail=f'brightness {base:.1f} -> {w[k]:.1f} ({(1 - w[k] / base) * 100:.0f} % dip) '
                                                 'and back (a dip the shot wants: `allow_dip: true` on the shot)'))
                        i += dw
                        continue
                i += 1
        if s.get('clip', s['gen']) and not s['allow_black']:   # a still or card shot holds its picture on purpose: only AI clips freeze
            run = 0
            for i in range(a, min(b, len(d))):
                run = run + 1 if d[i] < GATES['frozen_diff'] else 0
                if run == GATES['frozen_run']:
                    flags.append(dict(gate='frozen', shot=s['id'], t=round((i - run + 1) / fps, 2),
                                      detail=f'{GATES["frozen_run"]}+ identical frames in a row'))
    return flags


def sync(video, shots, log=print):
    """SyncNet offset per lip-synced shot -> list of dict(gate, shot, t, detail, ok)."""
    todo = [s for s in shots if s['lipsync']]
    if not todo:
        return []
    from .gen.bridge import run_gen
    ff = 'ffmpeg'
    jobs, tmp = [], tempfile.mkdtemp(prefix='vf_check_')
    for s in todo:
        p = os.path.join(tmp, s['id'] + '.mp4')
        subprocess.run([ff, '-v', 'error', '-y', '-ss', f"{s['start']:.3f}", '-t', f"{s['end'] - s['start']:.3f}", '-i', video,
                        '-c:v', 'libx264', '-crf', '14', '-c:a', 'aac', p], check=True)
        jobs.append(dict(video=p))
    code = _checker('syncnet')
    keys = [_ckey('syncnet_v1', j['video'], code=code) for j in jobs]
    res = [_cget(k) for k in keys]
    miss = [i for i, r in enumerate(res) if r is None]
    log(f'[check] SyncNet on {len(jobs)} lip-synced shot(s) ({len(jobs) - len(miss)} unchanged, cached)')
    if miss:
        got = run_gen('syncnet', [jobs[i] for i in miss], persistent=False, check=False, timeout=1800)
        for i, r in zip(miss, got):
            res[i] = r
            if r.get('ok'):
                _cput(keys[i], r)
    out = []
    for s, r in zip(todo, res):
        if not r.get('ok'):
            out.append(dict(gate='lipsync', shot=s['id'], t=round(s['start'], 2), ok=False,
                            detail='unmeasured: ' + str(r.get('error'))))
            continue
        bad = abs(r['offset']) > GATES['sync_frames'] or r['conf'] < GATES['sync_conf']
        out.append(dict(gate='lipsync', shot=s['id'], t=round(s['start'], 2), ok=not bad, offset_frames=r['offset'],
                        conf=round(r['conf'], 2),
                        detail=f"mouth {'lags' if r['offset'] > 0 else 'leads'} the voice by {abs(r['offset']) * 40} ms, "
                               f"confidence {r['conf']:.1f}"))
    return out


def props(video, shots, names, out_dir, log=print):
    """Floating-prop review: [dict(gate, shot, t, detail, ok)], ok=False means 'look at it' (a WARN, never a block)."""
    from .gen.bridge import run_gen
    # talk shots only: their hands are out of frame, so that is where props float. On every shot the judge counted
    # street lamp posts as lanterns (9 false alarms, 2026-11-09)
    todo = [s for s in shots if s.get('talk') and s['end'] - s['start'] > 0.4]
    tmp = tempfile.mkdtemp(prefix='vf_props_')
    jobs = []
    for s in todo:
        p = os.path.join(tmp, s['id'] + '.mp4')
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', f"{s['start'] + 0.05:.3f}",
                        '-t', f"{max(0.4, s['end'] - s['start'] - 0.1):.3f}", '-i', video, '-an', '-vf', 'scale=540:-2',
                        '-c:v', 'libx264', '-crf', '20', p], check=True)
        qs = []
        for n in names:
            qs += [dict(q=f'Is a {n} visible in the frames?', expect='no'),
                   dict(q=f'Is a hand gripping the handle or body of the {n}?', expect='yes'),
                   dict(q=f'Is the {n} hanging from a hook or bracket on a wall, or standing on a surface?', expect='yes')]
        jobs.append(dict(clip=p, questions=qs, frames=8, describe=False))
    code = _checker('props', json.dumps([j['questions'] for j in jobs[:1]] + [names], sort_keys=True))
    keys = [_fkey('props_v1_' + '-'.join(names), video, s['start'] + 0.05, max(0.4, s['end'] - s['start'] - 0.1),
                  code=code) for s in todo]
    res = [_cget(k) for k in keys]
    miss = [i for i, r in enumerate(res) if r is None]
    log(f'[check] prop review ({", ".join(names)}) on {len(jobs)} shot(s) ({len(jobs) - len(miss)} unchanged, cached)')
    if miss:
        from .gpulock import gpu_lock
        with gpu_lock('vf check props'):   # the vision judge on the GPU: one heavy model process at a time
            got = run_gen('judge', [jobs[i] for i in miss], check=False)
        for i, r in zip(miss, got):
            res[i] = r
            if r.get('ok'):
                _cput(keys[i], r)
    out, sheet = [], []
    for s, r, j in zip(todo, res, jobs):
        if not r.get('ok'):
            continue
        A = [a['p_yes'] for a in r['answers']]
        for k, n in enumerate(names):
            vis, held, sup = A[3 * k:3 * k + 3]
            if vis >= 0.5:
                bad = held < 0.5 and sup < 0.5
                out.append(dict(gate='props', shot=s['id'], t=round(s['start'], 2), ok=not bad, warn=True,
                                detail=f"{n} visible ({vis:.2f}), held {held:.2f}, hung/standing {sup:.2f}"
                                       + (' -> may FLOAT: look at out/prop_review.jpg' if bad else '')))
                if bad:
                    sheet.append((s['id'], j['clip']))
    if sheet:
        ims = []
        for sid, clip in sheet:
            f = os.path.join(tmp, sid + '.png')
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', '0.6', '-i', clip, '-frames:v', '1', '-vf', 'scale=270:-2', f])
            if os.path.exists(f):
                ims.append(f)
        if ims:
            args = sum([['-i', f] for f in ims], [])
            fc = ['-filter_complex', f'hstack=inputs={len(ims)}'] if len(ims) > 1 else []
            subprocess.run(['ffmpeg', '-v', 'error', '-y'] + args + fc + [os.path.join(out_dir, 'prop_review.jpg')])
    return out


def loudness(video):
    """Integrated loudness + true peak of the whole video (a WARN gate: true peak above -1 dBTP)."""
    import re
    r = subprocess.run(['ffmpeg', '-hide_banner', '-nostats', '-i', video, '-af', 'ebur128=peak=true', '-f', 'null', '-'],
                       capture_output=True, text=True, encoding='utf-8', errors='replace').stderr
    tail = r[r.rfind('Summary:'):]
    I = re.search(r'I:\s+(-?[\d.]+) LUFS', tail)
    P = re.search(r'Peak:\s+(-?[\d.]+|-inf) dBFS', tail)
    lufs = float(I.group(1)) if I else None
    peak = float(P.group(1)) if P and P.group(1) != '-inf' else None
    ok = peak is None or peak <= -1.0
    return dict(gate='loudness', shot='(all)', t=0.0, ok=ok, warn=True, lufs=lufs, true_peak=peak,
                detail=f'{lufs} LUFS, true peak {peak} dBTP' + ('' if ok else ' (> -1 dBTP)'))


def scenes(shots):
    """{shot id: scene key} for the gen shots. An explicit `scene:` (shot or gen) wins; the other gen shots are
    joined with their neighbours when no card (non-gen shot) or explicit-scene shot sits between, and with the shot
    their `image_from` names."""
    par = {}

    def root(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    gen = [s for s in shots if s.get('gen')]
    for s in gen:
        par[s['id']] = s['id']
    explicit = {s['id']: str(s.get('scene') or (s['gen'] if isinstance(s['gen'], dict) else {}).get('scene') or '')
                for s in gen}
    prev = None
    for s in shots:
        sid = s.get('id')
        if not s.get('gen') or explicit[sid]:
            prev = None
            continue
        if prev:
            par[root(sid)] = root(prev)
        prev = sid
    for s in gen:
        src = s.get('image_from') or (s['gen'] if isinstance(s['gen'], dict) else {}).get('image_from')
        src = None if src is None else str(src)   # shot ids are strings (shots_of); a yaml `image_from: 3` is an int
        if src in par and not explicit[s['id']] and not explicit[src]:
            par[root(s['id'])] = root(src)
    return {sid: ('scene:' + explicit[sid]) if explicit[sid] else 'run:' + root(sid) for sid in par}


def _lab_mean(bgr):
    import cv2
    return cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB).reshape(-1, 3).mean(0)


def _colour_series(video):
    """(fps, per-frame Lab mean [n, 3]) of a render at 96x96 (a colour mean needs no detail). Cached on the file's
    content + this checker's code."""
    import cv2
    ck = _ckey('colour_v1', video, code=_checker('colour'))
    got = _cget(ck)
    if got:
        return got['fps'], np.asarray(got['lab'], float)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    cap.release()
    r = subprocess.run(['ffmpeg', '-v', 'error', '-i', video, '-an', '-vf', 'scale=96:96:flags=area', '-pix_fmt', 'bgr24',
                        '-f', 'rawvideo', '-'], capture_output=True)
    fr = np.frombuffer(r.stdout, np.uint8)
    fr = fr[:len(fr) // (96 * 96 * 3) * 96 * 96 * 3].reshape(-1, 96, 96, 3)
    lab = np.array([_lab_mean(f) for f in fr]).reshape(-1, 3)
    if r.returncode == 0 and len(lab):
        _cput(ck, dict(fps=fps, lab=lab.round(3).tolist()))
    return fps, lab


def colour(video, shots, root=None):
    """colour_jump (WARN): Lab mean of the last 0.3 s of a shot vs the first 0.3 s of the next one, for adjacent shots
    of one scene run (outside any transition). -> [dict(gate, shot, t, ok, warn, de, detail)]"""
    sc = scenes(shots)
    pairs = [(a, b) for a, b in zip(shots, shots[1:]) if a['id'] in sc and sc.get(b['id']) == sc[a['id']]]
    if not pairs:
        return []
    fps, lab = _colour_series(video)
    out = []
    for a, b in pairs:
        m = 0.1 + b.get('trans', 0.0)
        ia = (int(round((a['end'] - m - 0.3) * fps)), int(round((a['end'] - m) * fps)))
        ib = (int(round((b['start'] + m) * fps)), int(round((b['start'] + m + 0.3) * fps)))
        if ia[0] < int(a['start'] * fps) or ib[1] > min(len(lab), int(b['end'] * fps)) or ia[1] <= ia[0]:
            continue
        de = float(np.linalg.norm(np.median(lab[ia[0]:ia[1]], 0) - np.median(lab[ib[0]:ib[1]], 0)))
        ok = de <= GATES['colour_jump_de']
        out.append(dict(gate='colour_jump', shot=b['id'], t=round(b['start'], 2), ok=ok, warn=True, de=round(de, 2),
                        detail=f"colour across the cut from {a['id']}: dE {de:.1f}"
                               + ('' if ok else f" (> {GATES['colour_jump_de']:g}, same scene: grade or re-roll)")))
    return out


def _next_reroll(root, sid):
    """the keyframe re-roll count that makes new stills: one more than picks.yaml `keyframes:` holds"""
    try:
        from .picks import section
        return int(section(root, 'keyframes').get(str(sid)) or 0) + 1
    except Exception:
        return 1


def keyframe_outliers(shots, root, images=None):
    """keyframe_colour (WARN): per scene of 3+ different keyframes, each keyframe's Lab mean vs the scene median.
    Keyframes from `images` ({shot id: path}, vf keyframes), else out/shots.json (`_image`), else `gen.image`."""
    import cv2
    p = os.path.join(root, 'out', 'shots.json')
    made = {}
    try:
        made = (json.load(open(p, encoding='utf-8')) or {}).get('shots') or {} if os.path.exists(p) else {}
    except Exception:
        pass
    sc = scenes(shots)
    groups = {}
    for s in shots:
        if s['id'] not in sc:
            continue
        img = (images or {}).get(s['id']) or (made.get(s['id']) or {}).get('_image') or s.get('image')
        if img and not os.path.isabs(img):
            img = os.path.join(root, img)
        im = cv2.imread(img) if img and os.path.exists(img) else None
        if im is None:
            continue
        lab = _lab_mean(cv2.resize(im, (96, 96), interpolation=cv2.INTER_AREA))
        groups.setdefault(sc[s['id']], {})[os.path.abspath(img)] = (s, lab)
    out = []
    for g in groups.values():
        if len(g) < 3:
            continue
        med = np.median([lab for _, lab in g.values()], 0)
        for s, lab in g.values():
            de = float(np.linalg.norm(lab - med))
            ok = de <= GATES['keyframe_outlier_de']
            out.append(dict(gate='keyframe_colour', shot=s['id'], t=round(s['start'], 2), ok=ok, warn=True,
                            de=round(de, 2), detail=f'keyframe dE {de:.1f} from its scene median' + (
                                '' if ok else f" (> {GATES['keyframe_outlier_de']:g}): re-roll it with "
                                f"`vf pick {root} keyframe {s['id']} {_next_reroll(root, s['id'])}` or restage")))
    return out


def needs_gpu(yaml_path):
    """True when vf check runs a GPU model: a lip-synced or talking shot (SyncNet, silent mouths) or series
    check_props. An episode that does not load counts as True, so check itself reports the problem."""
    try:
        return any(s['lipsync'] for s in shots_of(yaml_path)) or \
            bool(_series_yaml(os.path.dirname(os.path.abspath(yaml_path))).get('check_props'))
    except Exception:
        return True


def check(yaml_path, video=None, do_sync=True, log=print):
    root = os.path.dirname(os.path.abspath(yaml_path))
    if not video:
        c = [p for p in glob.glob(os.path.join(glob.escape(root), 'out', '*.mp4')) if 'phone' not in p]
        if not c:
            from .ui import UsageError
            raise UsageError(f'nothing rendered yet under {os.path.join(root, "out")}: run vf build first, '
                             'or pass --video <file.mp4>')
        video = max(c, key=os.path.getmtime)
    shots = shots_of(yaml_path)
    flags = playback(video, shots)
    syncs = (sync(video, shots, log) + silent_mouth(video, shots, log)) if do_sync else []
    os.makedirs(os.path.join(root, 'out'), exist_ok=True)
    names = (_series_yaml(root).get('check_props') or []) if do_sync else []
    warns = (props(video, shots, names, os.path.join(root, 'out'), log) if names else []) + [loudness(video)]
    try:   # report only: a colour measurement never blocks and never stops the check
        warns += colour(video, shots, root) + keyframe_outliers(shots, root)
    except Exception as e:
        log(f'  colour checks skipped: {type(e).__name__}: {e}')
    log(f'[check] {os.path.basename(video)}: {len(shots)} shots')
    for f in flags:
        log(f"  FAIL {f['gate']:9s} {f['shot']:14s} {f['t']:6.2f}s  {f['detail']}")
    for s in syncs:
        log(f"  {'ok  ' if s['ok'] else 'FAIL'} {s['gate']:9s} {s['shot']:14s} {s['t']:6.2f}s  {s['detail']}")
    for s in warns:
        log(f"  {'ok  ' if s['ok'] else 'WARN'} {s['gate']:9s} {s['shot']:14s} {s['t']:6.2f}s  {s['detail']}")
    fails = len(flags) + sum(not s['ok'] for s in syncs)
    nw = sum(not s['ok'] for s in warns)
    log(f"[check] {'PASS' if not fails else 'BLOCK'}: {fails} failing check(s), {nw} warning(s) to review")
    res = dict(video=video, pass_=not fails, playback=flags, sync=syncs, review=warns, gates=GATES)
    json.dump(res, open(os.path.join(root, 'out', 'check.json'), 'w'), indent=1)
    return res


def script_qa(files, bible, ref=None, log=print, out_json=None, genre=None):
    """Score script files (and an optional reference script scored in the same run). -> list of result dicts.
    genre: named in the rubric; default the `genre:` of the series.yaml next to the bible (vf/styles.py genre_for)."""
    from .gen.bridge import run_gen
    bible_txt = open(bible, encoding='utf-8').read()
    paths = ([ref] if ref else []) + [f for f in files if f != ref]
    from .styles import genre_for
    genre = genre or genre_for(bible)
    jobs = [dict(script=open(p, encoding='utf-8').read(), bible=bible_txt, label=os.path.basename(p), genre=genre)
            for p in paths]
    res = run_gen('scriptqa', jobs, persistent=False, check=False, timeout=3600)
    ok = [r for r in res if r.get('ok')]
    for r in res:
        if not r.get('ok'):
            log(f"{r.get('label')}: ERROR {r.get('error')}")
    if not ok:
        raise SystemExit('script scoring failed')
    keys = list(ok[0]['scores'])
    log('script                         ' + ' '.join(f'{k[:7]:>7s}' for k in keys) + '   mean/10  words  spoken s')
    mean = lambda r: 10 * sum(r['scores'].values()) / len(r['scores'])
    base = mean(ok[0]) if ref else None
    for r in ok:
        flag = ''
        if ref and r['label'] != os.path.basename(ref):
            flag = '  PASS' if mean(r) >= base - GATES['script_margin'] else '  BLOCK (below the reference)'
        timing = ''
        if r.get('shots_s') and not (54.0 <= r["shots_s"] <= 120.0 and r['last_line'] <= r['shots_s']):
            timing = f"  TIMING: shots add up to {r['shots_s']} s, last line at {r['last_line']} s (want 54-120 s, last line inside)"
        log(f"{r['label'][:30]:30s} " + ' '.join(f"{r['scores'][k]:7.2f}" for k in keys) +
            f"   {mean(r):6.2f}  {r['words']:5d}  {r['spoken_s']:6.1f}{flag}{timing}")
    for r in ok:
        log(f"\n[{r['label']}] editor notes: " + (r['notes'] or '').replace('\n', ' '))
    if out_json:
        json.dump(res, open(out_json, 'w'), indent=1)
    return res
