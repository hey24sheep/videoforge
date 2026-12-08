"""Episode linter: catches the authoring mistakes that make small video models produce artifacts, BEFORE any GPU
time is spent. Run by `python -m vf lint <episode>` and at the start of every build (errors stop the build).

Each rule comes from a real defect seen in test episodes:
  smoke from nowhere      motion asks for smoke/steam with no source in the keyframe
  dry face in rain        motion asks for water running on a face the keyframe shows dry
  receiver teleports      motion asks a hand to lift/hand over/pick up an object (5B models teleport props)
  bad walking             gait verbs: legs skate and blur at 480p
  wobbling structures    camera moves written into the motion prompt: the model moves the camera and structures
                          wobble; camera moves belong in `camera:` (made exactly by the compositor); with a
                          `camera:` move as well, the message says the move is doubled
  frozen tail             the shot needs more clip time than the model makes (5 s)
  off-centre title        title-card text not at x 0.5 (0.47 is the captions' Shorts safe-zone centre)
  floating prop           a talk shot keeps the hands out of frame, so a hand-held prop named in its
                          keyframe ("lamp glow below his face") hangs in mid-air
  in-scene text layer     a `text` layer with in_scene: true reads as pasted on top: use `gen.ink`

Shot doctor (docs/design/smart-harness.md section 6; level 'info' = a cost or quality note, never blocks):
  text on screen          sign / letter / label / "reads ..." in a prompt: small models draw garbled lettering
  crowd                   a crowd or >= 3 people: identity drift and people popping in
  two cast members        two cast-sheet characters in one keyframe: the cast lock holds one face well
  profile / back of head  a cast member in profile or from behind: the face score (SFace) is unreliable
  transform               turns into / morphs / becomes: the model smears between the two states
  flicker light           flicker / strobe / lightning without `allow_dip: true`: `vf check` BLOCKs the dip
  clip too short          less clip time than the engine's minimum useful clip (k6 skips 4 frames, then the window)
  last_image ignored      `last_image` on a k6-path engine that cannot pin an end frame
  fastwan on CPU (info)   ~2.5 min per 2 s of clip without an NVIDIA GPU
  face close-up (info)    a face close-up at the default K6 size: `hires: true` keeps the eyes and lips sharp
`vf lint --rewrite` writes out/lint_rewrites.yaml: prompt rewrites from the fixed table REWRITES (never the episode).
"""
import glob, os, re

GAIT = r"\b(walk(s|ing)?|strid(e|es|ing)|run(s|ning)?|jog(s|ging)?|step(s|ping)? (forward|toward|out|into)|march(es|ing)?)\b"
NOT_GAIT_SUBJECTS = {'rain', 'water', 'drop', 'droplet', 'drops', 'condensation', 'tear', 'tears', 'it', 'cord', 'light',
                     'shadow', 'shadows', 'river', 'stream', 'blood', 'ink', 'wax', 'clock', 'beam', 'line', 'that'}
HAND_ACTIONS = (r"\b(lift(s|ing)?|pick(s|ing)? up|hand(s|ing)? (it |him |her )?over|put(s|ting)? down|hang(s|ing)? up|"
                r"rais(es|ing) .{0,20}to (his|her) ear|open(s|ing)? the (door|drawer|case)|turn(s|ing)? around|"
                r"reach(es|ing)? (for|out)|grab(s|bing)?|throw(s|ing)?|take(s)? off|put(s|ting)? on)\b")
CAMERA_WORDS = (r"\b(push(es|ing)?[- ]in|pull(s|ing)?[- ](out|back)|dolly|pan(s|ning)?|tilt(s|ing)?|zoom(s|ing)?|"
                r"track(s|ing)? (shot|alongside|behind)|crane|orbit(s|ing)?|the camera (follows|moves|circles|"
                r"pushes|pulls|rises|drifts|tracks))\b")
SMOKE = r"\b(smoke|smoking|steam|vapou?r)\b"
SMOKE_SOURCE = r"\b(cigarette|cigar|pipe|ashtray|chimney|fire|candle|kettle|manhole|vent|exhaust|incense|steam)\b"
WET_FACE = r"\b(water|rain(water)?|drops?|droplets) (runs?|running|streams?|streaming|drips?|dripping|trickles?) (down|over|across) (his|her|the) (face|cheeks?|skin)\b"
WET_WORDS = r"\b(wet|soaked|drenched|dripping|rain-?(soaked|streaked|beaded)|beads? of (rain|water))\b"
HELD = (r"\b(lantern|oil lamp|torch|flashlight|cup|mug|bottle|cigarette|cigar|pipe|handset|phone|gun|pistol|badge|"
        r"tie clip|photo(graph)?|letter|keys?)\b")
_NEG = ('no', 'not', 'without', 'empty', 'nobody', 'never')
TEXT = (r"\b(signs?|signboard|signpost|newspapers?|headlines?|letters?|label(s|led)?|posters?|banners?|placards?|"
        r"inscriptions?|inscribed|engraved (words|letters|name)|graffiti|handwrit\w*|written|lettering|"
        r"(screen|sign|note|page|label|it|that|which) (reads|says|shows the words)|(reads|says|reading|saying) [\"“])\b")
CROWD = (r"\b(crowd(s|ed)?|throngs?|a group of|audience|mob|bystanders|passers-?by|"
         r"(three|four|five|six|seven|eight|nine|ten|several|many|dozens of|hundreds of|a few|[3-9]|\d\d+) "
         r"(people|men|women|figures|faces|children|kids|soldiers|guests|friends|strangers|villagers|workers|officers|persons))\b")
PROFILE = (r"\b(in profile|side profile|profile view|(seen |shot )?from behind|back of (his|her|their|the) head|"
           r"(his|her|their) back (is )?(turned )?to (the )?(camera|viewer|us)|back to (the )?camera|"
           r"fac(es|ing) away|turned away|over[- ]the[- ]shoulder)\b")
TRANSFORM = r"\b(turn(s|ing)? into|morph(s|ing|ed)?|transform(s|ing)?|becom(es|ing)|shape-?shift\w*|(dissolv|melt)(es|s|ing) into)\b"
FLICKER = r"\b(flicker(s|ing)?|strob(e|es|ing)|lightning|(lights?|bulbs?|neon|lamps?) (flash|blink|sputter)\w*)\b"
FACE_CU = r"\b(extreme )?close[- ]?up\b"
FACE_WORDS = r"\b(face|faces|eyes|lips|mouth|portrait)\b|close[- ]?up of \{\w+\}(?!'s)"
MIN_CLIP_S = 1.0   # k6 path: 4 skipped start frames + the QC window; shorter clip time is mostly start-of-clip (est)
MOUTH = r"\b(speak(s|ing)?|talk(s|ing)?|say(s|ing)?|whisper(s|ing)?|shout(s|ing)?|mouth(s|ing)?|jaw (tightens|moves|works))\b"


def _is_gait(text, mm):
    """A GAIT match is a gait unless its subject is rain, water, light... ("rain runs down the glass") or it is
    negated ("does not walk")."""
    prev = re.findall(r'[a-z]+', text[:mm.start()].lower())[-2:] or ['']
    return prev[-1] not in NOT_GAIT_SUBJECTS and 'not' not in prev and "doesn't" not in prev


def _shot_lines(spec, s):
    t0, t1 = s['start'], s['start'] + s['dur']
    return [d for d in spec.get('dialogue', []) if t0 - 0.2 < float(d.get('at', 0)) < t1]


def _engine_rules(spec, s, g):
    """`gen.engine` must be a registered engine (vf/engines.py; a typo used to fall back to K6 silently) and only
    acts on the k6 profile; `gen.lipsync.line` must be the start of a dialogue line."""
    from . import engines
    out, sid = [], s['id']
    m = dict(spec.get('gen') or {}, **g)  # episode/series gen defaults apply to every shot (stages._apply_defaults)
    if not (m.get('profile') or m.get('engine') or (spec.get('models') or {}).get('video_profile') or g.get('talk')
            or g.get('still')):
        from .stages import profile_of
        out.append(('info', sid, f"no `profile:` / `engine:`: this shot runs profile {profile_of(spec, m)!r} "
                                 "(Wan2.2); `engine: k6` puts it on the K6 path (finishing, lip-sync, ink stamps)"))
    if m.get('engine'):
        try:
            engines.get(m['engine'])
        except ValueError as e:
            out.append(('error', sid, str(e)))
        else:
            from .stages import profile_of
            prof = profile_of(spec, m)   # an engine implies profile k6 unless `profile:` says otherwise
            if prof != 'k6' and m['engine'] != engines.DEFAULT:
                out.append(('warn', sid, f"engine {m['engine']!r} only acts with `profile: k6`; this shot sets "
                                         f"profile {prof!r}, so it is ignored"))
    out += _gen_input_rules(spec, s, g, m)
    from .stages import profile_of
    from .inktext import baked
    notes = g.get('ink') if isinstance(g.get('ink'), list) else [g.get('ink')]
    is_baked = bool(g.get('ink')) and all(isinstance(n, dict) for n in notes) and baked(g['ink'])
    k6only = [k for k in ('lipsync', 'ink', 'stamp', 'erase', 'retex', 'face_tone') if g.get(k)
              and not (k == 'ink' and is_baked)]   # baked ink: every profile
    if is_baked and not (g.get('image') or g.get('keyframe') or g.get('image_from')):
        out.append(('error', sid, '`ink` with `bake: true` is drawn into the first frame: a text-to-video shot has '
                                  'none (give `image:` / `keyframe:`, or drop `bake` to stamp it onto the clip)'))
    if g.get('still'):   # stills get no clip and no finishing: only ink is drawn into the still
        for k in [k for k in k6only if k != 'ink'] + (['lock'] if g.get('lock') else []):
            out.append(('error', sid, f'`{k}` acts on a generated clip; a `still: true` shot has none'))
    elif k6only and not g.get('talk') and profile_of(spec, m) != 'k6':
        out.append(('error', sid, f"{', '.join('`%s`' % k for k in k6only)} only act on K6-path shots; this shot "
                                  f"runs profile {profile_of(spec, m)!r}: add `engine: k6` (or `profile: k6`)"))
    from .spec import line_for
    ls = g.get('lipsync')
    if isinstance(ls, dict):
        pre = ls.get('line')
        if pre is None or line_for(spec, s, pre) is None:
            out.append(('error', sid, f'gen.lipsync.line {pre!r} is not the start of any dialogue line'))
        elif not _voiced(spec, line_for(spec, s, pre)):
            out.append(('error', sid, _unvoiced('lipsync', pre, line_for(spec, s, pre))))
        eng = ls.get('engine', 'musetalk')
        if eng not in ('musetalk', 'latentsync'):   # k6 runs MuseTalk for any other value, keyed as neither
            out.append(('error', sid, f'gen.lipsync.engine {eng!r} is unknown (musetalk, latentsync)'))
        elif eng == 'latentsync' and ls.get('late'):
            out.append(('error', sid, 'gen.lipsync.late runs MuseTalk only: drop `late` or use engine: musetalk'))
    if g.get('lip_sync') and not ls and not g.get('talk'):
        out.append(('warn', sid, '`lip_sync: true` is only a QC hint: it does not lip-sync. Use '
                                 '`lipsync: {line: ...}` (or a `talk:` shot) to move the mouth to the voice'))
    tk = g.get('talk')
    if isinstance(tk, dict):
        want = tk.get('line')
        for pre in (want if isinstance(want, list) else [want]):
            if pre is None or line_for(spec, s, pre) is None:
                out.append(('error', sid, f'gen.talk.line {pre!r} is not the start of any dialogue line'))
            elif not _voiced(spec, line_for(spec, s, pre)):
                out.append(('error', sid, _unvoiced('talk', pre, line_for(spec, s, pre))))
    return out


def _source_keyframe(spec, s):
    """The keyframe text an `image_from:` chain ends at ('' when it ends at a supplied image)."""
    by, seen, g = {str(x['id']): x for x in spec['shots']}, {str(s['id'])}, s.get('gen') or {}
    while g.get('image_from') is not None and str(g['image_from']) in by and str(g['image_from']) not in seen:
        seen.add(str(g['image_from']))
        g = by[str(g['image_from'])].get('gen') or {}
        if g.get('keyframe') or g.get('image'):
            break
    return str(g.get('keyframe') or '')


def _voiced(spec, d):
    """A dialogue line that gets audio: a recorded `wav:` or a speaker with an entry in `voices:`."""
    return bool(d.get('wav')) or (spec.get('voices') or {}).get(d.get('who')) is not None


def _unvoiced(k, pre, d):
    return (f'gen.{k}.line {pre!r}: the line has no voice to sync to (who: {d.get("who")!r} is not in `voices:` and '
            'it has no `wav:`); names are case-sensitive')


def _gen_input_rules(spec, s, g, m):
    """What a gen shot starts from: an `image:` / `last_image:` that exists, an `image_from:` naming a gen shot with a
    keyframe or image, and some first frame at all unless the engine makes video from text (fastwan). Each failed
    only after voices and keyframes (and talk shots) had run."""
    from . import engines
    from .spec import resolve
    from .stages import profile_of
    out, sid = [], s['id']
    if 'last_keyframe' in g:   # documented once, never read: the clip silently had no end frame
        out.append(('error', sid, '`last_keyframe` is not supported: give the end frame as `last_image: <file>`'))
    for k in ('image', 'last_image'):
        v = g.get(k)
        if isinstance(v, str) and v != 'same' and spec.get('root') and not os.path.exists(resolve(spec, v)):
            out.append(('error', sid, f'gen.{k}: missing file {v}'))
    src = g.get('image_from')
    if src is not None:
        by, seen, cur = {str(x['id']): x for x in spec['shots']}, {str(sid)}, str(src)
        og = {}
        while cur in by and cur not in seen:   # follow a chain a -> b -> c to the shot that has a frame
            seen.add(cur)
            og = by[cur].get('gen') or {}
            if og.get('image') or og.get('keyframe') or og.get('image_from') is None:
                break
            cur = str(og['image_from'])
        if not (og.get('image') or og.get('keyframe')):
            out.append(('error', sid, f'gen.image_from: {src!r} is not a gen shot with an `image:` or `keyframe:`'))
    elif g.get('talk') and not (g.get('image') or g.get('keyframe')):
        out.append(('error', sid, 'a talk shot needs `image:` or `keyframe:` (the face it animates)'))
    elif not g.get('talk') and not (g.get('image') or g.get('keyframe')):
        try:
            t2v = profile_of(spec, m) == 'k6' and engines.get(m.get('engine')).t2v
        except ValueError:
            t2v = True   # an unknown engine is reported above
        if g.get('still') or not t2v:
            what = 'a still shot' if g.get('still') else f"engine {m.get('engine') or engines.DEFAULT!r}"
            out.append(('error', sid, f'{what} needs `image:` or `keyframe:` (only fastwan makes a clip from '
                                      'the motion prompt alone)'))
    return out


def _first(pat, text):
    """The first match of `pat` in `text` not negated by one of the 3 words before it ("no sign", "without a crowd")."""
    for m in re.finditer(pat, text):
        if not set(re.findall(r"[a-z']+", text[max(0, m.start() - 30):m.start()])[-3:]) & set(_NEG):
            return m
    return None


def _doctor_rules(spec, s, g, kfr, mot, sheet):
    """The shot doctor's deterministic prompt rules (module docstring). `sheet`: the cast sheet (vf/cast.py)."""
    from . import cast as C, engines
    from .stages import profile_of
    out, sid = [], s['id']
    m = _first(TEXT, kfr) or _first(TEXT, mot)
    if m and not g.get('ink'):
        out.append(('warn', sid, f'text on screen ("{m.group(0)}"): small models draw garbled lettering. Leave the '
                                 'surface blank in the keyframe and write the words with `gen.ink` (vf/inktext.py)'))
    m = _first(CROWD, kfr) or _first(CROWD, mot)
    if m:
        out.append(('warn', sid, f'crowd ("{m.group(0)}"): with 3 or more people faces drift and people pop in. '
                                 'Keep one or two people sharp, the rest as distant silhouettes or out of frame'))
    try:
        who = C.shot_cast(spec, s, sheet) if sheet else []
    except ValueError:   # a bad `cast:` key: the cast stage names it
        who = []
    if len(who) >= 2:
        out.append(('warn', sid, f'two cast members in one keyframe ({", ".join(who)}): the cast lock holds one face '
                                 'well. Give each one a shot, or keep the second out of focus or turned away'))
    m = _first(PROFILE, kfr)
    if who and m:
        out.append(('warn', sid, f'profile / back-of-head wording ("{m.group(0)}") on a cast shot: the face score '
                                 '(SFace) is unreliable on a turned face. Show the face at most three-quarter'))
    m = re.search(TRANSFORM, mot)
    if m:
        out.append(('warn', sid, f'transformation ("{m.group(0)}"): the model smears between the two states. Cut '
                                 'between two shots, one per state'))
    m = _first(FLICKER, mot) or _first(FLICKER, kfr)
    if m and not (s.get('allow_dip') or s.get('allow_black')):   # vf check skips its dip gate on these (checks.py)
        out.append(('warn', sid, f'flicker light ("{m.group(0)}"): `vf check` BLOCKs brightness dips. If the flicker '
                                 'is intended, say `allow_dip: true` on the shot; else ask for steady light'))
    elif g.get('light') == 'flicker' and not (s.get('allow_dip') or s.get('allow_black')):
        out.append(('warn', sid, '`light: flicker`: heal leaves the flicker alone, but `vf check` BLOCKs brightness '
                                 'dips unless the shot says `allow_dip: true`'))
    mg = dict(spec.get('gen') or {}, **g)   # episode/series gen defaults apply (as in _engine_rules)
    if profile_of(spec, mg) != 'k6':
        return out
    try:
        E = engines.get(mg.get('engine'))
    except ValueError:
        return out   # _engine_rules reports it
    clip = s['dur'] * float(g.get('speed', 1.0))
    if clip < MIN_CLIP_S - 1e-6:
        out.append(('warn', sid, f'{clip:.2f}s of clip is under the {MIN_CLIP_S:.1f} s an AI clip needs to settle '
                                 '(its start frames are dropped): hold the shot longer, or use a still'))
    if g.get('last_image') and not E.last_image:
        out.append(('warn', sid, f'`last_image` is ignored by engine {E.name!r}: only '
                                 f'{", ".join(n for n, e in engines.ENGINES.items() if e.last_image)} pin an end frame'))
    if E.name == 'fastwan':
        from .k6 import _nvidia
        secs = min(5.0, float(g.get('seconds', clip)) + 0.5)   # stages._clip_frames: clip time + the QC tail
        if secs > 2.0 + 1e-6 and not _nvidia():
            out.append(('info', sid, f'fastwan on the CPU: a {secs:.1f} s clip takes about {secs * 1.25:.0f} min '
                                     '(~2.5 min per 2 s of clip on 4 threads)'))
    if E.size is None and not mg.get('hires') and re.search(FACE_CU, kfr) and re.search(FACE_WORDS, kfr):
        out.append(('info', sid, 'face close-up at the default size: `hires: true` keeps eyes and lips sharp '
                                 '(~3x the clip time)'))
    return out


def _heal_problems(v, shot=False):
    from .heal import problems
    return problems(v, shot)


def _lesson_rules(spec, sid, mot):
    """WARN for motion-prompt words the series' takes kept failing with (tuning.yaml `words:`, vf tune), with the
    evidence. Words a built-in rule already names (camera, gait, hand actions) are left to that rule."""
    from .tune import lessons, words
    have = set(words(mot))
    out = []
    for e in lessons(spec.get('series_dir')):
        w = e['word']
        if w in have and not any(re.search(p, w) for p in (CAMERA_WORDS, GAIT, HAND_ACTIONS)):
            out.append(('warn', sid, f"tuning: '{w}' -> {e['cls']} in {e['fail']}/{e['takes']} earlier takes over "
                                     f"{e['shots']} shots of this series: restage or reword it (vf tune learned it)"))
    return out


def _voice_refs(cfg):
    """Every reference string of one `voices:` entry (ref, direct.anchor/ref, each direct take's ref/xvec_ref)."""
    if isinstance(cfg, str):
        return [cfg]
    cfg = cfg or {}
    dv = cfg.get('direct') or {}
    refs = [cfg.get('ref'), dv.get('anchor'), dv.get('ref')]
    for t in dv.get('takes') or []:
        if isinstance(t, dict):
            refs += [t.get('ref'), t.get('xvec_ref')]
    return [r for r in refs if isinstance(r, str)]


def _kokoro_refs(spec):
    """`kokoro:<voice>` must name a US (a*) or UK (b*) English Kokoro voice: other languages need extra packages."""
    from .spec import KOKORO_VOICE, is_kokoro
    out = []
    for who, cfg in (spec.get('voices') or {}).items():
        for r in _voice_refs(cfg):
            if is_kokoro(r) and not re.match(KOKORO_VOICE, r.split(':', 1)[1]):
                out.append(('error', f'voices.{who}', f'{r!r} is not a Kokoro English voice: write kokoro:<a|b><f|m>_<name> '
                                                      '(e.g. kokoro:af_heart, kokoro:bm_george)'))
    return out


LAYOUT_FORMATS = ('yt', 'short')   # yt4k has yt's safe area and proportions: the same result


def layout(spec, formats=LAYOUT_FORMATS):
    """The safe-area check `vf build` runs before rendering (vf/qc.py QC.layout: every text layer and caption at its
    real rendered size), here so a text box outside the short safe area shows up at lint, not at build time."""
    from . import captions
    from .qc import QC, SAFE
    out = []
    try:
        from .spec import resolve   # a recorded line is timed from its file, as the build does (build.dialogue_files)
        dl = [dict(d, _wav=resolve(spec, d['wav'])) if isinstance(d, dict) and isinstance(d.get('wav'), str)
              and not d.get('_wav') and spec.get('root') else d for d in spec.get('dialogue') or []]
        sp = dict(spec, dialogue=dl)
        sp['_captions'] = captions.build(sp)   # captions timed from the voice files there are, else estimated
    except Exception as e:   # a dialogue value the caption timing cannot read: the build stops on it after the voices
        return [('error', 'dialogue', f'captions cannot be timed: {type(e).__name__}: {e} (check `at` / `dur` / `text`)')]
    for fmt in formats:
        if fmt not in SAFE:
            continue
        for s in spec['shots']:   # one shot at a time, so a bad value names its shot
            q = QC(dict(sp, shots=[s]), fmt)
            try:
                q.layout()
            except (ValueError, TypeError, KeyError) as e:   # a layer value the renderer cannot read either
                out.append(('error', s['id'], f'a text layer value cannot be read: {type(e).__name__}: {e} '
                                              '(numbers for x, y, size, at, until; a colour like #ffffff)'))
                continue
            except Exception as e:   # a font or layer lint cannot draw: say so, the build still checks
                out.append(('warn', s['id'], f'safe-area check not run: {type(e).__name__}: {e}'))
                continue
            out += [(i['severity'], i['where'], i['msg']) for i in q.items]
    return out


# values the renderer converts with float() / a hex parse: a word there passed lint and failed in the render,
# after the voices and AI clips (numbers may be keyframed: [[t, v], ...])
_LAYER_NUM = ('opacity', 'rotate', 'zoom', 'tint_amount', 'x', 'y')   # a number or keyframes [[t, v], ...]
_LAYER_PT = ('focus',)                                                 # [x, y] or keyframes [[t, [x, y]], ...]
_LAYER_HEX = ('tint', 'top', 'bottom', 'color')
_LOOK_NUM = ('exposure', 'bloom', 'bloom_threshold', 'vignette', 'grain', 'split', 'saturation', 'knee', 'black',
             'contrast', 'lift', 'temp')                               # plain numbers (the grade is not keyframed)
_CAM_NUM = ('amount', 'start', 'end', 'handheld', 'blur', 'parallax')
_CAM_KF = ('zoom', 'roll', 'shake')
_WM_NUM = ('size', 'opacity', 'margin')
_HEXRE = re.compile(r'#?[0-9a-fA-F]{6}')


def _isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _pt(v):
    return isinstance(v, list) and len(v) == 2 and all(_isnum(x) for x in v)


def _shape_ok(v, kind):
    """kind 'num': a plain number; 'kf': a number or [[t, number], ...]; 'pt': [x, y] or [[t, [x, y]], ...]
    (vf/spec.py kf)."""
    one = _isnum if kind in ('num', 'kf') else _pt
    if one(v):
        return True
    return kind != 'num' and isinstance(v, list) and bool(v) and all(
        isinstance(k, list) and len(k) == 2 and _isnum(k[0]) and one(k[1]) for k in v)


_SHAPE = dict(num='a number', kf='a number or keyframes [[t, value], ...]',
              pt='a point [x, y] or keyframes [[t, [x, y]], ...]')


def _value_problems(spec):
    """[(where, message)] for layer, look, camera and watermark values the renderer cannot read."""
    from .spec import FORMATS, resolve
    out = []

    def nums(where, d, keys, kind='num'):
        for k in keys:
            if isinstance(d, dict) and k in d and not _shape_ok(d[k], kind):
                out.append((where, f'`{k}` must be {_SHAPE[kind]}, not {d[k]!r}'))

    def font(where, d):
        f = d.get('font') if isinstance(d, dict) else None
        if f is None:
            return
        name = (spec.get('fonts') or {}).get(f, f)
        try:
            from .layers import _font
            _font(str(name), 20)
        except Exception:
            out.append((where, f'font {f!r} cannot be found (a file in fonts/ or the system fonts, or one of '
                               f"{', '.join(sorted(spec.get('fonts') or {}))})"))

    def hexes(where, d, keys):
        for k in keys:
            v = d.get(k) if isinstance(d, dict) else None
            if v and not (isinstance(v, str) and _HEXRE.fullmatch(v)):
                out.append((where, f'`{k}` must be a colour like #1a2b3c, not {v!r}'))

    def look(where, d):
        if d is None:
            return
        if not isinstance(d, dict):
            out.append((where, f'look must be a mapping, not {d!r}'))
            return
        nums(where, d, _LOOK_NUM)
        hexes(where, d, ('shadows', 'highlights'))
        if d.get('tonemap') is not None and d['tonemap'] not in ('none', 'aces', 'knee'):
            out.append((where, f"look.tonemap must be none, aces or knee, not {d['tonemap']!r}"))

    def camera(where, c):
        if isinstance(c, dict):
            nums(where + ' camera', c, _CAM_NUM)
            nums(where + ' camera', c, _CAM_KF, 'kf')
            nums(where + ' camera', c, ('focus',), 'pt')

    look('look', spec.get('look'))
    camera('episode', spec.get('camera'))
    w = spec.get('watermark')
    if isinstance(w, dict):
        nums('watermark', w, _WM_NUM)
        font('watermark', w)
    for s in spec['shots']:
        look(f"{s['id']} look", s.get('look'))
        camera(s['id'], s.get('camera'))
        for j, L in enumerate(s.get('layers') or []):
            if not isinstance(L, dict):
                continue
            where = f"{s['id']} layer {j + 1} ({L.get('type')})"
            for v in [L] + [L.get(f) for f in FORMATS if isinstance(L.get(f), dict)]:
                if L.get('type') == 'text':   # lint.layout reads the rest of a text layer
                    nums(where, v, ('opacity', 'rotate'), 'kf')
                    font(where, v)
                    continue
                nums(where, v, _LAYER_NUM, 'kf')
                nums(where, v, _LAYER_PT, 'pt')
                hexes(where, v, _LAYER_HEX)
                from .layers import is_pattern as _is_pattern
                for f in ('mask', 'depth'):   # one still per layer: the renderer reads a single file
                    p = v.get(f)
                    if isinstance(p, str) and _is_pattern(resolve(spec, p) if spec.get('root') else p):
                        out.append((where, f'`{f}` must be one image file, not a pattern ({p})'))
                    elif isinstance(p, str) and spec.get('root') and not os.path.exists(resolve(spec, p)):
                        out.append((where, f'missing {f} file {p}'))
                p = v.get('src')
                if L.get('type') in ('image', 'sprite') and isinstance(p, str) and \
                        os.path.splitext(p)[1].lower() in _VIDEO_EXT:
                    out.append((where, f'{p} is a video: use `type: video` for a clip' + (
                        '' if L.get('type') == 'image' else ' (a sprite reads one image, a frame folder or a pattern)')))
                elif L.get('type') == 'image' and isinstance(p, str) and (_is_pattern(resolve(spec, p) if spec.get('root') else p) or (
                        spec.get('root') and os.path.isdir(resolve(spec, p)))):
                    out.append((where, f'an image layer reads one image file, not {p}: use `type: video` or '
                                       '`type: sprite` for a frame folder or pattern'))
        g = s.get('gen')
        if isinstance(g, dict):   # copied onto the clip's video layer after the clip is made and finished
            where = f"{s['id']} gen"
            nums(where, g, ('zoom', 'tint_amount'), 'kf')
            nums(where, g, ('sharpen',))
            nums(where, g, ('focus',), 'pt')
            hexes(where, g, ('tint',))
            ink = g.get('ink')
            for n in (ink if isinstance(ink, list) else [ink] if ink else []):
                if not isinstance(n, dict):
                    out.append((where, f'`ink` must be a block like {{text: ..., center: [0.5, 0.5]}}, not {n!r}'))
                    continue
                if 'text' not in n or not (isinstance(n.get('center'), (list, tuple)) and len(n['center']) == 2):
                    out.append((where, '`ink` needs `text:` and `center: [x, y]`'))
                hexes(where + ' ink', n, ('color',))
                nums(where + ' ink', n, ('size', 'angle', 'opacity', 'spacing', 'depth', 'light'))
                if n.get('style', 'ink') not in ('ink', 'engrave', 'emboss'):
                    out.append((where, f"ink style {n.get('style')!r}: use ink, engrave or emboss"))
            if g.get('judge') not in (None, False) and not isinstance(g['judge'], list):
                out.append((where, '`judge` must be a list of questions: `judge: [{q: "...", expect: yes}]`'))
            for k in ('stamp', 'retex', 'erase', 'lock'):   # their files, as the build resolves them
                for e in (g[k] if isinstance(g.get(k), list) else [g[k]] if isinstance(g.get(k), dict) else []):
                    from .stages import EDIT_FILES
                    for f in EDIT_FILES:
                        p = e.get(f) if isinstance(e, dict) else None
                        if isinstance(p, str) and spec.get('root') and not os.path.exists(resolve(spec, p)):
                            out.append((where, f'gen.{k}.{f}: missing file {p}'))
            for q in (g.get('judge') or []) if isinstance(g.get('judge'), list) else []:
                e = q.get('expect') if isinstance(q, dict) else None
                if e is not None and not isinstance(e, bool) and str(e).strip().lower() not in ('yes', 'no'):
                    out.append((where, f'judge `expect` must be yes or no, not {e!r}'))
            for k in ('talk', 'lipsync'):
                if k in g and g[k] not in (None, False) and not isinstance(g[k], dict):
                    out.append((where, f'`{k}` must be a block like `{k}: {{line: "Hello there"}}`, not {g[k]!r}'))
    return out


_VIDEO_EXT = ('.mp4', '.mov', '.webm', '.mkv', '.avi', '.m4v')


TRANSITIONS = ('cut', 'fade', 'dip', 'dip_white', 'flash')   # vf/render.py scene(); `cut` (or any other) cuts hard


def _render_names(spec, s):
    """Layer types, camera moves and transition types the renderer knows: a typo there fails (or cuts hard) only at
    the render stage, after voices, keyframes and clips."""
    from . import camera, layers
    out, sid = [], s['id']
    for L in s.get('layers') or []:
        t = L.get('type') if isinstance(L, dict) else None
        if not isinstance(t, str) or t not in layers.DRAW:
            out.append(('error', sid, f'layer type {t!r} is unknown; one of ' + ', '.join(sorted(layers.DRAW))))
    c = s.get('camera')
    if c is not None and c is not False and not isinstance(c, dict):   # camera.settings drops it: no move at all
        out.append(('error', sid, f'camera: {c!r} is not a mapping (it would render with no move); write '
                                  f"camera: {{move: {c if isinstance(c, str) else 'push_in'}}} or camera: false"))
    cam = camera.settings(spec, s) or {}
    mv = cam.get('move', 'none') or 'none'
    if not isinstance(mv, str) or mv not in camera.MOVES:
        out.append(('error', sid, f"camera move {cam['move']!r} is unknown; one of " + ', '.join(camera.MOVES)))
    tr = s.get('transition')
    if isinstance(tr, dict) and spec['shots'] and s is spec['shots'][0] and tr.get('type', 'fade') != 'cut':
        out.append(('warn', sid, 'a transition on the first shot is ignored (it blends from the shot before): '
                                 'the film starts on a hard cut'))
    if tr is not None and not isinstance(tr, dict):   # the renderer reads it as a mapping: a late crash
        out.append(('error', sid, f'transition: {tr!r} is not a mapping; write transition: '
                                  f"{{type: {tr if isinstance(tr, str) else 'fade'}, dur: 0.5}}"))
    elif isinstance(tr, dict) and (not isinstance(tr.get('type', 'fade'), str) or tr.get('type', 'fade') not in TRANSITIONS):
        out.append(('error', sid, f"transition type {tr['type']!r} is unknown (it would render as a hard cut); "
                                  'one of ' + ', '.join(TRANSITIONS)))
    elif isinstance(tr, dict) and isinstance(tr.get('dur'), (int, float)) and float(tr['dur']) > float(s.get('dur', 0)):
        out.append(('warn', sid, f"transition {tr.get('type', 'fade')} lasts {tr['dur']} s but the shot only "
                                 f"{s.get('dur')} s: it is cut off part way (shorten it or lengthen the shot)"))
    elif isinstance(tr, dict) and tr.get('type', 'fade') != 'cut' and not tr.get('dur'):
        out.append(('warn', sid, f"transition {tr.get('type', 'fade')} has no `dur`: it renders as a hard cut "
                                 '(give dur: 0.5, or type: cut)'))
    return out


def lint(spec, formats=LAYOUT_FORMATS):
    """[(level, where, message)]; level in ('error', 'warn', 'info'). `formats`: the formats whose text safe area is
    checked (() = none: vf build checks its own formats right after)."""
    from .cast import sheet as cast_sheet
    out, sheet = [], cast_sheet(spec)
    chars = dict(((spec.get('series') or {}).get('cast') or {}), **((spec.get('series') or {}).get('characters') or {}))
    for s in spec['shots']:
        sid, g = s['id'], s.get('gen') or {}
        kfr = str(g.get('keyframe', '')).lower()
        mot = str(g.get('motion', '')).lower()
        if g:
            for name in re.findall(r'\{(\w+)\}', kfr + ' ' + mot):
                if name not in chars:
                    out.append(('error', sid, f'{{{name}}} is not in series.yaml characters or cast'))
            if not kfr and g.get('image_from') is not None:   # the first frame is another shot's keyframe
                kfr = _source_keyframe(spec, s).lower()
            # "cigarette smoke hanging in the air" names smoke, not a cigarette anyone holds
            kfr_src = re.sub(r'\b(cigarette|cigar|pipe) smoke\b', 'smoke', kfr)
            # a supplied first frame (its content can't be read here) or text-to-video (no first frame at all): the
            # motion prompt describes the scene instead ("from the burning cigarette in the ashtray")
            given_image = not kfr   # (an image_from chain that ends at a supplied image too)
            if given_image:
                kfr = kfr_src = mot
            if re.search(SMOKE, mot) and not re.search(SMOKE_SOURCE, kfr_src):
                out.append(('error', sid, 'motion asks for smoke/steam but the keyframe shows no source (cigarette, '
                                          'ashtray, vent...): it will appear from nowhere. Put the source in the keyframe or drop the smoke'))
            if re.search(WET_FACE, mot) and not re.search(WET_WORDS, kfr):
                out.append(('error', sid, 'motion has water running on a face the keyframe shows dry: describe the wet '
                                          'face/hat in the keyframe (the video model cannot add wetness)'))
            m = next((mm for mm in re.finditer(GAIT, mot) if _is_gait(mot, mm)), None)
            if m:
                out.append(('warn', sid, f'gait ("{m.group(0)}"): legs skate/blur at 480p. Restage: legs out of frame, '
                                         'a static wide silhouette, or the move done by `camera: {move: truck_left}` (or truck_right)'))
            m = re.search(HAND_ACTIONS, mot)
            if m:
                out.append(('warn', sid, f'hand/prop action ("{m.group(0)}"): props teleport and hands melt in small '
                                         'models. Prefer a held pose (grip tightens, fingers shift) and cut on the action'))
            m = re.search(CAMERA_WORDS, mot)
            if m:
                out.append(('warn', sid, f'camera move in the motion prompt ("{m.group(0)}"): structures wobble when '
                                         'the model moves the camera. Put the move in `camera:` and let the AI camera stay steady'
                                         + (' (this shot also has `camera:`, so the move is doubled)' if s.get('camera') else '')))
            if _shot_lines(spec, s) and re.search(MOUTH, mot) and not (g.get('lip_sync') or g.get('lipsync') or g.get('talk')):
                out.append(('warn', sid, 'motion asks for mouth/jaw movement during a voice line with no lip-sync: '
                                         'reads as out of sync. Ask for "lips pressed together"'))
            if g.get('talk'):
                for k in ('erase', 'lock', 'stamp', 'ink', 'retex', 'face_tone'):
                    if g.get(k):
                        out.append(('error', sid, f'`{k}` is a K6-clip step and is NOT applied to talk shots: fix the keyframe '
                                                  'image itself (an erased figure came back in a talk take)'))
            if g.get('talk'):   # InfiniteTalk shots: hands out of frame -> anything held floats
                for mm in re.finditer(HELD, kfr):
                    before = re.findall(r"[a-z']+", kfr[max(0, mm.start() - 30):mm.start()])[-3:]
                    if 'no' in before or 'without' in before:
                        continue
                    if re.search(r'\b(hold(s|ing)?|grip(s|ping)?|clutch(es|ing)?|hanging|hangs|on (the|a) (wall|hook|crate|boards|table|desk|sill|shelf)|beside (him|her))\b', kfr):
                        continue   # a hand or a surface holds it in the keyframe
                    lvl = 'warn'
                    out.append((lvl, sid, f'talk shot names a hand-held prop ("{mm.group(0)}") but its hands are out of '
                                          'frame: the prop floats. Drop it, or write "no ' + mm.group(0) + ' in frame"'))
                    break
            out += _engine_rules(spec, s, g)
            out += _doctor_rules(spec, s, g, kfr, mot, sheet)
            out += _lesson_rules(spec, sid, mot)
            out += [('warn', sid, m) for m in _heal_problems(g.get('heal'), shot=True)]
            need = s['dur'] * float(g.get('speed', 1.0))
            if need > 5.0 + 1e-6:   # stages: speed = max(0.6, clip / dur); below 0.6 the last frame holds
                sp = max(0.6, 5.0 / s['dur'])
                hold = s['dur'] - 5.0 / sp
                out.append(('warn', sid, f'needs {need:.2f}s of clip but clips are 5 s: it will be slowed to '
                                         f'speed {sp:.2f} automatically (or shorten the shot)') if hold <= 1e-6 else
                           ('warn', sid, f'{s["dur"]:.2f}s is too long for one 5 s clip: even slowed to speed 0.60 '
                                         f'the last {hold:.2f}s would be a frozen frame. Split the shot (max '
                                         f'{5.0 / 0.6:.1f}s)'))
        if s['dur'] < 0.8:
            out.append(('warn', sid, f'{s["dur"]}s is very short for a cut on Shorts'))
        out += _render_names(spec, s)
        for Ly in s.get('layers', []):
            if Ly.get('type') == 'text' and Ly.get('in_scene'):
                out.append(('warn', sid, f'in-scene text layer "{str(Ly.get("text"))[:30]}" floats over the frame: write it '
                                         'into the prop with gen.ink (vf/inktext.py)'))
        if not g:  # title / card shots: text centred on the frame
            for L in s.get('layers', []):
                x = L.get('x', 0.5)   # keyframed ([[t, v], ...]) = a move: only a constant x is checked
                if L.get('type') == 'text' and isinstance(x, (int, float)) and abs(float(x) - 0.5) > 1e-3 \
                        and not L.get('anchor_left'):
                    out.append(('warn', sid, f'title text "{L.get("text")}" at x={L.get("x")} is off-centre (use 0.5)'))
    # audio files and the grade reference: a typo failed only at the mix / finishing, after the GPU stages
    from .spec import resolve
    a = spec.get('audio') or {}
    for name, x in ([('audio.music', a['music'])] if isinstance(a.get('music'), dict) else []) + \
            [(f'audio.{k}[{i}]', x) for k in ('sfx', 'beds') for i, x in enumerate(a.get(k) or [])]:
        p = x.get('src') if isinstance(x, dict) else None
        if p and str(p).startswith('synth:'):
            from .synth import problem as _synth_problem, sized as _sized
            why = _synth_problem(_sized(p, x.get('dur')))   # the source as the mix renders it (with an item `dur:`)
            if why:
                out.append(('error', 'audio', f'{name}: {why}'))
            elif x.get('dur') is not None and 'dur=' in str(p):
                out.append(('warn', 'audio', f'{name}: `dur:` is ignored: the source sets its own `dur=`'))
        elif p and spec.get('root') and not os.path.exists(resolve(spec, p)):
            out.append(('error', 'audio', f'{name}: missing file {p}'))
        elif p and x.get('dur') is not None:
            out.append(('warn', 'audio', f'{name}: `dur:` only sets the length of a `synth:` source; a file plays '
                                         'as long as it is'))
    for i, d in enumerate(spec.get('dialogue') or []):   # a recorded line: the mix failed with a bare ffmpeg error
        w = d.get('wav') if isinstance(d, dict) else None
        if isinstance(w, str) and spec.get('root') and not os.path.exists(resolve(spec, w)):
            out.append(('error', 'dialogue', f"dialogue line {i + 1} ({str(d.get('text'))[:30]!r}): missing wav {w}"))
        elif isinstance(w, str) and spec.get('root'):   # captions time the line with Python's wave (PCM only)
            import wave
            try:
                with wave.open(resolve(spec, w)) as f:
                    f.getnframes()
            except Exception:
                out.append(('error', 'dialogue', f"dialogue line {i + 1} ({str(d.get('text'))[:30]!r}): {w} is not a "
                                                 f"PCM WAV file (convert it: ffmpeg -i {w} -c:a pcm_s16le line.wav)"))
    out += [('error', where, msg) for where, msg in _value_problems(spec)]
    gr = spec.get('grade')
    if gr and gr.get('ref') and spec.get('root') and not os.path.exists(resolve(spec, gr['ref'])):
        out.append(('error', 'grade', f"grade.ref: missing file {gr['ref']}"))
    # the `vf new` template's placeholder text still in a shot: it would spend GPU time on "..."
    for s in spec['shots']:
        g = s.get('gen') or {}
        for k in ('keyframe', 'motion', 'prompt'):
            v = str(g.get(k, ''))
            if '...' in v or v.strip() in ('Slow ambient motion only. No people.',):
                out.append(('error', s['id'], f'gen.{k} is still the template placeholder ("{v[:60]}"): write the shot'))
                break
    out += [('warn', 'episode', m) for m in _heal_problems((spec.get('gen') or {}).get('heal'))]   # with series gen
    if not (spec.get('series') or {}):
        out.append(('warn', 'series', f'no series.yaml in {spec.get("series_dir")}: no cast, voices, intro or style '
                                      'defaults (vf new <series> <ep> scaffolds one episode; copy series/demo/series.yaml)'))
    from .build import voice_of
    mute = {}
    for d in spec.get('dialogue', []):
        if not d.get('wav') and voice_of(spec, d) is None:
            mute.setdefault(str(d.get('who') or '?'), []).append(d)
    for who, ds in mute.items():
        out.append(('warn', 'dialogue', f'{len(ds)} line(s) of {who!r} have no voice (series.yaml voices) and no wav:, '
                                         'so they are captions without audio'))
    out += _kokoro_refs(spec)
    if formats and spec.get('shots'):
        out += layout(spec, formats)
    # dialogue: lines must not overlap or start after the end
    ds = sorted(spec.get('dialogue', []), key=lambda d: float(d.get('at', 0)))
    for d in ds:
        if float(d.get('at', 0)) >= spec['duration']:
            out.append(('error', 'dialogue', f'line at {d.get("at")}s starts after the episode ends: "{d["text"]}"'))
    return out


def report(spec, log=print, formats=LAYOUT_FORMATS):
    items = lint(spec, formats)
    for lvl, where, msg in items:
        log(f'  [{lvl}] {where}: {msg}')
    return [i for i in items if i[0] == 'error']


# ------------------------------------------------------------------ vf lint --rewrite
_SUBJ = r"(?:(\{\w+\}|\bhe|\bshe|\bthey|\bhis|\bher|\btheir) )?"   # group 1: who, for "his grip tightens"
_CLAUSE = r"[^.;,]*"
_QUOTED = r"(?:that |which )?(?:reads|says|reading|saying|with the words?) [\"'“][^\"'”]*[\"'”]"
_POSS = {'he': 'his', 'she': 'her', 'they': 'their', 'his': 'his', 'her': 'her', 'their': 'their'}


def _poss(m, what):
    """'his grip tightens' from the match's subject (group 1): he -> his, {mara} -> {mara}'s, none -> the bare text."""
    who = m.group(1) or ''
    owner = who + "'s" if who.startswith('{') else _POSS.get(who.lower(), '')
    out = f'{owner} {what}'.strip()
    return out[:1].upper() + out[1:] if m.group(0)[:1].isupper() else out


# The fixed rewrite table: (rule, gen field, regex, replacement text or function of the match). No model.
REWRITES = [
    ('camera', 'motion', rf"{_CLAUSE}{CAMERA_WORDS}{_CLAUSE}", ''),
    ('gait', 'motion', rf"{GAIT}{_CLAUSE}", 'stands, weight shifts'),
    ('hand', 'motion', rf"{_SUBJ}{HAND_ACTIONS}{_CLAUSE}", lambda m: _poss(m, 'grip tightens')),
    ('mouth', 'motion', rf"{_SUBJ}{MOUTH}{_CLAUSE}", lambda m: _poss(m, 'lips pressed together')),
    ('text', 'keyframe', _QUOTED, 'with no lettering'),
]


def _tidy(new, old):
    """Separators and spaces left by a removed clause; keep the original's final full stop."""
    new = re.sub(r'\s*[,;]((\s*[,;.])+)', r'\1', new)
    new = re.sub(r'\s+', ' ', new).strip(' ,;')
    new = re.sub(r'^[.\s]+', '', new)
    if old.rstrip().endswith('.') and new and not new.endswith('.'):
        new += '.'
    return new


def rewrites(spec):
    """[{id, <field>: {old, new}, ink?, rules}] for every AI shot the table changes. The mouth rewrite runs only where
    the mouth rule can fire (a voice line, no lip-sync); the gait rewrite skips "rain runs down" like the gait rule."""
    out = []
    for s in spec['shots']:
        g = s.get('gen') or {}
        if not g:
            continue
        mouth = bool(_shot_lines(spec, s)) and not (g.get('lip_sync') or g.get('lipsync') or g.get('talk'))
        new, rules = {f: str(g[f]) for f in ('keyframe', 'motion') if g.get(f)}, []
        for rule, field, pat, rep in REWRITES:
            if field not in new or (rule == 'mouth' and not mouth):
                continue
            txt = new[field]
            if rule == 'gait':
                fn = lambda m, t=txt, r=rep: r if _is_gait(t, m) else m.group(0)
            else:
                fn = rep if callable(rep) else (lambda m, r=rep: r)
            res = re.sub(pat, fn, txt, flags=re.I)
            if res != txt:
                new[field] = _tidy(res, txt)
                rules.append(rule)
        item = dict(id=s['id'])
        for f, v in new.items():
            if v != str(g[f]):
                item[f] = dict(old=str(g[f]), new=v)
        if not g.get('ink') and (_first(TEXT, str(g.get('keyframe', '')).lower()) or
                                 _first(TEXT, str(g.get('motion', '')).lower())):
            q = re.search(r"[\"“]([^\"”]+)[\"”]", str(g.get('keyframe', '')))
            item['ink'] = dict(text=q.group(1) if q else 'WORDS', center=[0.5, 0.5], size=0.03)
            rules.append('ink')
        if rules:
            out.append(dict(item, rules=rules))
    return out


def write_rewrites(spec, log=print):
    """`vf lint --rewrite`: out/lint_rewrites.yaml + a diff of each proposed change. episode.yaml is never written."""
    import difflib, os
    import yaml
    items = rewrites(spec)
    path = os.path.join(spec['root'], 'out', 'lint_rewrites.yaml')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write('# vf lint --rewrite: proposed prompt rewrites from a fixed table (vf/lint.py REWRITES). Nothing was\n'
                '# changed: copy what you want into episode.yaml (or the <ep>_gen.py that writes it).\n')
        yaml.safe_dump(dict(episode=spec.get('path'), shots=items), f, sort_keys=False, allow_unicode=True, width=120)
    for it in items:
        for fld in ('keyframe', 'motion'):
            if fld in it:
                for line in difflib.unified_diff([it[fld]['old']], [it[fld]['new']], f"{it['id']} gen.{fld}",
                                                 f"{it['id']} gen.{fld} (proposed)", lineterm='', n=0):
                    if not line.startswith('@@'):
                        log(line)
        if 'ink' in it:
            log(f"+ {it['id']} gen.ink: {it['ink']}   (move center/size onto the prop)")
    log(f'{len(items)} shot(s) with proposals -> {path}')
    return path
