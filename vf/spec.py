"""Episode spec: series.yaml (shared look/fonts/voices) + episode.yaml (shots, dialogue, audio). See README.md.

Any layer value may be a constant or keyframes [[t, value], ...] (seconds from shot start, eased in/out).
Any layer may carry per-format overrides: `yt: {...}` / `short: {...}` merged over its base settings.
"""
import copy, datetime, glob, math, os, re
import yaml

FORMATS = {
    'yt': dict(W=1920, H=1080, label='YouTube 16:9 1080p'),
    'short': dict(W=1080, H=1920, label='Shorts/Reels 9:16 1080x1920'),
    'yt4k': dict(W=3840, H=2160, label='YouTube 16:9 4K'),
}
DEFAULT_LOOK = dict(exposure=1.0, bloom=0.5, bloom_threshold=0.9, tonemap='knee', saturation=1.0, vignette=0.3,
                    grain=0.018, split=0.12)


def _camera(*levels):
    """The default camera of style < series < episode: mappings merge, `camera: false` locks it (a later mapping opens
    it again) -> dict or False. Any other value is a usage error that names the mapping form."""
    acc = {}
    for lv, name in zip(levels, ('style', 'series.yaml', 'episode.yaml')):
        v = lv.get('camera')
        if v is None:
            continue
        if v is False:
            acc = False
        elif isinstance(v, dict):
            acc = _merge(acc or {}, v)
        else:
            raise ValueError(f'{name} camera: {v!r} is not a mapping; write camera: {{move: '
                             f"{v if isinstance(v, str) else 'push_in'}}} or camera: false (locked)")
    return acc


_CAPTION_STYLES = ('subtitle', 'shorts', 'none')


def _isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _caps(x):
    """`captions:` as written -> {fmt: style}. false / off / none (all formats or one) = no captions. yt4k follows yt
    unless it is named (as layers do)."""
    off = lambda v: v is False or v is None or (isinstance(v, str) and v.lower() in ('off', 'none', 'false'))
    if isinstance(x, dict):
        d = {k: 'none' if off(v) else v for k, v in x.items()}
        if 'yt' in d and 'yt4k' not in d:
            d['yt4k'] = d['yt']
        return d
    if x is None:
        return None
    if off(x):
        return {f: 'none' for f in ('yt', 'short', 'yt4k')}
    if x is True:   # `captions: true` = the default styles
        return None
    if not isinstance(x, str):
        raise ValueError(f'episode problems:\n  captions: must be a style (subtitle, shorts, none) or '
                         f'{{format: style}}, not {x!r}')
    return {f: x for f in ('yt', 'short', 'yt4k')}


def _merge(a, b):
    out = copy.deepcopy(a) if a is not None else {}
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


# open fonts used when a named font is in neither C:\Windows\Fonts nor the repo's fonts/ folder (Linux, macOS):
# the default fonts are Windows ones, so the README demo failed with "cannot open resource" off Windows.
# On Windows the names resolve as before, so render cache keys there do not change.
_FALLBACK = {'bold': ['/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', '/Library/Fonts/Arial Bold.ttf',
                      '/System/Library/Fonts/Supplemental/Arial Bold.ttf'],
             'regular': ['/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', '/Library/Fonts/Arial.ttf',
                         '/System/Library/Fonts/Supplemental/Arial.ttf']}


def fallback_font(name, bold=None):
    """An open font file standing in for `name` when it is not on this machine (a Windows font on Linux/macOS): bold
    or regular by its name unless `bold` says, or None when no fallback is installed either."""
    low = str(name).lower()
    bold = ('b.ttf' in low or 'bold' in low) if bold is None else bold
    return next((p for p in _FALLBACK['bold' if bold else 'regular'] if os.path.exists(p)), None)


def truetype(name, px, dirs=(), bold=None):
    """PIL font `name` at `px`: from `dirs`, then PIL's own lookup (the system font folders), then fallback_font.
    Where the named font exists nothing changes; a missing one no longer raises while a fallback is installed."""
    from PIL import ImageFont
    for d in dirs:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return ImageFont.truetype(p, px)
    try:
        return ImageFont.truetype(name, px)
    except OSError:
        alt = fallback_font(name, bold)
        if alt is None:
            raise OSError(f'font {name} not found (in {", ".join(dirs) or "the system fonts"}) and no fallback '
                          f'font is installed: install DejaVu fonts or put {name} in fonts/') from None
        return ImageFont.truetype(alt, px)


def _font_fallback(fonts):
    from .layers import FONT_DIRS
    out = dict(fonts)
    for k, name in fonts.items():
        if not isinstance(name, str) or os.path.isabs(name) or any(os.path.exists(os.path.join(d, name)) for d in FONT_DIRS):
            continue
        alt = fallback_font(name, True if k in ('title', 'caption') else None)
        if alt:
            out[k] = alt
    return out

def _genre(ep, se, style):
    from .styles import genre_of
    return genre_of(ep, se, style)


class _Loader(yaml.SafeLoader):
    """YAML without base-60 numbers: `text: 11:45` stays "11:45" (YAML 1.1 read it as 705)."""


_Loader.yaml_implicit_resolvers = {   # no base-60 numbers; no octal `0700` (448): both stay strings
    k: [(tag, re.compile(r'(?!.*:)' + (r'(?![-+]?0[0-7_]+$)' if tag == 'tag:yaml.org,2002:int' else '') +
                         '(?:' + rx.pattern + ')', rx.flags)
         if tag in ('tag:yaml.org,2002:int', 'tag:yaml.org,2002:float') else rx) for tag, rx in v]
    for k, v in yaml.SafeLoader.yaml_implicit_resolvers.items()}


def _yaml(path):
    return yaml.load(open(path, encoding='utf-8'), Loader=_Loader)


def load(episode_path):
    episode_path = os.path.abspath(episode_path)
    root = os.path.dirname(episode_path)
    ep = _yaml(episode_path) or {}
    series_path = ep.get('series') or os.path.join(os.path.dirname(root), 'series.yaml')
    if not os.path.isabs(series_path):
        series_path = os.path.normpath(os.path.join(root, series_path))
    se = (_yaml(series_path) or {}) if os.path.exists(series_path) else {}
    sdir = os.path.dirname(series_path)
    style_key = ep.get('style') or se.get('style')
    style = {}
    if style_key:
        from .styles import get
        style = get(style_key)
    spec = dict(
        root=root, path=episode_path, series=se, series_dir=sdir, style_key=style_key, style=style,
        title=str(ep.get('title', os.path.basename(root))),   # `title: 1984` is a number to YAML
        genre=_genre(ep, se, style),   # named in the review prompts (vf/styles.py genre_of)
        fps=int(ep.get('fps', se.get('fps', 60))) if _isnum(ep.get('fps', se.get('fps', 60))) else 60,
        look=_merge(_merge(_merge(DEFAULT_LOOK, style.get('look')), se.get('look')), ep.get('look')),
        talk_look=_merge(se.get('talk_look'), ep.get('talk_look')) or None,   # look overrides for gen.talk shots (vf/talk.py)
        motion=_merge(_merge(style.get('motion'), se.get('motion')), ep.get('motion')),
        models=_merge(_merge(style.get('models'), se.get('models')), ep.get('models')),
        fonts=_font_fallback(_merge({'title': 'bahnschrift.ttf', 'caption': 'segoeuib.ttf', 'body': 'segoeui.ttf'},
                                    _merge(se.get('fonts'), ep.get('fonts')))),
        captions=_merge(_merge({'yt': 'subtitle', 'short': 'shorts', 'yt4k': 'subtitle'}, _caps(style.get('captions'))),
                        _merge(_caps(se.get('captions')), _caps(ep.get('captions')))),
        audio=ep.get('audio', {}) or {},
        dialogue=ep.get('dialogue', []) or [],
        shots=[],
        voices=_merge(se.get('voices'), ep.get('voices')),
        # defaults merged under every shot's `gen:` block (e.g. size, upscale, profile)
        gen=_merge(_merge(style.get('gen'), se.get('gen')), ep.get('gen')),
        # default virtual camera for shots without their own `camera:` (vf/camera.py); `camera: false` = locked
        camera=_camera(style, se, ep),
        # the small corner mark on every render (vf/render.py watermark; README: Watermark). Episode beats series.
        watermark=ep.get('watermark', se.get('watermark', True)),
    )
    problems = []
    if isinstance(spec['watermark'], str) and spec['watermark'].strip().lower() in ('false', 'off', 'no', 'none', '0'):
        spec['watermark'] = False   # `watermark: "false"` (quoted) drew the word "false" as the mark
    fr = ep.get('fps', se.get('fps', 60))
    if isinstance(fr, bool) or not isinstance(fr, (int, float)) or fr != int(fr) or fr <= 0:
        problems.append(f'fps must be a whole number of frames per second (e.g. 30 or 60), not {fr!r}')
    # episode/series `grade: {ref: image, strength}`: K6 finishing matches every shot to one palette
    # (stages._k6_finish_opts); set only when given, so an episode without one keeps its keys
    gr = _merge(se.get('grade') if isinstance(se.get('grade'), dict) else None,
                ep.get('grade') if isinstance(ep.get('grade'), dict) else None)
    if gr:
        if not gr.get('ref'):
            problems.append('grade: needs `ref:` (the image whose palette every shot is matched to)')
        spec['grade'] = gr
    t = 0.0
    for i, s in enumerate(ep.get('shots', [])):
        s = copy.deepcopy(s)
        s.setdefault('id', f'shot{i + 1:02d}')
        s['start'] = t
        if s.get('layers', []) is None:   # `layers:` left empty
            s['layers'] = []
        elif not isinstance(s.get('layers', []), list):
            problems.append(f"shot {s['id']}: layers must be a list")
            s['layers'] = []
        try:
            s['dur'] = float(s.get('dur', 0))
        except (TypeError, ValueError):
            problems.append(f"shot {s['id']}: dur must be a number of seconds, not {s.get('dur')!r}")
            s['dur'] = 1.0
        if s['dur'] <= 0:
            problems.append(f"shot {s['id']}: dur must be > 0")
        t += s['dur']
        spec['shots'].append(s)
    spec['duration'] = t
    seen = set()   # captions, picks, vf check and the cut's cold open are all keyed by shot id
    for s in spec['shots']:
        if s['id'] in seen:
            problems.append(f"shot id {s['id']!r} is used twice (each shot needs its own id)")
        seen.add(s['id'])
    for s in spec['shots']:   # `text: 2026` is a number to YAML: the layout and render read it as a string
        ink = (s.get('gen') or {}).get('ink') if isinstance(s.get('gen'), dict) else None
        notes = [(f"shot {s['id']} layer {j + 1} (text)", L) for j, L in enumerate(s.get('layers', []))
                 if isinstance(L, dict) and L.get('type') == 'text'] + \
                [(f"shot {s['id']} gen.ink", n) for n in (ink if isinstance(ink, list) else [ink]) if isinstance(n, dict)]
        for where, L in notes:
            v = L.get('text')
            if isinstance(v, bool):   # `text: NO` / YES / ON / OFF: YAML reads a bare word as true/false
                problems.append(f"{where}: YAML read the text as {v}: put it in quotes, e.g. text: \"NO\"")
            elif isinstance(v, float):   # `text: 4.50` reads as 4.5: the trailing zero is gone before we see it
                problems.append(f"{where}: YAML read the text as the number {v}: put it in quotes to keep it as "
                                f"written, e.g. text: \"{v}0\"")
            elif isinstance(v, int):
                L['text'] = str(v)
            elif isinstance(v, (datetime.date, datetime.datetime)):   # `text: 2026-01-01`
                L['text'] = v.isoformat()
    # fail early with the shot/layer named, instead of a decoder error in the middle of an encode
    for s in spec['shots']:
        for j, L in enumerate(s.get('layers', [])):
            for v in [L] + [L.get(f) or {} for f in FORMATS]:
                p = v.get('src')
                from .layers import is_pattern
                if p and not (os.path.exists(resolve(spec, p)) or is_pattern(p) and _glob(spec, p)):
                    problems.append(f"shot {s['id']} layer {j + 1} ({L.get('type')}): missing file {p}"
                                    + (' (the pattern matches no file)' if any(c in p for c in '*?') else ''))
    for fmt, cs in spec['captions'].items():   # an unknown style rendered as subtitles without a word
        if cs not in _CAPTION_STYLES:
            problems.append(f"captions.{fmt}: unknown style {cs!r} (subtitle, shorts, none)")
    # audio: a bad shape failed only at the audio mix, after the voices and AI clips
    a = spec['audio']
    if not isinstance(a, dict):
        problems.append('audio: must be a mapping (music, sfx, beds, lufs)')
        a = spec['audio'] = {}
    for k in ('sfx', 'beds'):
        if a.get(k) is None and k in a:
            a[k] = []
        elif k in a and not isinstance(a[k], list):
            problems.append(f'audio.{k}: must be a list of {{src, at, gain_db}}')
            a[k] = []
    if isinstance(a.get('music'), str):   # `music: path.wav` = `music: {src: path.wav}`
        a['music'] = {'src': a['music']}
    elif a.get('music') is not None and not isinstance(a.get('music'), dict):
        problems.append('audio.music: must be a file or {src, gain_db}')
        a['music'] = None
    srcs = ([('audio.music', a['music'])] if isinstance(a.get('music'), dict) else []) + \
           [(f'audio.{k}[{i}]', x) for k in ('sfx', 'beds') for i, x in enumerate(a.get(k) or [])]
    for name, x in srcs:   # missing files: vf lint (an error before every build; vf check still loads)
        if not (x.get('src') if isinstance(x, dict) else None):
            problems.append(f'{name}: needs `src:`')
        for k in ('at', 'gain_db', 'fade_in', 'fade_out', 'dur', 'start', 'duck_db'):   # `at: 1.5s` failed in the mix
            v = x.get(k) if isinstance(x, dict) else None
            given = isinstance(x, dict) and k in x and (v is not None or k != 'dur')   # `gain_db: null` crashed the mix
            if given and (isinstance(v, bool) or not isinstance(v, (int, float))):
                problems.append(f'{name}: `{k}` must be a number (seconds / dB), not {v!r}')
    if a.get('lufs') is not None and (isinstance(a['lufs'], bool) or not isinstance(a['lufs'], (int, float))):
        problems.append(f"audio.lufs must be a number, not {a['lufs']!r}")
    for i, d in enumerate(spec['dialogue']):
        if isinstance(d, dict) and 'gain_db' in d and not _isnum(d['gain_db']):
            problems.append(f"dialogue line {i + 1}: `gain_db` must be a number, not {d['gain_db']!r}")
    for who, v in (spec['voices'] or {}).items():
        if isinstance(v, dict) and 'gain_db' in v and not _isnum(v['gain_db']):
            problems.append(f"voices.{who}: `gain_db` must be a number, not {v['gain_db']!r}")
    for s in spec['shots']:   # flash: [[t, strength], ...] (one flat pair crashed the render)
        fl = s.get('flash')
        if fl is not None and not (isinstance(fl, list) and all(isinstance(p, (list, tuple)) and len(p) == 2
                                                                  and all(_isnum(v) for v in p) for p in fl)):
            problems.append(f"shot {s['id']}: flash must be a list of [time, strength] pairs, e.g. [[0.5, 0.8]]")
    for i, d in enumerate(spec['dialogue']):
        if isinstance(d, dict) and d.get('dur') is not None and not _isnum(d['dur']):
            problems.append(f"dialogue line {i + 1}: `dur` must be a number of seconds, not {d['dur']!r}")
    for fmt in spec['captions']:
        if fmt not in FORMATS:   # `captions: {youtube: none}` was accepted and did nothing
            problems.append(f"captions.{fmt}: unknown format (one of {', '.join(FORMATS)})")
    for s in spec['shots']:   # a layer without the field it draws failed with a bare KeyError in the render
        for j, L in enumerate(s.get('layers', [])):
            if not isinstance(L, dict):
                continue
            if L.get('type') in ('image', 'video', 'sprite') and not L.get('src') and \
                    not all(isinstance(L.get(f), dict) and L[f].get('src') for f in FORMATS):
                problems.append(f"shot {s['id']} layer {j + 1} ({L['type']}): needs `src:`")
            if L.get('type') == 'text' and L.get('text') is None:
                problems.append(f"shot {s['id']} layer {j + 1} (text): needs `text:`")
    for s in spec['shots']:   # transition: {dur: '0.3s'} failed in the middle of rendering
        tr = s.get('transition')
        if isinstance(tr, dict) and 'dur' in tr and tr['dur'] is None:
            del tr['dur']   # `dur: null` = no dur: a hard cut, as lint says (the render failed on None)
        if isinstance(tr, dict) and tr.get('dur') is not None and (isinstance(tr['dur'], bool)
                                                                  or not isinstance(tr['dur'], (int, float))):
            problems.append(f"shot {s['id']}: transition dur must be a number of seconds, not {tr['dur']!r}")
    # dialogue: a bad `at`, `text` or `fx` would only fail in the audio mix, after the voices and AI clips (GPU time)
    for i, d in enumerate(spec['dialogue']):
        name = f"dialogue line {i + 1}" + (f" ({str(d.get('text'))[:30]!r})" if isinstance(d, dict) else '')
        if not isinstance(d, dict):
            problems.append(f'{name}: must be a mapping (who, at, text)')
            continue
        if isinstance(d.get('at'), bool) or not isinstance(d.get('at'), (int, float)):
            problems.append(f"{name}: `at` (start time in seconds) must be a number, got {d.get('at')!r}")
        if not isinstance(d.get('text'), str) or not d['text'].strip():
            problems.append(f'{name}: `text` must be the spoken words')
        if d.get('fx') not in _VOICE_FX:
            problems.append(f"{name}: unknown fx {d.get('fx')!r} (null, phone, radio, room)")
    for who, v in (spec['voices'] or {}).items():
        if isinstance(v, dict) and v.get('fx') not in _VOICE_FX:
            problems.append(f"voices.{who}: unknown fx {v.get('fx')!r} (null, phone, radio, room)")
    if problems:
        raise ValueError('episode problems:\n  ' + '\n  '.join(problems))
    from .picks import apply_keyframes
    apply_keyframes(spec)   # picks.yaml next to episode.yaml (vf pick / the GUI); none = nothing changes
    return spec


def line_for(spec, s, prefix):
    """The dialogue line a shot's `gen.lipsync.line` / `gen.talk.line` prefix names: the first match that starts inside
    the shot, else the first match in the episode (None if no line starts with it)."""
    hits = [d for d in spec.get('dialogue') or [] if isinstance(d, dict) and str(d.get('text', '')).startswith(str(prefix))]
    t0 = float(s.get('start', 0))
    inside = [d for d in hits if isinstance(d.get('at'), (int, float)) and t0 <= d['at'] < t0 + float(s.get('dur', 0))]
    return (inside or hits or [None])[0]


_VOICE_FX = (None, False, 'phone', 'radio', 'room')   # vf/audio.py voice_fx


def resolve(spec, p):
    """Paths in specs are relative to the episode folder, then the series folder (patterns too: `*`, `%04d`)."""
    if p is None or os.path.isabs(p):
        return p
    pat = any(c in p for c in '*?%')
    for base in (spec['root'], spec['series_dir']):
        q = os.path.normpath(os.path.join(base, p))
        if os.path.exists(q) or (pat and _glob_in(base, re.sub(r'%0?\d*d', '*', p))):
            return q
    return os.path.normpath(os.path.join(spec['root'], p))


def _glob_in(base, pat):
    """Files matching a relative pattern under base: the folder's own `[` / `*` are literal (glob.escape)."""
    from .layers import vglob
    return vglob(os.path.normpath(os.path.join(base, pat)))   # `[` is part of a name


def _glob(spec, p):
    """Files a layer pattern (`frames/*.png`) matches, looked up like resolve()."""
    return next((g for base in (spec['root'], spec['series_dir']) for g in [_glob_in(base, p)] if g), [])


KOKORO_VOICE = r'^[ab][fm]_\w+$'   # Kokoro US (a) / UK (b) English voices; other languages need extra packages


def is_kokoro(ref):
    """`kokoro:<voice>`: a synthetic reference the tts venv speaks once and caches (vf/gen/tts.kokoro_ref), not a file."""
    return isinstance(ref, str) and ref.startswith('kokoro:')


def voice_ref(spec, ref):
    """A voice reference as the TTS job takes it: 'default' and `kokoro:<voice>` pass through, a path is resolved."""
    if ref == 'default' or is_kokoro(ref):
        return ref
    return os.path.abspath(resolve(spec, ref))


def for_format(layer, fmt):
    """Layer settings for one format: base, then `yt:` (also used by yt4k), then the format's own overrides."""
    base = {k: v for k, v in layer.items() if k not in FORMATS}
    if fmt == 'yt4k':
        base = _merge(base, layer.get('yt'))
    return _merge(base, layer.get(fmt))


# ------------------------------------------------------------------ keyframes
def ease(e, k):
    k = min(1.0, max(0.0, k))
    if e == 'lin':
        return k
    if e == 'in':
        return k * k
    if e == 'out':
        return 1 - (1 - k) ** 2
    return k * k * (3 - 2 * k)  # 'io'


def kf(v, t, e='io'):
    """Constant or [[t, value], ...] (value scalar or list) -> value at t."""
    if not (isinstance(v, list) and v and isinstance(v[0], list) and len(v[0]) == 2 and
            isinstance(v[0][0], (int, float))):
        return v
    if t <= v[0][0]:
        return v[0][1]
    for (t0, a), (t1, b) in zip(v, v[1:]):
        if t <= t1:
            k = ease(e, (t - t0) / max(1e-9, t1 - t0))
            if isinstance(a, list):
                return [x + (y - x) * k for x, y in zip(a, b)]
            return a + (b - a) * k
    return v[-1][1]
