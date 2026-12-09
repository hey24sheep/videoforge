"""Style profiles (styles/styles.yaml): prompt wrapping, negatives, grade, motion and model defaults per look.

    series.yaml:   style: papercraft        # any key of styles.yaml (episode.yaml may set its own `style:`)
Precedence for every setting: built-in default < style profile < series.yaml < episode.yaml.
"""
import os, re
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_S = {}


def _merge(a, b):
    from .spec import _merge as m
    return m(a, b)


def all_styles():
    if 'all' not in _S:
        st = yaml.safe_load(open(os.path.join(ROOT, 'styles', 'styles.yaml'), encoding='utf-8'))
        local = os.path.join(ROOT, 'styles', 'local')   # your own styles, kept out of git (a folder or a junction)
        if os.path.isdir(local):
            for f in sorted(os.listdir(local)):
                if f.endswith(('.yaml', '.yml')):
                    st.update(yaml.safe_load(open(os.path.join(local, f), encoding='utf-8')) or {})
        _S['all'] = st
    return _S['all']


def get(key):
    st = all_styles()
    if key not in st or key.startswith('_'):
        raise KeyError(f'unknown style {key!r}; choose from: ' + ', '.join(k for k in st if not k.startswith('_')))
    return _merge(st['_defaults'], st[key])


def shot_style(spec_style, g):
    """A shot's `gen: {style: <key>}` overrides the episode style for its keyframe prompt only (2026-11-06)."""
    k = (g or {}).get('style')
    return get(k) if isinstance(k, str) else spec_style


def wrap_prompt(style, text, characters=None, kind='keyframe'):
    """Style prefix + prompt (with `{name}` replaced by the series character sheet, verbatim) + style suffix.
    kind='keyframe' uses prompt_prefix/suffix (a still: lighting, lens, set dressing). kind='t2v' (text-to-video, no
    keyframe) uses prompt_prefix + t2v_suffix (a style may set t2v_prefix / t2v_suffix). kind='motion' uses
    motion_prefix/suffix (how things move: steady camera, physical motion) so still-only words ("cinema still",
    "rain-slick asphalt") don't leak into indoor or motion prompts; falls back to a neutral motion wrapper."""
    chars = characters or {}
    named = any(m in chars for m in re.findall(r'\{(\w+)\}', text))
    text = re.sub(r'\{(\w+)\}', lambda m: str(chars.get(m.group(1), m.group(0))).strip(), text)
    st = style or {}
    if kind == 't2v':   # text-to-video: no keyframe, so the prompt is the whole scene. The style's look (its keyframe
        # prefix) and a motion phrase that names no camera rig and no person: the image-to-video suffix ("steady on a
        # tripod ... wardrobe, anatomy, lips") made the model draw a tripod and a person into empty scenes
        pre = st.get('t2v_prefix', st.get('prompt_prefix', ''))
        suf = st.get('t2v_suffix', ', a fixed still view, natural physically plausible motion')
        return f"{pre}{text}{suf}" + (', consistent identity and wardrobe, stable anatomy' if named else '')
    if kind == 'motion':
        pre = st.get('motion_prefix', 'cinematic live-action footage, ')
        suf = st.get('motion_suffix', ', steady locked-off camera, natural physically plausible motion, '
                                      'consistent identity, stable anatomy')
        return f'{pre}{text}{suf}'
    return f"{st.get('prompt_prefix', '')}{text}{st.get('prompt_suffix', '')}"


# The genre the review prompts name (director, script editor, script judges). A series or episode sets it with
# `genre: <words>` (e.g. "neo-noir thriller", "comedy"), a style profile may give one; else this neutral default.
DEFAULT_GENRE = 'drama'


def genre_of(ep=None, se=None, style=None):
    """episode `genre:` > series `genre:` > style profile `genre:` > DEFAULT_GENRE (plain words for a prompt)."""
    for d in (ep, se, style):
        g = (d or {}).get('genre') if isinstance(d, dict) else None
        if isinstance(g, str) and g.strip():
            return g.strip()
    return DEFAULT_GENRE


def genre_for(path):
    """The genre for an episode.yaml, a series.yaml, or any other file in an episode or series folder (walks up at
    most two folders, an episode.yaml before a series.yaml in each). Never raises: a missing or broken file, or yaml
    that is not a mapping, gives DEFAULT_GENRE."""
    def rd(f):
        try:
            d = yaml.safe_load(open(f, encoding='utf-8')) if f and os.path.isfile(f) else {}
        except Exception:
            return {}
        return d if isinstance(d, dict) else {}

    def episode(p):
        e = rd(p)
        sp = e.get('series') if isinstance(e.get('series'), str) else None
        dd = os.path.dirname(p)
        return e, rd(os.path.normpath(os.path.join(dd, sp)) if sp else os.path.join(os.path.dirname(dd), 'series.yaml'))
    if not path:
        return DEFAULT_GENRE
    try:
        path = os.path.abspath(path)
    except Exception:
        return DEFAULT_GENRE
    ep, se = {}, {}
    if os.path.basename(path) == 'series.yaml':
        se = rd(path)
    elif path.endswith(('.yaml', '.yml')):
        ep, se = episode(path)
    else:
        d = os.path.dirname(path)
        for _ in range(3):   # the file's own folder, then up to two parents
            if os.path.isfile(os.path.join(d, 'episode.yaml')):
                ep, se = episode(os.path.join(d, 'episode.yaml'))
                break
            if os.path.isfile(os.path.join(d, 'series.yaml')):
                se = rd(os.path.join(d, 'series.yaml'))
                break
            if os.path.dirname(d) == d:
                break
            d = os.path.dirname(d)
    key = ep.get('style') or se.get('style')
    st = all_styles().get(key) if isinstance(key, str) and not key.startswith('_') else None
    return genre_of(ep, se, st)


def listing():
    st = all_styles()
    return [(k, v['name'], v.get('eight_gb_risk', '?')) for k, v in st.items() if not k.startswith('_')]


TEMP_NEGATIVE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'prompts', 'temp_negative_keywords.txt')


def temp_negative(path=TEMP_NEGATIVE):
    """The temporary negative keyword list ('' when the file is missing or its `active:` line says no).
    Only models run with real CFG (> 1) can use negatives; the distilled guidance-1.0 models ignore them."""
    if not os.path.exists(path):
        return ''
    on, words = False, []
    for line in open(path, encoding='utf-8'):
        t = line.strip()
        if not t or t.startswith('#'):
            continue
        if t.lower().startswith('active:'):
            on = t.split(':', 1)[1].strip().lower() in ('yes', 'true', 'on', '1')
            continue
        words.append(t)
    return ', '.join(w.strip().rstrip(',') for w in words) if on else ''
