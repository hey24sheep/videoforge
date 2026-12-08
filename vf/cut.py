"""`vf cut <episode.yaml>`: the full release cut of an episode = series intro + episode + series outro, checked,
joined, plus a phone copy under the size limit.

series.yaml:
  intro: intro/episode.yaml      shared intro spec; a text layer containing {episode} gets the episode's label
  intro: titles/intro.mp4         intro/outro may be a finished video (e.g. a vf.mograph render), joined as it is
  outro: outro/episode.yaml      shared outro spec
  release: {name: MySeries}      file name prefix (default: the series folder name)
episode.yaml:
  episode: {no: 2, title: The Visitor}    -> label "EPISODE 2: THE VISITOR"  (or episode: {label: "..."})
  release: {wrap: false}                  -> no intro/outro (a teaser/trailer): build, check, phone copy only
  release: {intro_after: <shot id>}       -> cold open: the series intro plays after that shot, not first
  release: {intro: titles/intro_ep02.mp4} -> this episode's own intro (or outro), path from the series folder

Steps (each build is cache-backed: an unchanged intro/outro re-renders in ~20 s):
  1. writes <ep>/intro/episode.yaml (the series intro with the label filled in) and builds it
  2. builds the outro, then the episode (unless --skip-build)
  3. `vf check` on the episode (exit 1 = BLOCK: the cut is still made, but marked in the summary)
  4. joins intro + episode + outro at 60 fps -> <ep>/out/<Name>_epNN_<Title>_FULL[_<fmt>].mp4 (h264 cq 19; NVENC or libx264)
  5. phone copy: HEVC (NVENC or libx265) at the bitrate that fits --phone-mb (default 28 MB, cap 4 Mb/s) -> ..._FULL_phone.mp4
  6. when every check passed: picks.yaml `released:` pins the released AI takes by clip job (vf/picks.py pin_takes)
--formats picks the release formats (no default; e.g. short or yt,short): each gets its own file and phone copy;
short keeps the old name <...>_FULL.mp4, the others add _<fmt>. A finished intro/outro video of another shape is fitted
with bars (and the log says so). Text encoders load only with --allow-encode.
Run it detached: python tools/jobwatch.py run --name <x> --env VF_GC=0 -- python -m vf cut <episode.yaml> --formats short
"""
import glob, os, re, subprocess, sys, time

import yaml

from . import enc
from .ui import UsageError

PY = sys.executable


_PATH_KEYS = ('src', 'mask', 'depth', 'wav', 'image', 'last_image', 'ref', 'xvec_ref')


def _rebase(x, src_dir, dst_dir):
    """The intro spec copied into <ep>/intro: a relative file path that exists next to the series intro (its own
    `../assets/...`) is rewritten relative to the copy; anything else (series-relative, synth:, missing) is kept."""
    if isinstance(x, dict):
        return {k: (_rebase_path(v, src_dir, dst_dir) if k in _PATH_KEYS or (k == 'music' and isinstance(v, str)) else
                    _rebase(v, src_dir, dst_dir)) for k, v in x.items()}   # `music: {src: ...}` recurses to its src
    if isinstance(x, list):
        return [_rebase(v, src_dir, dst_dir) for v in x]
    return x


def _rebase_path(p, src_dir, dst_dir):
    if not isinstance(p, str) or os.path.isabs(p) or ':' in p:
        return p
    q = os.path.join(src_dir, p)
    pat = re.sub(r'%0?\d*d', '*', p)   # a frame pattern (frames/*.png, f%03d.png) exists when it matches a file
    from .layers import vglob
    if not (vglob(os.path.join(src_dir, pat)) if pat != p or any(c in p for c in '*?') else os.path.exists(q)):
        return p
    return os.path.relpath(os.path.join(src_dir, p), dst_dir).replace(os.sep, '/')


def _ep_no(e):
    """`episode: {no: 2}`: YAML 1.1 reads an unquoted `no` key as False (the docs' own example)."""
    return e.get('no', e.get(False)) if isinstance(e, dict) else None


def _label(ep):
    e = ep.get('episode') or {}
    if e.get('label'):
        return str(e['label'])
    if _ep_no(e) and e.get('title'):
        return f"EPISODE {_ep_no(e)}: {str(e['title']).upper()}"
    return ''


def _fill(node, label):
    if isinstance(node, dict):
        return {k: _fill(v, label) for k, v in node.items()}
    if isinstance(node, list):
        return [_fill(v, label) for v in node]
    if isinstance(node, str) and '{episode}' in node:
        return node.replace('{episode}', label)
    return node


def _newest(d, fmt):
    """Newest <d>/out/*_<fmt>.mp4 (not a preview, not a release file <...>_FULL[_<fmt>][_phone].mp4 this writes)."""
    o = os.path.join(d, 'out')
    c = [os.path.join(o, f) for f in (os.listdir(o) if os.path.isdir(o) else [])
         if f.endswith(f'_{fmt}.mp4') and '_FULL' not in f]
    if not c:
        raise UsageError(f'no {fmt} render under {o}: build it first (or drop --skip-build)')
    return max(c, key=os.path.getmtime)


def _build(yaml_path, formats, log, mark=True):
    """Build every format in one run; {fmt: newest render}. Text encoders follow the caller's VF_ALLOW_ENCODE.
    mark=False: --no-watermark (the episode's `watermark: false` also covers its intro and outro)."""
    log(f'=== build {yaml_path} ({",".join(formats)})')
    t0 = time.time()
    r = subprocess.run([PY, '-m', 'vf', 'build', yaml_path, '--formats', ','.join(formats)] +
                       ([] if mark else ['--no-watermark']))
    if r.returncode:
        raise SystemExit(f'build failed: {yaml_path}')
    out = {f: _newest(os.path.dirname(yaml_path), f) for f in formats}
    for f, p in out.items():   # every build rewrites its file: an older one is a previous render, not this edit
        if os.path.getmtime(p) < t0 - 2:
            raise SystemExit(f'build wrote no new {f} render ({os.path.basename(p)} is older): {yaml_path}')
    return out


def _size(p):
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height',
                        '-of', 'csv=p=0', p], capture_output=True, text=True)
    try:
        w, h = r.stdout.strip().split(',')[:2]
        return int(w), int(h)
    except ValueError:
        return None


def _has_audio(p):
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'a', '-show_entries', 'stream=index',
                        '-of', 'csv=p=0', p], capture_output=True, text=True)
    return bool(r.stdout.strip())


def _part_dur(part):
    """Seconds a joined part lasts: its -t, or the file minus its -ss."""
    path, args = part if isinstance(part, tuple) else (part, [])
    a = dict(zip(args[::2], args[1::2]))
    if '-t' in a:
        return float(a['-t'])
    return _dur(path) - float(a.get('-ss', 0))


def _dur(p):
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', p],
                       capture_output=True, text=True)
    return float(r.stdout.strip())


def _join(parts, W, H, full, log=print):
    """Join the parts (paths, or (path, input args)) into one file; a part with no audio gets silence."""
    n = len(parts)
    fit = f'scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar=1'
    silent = [not _has_audio(p[0] if isinstance(p, tuple) else p) for p in parts]  # e.g. a title with no music
    fc = ';'.join(f'[{i}:v]{fit},fps=60,format=yuv420p[v{i}]' for i in range(n)) + ';' + ''.join(
        f'anullsrc=r=48000:cl=stereo,atrim=duration={_part_dur(parts[i]):.3f}[s{i}];' for i in range(n) if silent[i]) + \
        ''.join(f'[{i}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[a{i}];'
                for i in range(n) if not silent[i]) + \
        ''.join(f'[v{i}][{"s" if silent[i] else "a"}{i}]' for i in range(n)) + \
        f'concat=n={n}:v=1:a=1[v][a]'   # every part 48 kHz stereo: concat took the first part's format for all
    log(f'=== join {n} part(s) -> {full}')
    inputs = sum([(list(p[1]) + ['-i', p[0]]) if isinstance(p, tuple) else ['-i', p] for p in parts], [])
    subprocess.run(['ffmpeg', '-v', 'error', '-y'] + inputs +
                   ['-filter_complex', fc, '-map', '[v]', '-map', '[a]'] + enc.join() + [
                    '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', full[:-4] + '.part.mp4'], check=True)
    os.replace(full[:-4] + '.part.mp4', full)   # a failed join leaves no truncated release


def cut(episode_yaml, skip_build=False, no_check=False, phone_mb=28.0, log=print, formats=('short',)):
    """One release file (+ phone copy) per format. Returns the first format's keys (full, phone, ok, mb, dur) for
    old callers, `ok` over every format, and per-format results under `formats`."""
    from .build import check_formats
    formats = check_formats(formats)
    episode_yaml = os.path.abspath(episode_yaml)
    if not os.path.exists(episode_yaml):
        raise UsageError(f'no such episode file: {episode_yaml}')
    root = os.path.dirname(episode_yaml)
    sdir = os.path.dirname(root)
    if not os.path.exists(os.path.join(sdir, 'series.yaml')):
        raise UsageError(f'no series.yaml next to the episode folder ({sdir}): vf cut needs series/<name>/<ep>/episode.yaml')
    se = yaml.safe_load(open(os.path.join(sdir, 'series.yaml'), encoding='utf-8')) or {}
    ep = yaml.safe_load(open(episode_yaml, encoding='utf-8')) or {}
    label = _label(ep)
    try:   # the release name needs a number: `no: 1b` failed only after every build
        int(_ep_no(ep.get('episode') or {}) or 0)
    except (TypeError, ValueError):
        raise UsageError(f"episode.no must be a number, not {_ep_no(ep.get('episode') or {})!r} ({episode_yaml})")
    wrap = (ep.get('release') or {}).get('wrap', True)   # release: {wrap: false} = no series intro/outro (a trailer)
    if not wrap:
        se = dict(se, intro=None, outro=None)
    else:   # release: {intro: X, outro: Y} = this episode's own intro/outro (path from the series folder), e.g. a title card naming it
        se = dict(se, **{k: v for k, v in (ep.get('release') or {}).items() if k in ('intro', 'outro') and v})
    # a finished video (e.g. a vf.mograph title sequence) is joined as it is, no build
    vid = lambda k: se.get(k) and os.path.splitext(se[k])[1].lower() in ('.mp4', '.mov', '.mkv')
    pre_intro = os.path.join(sdir, se['intro']) if vid('intro') else None
    pre_outro = os.path.join(sdir, se['outro']) if vid('outro') else None
    se = dict(se, **({'intro': None} if pre_intro else {}), **({'outro': None} if pre_outro else {}))
    for k, p in (('intro', pre_intro), ('outro', pre_outro), ('intro', se.get('intro') and os.path.join(sdir, se['intro'])),
                 ('outro', se.get('outro') and os.path.join(sdir, se['outro']))):
        if p and not os.path.exists(p):   # before any build: the join failed on it after every format was built
            raise UsageError(f'the {k} file does not exist: {p} (series.yaml or release: {k}:, a path from the series folder)')
    after0 = (ep.get('release') or {}).get('intro_after')   # a typo failed only after every part was built
    ids = [str(x.get('id', f'shot{i + 1:02d}')) for i, x in enumerate(ep.get('shots') or []) if isinstance(x, dict)]
    if after0 is not None and ids and str(after0) not in ids:
        raise UsageError(f"release.intro_after: no shot {after0!r} in {episode_yaml} (shots: {', '.join(ids)})")
    custom = ep.get('watermark') if isinstance(ep.get('watermark'), (str, dict)) else None   # `watermark: {text: ..}`
    if (pre_intro or pre_outro) and (custom or ep.get('watermark', se.get('watermark', True)) in (False, None)
                                     or os.environ.get('VF_WATERMARK') == '0'):
        log('cut: note - a finished intro/outro video is joined as it is: its own corner mark is not changed '
            '(render it again with the mark you want, e.g. vf.mograph `watermark:`)')
    if se.get('intro'):
        intro = yaml.safe_load(open(os.path.join(sdir, se['intro']), encoding='utf-8'))
        if not label and '{episode}' in yaml.safe_dump(intro):
            raise UsageError('the series intro shows {episode}: set episode: {no, title} in ' + episode_yaml)
        intro = _fill(intro, label)
        idir = os.path.join(root, 'intro')
        intro = _rebase(intro, os.path.dirname(os.path.join(sdir, se['intro'])), idir)
        intro['series'] = '../../series.yaml'
        intro['title'] = (intro.get('title') or 'intro') + (f' ({label})' if label else '')
        if custom and 'watermark' not in intro:
            intro['watermark'] = custom   # the episode's own mark on its whole release
        os.makedirs(idir, exist_ok=True)
        ipath = os.path.join(idir, 'episode.yaml')
        with open(ipath, 'w', encoding='utf-8') as f:
            f.write('# GENERATED by `vf cut` from ' + se['intro'] + ' (edit that file, not this one)\n')
            yaml.safe_dump(intro, f, sort_keys=False, allow_unicode=True, width=200)
    ipath = os.path.join(root, 'intro', 'episode.yaml') if se.get('intro') else None
    opath = os.path.join(sdir, se['outro']) if se.get('outro') else None
    if opath and custom:   # the series outro with the episode's own mark: a copy next to the episode, like the intro
        outro = yaml.safe_load(open(opath, encoding='utf-8')) or {}
        if 'watermark' not in outro:
            odir = os.path.join(root, 'outro')
            outro = _rebase(outro, os.path.dirname(opath), odir)
            outro.update(series='../../series.yaml', watermark=custom)
            os.makedirs(odir, exist_ok=True)
            opath = os.path.join(odir, 'episode.yaml')
            with open(opath, 'w', encoding='utf-8') as f:
                f.write('# GENERATED by `vf cut` from ' + se['outro'] + ' (edit that file, not this one)\n')
                yaml.safe_dump(outro, f, sort_keys=False, allow_unicode=True, width=200)
    if skip_build:   # newest renders on disk
        b_intro = {f: _newest(os.path.dirname(ipath), f) for f in formats} if ipath else None
        b_main = {f: _newest(root, f) for f in formats}
        b_outro = {f: _newest(os.path.dirname(opath), f) for f in formats} if opath else None
    else:
        w = ep.get('watermark', se.get('watermark', True))
        mark = w is not False and w is not None   # exactly as vf/render.py watermark() reads it
        b_intro = _build(ipath, formats, log, mark) if ipath else None
        b_main = _build(episode_yaml, formats, log)
        b_outro = _build(opath, formats, log, mark) if opath else None
    name = (se.get('release') or {}).get('name') or os.path.basename(sdir).title().replace('_', '')
    e = ep.get('episode') or {}
    tag = f"ep{int(_ep_no(e)):02d}_" if _ep_no(e) else ''   # checked before the builds (_ep_tag_ok)
    title = re.sub(r'[^A-Za-z0-9]+', '', str(e.get('title', '')).title()) or os.path.basename(root)
    after = (ep.get('release') or {}).get('intro_after')
    res = {}
    for fmt in formats:
        from .spec import FORMATS
        W, H = FORMATS[fmt]['W'], FORMATS[fmt]['H']
        main = b_main[fmt]
        outro = pre_outro or (b_outro[fmt] if b_outro else None)
        parts = ([pre_intro] if pre_intro else []) + ([b_intro[fmt]] if b_intro else []) + [main] + \
                ([outro] if outro else [])
        # cold open: release: {intro_after: <shot id>} plays the episode up to the end of that shot, then the series
        # intro, then the rest of the episode. A part is a path or (path, input options).
        if after and (pre_intro or se.get('intro')) and len(parts) >= 2:
            import json
            tl = json.load(open(os.path.join(root, 'out', 'timeline.json'), encoding='utf-8'))
            hit = [s for s in tl if s['id'] == after]
            if not hit:
                raise UsageError(f'release.intro_after: no shot {after!r} in the timeline')
            fps = float(ep.get('fps', se.get('fps', 60)))   # split half a frame before the next shot's first frame
            n = int(round((hit[0]['start'] + hit[0]['dur']) * fps))   # (render.py puts frames on round(t*fps)):
            t = round((n - 0.5) / fps, 6)                             # a cut at t showed one frame of the next shot
            intro_part = parts.pop(0)
            i = parts.index(main)
            parts[i:i + 1] = [(main, ['-t', str(t)]), intro_part, (main, ['-ss', str(t)])]
            log(f'=== cold open: intro after {after} at {t:.2f} s')
        for p in (pre_intro, pre_outro):   # a finished title video of another shape gets letterboxed: say so
            if p and _size(p) and _size(p) != (W, H):
                log(f'[cut] WARN {os.path.basename(p)} is {_size(p)[0]}x{_size(p)[1]}, not {W}x{H}: fitted with bars')
        ok = True
        if not no_check:
            log(f'=== check ({fmt})')
            ok = subprocess.run([PY, '-m', 'vf', 'check', episode_yaml, '--video', main]).returncode == 0
        # short keeps the old name (<...>_FULL.mp4); other formats add their own
        full = os.path.join(root, 'out', f'{name}_{tag}{title}_FULL' + ('' if fmt == 'short' else f'_{fmt}') + '.mp4')
        _join(parts, W, H, full, log)
        dur = _dur(full)
        kbps = int(min(4000, max(500, (phone_mb * 8 * 1024 * enc.phone_overshoot()) / dur - 128)))
        phone = full[:-4] + '_phone.mp4'
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', full] + enc.phone(kbps) + ['-c:a', 'aac',
                        '-b:a', '128k', '-movflags', '+faststart', phone[:-4] + '.part.mp4'], check=True)
        os.replace(phone[:-4] + '.part.mp4', phone)
        mb = os.path.getsize(phone) / 2 ** 20
        log(f'[cut] {"PASS" if ok else "CHECK BLOCKED"}: {full} ({dur:.1f} s); phone {phone} ({mb:.1f} MB at {kbps} kb/s)')
        if mb > phone_mb + 1.5:
            log(f'[cut] WARN phone copy {mb:.1f} MB > {phone_mb} MB')
        res[fmt] = dict(full=full, phone=phone, ok=ok, mb=mb, dur=dur)
    ok = all(r['ok'] for r in res.values())
    if ok and (no_check or skip_build):
        log('[cut] takes not pinned: ' + ('--no-check' if no_check else '--skip-build (out/clip_qc.json may be a '
            'later build than these renders)'))
    elif ok:   # released: pin the takes (picks.yaml released) so later QC or heal changes never alter this episode
        from .picks import pin_takes   # the intro and outro episodes this cut built too (their own picks.yaml)
        for r in [root] + [os.path.dirname(p) for p in (ipath, opath) if p and os.path.isfile(p)]:
            try:
                pin_takes(r, log)
            except (OSError, ValueError, TypeError, AttributeError) as e:   # a hand-edited picks.yaml
                log(f'[cut] WARN takes not pinned in {r}: {e}')
    arch = None
    if ok and os.environ.get('VF_ARCHIVE', '1') != '0':   # every passed release keeps its rebuild record (vf/archive.py)
        try:
            from .archive import archive
            arch = archive(episode_yaml, log=log)
        except BaseException as e:   # never fail a release on the record; say so
            log(f'[cut] WARN archive not written: {e}')
    return dict(res[formats[0]], ok=ok, archive=arch, formats=res)
