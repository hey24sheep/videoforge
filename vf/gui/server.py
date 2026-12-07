"""vf gui server: a local web page over the same commands the CLI runs.

Nothing here makes video. Long or GPU work starts as a jobwatch job exactly as the CLI's `--detach` does
(`python -m vf build ... --detach`); quick reads run `python -m vf ... --json` and return what it prints. So the page,
the terminal and the MCP server always drive one pipeline with one set of rules (formats asked every time, one GPU job
at a time, encoders only with allow-encode, watermark on unless switched off).

Bound to 127.0.0.1. POSTs must carry JSON and, when the browser sends one, an Origin of this server, so another web
page cannot drive it. Files are served only from inside the repo.
"""
import glob, json, mimetypes, os, re, subprocess, sys, threading, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
FORMATS = ('yt', 'short', 'yt4k')
MEDIA = {'.jpg', '.jpeg', '.png', '.mp4', '.wav', '.mp3', '.m4a', '.webp'}


# ------------------------------------------------------------------ helpers
def _vf(args, timeout=600):
    """Run `python -m vf <args>`; return (exit code, output). Plain output: piped, so no colour codes."""
    env = dict(os.environ, PYTHONIOENCODING='utf-8', NO_COLOR='1')
    try:
        p = subprocess.run([PY, '-m', 'vf'] + args, cwd=ROOT, capture_output=True, text=True, encoding='utf-8',
                           errors='replace', timeout=timeout, env=env)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return 124, f'timed out after {timeout} s'


def _rel(p):
    return os.path.relpath(p, ROOT).replace('\\', '/')


def _inside(rel, roots=('',)):
    """Absolute path of a repo-relative path, or None when it leaves the repo (or the allowed sub-folders)."""
    if not rel or '\x00' in rel:
        return None
    # normpath, not realpath: series kept elsewhere are often linked (junction/symlink) into series/ on purpose; `..` is
    # still resolved, so a path cannot climb out of the repo by name
    p = os.path.normpath(os.path.join(ROOT, rel))
    for r in roots:
        base = os.path.normpath(os.path.join(ROOT, r))
        if p == base or p.startswith(base + os.sep):
            return p
    return None


def _episode_dir(rel):
    p = _inside(rel, ('series', 'examples'))
    if p and os.path.isfile(p):
        p = os.path.dirname(p)
    if not p or not os.path.isdir(p):
        raise ValueError(f'no episode folder {rel!r} under series/ or examples/')
    return p


def _gen_of(d):
    g = os.path.join(d, os.path.basename(d) + '_gen.py')
    return g if os.path.isfile(g) else None


def _title_of(yaml_path):
    try:
        for ln in open(yaml_path, encoding='utf-8'):
            m = re.match(r'title:\s*["\']?(.*?)["\']?\s*$', ln)
            if m:
                return m.group(1)
    except OSError:
        pass
    return ''


def _jw():
    from .. import status
    return status._jobwatch()


def _jobs(hours=48):
    from .. import status
    d = status.collect(hours, show_all=True)
    try:
        from ..progress import parse, fmt_eta
    except ImportError:
        parse = fmt_eta = None
    jw = _jw()
    recs = {j['id']: j for j in jw._recent(hours)}
    for r in d['jobs']:
        if 'progress' not in r and parse and r.get('log'):
            try:
                r['progress'] = parse(jw._tail(r['log'], 200000))
            except OSError:
                r['progress'] = None
        p = r.get('progress')
        if p and fmt_eta:
            p['eta_text'] = fmt_eta(p.get('eta'))
        rec = recs.get(r['id'], {})
        r['argv'] = rec.get('argv') or r.get('argv') or []
        r['started'] = rec.get('started')
        r['ended'] = rec.get('ended')
        r['rc'] = rec.get('rc')
    return d


def _busy(d=None):
    d = d or _jobs()
    return [j for j in d['jobs'] if j['status'] in ('running', 'STALLED')]


def _started(out):
    m = re.search(r'started (\S+)', out)
    return m.group(1) if m else None


# ------------------------------------------------------------------ episode state
def episodes():
    out = []
    for base in ('series', 'examples'):
        for d in sorted(glob.glob(os.path.join(ROOT, base, '*', '*'))):
            if not os.path.isdir(d):
                continue
            y = os.path.join(d, 'episode.yaml')
            g = _gen_of(d)
            if not (os.path.isfile(y) or g):
                continue
            files = [f for f in (y, g) if f and os.path.isfile(f)]
            out.append(dict(path=_rel(d), series=os.path.basename(os.path.dirname(d)), ep=os.path.basename(d),
                            title=_title_of(y) if os.path.isfile(y) else '', has_yaml=os.path.isfile(y),
                            gen=_rel(g) if g else None, changed=max(os.path.getmtime(f) for f in files),
                            furthest=_furthest(d), monitor=_monitor(_videos(d))))
    return out


def _files(d):
    o = os.path.join(d, 'out')
    return sorted(glob.glob(os.path.join(o, '*'))) if os.path.isdir(o) else []


def _videos(d):
    """mp4s in out/ by kind: preview / final per format (vf/build.py names), release / phone (vf/cut.py names)."""
    res = dict(preview={}, final={}, release={}, phone={})
    for p in _files(d):
        b = os.path.basename(p)
        if not b.endswith('.mp4'):
            continue
        st = os.stat(p)
        item = dict(path=_rel(p), name=b, mb=round(st.st_size / 2 ** 20, 1), mtime=st.st_mtime)
        if b.endswith('_phone.mp4'):
            fmt = re.search(r'_FULL(?:_(\w+?))?_phone\.mp4$', b)
            kind, f = 'phone', (fmt.group(1) or 'short') if fmt else '?'
        elif '_FULL' in b:
            fmt = re.search(r'_FULL(?:_(\w+))?\.mp4$', b)
            kind, f = 'release', (fmt.group(1) or 'short') if fmt else '?'
        elif b.endswith('_preview.mp4'):
            kind, f = 'preview', b[:-len('_preview.mp4')].rsplit('_', 1)[-1]
        else:
            kind, f = 'final', b[:-4].rsplit('_', 1)[-1]
        if f in FORMATS and (f not in res[kind] or res[kind][f]['mtime'] < item['mtime']):
            res[kind][f] = item
    return res


def _furthest(d):
    o = os.path.join(d, 'out')
    v = _videos(d)
    for name, ok in (('release', bool(v['release'])), ('check', os.path.isfile(os.path.join(o, 'check.json'))),
                     ('final', bool(v['final'])), ('preview', bool(v['preview'])),
                     ('keyframes', os.path.isfile(os.path.join(o, 'keyframes_sheet.jpg'))),
                     ('voices', os.path.isfile(os.path.join(o, 'voices.json')))):
        if ok:
            return name
    return None


# checkpoint id -> (label, job name prefix, needs formats)
STEPS = [
    ('gen', 'Generate script', 'run', False),
    ('lint', 'Lint', None, False),
    ('voices', 'Voices', 'voices', False),
    ('keyframes', 'Keyframes', 'keyframes', True),
    ('preview', 'Preview render', 'build', True),
    ('final', 'Final render', 'build', True),
    ('check', 'Check', 'check', False),
    ('release', 'Release cut', 'cut', True),
]


def _step_jobs(d, jobs):
    """The newest job of each checkpoint of this episode (job names are <cmd>_<series>_<ep>)."""
    s, e = os.path.basename(os.path.dirname(d)), os.path.basename(d)
    out = {}
    for j in jobs:      # newest first
        name = j.get('name') or ''
        argv = j.get('argv') or []
        mine = j.get('episode') and os.path.normpath(os.path.dirname(j['episode'])) == os.path.normpath(d)
        if not (mine or name.endswith(f'_{s}_{e}') or name.endswith(f'_{e}')):
            continue
        cmd = name.split('_', 1)[0]
        if cmd == 'build':
            key = 'preview' if '--preview' in argv else 'final'
        elif cmd == 'run':
            key = 'gen' if 'gen' in argv else 'run'
        else:
            key = {'voices': 'voices', 'keyframes': 'keyframes', 'check': 'check', 'cut': 'release'}.get(cmd)
        if key and key not in out:
            out[key] = j
    return out


def episode(rel):
    d = _episode_dir(rel)
    o = os.path.join(d, 'out')
    y = os.path.join(d, 'episode.yaml')
    g = _gen_of(d)
    src = max([os.path.getmtime(f) for f in (y, g) if f and os.path.isfile(f)] or [0])
    jd = _jobs()
    sj = _step_jobs(d, jd['jobs'])
    v = _videos(d)

    def fstate(mt):
        if mt is None:
            return 'todo'
        return 'stale' if mt < src - 1 else 'done'

    na = _not_needed(y)
    steps = []
    for key, label, _, needs_fmt in STEPS:
        if key == 'gen' and not g:
            continue
        info = dict(id=key, label=label, needs_formats=needs_fmt, preview=None, mtime=None)
        if key == 'voices':
            p = os.path.join(o, 'voices.json')
            if os.path.isfile(p):
                info['mtime'] = os.path.getmtime(p)
                try:
                    info['preview'] = dict(rows=json.load(open(p, encoding='utf-8')))
                except ValueError:
                    pass
            info['lines'] = _dialogue(y)
            info['picks'] = _picks(d).get('takes') or {}
        elif key == 'keyframes':
            p = os.path.join(o, 'keyframes_sheet.jpg')
            if os.path.isfile(p):
                info['mtime'] = os.path.getmtime(p)
                info['preview'] = dict(sheet=_rel(p))
            kj = os.path.join(o, 'keyframes.json')
            if os.path.isfile(kj):
                try:
                    pk = _picks(d).get('keyframes') or {}
                    shots = [dict(shot=x['shot'], image=_rel(x['image']) if x.get('image') else None,
                                  reroll=int(pk.get(x['shot']) or 0), made=int(x.get('reroll') or 0))
                             for x in json.load(open(kj, encoding='utf-8'))]
                    info['preview'] = dict(info['preview'] or {}, shots=shots)
                except (ValueError, KeyError, TypeError):
                    pass
            cq = os.path.join(o, 'cast_qc.json')
            if os.path.isfile(cq):
                info['preview'] = dict(info['preview'] or {}, cast_qc=_rel(cq))
        elif key in ('preview', 'final', 'release'):
            vids = v[key]
            if vids:
                info['mtime'] = max(x['mtime'] for x in vids.values())
                info['preview'] = dict(videos=vids, phone=v['phone'] if key == 'release' else {})
        elif key == 'check':
            p = os.path.join(o, 'check.json')
            if os.path.isfile(p):
                info['mtime'] = os.path.getmtime(p)
                try:
                    c = json.load(open(p, encoding='utf-8'))
                    c['video'] = _rel(c['video']) if c.get('video') else None
                    info['preview'] = c
                    info['blocked'] = not c.get('pass_', True)
                except ValueError:
                    pass
        elif key == 'gen' and os.path.isfile(y):
            info['mtime'] = os.path.getmtime(y)
        info['state'] = 'todo' if key == 'lint' else fstate(info['mtime'])
        if info.get('blocked') and info['state'] == 'done':
            info['state'] = 'blocked'
        if key == 'gen' and info['mtime'] is not None and g and info['mtime'] >= os.path.getmtime(g) - 1:
            info['state'] = 'done'
        if key in na and info['state'] == 'todo':
            info['state'], info['na'] = 'na', na[key]
        j = sj.get(key)
        if j:
            info['job'] = dict(id=j['id'], status=j['status'], progress=j.get('progress'), step=j.get('step'),
                               stage=j.get('stage'), last=j.get('last'), cause=j.get('cause'), elapsed=j.get('elapsed'))
            if j['status'] in ('running', 'STALLED'):
                info['state'] = 'running'
            elif j['status'] in ('FAILED', 'KILLED', 'STOPPED') and (j.get('ended') or 0) > (info['mtime'] or 0):
                info['state'] = 'failed'
        steps.append(info)
    return dict(path=_rel(d), series=os.path.basename(os.path.dirname(d)), ep=os.path.basename(d),
                monitor=_monitor(v), reel=_reel(y, d),
                title=_title_of(y), has_yaml=os.path.isfile(y), yaml=_rel(y) if os.path.isfile(y) else None,
                gen=_rel(g) if g else None, steps=steps, busy=[j['id'] for j in _busy(jd)],
                files=[dict(path=_rel(p), name=os.path.basename(p), mb=round(os.path.getsize(p) / 2 ** 20, 2))
                       for p in _files(d) if os.path.isfile(p)])


def _picks(d):
    try:
        from ..picks import load
        return load(d)
    except Exception:
        return {}


def _not_needed(y):
    """{step: why} for checkpoints this episode does not use: no voiced line -> voices, no `gen:` shot -> keyframes."""
    try:
        from .. import spec as S
        from ..build import voice_of
        sp = S.load(y)
    except Exception:
        return {}
    na = {}
    if not any(d.get('wav') or voice_of(sp, d) for d in sp['dialogue']):
        na['voices'] = 'no voiced lines in this episode (captions only)'
    if not any(s.get('gen') for s in sp['shots']):
        na['keyframes'] = 'no AI shots (gen:) in this episode'
    return na


def _monitor(v):
    """The newest watchable render: release, else final, else preview (newest file of that kind)."""
    for kind in ('release', 'final', 'preview'):
        if v[kind]:
            x = max(v[kind].values(), key=lambda x: x['mtime'])
            return dict(x, kind=kind, fmt=next(f for f, y in v[kind].items() if y is x))
    return None


def _reel(y, d):
    """Shots (id, start, dur, ai, talk) and dialogue (who, at, text) for the timeline strip: the last render's
    out/timeline.json when it is newer than the episode, else the spec's own times."""
    shots, lines, total = [], [], 0.0
    try:
        from .. import spec as S
        sp = S.load(y)
        shots = [dict(id=s['id'], start=s.get('start', 0), dur=s.get('dur', 0), ai=bool(s.get('gen')),
                      talk=bool((s.get('gen') or {}).get('talk'))) for s in sp['shots']]
        lines = [dict(who=x.get('who', ''), at=x.get('at'), text=x.get('text', ''), dur=x.get('dur'))
                 for x in sp['dialogue']]
    except Exception:
        pass
    tl = os.path.join(d, 'out', 'timeline.json')
    if os.path.isfile(tl) and os.path.isfile(y) and os.path.getmtime(tl) >= os.path.getmtime(y):
        try:
            got = {r['id']: r for r in json.load(open(tl, encoding='utf-8'))}
            for s in shots:
                if s['id'] in got:
                    s['start'], s['dur'] = got[s['id']]['start'], got[s['id']]['dur']
        except (ValueError, KeyError, TypeError):
            pass
    if shots:
        total = max(s['start'] + s['dur'] for s in shots)
    return dict(shots=shots, lines=lines, runtime=round(total, 2))


_THUMB_LOCK = threading.Lock()


def thumb(video_rel, t, h=180):
    """A JPEG frame of a render at t seconds, cached in <ep>/out/.thumbs (keyed on the file's mtime)."""
    p = _inside(video_rel, ('series', 'examples'))
    if not p or not p.endswith('.mp4') or not os.path.isfile(p):
        raise ValueError('no such render')
    h = max(60, min(int(h), 720))
    t = max(0.0, float(t))
    out = os.path.join(os.path.dirname(p), '.thumbs')
    os.makedirs(out, exist_ok=True)
    f = os.path.join(out, f"{os.path.basename(p)[:-4]}_{int(os.path.getmtime(p))}_{t:.2f}_{h}.jpg")
    if not os.path.isfile(f):
        from ..render import ffmpeg
        with _THUMB_LOCK:   # one ffmpeg at a time: a page of posters must not start dozens
            subprocess.run([ffmpeg(), '-v', 'error', '-y', '-ss', f'{t:.2f}', '-i', p, '-frames:v', '1',
                            '-vf', f'scale=-2:{h}', '-q:v', '4', f], capture_output=True, timeout=60)
    if not os.path.isfile(f):
        raise ValueError('could not read a frame there')
    return f


def _dialogue(y):
    """Dialogue lines of the episode (who, at, text) for the voices card; empty when the spec does not load."""
    try:
        import yaml
        doc = yaml.safe_load(open(y, encoding='utf-8')) or {}
        return [dict(who=x.get('who', ''), at=x.get('at'), dur=x.get('dur'), text=x.get('text', ''))
                for x in doc.get('dialogue') or [] if isinstance(x, dict)]
    except Exception:
        return []


# ------------------------------------------------------------------ vf setup (machine scan)
_SETUP = dict(running=False, line='', error=None)
_SETUP_LOCK = threading.Lock()


def setup_state():
    """The running scan's step (from `progress setup i/n name` lines) and the last result (cache/setup.json)."""
    p = os.path.join(ROOT, 'cache', 'setup.json')
    res = None
    if os.path.isfile(p):
        try:
            res = json.load(open(p, encoding='utf-8'))
        except ValueError:
            res = None
    m = re.match(r'progress setup (\d+)/(\d+) (.*)', _SETUP['line'] or '')
    return dict(ok=True, running=_SETUP['running'], error=_SETUP['error'],
                step=dict(i=int(m.group(1)), n=int(m.group(2)), name=m.group(3)) if m else None,
                result=res, age=time.time() - res['when'] if res and res.get('when') else None)


def setup_scan(deep=False):
    with _SETUP_LOCK:
        if _SETUP['running']:
            return dict(ok=True, already=True)
        _SETUP.update(running=True, line='', error=None)

    def work():
        try:
            env = dict(os.environ, PYTHONIOENCODING='utf-8', NO_COLOR='1')
            p = subprocess.Popen([PY, '-m', 'vf', 'setup', '--json'] + (['--deep'] if deep else []), cwd=ROOT, env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding='utf-8',
                                 errors='replace')
            out = []
            t = threading.Thread(target=lambda: out.append(p.stdout.read()), daemon=True)
            t.start()
            for line in p.stderr:
                _SETUP['line'] = line.strip()
            p.wait(timeout=180)
            t.join(5)
            if p.returncode not in (0, 1):
                _SETUP['error'] = (''.join(out) or 'vf setup failed').strip().splitlines()[-1][:300]
        except Exception as e:
            _SETUP['error'] = f'{type(e).__name__}: {e}'
        finally:
            _SETUP['running'] = False
    threading.Thread(target=work, daemon=True).start()
    return dict(ok=True)


def setup_apply():
    """Apply the last scan's suggestions (no names from the browser: vf setup decides and vf config checks)."""
    rc, out = _vf(['setup', '--apply', '--last', '--json'], timeout=60)
    try:
        d = json.loads(out[out.index('{'):])
        return dict(ok=rc == 0, applied=d.get('applied', []),
                    error=None if rc == 0 else '; '.join(x['error'] for x in d.get('applied', []) if x.get('error')))
    except ValueError:
        return dict(ok=False, error=(out.splitlines() or ['vf setup failed'])[-1])


# ------------------------------------------------------------------ actions
def start(body):
    """Start a checkpoint as a background job. Returns {ok, job} or {ok: False, error, hint}."""
    step = body.get('step')
    d = _episode_dir(body.get('episode', ''))
    y = os.path.join(d, 'episode.yaml')
    fmts = [f for f in body.get('formats') or [] if f in FORMATS]
    ids = {s[0]: s for s in STEPS}
    if step not in ids or step == 'lint':
        return dict(ok=False, error=f'unknown step {step!r}')
    if ids[step][3] and not fmts:
        return dict(ok=False, error='Choose at least one format first.',
                    hint='yt = 16:9 1080p, short = 9:16 1080x1920, yt4k = 16:9 4K')
    busy = _busy()
    if busy:
        return dict(ok=False, error=f'{busy[0]["name"] or busy[0]["id"]} is still running.',
                    hint='One GPU job at a time on the 8 GB card. Wait for it, or stop it on the Jobs page.')
    extra = (['--allow-encode'] if body.get('allow_encode') else []) + \
            (['--no-watermark'] if body.get('no_watermark') else [])
    f = ['--formats', ','.join(fmts)] if fmts else []
    if step == 'gen':
        args = ['run', _rel(_gen_of(d) or y), '--until', 'gen', '--detach']
    elif step == 'voices':
        args = ['voices', _rel(y), '--detach']
    elif step == 'keyframes':
        args = ['keyframes', _rel(y), '--detach'] + f + (['--allow-encode'] if body.get('allow_encode') else [])
    elif step == 'preview':
        args = ['build', _rel(y), '--preview', '--detach'] + f + extra
    elif step == 'final':
        args = ['build', _rel(y), '--detach'] + f + extra
    elif step == 'release':
        args = ['cut', _rel(y), '--detach'] + f + extra + (['--skip-build'] if body.get('skip_build') else [])
    elif step == 'check':   # vf check has no --detach: start it under jobwatch the way the MCP server does
        name = f'check_{os.path.basename(os.path.dirname(d))}_{os.path.basename(d)}'
        p = subprocess.run([PY, os.path.join('tools', 'jobwatch.py'), 'run', '--name', name, '--', PY, '-m', 'vf',
                            'check', _rel(y)], cwd=ROOT, capture_output=True, text=True, encoding='utf-8',
                           errors='replace')
        out = (p.stdout + p.stderr).strip()
        jid = _started(out)
        return dict(ok=bool(jid), job=jid, output=out, error=None if jid else 'The check did not start.')
    if step != 'gen' and not os.path.isfile(y):
        return dict(ok=False, error='This episode has no episode.yaml yet.',
                    hint='Run "Generate script" first: it writes episode.yaml from the _gen.py file.')
    rc, out = _vf(args, timeout=120)
    jid = _started(out)
    if not jid:
        return dict(ok=False, error=out.splitlines()[-1] if out else f'exit {rc}', output=out)
    return dict(ok=True, job=jid, output=out, command='vf ' + ' '.join(args))


def run_pipeline(body):
    """`vf run <target> --formats F --until STAGE --detach` (gen, lint, voices, keyframes, cut, framecheck)."""
    d = _episode_dir(body.get('episode', ''))
    target = _gen_of(d) or os.path.join(d, 'episode.yaml')
    until = body.get('until') or 'keyframes'
    fmts = [f for f in body.get('formats') or [] if f in FORMATS]
    if until in ('keyframes', 'cut', 'framecheck') and not fmts:
        return dict(ok=False, error='Choose at least one format first.')
    if _busy():
        return dict(ok=False, error='Another job is still running.', hint='One GPU job at a time.')
    args = ['run', _rel(target), '--until', until, '--detach'] + (['--formats', ','.join(fmts)] if fmts else []) + \
           (['--preview'] if body.get('preview') else []) + (['--allow-encode'] if body.get('allow_encode') else [])
    rc, out = _vf(args, timeout=120)
    jid = _started(out)
    return dict(ok=bool(jid), job=jid, output=out, error=None if jid else (out.splitlines() or [f'exit {rc}'])[-1])


def log_tail(jid, n=400):
    jw = _jw()
    p = os.path.join(jw.JOBS, os.path.basename(jid) + '.json')
    j = jw._load(p)
    if not j:
        return dict(ok=False, error=f'no job {jid}')
    try:
        text = open(j['log'], 'rb').read()[-400000:].decode('utf-8', 'replace').replace('\r', '\n')
    except OSError:
        text = ''
    lines = [x for x in text.splitlines() if x.strip()][-n:]
    c = jw.classify(j, 12)
    return dict(ok=True, id=jid, status=c['status'], cause=(c['cause'] or {}).get('label'),
                hint=(c['cause'] or {}).get('hint'), lines=lines, argv=j.get('argv'))


# ------------------------------------------------------------------ HTTP
class H(BaseHTTPRequestHandler):
    server_version = 'vf-gui'

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        b = json.dumps(obj, default=str).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(b)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(b)

    def _host_ok(self):
        host = (self.headers.get('Host') or '').split(':')[0]
        return host in ('127.0.0.1', 'localhost')

    def do_GET(self):
        if not self._host_ok():
            return self._json(dict(ok=False, error='bad host'), 403)
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path in ('/', '/index.html'):
                b = open(os.path.join(HERE, 'index.html'), 'rb').read()
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(b)))
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Content-Security-Policy', "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                                 "script-src 'self' 'unsafe-inline'; img-src 'self' data:; media-src 'self'")
                self.end_headers()
                return self.wfile.write(b)
            if u.path == '/media':
                return self._media(q.get('p', ''))
            if u.path == '/thumb':
                return self._media(_rel(thumb(q.get('v', ''), q.get('t', 0), q.get('h', 180))))
            if u.path == '/api/episodes':
                return self._json(dict(ok=True, episodes=episodes()))
            if u.path == '/api/episode':
                return self._json(dict(ok=True, **episode(q.get('path', ''))))
            if u.path == '/api/jobs':
                return self._json(dict(ok=True, **_jobs(float(q.get('hours', 48)))))
            if u.path == '/api/log':
                return self._json(log_tail(q.get('id', ''), int(q.get('n', 400))))
            if u.path in ('/api/doctor', '/api/config', '/api/thermal'):
                cmd = u.path.rsplit('/', 1)[1]
                rc, out = _vf([cmd, '--json'], timeout=180)
                try:
                    return self._json(dict(ok=True, data=json.loads(out[out.index('{') if cmd != 'config' else out.index('['):])))
                except ValueError:
                    return self._json(dict(ok=False, error=out[-2000:]))
            if u.path == '/api/setup':
                return self._json(setup_state())
            if u.path == '/api/formats':
                from .. import spec as S
                return self._json(dict(ok=True, formats=[dict(id=k, **v) for k, v in S.FORMATS.items()]))
            if u.path == '/api/styles':
                rc, out = _vf(['styles'])
                return self._json(dict(ok=rc == 0, text=out))
            return self._json(dict(ok=False, error='not found'), 404)
        except (ValueError, KeyError) as e:
            return self._json(dict(ok=False, error=str(e)), 400)
        except BrokenPipeError:
            pass

    def do_POST(self):
        origin = self.headers.get('Origin')
        if not self._host_ok() or (origin and urlparse(origin).hostname not in ('127.0.0.1', 'localhost')) \
                or 'application/json' not in (self.headers.get('Content-Type') or ''):
            return self._json(dict(ok=False, error='refused: local JSON requests only'), 403)
        try:
            body = json.loads(self.rfile.read(int(self.headers.get('Content-Length') or 0)) or b'{}')
            p = urlparse(self.path).path
            if p == '/api/start':
                return self._json(start(body))
            if p == '/api/run':
                return self._json(run_pipeline(body))
            if p == '/api/lint':
                d = _episode_dir(body.get('episode', ''))
                y = os.path.join(d, 'episode.yaml')
                if not os.path.isfile(y):
                    return self._json(dict(ok=False, error='No episode.yaml yet: run "Generate script" first.'))
                rc, out = _vf(['lint', _rel(y)], timeout=120)
                return self._json(dict(ok=rc == 0, rc=rc, output=out))
            if p == '/api/new':
                args = ['new', str(body.get('series', '')).strip(), str(body.get('ep', '')).strip(),
                        '--no', str(int(body.get('no') or 0)), '--title', str(body.get('title', '')).strip()]
                rc, out = _vf(args)
                return self._json(dict(ok=rc == 0, output=out, error=None if rc == 0 else out.splitlines()[-1]))
            if p == '/api/setup/scan':
                return self._json(setup_scan(bool(body.get('deep'))))
            if p == '/api/setup/apply':
                return self._json(setup_apply())
            if p == '/api/pick':
                d = _episode_dir(body.get('episode', ''))
                kind = body.get('kind')
                if kind not in ('take', 'keyframe'):
                    raise ValueError('kind must be take or keyframe')
                args = ['pick', _rel(d), kind, str(body.get('key', ''))]
                args += ['--clear'] if body.get('clear') else [str(body.get('value', ''))]
                rc, out = _vf(args, timeout=60)
                return self._json(dict(ok=rc == 0, output=out, error=None if rc == 0 else (out.splitlines() or [''])[-1]))
            if p in ('/api/stop', '/api/restart'):
                rc, out = _vf([p.rsplit('/', 1)[1], str(body.get('id', ''))], timeout=120)
                return self._json(dict(ok=rc == 0, output=out, error=None if rc == 0 else (out.splitlines() or [''])[-1]))
            if p == '/api/config':
                name = str(body.get('name', ''))
                if body.get('unset'):
                    args = ['config', 'unset', name]
                else:
                    args = ['config', 'set', name, str(body.get('value', ''))] + (['--force'] if body.get('force') else [])
                rc, out = _vf(args)
                return self._json(dict(ok=rc == 0, output=out, error=None if rc == 0 else out.splitlines()[-1],
                                       needs_force='--force' in out))
            return self._json(dict(ok=False, error='not found'), 404)
        except (ValueError, KeyError, TypeError) as e:
            return self._json(dict(ok=False, error=str(e)), 400)
        except BrokenPipeError:
            pass

    def _media(self, rel):
        p = _inside(rel)
        if not p or not os.path.isfile(p) or os.path.splitext(p)[1].lower() not in MEDIA:
            return self._json(dict(ok=False, error='no such media file in the repo'), 404)
        size = os.path.getsize(p)
        ctype = mimetypes.guess_type(p)[0] or 'application/octet-stream'
        rng = re.match(r'bytes=(\d*)-(\d*)', self.headers.get('Range') or '')
        start, end = 0, size - 1
        if rng and (rng.group(1) or rng.group(2)):
            if rng.group(1):
                start = int(rng.group(1))
                end = int(rng.group(2)) if rng.group(2) else size - 1
            else:
                start = max(0, size - int(rng.group(2)))
            end = min(end, size - 1)
            if start > end:
                self.send_response(416)
                self.send_header('Content-Range', f'bytes */{size}')
                return self.end_headers()
            self.send_response(206)
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        else:
            self.send_response(200)
        self.send_header('Content-Type', ctype)
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Length', str(end - start + 1))
        self.send_header('Cache-Control', 'no-cache')
        self.end_headers()
        with open(p, 'rb') as f:
            f.seek(start)
            left = end - start + 1
            try:
                while left > 0:
                    b = f.read(min(1 << 20, left))
                    if not b:
                        break
                    self.wfile.write(b)
                    left -= len(b)
            except (BrokenPipeError, ConnectionResetError):
                pass


def serve(port=8765, open_browser=True):
    try:
        srv = ThreadingHTTPServer(('127.0.0.1', port), H)
    except OSError as e:
        from ..ui import UsageError
        raise UsageError(f'port {port} on 127.0.0.1 is taken ({e.strerror}): vf gui --port {port + 1}, or close what '
                         'uses it (an open vf gui, or vf.mcp_server --http)')
    url = f'http://127.0.0.1:{port}/'
    print(f'vf gui: {url}  (Ctrl+C stops the page; running jobs keep going)', flush=True)
    if open_browser:
        import webbrowser
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        srv.server_close()
    return 0
