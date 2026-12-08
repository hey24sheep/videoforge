"""vf status: running and recent jobs (tools/jobwatch.py records), their `vf run` stage, last log line, and the GPU.
Builds started straight from a shell (not detached) are listed too, from cache/builds/<pid>.json.

    vf status [--hours 48] [--all] [--watch [SECONDS]] [--json]
    vf logs [JOB] [-f] [-n 40]     a job's log (default: the newest job); -f follows it
    vf stop JOB                    stop a running job (cached work is kept)
    vf restart [JOB]               rerun a job that was killed (session end, reboot) or failed on a transient cause
JOB is a job id, its start, or whole `_` parts of it (e.g. the episode name `demo_ep01`); a number is a terminal pid.
"""
import importlib.util, json, os, re, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGE = re.compile(r'^=== \[(\d+)/(\d+)\] (\S+)', re.M)   # vf run stages
STEP = re.compile(r'^--- \[(\d+)/(\d+)\] (.+)$', re.M)      # vf build steps (inside a run's cut stage, or alone)


def _jobwatch():
    spec = importlib.util.spec_from_file_location('jobwatch', os.path.join(ROOT, 'tools', 'jobwatch.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _gpu():
    import subprocess
    try:
        q = subprocess.run(['nvidia-smi', '--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu',
                            '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=15).stdout
        n, u, used, tot, t = [x.strip() for x in q.strip().splitlines()[0].split(',')]
        return dict(name=n, util=int(u), used_mb=int(used), total_mb=int(tot), temp=int(t))
    except Exception:
        return None


def _ago(sec):
    sec = max(0, int(sec))
    return f'{sec // 3600}h{sec % 3600 // 60:02d}m' if sec >= 3600 else f'{sec // 60}m{sec % 60:02d}s'


def _pid_alive(pid, since=None):
    from .procid import alive
    return alive(pid, since)


def _term_name(b):
    """`<cmd>_<series>_<ep>` of a terminal process record (the same names jobs get)."""
    ep = b.get('episode')
    ep = ep if not ep or not os.path.isdir(ep) else os.path.join(ep, 'episode.yaml')   # `vf run series/demo/ep01`
    parts = os.path.normpath(ep).split(os.sep)[-3:-1] if ep else []
    return '_'.join([b.get('cmd') or 'build'] + parts)


def _keep_evidence(b, status='killed'):
    """A terminal process that ended without cleaning up (killed, or stopped by vf stop): its log moves to jobs/ with a
    record, so vf status lists it as KILLED / STOPPED and vf logs still shows what happened (it used to be deleted)."""
    if not b.get('log') or not os.path.isfile(b['log']):
        return None
    jw = _jobwatch()
    since = b.get('since') or os.path.getmtime(b['log'])
    job = dict(id=time.strftime('%Y%m%d_%H%M%S', time.localtime(since)) + f"_{_term_name(b)}_pid{b.get('pid')}",
               name=_term_name(b) + ' (terminal)', argv=[b.get('cmd') or 'build'] + ([b['episode']] if b.get('episode') else []),
               cwd=ROOT, log=None, env={}, resumable=False, slot=False, terminal=True, started=since,
               status=status, runner_pid=None, pid=b.get('pid'), pid_since=since, restarts=0,
               rc=130 if status == 'stopped' else None, ended=time.time() if status == 'stopped' else None)
    jw._create(job)
    job['log'] = os.path.join(jw.JOBS, job['id'] + '.log')
    try:
        import shutil
        shutil.move(b['log'], job['log'])
    except OSError:
        job['log'] = b['log']
    jw._save(job)
    return job['id']


def _drop(d, pid):
    for ext in ('json', 'term', 'log'):
        try:
            os.remove(os.path.join(d, f'{pid}.{ext}'))
        except OSError:
            pass


def _shell_builds():
    """vf GPU commands running in a terminal (not under jobwatch): cache/builds/<pid>.json while they run (<pid>.term
    for vf cut / vf run, whose child builds register themselves)."""
    from . import procid
    d = procid.builds_dir()
    recs = []
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if not f.endswith(('.json', '.term')):
            continue
        try:
            b = json.load(open(os.path.join(d, f)))
        except (OSError, ValueError):
            continue
        if b.get('job'):   # a jobwatch job: listed under its own id
            continue
        if not _pid_alive(b.get('pid'), b.get('since')):   # ended without cleaning up (killed): keep its log as a job
            # claimed by an atomic rename first: two vf status calls (the GUI polls) must not both take one dead record
            src = os.path.join(d, f)
            claim = f'{src}.{os.getpid()}.claim'
            try:
                os.rename(src, claim)
            except OSError:
                continue   # another process took it
            try:
                _keep_evidence(b)
            except OSError:
                pass
            _drop(d, b.get('pid'))
            try:
                os.remove(claim)
            except OSError:
                pass
            continue
        recs.append(b)
    out = []
    for b in recs:
        if b.get('pid') == os.getpid():
            continue
        fm = b.get('formats')
        what = (f" {','.join(fm) if isinstance(fm, list) else fm}" if fm else '') + (' preview' if b.get('preview') else '')
        out.append(dict(id=f'pid {b["pid"]}', name=f'{_term_name(b)}{what} (terminal)', status='running', stage=None,
                        argv=['--preview'] if b.get('preview') else [], episode=b.get('episode'),
                        elapsed=time.time() - b.get('since', time.time()), log_age_min=None,
                        last='in a terminal: Ctrl+C there or vf stop ' + str(b['pid']) + '; --detach next time '
                             'survives closing the terminal', cause=None, log=b.get('log'), pid=b['pid'],
                        since=b.get('since'), cmd=b.get('cmd') or 'build'))
    return out


def busy(hours=48):
    """Ids of every live GPU job: the GPU job slot's holder (vf/procid.py), jobwatch jobs running or stalled, terminal
    builds: the one answer to "is the GPU in use" for --detach, doctor, the GUI and MCP."""
    sh = [b['id'] for b in _shell_builds()]
    return list(dict.fromkeys(sh + _jobwatch().busy(exclude=os.environ.get('VF_JOB_ID'), hours=hours)))


def collect(hours=48, show_all=False):
    jw = _jobwatch()
    rows = []
    for j in reversed(jw._recent(hours)):
        c = jw.classify(j, 12)
        if not show_all and c['status'] == 'ok' and len(rows) >= 8:
            continue
        tail = jw._tail(j['log'], 200000)
        st = STAGE.findall(tail)
        stage = dict(i=int(st[-1][0]), n=int(st[-1][1]), name=st[-1][2]) if st else None
        last_run = max((m.start() for m in STAGE.finditer(tail)), default=-1)
        sp = [m for m in STEP.finditer(tail) if m.start() > last_run]
        step = dict(i=int(sp[-1][1]), n=int(sp[-1][2]), name=sp[-1][3].strip()) if sp else None
        end = j.get('ended') or time.time()
        if not j.get('ended') and c['status'] not in ('running', 'STALLED') and j.get('log') and os.path.isfile(j['log']):
            end = os.path.getmtime(j['log'])   # a KILLED job records no end: its last log line is when it stopped
        from .progress import parse as _pp
        prog = _pp(tail[(max(last_run, sp[-1].start()) if sp else last_run) + 1:]) if c['status'] in ('running', 'STALLED') else None
        rows.append(dict(id=j['id'], name=j.get('name', ''), status=c['status'], stage=stage, step=step, progress=prog,
                         elapsed=end - j.get('started', end), log_age_min=c['log_age_min'],
                         last=(c['last'][-1] if c['last'] else '').strip(), cause=(c['cause'] or {}).get('label'),
                         log=j['log']))
    try:
        from .thermal import read, limits
        temps = {k: v[0] for k, v in read().items()}
        lim = limits()
    except Exception:
        temps, lim = {}, None
    return dict(jobs=_shell_builds() + rows, gpu=_gpu(), temps=temps, temp_limit=lim)


COLOUR = {'running': 'green', 'ok': 'dim green', 'STALLED': 'bold yellow', 'FAILED': 'bold red', 'KILLED': 'red',
          'STOPPED': 'dim yellow'}


def render(d):
    from . import ui
    g = d['gpu']
    if not ui.live():
        if g:
            print(f"GPU {g['name']}: {g['util']}% busy, {g['used_mb']}/{g['total_mb']} MB, {g['temp']} C")
        if d.get('temps'):
            print('temps: ' + ', '.join(f'{k} {v:.0f} C' for k, v in sorted(d['temps'].items()))
                  + (f" (pause at {d['temp_limit']['max']:.0f} C)" if d.get('temp_limit') else ''))
        for r in d['jobs']:
            s = ' / '.join(f"{x['i']}/{x['n']} {x['name']}" for x in (r['stage'], r.get('step')) if x) or '-'
            p = r.get('progress')
            if p:
                from .progress import fmt_eta
                s += f" / {p['i']}/{p['n']} {p['stage']}" + (f" eta {fmt_eta(p['eta'])}" if p['eta'] is not None else '')
            print(f"[{r['status']}] {r['id']}" + (f"  {r['name']}" if r['id'].startswith('pid ') else '') + f"  stage {s}  {_ago(r['elapsed'])}  {r['cause'] or r['last'][:100]}")
        if not d['jobs']:
            print('no jobs in this window')
        return
    from rich.table import Table
    from rich.progress_bar import ProgressBar
    from rich.console import Group
    from rich import box
    parts = []
    if g:
        bar = ProgressBar(total=g['total_mb'], completed=g['used_mb'], width=24)
        t = Table.grid(padding=(0, 1))
        t.add_row(f"[bold]GPU[/] {g['name']}", f"[cyan]{g['util']}%[/] busy", 'VRAM', bar,
                  f"{g['used_mb'] / 1024:.1f}/{g['total_mb'] / 1024:.1f} GB", f"{g['temp']} °C")
        parts.append(t)
    if d.get('temps'):
        mx = (d.get('temp_limit') or {}).get('max', 80)
        parts.append('[bold]temps[/] ' + '   '.join(
            f"{k} [{'bold red' if v >= mx else 'yellow' if v >= mx - 10 else 'green'}]{v:.0f} °C[/]"
            for k, v in sorted(d['temps'].items())) + f"   [dim]pause at {mx:.0f} °C (vf thermal)[/]")
    t = Table(box=box.SIMPLE_HEAD, header_style=f'bold {ui.ACCENT}')
    for c in ('job', 'status', 'stage', 'time', 'last line'):
        t.add_column(c, no_wrap=c != 'last line', overflow='fold' if c == 'last line' else 'ellipsis')
    for r in d['jobs']:
        bars = []
        for s in (r['stage'], r.get('step')):
            if s:
                done = s['i'] - (1 if r['status'] == 'running' else 0)
                bars.append(f"[{ui.ACCENT}]{'━' * done}[/][dim]{'━' * (s['n'] - done)}[/] {s['i']}/{s['n']} {s['name']}")
        p = r.get('progress')
        if p and p['n']:
            from .progress import fmt_eta
            w = 20
            k = round(w * p['i'] / p['n'])
            bars.append(f"[cyan]{'━' * k}[/][dim]{'━' * (w - k)}[/] {p['i']}/{p['n']} {p['stage']}"
                        + (f" [dim]eta {fmt_eta(p['eta'])}[/]" if p['eta'] is not None else ''))
        stage = '\n'.join(bars) or '[dim]-[/]'
        col = COLOUR.get(r['status'], 'white')
        quiet = f" [dim](quiet {r['log_age_min']:.0f} min)[/]" if r['status'] in ('running', 'STALLED') and r[
            'log_age_min'] else ''
        t.add_row(f"[bold]{r['name'] or r['id']}[/]\n[dim]{r['id']}[/]", f'[{col}]{r["status"]}[/]', stage,
                  _ago(r['elapsed']) + quiet, f"[red]{r['cause']}[/]" if r['cause'] else f"[dim]{r['last'][:160]}[/]")
    parts.append(t if d['jobs'] else '[dim]no jobs in this window · start one in the background with '
                                     '[/][cyan]vf build <episode> --formats short --detach[/]')
    ui.CON.print(Group(*parts))


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog='vf status', description='running and recent jobs, stage progress, GPU')
    ap.add_argument('--hours', type=float, default=48, help='window of recent jobs (default 48)')
    ap.add_argument('--all', action='store_true', help='every job in the window (default: running/failed + 8 newest)')
    ap.add_argument('--watch', nargs='?', type=_seconds, const=5, default=None, metavar='SECONDS',
                    help='refresh until Ctrl+C (default every 5 s)')
    ap.add_argument('--json', action='store_true', help='machine-readable output')
    a = ap.parse_args(_join_pid(argv))
    if a.json:
        print(json.dumps(collect(a.hours, a.all), indent=1, default=str))
        return 0
    from . import ui
    if a.watch and ui.live():
        from rich.live import Live
        try:
            with Live(console=ui.CON, auto_refresh=False) as lv:
                while True:
                    with ui.CON.capture() as cap:
                        render(collect(a.hours, a.all))
                    from rich.text import Text
                    lv.update(Text.from_ansi(cap.get() + f'\nrefresh every {a.watch:g} s · Ctrl+C to stop'),
                              refresh=True)
                    time.sleep(a.watch)
        except KeyboardInterrupt:
            return 0
    if a.watch:   # piped: a timestamped block per refresh
        try:
            while True:
                print(time.strftime('--- %H:%M:%S'))
                render(collect(a.hours, a.all))
                sys.stdout.flush()
                time.sleep(a.watch)
        except KeyboardInterrupt:
            return 0
    render(collect(a.hours, a.all))
    return 0


def _default_shell():
    """No job named: a running terminal build, when no jobwatch job is running (it is the newest work then)."""
    jw = _jobwatch()
    if any(jw.classify(j, 10 ** 9)['alive'] for j in jw._recent(48)):
        return None
    return next(iter(_shell_builds()), None)


def _join_pid(argv):
    """`vf logs pid 19360` as vf status prints the id: one argument, as if it were quoted."""
    argv = list(argv if argv is not None else sys.argv[1:])
    for i in range(len(argv) - 1):
        if argv[i] == 'pid' and argv[i + 1].isdigit():
            return argv[:i] + ['pid ' + argv[i + 1]] + argv[i + 2:]
    return argv


def _shell(key):
    """A running terminal build named by its pid (vf status shows `pid N`), or by its name (`build_demo_ep01`, `ep01`):
    a live terminal build wins over an older job record of the same episode. None otherwise."""
    k = key.replace('pid', '').strip()
    builds = _shell_builds()
    if k.isdigit():
        return next((b for b in builds if str(b['pid']) == k), None)
    jw = _jobwatch()
    return next((b for b in builds if key and jw.match_id(key, _term_name(b))), None)


def _find(jw, key, hours=48, need_alive=False, newest=False):
    """The job `key` names (jobwatch match_id: the exact id, a prefix, or whole `_` parts such as the episode name;
    the newest job when key is empty); UsageError with the choices otherwise. `newest` (logs, wait, restart): when
    several match, the running one, else the newest - an episode built twice still answers to `vf logs ep02`; vf stop
    keeps the error. A short all-digit key (`1234`, `pid 1234`) is a terminal command's pid and never falls through to
    job ids: `vf stop 1234` once stopped an unrelated job. A longer one (a start date, 20261202) is a job id part."""
    from .ui import UsageError
    k = key.replace('pid', '').strip() if key else ''
    if k.isdigit() and (len(k) <= 7 or 'pid' in key):
        dead = [j for j in reversed(jw._recent(24 * 365 * 10)) if f'_pid{k}_' in j['id'] + '_']
        if dead:   # a killed terminal build: vf status lists it under the pid it ran as
            return dead[0]
        raise UsageError(f'no running terminal command with pid {k} (vf status lists the jobs and their ids)')
    jobs = list(reversed(jw._recent(hours)))
    if key and not any(jw.match_id(key, j['id']) for j in jobs):   # older than the window: look through all of jobs/
        jobs, hours = list(reversed(jw._recent(24 * 365 * 10))), 24 * 365 * 10
    if need_alive:
        jobs = [j for j in jobs if jw.classify(j, 10 ** 9)['alive']]
    if key:
        hit = [j for j in jobs if jw.match_id(key, j['id'])]
    else:   # the running job first, else the last one started: a restarted job keeps its old (older) id
        alive = [j for j in jobs if jw.classify(j, 10 ** 9)['alive']]
        hit = alive[:1] or sorted(jobs, key=lambda j: j.get('started') or 0, reverse=True)[:1]
    if len(hit) > 1 and newest:
        alive = [j for j in hit if jw.classify(j, 10 ** 9)['alive']]
        hit = (alive or hit)[:1]
    if len(hit) == 1:
        return hit[0]
    if not hit:
        raise UsageError(f"no {'running ' if need_alive else ''}job" + (f' matching {key!r}' if key else '') +
                         (f" in the last {hours:g} h " if hours < 24 * 365 else ' ') +
                         "(vf status --hours N lists older ones)")
    raise UsageError(f'{len(hit)} jobs match {key!r}: ' + ', '.join(j['id'] for j in hit[:6]) + ' - be more specific')


def logs_main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog='vf logs', description="a job's log: the newest job unless you name one")
    ap.add_argument('job', nargs='?', default='', help='job id or a unique part of it (default: newest job)')
    ap.add_argument('-f', '--follow', action='store_true', help='keep printing new lines until Ctrl+C')
    ap.add_argument('-n', '--lines', type=int, default=40, help='lines from the end (default 40, at least 1)')
    a = ap.parse_args(_join_pid(argv))
    if a.lines < 1:
        from .ui import UsageError
        raise UsageError(f'-n {a.lines}: give the number of lines from the end, 1 or more')
    sh = _shell(a.job) if a.job else _default_shell()
    if sh:
        return _shell_log(sh, a.lines, a.follow)
    jw = _jobwatch()
    j = _find(jw, a.job, newest=True)
    from . import ui
    ui.info(f"{j['id']}  ({jw.classify(j, 12)['status']})  {j['log']}")
    with open(j['log'], 'rb') as f:
        lines = f.read().decode('utf-8', 'replace').replace('\r', '\n').splitlines()
        for ln in [x for x in lines if x.strip()][-a.lines:]:
            print(ln)
        if not a.follow:
            return 0
        try:
            while True:
                chunk = f.read()
                if chunk:
                    sys.stdout.write(chunk.decode('utf-8', 'replace').replace('\r', '\n'))
                    sys.stdout.flush()
                elif not jw.classify(j, 10 ** 9)['alive']:
                    ui.info(f"job ended: {jw.classify(jw._load(os.path.join(jw.JOBS, j['id'] + '.json')), 12)['status']}")
                    return 0
                time.sleep(1)
        except KeyboardInterrupt:
            return 0


def _shell_log(b, n=40, follow=False, quiet=False):
    """`vf logs pid N` / `vf wait pid N` for a build running in a terminal (its cache/builds/<pid>.log)."""
    from . import ui
    from .progress import parse, fmt_eta
    if not b.get('log') or not os.path.isfile(b['log']):
        raise ui.UsageError(f"{b['id']} keeps no log (started by an older vf): watch its terminal")
    if not quiet:
        ui.info(f"{b['id']}  {b['name']}  {b['log']}")
    with open(b['log'], 'rb') as f:
        if not quiet:
            for ln in [x for x in f.read().decode('utf-8', 'replace').replace('\r', '\n').splitlines() if x.strip()][-n:]:
                print(ln)
        if not follow:
            return 0
        last = None
        try:
            while _pid_alive(b['pid'], b.get('since')):
                chunk = f.read().decode('utf-8', 'replace')
                if chunk and not quiet:
                    sys.stdout.write(chunk)
                    sys.stdout.flush()
                if chunk and quiet:
                    p = parse(chunk)
                    line = p and f"{p['stage']} {p['i']}/{p['n']}" + (f" eta {fmt_eta(p['eta'])}" if p['eta'] is not None else '')
                    if line and line != last:
                        print(f'{time.strftime("%H:%M")} {line}', flush=True)
                        last = line
                time.sleep(1)
        except KeyboardInterrupt:
            return 130
    import glob
    from .procid import builds_dir
    d = builds_dir()   # its record is left behind, or vf status already moved it to a KILLED job
    moved = []   # an evidence record of THIS run (a reused pid's older record is not proof)
    for p in glob.glob(os.path.join(_jobwatch().JOBS, f"*_pid{b['pid']}_*.json")):   # _create adds a suffix
        try:
            if abs(float(json.load(open(p)).get('pid_since') or 0) - float(b.get('since') or 0)) < 2:
                moved.append(p)
        except (OSError, ValueError, TypeError):
            pass
    if glob.glob(os.path.join(d, f"{b['pid']}.json*")) + glob.glob(os.path.join(d, f"{b['pid']}.term*")) + moved:
        ui.info(f"{b['id']} was killed (it ended without cleaning up; vf status lists it as KILLED)")
        return 1
    ui.info(f"{b['id']} ended (a terminal build: its own terminal shows whether it passed)")
    return 0


def wait_main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog='vf wait', description='wait until a job ends, showing its progress; the exit code '
                                 'is the job\'s (0 ok, 1 failed or stopped; a terminal build: 1 when it was killed)')
    ap.add_argument('job', nargs='?', default='', help='job id or a unique part of it (default: newest job)')
    a = ap.parse_args(_join_pid(argv))
    sh = _shell(a.job) if a.job else _default_shell()
    if sh:
        from . import ui
        ui.info(f"waiting for {sh['id']} (Ctrl+C stops waiting, not the build)")
        return _shell_log(sh, follow=True, quiet=True)
    jw = _jobwatch()
    j = _find(jw, a.job, newest=True)
    from . import ui
    from .progress import parse, fmt_eta
    path = os.path.join(jw.JOBS, j['id'] + '.json')
    ui.info(f"waiting for {j['id']} (Ctrl+C stops waiting, not the job)")
    last = None
    try:
        while True:
            jj = jw._load(path) or j
            c = jw.classify(jj, 12)
            if not c['alive'] and c['status'] != 'running':
                break
            p = parse(jw._tail(jj['log'], 200000))
            line = f"{p['stage']} {p['i']}/{p['n']}" + (f" eta {fmt_eta(p['eta'])}" if p['eta'] is not None else '') if p else (c['last'][-1].strip()[:100] if c['last'] else '')
            if line != last:
                if ui.live():
                    ui.CON.print(f'[dim]{time.strftime("%H:%M")}[/] {line}', highlight=False)
                else:
                    print(f'{time.strftime("%H:%M")} {line}', flush=True)
                last = line
            time.sleep(5)
    except KeyboardInterrupt:
        return 130
    (ui.ok if c['status'] == 'ok' else ui.fail)(f"{j['id']}: {c['status']}" + (f" ({c['cause']['label']})" if c.get('cause') else ''))
    if ui.live():
        print('\a', end='', flush=True)   # terminal bell: the job ended
    return 0 if c['status'] == 'ok' else 1


def stop_main(argv):
    import argparse, subprocess
    ap = argparse.ArgumentParser(prog='vf stop', description='stop a running job; cached work is kept')
    ap.add_argument('job', help='job id or a unique part of it (vf status lists them)')
    ap.add_argument('--grace', type=float, default=10.0, metavar='SECONDS',
                    help='time for a clean stop (like Ctrl+C) before the whole process tree is killed (default 10)')
    a = ap.parse_args(_join_pid(argv))
    sh = _shell(a.job)
    from . import ui
    if sh:   # a command started in a terminal: Ctrl+C first, then its whole tree by force
        from .procid import kill_tree
        if not kill_tree(sh['pid'], grace=a.grace):
            ui.fail(f"pid {sh['pid']} (or one of its children) is still running: end it in the task manager")
            return 1
        from .procid import builds_dir
        b = dict(sh, log=sh.get('log'), episode=sh.get('episode'))
        try:
            _keep_evidence(b, 'stopped')
        except OSError:
            pass
        _drop(builds_dir(), sh['pid'])
        ui.ok(f"stopped the terminal {sh['cmd']} (pid {sh['pid']}); cached work is kept")
        return 0
    jw = _jobwatch()
    try:
        j = _find(jw, a.job, need_alive=True)
    except ui.UsageError:
        # not running: a KILLED / FAILED job (or one just launching) is still cancelled, so it is never restarted
        j = _find(jw, a.job)
    return subprocess.run([sys.executable, os.path.join(ROOT, 'tools', 'jobwatch.py'), 'stop', '--id', j['id'],
                           '--grace', str(a.grace), '--hours', str(24 * 365 * 10)]).returncode   # any age


def restart_main(argv):
    import argparse, subprocess
    ap = argparse.ArgumentParser(prog='vf restart', description='rerun a job that was killed (session end, reboot) or '
                                 'failed on a transient cause; only when nothing else runs and the GPU is clear')
    ap.add_argument('job', nargs='?', default='', help='job id or a unique part of it (default: any that needs it)')
    ap.add_argument('--force', action='store_true', help='restart past the restart cap or a repeated failure cause')
    a = ap.parse_args(_join_pid(argv))
    if a.job:   # checked here (a clear error); jobwatch then takes the newest matching job that needs a restart
        j = _find(_jobwatch(), a.job, newest=True)
        key = a.job if _jobwatch().match_id(a.job, j['id']) else j['id']
    args = (['--id', key] if a.job else []) + (['--force'] if a.force else [])
    return subprocess.run([sys.executable, os.path.join(ROOT, 'tools', 'jobwatch.py'), 'restart'] + args).returncode


def _seconds(v):
    """--watch SECONDS: a refresh interval above 0 (0 spun a tight sensor loop, -1 crashed in sleep)."""
    import argparse
    try:
        s = float(v)
    except ValueError:
        s = 0
    if not s > 0:
        raise argparse.ArgumentTypeError(f'--watch needs seconds above 0, not {v!r}')
    return s
