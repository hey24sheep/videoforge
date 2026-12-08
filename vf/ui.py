"""Terminal look of the vf CLI: overview screen, tables, ok/warn lines and progress bars (rich).

Without `rich`, or when output goes to a file or pipe (jobwatch logs), everything prints plain text and progress bars
draw nothing, so log lines that tools/jobwatch.py matches stay exactly as before.
"""
import contextlib, os, sys

from .brand import ACCENT   # logo purple: headings, borders, bars

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.console import Group
    from rich import box
    RICH = True
except ImportError:   # plain-text fallback
    RICH = False

# The one command table: the `vf` overview, `vf -h` and every subcommand's description and examples come from it.
# (command, one-line help, examples)
GROUPS = [
    ('Make', [
        ('gui', 'the whole path in the browser: checkpoints, previews, progress, jobs', 'vf gui'),
        ('new', 'start an episode: series/<series>/<ep>/<ep>_gen.py from a template',
         'vf new myseries ep02 --no 2 --title "The Visitor"'),
        ('run', 'the path in one go: gen, lint, voices, keyframes (stops there), cut, framecheck',
         'vf run series/myseries/ep02/ep02_gen.py --formats short\n'
         'vf run series/myseries/ep02/ep02_gen.py --formats short --until cut --detach'),
        ('voices', 'act and check every dialogue line; print their timings',
         'vf voices series/myseries/ep02'),
        ('keyframes', 'first frame of every AI shot + a contact sheet to review',
         'vf keyframes series/myseries/ep02 --formats short'),
        ('plan', 'per-shot engine, size, device and ETA for this machine (writes plan.yaml; advice only)',
         'vf plan series/myseries/ep02 --formats short'),
        ('pick', 'keep a voice take, re-roll a keyframe, pin or reject a clip take (GUI: the first two)',
         'vf pick series/myseries/ep02 take 3f9c0a1b2c3d4e5f6a7b 3f9c0a1b2c3d4e5f6a7b_04.wav\n'
         'vf pick series/myseries/ep02 keyframe s03 1\n'
         'vf pick series/myseries/ep02 keyframe s03 --clear\n'
         'vf pick series/myseries/ep02 clip s03 2\n'
         'vf pick series/myseries/ep02 clip s03 --clear\n'
         'vf pick series/myseries/ep02 reject s03 1001 --why wobble'),
        ('build', 'render an episode to one or more formats',
         'vf build series/myseries/ep02 --formats short --preview\n'
         'vf build series/myseries/ep02 --formats yt,short --detach'),
        ('cut', 'release: intro + episode + outro, checked, joined, phone copy',
         'vf cut series/myseries/ep02 --formats short'),
    ]),
    ('Check', [
        ('lint', 'authoring mistakes that cause artifacts (no GPU, seconds)',
         'vf lint series/myseries/ep02\nvf lint series/myseries/ep02 --rewrite'),
        ('check', 'gates on a render: dips, frozen frames, lip-sync, loudness', 'vf check series/myseries/ep02'),
        ('framecheck', 'learned frame checker: defect frames, shot scores, fix plan',
         'vf framecheck check series/myseries/ep02/episode.yaml'),
        ('tune', 'learn QC thresholds and fix order from your picks (bounded, resettable)',
         'vf tune series/myseries\nvf tune series/myseries --apply\nvf tune series/myseries --reset'),
        ('judge', 'open-model judges: script, dialogue, music, clip, image, video',
         'vf judge clip out/shot03.mp4 --q "Is there a person in frame?=no"'),
        ('script-qa', 'score script drafts with the local rubric',
         'vf script-qa draft_a.md draft_b.md --bible series/myseries/bible.md'),
        ('script-judge', 'persona judge prompts + score table',
         'vf script-judge transcript series/myseries/ep02/episode.yaml'),
    ]),
    ('Jobs', [
        ('status', 'running and recent jobs, stage, GPU, temperatures', 'vf status --watch'),
        ('logs', "a job's log; -f follows it", 'vf logs ep02 -f'),
        ('wait', 'wait for a job to end, with its progress and ETA', 'vf wait ep02'),
        ('stop', 'stop a running job (cached work is kept)', 'vf stop ep02'),
        ('restart', 'rerun a job a reboot or session end killed', 'vf restart'),
    ]),
    ('Setup', [
        ('setup', 'scan this machine: what it can run, where the AI folders are, settings to fix',
         'vf setup\nvf setup --apply --last\nvf setup --json\nvf setup --download'),
        ('doctor', 'is everything installed? one line per part, with the fix; the hardware tier', 'vf doctor'),
        ('config', 'every VF_* setting: value, source, default; get / set / unset',
         'vf config --group thermal\nvf config set VF_ENCODER cpu'),
        ('thermal', 'CPU / GPU / RAM temperatures and the limits jobs keep to', 'vf thermal --watch'),
        ('archive', 'keep what an episode was made from, so a lost render can be remade',
         'vf archive series/myseries/ep02/episode.yaml'),
        ('gc', 'cache files no build uses any more (--apply: move to the bin)', 'vf gc\nvf gc --apply'),
        ('formats', 'output formats', 'vf formats'),
        ('styles', 'visual styles', 'vf styles'),
    ]),
]
COMMANDS = {c: (h, ex) for _, cmds in GROUPS for c, h, ex in cmds}
# Commands that parse their own arguments: command -> (module in vf/, function). vf/__main__.py starts the LIGHT ones
# without the render stack; vf/build.py main() dispatches the rest; every other command is a build.py subparser.
OWN = {'status': ('status', 'main'), 'logs': ('status', 'logs_main'), 'wait': ('status', 'wait_main'),
       'stop': ('status', 'stop_main'), 'restart': ('status', 'restart_main'), 'config': ('config', 'main'),
       'thermal': ('thermal', 'main'), 'pick': ('picks', 'main'), 'setup': ('setup', 'main'),
       'archive': ('archive', 'main'), 'judge': ('judge', 'main'), 'framecheck': ('framecheck', 'main'),
       'script-judge': ('scriptjudge', 'main'), 'gui': ('gui', 'main'), 'tune': ('tune', 'main')}
LIGHT = ('status', 'logs', 'wait', 'stop', 'restart', 'config', 'thermal', 'pick', 'setup', 'tune')


def help_argv(argv):
    """`vf help` -> ['-h'] (the overview); `vf help <command>` -> [command, '-h'], for every command."""
    if argv[:1] == ['help']:
        return [argv[1], '-h'] if len(argv) > 1 else ['-h']
    return argv


# VF_CWD / --detach path handling: which arguments are paths. Options not listed take no value; values of the other
# options (--formats short) are never paths, even when a file of that name exists.
VALUE_OPTS = {'--formats', '--until', '--video', '--phone-mb', '--no', '--title', '--bible', '--ref', '--hours', '-n',
              '--lines', '--group', '--grace', '--port', '--q', '--target', '--avoid', '--frames', '--text',
              '--direction', '--context', '--entry', '--out', '--premise', '--kind', '--id', '--stall-min', '--genre',
              '--why'}
PATH_OPTS = {'--video', '--bible', '--ref', '--context', '--out', '--premise'}
PATH_CMDS = {'build', 'keyframes', 'voices', 'lint', 'check', 'cut', 'run', 'archive', 'script-qa', 'plan',
             'tune'}   # every positional
SUB_CMDS = {'judge', 'framecheck', 'script-judge'}   # positionals after the sub-command, when the file exists


def cwd_args(argv, fix):
    """argv with every path argument passed through fix(arg, new_ok): positional paths of the command and values of
    path options, in both `--opt v` and `--opt=v` forms. new_ok=False: a sub-command's argument that may not be a
    path at all (judge critics script). argv[0] is the command."""
    if not argv:
        return argv
    cmd = argv[0]
    vals, paths = VALUE_OPTS | ({'--json'} if cmd == 'script-qa' else set()), PATH_OPTS | (
        {'--json'} if cmd == 'script-qa' else set())
    out, pos, i = [cmd], [], 1
    while i < len(argv):
        x = argv[i]
        if x == '--':
            out += argv[i:]
            break
        if x.startswith('-') and len(x) > 1 and not x[1:2].isdigit():
            opt, eq, v = x.partition('=')
            if eq:
                out.append(f'{opt}={fix(v, True)}' if opt in paths else x)
            else:
                out.append(x)
                if opt in vals and i + 1 < len(argv):
                    i += 1
                    out.append(fix(argv[i], True) if opt in paths else argv[i])
            i += 1
            continue
        k = len(pos)
        if cmd in PATH_CMDS or (cmd == 'pick' and k == 0) or (cmd == 'config' and k == 1 and pos[0] in ('export', 'import')):
            x = fix(x, True)
        elif cmd in SUB_CMDS and k >= 1:
            x = fix(x, False)
        pos.append(argv[i])
        out.append(x)
        i += 1
    return out
FLOW = 'new  ->  run --formats short  ->  review the sheet  ->  build --preview  ->  check  ->  cut'


def suggest(word):
    """'did you mean' for a mistyped command."""
    import difflib
    return difflib.get_close_matches(word, list(COMMANDS) + ['clean'], 3, 0.5)


def examples(cmd):
    """argparse epilog: the command's examples."""
    ex = COMMANDS.get(cmd, ('', ''))[1]
    return ('examples:\n' + '\n'.join('  ' + x for x in ex.split('\n'))) if ex else None


def _console():
    if not RICH:
        return None
    return Console(highlight=False, soft_wrap=False)


CON = _console()


def live():
    """True when progress bars and colour make sense: rich is installed and stdout is a terminal."""
    return bool(CON and CON.is_terminal and os.environ.get('VF_PLAIN') != '1')


GLYPH = {'ok  ': '✔', 'warn': '!', 'FAIL': '✘', 'info': 'i', 'hint': '→', 'next': '→', 'no  ': '✘'}


def _line(style, mark, msg):
    if CON and live():
        from rich.markup import escape
        CON.print(f'[{style}]{GLYPH.get(mark, mark)}[/] {escape(str(msg))}', highlight=False)
    else:
        print(f'{mark} {msg}')


def ok(msg):
    _line('green', 'ok  ', msg)


def warn(msg):
    _line('yellow', 'warn', msg)


class UsageError(Exception):
    """A user mistake or missing input (bad argument, no such file, nothing rendered yet): run_main prints one FAIL
    line and exits 2, never a traceback. Exit 1 stays for a gate that failed (lint errors, check BLOCK)."""


def fail(msg):
    _line('bold red', 'FAIL', msg)


def mark_line(status, msg):
    """A yes / partial / no row (vf setup): green tick, yellow !, red cross; `ok  ` / `warn` / `no  ` in logs."""
    _line(*{'yes': ('green', 'ok  '), 'partial': ('yellow', 'warn'), 'no': ('red', 'no  ')}[status], msg)


def info(msg):
    _line('cyan', 'info', msg)


def next_step(msg):
    """The one command that usually comes next (dim on a terminal; 'next' in logs)."""
    _line('dim', 'next', msg)


def table(headers, rows, title=None):
    """A simple aligned table: rich on a terminal, padded plain text (widths from the data) in logs."""
    rows = [[str(c) for c in r] for r in rows]
    if not live():
        w = [max([len(h)] + [len(r[i]) for r in rows]) for i, h in enumerate(headers)]
        if title:
            print(title)
        print('  '.join(h.ljust(w[i]) for i, h in enumerate(headers)).rstrip())
        for r in rows:
            print('  '.join(c.ljust(w[i]) for i, c in enumerate(r)).rstrip())
        return
    from rich.markup import escape
    t = Table(box=box.SIMPLE_HEAD, header_style=f'bold {ACCENT}', title=title, title_justify='left',
              title_style='bold')
    for i, h in enumerate(headers):
        t.add_column(h, style='bold cyan' if i == 0 else None, no_wrap=i == 0)
    for r in rows:
        t.add_row(*[escape(c) for c in r])
    CON.print(t)


HINTS = [   # (exception type name, text in the message, hint)
    ('ModuleNotFoundError', '', 'a Python package is missing: run `vf doctor` (docs/setup.md step 2 installs the render deps)'),
    ('FileNotFoundError', 'series.yaml', 'an episode lives at series/<series>/<ep>/episode.yaml, next to series.yaml'),
    ('OSError', 'cannot open resource', 'a font named by a text layer is missing: install it, put the .ttf in '
                                        'fonts/, or set the layer font: to a .ttf path'),
    ('FileNotFoundError', '', 'check the path (vf takes an episode.yaml or its folder)'),
    ('YAMLError', '', 'the YAML is malformed at the line above: fix the indentation or quoting'),
    ('ScannerError', '', 'the YAML is malformed at the line above: fix the indentation or quoting'),
    ('ParserError', '', 'the YAML is malformed at the line above: fix the indentation or quoting'),
    ('KeyError', 'unknown style', 'vf styles lists them'),
    ('EncodeRefused', '', 'rerun with --allow-encode once the new prompts are intended'),
]


def run_main(fn):
    """Run a CLI entry point. A usage mistake (UsageError, argparse) prints one FAIL line plus a hint and exits 2; an
    unexpected exception (an internal error) prints the same and exits 1, so scripts can tell them apart. Inside a jobwatch job (VF_JOB=1) the
    full traceback comes first, because tools/jobwatch.py classifies failures from it. VF_DEBUG=1: always the traceback."""
    import traceback, argparse

    def _arg_error(parser, message):   # argparse's own "usage: ... error:" -> the same FAIL line as every other mistake
        fail(f'{message}')
        _line('dim', 'hint', f'{parser.prog} -h shows the options')
        sys.exit(2)
    argparse.ArgumentParser.error = _arg_error
    try:
        return fn()
    except UsageError as e:
        fail(str(e))
        sys.exit(2)
    except BrokenPipeError:   # `vf ... | head`: the reader left; stop quietly
        try:
            sys.stdout = open(os.devnull, 'w')
        except OSError:
            pass
        sys.exit(0)
    except KeyboardInterrupt:
        print()
        warn('stopped (Ctrl+C); cached work is kept')
        sys.exit(130)
    except Exception as e:   # SystemExit passes through untouched
        if os.environ.get('VF_DEBUG') == '1' or os.environ.get('VF_JOB') == '1':   # job logs keep it (jobwatch)
            traceback.print_exc()
        kind = type(e).__name__
        msg = str(e.args[0]) if isinstance(e, KeyError) and e.args else str(e)
        fail(f'{kind}: {msg}' if kind not in ('SystemExit',) else msg)
        bases = {c.__name__ for c in type(e).__mro__}
        hint = next((h for k, t, h in HINTS if k in bases and t in msg), None)
        if hint:
            _line('dim', 'hint', hint)
        if os.environ.get('VF_DEBUG') != '1' and os.environ.get('VF_JOB') != '1':
            _line('dim', '    ', 'VF_DEBUG=1 shows the full traceback')
        sys.exit(1)   # an internal error, not a usage mistake (2)


def version():
    import re   # the repo's pyproject.toml first: installed metadata goes stale on a source checkout
    try:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        m = re.search(r'^version\s*=\s*"([^"]+)"', open(os.path.join(root, 'pyproject.toml'), encoding='utf-8').read(), re.M)
        if m:
            return m.group(1)
    except OSError:
        pass
    try:
        from importlib.metadata import version as v
        return v('videoforge')
    except Exception:
        return '?'


def overview():
    """`vf` with no command (and `vf -h`): what it is, the usual path, the commands by group, where to look next."""
    if not live():
        print(f'videoforge {version()}: cached local GPU pipeline for AI series episodes')
        print(f'\nusual path: {FLOW}')
        for g, cmds in GROUPS:
            print(f'\n{g}:')
            for c, h, _ in cmds:
                print(f'  {c:13s} {h}')
        print('\nvf <command> -h: options and examples.   VF_DEBUG=1: full tracebacks.')
        return
    from rich.text import Text
    from . import brand
    kind, light = brand.protocol(), brand.light_terminal()
    if kind in ('sixel', 'kitty', 'iterm'):   # the real logo image, above the panel
        CON.file.write(brand.image(kind, light) + '\n')
        CON.file.flush()
        art = None
    elif kind in ('blocks', 'halfblocks') and CON.color_system == 'truecolor':
        art = brand.logo(CON.width - 6)
    else:
        art = None
    tag = Text.assemble(('cached local GPU pipeline for AI series episodes', 'dim'), ('  ' + version(), 'dim'))
    head = Group(art, tag) if art else tag
    flow = Text()
    for i, step in enumerate(FLOW.split('  ->  ')):
        flow.append(('  →  ' if i else ''), style='dim')
        flow.append(step, style='italic' if step.startswith('review') else 'bold cyan')
    CON.print(Panel(Group(head, Text(), Text('usual path', style='bold'), flow), border_style=ACCENT,
                    box=box.ROUNDED, expand=False, padding=(0, 2)))
    t = Table(box=None, show_header=False, padding=(0, 1), pad_edge=False)
    t.add_column(no_wrap=True, min_width=14)
    t.add_column()
    for g, cmds in GROUPS:
        t.add_row('', '')
        t.add_row(f'[bold {ACCENT}]{g}[/]', '')
        for c, h, _ in cmds:
            t.add_row(f'  [bold cyan]{c}[/]', h)
    CON.print(t)
    CON.print()
    CON.print('[dim]vf <command> -h  options and examples   ·   VF_DEBUG=1  full tracebacks[/]')


def config_table(rows, path):
    """rows: [(name, value, source, default, group, help)]. One section per group; values are never cut."""
    if not live():
        w = max(len(r[0]) for r in rows)
        wv = min(48, max(len(r[1]) for r in rows))
        last = None
        for n, v, s, d, g, h in rows:
            if g != last:
                print(f'\n[{g}]')
                last = g
            print(f'{n:{w}s}  {v:{wv}s}  {s:7s}  {h}'.rstrip())
        print(f'\nfile: {path}')
        return
    from rich.markup import escape
    colour = {'env': 'yellow', 'file': 'green', 'default': 'dim'}
    groups = []
    for r in rows:
        if not groups or groups[-1][0] != r[4]:
            groups.append((r[4], []))
        groups[-1][1].append(r)
    for g, rs in groups:
        t = Table(box=box.SIMPLE_HEAD, header_style='dim', title=g, title_justify='left', title_style=f'bold {ACCENT}',
                  expand=True, pad_edge=False)
        t.add_column('setting', style='bold cyan', no_wrap=True)
        t.add_column('value', overflow='fold', ratio=2)
        t.add_column('from', no_wrap=True)
        t.add_column('what it sets', ratio=3, style='default')
        for n, v, s, d, _, h in rs:
            val = f'[{colour[s]}]{escape(v)}[/]' + (f'\n[dim]default {escape(d)}[/]' if s != 'default' and d else '')
            t.add_row(n, val, f'[{colour[s]}]{s}[/]', escape(h))
        CON.print(t)
    CON.print(f'[dim]env wins over file, file over default · file: {path}\n'
              f'vf config set VF_ENCODER cpu  ·  vf config unset VF_ENCODER  ·  vf config --group thermal[/]')


@contextlib.contextmanager
def progress(total, label):
    """Progress bar over `total` steps; yields advance(n=1, note=''). Plain output (job logs): one
    `progress <label> i/n eta Ns` line per step, which vf/progress.py reads for vf status and vf gui."""
    if total <= 0:
        yield lambda n=1, note='': None
        return
    if not live():
        import time
        t0, done = time.time(), [0]

        def adv(n=1, note=''):
            done[0] += n
            el = time.time() - t0
            eta = f' eta {round(el / done[0] * (total - done[0]))}s' if done[0] < total else ''
            print(f'progress {label} {min(done[0], total)}/{total}{eta}', flush=True)
        yield adv
        return
    from rich.progress import (Progress, BarColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn,
                               MofNCompleteColumn, SpinnerColumn)
    p = Progress(SpinnerColumn(), TextColumn('[bold cyan]{task.description}'), BarColumn(),
                 MofNCompleteColumn(), TimeElapsedColumn(), TextColumn('eta'), TimeRemainingColumn(),
                 TextColumn('[dim]{task.fields[note]}'), console=CON, transient=False)
    with p:
        tid = p.add_task(label, total=total, note='')
        yield lambda n=1, note='': p.update(tid, advance=n, note=note)


def help_formatter():
    """argparse formatter class: colour help with rich-argparse when installed; examples (epilog) keep their lines."""
    try:
        from rich_argparse import RawDescriptionRichHelpFormatter as F
        if not live():
            raise ImportError
        F.styles['argparse.prog'] = f'bold {ACCENT}'
        F.styles['argparse.groups'] = f'bold {ACCENT}'
        F.styles['argparse.args'] = 'cyan'
        F.styles['argparse.metavar'] = 'dark_cyan'
        return F
    except ImportError:
        import argparse
        return argparse.RawDescriptionHelpFormatter


def doctor_line(s):
    """log= for runner.doctor: on a terminal each status word becomes a coloured mark; plain text stays as it is."""
    if not live():
        print(s)
        return
    from rich.markup import escape
    t = s.strip()
    marks = {'ok': '[green]✔[/]', 'FAIL': '[bold red]✘[/]', 'warn': '[yellow]![/]', 'opt': '[dim]·[/]',
             'info': '[cyan]i[/]'}
    word = t.split(' ', 1)[0]
    if word in marks and t != word:
        rest = t[len(word):].strip()
        name, _, detail = rest.partition('  (')
        style = {'FAIL': 'bold', 'warn': '', 'opt': 'dim'}.get(word, '')
        CON.print(f"  {marks[word]} [{style or 'default'}]{escape(name)}[/]" +
                  (f"  [dim]{escape(detail[:-1])}[/]" if detail else ''))
    elif t.startswith('fix:'):
        CON.print(f"      [dim]→[/] [italic]{escape(t[4:].strip())}[/]")
    elif t.startswith('doctor:'):
        CON.print('\n' + ' · '.join(
            f"[{'green' if p.endswith('yes') else 'bold red'}]{escape(p.strip())}[/]" for p in t[7:].split('·')))
    elif t == 'videoforge doctor':
        CON.print(f'[bold {ACCENT}]videoforge doctor[/]')
    elif s.startswith('       '):   # a detail line under an item (the hardware tier's implications)
        CON.print(f'      [dim]{escape(t)}[/]')
    else:   # a tier heading
        CON.print(f'\n[bold]{escape(t)}[/]')
