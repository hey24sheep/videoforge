"""Fine progress of a running job, read from its log: the one parser `vf status`, `vf logs`, `vf wait` and `vf gui`
share.

Sources, newest wins:
  progress <stage words> <i>/<n>[ eta <s>s]   written by vf itself (ui.progress in plain output, e.g. a render)
  k6: generating <n> clip(s)  then  DONE <id> <s>s / FAILED <id>   the clip generator's own lines (vf/gen/k6_batch.py)
  keyframes: <n> stills
The clip ETA is the mean seconds of the clips done so far times the clips left (none before the first clip ends)."""
import re

LINE = re.compile(r'^progress (?P<stage>.+?) (?P<i>\d+)/(?P<n>\d+)(?: eta (?P<eta>\d+)s)?\s*$', re.M)
CLIPS = re.compile(r'k6: generating (\d+) clip', re.M)
DONE = re.compile(r'^(DONE|FAILED) \S+(?: (\d+)s)?', re.M)


def parse(text):
    """{stage, i, n, eta} for the newest progress in `text` (a log tail), or None."""
    best = None   # (position, dict)
    m = None
    for m in LINE.finditer(text):
        pass
    if m:
        best = (m.start(), dict(stage=m['stage'], i=int(m['i']), n=int(m['n']),
                                eta=int(m['eta']) if m['eta'] else None))
    c = None
    for c in CLIPS.finditer(text):
        pass
    if c and (best is None or c.start() > best[0]):
        n = int(c[1])
        done = list(DONE.finditer(text, c.end()))
        secs = [int(d[2]) for d in done if d[2]]
        i = min(len(done), n)
        eta = round(sum(secs) / len(secs) * (n - i)) if secs and i < n else None
        best = ((done[-1].start() if done else c.start()), dict(stage='ai clips', i=i, n=n, eta=eta))
    return best[1] if best else None


def fmt_eta(s):
    if s is None:
        return ''
    s = int(s)
    return f'{s // 3600}h{s % 3600 // 60:02d}m' if s >= 3600 else f'{s // 60}m{s % 60:02d}s'
