"""Procedural sound: ambience beds, stingers and simple scores, generated in numpy and cached (global tier).

In episode.yaml any audio `src:` may be `synth:<kind>?key=value&...`, e.g.
    music: {src: "synth:drone?dur=60&root=A1&dark=0.7", gain_db: -10}
    sfx:   - {src: "synth:ring?dur=6", at: 0.4}
Kinds (all stereo 48 kHz; every kind takes dur= and seed=):
    rain      intensity=0.7  (noise bed + droplets + distant rumble)
    drone     root=A1 dark=0.6 (detuned low pad, slow filter movement; minor colour)
    piano     notes="A3@0;C4@2.5;E4@5" vel=0.6 room=0.5 (sparse felt-piano notes, name@seconds)
    ring      pattern=2,4  (old electromechanical phone bell: ring s, pause s)
    heartbeat bpm=60 rise=0  (low lub-dub; rise= bpm added by the end)
    thunder   (crack + long rumble)
    hit       (low boom / reveal stinger)
    riser     (noise + tone sweeping up into a cut)
    tick      bpm=60 (clock tick)
    chip      bpm=150 lead="C5;E5;G5;-" bass="C3;G2" drums=1 duty=0.25 (8-bit game loop: pulse-wave lead in
              eighth notes, triangle bass in quarter notes, noise drums; '-' rests; the patterns repeat to dur)
    pluck     notes="E4@0;G4@0.9" tone=0.5 room=0.5 (plucked string, Karplus-Strong: tone=1 a bright music box,
              tone=0 a dark koto; name@seconds like piano)
    arp       bpm=100 chords="A2,C3,E3;F2,A2,C3" beats=4 kick=1 (synthwave: saw arpeggio in sixteenths over each
              chord for `beats` beats, root bass, four-on-the-floor kick that pumps the arp; the chords repeat)
    pad       chords="D3,F3,A3;Bb2,D3,F3" secs=4 dark=0.5 (slow swelling detuned-saw chords, `secs` each)
"""
import math, os
from urllib.parse import parse_qsl
import numpy as np
from .memo import memo_file

SR = 48000
NOTES = {'C': -9, 'C#': -8, 'Db': -8, 'D': -7, 'D#': -6, 'Eb': -6, 'E': -5, 'F': -4, 'F#': -3, 'Gb': -3, 'G': -2,
         'G#': -1, 'Ab': -1, 'A': 0, 'A#': 1, 'Bb': 1, 'B': 2}


def hz(name):
    """'A4' -> 440.0 ; numbers pass through."""
    try:
        return float(name)
    except ValueError:
        n, o = name[:-1], int(name[-1])
        return 440.0 * 2 ** ((NOTES[n] + 12 * (o - 4)) / 12)


def _t(dur):
    return np.arange(int(dur * SR)) / SR


def _bp(x, lo, hi, order=2):
    from scipy.signal import butter, sosfilt
    return sosfilt(butter(order, [lo, hi], 'bp', fs=SR, output='sos'), x, axis=-1)


def _lp(x, f, order=2):
    from scipy.signal import butter, sosfilt
    return sosfilt(butter(order, f, 'lp', fs=SR, output='sos'), x, axis=-1)


def _hp(x, f, order=2):
    from scipy.signal import butter, sosfilt
    return sosfilt(butter(order, f, 'hp', fs=SR, output='sos'), x, axis=-1)


def _pink(n, rng):
    w = rng.standard_normal(n)
    f = np.fft.rfft(w)
    f[1:] /= np.sqrt(np.arange(1, len(f)))
    return np.fft.irfft(f, n) / 30


def _reverb(x, room=0.5, rng=None):
    """Cheap stereo reverb: decaying-noise impulse response, convolved by FFT."""
    from scipy.signal import fftconvolve
    rng = rng or np.random.default_rng(7)
    n = int((0.6 + 2.4 * room) * SR)
    env = np.exp(-np.arange(n) / (0.25 * n))
    ir = np.stack([rng.standard_normal(n) * env, rng.standard_normal(n) * env])
    ir = _lp(ir, 5000)
    ir /= np.abs(ir).sum(1, keepdims=True) ** 0.5 * 12
    wet = np.stack([fftconvolve(x[c], ir[c])[:x.shape[1]] for c in range(2)])
    return x * (1 - 0.35 * room) + wet * room


def _fade(x, a=0.02, b=0.05):
    n = x.shape[-1]
    ia, ib = min(n, int(a * SR)), min(n, int(b * SR))
    if ia:
        x[..., :ia] *= np.linspace(0, 1, ia)
    if ib:
        x[..., -ib:] *= np.linspace(1, 0, ib)
    return x


# ------------------------------------------------------------------ kinds
def rain(dur, rng, intensity=0.7):
    n = int(dur * SR)
    bed = np.stack([_pink(n, rng), _pink(n, rng)])
    bed = _bp(bed, 350, 9000) * (0.6 + 0.6 * intensity)
    drops = np.zeros((2, n))
    k = int(dur * 40 * intensity)
    for _ in range(k):
        i = rng.integers(0, max(1, n - 800))
        L = rng.integers(120, 700)
        d = rng.standard_normal(L) * np.exp(-np.arange(L) / (L / 5))
        pan = rng.random()
        g = rng.uniform(0.05, 0.4)
        drops[0, i:i + L] += d * g * (1 - pan)
        drops[1, i:i + L] += d * g * pan
    drops = _hp(drops, 1500)
    rum = _lp(np.stack([_pink(n, rng), _pink(n, rng)]), 120) * 1.5
    return bed + 0.5 * drops + rum


def drone(dur, rng, root='A1', dark=0.6):
    t = _t(dur)
    f0 = hz(root)
    out = np.zeros((2, len(t)))
    # root, octave, fifth and a soft minor third high up: unresolved, uneasy
    for mult, g in ((1, 1.0), (2, 0.5), (1.5, 0.35), (2.378, 0.12 * (1 - dark) + 0.06), (4, 0.08)):
        for c in range(2):
            det = 1 + rng.uniform(-0.003, 0.003)
            ph = rng.uniform(0, 2 * np.pi)
            lfo = 1 + 0.25 * np.sin(2 * np.pi * rng.uniform(0.03, 0.09) * t + ph)
            # soft saw: a few harmonics
            s = sum(np.sin(2 * np.pi * f0 * mult * det * h * t + ph * h) / h for h in range(1, 6))
            out[c] += g * lfo * s
    cut = 300 + 900 * (1 - dark)
    out = _lp(out, cut, 2)
    swell = 0.75 + 0.25 * np.sin(2 * np.pi * t / max(8.0, dur / 3) - np.pi / 2)
    return _reverb(out * swell, 0.6, rng)


def piano(dur, rng, notes='A3@0', vel=0.6, room=0.5):
    t = _t(dur)
    out = np.zeros((2, len(t)))
    for tok in str(notes).split(';'):
        if not tok.strip():
            continue
        name, at = tok.split('@')
        f = hz(name.strip())
        if not float(at) >= 0:
            raise ValueError(f'note {tok.strip()!r}: the time after @ must be >= 0 seconds')
        i0 = int(float(at) * SR)
        if i0 >= len(t):
            continue
        tt = t[:len(t) - i0]
        B = 0.0004
        s = np.zeros_like(tt)
        for k in range(1, 12):
            fk = f * k * math.sqrt(1 + B * k * k)
            if fk > 9000:
                break
            dec = 2.5 / (1 + 0.35 * k) * (220 / f) ** 0.3
            s += (0.9 ** k) / k ** 0.6 * np.sin(2 * np.pi * fk * tt) * np.exp(-tt / dec)
        att = 1 - np.exp(-tt / 0.004)
        hammer = rng.standard_normal(min(len(tt), 600)) * np.exp(-np.arange(min(len(tt), 600)) / 80) * 0.05
        s = s * att
        s[:len(hammer)] += hammer
        s = _lp(s, 2500 + 2500 * float(vel)) * float(vel)
        pan = 0.5 + 0.3 * math.tanh((f - 260) / 300)
        out[0, i0:] += s * (1 - pan) * 1.4
        out[1, i0:] += s * pan * 1.4
    return _reverb(out, float(room), rng)


def ring(dur, rng, pattern='2,4', soft=0):
    """Phone bell. soft=1: upper partials cut and band-limited to 3 kHz (the 2.6/3.9 kHz partials pierce on headphones)."""
    on, off = [float(x) for x in str(pattern).split(',')]
    soft = float(soft)
    t = _t(dur)
    gate = ((t % (on + off)) < on).astype(float)
    gate = _lp(gate, 30, 1)
    clap = 0.5 + 0.5 * np.sign(np.sin(2 * np.pi * 20 * t))      # 20 Hz striker
    strikes = np.diff(clap, prepend=0).clip(0, None)
    bell = np.zeros_like(t)
    parts = ((1180, 0.25, 1.0), (1790, 0.16, 0.6), (2650, 0.1, 0.35), (3900, 0.06, 0.2))
    if soft:
        parts = ((1180, 0.25, 1.0), (1790, 0.16, 0.35), (2650, 0.1, 0.08))
    for f, d, g in parts:
        L = int(0.4 * SR)
        k = np.sin(2 * np.pi * f * np.arange(L) / SR) * np.exp(-np.arange(L) / (d * SR))
        from scipy.signal import fftconvolve
        bell += g * fftconvolve(strikes, k)[:len(t)]
    bell *= gate
    bell = _bp(bell, 600, 3000 if soft else 6000) * 0.5
    x = np.stack([bell, bell * 0.92])
    return _reverb(x, 0.25, rng)


def heartbeat(dur, rng, bpm=60, rise=0):
    t = _t(dur)
    out = np.zeros_like(t)
    tb = 0.0
    while tb < dur:
        for off, g in ((0.0, 1.0), (0.28, 0.65)):
            i = int((tb + off) * SR)
            L = min(int(0.25 * SR), len(t) - i)
            if L <= 0:
                continue
            tt = np.arange(L) / SR
            out[i:i + L] += g * np.sin(2 * np.pi * (48 + 30 * np.exp(-tt / 0.03)) * tt) * np.exp(-tt / 0.07)
        b = max(1.0, float(bpm) + float(rise) * tb / max(dur, 1e-6))   # a rate below 0 ran the beat backwards
        tb += 60.0 / b
    out = np.tanh(2.2 * out)
    return np.stack([out, out])


def thunder(dur, rng):
    n = int(dur * SR)
    t = _t(dur)
    crack = _hp(rng.standard_normal(n), 800) * np.exp(-t / 0.18) * (t > 0.0)
    rum = _lp(_pink(n, rng) * 30, 160, 4) * np.exp(-t / (dur * 0.35)) * (1 - np.exp(-t / 0.25))
    rum = rum * (1 + 0.6 * _lp(rng.standard_normal(n), 3, 1) * 40)
    x = 0.5 * crack + 2.5 * rum
    return _reverb(np.stack([x, np.roll(x, 400)]), 0.7, rng)


def hit(dur, rng):
    t = _t(dur)
    f = 32 + 60 * np.exp(-t / 0.12)
    boom = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / (0.35 * dur + 0.2))
    tr = _bp(rng.standard_normal(len(t)), 200, 4000) * np.exp(-t / 0.03) * 0.4
    x = np.tanh(2.5 * (boom + tr))
    return _reverb(np.stack([x, x]), 0.5, rng)


def riser(dur, rng):
    t = _t(dur)
    k = t / dur
    n = rng.standard_normal(len(t))
    from scipy.signal import butter, sosfilt
    out = np.zeros_like(t)
    seg = int(0.05 * SR)
    for i in range(0, len(t), seg):  # sweeping band
        fc = 300 + 5000 * k[i] ** 2
        sos = butter(2, [fc * 0.8, min(SR / 2 - 100, fc * 1.25)], 'bp', fs=SR, output='sos')
        out[i:i + seg] = sosfilt(sos, n[i:i + seg])
    tone = np.sin(2 * np.pi * np.cumsum(110 * 2 ** (2 * k)) / SR) * 0.3
    x = (out * 0.8 + tone) * k ** 2
    return np.stack([x, np.roll(x, 300)])


def tick(dur, rng, bpm=60):
    t = _t(dur)
    out = np.zeros_like(t)
    step = 60.0 / float(bpm)
    for j, tb in enumerate(np.arange(0, dur, step)):
        i = int(tb * SR)
        L = min(int(0.03 * SR), len(t) - i)
        tt = np.arange(L) / SR
        out[i:i + L] += np.sin(2 * np.pi * (3200 if j % 2 else 2700) * tt) * np.exp(-tt / 0.004)
    return np.stack([out, out])


def chip(dur, rng, bpm=150, lead='C5;E5;G5;C6;G5;E5;C5;G4;A4;C5;E5;A5;E5;C5;A4;E4;F4;A4;C5;F5;C5;A4;F4;C4;G4;B4;D5;G5;F5;D5;B4;G4',
         bass='C3;C3;A2;A2;F2;F2;G2;G2', drums=1, duty=0.25):
    t = _t(dur)
    n = len(t)
    beat = 60.0 / float(bpm)
    duty = min(0.75, max(0.1, float(duty)))
    out = np.zeros(n)

    def notes(pat, step, wave, gain, rel):
        toks = [x.strip() for x in str(pat).split(';') if x.strip()]
        if not toks:
            return
        for j, tb in enumerate(np.arange(0, dur, step)):
            name = toks[j % len(toks)]
            if name == '-':
                continue
            i, L = int(tb * SR), min(int(step * SR), n - int(tb * SR))
            tt = np.arange(L) / SR
            ph = (hz(name) * tt) % 1.0
            w = np.where(ph < duty, 1.0, -1.0) if wave == 'pulse' else 4 * np.abs(ph - 0.5) - 1
            env = np.minimum(1.0, tt / 0.003) * np.exp(-tt / rel)
            out[i:i + L] += gain * w * env

    notes(lead, beat / 2, 'pulse', 0.30, beat * 0.9)
    notes(bass, beat, 'tri', 0.55, beat * 2.0)
    if float(drums):
        for j, tb in enumerate(np.arange(0, dur, beat / 2)):
            i = int(tb * SR)
            L = min(int(0.12 * SR), n - i)
            tt = np.arange(L) / SR
            if j % 4 == 0:  # kick: a fast pitch drop
                out[i:i + L] += 0.7 * np.sin(2 * np.pi * (60 + 140 * np.exp(-tt / 0.02)) * tt) * np.exp(-tt / 0.06)
            elif j % 4 == 2:  # snare: noise burst
                out[i:i + L] += 0.35 * rng.standard_normal(L) * np.exp(-tt / 0.05)
            else:  # hat: short high noise
                h = min(L, int(0.03 * SR))
                out[i:i + h] += 0.12 * _hp(rng.standard_normal(h), 6000) * np.exp(-np.arange(h) / SR / 0.008)
    x = _lp(out, 9000)
    return np.stack([x, np.roll(x, 240)])


def _chords(spec):
    out = [[hz(n.strip()) for n in c.split(',') if n.strip()] for c in str(spec).split(';') if c.strip()]
    if not out or not all(out):
        raise ValueError(f'chords {spec!r}: notes joined by "," and chords by ";", e.g. A2,C3,E3;F2,A2,C3')
    return out


def _saw(f, tt, detune=0.0):
    return 2 * ((f * (1 + detune) * tt) % 1.0) - 1


def pluck(dur, rng, notes='E4@0', tone=0.5, room=0.5):
    from scipy.signal import lfilter
    t = _t(dur)
    out = np.zeros((2, len(t)))
    tone = min(1.0, max(0.0, float(tone)))
    for tok in str(notes).split(';'):
        if not tok.strip():
            continue
        name, at = tok.split('@')
        f = hz(name.strip())
        if not float(at) >= 0:
            raise ValueError(f'note {tok.strip()!r}: the time after @ must be >= 0 seconds')
        i0 = int(float(at) * SR)
        if i0 >= len(t):
            continue
        L = len(t) - i0
        N = max(2, int(round(SR / f)))
        burst = rng.uniform(-1, 1, N)
        if tone < 1:  # a darker pluck: soften the excitation
            burst = lfilter([1 - 0.7 * (1 - tone)], [1, -0.7 * (1 - tone)], burst)
        x = np.zeros(L)
        x[:N] = burst
        g = 0.996 - 0.006 * (1 - tone)
        a = np.zeros(N + 2)
        a[0], a[N], a[N + 1] = 1, -g / 2, -g / 2
        y = lfilter([1.0], a, x)
        if tone > 0.6:  # music box: add a bell partial
            tt = np.arange(L) / SR
            y += 0.35 * (tone - 0.6) * np.sin(2 * np.pi * f * 4.07 * tt) * np.exp(-tt / 0.5)
        pan = 0.5 + 0.3 * math.tanh((f - 400) / 400)
        out[0, i0:] += y * (1 - pan)
        out[1, i0:] += y * pan
    return _reverb(out, float(room), rng)


def arp(dur, rng, bpm=100, chords='A2,C3,E3;F2,A2,C3;C3,E3,G3;G2,B2,D3', beats=4, kick=1):
    t = _t(dur)
    n = len(t)
    beat = 60.0 / float(bpm)
    seq = _chords(chords)
    lead, bass, drum = np.zeros(n), np.zeros(n), np.zeros(n)
    s16 = beat / 4
    for j, tb in enumerate(np.arange(0, dur, s16)):
        c = seq[int(tb / (beat * float(beats))) % len(seq)]
        up = c + [x * 2 for x in c]
        f = up[j % len(up)] * 2
        i, L = int(tb * SR), min(int(s16 * SR), n - int(tb * SR))
        tt = np.arange(L) / SR
        env = np.minimum(1.0, tt / 0.002) * np.exp(-tt / (s16 * 0.6))
        lead[i:i + L] += 0.25 * (_saw(f, tt) + _saw(f, tt, 0.006)) * env
        if j % 2 == 0:
            L2 = min(int(2 * s16 * SR), n - i)
            tt2 = np.arange(L2) / SR
            env2 = np.minimum(1.0, tt2 / 0.003) * np.exp(-tt2 / (s16 * 1.5))
            bass[i:i + L2] += 0.5 * _saw(c[0] / 2, tt2) * env2
    pump = np.ones(n)
    if float(kick):
        for tb in np.arange(0, dur, beat):
            i = int(tb * SR)
            L = min(int(0.25 * SR), n - i)
            tt = np.arange(L) / SR
            drum[i:i + L] += 0.9 * np.sin(2 * np.pi * (50 + 120 * np.exp(-tt / 0.03)) * tt) * np.exp(-tt / 0.12)
            L3 = min(int(beat * SR), n - i)
            pump[i:i + L3] = 0.35 + 0.65 * (1 - np.exp(-np.arange(L3) / SR / (beat * 0.3)))
    x = _lp(lead, 3500) * pump + _lp(bass, 700) * pump + drum
    wide = _lp(lead, 3500) * pump * 0.25
    return _reverb(np.stack([x + wide, x - wide]), 0.35, rng)


def pad(dur, rng, chords='D3,F3,A3;Bb2,D3,F3;C3,E3,G3;A2,C#3,E3', secs=4, dark=0.5):
    t = _t(dur)
    n = len(t)
    seq = _chords(chords)
    secs = max(0.5, float(secs))
    out = np.zeros((2, n))
    for k, t0 in enumerate(np.arange(0, dur, secs)):
        i = int(t0 * SR)
        L = min(int((secs + 1.5) * SR), n - i)  # each chord rings 1.5 s into the next
        tt = np.arange(L) / SR
        env = np.minimum(1.0, tt / (secs * 0.4)) * np.minimum(1.0, np.maximum(0.0, (secs + 1.5 - tt) / 1.5))
        for f in seq[k % len(seq)]:
            for ch, d in ((0, -0.004), (1, 0.004)):
                out[ch, i:i + L] += 0.2 * (_saw(f, tt, d) + 0.5 * _saw(f * 2, tt, -d)) * env
    cut = 2400 - 1800 * min(1.0, max(0.0, float(dark)))
    return _reverb(_lp(out, cut), 0.7, rng)


KINDS = dict(rain=rain, drone=drone, piano=piano, ring=ring, heartbeat=heartbeat, thunder=thunder, hit=hit,
             riser=riser, tick=tick, chip=chip, pluck=pluck, arp=arp, pad=pad)


@memo_file('global', '.wav')
def render(kind, params, out=None):
    """params: sorted [(key, value-string)]. Peak-normalised to -3 dBFS; level is set in the mix (gain_db)."""
    from scipy.io import wavfile
    p = {}
    for k, v in params:
        try:
            p[k] = float(v)
        except ValueError:
            p[k] = v
    dur = float(p.pop('dur', 4))
    rng = np.random.default_rng(int(p.pop('seed', 1)))
    if kind not in KINDS:
        raise ValueError(f'unknown synth kind {kind!r}: {", ".join(KINDS)}')
    x = KINDS[kind](dur, rng, **p)
    x = _fade(np.asarray(x, np.float64))
    x *= 10 ** (-3 / 20) / (np.abs(x).max() + 1e-9)
    wavfile.write(out, SR, (x.T * 32767).astype(np.int16))


def sized(src, dur):
    """`synth:<kind>?...` with `dur=<dur>` added when the source sets no length of its own (dur None: unchanged)."""
    p = str(src)
    if not p.startswith('synth:') or dur is None or 'dur=' in p:
        return src
    return p + ('&' if '?' in p else '?') + f'dur={float(dur):.3f}'


def problem(src):
    """Why a `synth:` source cannot render (unknown kind, unknown parameter, bad value), else None: a tiny dry run,
    so the mix (after voices and clips) never meets it first."""
    import inspect
    body = str(src)[6:]
    kind, _, q = body.partition('?')
    if kind not in KINDS:
        return f"unknown synth kind {kind!r} ({', '.join(KINDS)})"
    names = set(inspect.signature(KINDS[kind]).parameters) - {'dur', 'rng'}
    p = {}
    for k, v in parse_qsl(q):
        if k in ('dur', 'seed'):
            try:
                x = float(v)
            except ValueError:
                return f'{k}={v!r} is not a number'
            if not math.isfinite(x) or (k == 'dur' and x <= 0) or (k == 'seed' and (x < 0 or x != int(x))):
                return f'{k}={v!r}: ' + ('a duration in seconds above 0' if k == 'dur' else 'a whole number >= 0')
            continue
        if k not in names:
            return f"synth:{kind} has no parameter {k!r} ({', '.join(sorted(names | {'dur', 'seed'}))})"
        try:
            p[k] = float(v)
        except ValueError:
            p[k] = v
    try:
        KINDS[kind](0.05, np.random.default_rng(1), **p)
    except Exception as e:
        return f'synth:{kind} cannot render {q!r} ({type(e).__name__}: {e})'
    return None


def resolve(src):
    """'synth:rain?dur=60' -> cached wav path; anything else passes through."""
    if not (isinstance(src, str) and src.startswith('synth:')):
        return src
    body = src[6:]
    kind, _, q = body.partition('?')
    return render(kind, sorted(parse_qsl(q)))
