import numpy as np

from vf import synth


def test_chip_is_an_8bit_loop_with_a_steady_beat_and_rests():
    x = synth.chip(4.0, np.random.default_rng(1), bpm=120, lead='C5;-', bass='C3', drums=0)
    assert x.shape == (2, 4 * synth.SR) and np.abs(x).max() > 0.1
    # lead rests on every second eighth (0.25 s at 120 bpm): the rest slots are far quieter without the bass tail
    lead = synth.chip(4.0, np.random.default_rng(1), bpm=120, lead='C5;-', bass='-', drums=0)[0]
    e = int(0.25 * synth.SR)
    on = np.abs(lead[e // 4:e // 2]).mean()
    off = np.abs(lead[e + e // 2:2 * e]).mean()
    assert on > 20 * off


def test_chip_is_a_listed_kind_and_bad_parameters_are_caught():
    assert 'chip' in synth.KINDS
    assert synth.problem('synth:chip?dur=10&bpm=150&lead=C5;E5') is None
    assert 'no parameter' in synth.problem('synth:chip?tempo=150')
    assert synth.problem('synth:chip?lead=H9') is not None


def test_pluck_arp_and_pad_render_and_differ():
    rng = lambda: np.random.default_rng(1)
    box = synth.pluck(3.0, rng(), notes='E5@0;G5@1', tone=1.0)
    koto = synth.pluck(3.0, rng(), notes='E3@0;G3@1', tone=0.0)
    arp = synth.arp(3.0, rng(), bpm=120)
    pad = synth.pad(3.0, rng(), secs=1.5)
    for x in (box, koto, arp, pad):
        assert x.shape == (2, 3 * synth.SR) and np.isfinite(x).all() and np.abs(x).max() > 0.05
    # a pluck decays; a pad swells in
    assert np.abs(koto[0, :synth.SR // 4]).mean() > np.abs(koto[0, int(0.75 * synth.SR):synth.SR]).mean()
    assert np.abs(pad[0, :synth.SR // 10]).mean() < np.abs(pad[0, synth.SR:int(1.1 * synth.SR)]).mean()
    # the brighter pluck carries more energy above 2 kHz
    hi = lambda x: (np.abs(np.fft.rfft(x[0]))[int(2000 * len(x[0]) / synth.SR):] ** 2).sum() / (np.abs(np.fft.rfft(x[0])) ** 2).sum()
    assert hi(box) > hi(koto)
    assert synth.problem('synth:arp?chords=A2,C3,E3;F2,A2,C3&bpm=100') is None
    assert synth.problem('synth:pad?chords=;') is not None
