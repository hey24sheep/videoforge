"""Windows-only fonts (bahnschrift, Bodoni, Ink Free) fall back to an installed open font off Windows (vf/spec.py)."""
import os

import pytest
from PIL import ImageFont

from vf import inktext, mograph, spec as S

HAVE_FALLBACK = S.fallback_font('x.ttf') is not None and S.fallback_font('x.ttf', bold=True) is not None
needs = pytest.mark.skipif(not HAVE_FALLBACK, reason='no open fallback font installed (DejaVu / Arial)')
MISSING = 'no_such_windows_font_9f3.ttf'


@needs
def test_missing_font_falls_back():
    f = S.truetype(MISSING, 20, dirs=('/nonexistent',))
    assert isinstance(f, ImageFont.FreeTypeFont) and f.size == 20
    assert 'Bold' in os.path.basename(S.truetype(MISSING, 20, bold=True).path)


def test_missing_font_without_fallback_says_why(monkeypatch):
    monkeypatch.setattr(S, '_FALLBACK', {'bold': [], 'regular': []})
    with pytest.raises(OSError, match='no fallback'):
        S.truetype(MISSING, 20)


@needs
def test_inktext_and_mograph_fonts_do_not_crash(monkeypatch):
    assert inktext._font(MISSING, 18).size == 18
    monkeypatch.setattr(mograph, 'FONT', MISSING)
    assert mograph._font(30).size == 30
    import numpy as np
    out = mograph._house_layer(360, 640, {'name': 'ACME', 'sub': 'PICTURES', 'top': 'AN', 'at': 0, 'until': 3,
                                          'font': MISSING, 'font_small': MISSING}, 1.0)
    assert out is not None and np.asarray(out[0] if isinstance(out, tuple) else out).size
