"""Fixture functions for tests/test_cache.py (memo keys of plain, constant-reading and file-writing functions)."""
FX_SCALE = 3


def fx_plain(a, b=2):
    """Docstring."""
    # a comment
    return a + b


def fx_const(x, mode='fast'):
    return (x * FX_SCALE, mode)


def fx_file(src, gain=1.0, out=None):
    with open(src, 'rb') as f:
        data = f.read()
    with open(out, 'wb') as g:
        g.write(data * int(gain))
