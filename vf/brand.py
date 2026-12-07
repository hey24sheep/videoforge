"""The videoforge logo in the terminal, made from the branding/ PNGs at run time.

Terminals that show images (Windows Terminal: sixel; kitty, Ghostty: kitty graphics; iTerm2, WezTerm: inline images)
get the real logo image. Other terminals get it drawn in block characters: sextants (each cell = 2 x 3 sub-pixels in
two colours fitted to the logo), or half blocks (1 x 2) with VF_LOGO=halfblocks for fonts without sextants.
VF_LOGO=sixel|kitty|iterm|blocks|halfblocks|off picks the method by hand.
"""
import base64, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROWS = 3       # terminal rows the image logo is tall
CELL_PX = 20   # assumed cell height for sixel (Windows Terminal at its default font size)

ACCENT = '#b57bff'        # oklch(0.70 0.20 300): headings, borders and bars in the terminal


def light_terminal():
    """True when the terminal says its background is light (COLORFGBG, e.g. "0;15")."""
    return os.environ.get('COLORFGBG', '').split(';')[-1] in ('7', '15')


def _png(name, light):
    if name == 'icon':
        return os.path.join(ROOT, 'branding', 'icon', 'videoforge-icon-512.png')
    return os.path.join(ROOT, 'branding', 'complete', f"videoforge-logo-{'light' if light else 'dark'}.png")


def _sextant(mask):
    """Character for a 2 x 3 sub-pixel mask (bit 0 = top left, 1 = top right, ... 5 = bottom right)."""
    if mask == 0:
        return ' '
    if mask == 63:
        return '\u2588'
    if mask in (21, 42):
        return '\u258c' if mask == 21 else '\u2590'
    return chr(0x1FB00 + mask - 1 - (mask > 21) - (mask > 42))


def _half(mask):
    return ' \u2580\u2584\u2588'[mask]


def _split(px):
    """Best two-colour split of a cell's sub-pixels: (mask of group 1, colour 1, colour 0)."""
    best = None
    n = len(px)
    for m in range(1, 1 << (n - 1)):   # the last sub-pixel always sits in group 0
        g = [[], []]
        for i, c in enumerate(px):
            g[(m >> i) & 1].append(c)
        means = [tuple(sum(ch) / len(ch) for ch in zip(*grp)) for grp in g]
        err = sum(sum((a - b) ** 2 for a, b in zip(c, means[(m >> i) & 1])) for i, c in enumerate(px))
        if best is None or err < best[0]:
            best = (err, m, means[1], means[0])
    flat = tuple(sum(ch) / n for ch in zip(*px))
    if best is None or sum(sum((a - b) ** 2 for a, b in zip(c, flat)) for c in px) - best[0] < 300:
        return (1 << n) - 1, flat, flat   # one colour is close enough: a full cell
    return best[1:]


def logo(width, rows=7):
    """rich Text of the logo `rows` lines tall: icon + wordmark when `width` columns allow it, else the icon alone."""
    from PIL import Image
    from rich.text import Text
    half = protocol() == 'halfblocks'
    gw, gh, char = (1, 2, _half) if half else (2, 3, _sextant)
    aspect = 1.0 if half else 4 / 3   # sub-pixel height / width on a 1:2 cell
    light = light_terminal()
    for name in ('complete', 'icon'):
        im = Image.open(_png(name, light)).convert('RGBA')
        im = im.crop(im.getbbox())
        h = rows * gh
        cols = round(im.width * h / im.height * aspect / gw)
        if cols <= width or name == 'icon':
            break
    im = im.convert('RGBa').resize((cols * gw, h), Image.LANCZOS).convert('RGBA')
    pix = im.load()
    hexc = lambda c: '#%02x%02x%02x' % tuple(round(v) for v in c)
    out = Text()
    for r in range(rows):
        for c in range(cols):
            sub = [pix[c * gw + i % gw, r * gh + i // gw] for i in range(gw * gh)]
            solid = [i for i, p in enumerate(sub) if p[3] >= 128]
            if not solid:
                out.append(' ')
            elif len(solid) < len(sub):   # an edge: logo colour on the terminal's own background
                rgb = [sub[i][:3] for i in solid]
                out.append(char(sum(1 << i for i in solid)), style=hexc(tuple(sum(ch) / len(rgb) for ch in zip(*rgb))))
            else:
                mask, fg, bg = _split([p[:3] for p in sub])
                out.append(char(mask), style=f'{hexc(fg)} on {hexc(bg)}' if mask != (1 << len(sub)) - 1 else hexc(fg))
        if r < rows - 1:
            out.append('\n')
    return out


def protocol():
    """How this terminal can show the logo: 'sixel', 'kitty', 'iterm', 'blocks', 'halfblocks' or 'off'."""
    pick = os.environ.get('VF_LOGO', '').lower()
    if pick in ('sixel', 'kitty', 'iterm', 'blocks', 'halfblocks', 'off'):
        return pick
    env = os.environ
    if env.get('KITTY_WINDOW_ID') or env.get('TERM') in ('xterm-kitty', 'xterm-ghostty') or env.get('TERM_PROGRAM') == 'ghostty':
        return 'kitty'
    if env.get('TERM_PROGRAM') in ('iTerm.app', 'WezTerm'):
        return 'iterm'
    if env.get('WT_SESSION'):
        return 'sixel'
    return 'blocks'


def _sixel(path, height):
    """Sixel image of the PNG, `height` px tall; pixels under 50 % cover stay transparent."""
    from PIL import Image
    im = Image.open(path).convert('RGBA')
    im = im.convert('RGBa').resize((round(im.width * height / im.height), height), Image.LANCZOS).convert('RGBA')
    w, h = im.size
    alpha = im.getchannel('A').load()
    pal = im.convert('RGB').quantize(colors=128)
    px, rgb = pal.load(), pal.getpalette()
    out = [f'\x1bP0;1;0q"1;1;{w};{h}']
    for i in range(len(rgb) // 3):
        out.append('#%d;2;%d;%d;%d' % (i, *(round(c * 100 / 255) for c in rgb[3 * i:3 * i + 3])))
    for y0 in range(0, h, 6):
        bands = {}
        for x in range(w):
            for dy in range(min(6, h - y0)):
                if alpha[x, y0 + dy] >= 128:
                    bands.setdefault(px[x, y0 + dy], [0] * w)[x] |= 1 << dy
        for n, (c, bits) in enumerate(bands.items()):
            row, x = [f'#{c}'], 0
            while x < w:
                run = 1
                while x + run < w and bits[x + run] == bits[x]:
                    run += 1
                ch = chr(63 + bits[x])
                row.append(f'!{run}{ch}' if run > 3 else ch * run)
                x += run
            out.append(''.join(row) + ('$' if n < len(bands) - 1 else ''))
        out.append('-')
    return ''.join(out) + '\x1b\\'


def image(kind, light):
    """Escape sequence that shows the complete logo (icon + wordmark) for `kind` ('sixel', 'kitty', 'iterm')."""
    path = _png('complete', light)
    if kind == 'sixel':
        return _sixel(path, ROWS * CELL_PX)
    raw = open(path, 'rb').read()
    data = base64.b64encode(raw).decode()
    if kind == 'iterm':
        return f'\x1b]1337;File=inline=1;size={len(raw)};height={ROWS};preserveAspectRatio=1:{data}\x07'
    chunks = [data[i:i + 4096] for i in range(0, len(data), 4096)]
    return ''.join(f"\x1b_G{f'a=T,f=100,r={ROWS},q=2,' if i == 0 else ''}m={int(i < len(chunks) - 1)};{c}\x1b\\"
                   for i, c in enumerate(chunks))
