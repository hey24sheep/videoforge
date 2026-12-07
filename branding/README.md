# videoforge branding

Every logo file is vector (SVG for screens, PDF for print). PNG and ICO copies are for places that need a bitmap.
Colours are set and blended in OKLCH. `dark` files are for dark backgrounds (light text); `light` files are for
light backgrounds (dark text).

| Folder | What | Files |
|---|---|---|
| `icon/` | The VF app icon (purple tile, dark VF) | `videoforge-icon.svg` / `.pdf`, PNG 1024, 512, 192 |
| `wordmark/` | The name alone, no icon | `videoforge-wordmark-dark.svg` / `-light.svg` (+ `.pdf`, `.png`) |
| `complete/` | Icon + wordmark. Horizontal: the wordmark's x-height is centred on the icon's centre line. Stacked: icon centred above the wordmark | `videoforge-logo-dark.svg` / `-light.svg`, `videoforge-logo-stacked-dark.svg` / `-light.svg` (+ `.pdf`, `.png`) |
| `favicon/` | Browser-tab icon, redrawn heavier for 16-48 px | `favicon.svg`, `favicon.ico` (16/32/48), `favicon-16/32/48.png`, `apple-touch-icon.png` (180) |

## Colours (OKLCH)

| Use | Value |
|---|---|
| Icon tile gradient | `oklch(0.62 0.23 293)` (bottom left) → `oklch(0.72 0.24 328)` (top right) |
| VF glyph | `oklch(0.20 0.09 300)` |
| "forge" on dark | `oklch(0.80 0.15 295)` → `oklch(0.80 0.17 335)` |
| "forge" on light | `oklch(0.47 0.22 293)` → `oklch(0.47 0.20 340)` |
| GUI accent | `oklch(0.70 0.22 305)` (dark theme), `oklch(0.66 0.23 302)` (light theme) |

Gradients in the SVG files are stored as several sRGB stops sampled along the OKLCH blend, so every viewer shows
the same even ramp.

## Rules

- Keep clear space around the logo of at least half the icon's width. Don't stretch, recolour, outline or add effects.
- Use the `complete` logo where there is room, the `icon` alone where there is not (app icons, avatars, small
  headers). Never set the name "videoforge" in another typeface next to the icon: use the `wordmark` file.

## Where it is used

- `README.md` header: `complete/videoforge-logo-dark.svg` / `-light.svg` (picked by the reader's colour scheme).
- `vf gui`: the icon and wordmark inline in the header, `favicon/favicon.svg` as the tab icon (`vf/gui/index.html`).
- `vf` in a terminal: `complete/*.png` as a real image where the terminal shows images (sixel, kitty, iTerm2), else
  block-character art made from the same PNGs (`vf/brand.py`, `VF_LOGO`).

Change a file here and the terminal follows by itself; the GUI keeps inline copies of the SVGs, so update those too.

## Licence

The name and logo belong to hey24sheep and are not covered by the project's Apache-2.0 licence (see the repo's
`NOTICE`, "Name and logo"). The lettering is drawn from Chakra Petch by Cadson Demak, SIL Open Font License 1.1
(`OFL-ChakraPetch.txt`); the letters are outlines, so no font file is shipped.
