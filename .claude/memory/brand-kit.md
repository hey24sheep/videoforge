---
name: brand-kit
description: videoforge logo kit in branding/ (owner 2026-12-07): icon, wordmark, complete, favicon; same logo in README, GUI and TUI
type: project
---

The owner picked the R1 logo (2026-12-07): OKLCH purple tile (violet to magenta) with a dark VF glyph; wordmark
"videoforge" in Chakra Petch Bold (OFL 1.1) with a gradient "forge". No borders.

- Kit: `branding/` with `icon/`, `wordmark/`, `complete/` (icon + wordmark, horizontal and stacked, dark and light),
  `favicon/`. Vector SVG + PDF for print, PNGs, favicon.ico. Colours and usage rules: branding/README.md.
- README header, GUI header + tab icon, and the `vf` overview all use this kit. vf/brand.py shows the real PNG in
  terminals with image support (sixel, kitty, iTerm), else sextant block art built from the PNGs at run time.
- Rule from the owner: show the icon alone, or icon + the real wordmark. Never type "videoforge" in another font beside
  the icon.

**Why:** the owner wants one brand everywhere, kept in sync, printable.
**How to apply:** on a logo change, re-export the kit (the terminal picks up the PNGs by itself), update the GUI
inline SVGs in vf/gui/index.html, and check README/NOTICE paths.
