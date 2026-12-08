"""`vf lint` runs the safe-area layout check `vf build` runs (vf/qc.py QC.layout), for the formats it is given."""
import yaml

from vf import lint as L, spec as S


def _ep(tmp_path, y):
    sdir = tmp_path / 's'
    (sdir / 'ep01').mkdir(parents=True)
    yaml.safe_dump({'name': 'S'}, open(sdir / 'series.yaml', 'w'))
    ep = sdir / 'ep01' / 'episode.yaml'
    yaml.safe_dump({'title': 'x', 'shots': [{'id': 'card', 'dur': 3, 'layers': [
        {'type': 'text', 'text': 'THE END', 'x': 0.5, 'y': y, 'size': 0.08}]}]}, open(ep, 'w'))
    return S.load(str(ep))


def test_lint_flags_text_outside_the_short_safe_area(tmp_path):
    spec = _ep(tmp_path, 0.93)
    errs = [(w, m) for lvl, w, m in L.lint(spec) if lvl == 'error']
    assert any(w == 'short:card' and 'leaves the short safe area' in m for w, m in errs), errs
    # only the formats asked for: a yt-only run is not blocked by the short layout, and vf build passes ()
    assert not [i for i in L.lint(spec, ['yt']) if 'safe area' in i[2]]
    assert not [i for i in L.lint(spec, ()) if 'safe area' in i[2]]


def test_lint_layout_clean_when_inside(tmp_path):
    assert not [i for i in L.lint(_ep(tmp_path, 0.5)) if 'safe area' in i[2] or i[1] == 'layout']
