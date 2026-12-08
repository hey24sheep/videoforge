"""Review prompts name the series' genre (episode > series > style profile > "drama"), never a hard-coded one."""
import json, os

import yaml

from vf import scriptjudge, styles


def _w(p, d):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    yaml.safe_dump(d, open(p, 'w', encoding='utf-8'))
    return p


def test_genre_precedence():
    assert styles.genre_of() == styles.DEFAULT_GENRE == 'drama'
    assert styles.genre_of(style={'genre': 'neo-noir'}) == 'neo-noir'
    assert styles.genre_of(se={'genre': 'comedy'}, style={'genre': 'neo-noir'}) == 'comedy'
    assert styles.genre_of(ep={'genre': 'western'}, se={'genre': 'comedy'}) == 'western'
    assert styles.genre_of(ep={'genre': '  '}, se={'genre': 'comedy'}) == 'comedy'


def test_genre_for_files(tmp_path):
    se = _w(str(tmp_path / 's' / 'series.yaml'), {'name': 'S', 'genre': 'sci-fi mystery'})
    ep = _w(str(tmp_path / 's' / 'ep01' / 'episode.yaml'), {'title': 'x'})
    bible = tmp_path / 's' / 'bible.md'
    bible.write_text('bible')
    assert styles.genre_for(se) == 'sci-fi mystery'
    assert styles.genre_for(ep) == 'sci-fi mystery'
    assert styles.genre_for(str(bible)) == 'sci-fi mystery'
    _w(ep, {'title': 'x', 'genre': 'comedy'})
    assert styles.genre_for(ep) == 'comedy'
    # a style profile's genre is used when neither file sets one
    _w(se, {'name': 'S', 'style': 'neo_noir'})
    _w(ep, {'title': 'x'})
    assert styles.genre_for(ep) == 'neo-noir'
    assert styles.genre_for(str(tmp_path / 'nowhere' / 'a.md')) == 'drama'
    assert styles.genre_for(None) == 'drama'


def test_director_and_scriptqa_prompts_take_the_genre():
    from vf.gen import director as D, scriptqa as Q
    for t in (D.DIRECTOR, D.RATE, D.CRITIQUE, Q.ASK, Q.CRIT):
        assert '{genre}' in t and 'noir' not in t.lower()
    txt = D.RATE.format(n=8, caption='c', genre='comedy', q='?') + ' '.join(q['q'].format(genre='comedy')
                                                                           for q in D.RATE_QS)
    assert 'comedy' in txt and 'noir' not in txt.lower() and 'horror' not in txt.lower()
    assert all('noir' not in q['q'] and 'crime' not in q['q'] for q in Q.QS)


def test_scriptjudge_personas_name_the_genre(tmp_path):
    prem = tmp_path / 'premise.md'
    prem.write_text('A premise.')
    jobs = scriptjudge.write_prompts(str(prem), [('A', str(prem))], str(tmp_path / 'out'), genre='western')
    for j in jobs.values():
        t = open(j['prompt'], encoding='utf-8').read()
        assert '{genre}' not in t and 'noir' not in t.lower() and 'crime' not in t.lower()
    assert 'western' in open(jobs['showrunner']['prompt'], encoding='utf-8').read()
    assert json.load(open(tmp_path / 'out' / 'jobs.json'))['genre'] == 'western'
    # no --genre: series.yaml next to the premise, else the default
    jobs = scriptjudge.write_prompts(str(prem), [('A', str(prem))], str(tmp_path / 'o2'))
    assert 'prestige drama series' in open(jobs['showrunner']['prompt'], encoding='utf-8').read()


def test_genre_for_walks_up_and_never_raises(tmp_path):
    se = _w(str(tmp_path / 's' / 'series.yaml'), {'name': 'S', 'genre': 'sci-fi mystery'})
    _w(str(tmp_path / 's' / 'ep01' / 'episode.yaml'), {'title': 'x', 'genre': 'western'})
    note = tmp_path / 's' / 'ep01' / 'out' / 'review.md'
    note.parent.mkdir()
    note.write_text('n')
    assert styles.genre_for(str(note)) == 'western'          # episode.yaml one folder up wins
    deep = tmp_path / 's' / 'bible' / 'notes' / 'a.md'
    deep.parent.mkdir(parents=True)
    deep.write_text('n')
    assert styles.genre_for(str(deep)) == 'sci-fi mystery'   # series.yaml two folders up
    deeper = tmp_path / 's' / 'a' / 'b' / 'c' / 'x.md'
    deeper.parent.mkdir(parents=True)
    deeper.write_text('n')
    assert styles.genre_for(str(deeper)) == 'drama'           # at most two folders up
    # yaml that is not a mapping gives the default, never an exception
    open(se, 'w').write('- a\n- b\n')
    lst = tmp_path / 's' / 'ep02' / 'episode.yaml'
    lst.parent.mkdir()
    lst.write_text('just a string\n')
    assert styles.genre_for(str(lst)) == 'drama'
    assert styles.genre_for(se) == 'drama'
    assert styles.genre_for(str(tmp_path / 's' / 'bible' / 'x.md')) == 'drama'


def test_judge_script_without_context_uses_default_genre(monkeypatch):
    import argparse
    from vf import checks, judge
    seen = {}
    monkeypatch.setattr(checks, 'script_qa', lambda files, ctx, ref, out_json=None, genre=None: seen.update(genre=genre))
    monkeypatch.setattr(styles, 'genre_for', lambda p: (_ for _ in ()).throw(AssertionError('genre from a temp file')))
    judge.script(argparse.Namespace(files=['x.md'], context=None, ref=None, json=None, genre=None))
    assert seen['genre'] == 'drama'
    judge.script(argparse.Namespace(files=['x.md'], context=None, ref=None, json=None, genre='western'))
    assert seen['genre'] == 'western'


def test_qa_director_uses_the_given_genre(tmp_path, monkeypatch):
    from vf import qa
    import vf.gen.bridge as bridge
    v = tmp_path / 'v.mp4'
    v.write_bytes(b'x')
    snap = _w(str(tmp_path / 'snap' / 'timeline.yaml'), {'shots': [{'id': 'a', 'gen': {'motion': 'm'}}]})
    monkeypatch.setattr(qa, 'CACHE', str(tmp_path / 'qa'))
    jobs = []
    monkeypatch.setattr(bridge, 'run_gen', lambda m, js, **k: jobs.extend(js) or [dict(ok=False, error='x')] * len(js))
    qa.run_director(str(v), [('a', 0, 1)], str(v), [('a', 0, 1)], ['a'], snap, log=lambda *a: None, genre='western')
    assert jobs and all(j['genre'] == 'western' for j in jobs)


def test_qa_run_passes_the_episode_genre_to_the_director():
    import inspect
    from vf import qa
    assert "genre=spec.get('genre')" in inspect.getsource(qa.run)
    assert qa.QA_VERSION == 'qa-12'
