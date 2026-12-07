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
