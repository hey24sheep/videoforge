"""Settings: `vf config set` refuses NaN / inf / bad ports / a broken thermal order, and thermal.limits() sanitises
whatever reaches it (env or file). Owner rule: CPU, GPU and RAM never above 80 C."""
import json, os

import pytest

from vf import config, thermal

THERMAL = ('VF_TEMP_MAX', 'VF_TEMP_SOFT', 'VF_TEMP_RESUME', 'VF_TEMP_CRIT', 'VF_TEMP_HOT_MIN', 'VF_TEMP_FORCE',
           'VF_THERMAL', 'VF_TEMP_POLL', 'VF_TEMP_BLIND')


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    """vf.config.json in tmp; no thermal settings from the environment."""
    monkeypatch.setattr(config, 'FILE', str(tmp_path / 'vf.config.json'))
    for k in THERMAL:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(config, '_FROM_ENV', set())
    monkeypatch.setattr(config, '_APPLIED', [False])
    return tmp_path


@pytest.mark.parametrize('name,value', [
    ('VF_TEMP_MAX', 'nan'), ('VF_TEMP_MAX', 'inf'), ('VF_PROC_VRAM_GB', 'inf'), ('VF_PROC_VRAM_GB', 'nan'),
    ('VF_GEN_PORT', '99999'), ('VF_GEN_PORT', '0'), ('VF_TEMP_CRIT', '25'), ('VF_TEMP_MAX', '30'),
    ('VF_TEMP_SOFT', '79.5'), ('VF_TEMP_RESUME', '72'), ('VF_TEMP_MAX', '85'), ('VF_TEMP_FORCE', '1')])
def test_set_refuses(cfg, name, value):
    assert config.validate(name, value) is not None
    assert config.main(['set', name, value]) == 2
    assert not os.path.exists(config.FILE)


@pytest.mark.parametrize('name,value', [('VF_TEMP_MAX', '78'), ('VF_TEMP_RESUME', '65'), ('VF_TEMP_CRIT', '85'),
                                        ('VF_GEN_PORT', '47220'), ('VF_PROC_VRAM_GB', '6.5')])
def test_set_accepts(cfg, name, value):
    assert config.validate(name, value) is None


def test_order_names_the_setting_to_change_first(cfg):
    why = config.validate('VF_TEMP_MAX', '71')   # soft is 72
    assert 'VF_TEMP_SOFT' in why and 'first' in why


def test_hot_min_unit_is_minutes(cfg):
    assert '20 min' in config.validate('VF_TEMP_HOT_MIN', '30')


def test_force_above_default_also_saves_the_force_flag(cfg):
    assert config.main(['set', 'VF_TEMP_CRIT', '90', '--force']) == 0
    d = json.load(open(config.FILE))
    assert d == {'VF_TEMP_CRIT': '90', 'VF_TEMP_FORCE': '1'}


@pytest.mark.parametrize('env,key,want', [
    ({'VF_TEMP_MAX': 'nan'}, 'max', 80.0), ({'VF_TEMP_MAX': 'inf'}, 'max', 80.0), ({'VF_TEMP_MAX': 'hot'}, 'max', 80.0),
    ({'VF_TEMP_MAX': '95'}, 'max', 80.0),                                  # above the owner's default: capped
    ({'VF_TEMP_MAX': '95', 'VF_TEMP_FORCE': '1'}, 'max', 95.0),           # the documented --force path
    ({'VF_TEMP_CRIT': '25'}, 'crit', 88.0), ({'VF_TEMP_CRIT': '81'}, 'crit', 81.0),
    ({'VF_TEMP_HOT_MIN': 'nan'}, 'hot_min', 20.0), ({'VF_TEMP_HOT_MIN': '600'}, 'hot_min', 20.0),
    ({'VF_TEMP_POLL': 'nan'}, 'poll', 10.0), ({'VF_TEMP_BLIND': 'inf'}, 'blind', 3)])
def test_limits_sanitise(cfg, monkeypatch, env, key, want):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert thermal.limits()[key] == want


def test_limits_keep_the_order(cfg, monkeypatch):
    monkeypatch.setenv('VF_TEMP_MAX', '60')
    monkeypatch.setenv('VF_TEMP_RESUME', '70')
    L = thermal.limits()
    assert L['resume'] < L['soft'] < L['max'] < L['crit']
    assert thermal.limits() == thermal.limits()   # pure: no state


def test_defaults_unchanged(cfg):
    L = thermal.limits()
    assert (L['resume'], L['soft'], L['max'], L['crit'], L['hot_min']) == (70, 72, 80, 88, 20)


def test_setup_apply_keeps_the_first_backup(cfg):
    from vf import setup
    open(config.FILE, 'w').write('{"VF_ENCODER": "nvenc"}')
    setup.apply([dict(name='VF_ENCODER', value='cpu')])
    setup.apply([dict(name='VF_ENCODER', value='auto')])
    assert json.load(open(config.FILE + '.bak')) == {'VF_ENCODER': 'nvenc'}
    assert json.load(open(config.FILE))['VF_ENCODER'] == 'auto'
