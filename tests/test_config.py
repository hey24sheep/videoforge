"""Settings: `vf config set` refuses NaN / inf / bad ports / a broken thermal order, and thermal.limits() sanitises
whatever reaches it (env or file). Owner rule: CPU, GPU and RAM never above 80 C."""
import json, os

import pytest

from vf import config, thermal

THERMAL = ('VF_TEMP_MAX', 'VF_TEMP_SOFT', 'VF_TEMP_RESUME', 'VF_TEMP_CRIT', 'VF_TEMP_HOT_MIN', 'VF_TEMP_FORCE',
           'VF_THERMAL', 'VF_TEMP_POLL', 'VF_TEMP_BLIND', 'VF_TEMP_FAST_POLL', 'VF_TEMP_HOLD', 'VF_TEMP_CRIT_HOLD',
           'VF_TEMP_ZONE')


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    """vf.config.json in tmp; no thermal settings from the environment."""
    monkeypatch.setenv('VF_CONFIG_FILE', str(tmp_path / 'vf.config.json'))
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
    assert not os.path.exists(config.path())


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
    d = json.load(open(config.path()))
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
    open(config.path(), 'w').write('{"VF_ENCODER": "nvenc"}')
    setup.apply([dict(name='VF_ENCODER', value='cpu')])
    setup.apply([dict(name='VF_ENCODER', value='auto')])
    assert json.load(open(config.path() + '.bak')) == {'VF_ENCODER': 'nvenc'}
    assert json.load(open(config.path()))['VF_ENCODER'] == 'auto'


@pytest.mark.parametrize('name,value', [
    ('VF_TEMP_HOLD', '30'), ('VF_TEMP_CRIT_HOLD', '10'), ('VF_TEMP_POLL', '60'), ('VF_TEMP_BLIND', '50'),
    ('VF_TEMP_FAST_POLL', '5'), ('VF_TEMP_ZONE', 'watch'), ('VF_TEMP_FAST_POLL', '0.1'), ('VF_TEMP_FAST_POLL', '0'),
    ('VF_TEMP_BLIND', '0')])
def test_looser_guard_settings_need_force(cfg, name, value):
    assert config.validate(name, value) is not None
    assert config.main(['set', name, value]) == 2 and not os.path.exists(config.path())


@pytest.mark.parametrize('name,value', [('VF_TEMP_HOLD', '5'), ('VF_TEMP_CRIT_HOLD', '1'), ('VF_TEMP_POLL', '4'),
                                        ('VF_TEMP_BLIND', '2'), ('VF_TEMP_FAST_POLL', '0.5'),
                                        ('VF_TEMP_ZONE', 'limit')])
def test_tighter_guard_settings_are_allowed(cfg, name, value):
    assert config.validate(name, value) is None


def test_zone_watch_with_force_saves_the_force_flag(cfg):
    assert config.main(['set', 'VF_TEMP_ZONE', 'watch', '--force']) == 0
    assert json.load(open(config.path())) == {'VF_TEMP_ZONE': 'watch', 'VF_TEMP_FORCE': '1'}


@pytest.mark.parametrize('env,key,want', [
    ({'VF_TEMP_HOLD': '300'}, 'hold', 10.0), ({'VF_TEMP_HOLD': '300', 'VF_TEMP_FORCE': '1'}, 'hold', 300.0),
    ({'VF_TEMP_HOLD': '2'}, 'hold', 2.0), ({'VF_TEMP_CRIT_HOLD': '60'}, 'crit_hold', 3.0),
    ({'VF_TEMP_POLL': '120'}, 'poll', 10.0), ({'VF_TEMP_BLIND': '99'}, 'blind', 3),
    ({'VF_TEMP_FAST_POLL': 'fast'}, 'fast_poll', 2.0), ({'VF_TEMP_FAST_POLL': '0.01'}, 'fast_poll', 0.5),
    ({'VF_TEMP_FAST_POLL': '9'}, 'fast_poll', 2.0), ({'VF_TEMP_ZONE': 'watch'}, 'zone', 'limit'),
    ({'VF_TEMP_ZONE': 'watch', 'VF_TEMP_FORCE': '1'}, 'zone', 'watch')])
def test_limits_cap_loose_guard_settings(cfg, monkeypatch, env, key, want):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert thermal.limits()[key] == want


def test_config_file_override(cfg, monkeypatch, tmp_path):
    """VF_CONFIG_FILE moves the settings file (tests never touch the repo's vf.config.json); relative = repo folder."""
    assert config.path() == str(tmp_path / 'vf.config.json')
    assert config.main(['set', 'VF_ENCODER', 'cpu']) == 0
    assert json.load(open(tmp_path / 'vf.config.json')) == {'VF_ENCODER': 'cpu'}
    assert config.load_file() == {'VF_ENCODER': 'cpu'}
    monkeypatch.setenv('VF_CONFIG_FILE', 'sub/x.json')
    assert config.path() == os.path.join(config.ROOT, 'sub', 'x.json')
    assert config.validate('VF_CONFIG_FILE', 'y.json') is not None   # the file cannot name itself


def test_import_missing_file_says_so(cfg, tmp_path):
    from vf import ui
    with pytest.raises(ui.UsageError, match='no such settings file.*vf config export'):
        config.main(['import', str(tmp_path / 'nope.json')])
    (tmp_path / 'bad.json').write_text('[1, 2]')
    with pytest.raises(ui.UsageError, match='not a settings file'):
        config.main(['import', str(tmp_path / 'bad.json')])


def test_relative_state_dirs_resolve_against_the_repo(monkeypatch, tmp_path):
    """Two processes in different working folders must find the same slot lock and job records."""
    import importlib.util, subprocess, sys
    from vf import procid
    monkeypatch.setenv('VF_STATE_DIR', 'some_state')
    monkeypatch.chdir(tmp_path)
    assert procid.state_dir() == os.path.join(procid.ROOT, 'some_state')
    monkeypatch.setenv('VF_JOBS_DIR', 'some_jobs')
    spec = importlib.util.spec_from_file_location('jw_cfg', os.path.join(procid.ROOT, 'tools', 'jobwatch.py'))
    jw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(jw)
    assert jw.JOBS == os.path.join(procid.ROOT, 'some_jobs')
    code = 'import sys; sys.path.insert(0, sys.argv[1]); from vf import procid; print(procid.state_dir())'
    out = subprocess.run([sys.executable, '-c', code, procid.ROOT], capture_output=True, text=True,
                         cwd=str(tmp_path), env=dict(os.environ, VF_STATE_DIR='some_state')).stdout.strip()
    assert out == procid.state_dir()
    (tmp_path / 'afile').write_text('x')
    assert config.validate('VF_STATE_DIR', str(tmp_path / 'afile')) is not None
    assert config.validate('VF_STATE_DIR', 'some_state') is None


def test_more_loosening_settings_need_force():
    from vf import config
    assert config._looser('VF_JOB_PRIORITY', 'normal') and not config._looser('VF_JOB_PRIORITY', 'idle')
    assert config._looser('VF_TEMP_CPU_OFFSET', '4') and not config._looser('VF_TEMP_CPU_OFFSET', '10')
    assert config._looser('VF_CPU_CORES', '512') and not config._looser('VF_CPU_CORES', '1')
    assert config.validate('VF_ENGINE_IDLE', '1800') is None
