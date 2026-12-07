"""CLI dispatch: `vf help <command>`, VF_CWD path rewriting, `vf logs -n`, the MCP job contract, `vf run <folder>`."""
import os, sys, types

import pytest

from vf import ui


@pytest.mark.parametrize('cmd', list(ui.COMMANDS))
def test_help_every_command(cmd, monkeypatch, capsys):
    from vf.__main__ import _main
    monkeypatch.setattr(sys, 'argv', ['vf', 'help', cmd])
    with pytest.raises(SystemExit) as e:
        _main()
    assert e.value.code in (0, None), capsys.readouterr()
    assert 'usage' in capsys.readouterr().out.lower()


def test_help_alone_is_the_overview(monkeypatch, capsys):
    from vf.__main__ import _main
    monkeypatch.setattr(sys, 'argv', ['vf', 'help'])
    _main()
    assert 'usual path' in capsys.readouterr().out


def test_cwd_rewrites_only_paths(tmp_path):
    from vf.__main__ import _cwd_args
    cwd, root = tmp_path / 'here', tmp_path / 'repo'
    (cwd / 'ep02').mkdir(parents=True)
    (root / 'series' / 'demo' / 'ep01').mkdir(parents=True)
    for f in ('short', 'cpu', 'script'):
        (cwd / f).write_text('x')
    c, r = str(cwd), str(root)
    # an option value is never a path, even when a file of that name exists
    out = _cwd_args(['build', 'ep02', '--formats', 'short', '--preview'], c, r)
    assert out == ['build', os.path.join(c, 'ep02'), '--formats', 'short', '--preview']
    assert _cwd_args(['build', 'ep02', '--formats=short'], c, r)[2] == '--formats=short'
    # a flag before the positional
    assert _cwd_args(['build', '--preview', 'ep02', '--formats', 'yt'], c, r)[2] == os.path.join(c, 'ep02')
    # repo-relative paths the user meant stay; new (output) paths join VF_CWD, in both option forms
    assert _cwd_args(['lint', 'series/demo/ep01'], c, r)[1] == 'series/demo/ep01'
    assert _cwd_args(['check', 'ep02', '--video', 'new.mp4'], c, r)[3] == os.path.join(c, 'new.mp4')
    assert _cwd_args(['check', 'ep02', '--video=new.mp4'], c, r)[2] == '--video=' + os.path.join(c, 'new.mp4')
    # config values and sub-command words are not paths; config export FILE is
    assert _cwd_args(['config', 'set', 'VF_ENCODER', 'cpu'], c, r) == ['config', 'set', 'VF_ENCODER', 'cpu']
    assert _cwd_args(['config', 'export', 'all.json'], c, r)[2] == os.path.join(c, 'all.json')
    assert _cwd_args(['judge', 'critics', 'dialogue', '--out', 'd'], c, r)[2] == 'dialogue'
    assert _cwd_args(['judge', 'clip', 'script'], c, r)[2] == os.path.join(c, 'script')   # exists there
    assert _cwd_args(['logs', 'short'], c, r) == ['logs', 'short']   # a job name


def _boom():
    raise RuntimeError('internal')


def _usage():
    raise ui.UsageError('bad argument')


def _argparse():
    import argparse
    argparse.ArgumentParser(prog='vf x').parse_args(['--nope'])


@pytest.mark.parametrize('fn,code', [(_boom, 1), (lambda: {}['k'], 1), (_usage, 2), (_argparse, 2)])
def test_exit_codes_internal_error_vs_usage(fn, code, monkeypatch, capsys):
    """0 ok, 1 a gate failed or an internal error, 2 a usage mistake: an unexpected exception is not a usage error."""
    monkeypatch.delenv('VF_JOB', raising=False)
    monkeypatch.delenv('VF_DEBUG', raising=False)
    import argparse
    monkeypatch.setattr(argparse.ArgumentParser, 'error', argparse.ArgumentParser.error)   # run_main patches it
    with pytest.raises(SystemExit) as e:
        ui.run_main(fn)
    assert e.value.code == code
    out = capsys.readouterr()
    assert 'FAIL' in out.err + out.out


@pytest.mark.parametrize('n', ['0', '-3'])
def test_logs_n_must_be_positive(n):
    from vf.status import logs_main
    with pytest.raises(ui.UsageError):
        logs_main(['-n', n])


def test_run_folder_finds_any_generator(tmp_path, monkeypatch):
    from vf import runner
    d = tmp_path / 'ep05'
    d.mkdir()
    (d / 'pilot_gen.py').write_text('print(1)')
    seen = []
    monkeypatch.setattr(runner, '_sh', lambda args, log: seen.append(args) or 0)
    assert runner.run(str(d), until='gen', log=lambda s: None) == 0
    assert seen and seen[0][-1].endswith('pilot_gen.py')
    (d / 'other_gen.py').write_text('print(2)')
    with pytest.raises(ui.UsageError):
        runner.run(str(d), until='gen', log=lambda s: None)


@pytest.fixture
def mcp(monkeypatch):
    """vf.mcp_server with the mcp package stubbed when it is not installed (only the tool functions are tested)."""
    try:
        import mcp.server.mcpserver  # noqa: F401
    except ImportError:
        class Stub:
            def __init__(self, *a, **k):
                pass

            def tool(self, *a, **k):
                return lambda f: f

            resource = prompt = tool
        for name in ('mcp', 'mcp.server'):
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        m = types.ModuleType('mcp.server.mcpserver')
        m.MCPServer = Stub
        monkeypatch.setitem(sys.modules, 'mcp.server.mcpserver', m)
    sys.modules.pop('vf.mcp_server', None)
    import vf.mcp_server as ms
    calls = []
    monkeypatch.setattr(ms, '_job', lambda name, argv, env=None, gpu=True: calls.append(
        dict(name=name, argv=argv, env=env or {}, gpu=gpu)) or dict(ok=True, job=name))
    yield ms, calls
    sys.modules.pop('vf.mcp_server', None)


def test_mcp_jobs_match_the_cli(mcp):
    ms, calls = mcp
    ep = 'series/demo/ep01'
    ms.build(ep, 'short')
    ms.keyframes(ep, 'short')
    ms.voices(ep)
    ms.release_cut(ep, 'yt,short')
    ms.run_pipeline(ep, formats='short', until='cut', watermark=False)
    assert [c['name'] for c in calls] == ['build_demo_ep01', 'keyframes_demo_ep01', 'voices_demo_ep01',
                                          'cut_demo_ep01', 'run_demo_ep01']
    for c in calls:
        assert c['env']['VF_GC'] == '0'
        assert c['env']['VF_ALLOW_ENCODE'] == '0'   # a config-file value must not switch encoders on for MCP
        assert c['gpu']
    assert calls[-1]['env']['VF_WATERMARK'] == '0'
    calls.clear()
    ms.build(ep, 'short', allow_encode=True)
    assert calls[0]['env']['VF_ALLOW_ENCODE'] == '1' and '--allow-encode' in calls[0]['argv']


def test_mcp_run_pipeline_checks_formats_at_every_stage(mcp):
    ms, calls = mcp
    r = ms.run_pipeline('series/demo/ep01', formats='shrot', until='voices')
    assert r['ok'] is False and 'formats' in r['error']
    assert not calls
    ms.run_pipeline('series/demo/ep01', until='lint')
    assert calls[-1]['gpu'] is False   # gen + lint need no GPU slot


def test_mcp_stop_and_log_address_terminal_builds(mcp, monkeypatch):
    ms, _ = mcp
    seen = []
    monkeypatch.setattr(ms, '_vf', lambda *a, **k: seen.append(a) or dict(ok=True, exit=0, output=''))
    ms.job_stop('pid 123')
    assert seen == [('stop', 'pid 123')]
