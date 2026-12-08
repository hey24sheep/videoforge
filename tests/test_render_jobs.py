from vf import build


def test_render_jobs_setting(monkeypatch):
    monkeypatch.delenv('VF_RENDER_JOBS', raising=False)
    assert build.render_jobs() == 1
    monkeypatch.setenv('VF_RENDER_JOBS', '3')
    assert build.render_jobs() == 3
    for bad in ('0', '-2', 'x'):
        monkeypatch.setenv('VF_RENDER_JOBS', bad)
        assert build.render_jobs() == 1
