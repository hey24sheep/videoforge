"""tools/bench.py: the hash timing measures cache hits, leaves os.environ and the cache root as they were."""
import importlib.util, os

from vf import fhash

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _bench():
    spec = importlib.util.spec_from_file_location('vf_bench', os.path.join(ROOT, 'tools', 'bench.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_cache_hash_times_hits_and_restores_state(monkeypatch):
    b = _bench()
    env, root = dict(os.environ), fhash.cache_root()
    n = []
    real = fhash._hash_bytes
    monkeypatch.setattr(fhash, '_hash_bytes', lambda p: n.append(p) or real(p))
    cold, mem, db = b.cache_hash(mb=1)
    assert len(n) == 1          # hashed once; every later call was a memory or sqlite stat-cache hit
    assert cold > 0 and mem > 0 and db > 0
    assert dict(os.environ) == env and fhash.cache_root() == root
    assert fhash._DB['conn'] is None


def test_child_builds_get_utf8_output():
    src = open(os.path.join(ROOT, 'tools', 'bench.py'), encoding='utf-8').read()
    assert "PYTHONIOENCODING='utf-8'" in src and 'os.devnull' not in src
