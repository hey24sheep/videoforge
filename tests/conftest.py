"""Every test runs with the cache root in its own temporary folder: no test may touch the real cache/."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vf import fhash  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated_cache(tmp_path_factory):
    old, old_legacy = fhash.CACHE_ROOT, fhash.LEGACY_ROOTS
    fhash.set_cache_root(str(tmp_path_factory.mktemp('cache_root')))
    fhash.LEGACY_ROOTS = []   # legacy lookups never read the real <repo>/cache (tests set their own old roots)
    yield
    fhash.LEGACY_ROOTS = old_legacy
    fhash.set_cache_root(old)
