"""Helper for tests/test_cache.py: one slow memo_file entry, made by several threads / processes at once.
Every real computation appends a line to $VF_TEST_COUNTER."""
import os, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vf import memo  # noqa: E402


@memo.memo_file('global', '.txt')
def slow_make(tag, out=None):
    with open(os.environ['VF_TEST_COUNTER'], 'a') as f:
        f.write('x\n')
    time.sleep(0.6)
    with open(out, 'w') as f:
        f.write(tag)


@memo.memo('global')
def slow_value(tag):
    with open(os.environ['VF_TEST_COUNTER'], 'a') as f:
        f.write('v\n')
    time.sleep(0.6)
    return {'tag': tag}
