"""A module with a memoised function: tests/test_review18.py runs it with `python -m` (as the one-shot gen worker runs
vf.gen.video) and imports it, and the two must give the same cache key."""
import json, sys

from vf.memo import key_for, memo


@memo('global', version='fixture-1')
def clip(image, prompt, seed=0, steps=None):
    return [image, prompt, seed, steps]


if __name__ == '__main__':
    print(json.dumps(key_for(getattr(clip, '__wrapped__', clip), ('a.png', 'p'), {'seed': 1})))
    sys.exit(0)
