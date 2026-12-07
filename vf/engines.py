"""Video engines of the K6 path (`gen: {profile: k6, engine: <name>}`): one entry per engine that makes the raw clip.

Everything after the raw clip (clip QC, start trim, lip-sync, finishing) is shared, so an engine is only:
  - a batch runner: a module that takes a jobs.json list and writes each job's `out` (see docs/reference.md
    "Adding an engine"),
  - a size rule, a native frame rate and the extra arguments its runner needs,
  - a cache-key version string (the existing constant in vf/k6.py; the key formula itself lives in k6._clip_key).

`k6` is the default engine (no `engine:` key on the job). get(name) raises on an unknown name: a typo used to fall
back to K6 silently.
"""
from dataclasses import dataclass, field

from . import k6 as _k6

DEFAULT = 'k6'


@dataclass(frozen=True, eq=False)
class Engine:
    name: str                    # the `gen.engine` value
    title: str                   # shown in the build log
    version: str                 # cache-key version string (vf/k6.py constant)
    runner: str                  # 'k6' = vf.gen.k6_batch (k6.clips); 'batch' = JSON-line batch runner (k6._engine_clips)
    venv: str                    # 'gen' | 'talk' (which AI venv runs the module)
    module: str                  # python -m <module> jobs.json
    fps: int                     # native frame rate of the raw clip
    size: tuple = None           # portrait (W, H) default; None = k6.SIZE[hires]
    k6_size: bool = True         # `gen.k6_size: [W, H]` overrides the default size
    last_image: bool = False     # the runner pins an end frame (`last_image` / `last_keyframe` / `last_image: same`)
    extra: dict = field(default_factory=dict)  # fixed arguments added to every runner job (part of the job payload)

    @property
    def python(self):
        return {'gen': _k6.GEN_PY, 'talk': _k6.TALK_PY}[self.venv]

    def portrait_size(self, g):
        """(W, H) portrait clip size for a shot's gen block."""
        if self.k6_size and g.get('k6_size'):
            return tuple(int(x) for x in g['k6_size'])
        if self.size is None:
            return _k6.SIZE[bool(g.get('hires'))]
        return self.size


ENGINES = {e.name: e for e in (
    Engine('k6', 'Kandinsky 6.0 Lite distill', _k6.K6_VERSION, 'k6', 'gen', 'vf.gen.k6_batch', 24),
    # the `wan` engine always runs at its own size (k6_size is ignored, as before the registry)
    Engine('wan', 'Wan 2.2 TI2V 5B', _k6.WAN_VERSION, 'batch', 'gen', 'vf.gen.video', 24, size=_k6.WAN_SIZE,
           k6_size=False, extra=dict(profile='fast')),
    Engine('ltx', 'LTX-2.5 distilled', _k6.LTX_VERSION, 'batch', 'talk', 'vf.gen.ltx_batch', 24, size=_k6.LTX_SIZE),
    Engine('wan22', 'Wan 2.2 I2V A14B (WanGP int8)', _k6.WAN22_VERSION, 'batch', 'talk', 'vf.gen.ltx_batch', 16,
           size=_k6.WAN22_SIZE, last_image=True,
           extra=dict(model='i2v_2_2', round=4, fps=16, wgp=_k6._WAN22_WGP)),
)}


def get(name):
    """The engine for a `gen.engine` value (None/'' = the default K6). Raises ValueError on an unknown name."""
    name = name or DEFAULT
    try:
        return ENGINES[name]
    except KeyError:
        raise ValueError(f'unknown video engine {name!r}; known: {", ".join(sorted(ENGINES))}') from None


def of_job(job):
    """The engine a k6-profile job runs on (jobs carry `engine` only for non-default engines)."""
    return get(job.get('engine'))
