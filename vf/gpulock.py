"""Cross-process GPU lock (8 GB card: two model loads at once spill to system RAM and stall both).

    from vf.gpulock import gpu_lock
    with gpu_lock('bench i2v'):
        ...

Command line (for ad-hoc scripts): python -m vf.gpulock status
A lock whose owner process is gone (or whose pid now names a newer process) is broken automatically. Creating and
breaking the lock happen under a short OS mutex (gpu.lock.mutex), so a waiter can never delete the fresh lock another
process has just taken in place of the stale one.
"""
import contextlib, json, os, sys, threading, time

from .procid import alive as _alive   # noqa: F401  (vf/gc.py imports _alive from here)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = None   # None: <VF_STATE_DIR>/gpu.lock (vf/procid.py state_dir, read at use); a test may set a path


def _path():
    from .procid import state_dir
    return PATH or os.path.join(state_dir(), 'gpu.lock')


def owner():
    try:
        with open(_path(), encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


# Threads of one process share the file lock but must not use the GPU at the same time (2026-11-03 audit: the
# speculative finishing thread ran RTX VSR/frame generation next to the judge VLM and the next K6 batch -> spill).
# So: a per-process RLock serialises threads (re-entrant for nested use in one thread), and the cross-process file
# lock is taken by the outermost holder only.
_tlock = threading.RLock()
_depth = [0]


@contextlib.contextmanager
def _mutex():
    """Short OS lock around reading, breaking and creating gpu.lock (released by the OS if this process dies)."""
    from .procid import wait_lock, unlock
    fd = wait_lock(_path() + '.mutex', 30)
    try:
        yield
    finally:
        unlock(fd)


class gpu_lock:
    def __init__(self, what='', wait=3600, poll=2.0):
        self.what, self.wait, self.poll = what, wait, poll

    def __enter__(self):
        if not _tlock.acquire(timeout=self.wait):
            raise TimeoutError(f'GPU busy in this process ({self.what})')
        try:
            if _depth[0] == 0:
                self._file_acquire()
        except BaseException:
            _tlock.release()
            raise
        _depth[0] += 1
        return self

    def _file_acquire(self):
        try:   # a step that takes the GPU first waits until CPU/GPU/RAM are under VF_TEMP_SOFT (vf/thermal.py)
            from .thermal import wait_cool
            wait_cool(what=self.what)
        except ImportError:
            pass
        os.makedirs(os.path.dirname(_path()), exist_ok=True)
        t0 = time.time()
        said = False
        while True:
            with _mutex():
                try:
                    fd = os.open(_path(), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                    with os.fdopen(fd, 'w', encoding='utf-8') as f:
                        json.dump(dict(pid=os.getpid(), what=self.what, since=time.time()), f)
                    return
                except FileExistsError:
                    o = owner()
                    # owner died without releasing, its pid was reused, or our own stale entry (an earlier holder in
                    # this process crashed mid-release): break it. Under the mutex nobody can have replaced it since.
                    if o is None or not _alive(int(o.get('pid', -1)), o.get('since')) or \
                            int(o.get('pid', -1)) == os.getpid():
                        try:
                            os.remove(_path())
                        except OSError:
                            pass
                        continue
            if not said:
                print(f'[gpu-lock] waiting for pid {o.get("pid")} ({o.get("what")})', file=sys.stderr, flush=True)
                said = True
            if time.time() - t0 > self.wait:
                raise TimeoutError(f'GPU busy: {o}')
            time.sleep(self.poll)

    def __exit__(self, *exc):
        _depth[0] -= 1
        try:
            if _depth[0] == 0:
                with _mutex():
                    o = owner()
                    if o and int(o.get('pid', -1)) == os.getpid():
                        try:
                            os.remove(_path())
                        except OSError:
                            pass
        finally:
            _tlock.release()


if __name__ == '__main__':   # python -m vf.gpulock status: who holds the GPU lock, if anyone
    print(json.dumps(owner()) if owner() else 'GPU lock: free')
