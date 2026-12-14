"""The one GPU worker: Whisper, Parakeet and Kokoro never run at the same time. Not first come, first served: hearing
the user first (their words, the talk-over check), then Claude's voice, then background work. A running job is never
interrupted. Ported from the original call engine's core.py (GPUQueue / GPUJobs)."""
import collections
import concurrent.futures
import itertools
import queue
import threading
import time

HEAR, VOICE, NAME, BACKGROUND = 0, 1, 2, 3


class GPUQueue:
    def __init__(self):
        self.q = queue.PriorityQueue()
        self.seq = itertools.count()
        self.ran = collections.deque(maxlen=30)         # (kind, started, ended) of recent jobs, for slow-wait notes
        self.on_wait = None                             # called (kind, waited_s) when hearing/voice waited > 0.3 s
        threading.Thread(target=self._work, daemon=True, name="gpu").start()

    def submit(self, prio, kind, fn, *args):
        f = concurrent.futures.Future()
        self.q.put((prio, next(self.seq), f, fn, args, kind, time.time()))
        return f

    def _work(self):
        while True:
            prio, _, f, fn, args, kind, t_in = self.q.get()
            if not f.set_running_or_notify_cancel():    # cancelled while it waited (a stale early transcript)
                continue
            t0 = time.time()
            try:
                f.set_result(fn(*args))
            except BaseException as e:  # noqa: BLE001 — the worker thread must never die
                f.set_exception(e)
            self.ran.append((kind, t0, time.time()))
            if prio < 2 and t0 - t_in > 0.3 and self.on_wait:
                try:
                    self.on_wait(kind, round(t0 - t_in, 2))
                except Exception:  # noqa: BLE001
                    pass


class GPUJobs(concurrent.futures.Executor):
    """One kind of job on the GPU queue, usable as loop.run_in_executor(...)'s executor."""

    def __init__(self, prio, kind):
        self.prio, self.kind = prio, kind

    def submit(self, fn, *args, **kwargs):
        return GPU.submit(self.prio, self.kind, fn, *args)


GPU = GPUQueue()
GPU_HEAR = GPUJobs(HEAR, "your words")
GPU_TALKOVER = GPUJobs(HEAR, "talk-over check")
GPU_VOICE = GPUJobs(VOICE, "voice")
GPU_NAME = GPUJobs(NAME, "name check")            # Whisper's ear for the word list (hearing.check_names), behind
GPU_BACKGROUND = GPUJobs(BACKGROUND, "background")
