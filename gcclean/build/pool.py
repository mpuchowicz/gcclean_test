"""Per-athlete work in worker processes. Each task is one athlete. The tasks run in chunks, each
on a fresh process pool, so memory a library keeps after a large partition is given back when the
chunk ends. Workers are not recycled inside a pool: ProcessPoolExecutor's max_tasks_per_child
hangs on Windows once it replaces a worker. Results come back in task order, so the output does
not depend on the worker count."""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor

# Worker count: an execution setting (results do not depend on it). Set by `--workers`.
WORKERS = 1
TASKS_PER_WORKER = 25
# Each worker runs polars on one thread, as the substrate workers do.
WORKER_POLARS_THREADS = "1"
PROGRESS_EVERY = 25


def map_athletes(fn, tasks, label: str, workers: int | None = None):
    """[fn(task) for task in tasks], computed in worker processes, in task order."""
    n = workers or WORKERS
    chunk = n * TASKS_PER_WORKER
    saved = os.environ.get("POLARS_MAX_THREADS")
    os.environ["POLARS_MAX_THREADS"] = WORKER_POLARS_THREADS
    out = []
    t0 = time.time()
    print(f"  {label}: {len(tasks)} athletes on {n} workers", flush=True)
    try:
        for start in range(0, len(tasks), chunk):
            with ProcessPoolExecutor(max_workers=n) as ex:
                for r in ex.map(fn, tasks[start : start + chunk]):
                    out.append(r)
                    i = len(out)
                    if i % PROGRESS_EVERY == 0 or i == len(tasks):
                        print(f"  {label}: {i}/{len(tasks)} athletes, {time.time() - t0:.0f} s",
                              flush=True)
    finally:
        if saved is None:
            os.environ.pop("POLARS_MAX_THREADS", None)
        else:
            os.environ["POLARS_MAX_THREADS"] = saved
    return out
