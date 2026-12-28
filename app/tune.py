"""Benchmark FP32 inference within the current Linux CPU allocation."""

import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path


def quota(root=Path("/sys/fs/cgroup")):
    """Count whole CPUs in the container's CFS quota, when exposed."""
    try:
        if (root / "cpu.max").is_file():
            budget, period = (root / "cpu.max").read_text().split()
            if budget == "max":
                return None
        else:
            budget = (root / "cpu/cpu.cfs_quota_us").read_text()
            period = (root / "cpu/cpu.cfs_period_us").read_text()
        if int(budget) > 0:
            return max(1, int(budget) // int(period))
    except (OSError, ValueError, ZeroDivisionError):
        pass
    return None


def local_cores(allowed, root=Path("/sys/devices/system/cpu")):
    """Pick one allowed hardware thread per core on the largest visible node."""
    nodes = defaultdict(dict)
    for cpu in sorted(allowed):
        base = root / f"cpu{cpu}"
        try:
            node = next(base.glob("node[0-9]*")).name
            siblings = (base / "topology/thread_siblings_list").read_text().strip()
        except (StopIteration, OSError):
            return []
        nodes[node].setdefault(siblings, cpu)
    return list(max(nodes.values(), key=len).values()) if nodes else []


def candidates(limit, cores):
    for n in sorted({1, 2, 4, 6, 8, 12, 16, limit}):
        if n > limit:
            break
        yield n, ""
        if 1 < n <= len(cores):
            yield n, ",".join(map(str, cores[:n]))


def trial(folder, threads, cpu_list):
    # Set affinity before loading weights and starting the ORT worker pool.
    if cpu_list:
        try:
            os.sched_setaffinity(0, {int(s) for s in cpu_list.split(",")})
        except OSError:
            return None
    import engine

    with tempfile.TemporaryDirectory() as work:
        pair = engine.load(folder, Path(work), threads)
        medians = []
        for question in ("привет, как дела?", "Привет! " * 80):
            times = []
            for _ in range(4):
                start = time.perf_counter()
                engine.generate(*pair, [], question, limit=8, benchmark=True)
                times.append(time.perf_counter() - start)
            medians.append(statistics.median(times[1:]))
        return medians


def tune(folder, max_threads):
    allowed = os.sched_getaffinity(0)
    limit = min(len(allowed), quota() or len(allowed), max_threads, 16)
    cores = local_cores(allowed)
    print(f"Testing up to {limit} threads. Each trial generates 8 tokens.")
    print("Threads  CPU list                 Short prompt   Long prompt")
    results = []
    for threads, mask in candidates(limit, cores):
        # Each subprocess exits before the next session allocates the model.
        command = [sys.executable, __file__, str(folder), str(threads), mask]
        timing = json.loads(subprocess.check_output(command, text=True))
        if timing is None:
            print(f"Skipping CPU list {mask} (affinity unavailable)")
            continue
        short, long = timing
        print(f"{threads:>7}  {mask or 'scheduler':<23}  {short:9.3f}s    {long:9.3f}s")
        results.append((short + long, threads, mask))
    # Prefer fewer threads and normal scheduling when the difference is small.
    cutoff = min(results)[0] * 1.05
    _, threads, mask = next(row for row in results if row[0] <= cutoff)
    print("Suggested Compose .env settings (no files changed)")
    print(f"KASHKA_THREADS={threads}")
    print(f"KASHKA_CPUSET={mask}")


if __name__ == "__main__":
    print(json.dumps(trial(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3])))
