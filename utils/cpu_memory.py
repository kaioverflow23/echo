"""Conservative CPU workspace admission and bounded task submission."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path

GiB = 1024**3


def memory_settings():
    values = []
    for name, default in (
        ("ECHO_CPU_WORKSPACE_GB", 8),
        ("ECHO_CPU_MEMORY_GB", 32),
        ("ECHO_CPU_RESERVE_GB", 8),
    ):
        value = float(os.environ.get(name, default))
        if not math.isfinite(value) or value <= 0:
            raise ValueError(name + " must be finite and positive")
        values.append(int(value * GiB))
    return tuple(values)


def available_bytes():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def check_cpu_allocation(size):
    """Reject a known large allocation before touching its pages."""
    _, limit, reserve = memory_settings()
    rss = 0
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) * 1024
                break
    except OSError:
        pass
    available = available_bytes()
    if size + rss > limit or (available is not None and size + reserve > available):
        raise MemoryError(
            "Requested CPU allocation exceeds the ECHO memory budget; reduce batch/preload size"
        )


def workspace_workers(requested, count, points):
    """Admit symbol buffers and native scratch within a shared workspace budget."""
    if requested is not None and requested <= 0:
        raise ValueError("max_workers must be positive or None")
    budget, _, reserve = memory_settings()
    available = available_bytes()
    if available is not None:
        budget = min(budget, max(0, available - reserve))
    per_task = 96 * points + 64 * 1024**2
    if per_task > budget:
        raise MemoryError(
            "CPU coder workspace exceeds the memory budget; use smaller fields or increase ECHO_CPU_WORKSPACE_GB"
        )
    return min(
        count, requested if requested is not None else 2, max(1, budget // per_task)
    )


def bounded_map(function, items, workers):
    """At most `workers` submitted/running/completed-but-unconsumed tasks."""
    source = iter(items)
    with ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix="echo-coder"
    ) as pool:
        pending = deque()
        try:
            for _ in range(workers):
                try:
                    item = next(source)
                except StopIteration:
                    break
                pending.append(pool.submit(function, item))
            while pending:
                future = pending.popleft()
                result = future.result()
                del future
                yield result
                del result
                try:
                    item = next(source)
                except StopIteration:
                    continue
                pending.append(pool.submit(function, item))
        finally:
            for future in pending:
                future.cancel()
