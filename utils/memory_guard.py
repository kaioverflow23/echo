"""Job-only CPU memory protection; never changes the container's root limits.

Use a delegated cgroup when available. An independent watchdog additionally
checks process-tree RSS and machine MemAvailable, including native allocations.
"""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.cpu_memory import available_bytes, memory_settings

_lock = threading.Lock()
_watcher = None
_owner = None


def process_snapshot():
    page = os.sysconf("SC_PAGE_SIZE")
    result = {}
    for path in Path("/proc").iterdir():
        if not path.name.isdigit():
            continue
        try:
            data = (path / "stat").read_text().rsplit(")", 1)[1].split()
            if data[0] != "Z":
                result[int(path.name)] = (int(data[1]), int(data[21]) * page, data[19])
        except (OSError, ValueError, IndexError):
            continue
    return result


def process_family(snapshot, root, exclude=None):
    family = {root}
    while True:
        added = {
            pid
            for pid, (parent, _, _) in snapshot.items()
            if parent in family and pid not in family and (pid != exclude)
        }
        if not added:
            return family
        family.update(added)


def _cgroup(limit):
    """Configure only a new child group; enclosing host limits are untouched."""
    root = Path("/sys/fs/cgroup")
    if not os.access(str(root), os.W_OK):
        return None
    group = root / ("echo-" + str(os.getpid()) + "-" + str(time.monotonic_ns()))
    try:
        group.mkdir()
        (group / "memory.max").write_text(str(limit))
        if (group / "memory.swap.max").exists():
            (group / "memory.swap.max").write_text("0")
        if (group / "memory.oom.group").exists():
            (group / "memory.oom.group").write_text("1")
        return group
    except OSError:
        try:
            group.rmdir()
        except OSError:
            pass
        return None


def start_memory_guard():
    global _watcher, _owner
    with _lock:
        if _owner == os.getpid() and _watcher is not None:
            if _watcher.poll() is not None:
                raise RuntimeError(
                    "CPU memory watchdog exited; refusing unguarded allocation"
                )
            return
        _, limit, reserve = memory_settings()
        available = available_bytes()
        if available is not None and available < reserve:
            raise MemoryError("CPU MemAvailable is below the ECHO reserve")
        snapshot = process_snapshot()
        pid = os.getpid()
        if pid not in snapshot:
            raise RuntimeError("Cannot read process identity for the CPU memory guard")
        group = _cgroup(limit)
        watcher = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--watch",
                str(pid),
                snapshot[pid][2],
                str(limit),
                str(reserve),
                str(group) if group else "-",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            start_new_session=True,
        )
        if group:
            try:
                (group / "cgroup.procs").write_text(str(pid))
            except OSError:
                watcher.terminate()
                try:
                    group.rmdir()
                except OSError:
                    pass
                raise RuntimeError("Cannot enter the delegated ECHO memory cgroup")
        _watcher = watcher
        _owner = pid
        print(
            "ECHO CPU guard: process-tree RSS limit=%.1f GiB, system reserve=%.1f GiB, cgroup=%s"
            % (
                limit / 1024**3,
                reserve / 1024**3,
                str(group) if group else "unavailable (watchdog only)",
            ),
            file=sys.stderr,
            flush=True,
        )


def watch(root, birth, limit, reserve, group):
    try:
        while True:
            snapshot = process_snapshot()
            if root not in snapshot or snapshot[root][2] != birth:
                return
            family = process_family(snapshot, root, exclude=os.getpid())
            rss = sum((snapshot[pid][1] for pid in family if pid in snapshot))
            available = available_bytes()
            if rss > limit or (available is not None and available < reserve):
                event = {
                    "event": "echo_cpu_memory_limit",
                    "pid": root,
                    "process_tree_rss": rss,
                    "limit": limit,
                    "available": available,
                    "reserve": reserve,
                }
                print(json.dumps(event), file=sys.stderr, flush=True)
                if os.environ.get("ECHO_MEMORY_LOG"):
                    try:
                        with open(os.environ["ECHO_MEMORY_LOG"], "a") as handle:
                            handle.write(json.dumps(event) + "\n")
                    except OSError:
                        pass
                targets = {pid: snapshot[pid][2] for pid in family if pid in snapshot}
                for sig in (signal.SIGTERM, signal.SIGKILL):
                    current = process_snapshot()
                    for pid in sorted(targets, key=lambda p: p == root):
                        if pid in current and current[pid][2] == targets[pid]:
                            try:
                                os.kill(pid, sig)
                            except ProcessLookupError:
                                pass
                    time.sleep(0.25)
                return
            time.sleep(0.25)
    finally:
        if group != "-":
            try:
                Path(group).rmdir()
            except OSError:
                pass


if __name__ == "__main__":
    if len(sys.argv) != 7 or sys.argv[1] != "--watch":
        raise SystemExit("This module is the internal ECHO memory watchdog")
    watch(
        int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
    )
