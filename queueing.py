"""A bounded lane per machine, local receipts, and restartable work."""

import hashlib
import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager

import engine
import link


def dump(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, indent=2).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


@contextmanager
def exclusive(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def snapshot(code, worker, attempts=3, misses=0):
    """Retry transport errors only. A failed sample never schedules work."""
    for attempt in range(attempts):
        try:
            return _snapshot(code, worker)
        except link.PairingError:
            return {"state": "pairing"}
        except OSError:
            misses = min(3, misses + 1)
            if attempt + 1 < attempts:
                time.sleep(0.25 * (attempt + 1))
        except (ValueError, TypeError, KeyError, RecursionError):
            return {"state": "invalid"}
    return {"state": "offline" if misses >= 3 else "rechecking", "misses": misses}


def _snapshot(code, worker):
    if code is None:
        return worker.status()
    s = link.request(code, {"op": "status"})[0]
    if (
        s["system"] not in ("Darwin", "Windows", "Linux")
        or s["gpu"] not in ("cuda", "mps", None)
        or s["state"] not in ("ready", "memory", "battery", "paused", "busy", "active")
        or type(s["media"]) is not bool
        or any(
            type(s[k]) is not int or not 0 <= s[k] <= 10**9
            for k in ("cores", "threads", "load", "available", "total", "reserve")
        )
        or (
            s["vram"] is not None
            and (type(s["vram"]) is not int or not 0 <= s["vram"] < 10**9)
        )
    ):
        raise ValueError("Invalid status.")
    active = s.get("running", [])
    if (
        type(s.get("overlap", False)) is not bool
        or type(s.get("gpu_in_use", False)) is not bool
        or type(s.get("committed", 0)) is not int
        or not 0 <= s.get("committed", 0) <= 10**9
        or not isinstance(active, list)
        or len(active) > 2
        or any(item not in engine.OPS for item in active)
        or active
        and s["state"] == "ready"
        or s["load"] > 100
        or s["available"] > s["total"]
    ):
        raise ValueError("Invalid worker activity.")
    return s


def describe(name, s):
    hints = {
        "offline": "Three missed checks. Check power and network.",
        "rechecking": "Waiting for a fresh reply.",
        "pairing": "Check the worker and pair its current session.",
        "invalid": "Invalid worker status. Check both versions.",
    }
    if s["state"] in hints:
        print(f"  {name:<20} {s['state']:<11}  {hints[s['state']]}")
        return
    gpu = s["gpu"] or "-"
    if s["vram"] is not None:
        gpu += f" ({s['vram']} MiB free)"
    system = "macOS" if s["system"] == "Darwin" else s["system"]
    print(
        f"  {name:<20} {s['state']:<8} {system:<8} {s['cores']:>2} CPU {s['load']:>3}%  "
        f"{s['available'] / 1024:>5.1f}/{s['total'] / 1024:.1f} GiB free  GPU {gpu}  "
        f"media {'on' if s['media'] else 'off'}"
        + ("  overlap on" if s.get("overlap") else "")
        + ("  stage " + str(s["part"] + 1) if type(s.get("part")) is int else "")
        + ("  |  " + " + ".join(s["running"]) if s.get("running") else ""),
        flush=True,
    )


def poll(worker, nodes, previous=None):
    with ThreadPoolExecutor(max_workers=17) as executor:
        futures = {
            name: executor.submit(
                snapshot,
                code,
                worker,
                3 if previous is None else 1,
                (previous or {}).get(name, {}).get("misses", 0),
            )
            for name, code in nodes.items()
        }
        return {name: f.result() for name, f in futures.items()}


def watch(worker):
    previous, sessions = {}, {}
    while True:
        nodes = {"main": None, **link.peers()}
        unchanged = {
            name: previous[name]
            for name, code in nodes.items()
            if name in previous and sessions.get(name) == code
        }
        previous = poll(worker, nodes, unchanged)
        sessions = nodes
        yield previous


class Pool:
    def __init__(self, worker, peers, remote_only=False):
        self.worker = worker
        self.nodes = dict(peers)
        if not remote_only:
            self.nodes["main"] = None
        self.remote_only = remote_only
        self.failures = []
        self.untrusted = set()
        self.records = []
        self.cache_count = 0
        self.lock = threading.Lock()
        self.inspect()

    def inspect(self):
        self.states = poll(self.worker, self.nodes)
        for name, s in self.states.items():
            describe(name, s)

    def eligible(self, task, size):
        names = []
        for name, s in self.states.items():
            if not engine.accepts(s, task) or not engine.fits(s, task["op"], size):
                continue
            if task["op"] in engine.MEDIA and not s["media"]:
                continue
            if task["device"] == "gpu" and not s["gpu"]:
                continue
            names.append(name)
        return sorted(
            names,
            key=lambda n: (
                task["device"] == "auto" and not self.states[n]["gpu"],
                n == "main",
            ),
        )

    def process(self, folder, items):
        # Each item supplies data lazily to keep a large file queue off the heap.
        outputs = [None] * len(items)
        pending = list(range(len(items)))
        size = max(i[2] for i in items)
        if self.records:
            # A subsequent round may reuse a recovered helper. Never retry invalid results.
            refresh = {
                name: code
                for name, code in self.nodes.items()
                if code
                and name not in self.untrusted
                and self.states[name]["state"] != "ready"
            }
            if refresh:
                self.states.update(poll(self.worker, refresh, self.states))
        names = self.eligible(items[0][1], size)
        if not names:
            raise RuntimeError(
                "No eligible machines. Check power, RAM, GPU, media support and pairing."
            )

        rejected = set()

        def take():
            with self.lock:
                return pending.pop(0) if pending else None

        def lane(name, index):
            while index is not None:
                key, task, _, read, suffix = items[index]
                data = read()
                if not 0 < len(data) <= link.MAX_DATA:
                    raise ValueError("Input exceeds 64 MiB or is empty.")
                job = digest(dump(task) + data)
                path = folder / (key + ".json")
                dest = folder / (key + suffix) if suffix else None
                if path.exists():
                    r = json.loads(path.read_bytes())
                    if r["job"] != job:
                        raise ValueError(
                            "Saved job differs. Start in a new output directory."
                        )
                    blob = dest.read_bytes() if dest else b""
                    if (
                        digest(blob) != r["output"]
                        or digest(dump(r["reply"])) != r["receipt"]
                    ):
                        raise ValueError(
                            "Saved output or receipt changed. Start a fresh run."
                        )
                    if self.remote_only and r["node"] == "main":
                        raise ValueError(
                            "A saved result came from main. Start fresh for a remote test."
                        )
                    engine.verify(task, data, r["reply"], blob)
                    cached = True
                else:
                    start = time.monotonic()
                    try:
                        code = self.nodes[name]
                        if code is None:
                            reply, blob = self.worker.run(task, data)
                        else:
                            reply, blob = link.request(code, task, data)
                        engine.verify(task, data, reply, blob)
                        seconds = reply["seconds"]
                        if (
                            type(seconds) not in (float, int)
                            or not math.isfinite(seconds)
                            or not 0 <= seconds <= 10000
                        ):
                            raise ValueError("Invalid timing.")
                        # Keep only expected data from the paired machine.
                        reply = {
                            k: reply[k]
                            for k in (
                                "op",
                                "input",
                                "seconds",
                                "device",
                                "weights",
                                "frames",
                            )
                            if k in reply
                            and (k != "weights" or task["op"] == "train")
                            and (k != "frames" or task["op"] == "frames")
                        }
                    except Exception as e:
                        if name == "main":
                            raise
                        with self.lock:
                            self.failures.append(name)
                            rejected.add(name)
                            if isinstance(e, link.WorkerBusy):
                                self.states[name] = {"state": "busy"}
                            elif isinstance(e, OSError):
                                self.states[name] = {"state": "rechecking", "misses": 1}
                            else:
                                self.untrusted.add(name)
                                self.states[name] = {"state": "declined"}
                            pending.insert(0, index)
                            print(
                                f"  {name} declined {key} ({type(e).__name__}). Reassigning.",
                                flush=True,
                            )
                        return
                    r = {
                        "job": job,
                        "node": name,
                        "reply": reply,
                        "output": digest(blob),
                        "receipt": digest(dump(reply)),
                        "elapsed": round(time.monotonic() - start, 4),
                    }
                    if dest:
                        link.store(dest, blob)
                    link.store(path, dump(r))
                    cached = False
                with self.lock:
                    outputs[index] = r["reply"]
                    self.records.append(
                        {
                            "key": key,
                            "node": r["node"],
                            "device": r["reply"]["device"],
                            "elapsed": r["elapsed"],
                            "cached": cached,
                        }
                    )
                    self.cache_count += int(cached)
                    print(
                        f"  {key:<17} {r['node']:<20} {r['reply']['device']:<5} "
                        f"{'saved' if cached else str(r['elapsed']) + 's'}",
                        flush=True,
                    )
                del data, blob
                index = take()

        while pending and names:
            starts = [(name, take()) for name in names[: len(pending)]]
            with ThreadPoolExecutor(max_workers=len(starts)) as ex:
                for f in as_completed([ex.submit(lane, n, i) for n, i in starts]):
                    f.result()
            names = [n for n in names if n not in rejected]
        if pending or any(x is None for x in outputs):
            raise RuntimeError(
                "Unfinished work. Check worker consoles, then resume this run."
            )
        return outputs
