"""Cable Compute | Share work across trusted computers."""

import argparse
import getpass
import os
import secrets
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path


def arguments(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="op", required=True)
    worker = sub.add_parser("worker", help="Start an invitation-only helper")
    worker.add_argument(
        "--loopback", action="store_true", help="Test on this computer only"
    )
    worker.add_argument("--port", type=int, default=49761)
    worker.add_argument(
        "--media", action="store_true", help="Accept FFmpeg jobs from the controller"
    )
    worker.add_argument(
        "--idle",
        action="store_true",
        help="Decline new jobs when CPU use exceeds 35 percent",
    )
    worker.add_argument(
        "--overlap",
        action="store_true",
        help="Allow one training and one file job concurrently",
    )
    worker.add_argument(
        "--announce",
        action="store_true",
        help="Advertise a temporary label on this private link",
    )
    worker.add_argument(
        "--stage", type=Path, help="Local decoder stage folder for split inference"
    )
    sub.add_parser("discover", help="Listen for nearby helpers for five seconds")
    split = sub.add_parser(
        "split", help="Partition a local Llama checkpoint into CPU stages"
    )
    split.add_argument("out", type=Path)
    split.add_argument("--parts", type=int, default=2)
    origin = split.add_mutually_exclusive_group(required=True)
    origin.add_argument(
        "--source", type=Path, help="Local config.json and SafeTensors folder"
    )
    origin.add_argument(
        "--example",
        action="store_true",
        help="Generate a tiny random decoder for testing",
    )
    generate = sub.add_parser(
        "generate", help="Run greedy inference across selected stages"
    )
    generate.add_argument("first", type=Path, help="Local part-00")
    generate.add_argument(
        "--via",
        nargs="+",
        default=[],
        metavar="ALIAS",
        help="One paired alias per next stage",
    )
    generate.add_argument("--steps", type=int, default=8)
    inputs = generate.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--tokens", type=int, nargs="+", metavar="ID")
    inputs.add_argument(
        "--tokenizer",
        type=Path,
        help="Local tokenizer.json, read the prompt interactively",
    )
    status = sub.add_parser("status", help="Check registered machines")
    status.add_argument(
        "--dashboard", action="store_true", help="Open the local live dashboard"
    )
    status.add_argument("--watch", action="store_true")
    for p in (worker, status):
        p.add_argument(
            "--gpu", action="store_true", help="Probe and enable the local PyTorch GPU"
        )
    for op in ("pair", "forget"):
        sub.add_parser(op).add_argument("alias")
    for op in ("pause", "resume"):
        sub.add_parser(op, help=f"{op.capitalize()} new jobs on this machine")
    pred = sub.add_parser("predict", help="Score a headerless feature CSV locally")
    pred.add_argument("model", type=Path)
    pred.add_argument("csv", type=Path)
    for op, help_text in [
        ("demo", "Train with generated data"),
        ("train", "Fit binary classifiers on numeric CSV"),
        ("pack", "Compress each file independently"),
        ("check", "Decode MP4 files"),
        ("encode", "Make H.264/AAC MP4 copies"),
        ("frames", "Build a lossless picture from ordered RGB PNGs"),
    ]:
        p = sub.add_parser(op, help=help_text)
        if op == "train":
            p.add_argument("csv", type=Path)
        if op in ("demo", "train"):
            modes = p.add_mutually_exclusive_group()
            modes.add_argument(
                "--trials", type=int, help="Independent models, default 4"
            )
            modes.add_argument(
                "--shards", help="Combine updates into one model (2 to 32, or auto)"
            )
        if op == "frames":
            p.add_argument("folder", type=Path)
            p.add_argument("--fps", type=int, default=30)
            p.add_argument("--chunk", type=int, default=8)
        if op in ("pack", "check", "encode"):
            p.add_argument("files", type=Path, nargs="+")
        if op in ("demo", "train", "encode"):
            p.add_argument("--device", choices=["cpu", "auto", "gpu"], default="cpu")
        net = p.add_mutually_exclusive_group()
        net.add_argument(
            "--cluster",
            action="store_true",
            help="Share inputs with all paired ready helpers and use main",
        )
        net.add_argument(
            "--remote-only", action="store_true", help="Use paired machines only"
        )
        p.add_argument("--out", type=Path, help="New directory for private outputs")
        p.add_argument(
            "--continue-run",
            type=Path,
            help="Recheck completed jobs and resume the same inputs",
        )
        p.add_argument(
            "--reserve", type=int, default=1024, help="MiB to leave free on main"
        )
        p.add_argument(
            "--threads", type=int, default=2, help="Local math library thread target"
        )
    worker.add_argument(
        "--reserve", type=int, default=1024, help="MiB to leave free on this worker"
    )
    worker.add_argument("--threads", type=int, default=2)
    a = cli.parse_args(argv)
    if (
        not 1 <= getattr(a, "threads", 2) <= 32
        or not 256 <= getattr(a, "reserve", 1024) <= 10**6
    ):
        cli.error("Use 1 to 32 threads and reserve at least 256 MiB.")
    if getattr(a, "out", None) and getattr(a, "continue_run", None):
        cli.error("Choose a new output or continue an existing one.")
    return a


def train(a, pool, folder):
    import numpy as np

    source = learning.demo() if a.op == "demo" else learning.matrix(a.csv)
    fit, test, center, scale = learning.split(source)
    n = fit.shape[1] - 1
    shards = a.shards is not None
    if a.shards == "auto":
        count = min(len(fit), max(2, len(pool.nodes)))
    else:
        count = int(a.shards) if shards else (4 if a.trials is None else a.trials)
    if not 1 <= count <= 32 or (shards and not 2 <= count <= len(fit)):
        raise ValueError("Use 1 to 32 trials or 2 to 32 nonempty shards.")
    plan = {
        "kind": a.op,
        "method": "shards" if shards else "trials",
        "count": count,
        "source": q.digest(source.tobytes()),
        "shape": list(source.shape),
        "device": a.device,
    }
    manifest(folder, plan)
    blocks = np.array_split(fit, count) if shards else [fit] * count
    weights = learning.init(n, 17)
    results = []
    for turn in range(learning.ROUNDS if shards else 1):
        items = []
        for j, block in enumerate(blocks):
            seed = 17 + turn * 100 + j
            task = {
                "op": "train",
                "device": a.device,
                "seed": seed,
                "cols": n,
                "steps": learning.STEPS if shards else learning.STEPS * learning.ROUNDS,
                "weights": weights if shards else learning.init(n, seed),
            }
            name = (
                f"round-{turn + 1:02d}-{j + 1:02d}" if shards else f"trial-{j + 1:02d}"
            )
            items.append((name, task, block.nbytes, block.tobytes, ""))
        answers = pool.process(folder, items)
        if shards:
            weights = learning.average(blocks, answers)
            results.append(dict(round=turn + 1, **learning.score(test, weights)))
        else:
            for i, result in enumerate(answers):
                results.append(
                    dict(trial=i + 1, **learning.score(test, result["weights"]))
                )
            weights = answers[min(range(count), key=lambda i: results[i]["loss"])][
                "weights"
            ]
    score = learning.score(test, weights)
    model = {
        "format": "cc-binary-1",
        "weights": weights,
        "center": center,
        "scale": scale,
        "validation": score,
    }
    link.store(folder / "model.json", q.dump(model))
    link.store(folder / "scores.json", q.dump(results))
    print(
        f"  Validation accuracy {score['accuracy']:.1%} on {len(test)} rows  |  model.json"
    )


def manifest(folder, plan):
    path = folder / "plan.json"
    data = q.dump(dict(version=1, **plan))
    if path.exists() and path.read_bytes() != data:
        raise ValueError("Plan or inputs changed. Start a fresh run.")
    if not path.exists():
        link.store(path, data)


def load_file(path):
    if (
        not path.is_file()
        or path.is_symlink()
        or not 0 < path.stat().st_size <= link.MAX_DATA
    ):
        raise ValueError("Choose regular, nonempty files up to 64 MiB each.")
    return path.read_bytes()


def files(a, pool, folder):
    framing = a.op == "frames"
    if framing:
        if not 1 <= a.chunk <= 16 or not 1 <= a.fps <= 60:
            raise ValueError("Choose 1 to 16 frames per chunk and 1 to 60 fps.")
        paths = sorted(p for p in a.folder.iterdir() if p.suffix.lower() == ".png")
    else:
        paths = a.files
    if not paths:
        raise ValueError("No inputs found.")
    chunk = a.chunk if framing else 1
    task = {"op": a.op, "device": getattr(a, "device", "cpu")}
    if framing:
        task["fps"] = a.fps
    hashes = []
    sizes = []
    dims = set()
    for p in paths:
        if a.op in ("check", "encode") and p.suffix.lower() not in (
            ".mp4",
            ".mov",
            ".m4v",
        ):
            raise ValueError("Use an MP4, MOV or M4V input.")
        data = load_file(p)
        if framing:
            count, size = engine.pngs(data)
            if count != 1:
                raise ValueError("Each PNG must hold one frame.")
            dims.add(size)
        hashes.append(q.digest(data))
        sizes.append(len(data))
        del data
    if len(dims) > 1:
        raise ValueError("Frame dimensions vary.")
    manifest(folder, {"task": task, "inputs": hashes, "chunk": chunk})

    def batch(start):
        parts = []
        for i in range(start, min(start + chunk, len(paths))):
            data = load_file(paths[i])
            if q.digest(data) != hashes[i]:
                raise ValueError("An input changed during the run.")
            parts.append(data)
        return b"".join(parts)

    items = []
    suffix = {"pack": ".gz", "check": "", "encode": ".mp4", "frames": ".mp4"}[a.op]
    for i in range(0, len(paths), chunk):
        size = sum(sizes[i : i + chunk])
        if size > link.MAX_DATA:
            raise ValueError("Use a smaller --chunk value.")
        items.append((f"part-{i + 1:06}", task, size, lambda i=i: batch(i), suffix))
    replies = pool.process(folder, items)
    if framing:
        expected = [h.encode("ascii") for r in replies for h in r["frames"]]
        engine.join(
            folder, [folder / (item[0] + suffix) for item in items], a.fps, expected
        )
        print(f"  Verified {len(expected)} RGB frames  |  picture.mp4")


def dispatch(a):
    op = a.op
    if op == "discover":
        import discovery

        print("Listening for nearby helpers for five seconds...")
        labels = discovery.discover()
        known = {discovery.tag(code): name for name, code in link.peers().items()}
        for label in labels:
            print(
                "  Helper",
                label,
                " | ",
                "matches saved label for " + known[label]
                if label in known
                else "pair privately with this helper",
            )
        if not labels:
            print("No announcements heard. Manual pairing still works.")
        return
    if op in ("split", "generate"):
        import model

        if op == "split":
            model.split(a.source, a.out, a.parts)
            return
        tokens = a.tokens
        if a.tokenizer:
            try:
                from tokenizers import Tokenizer
            except ImportError:
                raise ValueError(
                    "Install the optional tokenizers package or provide --tokens."
                ) from None
            try:
                tokenizer = Tokenizer.from_file(str(a.tokenizer))
                tokens = tokenizer.encode(input("Prompt > ")).ids
            except Exception as exc:
                raise ValueError("Could not use the local tokenizer.") from exc
        result = model.generate(
            model.Stage(a.first), a.via, link.peers() if a.via else {}, tokens, a.steps
        )
        print("Generated IDs", *result)
        if a.tokenizer:
            print(tokenizer.decode(result))
        return
    if op == "pair":
        code = getpass.getpass(
            "Paste the private worker invite here (hidden): "
        ).strip()
        link.request(code, {"op": "status"})
        link.register(a.alias, code)
        print("Paired", a.alias)
        return
    if op == "forget":
        link.register(a.alias)
        print("Removed", a.alias)
        return
    if op in ("pause", "resume"):
        path = link.HOME / "pause"
        if op == "pause":
            link.store(path, b"")
        else:
            path.unlink(missing_ok=True)
        print("New tasks", "paused" if path.exists() else "enabled")
        return
    if op == "predict":
        print("probability,label")
        for p in learning.infer(a.model, a.csv):
            print(f"{p:.7f},{int(p >= 0.5)}")
        return
    remote = getattr(a, "remote_only", False)
    gpu = getattr(a, "gpu", False) or (
        not remote and getattr(a, "device", "cpu") != "cpu"
    )
    stage = None
    if op == "worker" and a.stage:
        import model

        stage = model.Stage(a.stage)
        if stage.index == 0:
            raise ValueError("Keep the first stage on the controller.")
    worker = engine.Worker(
        stage=stage,
        overlap=getattr(a, "overlap", False),
        gpu=gpu,
        media_jobs=getattr(a, "media", True),
        reserve=getattr(a, "reserve", 1024),
        idle=getattr(a, "idle", False),
        threads=getattr(a, "threads", 2),
    )
    if op == "worker":
        if not 1024 <= a.port <= 65535:
            raise ValueError("Choose a port from 1024 through 65535.")
        host = link.LOCAL if a.loopback else link.select_adapter()
        import discovery

        with (
            link.Server((host, a.port), worker) as server,
            discovery.announce(server.code, a.announce),
        ):
            q.describe("worker", worker.status())
            print(
                "Private session invite | share only with your controller", flush=True
            )
            print(server.code, flush=True)
            print("Ctrl+C stops this worker and invalidates the invite.", flush=True)
            server.serve_forever()
        return
    if op == "status":
        if a.dashboard:
            import dashboard

            worker.overlap = True
            if dashboard.open_window(worker, run_jobs):
                return
            print("Graphical display unavailable. Starting the terminal monitor.")
            a.watch = True
        if not a.watch:
            q.Pool(worker, link.peers())
            return
        for states in q.watch(worker):
            print(time.strftime("\n  Cable Compute   %H:%M:%S"))
            for name, state in states.items():
                q.describe(name, state)
            time.sleep(5)
    entries = link.peers() if a.cluster or remote else {}
    if (a.cluster or remote) and not entries:
        raise ValueError("Pair a helper first, or omit cluster flags for local work.")
    return run_jobs(a, worker, entries)


def run_jobs(a, worker, entries):
    op = a.op
    pool = q.Pool(worker, entries, a.remote_only)
    if a.continue_run and not (a.continue_run / "plan.json").is_file():
        raise ValueError("Select a previous run directory with a plan.")
    folder = (
        a.continue_run
        or a.out
        or (
            Path("runs")
            / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3))
        )
    )
    if not a.continue_run:
        folder.mkdir(parents=True, exist_ok=False)
    print("  Run folder", folder, flush=True)
    start = time.monotonic()
    with q.exclusive(folder):
        if op in ("train", "demo"):
            train(a, pool, folder)
        else:
            files(a, pool, folder)
        used = Counter(r["node"] for r in pool.records if not r["cached"])
        summary = {
            "used": dict(used),
            "cached": pool.cache_count,
            "failures": pool.failures,
            "elapsed": round(time.monotonic() - start, 3),
            "jobs": pool.records,
        }
        link.store(folder / "summary.json", q.dump(summary))
        print(
            "  Fresh jobs",
            dict(used),
            " |  reused",
            pool.cache_count,
            " | ",
            summary["elapsed"],
            "s",
        )
        if entries and not any(n != "main" for n in used):
            print("  No fresh helper work. This run does not demonstrate a cluster.")
            if op == "demo":
                return 2


def main(argv=None):
    global learning, engine, link, q
    a = arguments(argv)
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[key] = str(getattr(a, "threads", 2))
    import engine
    import learning
    import link
    import queueing as q

    try:
        return dispatch(a) or 0
    except KeyboardInterrupt:
        print("\nStopped.")
        return 130
    except subprocess.CalledProcessError:
        print(
            "FFmpeg rejected a job. Check input, codec and dimensions.", file=sys.stderr
        )
        return 1
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        TypeError,
        EOFError,
        subprocess.TimeoutExpired,
    ) as exc:
        print("Cable Compute:", exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
