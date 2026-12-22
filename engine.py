"""Fixed worker operations and resource checks. No commands or paths on the wire."""

import gzip
import hashlib
import platform
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import zlib
from pathlib import Path

import psutil

import learning
import link

MEDIA = {"check", "encode", "frames"}
OPS = {"pack", "train", "infer"} | MEDIA


def gpu_info():
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except (ImportError, AttributeError, RuntimeError, OSError):
        pass
    return None


def stats():
    vm = psutil.virtual_memory()
    battery = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
    return {
        "available": vm.available // link.MIB,
        "total": vm.total // link.MIB,
        "load": round(psutil.cpu_percent(interval=0.1)),
        "battery": battery is not None and battery.power_plugged is False,
    }


def encoder(gpu):
    return {"mps": "h264_videotoolbox", "cuda": "h264_nvenc"}.get(gpu, "libx264")


def ffmpeg(args, cwd, blob=None, output=False):
    exe = shutil.which("ffmpeg")
    if not exe:
        raise ValueError("Install FFmpeg on this machine for media jobs.")
    cmd = [
        exe,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-xerror",
        "-n",
        "-filter_threads",
        "1",
        "-threads",
        "2",
        *args,
    ]
    result = subprocess.run(
        cmd,
        input=blob,
        cwd=cwd,
        check=True,
        timeout=150,
        stdout=subprocess.PIPE if output else subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return result.stdout


def mp4_input():
    return [
        "-protocol_whitelist",
        "file",
        "-f",
        "mov",
        "-enable_drefs",
        "0",
        "-i",
        "source.mp4",
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",
    ]


def media(op, data, backend="cpu"):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path / "source.mp4").write_bytes(data)
        if op == "check":
            ffmpeg(mp4_input() + ["-f", "null", "-"], tmp)
            return b""
        codec = encoder(backend)
        quality = (
            ["-preset", "veryfast", "-crf", "18"]
            if codec == "libx264"
            else ["-b:v", "5M"]
        )
        ffmpeg(
            mp4_input()
            + [
                "-map_metadata",
                "-1",
                "-map_chapters",
                "-1",
                "-c:v",
                codec,
                "-pix_fmt",
                "yuv420p",
                "-threads",
                "2",
                *quality,
                "-c:a",
                "aac",
                "-fs",
                str(link.MAX_REPLY + 1),
                "copy.mp4",
            ],
            tmp,
        )
        output = path / "copy.mp4"
        if not 0 < output.stat().st_size < link.MAX_REPLY:
            raise ValueError("Encoded output exceeds the transfer budget.")
        return output.read_bytes()


def pngs(data):
    sizes = set()
    pos = count = 0
    while pos < len(data):
        if (
            data[pos : pos + 8] != b"\x89PNG\r\n\x1a\n"
            or data[pos + 12 : pos + 16] != b"IHDR"
        ):
            raise ValueError("Use opaque RGB PNG frames.")
        w, h, bits, mode = struct.unpack(">IIBB", data[pos + 16 : pos + 26])
        if not 0 < w <= 4096 or not 0 < h <= 4096 or bits != 8 or mode != 2:
            raise ValueError("Use 8-bit RGB PNGs up to 4096 pixels per side.")
        sizes.add((w, h))
        count += 1
        pos += 8
        while True:
            size = int.from_bytes(data[pos : pos + 4], "big")
            tag = data[pos + 4 : pos + 8]
            pos += 12 + size
            if pos > len(data) or tag in (b"acTL", b"tRNS"):
                raise ValueError("Invalid, transparent or animated frame.")
            if tag == b"IEND":
                break
    if len(sizes) != 1:
        raise ValueError("All frames must have the same dimensions.")
    return count, sizes.pop()


def frames_input(fps):
    return [
        "-protocol_whitelist",
        "pipe",
        "-f",
        "image2pipe",
        "-framerate",
        str(fps),
        "-c:v",
        "png",
        "-i",
        "pipe:0",
    ]


def encode_frames(data, fps):
    if type(fps) is not int or not 1 <= fps <= 60 or pngs(data)[0] > 16:
        raise ValueError("Invalid frame range.")
    with tempfile.TemporaryDirectory() as tmp:
        ffmpeg(
            frames_input(fps)
            + [
                "-an",
                "-c:v",
                "libx264rgb",
                "-crf",
                "0",
                "-preset",
                "veryfast",
                "-threads",
                "2",
                "-fs",
                str(link.MAX_REPLY + 1),
                "part.mp4",
            ],
            tmp,
            data,
        )
        f = Path(tmp) / "part.mp4"
        if not 0 < f.stat().st_size < link.MAX_REPLY:
            raise ValueError("Use smaller frame batches.")
        return f.read_bytes()


def rgb_hashes(folder, fps, source=None):
    inp = frames_input(fps) if source is not None else mp4_input()
    raw = ffmpeg(
        inp
        + [
            "-an",
            "-pix_fmt",
            "rgb24",
            "-threads",
            "1",
            "-fps_mode",
            "passthrough",
            "-f",
            "framehash",
            "-hash",
            "sha256",
            "-",
        ],
        folder,
        source,
        True,
    )
    return [
        line.split(b",")[-1].strip()
        for line in raw.splitlines()
        if not line.startswith(b"#")
    ]


def join(folder, parts, fps, expected):
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp)
        listing = path / "list.txt"
        with listing.open("w", encoding="ascii") as stream:
            for i, part in enumerate(parts):
                name = f"{i:06d}.mp4"
                shutil.copyfile(part, path / name)
                print("file", name, file=stream)
        ffmpeg(
            [
                "-protocol_whitelist",
                "file",
                "-f",
                "concat",
                "-safe",
                "1",
                "-i",
                "list.txt",
                "-map",
                "0:v:0",
                "-c",
                "copy",
                "source.mp4",
            ],
            tmp,
        )
        if rgb_hashes(tmp, fps) != expected:
            raise ValueError("Joined picture failed RGB sequence verification.")
        (path / "source.mp4").replace(folder / "picture.mp4")


class Worker:
    def __init__(
        self,
        *,
        gpu=False,
        media_jobs=False,
        reserve=1024,
        idle=False,
        threads=2,
        overlap=False,
        stage=None,
    ):
        self.gpu = gpu_info() if gpu else None
        self.media = bool(media_jobs and shutil.which("ffmpeg"))
        self.reserve = reserve
        self.idle = idle
        self.threads = threads
        self.overlap = overlap
        self.stage = stage
        self._lock = threading.Lock()
        # Only active work consumes capacity. Results belong to the controller.
        self._running = {}

    def _activity(self, s):
        # Caller holds the lock. Never hold it during sampling, I/O or computation.
        if s["state"] in ("ready", "busy"):
            s["state"] = "busy" if self._running else "ready"
        s.update(
            overlap=self.overlap,
            running=sorted(self._running),
            gpu_in_use=any(accel for _, accel in self._running.values()),
            committed=sum(mib for mib, _ in self._running.values()),
        )
        return s

    def status(self):
        s = stats()
        vram = None
        if self.gpu == "cuda":
            import torch

            vram = torch.cuda.mem_get_info()[0] // link.MIB
        reason = (
            "paused"
            if (link.HOME / "pause").exists()
            else "battery"
            if s["battery"]
            else "memory"
            if s["available"] < self.reserve + 128
            else "active"
            if self.idle and s["load"] > 35
            else "ready"
        )
        s.update(
            state=reason,
            system=platform.system(),
            cores=psutil.cpu_count() or 1,
            threads=self.threads,
            media=self.media,
            gpu=self.gpu,
            vram=vram,
            reserve=self.reserve,
        )

        if self.stage is not None:
            s.update(part=self.stage.index, model=self.stage.model)
        with self._lock:
            return self._activity(s)

    def run(self, task, data):
        op = task["op"]
        mode = task["device"]
        if (
            op not in OPS
            or mode not in ("gpu", "auto", "cpu")
            or not 0 < len(data) <= link.MAX_DATA
        ):
            raise ValueError("Unknown task, device or file size.")
        if op == "infer" and (self.stage is None or not self.stage.index):
            raise ValueError("No inference stage loaded.")
        if op in MEDIA and not self.media:
            raise ValueError("Media jobs are disabled or FFmpeg is missing.")
        if op not in ("encode", "train") and mode != "cpu":
            raise ValueError("This operation uses CPU.")
        device = self.gpu if mode != "cpu" and self.gpu else "cpu"
        if mode == "gpu" and device == "cpu":
            raise ValueError("GPU requested but unavailable.")
        s = self.status()
        with self._lock:
            self._activity(s)
            if s["state"] not in ("ready", "busy"):
                raise RuntimeError("Worker paused, on battery or low on resources.")
            if not accepts(s, task):
                raise link.WorkerBusy("Worker at capacity.")
            if not fits(s, op, len(data)):
                raise RuntimeError("Insufficient available RAM.")
            self._running[op] = (cost(s, op, len(data)), device != "cpu")
        try:
            return self._execute(task, data, device)
        finally:
            with self._lock:
                del self._running[op]

    def _execute(self, task, data, device):
        op, mode = task["op"], task["device"]
        start = time.perf_counter()
        weights = None
        if op == "train":
            weights = learning.fit(task, data, device)
            result = b""
        elif op == "infer":
            result = self.stage.forward(task, data)
        elif op == "pack":
            result = gzip.compress(data, compresslevel=6, mtime=0)
        elif op == "frames":
            result = encode_frames(data, task["fps"])
        else:
            try:
                result = media(op, data, device)
            except subprocess.CalledProcessError:
                if mode != "auto" or device == "cpu":
                    raise
                device = "cpu"
                result = media(op, data, device)
        return {
            "op": op,
            "device": device,
            "weights": weights,
            "input": hashlib.sha256(data).hexdigest(),
            "seconds": round(time.perf_counter() - start, 4),
        }, result


def accepts(s, task):
    """Old single-job workers have no overlap metadata and stay exclusive."""
    if s["state"] == "ready":
        return True
    if (
        s["state"] != "busy"
        or not s.get("overlap")
        or task["op"] == "infer"
        or "infer" in s.get("running", [])
    ):
        return False
    running = s.get("running", [])
    if len(running) != 1 or (running[0] == "train") == (task["op"] == "train"):
        return False
    return not (s.get("gpu_in_use") and task["device"] != "cpu" and s["gpu"])


def cost(s, op, n):
    extra = 512 if op in MEDIA or op == "infer" or s["gpu"] else 128
    return extra + (4 * n + link.MIB - 1) // link.MIB


def fits(s, op, n):
    return s["available"] >= s["reserve"] + s.get("committed", 0) + cost(s, op, n)


def verify(task, data, reply, blob):
    op = task["op"]
    if (
        reply.get("op") != op
        or reply.get("input") != hashlib.sha256(data).hexdigest()
        or reply.get("device") not in ("cpu", "cuda", "mps")
        or (task["device"] == "gpu" and reply["device"] == "cpu")
        or (task["device"] == "cpu" and reply["device"] != "cpu")
    ):
        raise ValueError("Wrong job or device.")
    if op in ("train", "check") and blob:
        raise ValueError("Unexpected file.")
    if op == "train":
        learning.validate(reply["weights"], task["cols"])
    elif op == "pack":
        unpack = zlib.decompressobj(31)
        if (
            unpack.decompress(blob, len(data) + 1) != data
            or not unpack.eof
            or unpack.unused_data
        ):
            raise ValueError("Compressed data failed round-trip.")
    elif op == "encode":
        media("check", blob)
    elif op == "frames":
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "source.mp4").write_bytes(blob)
            expected = rgb_hashes(tmp, task["fps"], data)
            if (
                len(expected) != pngs(data)[0]
                or rgb_hashes(tmp, task["fps"]) != expected
            ):
                raise ValueError("Frame range failed RGB comparison.")
            reply["frames"] = [x.decode() for x in expected]
