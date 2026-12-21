"""No LAN or paired workers required. All network listeners use loopback."""

import gzip
import io
import json
import secrets
import shutil
import struct
import tempfile
import threading
import unittest
import zlib
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

import cable
import engine
import learning
import link
import queueing


@contextmanager
def worker(**options):
    with link.Server((link.LOCAL, 0), engine.Worker(**options)) as server:
        thread = threading.Thread(
            target=server.serve_forever, args=(0.03,), daemon=True
        )
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


def png(value):
    def chunk(kind, data):
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data))
        )

    header = struct.pack(">IIBBBBB", 64, 48, 8, 2, 0, 0, 0)
    pixels = (b"\0" + bytes([value, 50, 100]) * 64) * 48
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(pixels))
        + chunk(b"IEND", b"")
    )


class TestCable(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.enterContext(patch.object(link, "HOME", self.base / "state"))
        self.enterContext(
            patch.object(
                engine,
                "stats",
                return_value={
                    "total": 8192,
                    "available": 4096,
                    "load": 10,
                    "battery": False,
                },
            )
        )

    def call(self, *args, expected=0):
        log = io.StringIO()
        with redirect_stdout(log), redirect_stderr(log):
            code = cable.main([str(a) for a in args])
        self.assertEqual(code, expected, log.getvalue())
        return log.getvalue()

    def test_pair_and_forget(self):
        with worker() as s, patch("getpass.getpass", return_value=s.code):
            self.assertNotIn(s.code, self.call("pair", "blue"))
            self.assertIn("blue", self.call("status"))
            with self.assertRaises(ValueError):
                link.register("duplicate", s.code)
            self.call("forget", "blue")
            self.assertFalse(link.peers())

    def test_identity_token_and_closed_operations(self):
        with worker() as s:
            host, port, pin, token = link.decode(s.code)
            for wrong in [
                link.invite(host, port, secrets.token_bytes(32), token),
                link.invite(host, port, pin, secrets.token_bytes(16)),
            ]:
                with self.assertRaises((ValueError, OSError)):
                    link.request(wrong, {"op": "status"})
            for op in ("unknown", "check"):
                with self.assertRaises(ValueError):
                    link.request(s.code, {"op": op, "device": "cpu"}, b"invalid")
            self.assertEqual(
                link.request(s.code, {"op": "status"})[0]["state"], "ready"
            )

    def test_limits_and_pause(self):
        local = engine.Worker(reserve=4000)
        self.assertFalse(engine.fits(local.status(), "pack", 1))
        self.call("pause")
        self.assertEqual(local.status()["state"], "paused")
        self.call("resume")
        with patch.object(
            engine,
            "stats",
            return_value={
                "total": 4096,
                "available": 3000,
                "load": 10,
                "battery": True,
            },
        ):
            self.assertEqual(local.status()["state"], "battery")

    def test_remote_pack_and_integrity(self):
        file = self.base / "input"
        file.write_bytes(secrets.token_bytes(300000))
        dest = self.base / "results"
        with worker() as s:
            link.register("blue", s.code)
            self.call("pack", file, "--remote-only", "--out", dest)
            output = dest / "part-000001.gz"
            self.assertEqual(gzip.decompress(output.read_bytes()), file.read_bytes())
            output.write_bytes(b"corrupt")
            self.call("pack", file, "--remote-only", "--continue-run", dest, expected=1)

    def test_rejection_reassigns_once(self):
        with worker() as s:
            link.register("blue", s.code)
            dest = self.base / "fallback"
            with patch.object(s.worker, "run", return_value=({"op": "wrong"}, b"")):
                self.call(
                    "demo", "--cluster", "--trials", "1", "--out", dest, expected=2
                )
            report = json.loads((dest / "summary.json").read_bytes())
            self.assertEqual(report["used"], {"main": 1})
            self.assertEqual(report["failures"], ["blue"])

    def test_missing_worker_strict(self):
        with worker() as s:
            link.register("blue", s.code)
        self.call("demo", "--remote-only", "--out", self.base / "strict", expected=1)

    def test_three_lanes_and_resume(self):
        dest = self.base / "three"
        with worker() as blue, worker() as green:
            link.register("blue", blue.code)
            link.register("green", green.code)
            self.call("demo", "--cluster", "--shards", "auto", "--out", dest)
            report = json.loads((dest / "summary.json").read_bytes())
            self.assertEqual(report["used"], {"blue": 8, "green": 8, "main": 8})
            model = (dest / "model.json").read_bytes()
            self.assertGreater(json.loads(model)["validation"]["accuracy"], 0.85)
            self.call("demo", "--shards", 3, "--continue-run", dest)
            self.assertEqual((dest / "model.json").read_bytes(), model)
            self.assertEqual(
                json.loads((dest / "summary.json").read_bytes())["cached"], 24
            )
            self.call("demo", "--shards", 2, "--continue-run", dest, expected=1)

    def test_local_csv_and_prediction(self):
        train = self.base / "train.csv"
        prediction = self.base / "predict.csv"
        data = learning.demo()[:500]
        np.savetxt(train, data, delimiter=",")
        np.savetxt(prediction, data[:3, :-1], delimiter=",")
        with patch.object(
            link, "peers", side_effect=AssertionError("unexpected network use")
        ):
            self.call("train", train, "--out", self.base / "model")
            result = self.call(
                "predict", self.base / "model" / "model.json", prediction
            )
            self.assertEqual(len(result.splitlines()), 4)
        train.write_text("1,nan,1\n")
        self.call("train", train, "--out", self.base / "invalid", expected=1)

    def test_bad_weights(self):
        params = learning.init(2, 0)
        params[0][0][0] = float("inf")
        with self.assertRaises(ValueError):
            learning.validate(params, 2)
        with self.assertRaises(ValueError):
            learning.validate(learning.init(1, 0), 2)

    def test_gpu_requirement(self):
        pool = queueing.Pool(engine.Worker(), {})
        self.assertFalse(pool.eligible({"op": "train", "device": "gpu"}, 1024))

    @unittest.skipUnless(shutil.which("ffmpeg"), "optional FFmpeg")
    def test_frame_join_and_media(self):
        src = self.base / "png"
        src.mkdir()
        for i in range(7):
            (src / f"{i:04}.png").write_bytes(png(20 * i))
        with worker(media_jobs=True) as s:
            link.register("blue", s.code)
            dest = self.base / "video"
            self.call(
                "frames", src, "--fps", 24, "--chunk", 3, "--cluster", "--out", dest
            )
            summary = json.loads((dest / "summary.json").read_bytes())
            self.assertIn("blue", summary["used"])
            self.assertFalse(summary["failures"])
            self.call(
                "encode",
                dest / "picture.mp4",
                "--remote-only",
                "--out",
                self.base / "copies",
            )
            self.call(
                "check",
                self.base / "copies" / "part-000001.mp4",
                "--remote-only",
                "--out",
                self.base / "checks",
            )


if __name__ == "__main__":
    unittest.main()
