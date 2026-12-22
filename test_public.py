"""Portable release checks. No LAN discovery, physical GPUs or external weights."""

import hashlib
import ipaddress
import json
import secrets
import struct
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

import cable
import dashboard
import discovery
import engine
import learning
import link
import model
import queueing
from test_cable import worker


class PublicTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.enterContext(patch.object(link, "HOME", self.base / "state"))
        self.stats = {"total": 8192, "available": 4096, "load": 10, "battery": False}
        self.enterContext(
            patch.object(engine, "stats", side_effect=lambda: dict(self.stats))
        )

    def test_transient_drop_then_recovery(self):
        snap = engine.Worker().status()
        with (
            patch(
                "link.request",
                side_effect=[TimeoutError(), TimeoutError(), (snap, b"")],
            ),
            patch("queueing.time.sleep"),
        ):
            self.assertEqual(queueing.snapshot("invite", None), snap)
        with patch("link.request", side_effect=ConnectionError()):
            old = {}
            for state in ["rechecking", "rechecking", "offline"]:
                old = queueing.snapshot("invite", None, 1, old.get("misses", 0))
                self.assertEqual(old["state"], state)
                self.assertNotIn("available", old)
                self.assertFalse(engine.accepts(old, {"op": "pack"}))
                self.assertNotIn("%", "".join(dashboard.row("demo", old)))
        with patch("link.request", return_value=(snap, b"")):
            self.assertEqual(queueing.snapshot("invite", None, 1, 3)["state"], "ready")

    def test_stale_invite_requires_pairing(self):
        with worker() as server:
            host, port, pin, _ = link.decode(server.code)
            stale = link.invite(host, port, pin, secrets.token_bytes(16))
            self.assertEqual(queueing.snapshot(stale, None)["state"], "pairing")
            self.assertEqual(queueing.snapshot(server.code, None)["state"], "ready")

    def test_distinguish_identity_from_offline(self):
        with patch("link.request", side_effect=link.PairingError()) as req:
            self.assertEqual(queueing.snapshot("invite", None)["state"], "pairing")
            self.assertEqual(req.call_count, 1)
        with patch(
            "link.request",
            return_value=(dict(engine.Worker().status(), running=["unexpected"]), b""),
        ):
            self.assertEqual(queueing.snapshot("invite", None)["state"], "invalid")

    def test_platforms(self):
        for name in ("Windows", "Darwin", "Linux"):
            with patch("engine.platform.system", return_value=name), worker() as server:
                state = queueing.snapshot(server.code, None)
                self.assertEqual(state["system"], name)
                self.assertIn(
                    "macOS" if name == "Darwin" else name,
                    dashboard.row("demo", state)[0],
                )

    def test_busy_worker_answers_while_training(self):
        for overlap in (False, True):
            started = threading.Event()
            finish = threading.Event()

            def fit(*args, started=started, finish=finish):
                started.set()
                if not finish.wait(10):
                    raise RuntimeError("timeout")
                return learning.init(1, 0)

            with (
                worker(overlap=overlap) as server,
                patch("learning.fit", side_effect=fit),
                ThreadPoolExecutor(1) as pool,
            ):
                task = {"op": "train", "device": "cpu"}
                work = pool.submit(link.request, server.code, task, b"sample")
                try:
                    self.assertTrue(started.wait(5))
                    state = queueing.snapshot(server.code, None)
                    self.assertEqual(
                        (state["state"], state["running"]), ("busy", ["train"])
                    )
                    with self.assertRaises(link.WorkerBusy):
                        link.request(server.code, task, b"more")
                    pack = {"op": "pack", "device": "cpu"}
                    self.assertEqual(engine.accepts(state, pack), overlap)
                    if overlap:
                        reply, blob = link.request(server.code, pack, b"sample")
                        engine.verify(pack, b"sample", reply, blob)
                        self.assertTrue(not work.done())
                        self.stats["battery"] = True
                        with self.assertRaises(ValueError):
                            link.request(server.code, pack, b"sample")
                        self.stats["battery"] = False
                    else:
                        with self.assertRaises(link.WorkerBusy):
                            link.request(server.code, pack, b"sample")
                finally:
                    finish.set()
                work.result(timeout=5)
                self.assertEqual(queueing.snapshot(server.code, None)["state"], "ready")

    def test_budget_and_cleanup(self):
        w = engine.Worker(overlap=True, reserve=1024)
        state = dict(
            w.status(),
            state="busy",
            running=["train"],
            gpu="cuda",
            gpu_in_use=True,
            available=1600,
            committed=300,
        )
        self.assertFalse(engine.accepts(state, {"op": "encode", "device": "auto"}))
        self.assertFalse(engine.fits(state, "check", 24))
        with self.assertRaises(KeyError):
            w.run({"op": "train", "device": "cpu"}, b"bad")
        self.assertEqual(w.status()["running"], [])
        for _ in range(20):
            w.run({"op": "pack", "device": "cpu"}, b"item")
        self.assertEqual(w.status()["committed"], 0)

    def test_beacons_are_scoped_and_never_pair(self):
        adapter = ipaddress.ip_interface(
            (int.from_bytes(bytes([10, 22, 1, 2]), "big"), 24)
        )
        local = str(adapter.ip + 1)
        with worker() as helper:
            packet = discovery.PREFIX + discovery.tag(helper.code).encode()
            self.assertNotIn(helper.code.encode(), packet)
            self.assertEqual(
                discovery.parse(packet, local, [adapter]), discovery.tag(helper.code)
            )
            self.assertIsNone(discovery.parse(packet, str(adapter.ip + 256), [adapter]))
            self.assertIsNone(discovery.parse(packet + b"!", local, [adapter]))
            self.assertIsNone(discovery.parse(b"other", local, [adapter]))
            self.assertEqual(link.peers(), {})

    def test_discovery_round_trip_without_lan(self):
        adapter = ipaddress.ip_interface(
            (int.from_bytes(bytes([10, 22, 1, 2]), "big"), 24)
        )
        code = link.invite(
            str(adapter.ip), 49761, secrets.token_bytes(32), secrets.token_bytes(16)
        )
        with (
            patch("discovery.networks", return_value=[adapter]),
            patch("discovery.socket.socket") as sock,
        ):
            channel = sock.return_value.__enter__.return_value
            sent = threading.Event()
            channel.sendto.side_effect = lambda *args: sent.set()
            with discovery.announce(code, True):
                self.assertTrue(sent.wait(3))
            packet, dest = channel.sendto.call_args.args
            self.assertEqual(
                dest, (str(adapter.network.broadcast_address), discovery.PORT)
            )
            self.assertEqual(packet, discovery.PREFIX + discovery.tag(code).encode())
            event = (packet, (str(adapter.ip), 12345))
            channel.recvfrom.side_effect = [event, event, TimeoutError()]
            self.assertEqual(discovery.discover(), [discovery.tag(code)])
            self.assertFalse(link.peers())

    def test_dashboard_runs_use_selected_helpers(self):
        self.assertEqual(cable.main(["status"]), 0)
        main = engine.Worker(overlap=True)
        data = self.base / "file.txt"
        data.write_text("sample")
        pack = dashboard.job("pack", [data], self.base, False, "Training")
        demo = dashboard.job("demo", [], self.base, True, "Encoding")
        self.assertNotEqual(demo.out, pack.out)
        self.assertEqual(demo.device, "cpu")
        self.assertEqual(
            dashboard.job("encode", [data], self.base, False, "Encoding").device, "auto"
        )
        with (
            worker(overlap=True) as server,
            patch(
                "link.peers",
                side_effect=AssertionError("Do not reload peers after consent"),
            ),
        ):
            cable.run_jobs(pack, main, {})
            cable.run_jobs(demo, main, {"blue": server.code})
        pack_summary = json.loads((pack.out / "summary.json").read_bytes())
        demo_summary = json.loads((demo.out / "summary.json").read_bytes())
        self.assertEqual(pack_summary["used"], {"main": 1})
        self.assertGreater(demo_summary["used"]["blue"], 0)
        self.assertTrue((demo.out / "model.json").is_file())

    def test_next_round_accepts_recovered_worker(self):
        main = engine.Worker()
        item = {"op": "pack", "device": "cpu"}
        with worker() as server:
            pool = queueing.Pool(main, {"blue": server.code})
            with patch("link.request", side_effect=TimeoutError()):
                pool.process(self.base, [("first", item, 4, lambda: b"test", ".gz")])
            self.assertEqual(pool.records[-1]["node"], "main")
            pool.process(self.base, [("second", item, 4, lambda: b"test", ".gz")])
            self.assertEqual(pool.records[-1]["node"], "blue")

    def stages(self, parts):
        folder = self.base / str(parts)
        model.split(None, folder, parts)
        return [model.Stage(folder / f"part-{i:02d}") for i in range(parts)]

    def test_distributed_generation(self):
        (single,) = self.stages(1)
        first, middle, last = self.stages(3)
        tokens = [0, 2, 1, 3]
        baseline = model.generate(single, [], {}, tokens, 5)
        with worker(stage=middle) as a, worker(stage=last) as b:
            peers = {"first": a.code, "last": b.code}
            with patch.object(link, "request", wraps=link.request) as send:
                result = model.generate(first, list(peers), peers, tokens, 5)
                self.assertEqual(baseline, result)
                self.assertEqual(
                    sum(c.args[1]["op"] == "infer" for c in send.call_args_list), 10
                )
            with self.assertRaises(ValueError):
                model.generate(first, ["last", "first"], peers, tokens, 1)
            with self.assertRaises(ValueError):
                model.generate(first, ["last", "last"], peers, tokens, 1)
            with self.assertRaises(ValueError):
                link.request(a.code, middle.task(), b"bad")
        with self.assertRaises(ValueError):
            first.forward(first.task(), struct.pack("<I", 999999))

    def test_split_command_and_local_generation(self):
        path = self.base / "cli"
        self.assertEqual(
            cable.main(["split", str(path), "--example", "--parts", "1"]), 0
        )
        with patch(
            "link.peers", side_effect=AssertionError("unexpected network access")
        ):
            self.assertEqual(
                cable.main(
                    [
                        "generate",
                        str(path / "part-00"),
                        "--tokens",
                        "1",
                        "2",
                        "3",
                        "--steps",
                        "2",
                    ]
                ),
                0,
            )
        self.assertEqual(
            cable.arguments(["worker", "--stage", str(path / "part-01")]).stage,
            path / "part-01",
        )

    def test_causal_attention(self):
        first, last = self.stages(2)
        a = first.w[model.EMBED][[1, 2, 3, 4]]
        b = a.copy()
        b[-1] *= -1
        np.testing.assert_allclose(
            first.logits_or_hidden(a)[:-1], first.logits_or_hidden(b)[:-1]
        )
        with self.assertRaises(ValueError):
            last.forward(
                last.task(), np.full(first.width, np.nan, dtype="<f4").tobytes()
            )

    def test_local_checkpoint_conversion(self):
        (example,) = self.stages(1)
        source = self.base / "source"
        source.mkdir()
        (source / "config.json").write_text(json.dumps(example.cfg))
        entries = {}
        raw = bytearray()
        for name, tensor in example.w.items():
            start = len(raw)
            raw.extend(tensor.astype("<f2").tobytes())
            entries[name] = {
                "dtype": "F16",
                "shape": list(tensor.shape),
                "data_offsets": [start, len(raw)],
            }
        header = json.dumps(entries).encode()
        header += b" " * (-len(header) % 8)
        (source / "weights.safetensors").write_bytes(
            struct.pack("<Q", len(header)) + header + raw
        )
        dest = self.base / "converted"
        model.split(source, dest, 2)
        early = model.Stage(dest / "part-00")
        np.testing.assert_array_equal(
            early.w[model.EMBED], example.w[model.EMBED].astype("<f2")
        )
        file = dest / "part-01" / "weights.bin"
        before = file.read_bytes()
        file.write_bytes(bytes(len(before)))
        self.assertNotEqual(
            hashlib.sha256(before).digest(), hashlib.sha256(file.read_bytes()).digest()
        )
        with self.assertRaises(ValueError):
            model.Stage(dest / "part-01")
        with self.assertRaises(ValueError):
            model.dimensions(dict(example.cfg, rope_scaling={"factor": 2}))


if __name__ == "__main__":
    unittest.main()
