"""Partition a local, unquantized Llama decoder and evaluate ordered CPU stages."""

import hashlib
import json
import math
import secrets
import shutil
import struct

import numpy as np

import link

FORMAT = "cc-llama-1"
LIMIT = 256
EMBED = "model.embed_tokens.weight"
HEAD = "lm_head.weight"
NORM = "model.norm.weight"


def read_json(path):
    if path.is_symlink() or path.stat().st_size > 1024 * 1024:
        raise ValueError("Invalid model metadata.")
    output = json.loads(path.read_bytes())
    if not isinstance(output, dict):
        raise TypeError("Expected an object.")
    return output


def dimensions(cfg):
    def integer(name, bound):
        n = cfg[name]
        if type(n) is not int or not 1 <= n <= bound:
            raise ValueError("Unsupported model dimension.")
        return n

    width, heads = integer("hidden_size", 8192), integer("num_attention_heads", 128)
    kv = (
        integer("num_key_value_heads", heads)
        if cfg.get("num_key_value_heads") is not None
        else heads
    )
    depth = integer("num_hidden_layers", 128)
    vocab, inner = integer("vocab_size", 262144), integer("intermediate_size", 65536)
    context = min(LIMIT, integer("max_position_embeddings", 2**24))
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    rope = cfg.get("rope_parameters") or {}
    if not isinstance(rope, dict):
        raise TypeError("Invalid rotary embedding parameters.")
    theta = float(rope.get("rope_theta", cfg.get("rope_theta", 10000)))
    if (
        cfg.get("model_type") != "llama"
        or cfg.get("hidden_act", "silu") != "silu"
        or cfg.get("rope_scaling")
        or rope.get("rope_type", "default") != "default"
        or cfg.get("attention_bias")
        or cfg.get("mlp_bias")
        or cfg.get("sliding_window")
        or cfg.get("quantization_config")
        or cfg.get("partial_rotary_factor", 1) != 1
        or cfg.get("head_dim") not in (None, width // heads)
        or width % (2 * heads)
        or heads % kv
        or not 0 < eps <= 1
        or not 1 < theta <= 1e9
    ):
        raise ValueError(
            "Expected a plain Llama decoder with full, unscaled RoPE and no biases."
        )
    return {
        "hidden_size": width,
        "num_attention_heads": heads,
        "num_key_value_heads": kv,
        "num_hidden_layers": depth,
        "vocab_size": vocab,
        "intermediate_size": inner,
        "max_position_embeddings": context,
        "rms_norm_eps": eps,
        "rope_theta": theta,
        "model_type": "llama",
        "tie_word_embeddings": bool(cfg.get("tie_word_embeddings", False)),
    }


def shapes(c, i, count):
    h, v, f, n = (
        c[k]
        for k in ("hidden_size", "vocab_size", "intermediate_size", "num_hidden_layers")
    )
    if (
        type(i) is not int
        or type(count) is not int
        or not 1 <= count <= min(17, n)
        or not 0 <= i < count
    ):
        raise ValueError("Invalid stage index or count.")
    kv = h // c["num_attention_heads"] * c["num_key_value_heads"]
    if i == 0:
        yield EMBED, (v, h)
    for layer in range(i * n // count, (i + 1) * n // count):
        prefix = f"model.layers.{layer}."
        for suffix, dims in [
            ("input_layernorm", (h,)),
            ("self_attn.q_proj", (h, h)),
            ("self_attn.k_proj", (kv, h)),
            ("self_attn.v_proj", (kv, h)),
            ("self_attn.o_proj", (h, h)),
            ("post_attention_layernorm", (h,)),
            ("mlp.gate_proj", (f, h)),
            ("mlp.up_proj", (f, h)),
            ("mlp.down_proj", (h, f)),
        ]:
            yield prefix + suffix + ".weight", dims
    if i == count - 1:
        yield NORM, (h,)
        yield HEAD, (v, h)


def tensors(folder):
    """Index a restricted dense subset of SafeTensors. No executable loaders."""
    entries = {}
    for path in sorted(folder.glob("*.safetensors")):
        if path.is_symlink() or not path.is_file():
            raise ValueError("Use regular local checkpoint files.")
        with path.open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
            if not 2 <= length <= 16 * 1024**2:
                raise ValueError("Invalid tensor header.")
            meta = json.loads(f.read(length))
            if not isinstance(meta, dict):
                raise TypeError("Invalid tensor index.")
            for key, r in meta.items():
                if key == "__metadata__":
                    continue
                if not isinstance(r, dict) or key in entries:
                    raise ValueError("Invalid or duplicate tensor.")
                entries[key] = (path, 8 + length, r)
    if not entries:
        raise ValueError("No .safetensors weights found.")

    def chunks(key, shape):
        if key not in entries:
            raise ValueError("Missing tensor " + key)
        path, base, r = entries[key]
        dtype = {"F16": "<f2", "F32": "<f4", "BF16": "<u2"}.get(r["dtype"])
        if not dtype or list(shape) != r["shape"]:
            raise ValueError("Unsupported dtype or shape for " + key)
        a, b = r["data_offsets"]
        if (
            type(a) is not int
            or type(b) is not int
            or not 0 <= a < b <= path.stat().st_size - base
            or b - a != math.prod(shape) * np.dtype(dtype).itemsize
        ):
            raise ValueError("Invalid tensor size.")
        with path.open("rb") as f:
            f.seek(base + a)
            while a < b:
                raw = f.read(min(b - a, 4 * 1024**2))
                if not raw:
                    raise ValueError("Incomplete tensor.")
                a += len(raw)
                values = np.frombuffer(raw, dtype=dtype)
                if dtype == "<u2":
                    values = (values.astype("<u4") << 16).view("<f4")
                yield values.astype("<f4", copy=False)

    return chunks


def split(source, out, parts):
    if source is None:
        cfg = dimensions(
            {
                "model_type": "llama",
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "vocab_size": 64,
                "max_position_embeddings": 128,
            }
        )

        def chunks(key, shape):
            # Stable synthetic weights make different splits directly comparable.
            seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little")
            rng = np.random.default_rng(seed)
            yield (
                np.ones(shape) if len(shape) == 1 else rng.normal(0, 0.1, shape)
            ).astype("<f4")
    else:
        cfg = dimensions(read_json(source / "config.json"))
        chunks = tensors(source)
    if not 1 <= parts <= min(17, cfg["num_hidden_layers"]):
        raise ValueError("Use one to seventeen parts, at most one per decoder layer.")
    size = sum(
        math.prod(shape) * 4 for i in range(parts) for _, shape in shapes(cfg, i, parts)
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(out.parent).free < size + 64 * link.MIB:
        raise ValueError("Insufficient disk for exported float32 stages.")
    out.mkdir(exist_ok=False)
    token = secrets.token_hex(16)
    for i in range(parts):
        stage = out / f"part-{i:02d}"
        stage.mkdir()
        digest = hashlib.sha256()
        with (stage / "weights.bin").open("xb") as stream:
            for name, shape in shapes(cfg, i, parts):
                key = EMBED if name == HEAD and cfg["tie_word_embeddings"] else name
                for x in chunks(key, shape):
                    if not np.isfinite(x).all():
                        raise ValueError("Non-finite weight.")
                    raw = x.tobytes()
                    stream.write(raw)
                    digest.update(raw)
        spec = {
            "format": FORMAT,
            "model": token,
            "config": cfg,
            "part": i,
            "parts": parts,
            "sha256": digest.hexdigest(),
        }
        link.store(stage / "stage.json", json.dumps(spec).encode())
        print(stage.name, (stage / "weights.bin").stat().st_size, "bytes")
    if parts > 1:
        print("Keep part-00 here. Put each additional part on its intended worker.")


class Stage:
    def __init__(self, folder):
        meta = read_json(folder / "stage.json")
        self.cfg = dimensions(meta["config"])
        self.index, self.count, self.model = meta["part"], meta["parts"], meta["model"]
        if (
            meta["format"] != FORMAT
            or not isinstance(self.model, str)
            or len(self.model) != 32
        ):
            raise ValueError("Unrecognized model stage.")
        layout = list(shapes(self.cfg, self.index, self.count))
        path = folder / "weights.bin"
        size = sum(math.prod(shape) * 4 for _, shape in layout)
        if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
            raise ValueError("Stage size mismatch.")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != meta["sha256"]:
                raise ValueError("Stage checksum mismatch.")
        raw = np.memmap(path, dtype="<f4", mode="r")
        self.w = {}
        pos = 0
        for key, shape in layout:
            n = math.prod(shape)
            self.w[key] = raw[pos : pos + n].reshape(shape)
            pos += n
        self.width = self.cfg["hidden_size"]
        self.context = self.cfg["max_position_embeddings"]

    def task(self):
        return {"op": "infer", "device": "cpu", "model": self.model, "part": self.index}

    def logits_or_hidden(self, x):
        c = self.cfg
        n, h, heads, kv = (
            c[k]
            for k in (
                "num_hidden_layers",
                "hidden_size",
                "num_attention_heads",
                "num_key_value_heads",
            )
        )
        rows = len(x)
        d = h // heads
        angles = np.outer(
            np.arange(rows, dtype=np.float32),
            c["rope_theta"] ** (-np.arange(0, d, 2, dtype=np.float32) / d),
        )
        cos, sin = np.cos(angles), np.sin(angles)
        mask = np.triu(np.full((rows, rows), -np.inf, dtype=np.float32), 1)

        def norm(y, weight):
            return (
                y
                / np.sqrt(np.mean(y * y, axis=-1, keepdims=True) + c["rms_norm_eps"])
                * weight
            )

        def rotate(y):
            left, right = np.split(y, 2, axis=-1)
            return np.concatenate(
                (left * cos - right * sin, left * sin + right * cos), axis=-1
            )

        for layer in range(
            self.index * n // self.count, (self.index + 1) * n // self.count
        ):
            prefix = f"model.layers.{layer}."

            def weight(key, prefix=prefix):
                return self.w[prefix + key + ".weight"]

            a = norm(x, weight("input_layernorm"))

            def project(name, num, a=a, weight=weight):
                return (
                    (a @ weight("self_attn." + name + "_proj").T)
                    .reshape(rows, num, d)
                    .transpose(1, 0, 2)
                )

            q = rotate(project("q", heads))
            k = np.repeat(rotate(project("k", kv)), heads // kv, axis=0)
            v = np.repeat(project("v", kv), heads // kv, axis=0)
            scores = (q @ k.swapaxes(-1, -2)) / math.sqrt(d) + mask
            probs = np.exp(scores - scores.max(-1, keepdims=True))
            attn = (
                (probs / probs.sum(-1, keepdims=True) @ v)
                .transpose(1, 0, 2)
                .reshape(rows, h)
            )
            x = x + attn @ weight("self_attn.o_proj").T
            z = norm(x, weight("post_attention_layernorm"))
            gate = z @ weight("mlp.gate_proj").T
            hidden = (
                gate
                / (1 + np.exp(-np.clip(gate, -60, 60)))
                * (z @ weight("mlp.up_proj").T)
            )
            x = x + hidden @ weight("mlp.down_proj").T
        if self.index == self.count - 1:
            return norm(x[-1], self.w[NORM]) @ self.w[HEAD].T
        return x

    def forward(self, task, blob):
        if task != self.task():
            raise ValueError("Requested model or stage does not match this worker.")
        stride = 4 * (self.width if self.index else 1)
        if not 0 < len(blob) <= self.context * stride or len(blob) % stride:
            raise ValueError("Invalid input dimensions.")
        if self.index:
            inputs = np.frombuffer(blob, dtype="<f4").reshape(-1, self.width)
            if not np.isfinite(inputs).all():
                raise ValueError("Invalid activations.")
        else:
            tokens = np.frombuffer(blob, dtype="<u4")
            if tokens.max() >= self.cfg["vocab_size"]:
                raise ValueError("Invalid token ID.")
            inputs = self.w[EMBED][tokens]
        result = self.logits_or_hidden(inputs)
        if not np.isfinite(result).all():
            raise ValueError("Invalid model result.")
        if self.index == self.count - 1:
            return struct.pack("<I", int(result.argmax()))
        return result.astype("<f4", copy=False).tobytes()


def generate(first, aliases, codes, tokens, steps):
    if (
        first.index
        or first.count != len(aliases) + 1
        or len(set(aliases)) != len(aliases)
    ):
        raise ValueError(
            "Use part-00 and one distinct paired alias per next part, in order."
        )
    if any(a not in codes for a in aliases):
        raise ValueError("Pair each selected helper first.")
    if not tokens or not 1 <= steps <= 64 or len(tokens) + steps - 1 > first.context:
        raise ValueError("Check prompt length, context and requested steps (1 to 64).")
    if any(type(t) is not int or not 0 <= t < first.cfg["vocab_size"] for t in tokens):
        raise ValueError("Token outside vocabulary.")
    # Check every stage before sending the first activation. Never fall back to another peer.
    for i, alias in enumerate(aliases, 1):
        info = link.request(codes[alias], {"op": "status"})[0]
        if (
            info.get("part") != i
            or info.get("model") != first.model
            or info.get("state") != "ready"
        ):
            raise ValueError("Check stage order, model and readiness on " + alias)
    result = []
    for _ in range(steps):
        ids = tokens + result
        blob = first.forward(first.task(), np.asarray(ids, dtype="<u4").tobytes())
        for i, alias in enumerate(aliases, 1):
            task = dict(first.task(), part=i)
            digest = hashlib.sha256(blob).hexdigest()
            reply, blob = link.request(codes[alias], task, blob)
            length = 4 if i == len(aliases) else len(ids) * first.width * 4
            if (
                reply.get("input") != digest
                or reply.get("op") != "infer"
                or reply.get("device") != "cpu"
                or len(blob) != length
                or (length != 4 and not np.isfinite(np.frombuffer(blob, "<f4")).all())
            ):
                raise ValueError("Invalid reply from " + alias)
        token = struct.unpack("<I", blob)[0]
        if token >= first.cfg["vocab_size"]:
            raise ValueError("Invalid next token.")
        result.append(token)
    return result
