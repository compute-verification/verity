"""Writes a generated configuration's checkpoint directory (`verity_vllm.configuration.Generated`), on a CPU: its base's
config.json cut to its sizes, its base's tokenizer files, and weights drawn from its seed in the base's formats.

    python benchmarks/recording_overhead/checkpoint.py --configuration NAME --base DIR --out DIR

``--base`` is the base configuration's checkpoint directory, of which only config.json and the tokenizer files are read."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import sys
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

COPIED = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json")
SHARD_BYTES = 4 << 30
CHUNK = 1 << 26

Tensor = tuple[str, str, tuple[int, ...]]
"""A checkpoint tensor: its name, safetensors dtype and shape."""

BYTES = {"F8_E4M3": 1, "BF16": 2, "F32": 4}


def config(base: bytes, sizes: Mapping[str, int]) -> bytes:
    """``base`` with ``sizes``' keys replaced: every list of one entry a layer cut to the layers kept, and the modules
    left unquantized kept for those layers, the draft layers' renumbered after them."""
    cfg = json.loads(base)
    n = cfg["num_hidden_layers"]
    if bad := sorted(k for k in sizes if type(cfg.get(k)) is not int):
        raise ValueError(f"sizes {bad}: config.json states no integer of that name")
    out = {**cfg, **sizes}
    kept = out["num_hidden_layers"]
    if not 0 < kept <= n:
        raise ValueError(f"num_hidden_layers {kept}: the base has {n}")
    for key, value in cfg.items():
        if isinstance(value, list) and len(value) == n:
            out[key] = value[:kept]
    q = cfg.get("quantization_config")
    if isinstance(q, dict) and "modules_to_not_convert" in q:
        modules = []
        for m in q["modules_to_not_convert"]:
            at = re.match(r"model\.layers\.(\d+)\.", m)
            if at is None or int(at[1]) < kept:
                modules.append(m)
            elif int(at[1]) >= n:
                modules.append(m.replace(at[0], f"model.layers.{int(at[1]) - n + kept}.", 1))
        out["quantization_config"] = {**q, "modules_to_not_convert": modules}
    return (json.dumps(out, indent=2) + "\n").encode()


def tensors(cfg: Mapping[str, Any]) -> Iterator[Tensor]:
    """Every tensor of a block-FP8 ``glm_moe_dsa`` checkpoint, under the names vLLM's loader at the build reads."""
    if cfg.get("model_type") != "glm_moe_dsa":
        raise ValueError(f"model_type {cfg.get('model_type')!r}: only glm_moe_dsa's tensors are written")
    h, vocab, n = cfg["hidden_size"], cfg["vocab_size"], cfg["num_hidden_layers"]
    heads, nope, rope, v = cfg["num_attention_heads"], cfg["qk_nope_head_dim"], cfg["qk_rope_head_dim"], cfg["v_head_dim"]
    q_latent, kv_latent = cfg["q_lora_rank"], cfg["kv_lora_rank"]
    block = cfg["quantization_config"]["weight_block_size"][0]
    freq, offset = cfg.get("index_topk_freq", 1), cfg.get("index_skip_topk_offset", 2)

    def fp8(name: str, rows: int, cols: int) -> Iterator[Tensor]:
        yield f"{name}.weight", "F8_E4M3", (rows, cols)
        yield f"{name}.weight_scale_inv", "F32", (math.ceil(rows / block), math.ceil(cols / block))

    def mlp(p: str, width: int) -> Iterator[Tensor]:
        yield from fp8(p + "gate_proj", width, h)
        yield from fp8(p + "up_proj", width, h)
        yield from fp8(p + "down_proj", h, width)

    def layer(i: int) -> Iterator[Tensor]:
        p = f"model.layers.{i}."
        yield p + "input_layernorm.weight", "BF16", (h,)
        yield p + "post_attention_layernorm.weight", "BF16", (h,)
        yield from fp8(p + "self_attn.q_a_proj", q_latent, h)
        yield p + "self_attn.q_a_layernorm.weight", "BF16", (q_latent,)
        yield from fp8(p + "self_attn.q_b_proj", heads * (nope + rope), q_latent)
        yield from fp8(p + "self_attn.kv_a_proj_with_mqa", kv_latent + rope, h)
        yield p + "self_attn.kv_a_layernorm.weight", "BF16", (kv_latent,)
        yield from fp8(p + "self_attn.kv_b_proj", heads * (nope + v), kv_latent)
        yield from fp8(p + "self_attn.o_proj", h, heads * v)
        if i >= n or max(i - offset + 1, 0) % freq == 0:
            x, dim = p + "self_attn.indexer.", cfg["index_head_dim"]
            yield from fp8(x + "wq_b", cfg["index_n_heads"] * dim, q_latent)
            yield from fp8(x + "wk", dim, h)
            yield x + "k_norm.weight", "BF16", (dim,)
            yield x + "k_norm.bias", "BF16", (dim,)
            # vLLM builds the indexer's weights_proj unquantized and loads no scale for it
            yield x + "weights_proj.weight", "BF16", (cfg["index_n_heads"], h)
        if i < cfg["first_k_dense_replace"]:
            yield from mlp(p + "mlp.", cfg["intermediate_size"])
            return
        experts, width = cfg["n_routed_experts"], cfg["moe_intermediate_size"]
        yield p + "mlp.gate.weight", "BF16", (experts, h)
        yield p + "mlp.gate.e_score_correction_bias", "F32", (experts,)
        yield from mlp(p + "mlp.shared_experts.", width * cfg["n_shared_experts"])
        for e in range(experts):
            yield from mlp(f"{p}mlp.experts.{e}.", width)

    yield "model.embed_tokens.weight", "BF16", (vocab, h)
    for i in range(n):
        yield from layer(i)
    yield "model.norm.weight", "BF16", (h,)
    yield "lm_head.weight", "BF16", (vocab, h)
    for i in range(n, n + cfg.get("num_nextn_predict_layers", 0)):
        p = f"model.layers.{i}."
        yield p + "embed_tokens.weight", "BF16", (vocab, h)
        yield from ((p + f"{x}.weight", "BF16", (h,)) for x in ("enorm", "hnorm", "shared_head.norm"))
        yield p + "eh_proj.weight", "BF16", (h, 2 * h)
        yield p + "shared_head.head.weight", "BF16", (vocab, h)
        yield from layer(i)


def size(t: Tensor) -> int:
    return math.prod(t[2]) * BYTES[t[1]]


def draw(rng: np.random.Generator, t: Tensor) -> Iterator[bytes]:
    """``t``'s bytes, little-endian, in chunks: a norm's weight is one; every other value has a random sign (positive
    for a scale) and mantissa and an exponent among four small ones, so no value is infinite or NaN."""
    name, dtype, shape = t
    count = math.prod(shape)
    if dtype == "BF16" and name.endswith("norm.weight"):
        yield np.full(count, 0x3F80, dtype="<u2").tobytes()
        return
    for start in range(0, count, CHUNK):
        k = min(CHUNK, count - start)
        if dtype == "F8_E4M3":
            b = rng.integers(0, 1 << 8, k, dtype=np.uint8)
            yield ((b & 0x87) | ((((b >> 3) & 3) + 5) << 3)).astype(np.uint8).tobytes()
        elif dtype == "BF16":
            u = rng.integers(0, 1 << 16, k, dtype=np.uint16)
            yield ((u & 0x807F) | ((((u >> 7) & 3) + 119) << 7)).astype("<u2").tobytes()
        else:
            w = rng.integers(0, 1 << 32, k, dtype=np.uint32)
            yield ((w & 0x007FFFFF) | ((((w >> 23) & 3) + 117) << 23)).astype("<u4").tobytes()


def shards(listed: Sequence[Tensor]) -> list[list[Tensor]]:
    out: list[list[Tensor]] = [[]]
    held = 0
    for t in listed:
        if out[-1] and held + size(t) > SHARD_BYTES:
            out.append([])
            held = 0
        out[-1].append(t)
        held += size(t)
    return out


def write(cfg: Mapping[str, Any], seed: int, out: Path) -> int:
    """``cfg``'s tensors as safetensors shards and their index in ``out``, each tensor drawn from its own stream of
    ``seed``; the bytes written."""
    listed = list(tensors(cfg))
    split = shards(listed)
    index = {t[0]: i for i, t in enumerate(listed)}
    weight_map: dict[str, str] = {}
    for s, shard in enumerate(split, 1):
        name = f"model-{s:05d}-of-{len(split):05d}.safetensors"
        header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
        at = 0
        for t in shard:
            header[t[0]] = {"dtype": t[1], "shape": list(t[2]), "data_offsets": [at, at + size(t)]}
            at += size(t)
            weight_map[t[0]] = name
        text = json.dumps(header, separators=(",", ":")).encode()
        text += b" " * (-len(text) % 8)
        with (out / name).open("wb") as f:
            f.write(len(text).to_bytes(8, "little") + text)
            for t in shard:
                for chunk in draw(np.random.default_rng([seed, index[t[0]]]), t):
                    f.write(chunk)
    total = sum(size(t) for t in listed)
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2) + "\n")
    return total


def check(cfg: Mapping[str, Any], out: Path) -> None:
    """Refuse ``out`` unless its index lists ``cfg``'s tensors and each shard is as long as its tensors make it."""
    listed = list(tensors(cfg))
    index = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    if sorted(index) != sorted(t[0] for t in listed):
        raise ValueError(f"{out}: its index does not list the configuration's tensors")
    held: dict[str, int] = {}
    for t in listed:
        held[index[t[0]]] = held.get(index[t[0]], 0) + size(t)
    for shard, data in sorted(held.items()):
        path = out / shard
        with path.open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
        if path.stat().st_size != 8 + length + data:
            raise ValueError(f"{path}: {path.stat().st_size} bytes, not the {8 + length + data} its tensors make")


def generate(name: str, base: Path, out: Path) -> int:
    """The configuration ``name``'s checkpoint in ``out`` from its base's checkpoint directory ``base``; the bytes of
    weights written. ValueError where ``name``'s checkpoint is not generated, ``base`` is not its base's or the config.json
    it makes is not the one ``name`` states."""
    from verity_vllm.configuration import Generated, Hub, load

    c = load(name)
    if not isinstance(c.checkpoint.source, Generated):
        raise ValueError(f"{name}: its checkpoint is not generated")
    of = load(c.checkpoint.source.base)
    data = (base / "config.json").read_bytes()
    if not isinstance(of.checkpoint.source, Hub) or hashlib.sha512(data).hexdigest() != of.checkpoint.config_sha512:
        raise ValueError(f"{base}/config.json is not {of.name}'s")
    made = config(data, c.checkpoint.source.sizes)
    if hashlib.sha512(made).hexdigest() != c.checkpoint.config_sha512:
        raise ValueError(f"{name}: the config.json its sizes make is not the one it states")
    if not (base / COPIED[0]).is_file():
        raise ValueError(f"{base} holds no {COPIED[0]}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_bytes(made)
    for file in COPIED:
        if (base / file).is_file():
            shutil.copyfile(base / file, out / file)
    total = write(json.loads(made), c.checkpoint.source.seed, out)
    check(json.loads(made), out)
    return total


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configuration", required=True, help="a generated configuration in adapters/vllm/supported.toml")
    ap.add_argument("--base", type=Path, required=True, help="its base configuration's checkpoint directory")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    try:
        total = generate(a.configuration, a.base, a.out)
    except ValueError as e:
        raise SystemExit(f"checkpoint: {e}") from None
    print(json.dumps({"configuration": a.configuration, "out": str(a.out), "bytes": total}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
