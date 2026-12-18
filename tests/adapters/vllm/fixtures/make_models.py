"""Writes configs/ and models.json from the old package's frozen model outputs: ``make_models.py ORACLE_MODELS OLD_TREE``.

ORACLE_MODELS is the directory of the frozen old descriptions (one JSON a config.json), OLD_TREE the checkout they were
frozen from. models.json holds each description in `describe`'s words and each rank's weights as leaves per role."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ACTIVATIONS = {"silu": "silu", "gelu": "gelu", "gelu_pytorch_tanh": "gelu_tanh"}
ROLES = {"ln1": "ln1", "ln1_b": "ln1_bias", "ln2": "ln2", "ln2_b": "ln2_bias", "qkv_w": "qkv", "qkv_b": "qkv_bias",
         "q_norm": "q_norm", "k_norm": "k_norm", "o_w": "o", "o_b": "o_bias", "gate_up_w": "gate_up", "down_w": "down",
         "up_w": "up", "up_b": "up_bias", "down_b": "down_bias", "gate_w": "router", "w13": "w13", "w2": "w2",
         "ln_pre_mlp": "ln_pre_mlp", "ln_post_mlp": "ln_post_mlp", "qkv_a_w": "qkv_a", "q_a_ln": "q_a_norm",
         "q_b_w": "q_b", "kv_a_ln": "kv_a_norm", "kv_b_w": "kv_b", "w_uk_t": "w_uk_t", "w_uv": "w_uv",
         "gate_bias": "router_bias", "sh_gate_up_w": "shared_gate_up", "sh_down_w": "shared_down", "k_scale": "k_scale",
         "wq_b_w": "index_wq_b", "wk_w": "index_wk", "k_norm_w": "index_k_norm", "k_norm_b": "index_k_norm_bias",
         "embed": "embed", "norm": "norm", "norm_b": "norm_bias", "cos_sin": "cos_sin", "lm_head": "lm_head",
         "normalizer": "normalizer", "enorm": "enorm", "hnorm": "hnorm", "eh_proj": "eh_proj",
         "shared_head_norm": "head_norm"}


def role(field: str) -> str:
    if field.endswith("_ws"):
        stem = field[:-3]
        return role(stem if stem in ROLES else stem + "_w") + "_scales"
    return ROLES[field]


def layer(entry: dict[str, Any]) -> dict[str, Any]:
    a, f = entry["attention"], entry["ffn"]
    if a["__type__"] == "SparseMLA":
        x = a["indexer"]
        attention = {"heads": a["NH"], "q_latent": a["QL"], "kv_latent": a["KVL"], "rope": a["R"], "nope": a["NOPE"],
                     "v_head": a["VH"], "indexer": {"heads": x["heads"], "dim": x["dim"], "topk": x["topk"], "own": x["own"]}}
    else:
        attention = {"heads": a["NH"], "kv_heads": a["KVH"], "head_dim": a["D"], "rotary": a["rotary"], "bias": a["bias"],
                     "qk_norm": a["qk_norm"], "window": a["window"], "softcap": a["softcap"],
                     "scale": (a["scale"] if a["scale"] is not None else a["D"]) ** -0.5}
    if f["__type__"] == "MoE":
        ffn = {"experts": f["E"], "topk": f["topk"], "scale": f["scale"], "width": f["width"], "shared": f["shared"],
               "renormalize": f["renormalize"]}
    else:
        ffn = {"width": f["width"], "activation": ACTIVATIONS[f["act"]], "gated": f["act"] != "gelu", "bias": f["bias"]}
    return {"attention": attention, "ffn": ffn, "norms": entry["norms"], "parallel": entry["parallel"]}


def runs(items: list[Any]) -> list[list[Any]]:
    out: list[list[Any]] = []
    for item in items:
        if out and out[-1][1] == item:
            out[-1][0] += 1
        else:
            out.append([1, item])
    return out


def description(d: dict[str, Any]) -> dict[str, Any]:
    return {"vocab": d["V"], "hidden": d["H"], "eps": d["EPS"], "tied": d["tie"], "theta": d["rope_theta"],
            "positions": d["max_pos"], "scaling": d["rope_scaling"], "norm": d["norm"], "embed_scale": d["embed_scale"],
            "logit_softcap": d["logit_softcap"], "weights": d["weights"], "layers": runs([layer(x) for x in d["layers"]]),
            "draft": [layer(x) for x in d["draft"]]}


def leaves(fields: dict[str, list[int]], d: dict[str, Any]) -> dict[str, list[int]]:
    """[regions, leaves] by role; a draft layer's roles after ``draft.``."""
    out: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for path, (_, size) in fields.items():
        p = path.split(".")
        if p[0] in ("layers", "dense_layers", "indexers"):
            name = role(p[2])
        elif p[0] == "draft":
            name = "draft." + role(p[2]) if p[1] in ("layer", "indexer") else role(p[1])
        else:
            name = role(p[0])
        out[name][0] += 1
        out[name][1] += size
    return dict(sorted(out.items()))


def main(oracle: Path, old: Path) -> None:
    (HERE / "configs").mkdir(exist_ok=True)
    models: dict[str, Any] = {}
    for path in sorted(oracle.glob("*.json")):
        if path.name == "index.json":
            continue
        o = json.loads(path.read_text())
        source = Path(o["source"])
        name = "DEEPSEEK_V4.config.json" if source.name == "config.json" else source.name
        (HERE / "configs" / name).write_bytes((old / source).read_bytes())
        entry: dict[str, Any] = {}
        if "ok" in o["describe"]:
            d = o["describe"]["ok"]["description"]
            entry["description"] = description(d)
            entry["weights"] = leaves(o["weights_type.world1.auto.f32_blocks"]["ok"]["fields"], d)
            if "weights_type.world8.fp8.ue8m0_rows" in o:
                c = o["worlds"][1]["configuration"]["ok"][0]
                entry["world8"] = {"heads": c["NH"], "vocab_rows": c["V"], "expert_width": c["I"],
                                   "dense_width": c["I_DENSE"], "shared_width": c["SHARED_I"],
                                   "weights": leaves(o["weights_type.world8.fp8.ue8m0_rows"]["ok"]["fields"], d)}
        else:
            entry["refused"] = o["describe"]["why"]
        models[name] = entry
    (HERE / "models.json").write_text(json.dumps(models, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
