"""Build the canonical selectors, the torch extension ``verity_dsa_topk``: vLLM's indexer top-k sources at the pin
(`SOURCES`, each checked by its sha256) with ``selectors.patch`` applied, compiled for one card's architecture into
``OUT/cc<major>.<minor>/verity_dsa_topk.so`` and entered by its compute capability and its sources' `digest` in
``OUT/manifest.json``, which the adapter's pin ``canonical-dsa-topk`` reads from ``VERITY_VLLM_SELECTORS=OUT``, and the
plugin under ``VERITY_DSA_TOPK=canonical-ext`` and ``VERITY_DSA_TOPK_EXT=OUT`` (`dsa_topk.extension`). With ``--stock``
it builds ``verity_dsa_topk_stock`` instead: vLLM's own ``cooperative_topk`` (`STOCK_SOURCES`, no patch) compiled as the
pin compiles it, for a card the pin's wheel holds no image of it for (``VERITY_DSA_TOPK=stock-rebuilt``).

    python adapters/vllm/serving_kernels/dsa_topk/build_ext.py --out DIR [--stock] [--card SKU] [--src VLLM_TREE]

``--card`` is the card file (``calibration/hardware/cards``) whose ``arch`` the build compiles to, by default the one
GPU 0 reports; ``--src`` a vLLM tree at the pin, by default the files fetched from GitHub. Run from the tree in the
pin's venv with ``CUDA_HOME`` set (torch's ``MAX_JOBS`` bounds ninja's jobs).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CARDS = ROOT / "calibration" / "hardware" / "cards"
NAME = "verity_dsa_topk"
PIN = "d9105ea8001e0a6d77a96327d17515bb5791fb36"
PATCH = HERE / "selectors.patch"
#: the pinned files the build reads, by path under the vLLM tree -> sha256
SOURCES = {
    "csrc/cuda_compat.h": "959bc9e0e73e020d777530b18bf12160d35cc4eb976335955395729700b2f975",
    "csrc/libtorch_stable/dispatch_utils.h": "0397432fab9020f2b39f3053d019f8b4fee78d78f4ac41c72490dd1b84a41fed",
    "csrc/libtorch_stable/ops.h": "10aa87b7afc73d30b24577ab6180b8c519cbf90bbd46a67bac420a5f566c5fa2",
    "csrc/libtorch_stable/persistent_topk.cuh": "28ea5f7ad85252dd797b8d86a69598d05350b8badae3d241d06b410bfb96a682",
    "csrc/libtorch_stable/sampler.cu": "25e1b8e34019794383b6147cebe040a34da9fc41b285229c01887118fac6321c",
    "csrc/libtorch_stable/topk.cu": "df2a58350e6e176dae80716e2eb547cb77a677d95017af0f1a218eb8b75d1221",
    "csrc/libtorch_stable/topk_histogram_4096.cuh": "b1c8901d5b580fade9cd57e8d0bd1920c8c36908a8ede174393c20d333231bd3",
    "csrc/libtorch_stable/torch_utils.h": "f619e1943039a67a3254f7e0679e1f3e0faa9d8fccae795f3b20df9e91a8a429",
}
COMPILED = ("csrc/libtorch_stable/topk.cu", "csrc/libtorch_stable/sampler.cu",
            "csrc/libtorch_stable/verity_topk_bindings.cpp")
#: as the pin builds _C_stable_libtorch: the C-shim's CUDA calls, and the stable ABI of torch 2.11 on
DEFINES = ("-DUSE_CUDA", "-DTORCH_TARGET_VERSION=0x020B000000000000ULL")
#: the pin's _C_stable_libtorch defines the same C++ functions: each op calls its own library's
LDFLAGS = ("-Wl,-Bsymbolic",)
CFLAGS = ("-O3", "-std=c++17")
CUDA_FLAGS = ("--expt-relaxed-constexpr",)
STOCK_NAME = "verity_dsa_topk_stock"
#: the pinned files the stock build reads: vLLM's cooperative top-k and what it and its binding include
STOCK_SOURCES = {
    "csrc/libtorch_stable/cooperative_topk.cu": "9224b4e281ff5ab91e56701d716f2525799a5e4deb41aa4dff20499dd7daec33",
    "csrc/libtorch_stable/cooperative_topk.cuh": "fbade41dc89181e661a11c0f1d7946a54bdd08e9792645529bad50e48b1a4d51",
    "csrc/libtorch_stable/ops.h": SOURCES["csrc/libtorch_stable/ops.h"],
    "csrc/libtorch_stable/topk_histogram_4096.cuh": SOURCES["csrc/libtorch_stable/topk_histogram_4096.cuh"],
    "csrc/libtorch_stable/torch_utils.h": SOURCES["csrc/libtorch_stable/torch_utils.h"],
}
STOCK_BINDINGS = HERE / "stock_bindings.cpp"
STOCK_COMPILED = ("csrc/libtorch_stable/cooperative_topk.cu", "csrc/libtorch_stable/stock_bindings.cpp")
#: as the pin compiles cooperative_topk.cu into _C_stable_libtorch (CMakeLists.txt's VLLM_GPU_FLAGS): torch's nvcc flags
#: less its four half and bfloat16 ones, FP8 on and the op declared
STOCK_DEFINES = (*DEFINES, "-DENABLE_FP8", "-DVLLM_ENABLE_COOPERATIVE_TOPK=1")
STOCK_CUDA_FLAGS = (*CUDA_FLAGS, "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
                    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_HALF2_OPERATORS__")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest() -> str:
    """SHA-512 of what a build compiles, whatever card it is for: the pinned sources, ``selectors.patch`` and the
    compiler's flags. A configuration names the selector build it serves with by this digest."""
    what = {"name": NAME, "vllm": PIN, "sources": SOURCES, "patch": hashlib.sha512(PATCH.read_bytes()).hexdigest(),
            "compiled": COMPILED, "cflags": CFLAGS, "cuda_flags": CUDA_FLAGS, "defines": DEFINES, "ldflags": LDFLAGS}
    return hashlib.sha512(json.dumps(what, sort_keys=True).encode()).hexdigest()


def stock_digest() -> str:
    """SHA-512 of what a ``--stock`` build compiles, whatever card it is for: the pinned sources, the binding and the
    compiler's flags."""
    what = {"name": STOCK_NAME, "vllm": PIN, "sources": STOCK_SOURCES,
            "bindings": hashlib.sha512(STOCK_BINDINGS.read_bytes()).hexdigest(), "compiled": STOCK_COMPILED,
            "cflags": CFLAGS, "cuda_flags": STOCK_CUDA_FLAGS, "defines": STOCK_DEFINES, "ldflags": LDFLAGS}
    return hashlib.sha512(json.dumps(what, sort_keys=True).encode()).hexdigest()


def card(sku: str | None) -> dict:
    from verity.site.device import gpu_card_reporting, load_card

    if sku:
        return load_card(sku, directory=CARDS)
    import torch

    return gpu_card_reporting(torch.cuda.get_device_name(0), directory=CARDS)


def target(c: dict) -> tuple[str, tuple[int, int]]:
    """nvcc's ``-gencode`` value for card ``c`` (its ``arch``'s architecture file) and its compute capability."""
    from verity.site.device import compute_capability, load_architecture

    arch = load_architecture(c["arch"], directory=CARDS.parent / "architectures")
    return f"arch={arch['virtual']},code={arch['name']}", compute_capability(c)


def fetch(rel: str) -> bytes:
    url = f"https://raw.githubusercontent.com/vllm-project/vllm/{PIN}/{rel}"
    return subprocess.run(["curl", "-fsSL", "--retry", "5", url], capture_output=True, check=True).stdout


def copy(src: Path | None, dst: Path, pinned: dict[str, str]) -> None:
    """``pinned`` into ``dst``, from ``src`` or GitHub, each checked by its sha256."""
    for rel, want in pinned.items():
        data = (src / rel).read_bytes() if src else fetch(rel)
        if sha256(data) != want:
            raise SystemExit(f"{rel}: sha256 {sha256(data)}, not vLLM {PIN[:9]}'s {want}")
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        (dst / rel).write_bytes(data)


def stock_sources(src: Path | None, dst: Path) -> None:
    """`STOCK_SOURCES` into ``dst``, each checked, and the binding beside them; nothing patched."""
    copy(src, dst, STOCK_SOURCES)
    shutil.copyfile(STOCK_BINDINGS, dst / STOCK_COMPILED[1])


def sources(src: Path | None, dst: Path) -> None:
    """`SOURCES` into ``dst``, from ``src`` or GitHub, each checked, then ``selectors.patch`` applied."""
    copy(src, dst, SOURCES)
    subprocess.run(["git", "apply", "--whitespace=nowarn", str(PATCH)], cwd=dst, check=True)


def build(out: Path, c: dict, src: Path | None, stock: bool = False) -> dict:
    """The canonical selectors, or with ``stock`` vLLM's own cooperative top-k, for card ``c``, entered in
    ``out/manifest.json``; refused where that manifest is of the other build."""
    import torch
    from torch.utils.cpp_extension import load

    name = STOCK_NAME if stock else NAME
    manifest = out / "manifest.json"
    held = json.loads(manifest.read_text()) if manifest.is_file() else {"name": name, "builds": {}}
    if held["name"] != name:
        raise SystemExit(f"{manifest} enters {held['name']} builds, not {name}: give each its own --out")
    gencode, cc = target(c)
    key = f"cc{cc[0]}.{cc[1]}"
    d = out / key
    tree = d / "src"
    shutil.rmtree(tree, ignore_errors=True)
    tree.mkdir(parents=True)
    if stock:
        stock_sources(src, tree)
        compiled, defines, flags, made = STOCK_COMPILED, STOCK_DEFINES, STOCK_CUDA_FLAGS, stock_digest()
    else:
        sources(src, tree)
        compiled, defines, flags, made = COMPILED, DEFINES, CUDA_FLAGS, digest()
    cuda = [*CFLAGS, f"-gencode={gencode}", *flags, *defines]
    t0 = time.monotonic()
    load(name=name, sources=[str(tree / f) for f in compiled], extra_cflags=[*CFLAGS, *defines],
         extra_cuda_cflags=cuda, extra_ldflags=[*LDFLAGS], build_directory=str(d), is_python_module=False,
         extra_include_paths=[str(tree / "csrc"), str(tree / "csrc" / "libtorch_stable")], verbose=True)
    seconds = round(time.monotonic() - t0, 1)
    so = d / f"{name}.so"
    entry = {"capability": list(cc), "card": c["sku"], "gencode": gencode, "library": f"{key}/{so.name}",
             "sha256": sha256(so.read_bytes()), "digest": made, "vllm": PIN,
             "torch": torch.__version__, "cuda": torch.version.cuda, "nvcc_flags": cuda, "build_seconds": seconds,
             **({} if stock else {"patch_sha256": sha256(PATCH.read_bytes())})}
    held["builds"][key] = entry
    manifest.write_text(json.dumps(held, indent=1, sort_keys=True) + "\n")
    return entry


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--card", default=None, help="the card file's sku (default: the one GPU 0 reports)")
    p.add_argument("--src", type=Path, default=None, help="a vLLM tree at the pin (default: fetched from GitHub)")
    p.add_argument("--stock", action="store_true", help="vLLM's own cooperative top-k, unpatched, in place of the "
                                                        "canonical selectors")
    a = p.parse_args(argv)
    sys.path.insert(0, str(ROOT))
    entry = build(a.out, card(a.card), a.src, a.stock)
    print(f"BUILD-OK {a.out / entry['library']} {entry['sha256']} {entry['gencode']} ({entry['build_seconds']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
