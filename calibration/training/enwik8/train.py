"""Train a byte decoder or run a paired CPU sweep. Each output line is one result."""

import argparse
import copy
import hashlib
import json
import math
import os
import random
import signal
import sys
import time
from itertools import product
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

SPLITS = {
    "train.txt": (
        90_000_000,
        "f8978bd9ca51fbea387d5145d310652ab39904bcbc8ab2647932c8c2e0539e64",
    ),
    "validation.txt": (
        5_000_000,
        "16b8b889f05ebeb5684d497d49383e8e55eb3634cee2f9a023dcab68cbf64f17",
    ),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def emit(record):
    line = json.dumps(record, separators=(",", ":"), allow_nan=False)
    require(len(line) < 2600, "metric size")
    print(line, flush=True)


def data(root, device):
    # The worker enforces read-only access. A sandbox can restrict a writable filesystem.
    require(not root.is_symlink() and root.is_dir(), "split directory")
    require({f.name for f in root.iterdir()} == set(SPLITS), "split names")
    for name, (size, digest) in SPLITS.items():
        f = root / name
        require(
            not f.is_symlink() and f.is_file() and f.stat().st_size == size,
            "split layout",
        )
        raw = bytearray(f.read_bytes())
        require(hashlib.sha256(raw).hexdigest() == digest, "split digest")
        yield torch.frombuffer(raw, dtype=torch.uint8).to(device)


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.attn_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.ff_norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(
            nn.Linear(width, 4 * width, bias=False),
            nn.GELU(),
            nn.Linear(4 * width, width, bias=False),
        )

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = (
            u.reshape(b, t, self.heads, -1).transpose(1, 2)
            for u in self.qkv(self.attn_norm(x)).chunk(3, dim=-1)
        )
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(attn.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(self.ff_norm(x))


class Decoder(nn.Module):
    def __init__(self, d, layers, length):
        super().__init__()
        self.vocab = nn.Embedding(256, d)
        nn.init.normal_(self.vocab.weight, std=0.02)
        self.pos = nn.Parameter(torch.randn(length, d) * 0.02)
        self.blocks = nn.Sequential(*(Block(d, max(1, d // 64)) for _ in range(layers)))
        self.norm = nn.LayerNorm(d)

    def forward(self, rows):
        z = self.blocks(self.vocab(rows[:, :-1]) + self.pos)
        logits = F.linear(self.norm(z), self.vocab.weight)
        return F.cross_entropy(logits.float().flatten(0, 1), rows[:, 1:].flatten())


class LoRA(nn.Module):
    """A low-rank change to one frozen projection."""

    def __init__(self, base, rank=16):
        super().__init__()
        self.base = base
        self.a = nn.Linear(base.in_features, rank, bias=False)
        self.b = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.base(x) + self.b(self.a(x))


BREADTH = ("full", "last", "vocab", "rank1", "rank4", "rank16", "rank64", "norm", "shift", "down")


def adapt(base, arm):
    m = copy.deepcopy(base)
    require(arm in (*BREADTH, "rank16_vocab"), "arm")
    if arm in ("norm", "shift"):
        m.requires_grad_(False)
        for layer in m.modules():
            if isinstance(layer, nn.LayerNorm):
                layer.bias.requires_grad_(True)
                layer.weight.requires_grad_(arm == "norm")
    elif arm == "vocab":
        m.requires_grad_(False)
        m.vocab.requires_grad_(True)
    elif arm != "full":
        m.requires_grad_(False)
        last = m.blocks[-1]
        if arm == "last":
            last.requires_grad_(True)
        elif arm == "down":
            last.ff[2].requires_grad_(True)
        else:
            rank = int(arm.split("_")[0][4:])
            last.qkv, last.out = LoRA(last.qkv, rank), LoRA(last.out, rank)
            last.ff[0], last.ff[2] = LoRA(last.ff[0], rank), LoRA(last.ff[2], rank)
            if arm == "rank16_vocab":
                m.vocab.requires_grad_(True)
    return m.to(base.pos.device)


class Meter(TorchDispatchMode):
    """Python dispatch overhead and executed dense GEMM MACs. Excludes fused attention."""

    def __init__(self):
        super().__init__()
        self.macs = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        op = func._schema.name
        if op in ("aten::mm", "aten::bmm", "aten::addmm"):
            self.macs += out.numel() * args[int(op == "aten::addmm")].shape[-1]
        return out


def starting_models(args):
    """Each pair identifies one pretraining run shared by its continuations."""
    if args.sweep == "vocab":
        yield from product(range(4100, 4112, 2), range(8))
    elif args.sweep:
        for trial, seed in product((2, 6), range(5100, 5106)):
            yield seed, trial
    else:
        yield args.seed_base, args.trial


def continuations(sweep, seed):
    if sweep in ("rates", "extension"):
        rates = (0.0003, 0.001, 0.003) if sweep == "rates" else (0.0001, 0.006, 0.012)
        yield from product(range(6100, 6104), rates)
    else:
        yield seed + 200, 0.001


def supported_gpu(name, arch):
    # ROCm may expose a generic name in confinement. Verify the allocated
    # accelerator model separately in the scheduler result.
    return arch == "gfx950" and (
        "MI355" in name.upper() or name == "AMD Radeon Graphics"
    )


def setup(rocm, record):
    device = "cuda" if rocm else "cpu"
    if rocm:
        require(
            torch.version.hip and torch.cuda.device_count() == 1, "need one ROCm GPU"
        )
        gpu = torch.cuda.get_device_properties(0)
        arch = getattr(gpu, "gcnArchName", "").split(":")[0]
        record.update(
            gpu=gpu.name,
            arch=arch,
            hip=torch.version.hip,
            total_mib=gpu.total_memory // 2**20,
            visible=torch.cuda.device_count(),
        )
        require(supported_gpu(gpu.name, arch), "unexpected device")
        torch.cuda.reset_peak_memory_stats()
    else:
        torch.set_num_threads(1)
    return device


def experiment(train, valid, record, seed_base, trial, sweep):
    device = train.device.type
    rocm = device == "cuda"
    i = trial if trial is not None else 0
    seed = seed_base + i % 2
    wide = bool(i & 2)
    late = bool(i & 4)
    d, layers, batch, length = (
        (512 if wide else 256, 6, 64, 256) if rocm else (64 if wide else 32, 2, 4, 32)
    )
    torch.manual_seed(seed)
    # Initial and continuation windows use disjoint byte ranges and fixed CPU RNGs.
    cut = 72_000_000
    offsets = torch.arange(length + 1, device=device)

    def schedule(start, stop, n, stream):
        g = torch.Generator().manual_seed(stream)
        return torch.randint(start, stop - length, (n, batch), generator=g).to(device)

    def rows(corpus, starts):
        return corpus[starts[:, None] + offsets].long()

    tests = 16 if rocm else 8
    val = torch.linspace(
        0, len(valid) - length - 1, tests * batch, dtype=torch.float64
    ).long()
    validation = rows(valid, val.to(device)).view(tests, batch, length + 1)
    m = Decoder(d, layers, length).to(device)
    record.update(
        seed=seed,
        width=d,
        layers=layers,
        batch=batch,
        context=length,
        validation_bytes=tests * batch * length,
        params=sum(p.numel() for p in m.parameters()),
    )

    def loss(model, x):
        with torch.autocast(device, torch.bfloat16, enabled=rocm, cache_enabled=False):
            return model(x)

    @torch.no_grad()
    def score(model):
        value = torch.stack(
            [loss(model, x) for x in validation]
        ).mean().item() / math.log(2)
        require(math.isfinite(value), "nonfinite validation")
        return round(value, 6)

    def sync():
        if rocm:
            torch.cuda.synchronize()

    def optimizer(model, rate):
        return torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=rate,
            betas=(0.9, 0.95),
            weight_decay=0.01,
        )

    def fit(model, opt, indices):
        sync()
        start = time.perf_counter()
        total = torch.zeros((), device=device)
        for starts in indices:
            opt.zero_grad(set_to_none=True)
            obj = loss(model, rows(train, starts))
            obj.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += obj.detach()
        sync()
        seconds = time.perf_counter() - start
        require(math.isfinite(total.item()), "nonfinite training")
        return seconds

    before = score(m)
    record["initial_bpb"] = before
    opt = optimizer(m, 0.001)
    if trial is None:
        warm, n = (32, 128) if rocm else (8, 8)
        starts = schedule(0, cut, warm + 4 * n, seed + 100)
        fit(m, opt, starts[:warm])
        elapsed = []
        meter = Meter()
        for j, chunk in enumerate(starts[warm:].chunk(4)):
            if j in (1, 2):
                with meter:
                    elapsed.append(fit(m, opt, chunk))
            else:
                elapsed.append(fit(m, opt, chunk))
        plain, metered = elapsed[0] + elapsed[3], elapsed[1] + elapsed[2]
        count = 2 * n * batch
        after = score(m)
        record.update(
            final_bpb=after,
            steps=warm + 4 * n,
            timed_steps_per_mode=2 * n,
            plain_s=round(plain, 5),
            meter_s=round(metered, 5),
            examples_s=round(count / plain, 2),
            bytes_s=round(count * length / plain),
            meter_examples_s=round(count / metered, 2),
            gemm_macs=meter.macs,
        )
        require(meter.macs > 0 and after < before, "calibration check")
        yield record
        return

    age = (2048 if late else 512) if rocm else (32 if late else 16)
    extra = 256 if rocm or record.get("fine") else 8
    pre_s = fit(m, opt, schedule(0, cut, age, seed + 100))
    start = score(m)
    record.update(
        start_bpb=start,
        age=age,
        extra=extra,
        pretrain_s=round(pre_s, 4),
        examples_s=round(age * batch / pre_s, 2),
    )
    require(start < before, "pretraining check")
    # Each arm starts from an independent copy with a fresh optimizer.
    # Only the unmodified pretrained decoder is shared across rates and orders.
    del opt
    arms = ("full", "last", "rank16", "rank16_vocab")
    matched = record["mode"] == "matched_target"
    if sweep or matched:
        arms += ("vocab",)

    def adapt_curve(arm, rate, parts):
        torch.manual_seed(seed + 300)
        model = adapt(m, arm)
        opt2 = optimizer(model, rate)
        elapsed, scores = [], []
        total = 0.0
        for part in parts:
            total += fit(model, opt2, part)
            elapsed.append(total)
            scores.append(score(model))
        return elapsed, scores, sum(p.numel() for p in model.parameters() if p.requires_grad)

    if matched:
        # Preserve whole paired curves within the worker's one-line output limit.
        rates = (0.0003, 0.001, 0.003)
        if record.get("breadth"):
            arms, rates = BREADTH, (0.001, 0.003)
        order = seed + 200
        offsets_for_run = schedule(cut, len(train), extra, order)
        cases = list(product(arms, rates))
        random.Random(seed).shuffle(cases)
        if record.get("fine"):
            cuts = (4, 8, 12, 16, 24, 32, 48, 64, 96)
            if record.get("breadth"):
                cuts = (4, 12, 24, 48, 96, 192)
            parts = [offsets_for_run[a:b] for a, b in zip((0,) + cuts[:-1], cuts)]
            record.update(eval_steps=cuts, extra=cuts[-1])
        else:
            parts = offsets_for_run.chunk(8)
            record["eval_every"] = extra // 8
        record.update(order=order, curves=[])
        for arm, rate in cases:
            elapsed, scores, _ = adapt_curve(arm, rate, parts)
            record["curves"].append([
                arm, rate,
                [round(x * 100000) for x in scores],
                [round(x * 1000) for x in elapsed],
            ])
        yield record
        return

    for stream, rate in continuations(sweep, seed):
        result = dict(
            record,
            arms={},
            order=stream,
            rate=rate,
            continuation_bytes=extra * batch * length,
            eval_every=extra // 4,
        )
        continuation = schedule(cut, len(train), extra, stream)
        for arm in arms:
            elapsed, scores, count = adapt_curve(arm, rate, continuation.chunk(4))
            result["arms"][arm] = {
                "bpb": scores,
                "train_s": round(elapsed[-1], 4),
                "examples_s": round(batch * extra / elapsed[-1], 2),
                "trainable": count,
            }
        yield result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", required=True, choices=["cpu", "rocm"])
    p.add_argument(
        "--data", type=Path, default=os.environ.get("REPO_RUN_DATA") or None,
        help="Directory containing train.txt and validation.txt (default REPO_RUN_DATA).",
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--calibrate", action="store_true", help="Time plain and metered training.")
    mode.add_argument(
        "--trial", type=int, choices=range(8),
        help="Compare four update methods. Bits 0, 1 and 2 select seed, width and age.",
    )
    mode.add_argument(
        "--sweep",
        choices=("vocab", "rates", "extension"),
        help="CPU only. Compare vocabulary controls or sweep the initial or extended rate grid.",
    )
    p.add_argument("--matched", action="store_true",
                   help="With --trial, sweep rates. Curves give arm, rate, bpb x 100000 and cumulative ms.")
    p.add_argument("--seed-base", type=int, help="First seed for a matched pair.")
    p.add_argument("--fine", action="store_true", help="Resolve early crossings through step 96.")
    p.add_argument("--breadth", action="store_true", help="Compare ten update rules on the same start.")
    args = p.parse_args()
    if args.breadth and not args.fine:
        p.error("--breadth requires --fine")
    if args.fine and not args.matched:
        p.error("--fine requires --matched")
    if args.matched and args.trial is None:
        p.error("--matched requires --trial")
    if args.seed_base is not None and not args.matched:
        p.error("--seed-base requires --matched")
    if args.seed_base is None:
        args.seed_base = 3201 if args.matched else 3107
    if args.sweep and args.device != "cpu":
        p.error("sweeps require --device cpu")
    if args.data is None:
        p.error("provide --data or REPO_RUN_DATA")
    start = time.monotonic()
    if not args.sweep:
        signal.alarm(840 if args.calibrate else 3300)
    mode_name = args.sweep or ("calibration" if args.calibrate else "matched_exposure")
    if args.matched:
        mode_name = "matched_target"
    base = dict(device=args.device, torch=torch.__version__, mode=mode_name, trial=args.trial)
    if args.fine:
        base["fine"] = True
    if args.breadth:
        base["breadth"] = True
    record = base
    try:
        device = setup(args.device == "rocm", record)
        train, valid = data(args.data, device)
        for seed_base, trial in starting_models(args):
            record = dict(base, trial=trial)
            for result in experiment(train, valid, record, seed_base, trial, args.sweep):
                if device == "cuda":
                    result["peak_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
                result["ok"] = True
                if not args.sweep:
                    result["wall_s"] = round(time.monotonic() - start, 3)
                emit(result)
        return 0
    except Exception as exc:  # noqa: BLE001 - emit only sanitized worker failures
        record.update(ok=False, error=type(exc).__name__)
        if isinstance(exc, ValueError) and exc.__traceback__.tb_next:
            tb = exc.__traceback__
            while tb.tb_next:
                tb = tb.tb_next
            if tb.tb_frame.f_code is require.__code__:
                record["reason"] = str(exc)
    record["wall_s"] = round(time.monotonic() - start, 3)
    emit(record)
    return 1


if __name__ == "__main__":
    sys.exit(main())
