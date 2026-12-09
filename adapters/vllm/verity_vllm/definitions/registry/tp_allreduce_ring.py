"""NCCL's ring all-reduce inside one node as a word Definition: pynccl's past FlashInfer's workspace on 8 cc 10.3 GPUs (B300)
without NVSwitch multicast (NCCL 2.29.7).

    AllReduceNcclRing_v1{WORLD,SIZE,RING,CHANNELS}
                                              (parts: Array<WORLD, Array<SIZE, bf16>>) -> Array<SIZE, bf16>

NCCL there runs RING/SIMPLE on every channel of the same ring: each channel's part (`nccl_ring_parts`) in loops of WORLD chunks,
chunk c finished by ring position c on the chain `nccl_ring_chain` (`nccl_ring_runs`), each hop's add ``__hadd2``, as on NCCL's
tree (`tp_allreduce.AllReduceNcclTreeCoordinate_v1`).
"""
from __future__ import annotations

from verity.circuits.defs import bind, composite
from verity.circuits.refs import array_of, coll_concat
from verity.circuits.types import Array

from verity_vllm.definitions.registry import tp_allreduce as TA
from verity_vllm.definitions.registry.prims import BF16

__all__ = ["AllReduceNcclRing", "NCCL_CELL_BYTES", "NCCL_RING_CHUNK_BYTES", "nccl_ring", "nccl_ring_chain", "nccl_ring_layout",
           "nccl_ring_parts", "nccl_ring_runs"]

#: NCCL 2.29.7's SIMPLE protocol: a ring chunk of ``NCCL_BUFFSIZE`` (4 MiB, unset) / ``NCCL_STEPS`` (8) * ``ALLREDUCE_CHUNKSTEPS``
#: (4) bytes at every size (`calcCollChunking`), and a cell of 32 KiB of traffic, 16 KiB of an all-reduce's data
#: (`scheduleCollTasksToPlan`, an all-reduce's ``trafficPerByte`` 2)
NCCL_RING_CHUNK_BYTES = (1 << 22) // 8 * 4
NCCL_CELL_BYTES = 16 * 1024


def nccl_ring_parts(size: int, channels: int, elt: int = 2) -> list[tuple[int, int]]:
    """[(offset, count)] of each channel's part of one SIZE-element all-reduce alone in its kernel plan over `channels` channels,
    every channel of the communicator (NCCL 2.29.7 `scheduleCollTasksToPlan`: whole cells, the first channel's ``countLo``, then
    ``countMid`` each, the last the rest)."""
    if channels < 1:
        raise ValueError(f"CHANNELS={channels}: at least one")
    ceil = lambda a, b: -(-a // b)  # noqa: E731
    per_ch = ceil(max(32 << 10, size * elt * 2) // channels, 16) * 16
    epc = NCCL_CELL_BYTES // elt
    cells = ceil(size * elt, NCCL_CELL_BYTES)
    cpc = min(cells, ceil(per_ch, 2 * NCCL_CELL_BYTES))
    lo = cells if channels == 1 else cpc
    mid, hi = (cells - lo) // cpc, (cells - lo) % cpc
    if channels < (1 if lo else 0) + mid + (1 if hi else 0):
        mid = channels - 2
        cpc = (cells - lo) // (mid + 1)
        hi = cpc + (cells - lo) % (mid + 1)
    if hi == 0 and mid != 0:
        hi, mid = cpc, mid - 1
    counts = [lo * epc] + [cpc * epc] * mid + ([hi * epc] if hi else [])
    counts[-1] -= cells * epc - size
    out, at = [], 0
    for n in counts:
        out.append((at, n))
        at += n
    return out


def nccl_ring_runs(world: int, size: int, channels: int, elt: int = 2) -> list[tuple[int, int, int]]:
    """[(lo, hi, c)]: elements lo..hi of a SIZE-element ring all-reduce are finished by ring position c (`all_reduce.h` `runRing`:
    in each channel's part, loops of WORLD chunks of `NCCL_RING_CHUNK_BYTES`, a short last loop's chunk ``alignUp(ceil(rem /
    WORLD), 16 B)``, chunk c finished at position c), adjacent runs of one position merged."""
    ceil = lambda a, b: -(-a // b)  # noqa: E731
    full, vec = NCCL_RING_CHUNK_BYTES // elt, 16 // elt
    runs: list[tuple[int, int, int]] = []
    for off, n in nccl_ring_parts(size, channels, elt):
        e = 0
        while e < n:
            rem = n - e
            cc = full if rem >= world * full else ceil(ceil(rem, world), vec) * vec
            for c in range(world):
                a, b = off + e + c * cc, off + e + min((c + 1) * cc, rem)
                if b <= a:
                    continue
                if runs and runs[-1][2] == c and runs[-1][1] == a:
                    runs[-1] = (runs[-1][0], b, c)
                else:
                    runs.append((a, b, c))
            e += world * full
    return runs


def nccl_ring(ring, world: int) -> tuple[int, ...]:
    """RING as NCCL's ring order: the ranks 0..WORLD-1 each once, each sending to the next."""
    r = tuple(ring)
    if any(isinstance(x, bool) or not isinstance(x, int) for x in r) or sorted(r) != list(range(world)):
        raise ValueError(f"RING {ring!r}: NCCL's ring names the ranks 0..{world - 1}, each once")
    return r


def nccl_ring_chain(ring, c: int) -> tuple[int, ...]:
    """The chain (`AllReduceNcclTreeCoordinate_v1`'s CHAIN) of the chunk ring position c finishes: positions c + 1, c + 2, ...
    add in turn and c last, so ``(ring[c], ring[c - 1], ..., ring[c + 1])``."""
    W = len(ring)
    return tuple(ring[(c - i) % W] for i in range(W))


def nccl_ring_layout(ring, world: int, size: int, channels: int) -> list[tuple[int, int, object]]:
    """[(lo, hi, tree)]: `nccl_ring_runs`' runs of a SIZE-element ring all-reduce with the tree of adds each one's chain makes
    (`tp_allreduce.chain` from its last rank), equal neighbours merged: what an NCCL probe decodes off it."""
    ring = nccl_ring(ring, world)
    out: list[tuple[int, int, object]] = []
    for lo, hi, c in nccl_ring_runs(world, size, channels):
        t = TA.chain(world, nccl_ring_chain(ring, c)[::-1])
        if out and out[-1][2] == t and out[-1][1] == lo:
            out[-1] = (out[-1][0], hi, t)
        else:
            out.append((lo, hi, t))
    return out


@composite("AllReduceNcclRing", 1, ["WORLD", "SIZE", "RING", "CHANNELS"],
           lambda S: ((("parts", Array(int(S.WORLD), Array(S.SIZE, BF16))),), Array(S.SIZE, BF16)),
           conformance="exact-model-tested: GLM-5.3 TP8 on 8 cc 10.3 GPUs (148 SMs) without multicast at vLLM's defaults, NCCL's "
                       "RING/SIMPLE on 32 channels, 5462-16384 tokens at N=6144 "
                       "(`CAPTURED`, tests/properties/glm53_tp8_allreduce_capture_gpu.py)")
def AllReduceNcclRing(B, S, parts):
    """pynccl's ``ncclAllReduce(ncclSum, ncclBfloat16)`` of WORLD ranks' SIZE bf16 on NCCL's ring (RING/SIMPLE, the same RING on
    each of CHANNELS channels): each run of `nccl_ring_runs` one `AllReduceNcclTreeCoordinate_v1` per element at the chain of
    the position finishing it (`nccl_ring_chain`), each hop's add ``__hadd2``."""
    W = TA.ranks(S.WORLD)
    ring = nccl_ring(S.RING, W)
    outs = []
    for lo, hi, c in nccl_ring_runs(W, int(S.SIZE), int(S.CHANNELS)):
        cols = array_of([parts[r][lo:hi] for r in range(W)])
        outs.append(B.batch(bind(TA.AllReduceNcclTreeCoordinate, WORLD=W, CHAIN=nccl_ring_chain(ring, c)), cols, axes=(1,)))
    return outs[0] if len(outs) == 1 else coll_concat(Array(int(S.SIZE), BF16), outs)
