"""GLM-5.3's TP8 all-reduces on 8x H200 against their Programs, a step of the 8-GPU run that needs no checkpoint (run it before an
engine holds the GPUs).  The served engine (`WORKLOAD`) runs vLLM's custom all-reduce as the workload's ``disable_custom_all_reduce``
has it, false (vLLM's default), so it runs vLLM's defaults (`tp_allreduce.SETTINGS`: custom all-reduce, torch's symmetric memory
and FlashInfer's all-reduce on); ``--served custom-off`` serves with the custom all-reduce off, as the two GO runs did
(`tp_allreduce.CAPTURE_RUNS`).  Either way, at vLLM d9105ea80 on cc 9.0 (`expected_comm`) its TP group's all-reduces of GLM-5.3's
hidden states take three routes:

  decode    up to `FUSED_MAX` (42) tokens, FlashInfer's MNNVL kernels: `fused_allreduce_rms_norm`'s fused all-reduce + residual
            add + RMSNorm (`tp_allreduce.AllReduceRmsNormMnnvl_v1`) and the standalone all-reduce (`fi_ar_comm`,
            `tp_allreduce.AllReduceMnnvl_v1`), one-shot to 10 tokens and two-shot past;
  prefill   past it, to 64 MiB, torch's symmetric memory: `multimem_all_reduce_`, whose f32 adds happen in the NVSwitch in an
            order no source states (`tp_allreduce.AllReduceMultimem_v1`, parameterised by a tree per owner rank, TREES, and FTZ);
            this run reads the trees off the switch with probes and pins them.  The custom all-reduce, when on, takes none of
            these: beside symmetric memory its cap is 256 KiB, inside FlashInfer's 0.5 MiB;
  switch    the fallback when the trees don't pin: ``VLLM_ALLREDUCE_USE_SYMM_MEM=0`` with the custom all-reduce on, which runs vLLM's
            custom all-reduce from 43 to 682 tokens, always 2-stage (`tp_allreduce.AllReduceCustom_v1`), and NCCL past it.

On 8x B300 (``--want-cc 10.3 --want-sms 148``, `use_profile`) there is no multicast and the routes are trtllm's and NCCL's: the
fused call to `FUSED_MAX` (341) tokens on FlashInfer's trtllm workspace (`tp_allreduce_trtllm.AllReduceRmsNormTrtllm_v1`, fp32
accumulation, one-shot to 170 tokens), its cluster `tp_allreduce_trtllm.trtllm_grid`'s at the kernel's register regime (`MAX_THREADS`),
which `decide_geometry` reads off the probes screened to tell the clusters and contractions apart; the standalone all-reduce
(`tp_allreduce_trtllm.AllReduceTrtllm_v1`, bf16 accumulation, one-shot to 224 tokens) to 5461 tokens; then NCCL's ring
(`tp_allreduce_ring.AllReduceNcclRing_v1`) at the ring and channels its log names (`nccl_ring_of`), whose probes' runs must be
`tp_allreduce_ring.nccl_ring_layout`'s.  Only the served spawns run; ``--register`` writes the node's record with its ``dispatch`` and
each route's Definition and statics (`trtllm_node_record`).

A fourth set of rank processes runs DeepSeek-V4-Pro's all-reduces (`DSV4_HIDDEN`, plain `tensor_model_parallel_all_reduce`) at
vLLM's defaults: FlashInfer to 36 tokens (one-shot to 9), multimem from 37, with a probe of its own; its verdict is the record's
``h7168``, apart from GLM-5.3's.

This process makes every operand, spawns one GPU process per rank for each set of rank processes (`spawns`), which run vLLM's own
calls on their rank's operands and save their words, and compares those words with the numpy models (`tp_allreduce_check`).  It
writes `<out>/glm53_tp8_allreduce_capture.json`, the property record `glm53_tp8_allreduce_capture` (`records.property_record`), the
probes' words under `<out>/words/`, prints one line per case and then `GLM53-TP8-ALLREDUCE GO` or `NO-GO` with the served
setting, the route prefill takes, its trees and FTZ, each shot's FMA and the h7168 verdict.  The device gate runs first and
nothing else runs when it fails (exit 3).

  gate       driver, cc 9.0, 132 SMs, `WORLD` GPUs of one name (an 8x H200 node), ninja and nvcc on PATH (FlashInfer JIT-builds
             its TRT-LLM all-reduce when a rank first makes its workspace); the NVLink topology is recorded.
  fused      (served) at M in `FUSED_M` (both shots of `mnnvl_shot` and every cluster geometry of `mnnvl_grid`), the special tokens
             and one screened probe call per shot: every call on FlashInfer's "mnnvl" workspace at `mnnvl_shot(M)`, weight_bias 0,
             eps `EPS`, and past `FUSED_MAX` on the all-reduce then the norm module; every rank's normed and residual words against
             `mnnvl_norm_rows` at both contractions of ``sum * rcp(N) + EPS``, which decides `fma` per shot.
  allreduce  (served) `tensor_model_parallel_all_reduce` at M in `AR_M`: the communicator that ran it (`expected_comm`), the
             multimem kernel past `FUSED_MAX`, and every word against `mnnvl_rows` at `shot_of(M)`, `multimem_rows` at the
             probes' trees and FTZ, or past 64 MiB at `NCCL_PROBE_M` `nccl_rows` at the NCCL probes' runs; row 0 holds -0s, a
             cancellation, subnormals, a NaN and order-dependent sums (`ORDER`).
  probe      (served) all-reduces at M in `PROBE_M_AR` of `probe_parts`: at each pair (i, j) of ranks, +B on i, -B on j and
             2^0..2^5 on the six others; the sum is the others the switch adds outside the add that cancels B, so each pair names
             the ranks under its two ranks' lowest common add (`decode_probe`), and the 28 pairs one tree per owner
             (`tree_from_clusters`), at B = 2^40 and 2^100 (an accumulator wider than f32 absorbs only the second).  Its specials
             decide FTZ (a subnormal kept or flushed), and -0, NaN and inf sums are compared with the model like every word.
  again      (served_again) the probes in a second set of rank processes, whose trees must be the first set's.
  nccl_probe (served) NCCL's all-reduces past 64 MiB at M in `NCCL_PROBE_M` of `nccl_probe_parts`, the probe laid out per period
             of the flat tensor: NCCL splits it into runs of elements, each reduced in its own order (a ring's chunk starts at a
             rank of its own), so `decode_runs` reads one tree per period and merges equal neighbours into runs, then every
             word is compared with the runs' adds rounded to bf16 at every hop (`FuncSum`'s ``__hadd2``) and with the same
             trees' f32 adds (an in-switch reduction); each rank logs NCCL's tuning (``NCCL_DEBUG_SUBSYS=INIT,TUNING,GRAPH``:
             its version, rings, trees and NVLS, and per call its algorithm, protocol and channels), read into ``nccl_log``.
             The allreduce phase's NCCL launches at those M are modelled at the runs.  nccl_again (served_again) the same
             probes in the second set of rank processes, whose words must be the first set's.
  switch     (switch) `tensor_model_parallel_all_reduce` at M in `SWITCH_M` against `custom_rows` at `custom_stage`; past 682 the
             launch's NCCL route is recorded, outside the switch's verdict (no Program models it and the workload stays below it).
  h7168      (h7168) `tensor_model_parallel_all_reduce` at M in `DSV4_AR_M` of `DSV4_HIDDEN`-wide tokens, and h7168_probe the
             probe at `DSV4_PROBE_M`, whose trees and FTZ model its multimem words.
  dispatch   per set of rank processes, the communicators vLLM made match its setting: the custom all-reduce on or off and, on,
             its cap (256 KiB beside symmetric memory, else 8 MiB); symmetric memory on or off, 64 MiB; FlashInfer's 0.5 MiB.
  reference  per launch, the plain-integer reference (`verity.circuits.evaluation.evaluate`) of the word Definition the launch
             binds, on sampled tokens or elements, which the model must equal.
  bind       every Definition binds at GLM-5.3's statics (the multimem one at the probes' trees).
  timing     rank 0's median of `REPS` CUDA-event-timed calls, so the switch's cost is each M's time switched over served.

GO needs the gate, the bindings, the served spawns' dispatch, the fused and decode launches and one prefill route: "served" (every
probe's trees one tree per owner, the same in every probe and in both sets of rank processes, FTZ decided, every multimem word
equal), else "switch" (every custom all-reduce word equal, and the switch's dispatch).  Every launch must also run on its expected
path, deterministically, with every rank's words equal and the references equal.  The h7168 verdict needs the same of its own
launches, its probe's trees and FTZ, and its dispatch.  The ``nccl`` verdict, apart from GLM-5.3's too, needs every NCCL probe
decoded whole into runs whose model fits every word, the same words in both sets of rank processes, and every NCCL launch at
those M GO at the runs.  ``coverage`` lists, per setting, hidden size and route, the token counts whose launches were GO: what
`tp_allreduce.CAPTURED` may then cite, with this run's id.

The multimem trees are the node's, not the H200's, so ``--register RECORD.json`` runs only `REGISTER_PHASES` (a few minutes) and
writes the node's record (`node_record`, `tp_allreduce_nodes.check_node_record`) when `register_verdict` holds: its device and
versions, each owner's tree and FTZ, NCCL's fit, tuning and runs past 64 MiB, and the routes its probes showed.  Added to
`tp_allreduce_nodes.NODE_FILE` with its run record, it keys symmetric memory's and NVLS's routes on that node's tree.

    cd adapters/vllm; PY=/workspace/cp/venv312/bin/python  # the H200 pod's venv; PYTHONPATH as verity_vllm/ops/pod_bootstrap.sh sets it
    export CUDA_HOME=TOOLKIT; export PATH=/workspace/cp/venv312/bin:$CUDA_HOME/bin:$PATH  # TOOLKIT: the node's placement entry's
    $PY tests/properties/glm53_tp8_allreduce_capture_gpu.py --out DIR [--scratch DIR] [--quick] [--served workload|custom-off]
        [--only fused,allreduce,probe,again,switch,h7168,h7168_probe,nccl_probe,nccl_again] [--register RECORD.json]
"""
from __future__ import annotations

import argparse
import bisect
import itertools
import json
import multiprocessing
import os
import re
import shutil
import socket
import sys
import tempfile
import traceback
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from verity_vllm.config import RowEngine
from verity_vllm.definitions.numerics import derived_rows as DR
from verity_vllm.definitions.registry import tp_allreduce as T
from verity_vllm.definitions.registry import tp_allreduce_check as K
from verity_vllm.definitions.registry import tp_allreduce_nodes as TN
from verity_vllm.definitions.registry import tp_allreduce_ring as TR
from verity_vllm.definitions.registry import tp_allreduce_trtllm as TT
from verity_vllm.records.property_record import seal as seal_record

from tests.properties import fa2_target_capture_gpu as C
from tests.properties import fa_tap_exactness_gpu as G
from verity.circuits.defs import bind
from verity.circuits.evaluation import evaluate
from verity.circuits.evaluation.batch import type_shape

SCHEMA = "verity-vllm/glm53-tp8-allreduce-capture/v3"
RECORD = "glm53_tp8_allreduce_capture.json"
WORKLOAD = "glm53__fp8__h200__tp8__b1__i256__o32__mixed__greedy__eager"
WORKLOAD_PATH = Path(__file__).resolve().parents[5] / "adapters" / "vllm" / "workloads" / f"{WORKLOAD}.json"
WORLD, HIDDEN, EPS = 8, 6144, 1e-5
#: DeepSeek-V4-Pro's hidden size, whose TP all-reduces (`attn.wo_b`'s, the MoE's) are `tensor_model_parallel_all_reduce`: it calls
#: no `fused_allreduce_rms_norm`
DSV4_HIDDEN = 7168
#: FlashInfer one-shot to 9 tokens, two-shot to 36; the custom all-reduce's 256 KiB cap at 18 / 19 (inside FlashInfer's); multimem
#: from 37 to 2048
DSV4_AR_M = (1, 9, 10, 18, 19, 36, 37, 256, 2048)
QUICK_DSV4_AR_M = (9, 10, 36, 37)
DSV4_PROBE_M = (37,)
FUSED_MAX = T.fused_max_tokens(HIDDEN, WORLD)
FUSED, UNFUSED = "F", "N"
#: shot boundaries at 10 / 11, cluster boundaries at 16 / 17 and 33 / 34, the budget's last token and the first past it
FUSED_M: tuple[int, ...] = (1, 2, 10, 11, 16, 17, 33, 34, 42, 43)
QUICK_FUSED_M: tuple[int, ...] = (1, 11, 17, 43)
#: FlashInfer one-shot to 10 tokens, two-shot to 42 (decode is 1), multimem from 43 (prefill is 256) past the 2048 the eager
#: workload batches to its 64 MiB at 5461, and NCCL past it to the 8192 a larger step batches
AR_M: tuple[int, ...] = (1, 10, 11, 21, 42, 43, 256, 682, 2048, 2049, 4096, 5461, 5462, 8192)
QUICK_AR_M: tuple[int, ...] = (1, 11, 43, 256)
#: the most tokens the capture map's eager workload batches in a step
STEP_TOKENS = 2048
#: the probes' all-reduces: the first multimem M, prefill's and the last before NCCL
PROBE_M_AR = (43, 256, 5461)
#: the NCCL probes' all-reduces: NCCL's first M past symmetric memory's 64 MiB, and `AR_M`'s last
NCCL_PROBE_M: tuple[int, ...] = (5462, 8192)
#: the custom all-reduce's first M past FlashInfer, prefill's, its 8 MiB cap at 682 and NCCL past it
SWITCH_M = (43, 64, 256, 682, 683)
QUICK_SWITCH_M = (43, 256, 683)
#: the fused probe call's M per shot: the most tokens of each
PROBE_M = {1: 10, 2: FUSED_MAX}
#: (name, M, shot): the special tokens at rows 0..2 of a one-shot and a two-shot call
SPECIAL = (("special1", 3, 1), ("special2", 11, 2))
SCALE_LOG2 = (-8.0, 2.0)
SCREEN_CHUNK, SCREEN_MAX = 500, 20_000
#: the row's `engine.env`, and vLLM's defaults for the all-reduce's routes stated
SERVED_ENV = {"VLLM_BATCH_INVARIANT": "0", "VLLM_USE_DEEP_GEMM": "0", "VLLM_ALLREDUCE_USE_SYMM_MEM": "1",
              "VLLM_ALLREDUCE_USE_FLASHINFER": "1"}
SWITCH_ENV = {**SERVED_ENV, "VLLM_ALLREDUCE_USE_SYMM_MEM": "0"}
#: each setting's environment (`tp_allreduce.SETTINGS`); its custom all-reduce is `set_custom_all_reduce`'s, as vLLM's worker sets
#: it from ``disable_custom_all_reduce`` (`vllm/v1/worker/gpu_worker.py:1492`)
SETTING_ENV = {"defaults": SERVED_ENV, "custom-off": SERVED_ENV, "switch": SWITCH_ENV}
#: ``--served``: the workload's setting (`workload_setting`), or "custom-off", what the two GO runs served
SERVED = ("workload", "custom-off")
PHASES: tuple[str, ...] = ("fused", "allreduce", "probe", "again", "switch", "h7168", "h7168_probe", "nccl_probe", "nccl_again")
SPAWN_OF = {"fused": "served", "allreduce": "served", "probe": "served", "again": "served_again", "switch": "switch",
            "h7168": "h7168", "h7168_probe": "h7168", "nccl_probe": "served", "nccl_again": "served_again"}
PROBE_PHASES = ("probe", "again", "h7168_probe")
NCCL_PROBE_PHASES = ("nccl_probe", "nccl_again")
#: ``--register``'s phases: the multimem and NCCL probes in both sets of rank processes, all a node record needs
REGISTER_PHASES: tuple[str, ...] = ("probe", "again", "nccl_probe", "nccl_again")
GLM_SPAWNS = ("served", "served_again", "switch")
#: each rank's NCCL log: its init (version, rings, trees, NVLS), its graph search and each collective's tuning choice
NCCL_LOG_ENV = {"NCCL_DEBUG": "INFO", "NCCL_DEBUG_SUBSYS": "INIT,TUNING,GRAPH"}
#: unset in every rank process: each would change the dispatch this capture states
UNSET = ("NCCL_P2P_DISABLE", "VLLM_CUSTOM_ALLREDUCE_ALGO", "VLLM_FLASHINFER_ALLREDUCE_BACKEND", "VLLM_USE_NCCL_SYMM_MEM",
         "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC")
NEG0, NAN = 0x8000, 0x7FC1
#: rank r's term of a sum whose word depends on the order of its terms: 1 + 2^-8 is a bf16 tie, which six 2^-26 break (to 1 + 2^-7)
#: only when they are added before the 1
ORDER = np.array([0x3F80, 0x3B80, *[0x3280] * 6], np.uint16)
#: the probes: every pair of ranks, B = 2^40 and 2^100, and the six other ranks' 2^0..2^5.  An f32 add absorbs any of their sums
#: (at most 63) into +-B: below B its half ulp is B * 2^-25 = 2^15, so -B + 63 rounds back to -B; an f64 accumulator absorbs them
#: only into 2^100
PAIRS = tuple(itertools.combinations(range(WORLD), 2))
BIG = (0x5380, 0x7180)
SMALL = (0x3F80, 0x4000, 0x4080, 0x4100, 0x4180, 0x4200)
#: a probe's specials after its pairs, each period of an owner's slice: (name, its words on rank r, r + 1 and the others).  "tiny",
#: "halves", "cancel" and "neg_tiny" tell IEEE adds from FTZ ones (`FLUSH`); the others are compared with the model like every word
SPECIALS = (("tiny", 0x0001, 0, 0), ("halves", 0x0040, 0x0040, 0), ("cancel", 0x0081, 0x8080, 0), ("neg_zero", NEG0, NEG0, NEG0),
            ("neg_tiny", 0x8001, NEG0, NEG0), ("nan", NAN, None, None), ("inf_minus_inf", 0x7F80, 0xFF80, None), ("random", None, None, None))
FLUSH = ("tiny", "halves", "cancel", "neg_tiny")
PERIOD = 2 * len(PAIRS) + len(SPECIALS)
WARM, REPS = 3, 20
COMMS = {"fi_ar_comm": "all_reduce", "qr_comm": "quick_all_reduce", "fi_pcie_ipc_ar_comm": "all_reduce",
         "aiter_ar_comm": "custom_all_reduce", "ca_comm": "custom_all_reduce", "symm_mem_comm": "all_reduce", "pynccl_comm": "all_reduce"}
KERNEL = {"ca_comm": "cross_device_reduce_{stage}stage", "symm_mem_comm": "multimem_all_reduce_kernel"}
MODEL = {"fi_ar_comm": "mnnvl", "symm_mem_comm": "multimem", "ca_comm": "custom"}
#: cc 10.3 at 8 ranks on one node without NVSwitch multicast (8x B300 under confidential computing): vLLM's FlashInfer workspace is
#: trtllm's, taking a standalone all-reduce to `FI_MNNVL_ALLREDUCE_MAX_SIZE_MB` (64 MiB - 1 B, 5461 tokens at 6144) and a fused one to
#: `FI_ALLREDUCE_FUSION_MAX_SIZE_MB` (4 MiB, 341 tokens); torch's symmetric memory makes no communicator, the custom all-reduce's 8 MiB
#: lies inside FlashInfer's, and NCCL takes the rest (`use_profile`)
B300_CC, B300_SMS = "10.3", 148
B300_FI_AR_MAX_BYTES = 64 * 1024 * 1024 - 1
B300_FUSED_MAX_BYTES = 4 * 1024 * 1024
#: a trtllm kernel's most threads per CTA, one per regime `TT.trtllm_grid` tells apart at 6144 on 148 SMs (>= 768, 384..767, < 384):
#: its registers are the JIT build's, so the fused words decide it
MAX_THREADS = (1024, 767, 383)
#: the screened fused probe's tokens per pair of (cluster, contraction) models that differ on them
SCREEN_PAIR = 8
#: whether `use_profile` set the B300's dispatch (main process only)
TRTLLM = False


def use_profile(cc: str) -> None:
    """The launches and dispatch the capture expects at compute capability `cc`: cc 9.0's (the module's), or `B300_CC`'s. Only
    this process reads them: what a rank or compare process needs travels in its case or job."""
    global TRTLLM, FUSED_MAX, FUSED_M, QUICK_FUSED_M, AR_M, QUICK_AR_M, PROBE_M, SPECIAL, NCCL_PROBE_M, PHASES, REGISTER_PHASES
    if cc != B300_CC or TRTLLM:
        return
    TRTLLM = True
    FUSED_MAX = B300_FUSED_MAX_BYTES // (HIDDEN * 2)
    # one-shot to 170 tokens and two-shot past (`TT.trtllm_shot`); the clusters' edges at 37 / 38 and 74 / 75 one-shot and 296 / 297
    # two-shot under every regime of `MAX_THREADS`; the budget's last token and the first past it
    FUSED_M = (1, 37, 38, 74, 75, 170, 171, 296, 297, 341, 342)
    QUICK_FUSED_M = (1, 75, 171, 342)
    # one-shot to 224 tokens, two-shot to 5461, NCCL past it to `max_num_batched_tokens`
    AR_M = (1, 224, 225, 256, 2048, 5461, 5462, 8192, 10923, 16384)
    QUICK_AR_M = (1, 225, 5462)
    PROBE_M = {1: 170, 2: FUSED_MAX}
    SPECIAL = (("special1", 3, 1), ("special2", 171, 2))
    NCCL_PROBE_M = (5462, 8192, 16384)
    PHASES = REGISTER_PHASES = ("fused", "allreduce", "nccl_probe", "nccl_again")
    MODEL.update(fi_ar_comm="trtllm", pynccl_comm="ring")


def trtllm_clusters(M: int, shot: int) -> list[int]:
    """The clusters `TT.trtllm_grid` gives a fused call of M tokens under the regimes of `MAX_THREADS`."""
    return sorted({TT.trtllm_grid(M, HIDDEN, shot, B300_SMS, mt)[1] for mt in MAX_THREADS})


def _error(e: BaseException) -> str:
    return "".join(traceback.format_exception_only(type(e), e)).strip()[-600:] + " | " + traceback.format_exc(limit=-3)[-900:]


def tree_str(t) -> str:
    return "none" if t is None else str(t).replace(" ", "")


# ------------------------------------------------------------------------------------------------------------------- dispatch
def expected_path(M: int) -> str:
    return FUSED if M <= FUSED_MAX else UNFUSED


def expected_comm(M: int, setting: str, N: int | None = None) -> str:
    """The communicator `CudaCommunicator.all_reduce` hands M tokens of N bf16 (default `HIDDEN`) to at 8 ranks on cc 9.0, one node
    with NVSwitch, at `setting` (`tp_allreduce.SETTINGS`).  vLLM d9105ea80, `vllm/distributed/device_communicators/`:

    * the order is `cuda_communicator.py:305-377`: NCCL's symmetric memory when FlashInfer's all-reduce would not take the call
      (decided at :306-311; :315-322), off unless ``VLLM_USE_NCCL_SYMM_MEM`` (`vllm/envs.py:2017-2019`, `pynccl_allocator.py:48-50`),
      which every rank unsets (`UNSET`); quick all-reduce (:323-331, ROCm); FlashInfer's PCIe IPC all-reduce (:332-334, off unless
      ``VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC``, `vllm/envs.py:1898-1900`); FlashInfer's all-reduce (:335-339); aiter (:340-348,
      ROCm); the custom all-reduce (:349-357); torch's symmetric memory (:358-362); NCCL (:363-377). On 8 H200s that leaves
      FlashInfer's, the custom all-reduce, torch's symmetric memory and NCCL, in that order;
    * FlashInfer takes ``nbytes <= max_workspace_size`` and ``M <= max_workspace_size // (N * 2)`` (`flashinfer_all_reduce.py:441-450`),
      0.5 MiB at 8 ranks on sm_90 (`vllm/compilation/passes/fusion/allreduce_rms_fusion.py:104-109`; `all_reduce_utils.py:87-92`
      tunes no sm_90 size), and its workspace's buffer check (:467-472) admitted every M to 42 at 6144 in the GO runs: 42 tokens
      at 6144, 36 at 7168;
    * the custom all-reduce, on unless ``disable_custom_all_reduce`` (`vllm/config/parallel.py:214`, false;
      `vllm/v1/worker/gpu_worker.py:1492`; `cuda_communicator.py:58-60, 141-149`), takes ``nbytes < max_size``
      (`custom_all_reduce.py:405-420`), 8 MiB (:125) cut to ``CUSTOM_ALL_REDUCE_MAX_SIZES["9.0"][8]`` = 256 KiB when symmetric memory
      is on (:206-220, `all_reduce_utils.py:31-37`): 21 tokens at 6144, 18 at 7168, which FlashInfer has already taken, so it takes
      none at "defaults"; under "switch" it runs to 682 tokens at 6144. Its all-gather and reduce-scatter (:379-389) serve only
      sequence-parallel MoE (`vllm/models/common/ops/sequence_parallel.py:15-39`), which needs expert parallelism and DP > 1
      (`vllm/config/parallel.py:706-721`), and `all_gather` and `reduce_scatter` (:391-452) are NCCL's, so at TP 8 turning it on
      reroutes nothing else;
    * torch's symmetric memory, on unless ``VLLM_ALLREDUCE_USE_SYMM_MEM=0`` (`vllm/envs.py:1888-1890`), takes ``nbytes <= 64 MiB``
      (`symm_mem.py:117-125`, `all_reduce_utils.py:58-63`), multimem at 8 ranks on cc 9.0 (`symm_mem.py:26-31, 143-150`): 5461
      tokens at 6144, 4681 at 7168;
    * NCCL past those."""
    N = HIDDEN if N is None else N
    custom, symm = T.SETTINGS[setting]
    nbytes = M * N * 2
    if TRTLLM:
        if nbytes <= B300_FI_AR_MAX_BYTES:
            return "fi_ar_comm"
        return "ca_comm" if custom and nbytes < T.CUSTOM_MAX_BYTES else "pynccl_comm"
    if T.fused_max_tokens(N, WORLD) >= M:
        return "fi_ar_comm"
    if custom and nbytes < (T.CUSTOM_SYMM_MAX_BYTES if symm else T.CUSTOM_MAX_BYTES):
        return "ca_comm"
    if symm and nbytes <= T.SYMM_MEM_MAX_BYTES:
        return "symm_mem_comm"
    return "pynccl_comm"


def shot_of(M: int, N: int | None = None, *, fused: bool = False) -> int:
    N = HIDDEN if N is None else N
    return TT.trtllm_shot(M, N, WORLD, fused=fused) if TRTLLM else T.mnnvl_shot(M, N, WORLD)


def stage_of(M: int, N: int | None = None) -> int:
    return T.custom_stage(WORLD, M * (HIDDEN if N is None else N) * 2)


def workload_setting(path: Path | None = None) -> dict[str, Any]:
    """The served engine's setting from the row's ``engine.args``: "custom-off" when it sets
    ``disable_custom_all_reduce`` true, else "defaults", vLLM's own default being false (`vllm/config/parallel.py:214`) for a
    workload that states none; with what it read."""
    path = WORKLOAD_PATH if path is None else path
    if not path.is_file():
        return {"setting": "defaults", "disable_custom_all_reduce": None, "source": f"vLLM's default: no {path.name}"}
    v = RowEngine.of(json.loads(path.read_text())).args.get("disable_custom_all_reduce")
    if v is not None and not isinstance(v, bool):
        raise ValueError(f"{path.name}: disable_custom_all_reduce={v!r}, not a bool")
    return {"setting": "custom-off" if v else "defaults", "disable_custom_all_reduce": v,
            "source": path.name if v is not None else f"vLLM's default: {path.name} states none"}


def spawns(served: str) -> dict[str, dict[str, Any]]:
    """Each set of rank processes: its setting (`tp_allreduce.SETTINGS`), its calls' hidden size, its custom all-reduce and
    symmetric memory, and its environment.  "served" and "served_again" run `served`, "switch" turns symmetric memory off, and
    "h7168" runs `DSV4_HIDDEN` at vLLM's defaults in processes of its own, since FlashInfer fixes a process's token budget at its
    first all-reduce (`flashinfer_all_reduce.py:445-447`)."""
    named = {"served": (served, HIDDEN), "served_again": (served, HIDDEN), "switch": ("switch", HIDDEN),
             "h7168": ("defaults", DSV4_HIDDEN)}
    return {k: {"setting": s, "H": h, "custom_all_reduce": T.SETTINGS[s][0], "symm_mem": T.SETTINGS[s][1], "env": SETTING_ENV[s]}
            for k, (s, h) in named.items()}


# ------------------------------------------------------------------------------------------------------------------ operands
def _bf16(rng, shape, scale) -> np.ndarray:
    f = rng.standard_normal(shape).astype(np.float32) * np.asarray(scale, np.float32)
    return DR.f2fp_bf16(f.view(np.uint32))


def tokens(rng, M: int, N: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(WORLD, M, N) partials and (M, N) residuals (N `HIDDEN` by default): each token randn at a scale of 2^U(`SCALE_LOG2`),
    split over the ranks."""
    N = HIDDEN if N is None else N
    s = np.exp2(rng.uniform(*SCALE_LOG2, size=(M, 1))).astype(np.float32)
    return _bf16(rng, (WORLD, M, N), s / np.float32(np.sqrt(WORLD))), _bf16(rng, (M, N), s)


def weight(rng) -> np.ndarray:
    return DR.f2fp_bf16((1 + 0.25 * rng.standard_normal(HIDDEN).astype(np.float32)).view(np.uint32))


def _subnormals(rng, shape) -> np.ndarray:
    return (rng.integers(1, 0x80, size=shape) | (rng.integers(0, 2, size=shape) << 15)).astype(np.uint16)


def special_tokens(rng, parts: np.ndarray, res: np.ndarray) -> None:
    """Rows 0..2 of a fused call: every partial and the residual -0 (Lamport's empty mark, which FlashInfer sanitizes to +0); a
    sum of the smallest normal and minus a hair more, which FADD.FTZ flushes to -0 (one-shot keeps it, two-shot's add onto +0 does
    not), beside a -0 residual, then subnormal partials and `ORDER` and its reverse (1 and 1 + 2^-7 in ascending rank order);
    and a NaN partial."""
    parts[:, 0], res[0] = NEG0, NEG0
    parts[:, 1, :64], res[1, :64] = 0, NEG0
    parts[6, 1, :64], parts[7, 1, :64] = 0x0080, 0x8081
    parts[:, 1, 64:128] = _subnormals(rng, (WORLD, 64))
    parts[:, 1, 128], parts[:, 1, 129], res[1, 128:130] = ORDER, ORDER[::-1], NEG0
    parts[3, 2, 5] = NAN


def order_elements(size: int) -> list[int]:
    """Where an all-reduce of `size` elements holds `ORDER` and its reverse: the first two elements of each 2-stage owner's run
    (`custom_owners`), past row 0's specials in rank 0's run."""
    return sorted({lo + (32 if lo == 0 else 0) + i for lo, _, _ in T.custom_owners(WORLD, size, 2) for i in (0, 1)})


def special_elements(rng, parts: np.ndarray) -> None:
    """Row 0 of an all-reduce: -0 on every rank (IEEE keeps -0), x and -x on ranks 0 and 1 (+0), subnormals (kept), a NaN; and
    `ORDER` and its reverse at `order_elements`, whose words tell the owners' orders, so the two kernels', apart."""
    parts[:, 0, :8] = NEG0
    parts[:, 0, 8:16] = 0
    parts[0, 0, 8:16] = _bf16(rng, (8,), 1.0)
    parts[1, 0, 8:16] = parts[0, 0, 8:16] ^ np.uint16(0x8000)
    parts[:, 0, 16:24] = _subnormals(rng, (WORLD, 8))
    parts[2, 0, 24] = NAN
    flat = parts.reshape(WORLD, -1)
    for i, e in enumerate(order_elements(flat.shape[1])):
        flat[:, e] = ORDER[::-1] if i % 2 else ORDER


def probe_slots(size: int, owners=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per element of a probe of `size`: its owner (`owners`, default `multimem_owners`), its slot (its index in the owner's slice
    mod `PERIOD`: a pair at slot f * 28 + p for family f and PAIRS[p], else a special) and its period's first rank (each period
    moves the specials one rank on)."""
    owner: np.ndarray = np.zeros(size, np.int64)
    slot: np.ndarray = np.zeros(size, np.int64)
    rot: np.ndarray = np.zeros(size, np.int64)
    for lo, hi, o in T.multimem_owners(WORLD, size) if owners is None else owners:
        local = np.arange(hi - lo)
        owner[lo:hi], slot[lo:hi], rot[lo:hi] = o, local % PERIOD, (local // PERIOD) % WORLD
    return owner, slot, rot


def probe_parts(rng, size: int, owners=None) -> np.ndarray:
    """(WORLD, size) partials of a probe: at each pair slot, B (`BIG`) on rank i, -B on rank j and `SMALL` on the others in
    ascending rank order; at each special slot its words (`SPECIALS`) on the period's first rank, the next, and the others (None:
    random normals)."""
    _, slot, rot = probe_slots(size, owners)
    parts: np.ndarray = np.zeros((WORLD, size), np.uint16)
    for f, big in enumerate(BIG):
        for p, (i, j) in enumerate(PAIRS):
            at = np.flatnonzero(slot == f * len(PAIRS) + p)
            parts[i, at], parts[j, at] = big, big | 0x8000
            for b, r in enumerate(r for r in range(WORLD) if r not in (i, j)):
                parts[r, at] = SMALL[b]
    for s, (_, first, second, rest) in enumerate(SPECIALS):
        at = np.flatnonzero(slot == 2 * len(PAIRS) + s)
        r0, r1 = rot[at], (rot[at] + 1) % WORLD
        parts[:, at] = _bf16(rng, (WORLD, at.size), 1.0) if rest is None else rest
        if first is not None:
            parts[r0, at] = first
        if second is not None:
            parts[r1, at] = second
    return parts


def nccl_probe_parts(rng, size: int) -> np.ndarray:
    """`probe_parts` with the periods running over the flat tensor (one owner), so every `PERIOD` elements from 0 name a tree
    whatever runs NCCL splits it into."""
    return probe_parts(rng, size, [(0, size, 0)])


def custom_sample(size: int) -> list[int]:
    """The elements of an all-reduce the reference checks: row 0's specials, the order elements, the middle and the last."""
    return sorted({0, 5, 8, 16, 24, size // 2 + 3, size - 1, *order_elements(size)})


def multimem_sample(size: int) -> list[int]:
    """`custom_sample` and each owner's first, second, middle and last elements, and its slice's first period of specials."""
    owned = {e for lo, hi, _ in T.multimem_owners(WORLD, size) for e in (lo, lo + 1, (lo + hi) // 2, hi - 1)}
    specials = {lo + 2 * len(PAIRS) + s for lo, hi, _ in T.multimem_owners(WORLD, size) for s in range(len(SPECIALS))
                if lo + PERIOD <= hi}
    return sorted(e for e in owned | specials | set(custom_sample(size)) if 0 <= e < size)


def reference_rows(M: int) -> list[int]:
    """The tokens of a fused call the reference checks: the specials' rows 0 and 1 and the last."""
    return sorted({0, min(1, M - 1), M - 1})


def probe_tokens(rng, M: int, shot: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """M tokens screened on the models at the call's geometry so that each one's normed words differ between the two
    contractions (random tokens past `SCREEN_MAX` candidates if too few do), and the call's weight.  None differ when HIDDEN is
    a power of two: rcp(N) and the product are then exact."""
    if TRTLLM:
        return _trtllm_probe_tokens(rng, M, shot)
    _, cluster = T.mnnvl_grid(M, HIDDEN, T.UNSTATED_NODE[0][1])
    w = weight(rng)
    got_p, got_r, found, tried = [], [], 0, 0
    while found < M and tried < SCREEN_MAX:
        p, r = tokens(rng, SCREEN_CHUNK)
        a, b = (K.mnnvl_norm_rows(p, r, w, shot, cluster, EPS, f)[0] for f in (False, True))
        idx = np.flatnonzero((a != b).any(axis=1))[:M - found]
        got_p.append(p[:, idx])
        got_r.append(r[idx])
        found, tried = found + idx.size, tried + SCREEN_CHUNK
    if found < M:
        p, r = tokens(rng, M - found)
        got_p.append(p)
        got_r.append(r)
    return np.concatenate(got_p, axis=1), np.concatenate(got_r), w, {"found": found, "screened": tried}


def _trtllm_probe_tokens(rng, M: int, shot: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """M tokens of which, for every pair of the trtllm norm's models at the call's candidate clusters (`trtllm_clusters`) and both
    contractions, `SCREEN_PAIR` give different normed words (random tokens past `SCREEN_MAX` candidates, or once every pair has
    its own), each pick the token telling the most pairs still short apart, and the call's weight: a cluster changes only the sum
    of squares' association, which random tokens rarely show."""
    variants = [(c, f) for c in trtllm_clusters(M, shot) for f in (False, True)]
    pairs = list(itertools.combinations(range(len(variants)), 2))
    need = np.full(len(pairs), SCREEN_PAIR if pairs else 0)
    w = weight(rng)
    got_p, got_r, found, tried = [], [], 0, 0
    while found < M and tried < SCREEN_MAX and need.any():
        p, r = tokens(rng, SCREEN_CHUNK)
        normed = [K.trtllm_norm_rows(p, r, w, shot, c, EPS, f)[0] for c, f in variants]
        tells = np.stack([(normed[a] != normed[b]).any(axis=1) for a, b in pairs], axis=1)
        idx: list[int] = []
        while found + len(idx) < M:
            score = tells.astype(np.int64) @ (need > 0)
            t = int(score.argmax())
            if score[t] == 0:
                break
            idx.append(t)
            need = np.maximum(need - tells[t], 0)
            tells[t] = False
        got_p.append(p[:, idx])
        got_r.append(r[idx])
        found, tried = found + len(idx), tried + SCREEN_CHUNK
    if found < M:
        p, r = tokens(rng, M - found)
        got_p.append(p)
        got_r.append(r)
    short = {f"{variants[a]}~{variants[b]}": int(n) for (a, b), n in zip(pairs, need) if n}
    return np.concatenate(got_p, axis=1), np.concatenate(got_r), w, {"found": found, "screened": tried, "pairs_short": short}


def expect(phase: str, M: int, setting: str, N: int | None = None) -> dict[str, Any]:
    """What a launch of M tokens of N runs at `setting`: a fused call's path (and on FlashInfer's, its shot and cluster), an
    all-reduce's communicator, and its shot or custom stage."""
    N = HIDDEN if N is None else N
    if phase != "fused":
        comm = expected_comm(M, setting, N)
        return {"comm": comm, "shot": shot_of(M, N) if comm == "fi_ar_comm" else None,
                "stage": stage_of(M, N) if comm == "ca_comm" else None}
    if expected_path(M) == UNFUSED:
        return {"path": UNFUSED}
    if TRTLLM:
        return {"path": FUSED, "shot": shot_of(M, fused=True), "cluster": None}
    return {"path": FUSED, "shot": shot_of(M), "cluster": T.mnnvl_grid(M, HIDDEN, T.UNSTATED_NODE[0][1])[1]}


def cases(quick: bool, only: set[str], spawns_: dict[str, dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Every launch of the phases in `only`, each with its spawn's setting and hidden size (`spawns_`, default `spawns` serving
    vLLM's defaults); the seeds of the GLM-5.3 phases come first, so they are the same whatever runs past them."""
    spawns_ = spawns("defaults") if spawns_ is None else spawns_
    out: list[dict[str, Any]] = []
    if "fused" in only:
        out += [{"phase": "fused", "case": f"M{M}", "M": M} for M in (QUICK_FUSED_M if quick else FUSED_M)]
        out += [{"phase": "fused", "case": name, "M": M} for name, M, _ in SPECIAL]
        out += [{"phase": "fused", "case": f"probe{s}", "M": M} for s, M in PROBE_M.items()]
    if "allreduce" in only:
        out += [{"phase": "allreduce", "case": f"M{M}", "M": M} for M in (QUICK_AR_M if quick else AR_M)]
    for phase in ("probe", "again"):
        if phase in only:
            out += [{"phase": phase, "case": f"M{M}", "M": M} for M in PROBE_M_AR]
    if "switch" in only:
        out += [{"phase": "switch", "case": f"M{M}", "M": M} for M in (QUICK_SWITCH_M if quick else SWITCH_M)]
    if "h7168" in only:
        out += [{"phase": "h7168", "case": f"M{M}", "M": M} for M in (QUICK_DSV4_AR_M if quick else DSV4_AR_M)]
    if "h7168_probe" in only:
        out += [{"phase": "h7168_probe", "case": f"M{M}", "M": M} for M in DSV4_PROBE_M]
    for phase in NCCL_PROBE_PHASES:
        if phase in only:
            out += [{"phase": phase, "case": f"M{M}", "M": M} for M in NCCL_PROBE_M]
    for i, c in enumerate(out):
        s = spawns_[SPAWN_OF[c["phase"]]]
        c.update(key=f"{c['phase']}/{c['case']}", seed=9000 + i, spawn=SPAWN_OF[c["phase"]], setting=s["setting"], H=s["H"],
                 **expect(c["phase"], c["M"], s["setting"], s["H"]))
    for first, again in (("probe", "again"), ("nccl_probe", "nccl_again")):
        seed = {c["M"]: c["seed"] for c in out if c["phase"] == first}
        for c in out:
            if c["phase"] == again:
                c["seed"] = seed.get(c["M"], c["seed"])
    return out


def make_operands(work: Path, case: dict[str, Any]) -> dict[str, Any]:
    """The case's operands, saved under `work` (bf16 words): partials, and for a fused call the residuals and the norm's weight."""
    rng = np.random.default_rng(case["seed"])
    M, N = case["M"], case["H"]
    info: dict[str, Any] = {}
    if case["phase"] in PROBE_PHASES:
        arrays = {"parts": probe_parts(rng, M * N).reshape(WORLD, M, N)}
    elif case["phase"] in NCCL_PROBE_PHASES:
        arrays = {"parts": nccl_probe_parts(rng, M * N).reshape(WORLD, M, N)}
    elif case["phase"] != "fused":
        parts, _ = tokens(rng, M, N)
        special_elements(rng, parts)
        arrays = {"parts": parts}
    else:
        if case["case"].startswith("probe"):
            parts, res, w, info = probe_tokens(rng, M, case["shot"])
        else:
            (parts, res), w = tokens(rng, M), weight(rng)
            if case["case"].startswith("special"):
                special_tokens(rng, parts, res)
        arrays = {"parts": parts, "res": res, "w": w}
    d = work / "operands" / case["key"].replace("/", "_")
    d.mkdir(parents=True, exist_ok=True)
    paths = {}
    for k, a in arrays.items():
        np.save(d / f"{k}.npy", np.ascontiguousarray(a, dtype=np.uint16))
        paths[k] = str(d / f"{k}.npy")
    return {"ops": paths, **({"screen": info} if info else {})}


def _load(paths: dict[str, str]) -> dict[str, np.ndarray]:
    return {k: np.load(p, mmap_mode="r") for k, p in paths.items()}


# ------------------------------------------------------------------------------------------------------------- the probes' trees
def _value(words: np.ndarray) -> np.ndarray:
    return (np.asarray(words, np.uint32) << 16).view(np.float32)


def lca_leaves(t, i: int, j: int) -> frozenset[int]:
    return min((c for c in T.tree_clusters(t) if i in c and j in c), key=len)


def decode_probe(out: np.ndarray, size: int) -> dict[str, Any]:
    """Each owner's tree from a probe's output words (WORLD..., `size` of them): per family and pair, the clusters its elements
    name (the pair and the others whose 2^b the sum lacks); a tree when every pair names one cluster at both families, the
    clusters make a binary tree (`tree_from_clusters`) and each pair's is its two ranks' lowest common add."""
    out = np.asarray(out, np.uint16).reshape(-1)
    owners: dict[str, Any] = {}
    for lo, hi, o in T.multimem_owners(WORLD, size):
        mine = out[lo:hi]
        slot: np.ndarray = np.arange(hi - lo) % PERIOD
        fams = []
        bad: dict[str, list[int]] = {}
        for f in range(len(BIG)):
            named: dict[tuple[int, int], set[frozenset[int]]] = {}
            for p, (i, j) in enumerate(PAIRS):
                words = np.unique(mine[slot == f * len(PAIRS) + p])
                others = [r for r in range(WORLD) if r not in (i, j)]
                named[(i, j)] = set()
                for w in words.tolist():
                    v = float(_value(np.array([w]))[0])
                    if not (v.is_integer() and 0 <= v < 1 << len(SMALL)):
                        bad.setdefault(f"{f}:{i},{j}", []).append(int(w))
                        continue
                    lost = {others[b] for b in range(len(SMALL)) if not int(v) >> b & 1}
                    named[(i, j)].add(frozenset({i, j} | lost))
            fams.append(named)
        one = all(len(s) == 1 for named in fams for s in named.values()) and not bad
        agree = one and fams[0] == fams[1]
        tree = None
        if agree:
            tree = T.tree_from_clusters({next(iter(s)) for s in fams[0].values()}, WORLD)
            if tree is not None and any(lca_leaves(tree, i, j) != next(iter(s)) for (i, j), s in fams[0].items()):
                tree = None
        owners[str(o)] = {"tree": tree, "one_cluster_per_pair": one, "families_agree": agree, "bad_words": bad,
                          "absorbing": [any(len(c) > 2 for s in named.values() for c in s) for named in fams],
                          "clusters": [{f"{i},{j}": sorted(sorted(c) for c in s) for (i, j), s in named.items()} for named in fams]}
    trees = [owners.get(str(o), {}).get("tree") for o in range(WORLD)]
    return {"owners": owners, "trees": trees if all(t is not None for t in trees) else None}


def decide_ftz(out: np.ndarray, parts: np.ndarray) -> dict[str, Any]:
    """FTZ from a probe's flush specials (`FLUSH`), whose sums no order changes: the one of IEEE and FTZ adds whose words every one
    equals, and what each special's words were."""
    out = np.asarray(out, np.uint16).reshape(-1)
    parts = np.asarray(parts, np.uint16).reshape(WORLD, -1)
    _, slot, _ = probe_slots(out.size)
    names = [n for n, *_ in SPECIALS]
    at = np.flatnonzero(np.isin(slot, [2 * len(PAIRS) + names.index(n) for n in FLUSH]))
    chain = T.chain(WORLD)
    fits = [f for f in (False, True) if (DR.f2fp_bf16(K.tree_sum(parts[:, at], chain, f)) == out[at]).all()]
    seen = {n: sorted({int(w) for w in out[slot == 2 * len(PAIRS) + names.index(n)].tolist()}) for n in FLUSH}
    return {"ftz": fits[0] if len(fits) == 1 else None, "fits": fits, "words": seen}


#: NCCL's models, tried in this order: its `FuncSum` on bf16 (``__hadd2``, a bf16 rounding at every hop), else f32 adds rounded
#: once, IEEE or FTZ (an in-switch reduction)
NCCL_FITS = ("bf16", "f32", "f32_ftz")


def _period_tree(words: np.ndarray):
    """The tree one period's pair words (its first ``2 * len(PAIRS)``, in `probe_parts`' order) name: each pair's cluster at both
    families, the families agreeing, and a binary tree of the clusters in which each is its pair's lowest common add; else None."""
    vals = _value(np.asarray(words, np.uint16))
    named = []
    for f in range(len(BIG)):
        cl = {}
        for p, (i, j) in enumerate(PAIRS):
            v = float(vals[f * len(PAIRS) + p])
            if not (v.is_integer() and 0 <= v < 1 << len(SMALL)):
                return None
            others = [r for r in range(WORLD) if r not in (i, j)]
            cl[(i, j)] = frozenset({i, j} | {others[b] for b in range(len(SMALL)) if not int(v) >> b & 1})
        named.append(cl)
    if named[0] != named[1]:
        return None
    tree = T.tree_from_clusters(set(named[0].values()), WORLD)
    if tree is None or any(lca_leaves(tree, i, j) != c for (i, j), c in named[0].items()):
        return None
    return tree


def chain_of(tree) -> tuple[int, ...] | None:
    """`tree` as NCCL's CHAIN (`AllReduceNcclTreeCoordinate_v1`'s, root first) when it adds one rank at a time: the rank added last
    first.  None for any other tree."""
    order = []
    while not isinstance(tree, int):
        a, b = tree
        if isinstance(b, int):
            order.append(b)
            tree = a
        elif isinstance(a, int):
            order.append(a)
            tree = b
        else:
            return None
    return (*order, tree)


def decode_runs(out: np.ndarray, size: int) -> dict[str, Any]:
    """NCCL's reduction order per element from an NCCL probe's output words (`nccl_probe_parts`): each period's tree
    (`_period_tree`), equal neighbours merged into runs [lo, hi) of tree ``trees[t]``, and each tree's chain (`chain_of`).  The
    elements of a period that names no tree (a run's edge inside it, or words no tree of adds makes) are a run of t = -1, counted
    in ``undecoded``."""
    out = np.asarray(out, np.uint16).reshape(-1)[:size]
    n, pairs = size // PERIOD, 2 * len(PAIRS)
    trees: list = []
    per: np.ndarray = np.empty(0, np.int64)
    if n:
        sig = np.ascontiguousarray(out[: n * PERIOD].reshape(n, PERIOD)[:, :pairs])
        keys, inv = np.unique(sig.view(np.dtype((np.void, 2 * pairs))).reshape(-1), return_inverse=True)
        index = []
        for k in keys:
            t = _period_tree(np.frombuffer(k.tobytes(), np.uint16))
            if t is not None and t not in trees:
                trees.append(t)
            index.append(-1 if t is None else trees.index(t))
        per = np.asarray(index, np.int64)[np.asarray(inv).reshape(-1)]
    edges: np.ndarray = np.flatnonzero(np.diff(per)) + 1
    runs = [[int(s) * PERIOD, int(e) * PERIOD, int(per[s])] for s, e in zip(np.r_[0, edges], np.r_[edges, n]) if e > s]
    if n * PERIOD < size:
        runs.append([n * PERIOD, size, -1])
    return {"trees": trees, "chains": [chain_of(t) for t in trees], "runs": runs,
            "undecoded": sum(hi - lo for lo, hi, t in runs if t < 0)}


def run_index(dec: dict[str, Any], size: int) -> np.ndarray:
    """Per element, the index of its run's tree in ``dec["trees"]`` (-1: undecoded)."""
    tix: np.ndarray = np.full(size, -1, np.int64)
    for lo, hi, t in dec["runs"]:
        tix[lo:hi] = t
    return tix


def bf16_tree(cols: np.ndarray, tree) -> np.ndarray:
    """`tree`'s adds over the (WORLD, ...) bf16 words `cols`, each rounded to bf16 (``__hadd2``)."""
    if isinstance(tree, int):
        return np.asarray(cols[tree], np.uint16)
    return K.hadd_bf16(bf16_tree(cols, tree[0]), bf16_tree(cols, tree[1]))


def nccl_rows(parts: np.ndarray, dec: dict[str, Any], fit: str = "bf16") -> np.ndarray:
    """NCCL's all-reduce of (WORLD, SIZE) bf16 words at the decoded runs `dec`, each element by its run's tree: its adds rounded to
    bf16 at every hop ("bf16"; along a chain, `AllReduceNcclTreeCoordinate_v1`) or f32 adds rounded once, IEEE or FTZ ("f32",
    "f32_ftz"; `AllReduceMultimemCoordinate_v1`); 0 where no run decoded."""
    parts = np.asarray(parts, np.uint16)
    out = np.zeros(parts.shape[1], np.uint16)
    tix = run_index(dec, parts.shape[1])
    for t, tree in enumerate(dec["trees"]):
        at = np.flatnonzero(tix == t)
        if at.size:
            cols = parts[:, at]
            out[at] = bf16_tree(cols, tree) if fit == "bf16" else DR.f2fp_bf16(K.tree_sum(cols, tree, fit == "f32_ftz"))
    return out


def nccl_fit(out: np.ndarray, parts: np.ndarray, dec: dict[str, Any]) -> dict[str, Any]:
    """The first model of `NCCL_FITS` every decoded word equals (``model``; None when none does or nothing decoded), and how many
    words each model tried differs on, with its first."""
    out = np.asarray(out, np.uint16).reshape(-1)
    parts = np.asarray(parts, np.uint16).reshape(WORLD, -1)
    known = run_index(dec, out.size) >= 0
    fit: dict[str, int] = {}
    first: dict[str, Any] = {}
    for m in NCCL_FITS:
        want = nccl_rows(parts, dec, m)
        bad = (want != out) & known
        fit[m], first[m] = int(bad.sum()), _first(bad, want, out, m)
        if not fit[m]:
            break
    model = next((m for m, n in fit.items() if n == 0), None)
    return {"fit": fit, "first_mismatch": first, "model": model if known.any() else None}


# --------------------------------------------------------------------------------------------------------------- rank process
def _tensor(a: np.ndarray):
    import torch

    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.uint16).view(np.int16)).view(torch.bfloat16).cuda()


def _u16(t) -> np.ndarray:
    import torch

    return t.contiguous().view(torch.int16).cpu().numpy().view(np.uint16)


def _same(a, b) -> bool:
    import torch

    return bool(torch.equal(a.view(torch.int16), b.view(torch.int16)))


def _time_us(fn) -> float:
    """The median of `REPS` calls of `fn`, each timed by CUDA events, after `WARM` untimed ones; every rank makes the same calls."""
    import torch

    for _ in range(WARM):
        fn()
    times = []
    for _ in range(REPS):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b) * 1000.0)
    return float(np.median(times))


def _kernels(fn) -> list[str] | dict[str, str]:
    """The CUDA kernels one call of `fn` runs, by the profiler's names."""
    import torch

    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
        return sorted({e.name for e in prof.events() if str(getattr(e, "device_type", "")).endswith("CUDA")})
    except Exception as e:  # noqa: BLE001
        return {"error": _error(e)}


#: FlashInfer `AllReduceFusionPattern.kARResidualRMSNorm`
FI_RESIDUAL_RMSNORM = 1


def trtllm_call(kw: dict[str, Any]) -> dict[str, Any]:
    """What one `trtllm_allreduce_fusion` call runs: its pattern, its strategy (`use_oneshot`, or FlashInfer's own pick when None),
    fp32 accumulation, weight bias and eps."""
    from flashinfer.comm import trtllm_ar

    one = kw["use_oneshot"]
    if one is None:
        one = trtllm_ar._should_use_oneshot(kw["token_num"], kw["hidden_dim"], kw["allreduce_in"].dtype, kw["world_size"])
    return {"pattern": int(kw["pattern_code"]), "shot": 1 if one else 2, "fp32_acc": bool(kw["fp32_acc"]),
            "weight_bias": kw.get("weight_bias"), "epsilon": kw.get("rms_eps")}


class TrtllmTap:
    """Records every call of FlashInfer's trtllm all-reduce (`trtllm_call`)."""

    def __enter__(self):
        import flashinfer.comm.allreduce as FA

        self.calls: list[dict[str, Any]] = []
        self.inner = FA.trtllm_allreduce_fusion

        def tap(*a, **kw):
            self.calls.append(trtllm_call(kw))
            return self.inner(*a, **kw)

        FA.trtllm_allreduce_fusion = tap
        return self

    def __exit__(self, *exc):
        import flashinfer.comm.allreduce as FA

        FA.trtllm_allreduce_fusion = self.inner


class FusedTap:
    """Records each `fused_allreduce_rms_norm` call's path: `_can_use_flashinfer`'s answer, then either FlashInfer's fused call (on
    the MNNVL backend its workspace backend, the strategy it resolves, weight_bias and eps; on trtllm's `trtllm_call`) or the
    module's all-reduce (the norm-module path)."""

    def __enter__(self):
        import flashinfer.comm.allreduce as FA
        from flashinfer.comm.trtllm_mnnvl_ar import MNNVLAllreduceFusionStrategy as S
        from vllm.models.common.ops import fused_allreduce_rms_norm as FAR

        self.calls: list[dict[str, Any]] = []
        self.saved: list[tuple[Any, ...]] = [(FAR, "_can_use_flashinfer"), (FAR, "tensor_model_parallel_all_reduce"),
                                             (FA, "trtllm_mnnvl_fused_allreduce_add_rmsnorm"), (FA, "trtllm_allreduce_fusion")]
        self.saved = [(m, n, getattr(m, n)) for m, n in self.saved]
        can_use, reduce, mnnvl, trtllm = (f for _, _, f in self.saved)

        def tap_can_use(h, tp):
            ok, most = can_use(h, tp)
            self.calls.append({"M": int(h.shape[0]), "can_use": bool(ok), "max_token_num": int(most), "path": "?"})
            return ok, most

        def tap_reduce(x):
            self.calls[-1]["path"] = UNFUSED
            return reduce(x)

        def tap_mnnvl(*args, **kw):
            ws, x, st = kw["workspace"], kw["input"], kw.get("strategy", S.AUTO)
            if st == S.AUTO:
                st = S.select_strategy(ws.tp_size, x.shape[0], x.shape[1], x.dtype)
            self.calls[-1].update(path=FUSED, backend=ws.backend, shot=1 if st == S.ONESHOT else 2, weight_bias=kw.get("weight_bias"),
                                  epsilon=kw.get("epsilon"))
            return mnnvl(*args, **kw)

        def tap_trtllm(*args, **kw):
            call = trtllm_call(kw)
            if call["pattern"] == FI_RESIDUAL_RMSNORM:
                self.calls[-1].update(path=FUSED, backend="trtllm", **{k: v for k, v in call.items() if k != "pattern"})
            return trtllm(*args, **kw)

        for (m, n, _), f in zip(self.saved, (tap_can_use, tap_reduce, tap_mnnvl, tap_trtllm)):
            setattr(m, n, f)
        return self

    def __exit__(self, *exc):
        for m, n, f in self.saved:
            setattr(m, n, f)


class CommTap:
    """Records which of the TP group's device communicators returned each all-reduce's output (`COMMS`)."""

    def __enter__(self):
        from vllm.distributed.parallel_state import get_tp_group

        dc = get_tp_group().device_communicator
        self.seen: list[str] = []
        self.objs = []
        for attr, meth in COMMS.items():
            o = getattr(dc, attr, None)
            if o is None or not hasattr(o, meth):
                continue

            def tap(*a, _inner=getattr(o, meth), _name=attr, **k):
                out = _inner(*a, **k)
                if out is not None:
                    self.seen.append(_name)
                return out

            setattr(o, meth, tap)
            self.objs.append((o, meth))
        return self

    def __exit__(self, *exc):
        for o, meth in self.objs:
            o.__dict__.pop(meth, None)


def communicators() -> dict[str, Any]:
    from vllm.distributed import parallel_state as PS

    dc = PS.get_tp_group().device_communicator
    out: dict[str, Any] = {a: getattr(dc, a, None) is not None and not getattr(getattr(dc, a, None), "disabled", False) for a in COMMS}
    out["custom_all_reduce_enabled"] = getattr(PS, "_ENABLE_CUSTOM_ALL_REDUCE", None)
    for attr, fields in (("ca_comm", ("max_size", "fully_connected")), ("symm_mem_comm", ("max_size", "world_size")),
                         ("fi_ar_comm", ("max_workspace_size", "max_num_tokens"))):
        o = getattr(dc, attr, None)
        if o is not None:
            out.update({f"{attr}.{f}": getattr(o, f, None) for f in fields})
    return out


def fused_case(rank: int, case: dict[str, Any]) -> dict[str, Any]:
    import torch
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.models.common.ops import fused_allreduce_rms_norm as FAR

    ops = _load(case["ops"])
    x, res = _tensor(ops["parts"][rank]), _tensor(ops["res"])
    norm = RMSNorm(HIDDEN, eps=EPS, dtype=torch.bfloat16).cuda()
    norm.weight.data.copy_(_tensor(ops["w"]))
    outs = []
    with FusedTap() as tap:
        for _ in range(2):
            n, r = FAR.fused_allreduce_rms_norm(x.clone(), res.clone(), norm)
            outs.append((n.clone(), r.clone()))
    torch.cuda.synchronize()
    d = Path(case["out"]) / f"rank{rank}"
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "normed.npy", _u16(outs[0][0]))
    np.save(d / "residual.npy", _u16(outs[0][1]))
    pairs = iter([(x.clone(), res.clone()) for _ in range(WARM + REPS + 1)])
    call = lambda: FAR.fused_allreduce_rms_norm(*next(pairs), norm)               # noqa: E731
    return {"calls": tap.calls, "deterministic": _same(outs[0][0], outs[1][0]) and _same(outs[0][1], outs[1][1]),
            "us": _time_us(call), "kernels": _kernels(call)}


def allreduce_case(rank: int, case: dict[str, Any]) -> dict[str, Any]:
    """`tensor_model_parallel_all_reduce` of the rank's partials, twice (and a probe four times), its words, the communicator, the
    kernels, and (not for a probe) its time."""
    import torch
    from vllm.distributed.communication_op import (
        tensor_model_parallel_all_reduce as all_reduce,
    )

    x = _tensor(_load(case["ops"])["parts"][rank])
    probe = case["phase"] in PROBE_PHASES + NCCL_PROBE_PHASES
    with CommTap() as tap, TrtllmTap() as fi:
        outs = [all_reduce(x.clone()).clone() for _ in range(4 if probe else 2)]
    torch.cuda.synchronize()
    d = Path(case["out"]) / f"rank{rank}"
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "out.npy", _u16(outs[0]))
    return {"comms": tap.seen, "fi_calls": fi.calls, "deterministic": all(_same(outs[0], o) for o in outs[1:]),
            "us": None if probe else _time_us(lambda: all_reduce(x)), "kernels": _kernels(lambda: all_reduce(x))}


def rank_main(rank: int, cfg: dict[str, Any]) -> None:
    """One rank: vLLM's TP group of `WORLD` with the custom all-reduce as `cfg` has it, every case in order (each a collective
    every rank makes), its record to the work dir; NCCL logs to ``cfg["nccl_log"]`` (`NCCL_LOG_ENV`), outside the recorded env."""
    for k in UNSET:
        os.environ.pop(k, None)
    os.environ.update(cfg["env"])
    if cfg.get("nccl_log"):
        os.environ.update({**NCCL_LOG_ENV, "NCCL_DEBUG_FILE": cfg["nccl_log"]})
    import torch

    torch.cuda.set_device(rank)
    from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        ensure_model_parallel_initialized,
        init_distributed_environment,
        set_custom_all_reduce,
    )

    rec: dict[str, Any] = {"rank": rank, "cases": {}, "errors": {}, "env": {k: os.environ.get(k) for k in (*cfg["env"], *UNSET)},
                           "custom_all_reduce": cfg["custom_ar"]}
    set_custom_all_reduce(cfg["custom_ar"])
    with set_current_vllm_config(VllmConfig(compilation_config=CompilationConfig(custom_ops=["all"]))):
        init_distributed_environment(world_size=WORLD, rank=rank, distributed_init_method=cfg["init"], local_rank=rank, backend="nccl")
        ensure_model_parallel_initialized(WORLD, 1)
        rec["communicators"] = communicators()
        for case in cfg["cases"]:
            try:
                rec["cases"][case["key"]] = (fused_case if case["phase"] == "fused" else allreduce_case)(rank, case)
            except Exception as e:  # noqa: BLE001
                rec["errors"][case["key"]] = _error(e)
        Path(cfg["work"], f"rank{rank}.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
        destroy_model_parallel()
        destroy_distributed_environment()


def _port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def spawn_ranks(work: Path, env: dict[str, str], custom_ar: bool, cases_: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every rank process over `cases_` under `env` with the custom all-reduce on or off; their records, by rank."""
    import torch.multiprocessing as tmp

    work.mkdir(parents=True, exist_ok=True)
    for c in cases_:
        c["out"] = str(work / c["key"].replace("/", "_"))
    cfg = {"env": env, "custom_ar": custom_ar, "init": f"tcp://127.0.0.1:{_port()}", "work": str(work), "cases": cases_,
           "nccl_log": str(work / "nccl.%h.%p.log")}
    tmp.spawn(rank_main, args=(cfg,), nprocs=WORLD, join=True)
    return [json.loads((work / f"rank{r}.json").read_text()) for r in range(WORLD)]


NCCL_TUNING = re.compile(r"NCCL INFO (\w+): (\d+) Bytes -> Algo (\S+) proto (\S+)(.*)$")
NCCL_CHANNELS = re.compile(r"channel\{Lo\.\.Hi\}=\{(\d+)\.\.(\d+)\}")
NCCL_DEV = re.compile(r"\[(\d+)\] NCCL INFO")
#: NCCL's numbering where a version logs numbers (`src/include/nccl_common.h`)
NCCL_ALGOS = ("TREE", "RING", "COLLNET_DIRECT", "COLLNET_CHAIN", "NVLS", "NVLS_TREE", "PAT")
NCCL_PROTOS = ("LL", "LL128", "SIMPLE")
#: the init and graph lines kept, of device 0's
NCCL_KEEP = ("NCCL version", "Channel ", "Trees", "NVLS", "Pattern", "nChannels", "Connected all", "comm 0x", "P2P", "CUMEM")


def _named(v: str, names: tuple[str, ...]) -> str:
    return names[int(v)] if v.isdigit() and int(v) < len(names) else v


def nccl_log(work: Path) -> dict[str, Any]:
    """What the rank processes' NCCL logs under `work` say: NCCL's version; each collective's tuning choice by its bytes (algorithm,
    protocol, channels when logged), with how many calls on which devices made it; and device 0's init and graph lines."""
    files = sorted(work.glob("nccl.*.log"))
    tuning: dict[tuple, dict[str, Any]] = {}
    version: set[str] = set()
    init: list[str] = []
    for p in files:
        for line in p.read_text(errors="replace").splitlines():
            dev = NCCL_DEV.search(line)
            if "NCCL version" in line:
                version.add(line.split("NCCL version", 1)[1].strip())
            m = NCCL_TUNING.search(line)
            if m:
                func, nbytes, algo, proto, rest = m.groups()
                ch = NCCL_CHANNELS.search(rest)
                key = (func, int(nbytes), _named(algo, NCCL_ALGOS), _named(proto, NCCL_PROTOS), f"{ch[1]}..{ch[2]}" if ch else None)
                e = tuning.setdefault(key, {"calls": 0, "devs": set()})
                e["calls"] += 1
                e["devs"].add(int(dev[1]) if dev else None)
            elif dev and dev[1] == "0" and any(k in line for k in NCCL_KEEP) and len(init) < 600:
                init.append(line.split("NCCL INFO", 1)[1].strip())
    return {"files": len(files), "version": sorted(version), "init": init,
            "tuning": [{"func": f, "bytes": b, "algo": a, "proto": pr, "channels": ch, "calls": e["calls"],
                        "devs": sorted(e["devs"], key=lambda d: -1 if d is None else d)}
                       for (f, b, a, pr, ch), e in sorted(tuning.items(), key=lambda kv: (kv[0][1], kv[0]))]}


def nccl_choice(logs: dict[str, Any], nbytes: int) -> list[dict[str, Any]]:
    """The tuning choices the logs show for all-reduces of `nbytes`."""
    return [{k: t[k] for k in ("algo", "proto", "channels", "calls")} for log in logs.values() for t in log.get("tuning", [])
            if t["func"] == "AllReduce" and t["bytes"] == nbytes]


NCCL_RING = re.compile(r"^Channel (\d+)/(\d+) :((?: \d+)+)\s*$")


def nccl_ring_of(logs: dict[str, Any], sizes: Sequence[int]) -> dict[str, Any]:
    """NCCL's ring from device 0's init lines in every set of rank processes: ``ring`` when every channel of every set states the
    same order of the `WORLD` ranks, ``channels`` their count; ``tuned`` when each all-reduce of `sizes` tokens logged RING/SIMPLE on
    exactly those channels, from 0 (`TR.nccl_ring_runs`' plan); ``ok`` all three."""
    rings, counts = set(), set()
    for log in logs.values():
        for line in log.get("init", []):
            m = NCCL_RING.match(line)
            if m:
                rings.add(tuple(int(r) for r in m[3].split()))
                counts.add(int(m[2]))
    ring = next(iter(rings)) if len(rings) == 1 and sorted(next(iter(rings))) == list(range(WORLD)) else None
    channels = next(iter(counts)) if len(counts) == 1 else None
    tuned = channels is not None and bool(sizes) and all(
        {(t["algo"], t["proto"], t["channels"]) for t in nccl_choice(logs, M * HIDDEN * 2)} == {("RING", "SIMPLE", f"0..{channels - 1}")}
        for M in sizes)
    return {"ring": list(ring) if ring else None, "channels": channels, "rings": sorted(rings), "tuned": tuned,
            "ok": ring is not None and tuned}


def ring_layout_check(probes: dict[str, Any], ring: dict[str, Any]) -> dict[str, Any]:
    """Per probed M, whether the NCCL probe's decoded runs and trees are `TR.nccl_ring_layout`'s at the logged ring and channels,
    with the first run that differs."""
    out: dict[str, Any] = {}
    for M, r in probes.get("runs", {}).items():
        if not ring.get("ok"):
            out[M] = {"ok": False, "first_differ": "no ring"}
            continue
        got = [(lo, hi, TN.multimem_tree(r["trees"][t], WORLD) if t >= 0 else None) for lo, hi, t in r["runs"]]
        want = TR.nccl_ring_layout(ring["ring"], WORLD, int(M) * HIDDEN, ring["channels"])
        first = next((i for i, (g, w) in enumerate(zip(got, want)) if g != w), None if len(got) == len(want) else min(len(got), len(want)))
        out[M] = {"ok": first is None and r["fit"] == "bf16", "runs": len(got), "fit": r["fit"],
                  "first_differ": None if first is None else {"got": got[first:first + 1], "want": want[first:first + 1]}}
    return out


# ---------------------------------------------------------------------------------------------------------------------- compare
TOTALS = ("words", "mismatch", "normed_words", "fma1_mismatch", "fma0_mismatch", "fma_differ", "rank_mismatch", "reference",
          "twin_mismatch")


def _first(bad: np.ndarray, want: np.ndarray, got: np.ndarray, what: str) -> dict[str, Any] | None:
    if not bad.any():
        return None
    i = tuple(int(v[0]) for v in np.nonzero(bad))
    return {"what": what, "at": list(i), "want": int(want[i]), "kernel": int(got[i])}


def _rank_words(job: dict[str, Any], names: tuple[str, ...]) -> list[dict[str, np.ndarray]]:
    return [{n: np.load(Path(job["out"]) / f"rank{r}" / f"{n}.npy") for n in names} for r in range(WORLD)]


def compare(job: dict[str, Any]) -> dict[str, Any]:
    """One launch's words: every rank's against rank 0's, and rank 0's against the model of the Definition it binds (a fused call's
    at both contractions), with the reference on a sample."""
    try:
        return _compare(job)
    except Exception as e:  # noqa: BLE001
        return {"key": job["key"], "error": _error(e)}


def _compare_fused(job: dict[str, Any], rec: dict[str, Any], ops: dict[str, np.ndarray]) -> dict[str, Any]:
    got = _rank_words(job, ("normed", "residual"))
    rec["rank_mismatch"] = sum(int((g[n] != got[0][n]).sum()) for g in got[1:] for n in ("normed", "residual"))
    if not job["model"]:
        return rec
    if job["model"] == "trtllm":
        return _compare_trtllm_fused(job, rec, ops, got[0])
    parts, res, w = (np.asarray(ops[k]) for k in ("parts", "res", "w"))
    shot, cluster, N = job["shot"], job["cluster"], res.shape[1]
    want = {f: K.mnnvl_norm_rows(parts, res, w, shot, cluster, EPS, bool(f)) for f in (1, 0)}
    n0, r0 = got[0]["normed"], got[0]["residual"]
    bad = r0 != want[1][1]
    rec.update(words=r0.size, mismatch=int(bad.sum()), normed_words=n0.size, fma_differ=int((want[1][0] != want[0][0]).sum()))
    rec["first_mismatch"] = _first(bad, want[1][1], r0, "residual")
    for f in (1, 0):
        bad = n0 != want[f][0]
        rec[f"fma{f}_mismatch"] = int(bad.sum())
        rec[f"first_fma{f}_mismatch"] = _first(bad, want[f][0], n0, f"normed fma={f}")
    for row in reference_rows(job["M"]):
        for f in (1, 0):
            d = bind(T.AllReduceRmsNormMnnvl, WORLD=WORLD, N=N, SHOT=shot, CLUSTER=cluster, EPS=EPS, FMA=bool(f))
            y = evaluate(d, parts[:, row].reshape(-1).tolist(), res[row].tolist(), w.tolist())
            rec["reference"] += 1
            rec["twin_mismatch"] += list(y) != want[f][0][row].tolist() + want[f][1][row].tolist()
    return rec


def _compare_trtllm_fused(job: dict[str, Any], rec: dict[str, Any], ops: dict[str, np.ndarray],
                          got: dict[str, np.ndarray]) -> dict[str, Any]:
    """A trtllm fused call's words against `trtllm_norm_rows` at each candidate cluster (``job["clusters"]``) and contraction:
    ``fits`` the normed words each differs on, ``differ`` per cluster the words the contractions differ on, the residual words
    against their one model; the reference at every candidate. The main process picks the cluster (`decide_geometry`)."""
    parts, res, w = (np.asarray(ops[k]) for k in ("parts", "res", "w"))
    shot, N = job["shot"], res.shape[1]
    want = {(c, f): K.trtllm_norm_rows(parts, res, w, shot, c, EPS, bool(f)) for c in job["clusters"] for f in (1, 0)}
    n0, r0 = got["normed"], got["residual"]
    r_want = next(iter(want.values()))[1]
    bad = r0 != r_want
    rec.update(words=r0.size, mismatch=int(bad.sum()), normed_words=n0.size, first_mismatch=_first(bad, r_want, r0, "residual"),
               fits={f"{c},{f}": int((n0 != v[0]).sum()) for (c, f), v in want.items()},
               differ={str(c): int((want[(c, 1)][0] != want[(c, 0)][0]).sum()) for c in job["clusters"]},
               first_fits={f"{c},{f}": _first(n0 != v[0], v[0], n0, f"normed cluster={c} fma={f}") for (c, f), v in want.items()})
    for row in reference_rows(job["M"]):
        for (c, f), v in want.items():
            d = bind(TT.AllReduceRmsNormTrtllm, WORLD=WORLD, N=N, SHOT=shot, CLUSTER=c, EPS=EPS, FMA=bool(f))
            y = evaluate(d, parts[:, row].reshape(-1).tolist(), res[row].tolist(), w.tolist())
            rec["reference"] += 1
            rec["twin_mismatch"] += list(y) != v[0][row].tolist() + v[1][row].tolist()
    return rec


def model_rows(job: dict[str, Any], parts: np.ndarray) -> np.ndarray:
    """The modelled all-reduce of (WORLD, SIZE) partials: FlashInfer's MNNVL or trtllm at the job's shot, multimem at its trees and
    FTZ, NCCL at its probe's runs and model or on its logged ring, or the custom all-reduce at its stage."""
    if job["model"] == "mnnvl":
        return K.mnnvl_rows(parts, job["shot"])
    if job["model"] == "trtllm":
        return K.trtllm_rows(parts, job["shot"])
    if job["model"] == "ring":
        return K.nccl_ring_rows(parts, job["ring"]["ring"], job["ring"]["channels"])
    if job["model"] == "multimem":
        return K.multimem_rows(parts, job["trees"], job["ftz"])
    if job["model"] == "nccl":
        return nccl_rows(parts, job["nccl"], job["nccl"]["fit"])
    return K.custom_rows(parts, job["stage"])


def nccl_sample(size: int, dec: dict[str, Any]) -> list[int]:
    """`custom_sample` and the first and last elements of up to 64 runs spread over the tensor, with their first period's
    specials."""
    runs = [r for r in dec["runs"] if r[2] >= 0]
    picked = {e for lo, hi, _ in runs[:: max(1, len(runs) // 64)]
              for e in (lo, hi - 1, *(lo + 2 * len(PAIRS) + s for s in range(len(SPECIALS)) if lo + PERIOD <= hi))}
    return sorted(e for e in picked | set(custom_sample(size)) if 0 <= e < size)


def ring_sample(size: int, ring: dict[str, Any]) -> list[int]:
    """`custom_sample` and the first and last elements of up to 64 of the ring's runs spread over the tensor."""
    runs = TR.nccl_ring_runs(WORLD, size, ring["channels"])
    picked = {e for lo, hi, _ in runs[:: max(1, len(runs) // 64)] for e in (lo, hi - 1)}
    return sorted(e for e in picked | set(custom_sample(size)) if 0 <= e < size)


def reference_word(job: dict[str, Any], parts: np.ndarray, e: int) -> int | None:
    """The plain-integer reference of element `e` of the Definition the job's launch binds; None for an NCCL element whose run's
    tree no Definition states (bf16 adds off a chain)."""
    size = parts.shape[1]
    if job["model"] == "mnnvl":
        d = bind(T.AllReduceMnnvlCoordinate, WORLD=WORLD, SHOT=job["shot"])
    elif job["model"] == "trtllm":
        d = bind(TT.AllReduceTrtllmCoordinate, WORLD=WORLD, SHOT=job["shot"], FP32ACC=False)
    elif job["model"] == "ring":
        ring, channels = tuple(job["ring"]["ring"]), job["ring"]["channels"]
        c = next(c for lo, hi, c in TR.nccl_ring_runs(WORLD, size, channels) if lo <= e < hi)
        d = bind(T.AllReduceNcclTreeCoordinate, WORLD=WORLD, CHAIN=TR.nccl_ring_chain(ring, c))
    elif job["model"] == "multimem":
        owner = next(o for lo, hi, o in T.multimem_owners(WORLD, size) if lo <= e < hi)
        d = bind(T.AllReduceMultimemCoordinate, WORLD=WORLD, TREE=job["trees"][owner], FTZ=job["ftz"])
    elif job["model"] == "nccl":
        dec = job["nccl"]
        tree = dec["trees"][dec["runs"][bisect.bisect_right([lo for lo, _, _ in dec["runs"]], e) - 1][2]]
        if dec["fit"] != "bf16":
            d = bind(T.AllReduceMultimemCoordinate, WORLD=WORLD, TREE=tree, FTZ=dec["fit"] == "f32_ftz")
        elif chain_of(tree) is None:
            return None
        else:
            d = bind(T.AllReduceNcclTreeCoordinate, WORLD=WORLD, CHAIN=chain_of(tree))
    else:
        owner = next(o for lo, hi, o in T.custom_owners(WORLD, size, job["stage"]) if lo <= e < hi)
        d = bind(T.AllReduceCustomCoordinate, WORLD=WORLD, START=owner)
    return int(evaluate(d, parts[:, e].tolist())[0])


def _compare(job: dict[str, Any]) -> dict[str, Any]:
    ops = _load(job["ops"])
    rec: dict[str, Any] = {"key": job["key"], **{k: 0 for k in TOTALS}, "first_mismatch": None}
    if job["phase"] == "fused":
        return _compare_fused(job, rec, ops)
    got = _rank_words(job, ("out",))
    rec["rank_mismatch"] = sum(int((g["out"] != got[0]["out"]).sum()) for g in got[1:])
    if not job["model"]:
        return rec
    parts = np.asarray(ops["parts"]).reshape(WORLD, -1)
    out = got[0]["out"].reshape(-1)
    want = model_rows(job, parts).reshape(-1)
    bad = out != want
    rec.update(words=want.size, mismatch=int(bad.sum()), first_mismatch=_first(bad, want, out, "out"))
    sample = {"multimem": multimem_sample, "nccl": lambda n: nccl_sample(n, job["nccl"]),
              "ring": lambda n: ring_sample(n, job["ring"])}.get(job["model"], custom_sample)(want.size)
    for e in sample:
        rec["reference"] += 1
        rec["twin_mismatch"] += reference_word(job, parts, e) != int(want[e])
    return rec


def nccl_modelled(c: dict[str, Any]) -> bool:
    """An NCCL launch the NCCL probes model: GLM-5.3's served spawns' at `NCCL_PROBE_M`."""
    return c.get("comm") == "pynccl_comm" and c["M"] in NCCL_PROBE_M and c["spawn"] in ("served", "served_again")


def jobs_of(cases_: list[dict[str, Any]], trees: Sequence[Any] | None = None, ftz: bool | None = None,
            pins: dict[str, tuple[Sequence[Any] | None, bool | None]] | None = None,
            nccl: dict[str, dict[str, Any]] | None = None, ring: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """A comparison job per launch: modelled when the launch runs a Definition's kernel (a fused call on the fused path, an
    all-reduce on FlashInfer's MNNVL or trtllm, on multimem once the probes have pinned its trees and FTZ, on the custom
    all-reduce, or on NCCL's ring once its log states it, `nccl_ring_of`) or NCCL's at an M whose NCCL probe decoded (`nccl`: str(M)
    to its runs and model), else compared across ranks only.  `pins` maps a spawn to its own (trees, ftz), as h7168's probe pins
    its."""
    out = []
    for c in cases_:
        job = {k: c[k] for k in ("key", "phase", "M", "ops", "out")}
        if c["phase"] == "fused":
            job["model"] = c["path"] == FUSED
            if job["model"] and TRTLLM:
                job.update(model="trtllm", shot=c["shot"], clusters=trtllm_clusters(c["M"], c["shot"]))
            elif job["model"]:
                job.update(shot=c["shot"], cluster=c["cluster"])
        else:
            tr, fz = (pins or {}).get(c["spawn"], (trees, ftz))
            job["model"] = MODEL.get(c["comm"])
            if job["model"] == "multimem" and (tr is None or fz is None):
                job["model"] = None
            if job["model"] == "ring":
                job.update(model="ring" if ring and ring.get("ok") else None, ring=ring)
            elif nccl_modelled(c) and nccl and str(c["M"]) in nccl:
                job.update(model="nccl", nccl=nccl[str(c["M"])])
            job.update(shot=c["shot"], stage=c["stage"], trees=tr, ftz=fz)
        out.append(job)
    return out


# ------------------------------------------------------------------------------------------------------------------------ bind
def bind_check(cases_: list[dict[str, Any]], trees: list | None, ftz: bool | None,
               ring: dict[str, Any] | None = None) -> dict[str, Any]:
    """Every Definition a launch of `cases_` binds binds at its statics, its operands at the served shapes; the multimem one at
    the probes' trees and FTZ (a chain and IEEE adds when they are not pinned, which states only the shape), the ring one at the
    logged ring (0..WORLD-1 on one channel when the log states none, which states only the shape), a trtllm fused one at every
    candidate cluster."""
    if TRTLLM:
        geoms = sorted({(c["shot"], k) for c in cases_ if c.get("path") == FUSED for k in trtllm_clusters(c["M"], c["shot"])})
    else:
        geoms = sorted({(c["shot"], c["cluster"]) for c in cases_ if c.get("path") == FUSED})
    fused = TT.AllReduceRmsNormTrtllm if TRTLLM else T.AllReduceRmsNormMnnvl
    targets = [(bind(fused, WORLD=WORLD, N=HIDDEN, SHOT=s, CLUSTER=c, EPS=EPS, FMA=f),
                [[WORLD, HIDDEN], [HIDDEN], [HIDDEN], [2 * HIDDEN]]) for s, c in geoms for f in (False, True)]
    trees_ = tuple(trees) if trees else (T.chain(WORLD),) * WORLD
    ring_ = (tuple(ring["ring"]), ring["channels"]) if ring and ring.get("ok") else (tuple(range(WORLD)), 1)
    for c in cases_:
        size, comm = c["M"] * c["H"], c.get("comm")
        if comm == "fi_ar_comm" and TRTLLM:
            d = bind(TT.AllReduceTrtllm, WORLD=WORLD, N=size, SHOT=c["shot"], FP32ACC=False)
        elif comm == "pynccl_comm" and TRTLLM:
            d = bind(TR.AllReduceNcclRing, WORLD=WORLD, SIZE=size, RING=ring_[0], CHANNELS=ring_[1])
        elif comm == "fi_ar_comm":
            d = bind(T.AllReduceMnnvl, WORLD=WORLD, N=size, SHOT=c["shot"])
        elif comm == "symm_mem_comm":
            d = bind(T.AllReduceMultimem, WORLD=WORLD, SIZE=size, TREES=trees_, FTZ=bool(ftz))
        elif comm == "ca_comm":
            d = bind(T.AllReduceCustom, WORLD=WORLD, SIZE=size, STAGE=c["stage"])
        else:
            continue
        targets.append((d, [[WORLD, size], [size]]))
    out = {}
    for t, want in targets:
        params, ret = t.signature()
        out[t.id] = [list(type_shape(ty)) for _, ty in params] + [list(type_shape(ret))] == want
    return {"bindings": out, "ok": bool(out) and all(out.values())}


def dispatch_check(spawn: dict[str, Any], comms: Sequence[dict[str, Any] | None]) -> dict[str, Any]:
    """Whether every rank's communicators (`communicators`) are its spawn's setting's: the custom all-reduce on or off and, on,
    fully connected at its cap (`CUSTOM_SYMM_MAX_BYTES` beside symmetric memory, else `CUSTOM_MAX_BYTES`, `expected_comm`); torch's
    symmetric memory on or off, at `SYMM_MEM_MAX_BYTES`; FlashInfer's all-reduce at `FI_MAX_BYTES`; no other all-reduce."""
    custom, symm = spawn["custom_all_reduce"], spawn["symm_mem"] and not TRTLLM
    want: dict[str, Any] = {"custom_all_reduce_enabled": custom, "ca_comm": custom, "symm_mem_comm": symm, "fi_ar_comm": True,
                            "qr_comm": False, "fi_pcie_ipc_ar_comm": False, "aiter_ar_comm": False,
                            "fi_ar_comm.max_workspace_size": B300_FI_AR_MAX_BYTES if TRTLLM else T.FI_MAX_BYTES}
    if custom:
        want.update({"ca_comm.max_size": T.CUSTOM_SYMM_MAX_BYTES if symm else T.CUSTOM_MAX_BYTES, "ca_comm.fully_connected": True})
    if symm:
        want["symm_mem_comm.max_size"] = T.SYMM_MEM_MAX_BYTES
    bad = {f"rank{r}": {k: (c or {}).get(k) for k, v in want.items() if (c or {}).get(k) != v} for r, c in enumerate(comms)}
    bad = {r: b for r, b in bad.items() if b}
    return {"ok": len(comms) == WORLD and not bad, "want": want, "differ": bad}


# ------------------------------------------------------------------------------------------------------------------- verdicts
def _call_ok(call: dict[str, Any], case: dict[str, Any]) -> bool:
    if case["path"] == UNFUSED:
        return call["path"] == UNFUSED and not call["can_use"]
    backend = ("trtllm" if TRTLLM else "mnnvl")
    return (call["path"] == FUSED and call["can_use"] and call["max_token_num"] == FUSED_MAX and call.get("backend") == backend
            and call.get("shot") == case["shot"] and call.get("weight_bias") == 0.0 and call.get("epsilon") == EPS
            and (not TRTLLM or call.get("fp32_acc") is True))


def _fi_calls_ok(x: dict[str, Any], case: dict[str, Any]) -> bool:
    """A trtllm all-reduce launch's FlashInfer calls: one per communicator call, each plain (`kAllReduce`) at the case's shot
    without fp32 accumulation."""
    calls = x.get("fi_calls") or []
    return len(calls) == len(x["comms"]) and all(
        (c["pattern"], c["shot"], c["fp32_acc"]) == (0, case["shot"], False) for c in calls)


def launch_ok(case: dict[str, Any], recs: list[dict[str, Any]]) -> bool:
    """Every rank ran the case deterministically on its expected path (a fused call) or communicator (and kernel)."""
    key, comm = case["key"], case.get("comm")
    if len(recs) != WORLD or any(key in r["errors"] or key not in r["cases"] for r in recs):
        return False
    for r in recs:
        x = r["cases"][key]
        if not x["deterministic"]:
            return False
        if case["phase"] == "fused":
            if len(x["calls"]) != 2 or not all(_call_ok(c, case) for c in x["calls"]):
                return False
        elif x["comms"] != [comm] * len(x["comms"]) or len(x["comms"]) < 2:
            return False
        elif TRTLLM and comm == "fi_ar_comm" and not _fi_calls_ok(x, case):
            return False
    k = recs[0]["cases"][key].get("kernels")
    if comm in KERNEL and isinstance(k, list):
        return any(KERNEL[comm].format(stage=case.get("stage")) in n for n in k)
    return True


def fma_of(t: dict[str, Any]) -> int | None:
    """The contraction the words decide: the one model every normed word equals, when the probes told them apart."""
    if t["normed_words"] == 0 or t["fma_differ"] == 0:
        return None
    ok = [f for f in (1, 0) if t[f"fma{f}_mismatch"] == 0]
    return ok[0] if len(ok) == 1 else None


def decide_geometry(doc: dict[str, Any]) -> dict[str, Any]:
    """Per shot of the trtllm fused calls, the (most threads per CTA, contraction) under which every call's normed words equal the
    model at `TT.trtllm_grid`'s cluster: decided when every such pair gives each call one cluster and one contraction. A decided
    shot sets each call's ``cluster`` in ``case_list`` and its comparison's ``fma*_mismatch`` and ``fma_differ`` at that cluster."""
    by = {r["key"]: r for r in doc["comparisons"]}
    out: dict[str, Any] = {}
    for shot in (1, 2):
        cs = [c for c in doc["case_list"] if c.get("path") == FUSED and c["shot"] == shot and "fits" in by.get(c["key"], {})]
        grid = {mt: {c["key"]: TT.trtllm_grid(c["M"], HIDDEN, shot, B300_SMS, mt)[1] for c in cs} for mt in MAX_THREADS}
        ok = [(mt, f) for mt in MAX_THREADS for f in (1, 0)
              if cs and all(by[k]["fits"][f"{cl},{f}"] == 0 for k, cl in grid[mt].items())]
        views = {(json.dumps(grid[mt], sort_keys=True), f) for mt, f in ok}
        decided = len(views) == 1
        out[str(shot)] = {"fit": [list(x) for x in ok], "decided": decided,
                          "max_threads": [mt for mt, _ in ok] if decided else None, "fma": ok[0][1] if decided else None}
        if not decided:
            continue
        clusters = grid[ok[0][0]]
        for c in cs:
            c["cluster"] = clusters[c["key"]]
            r = by[c["key"]]
            r.update({f"fma{f}_mismatch": r["fits"][f"{c['cluster']},{f}"] for f in (1, 0)}, fma_differ=r["differ"][str(c["cluster"])])
    return out


def _shot_totals(doc: dict[str, Any], shot: int) -> dict[str, int]:
    keys = {c["key"] for c in doc["case_list"] if c.get("path") == FUSED and c["shot"] == shot}
    return {k: sum(r[k] for r in doc["comparisons"] if r["key"] in keys) for k in TOTALS}


def case_verdicts(doc: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Each launch's own verdict, so a NO-GO names what failed; a fused call's normed words at its shot's `fma`, a modelled
    all-reduce's every word (a multimem one's at the probes' trees, an NCCL one's at its NCCL probe's runs, so none when they are
    not pinned)."""
    by = {r["key"]: r for r in doc["comparisons"]}
    out = {}
    for c in doc["case_list"]:
        recs = doc["ranks"].get(c["spawn"], [])
        t = {k: by.get(c["key"], {}).get(k, 0) for k in TOTALS}
        ok = c["key"] in by and launch_ok(c, recs) and t["rank_mismatch"] == 0
        if c.get("path") == FUSED or c.get("comm") in MODEL or nccl_modelled(c):
            ok = ok and t["words"] > 0 and t["mismatch"] == 0 and t["reference"] > 0 and t["twin_mismatch"] == 0
        if c.get("path") == FUSED:
            fma = doc["fma"].get(str(c["shot"]))
            ok = ok and fma is not None and t[f"fma{fma}_mismatch"] == 0 and c.get("cluster") is not None
        r0 = recs[0]["cases"].get(c["key"], {}) if recs else {}
        out[c["key"]] = {"ok": bool(ok), "M": c["M"], "spawn": c["spawn"], "totals": t, "us": r0.get("us"),
                         "path": [x["path"] for x in r0.get("calls", [])] or r0.get("comms")}
    return out


def routes(doc: dict[str, Any]) -> dict[str, Any]:
    """Each route's verdict: the fused decode launches (and both shots' `fma`), FlashInfer's all-reduces, prefill served (the
    probes' trees pinned, the same everywhere, FTZ decided, every multimem launch's words) and prefill switched."""
    cs, verdicts = doc["case_list"], doc["cases"]

    def all_ok(sel) -> bool:
        keys = [c["key"] for c in cs if sel(c)]
        return bool(keys) and all(verdicts[k]["ok"] for k in keys)

    fused = all_ok(lambda c: c["phase"] == "fused") and all(doc["fma"].get(str(s)) is not None for s in (1, 2))
    decode = all_ok(lambda c: c.get("comm") == "fi_ar_comm" and c["phase"] == "allreduce")
    if TRTLLM:
        return {"fused": fused, "decode": decode, "nccl": all_ok(lambda c: c.get("comm") == "pynccl_comm" and c["phase"] == "allreduce")}
    probes = doc.get("probes", {})
    served = (probes.get("trees") is not None and probes.get("agree") is True and probes.get("ftz") is not None
              and all_ok(lambda c: c.get("comm") == "symm_mem_comm" and c["phase"] == "allreduce")
              and all_ok(lambda c: c["phase"] == "probe") and all_ok(lambda c: c["phase"] == "again"))
    return {"fused": fused, "decode": decode, "served": served,
            "switch": all_ok(lambda c: c["phase"] == "switch" and c.get("comm") == "ca_comm")}


def prefill_of(r: dict[str, Any]) -> str | None:
    if "nccl" in r:
        return "fi_ar_comm" if r["decode"] and r["nccl"] else None
    return "served" if r["served"] else "switch" if r["switch"] else None


def _verdict(doc: dict[str, Any]) -> bool:
    r = doc["routes"]
    prefill = prefill_of(r)
    if TRTLLM:
        need = {s for s in ("served", "served_again") if any(c["spawn"] == s for c in doc["case_list"])}
        errs = [k for k in doc["errors"] if k.split("/")[0] in need | {"bind"}]
        return (doc["gate"]["ok"] and doc["bind"].get("ok") is True and not errs and r["fused"] and prefill is not None
                and doc["nccl"]["ok"] is not False
                and all(len(doc["ranks"].get(s, [])) == WORLD and doc["dispatch"].get(s, {}).get("ok") is True for s in need))
    need = {"served", *({"served_again"} if prefill == "served" else {"switch"} if prefill == "switch" else set())}
    errs = [k for k in doc["errors"] if k.split("/")[0] in need | {"bind"}]
    return (doc["gate"]["ok"] and doc["bind"].get("ok") is True and not errs and r["fused"] and r["decode"] and prefill is not None
            and all(len(doc["ranks"].get(s, [])) == WORLD and doc["dispatch"].get(s, {}).get("ok") is True for s in need))


def h7168_verdict(doc: dict[str, Any]) -> dict[str, Any]:
    """DeepSeek-V4-Pro's all-reduces, apart from GLM-5.3's verdict: every h7168 launch GO, its probe's trees one tree per owner and
    its FTZ decided, its bindings and its dispatch; and whether its trees and FTZ are GLM-5.3's.  None when it did not run."""
    keys = [c["key"] for c in doc["case_list"] if c["spawn"] == "h7168"]
    p, glm = doc.get("h7168_probes", {}), doc.get("probes", {})
    if not keys:
        return {"ok": None}
    errs = [k for k in doc["errors"] if k.split("/")[0] in ("h7168", "h7168_bind")]
    ok = (doc["gate"]["ok"] and not errs and all(doc["cases"][k]["ok"] for k in keys) and p.get("agree") is True
          and doc.get("h7168_bind", {}).get("ok") is True and len(doc["ranks"].get("h7168", [])) == WORLD
          and doc["dispatch"].get("h7168", {}).get("ok") is True)
    return {"ok": bool(ok), "trees": p.get("trees"), "ftz": p.get("ftz"),
            "same_as_glm53": p.get("trees") is not None and (p.get("trees"), p.get("ftz")) == (glm.get("trees"), glm.get("ftz"))}


def nccl_verdict(doc: dict[str, Any]) -> dict[str, Any]:
    """NCCL's all-reduces past symmetric memory's 64 MiB, apart from GLM-5.3's verdict: every NCCL probe decoded whole into runs one
    model fits, its words the same in both sets of rank processes, every NCCL launch at those M GO at them, and both served spawns'
    dispatch; per M its runs, trees, chains, model and NCCL's tuning choice.  None when no NCCL probe ran."""
    keys = [c["key"] for c in doc["case_list"] if nccl_modelled(c)]
    if not any(c["phase"] in NCCL_PROBE_PHASES for c in doc["case_list"]):
        return {"ok": None}
    p, H = doc.get("nccl_probes", {}), HIDDEN
    layout = doc.get("nccl_layout", {})
    ok = (doc["gate"]["ok"] and p.get("agree") is True and all(doc["cases"][k]["ok"] for k in keys)
          and all(len(doc["ranks"].get(s, [])) == WORLD and doc["dispatch"].get(s, {}).get("ok") is True
                  for s in ("served", "served_again"))
          and (not TRTLLM or (doc.get("nccl_ring", {}).get("ok") is True and bool(layout) and all(v["ok"] for v in layout.values()))))
    per_m = {M: {"runs": len(r["runs"]), "trees": [tree_str(t) for t in r["trees"]], "chains": r["chains"], "model": r["fit"],
                 "tuning": nccl_choice(doc.get("nccl_log", {}), int(M) * H * 2), "ring_layout": layout.get(M, {}).get("ok")}
             for M, r in sorted(p.get("runs", {}).items())}
    return {"ok": bool(ok), "M": per_m}


def coverage(doc: dict[str, Any], ok: bool) -> list[dict[str, Any]]:
    """What a GO record shows, per (setting, hidden size, route): the token counts launched on the route ("fused" for a fused call on
    FlashInfer's path), when every one was GO and its family's verdict (GLM-5.3's `ok`, or h7168's) holds; NCCL's only at the NCCL
    probes' M when the ``nccl`` verdict holds too, and the unfused norm-module launches, which no Program models, left out.
    `tp_allreduce.CAPTURED` may cite these rows with the record's run."""
    family_ok = {s: ok for s in GLM_SPAWNS} | {"h7168": doc.get("h7168", {}).get("ok") is True}
    nccl_ok = doc.get("nccl", {}).get("ok") is True
    groups: dict[tuple[str, int, str], list[tuple[int, bool]]] = {}
    for c in doc["case_list"]:
        route = "fused" if c.get("path") == FUSED else c.get("comm")
        ring_ok = route != "pynccl_comm" or not TRTLLM or nccl_ok
        if (route in ("fused", *MODEL) and ring_ok or (nccl_ok and nccl_modelled(c))) and family_ok.get(c["spawn"]):
            groups.setdefault((c["setting"], c["H"], route), []).append((c["M"], doc["cases"][c["key"]]["ok"]))
    return [{"setting": s, "N": n, "route": r, "M": sorted({m for m, _ in ms})} for (s, n, r), ms in sorted(groups.items())
            if all(g for _, g in ms)]


def probe_analysis(doc_cases: list[dict[str, Any]], phases: tuple[str, ...] = ("probe", "again")) -> dict[str, Any]:
    """Every probe's trees and FTZ (`decode_probe`, `decide_ftz`) from its rank 0 words, and whether they all agree: one tree per
    owner and one FTZ in every probe of `phases` (GLM-5.3's: both sets of rank processes)."""
    per: dict[str, Any] = {}
    words: dict[str, np.ndarray] = {}
    for c in doc_cases:
        if c["phase"] not in phases:
            continue
        try:
            words[c["key"]] = out = np.load(Path(c["out"]) / "rank0" / "out.npy").reshape(-1)
            parts = np.load(c["ops"]["parts"]).reshape(WORLD, -1)
            per[c["key"]] = {**decode_probe(out, out.size), **decide_ftz(out, parts)}
        except Exception as e:  # noqa: BLE001
            per[c["key"]] = {"trees": None, "ftz": None, "error": _error(e)}
    trees = {json.dumps(p["trees"]) for p in per.values()}
    ftzs = {p["ftz"] for p in per.values()}
    again_same = {k: bool(np.array_equal(w, words.get(k.replace("again/", "probe/"), np.empty(0)))) for k, w in words.items()
                  if k.startswith("again/")}
    agree = (bool(per) and len(trees) == 1 and len(ftzs) == 1 and None not in ftzs and "null" not in trees
             and all(again_same.values()))
    first: dict[str, Any] = next(iter(per.values()), {})
    return {"per_probe": per, "again_words_equal": again_same, "agree": agree, "trees": first.get("trees") if agree else None,
            "ftz": first.get("ftz") if agree else None}


def nccl_analysis(doc_cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Every NCCL probe's runs (`decode_runs`) and model (`nccl_fit`) from its rank 0 words, ``runs`` per M of each first probe
    whose model fits, and whether they all agree: every probe decoded whole, one model fitting every probe, and each again's words
    its first probe's."""
    per: dict[str, Any] = {}
    words: dict[str, np.ndarray] = {}
    runs: dict[str, dict[str, Any]] = {}
    for c in doc_cases:
        if c["phase"] not in NCCL_PROBE_PHASES:
            continue
        try:
            words[c["key"]] = out = np.load(Path(c["out"]) / "rank0" / "out.npy").reshape(-1)
            parts = np.load(c["ops"]["parts"]).reshape(WORLD, -1)
            dec = decode_runs(out, out.size)
            fit = nccl_fit(out, parts, dec) if dec["undecoded"] == 0 else {"fit": {}, "first_mismatch": {}, "model": None}
        except (OSError, ValueError, KeyError, IndexError) as e:
            per[c["key"]] = {"model": None, "error": _error(e)}
            continue
        per[c["key"]] = {"runs": len(dec["runs"]), "trees": dec["trees"], "chains": dec["chains"], "undecoded": dec["undecoded"],
                         "first_undecoded": next((r[:2] for r in dec["runs"] if r[2] < 0), None), **fit}
        if c["phase"] == "nccl_probe" and fit["model"]:
            runs[str(c["M"])] = {"trees": dec["trees"], "chains": dec["chains"], "runs": dec["runs"], "fit": fit["model"]}
    again_same = {k: bool(np.array_equal(w, words.get(k.replace("nccl_again/", "nccl_probe/"), np.empty(0))))
                  for k, w in words.items() if k.startswith("nccl_again/")}
    firsts = [k for k in per if k.startswith("nccl_probe/")]
    agree = (bool(firsts) and all(p["model"] for p in per.values()) and len({p["model"] for p in per.values()}) == 1
             and all(again_same.get(k.replace("nccl_probe/", "nccl_again/")) for k in firsts))
    return {"per_probe": per, "again_words_equal": again_same, "agree": agree, "runs": runs}


def _nccl_tunings(doc: dict[str, Any], M: int) -> set[tuple]:
    """The (algorithm, protocol, channels) NCCL's logs show for its all-reduces of M tokens."""
    return {(t["algo"], t["proto"], t["channels"]) for t in nccl_choice(doc.get("nccl_log", {}), M * HIDDEN * 2)}


def register_verdict(doc: dict[str, Any]) -> dict[str, Any]:
    """Whether the run holds a node record (`node_record`): the gate, the bindings, both served spawns' every rank and dispatch,
    every multimem probe GO, its trees one per owner and FTZ decided, the same in both sets of rank processes, and the ``nccl``
    verdict unless no NCCL probe ran, with one fit and at each probed M one tuning logged.  On trtllm's node (no multimem): GLM-5.3's
    verdict, both shots' geometry decided and the ``nccl`` verdict."""
    probes = [c["key"] for c in doc["case_list"] if c["phase"] in ("probe", "again")]
    p, need = doc.get("probes", {}), ("served", "served_again")
    errs = [k for k in doc["errors"] if k.split("/")[0] in (*need, "bind")]
    if TRTLLM:
        geo = doc.get("geometry", {})
        return {"ok": bool(_verdict(doc) and doc["nccl"]["ok"] is True and all(geo.get(s, {}).get("decided") for s in ("1", "2"))
                           and all(len(doc["ranks"].get(s, [])) == WORLD for s in need))}
    runs = doc.get("nccl_probes", {}).get("runs", {})
    tuned = doc["nccl"]["ok"] is not True or (len({r["fit"] for r in runs.values()}) == 1 and all(
        len(t := _nccl_tunings(doc, int(M))) == 1 and None not in next(iter(t)) for M in runs))
    ok = (doc["gate"]["ok"] and doc["bind"].get("ok") is True and not errs and bool(probes)
          and all(doc["cases"][k]["ok"] for k in probes) and p.get("agree") is True and p.get("trees") is not None
          and p.get("ftz") is not None and doc["nccl"]["ok"] is not False and tuned
          and all(len(doc["ranks"].get(s, [])) == WORLD and doc["dispatch"].get(s, {}).get("ok") is True for s in need))
    return {"ok": bool(ok)}


def node_record(doc: dict[str, Any], commit: str | None = None) -> dict[str, Any]:
    """The node record a run whose `register_verdict` holds shows (`tp_allreduce_nodes.check_node_record`, uncited: its route records
    are the run's, added with it): the gate's device and driver, the versions, the probes' trees, FTZ and [N, M] (h7168's when its
    verdict holds at the same trees), NCCL's fit and per probed M its tuning and runs when its verdict holds, and per (setting, N,
    route) of symmetric memory's, and NCCL's when it is one f32 sum on one tree (NVLS, `tp_allreduce_nodes.nvls_tree`), the fewest and
    most tokens of its launches, every one GO.  On trtllm's node, `trtllm_node_record`."""
    if TRTLLM:
        return trtllm_node_record(doc, commit)
    g, env, p = doc["gate"], doc["environment"], doc["probes"]
    h7168 = doc["h7168"].get("ok") is True and doc["h7168"].get("same_as_glm53") is True
    spawns, logs = ("served", "served_again", *(("h7168",) if h7168 else ())), doc.get("nccl_log", {})
    nccl, nvls = None, False
    if doc["nccl"]["ok"]:
        runs = sorted(doc["nccl_probes"]["runs"].items(), key=lambda kv: int(kv[0]))
        sizes = []
        for M, r in runs:
            ((algo, proto, channels),) = _nccl_tunings(doc, int(M))
            sizes.append({"N": HIDDEN, "M": int(M), "bytes": int(M) * HIDDEN * 2, "algo": algo, "proto": proto, "channels": channels,
                          "runs": [list(x) for x in r["runs"]], "trees": r["trees"]})
        (fit,) = {r["fit"] for _, r in runs}
        nccl = json.loads(json.dumps({"fit": fit, "sizes": sizes}))
        try:
            nvls = TN.nvls_tree(nccl, WORLD) is not None
        except ValueError:
            nvls = False
    spans: dict[tuple[str, int, str], list[tuple[int, bool]]] = {}
    for c in doc["case_list"]:
        route = c.get("comm")
        if c["spawn"] in spawns and (route == "symm_mem_comm" or (route == "pynccl_comm" and nvls)):
            spans.setdefault((c["setting"], c["H"], route), []).append((c["M"], doc["cases"][c["key"]]["ok"]))
    phases = ("probe", "again", *(("h7168_probe",) if h7168 else ()))
    versions = sorted({v for log in logs.values() for v in log.get("version", [])})
    rec = {"schema": TN.NODE_SCHEMA, "device": {"name": g["name"], "compute_capability": g["compute_cap"], "sms": g["sms"]},
           "world": WORLD, "versions": {"driver": g.get("driver"), "nccl": versions[0] if len(versions) == 1 else None,
                                        **{k: env.get(k) for k in ("torch", "vllm", "flashinfer")}},
           "multimem": {"trees": p["trees"], "ftz": p["ftz"],
                        "probes": sorted({(c["H"], c["M"]) for c in doc["case_list"] if c["phase"] in phases})},
           "nccl": nccl,
           "routes": [{"setting": s, "N": n, "route": r, "lo": min(m for m, _ in ms), "hi": max(m for m, _ in ms), "run_records": []}
                      for (s, n, r), ms in sorted(spans.items()) if all(ok for _, ok in ms)],
           "source": [{"run_record": None, "commit": commit}]}
    rec["multimem"]["probes"] = [list(x) for x in rec["multimem"]["probes"]]
    return TN.check_node_record(json.loads(json.dumps(rec)), cited=False)


def trtllm_node_record(doc: dict[str, Any], commit: str | None = None) -> dict[str, Any]:
    """The node record of trtllm's node (no multimem): the device and versions; the sizes vLLM's dispatch read (``dispatch``: the
    communicators' FlashInfer limit and custom all-reduce ``max_size``, the fused budget, no symmetric memory); NCCL's bf16 fit with
    per probed M its tuning and decoded runs; and per route the fewest and most tokens of its GO launches at each of its statics:
    the fused call's shot, cluster (`decide_geometry`) and contraction (`AllReduceRmsNormTrtllm_v1`), FlashInfer's all-reduce's shot
    (`AllReduceTrtllm_v1`), NCCL's ring and channels (`AllReduceNcclRing_v1`), each as `tp_allreduce_trtllm.check_stated` holds it."""
    g, env, logs = doc["gate"], doc["environment"], doc.get("nccl_log", {})
    comms, ring = doc["communicators"]["served"], doc["nccl_ring"]
    runs = sorted(doc["nccl_probes"]["runs"].items(), key=lambda kv: int(kv[0]))
    sizes = []
    for M, r in runs:
        ((algo, proto, channels),) = _nccl_tunings(doc, int(M))
        sizes.append({"N": HIDDEN, "M": int(M), "bytes": int(M) * HIDDEN * 2, "algo": algo, "proto": proto, "channels": channels,
                      "runs": [list(x) for x in r["runs"]], "trees": r["trees"]})
    spans: dict[tuple, list[tuple[int, bool]]] = {}
    for c in doc["case_list"]:
        if c["spawn"] not in ("served", "served_again") or c["phase"] in NCCL_PROBE_PHASES:
            continue
        if c.get("path") == FUSED:
            key = ("fused", "AllReduceRmsNormTrtllm_v1",
                   json.dumps({"SHOT": c["shot"], "CLUSTER": c["cluster"], "FMA": bool(doc["fma"][str(c["shot"])])}))
        elif c.get("comm") == "fi_ar_comm":
            key = ("fi_ar_comm", "AllReduceTrtllm_v1", json.dumps({"SHOT": c["shot"]}))
        elif c.get("comm") == "pynccl_comm":
            key = ("pynccl_comm", "AllReduceNcclRing_v1", json.dumps({"RING": ring["ring"], "CHANNELS": ring["channels"]}))
        else:
            continue
        spans.setdefault((c["setting"], c["H"], *key), []).append((c["M"], doc["cases"][c["key"]]["ok"]))
    routes_ = [{"setting": s, "N": n, "route": r, "lo": min(m for m, _ in ms), "hi": max(m for m, _ in ms), "run_records": [],
                "definition": d, "statics": json.loads(st)}
               for (s, n, r, d, st), ms in spans.items() if all(ok for _, ok in ms)]
    versions = sorted({v for log in logs.values() for v in log.get("version", [])})
    rec = {"schema": TN.NODE_SCHEMA, "device": {"name": g["name"], "compute_capability": g["compute_cap"], "sms": g["sms"]},
           "world": WORLD, "versions": {"driver": g.get("driver"), "nccl": versions[0] if len(versions) == 1 else None,
                                        **{k: env.get(k) for k in ("torch", "vllm", "flashinfer")}},
           "multimem": None,
           "dispatch": {"fi_ar_max_bytes": comms["fi_ar_comm.max_workspace_size"], "fused_max_bytes": B300_FUSED_MAX_BYTES,
                        "custom_max_bytes": comms["ca_comm.max_size"], "symm_mem_max_bytes": None},
           "nccl": {"fit": "bf16", "sizes": sizes},
           "routes": sorted(routes_, key=lambda r: (r["setting"], r["N"], r["route"], r["lo"])),
           "source": [{"run_record": None, "commit": commit}]}
    return TT.check_stated(TN.check_node_record(json.loads(json.dumps(rec)), cited=False))


def _commit() -> str | None:
    """The source's commit, or None outside a git checkout (a run's record names it)."""
    try:
        r = C._run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent)
    except OSError:
        return None
    return r.stdout.strip() or None if r.returncode == 0 else None


def switch_cost(doc: dict[str, Any]) -> dict[str, float]:
    """Each M's time switched (the custom all-reduce) over served (multimem)."""
    served = {c["M"]: c.get("us") for c in doc["cases"].values() if c["spawn"] == "served" and c["path"] and "symm_mem_comm" in c["path"]}
    sw = {c["M"]: c.get("us") for c in doc["cases"].values() if c["spawn"] == "switch"}
    return {f"M{M}": round(sw[M] / served[M], 3) for M in sorted(set(served) & set(sw)) if sw[M] and served[M]}


# ------------------------------------------------------------------------------------------------------------------------- run
def gate(min_driver: int, want_cc: str, want_sms: int) -> dict[str, Any]:
    import torch

    rec = C.gate(min_driver, want_cc, want_sms)
    n = torch.cuda.device_count()
    names = [torch.cuda.get_device_name(i) for i in range(n)]
    rec.update(gpus=n, names=names, topology=C._run(["nvidia-smi", "topo", "-m"]).stdout[-4000:],
               jit_tools={t: shutil.which(t) for t in ("ninja", "nvcc")})
    rec["checks"].update(world=n >= WORLD, one_kind=len(set(names)) == 1, jit_tools=all(rec["jit_tools"].values()))
    rec["ok"] = all(rec["checks"].values())
    return rec


#: words past this many are saved compressed (``.npz``, its array ``out``)
SAVE_PLAIN_MAX = 1 << 24


def _save_words(outdir: Path, case_list: list[dict[str, Any]], comparisons: Sequence[dict[str, Any]] = (),
                keep: bool = False) -> list[str]:
    """Rank 0's words of every probe and (on the multimem node) of the served all-reduce at each probe's M (multimem's and NCCL's),
    beside the record; with `keep` (``--keep-words``) also every fused launch's (``<key>.normed``, ``<key>.residual``), every
    launch's of at most `SAVE_PLAIN_MAX` words and every launch whose words differ from its model or across ranks."""
    saved = []
    probed = {"allreduce": (*PROBE_M_AR, *NCCL_PROBE_M), "h7168": DSV4_PROBE_M}
    bad = {r["key"] for r in comparisons if r.get("mismatch") or r.get("rank_mismatch")}
    for c in case_list:
        kept = keep and (c["phase"] == "fused" or c["M"] * c["H"] <= SAVE_PLAIN_MAX or c["key"] in bad)
        if not (kept or c["phase"] in PROBE_PHASES + NCCL_PROBE_PHASES
                or (not TRTLLM and c.get("comm") in ("symm_mem_comm", "pynccl_comm") and c["M"] in probed.get(c["phase"], ()))):
            continue
        for name in ("out", "normed", "residual"):
            src = Path(c["out"]) / "rank0" / f"{name}.npy"
            if not src.exists():
                continue
            dst = outdir / "words" / f"{c['key'].replace('/', '_')}{'' if name == 'out' else '.' + name}.npy"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if c["M"] * c["H"] > SAVE_PLAIN_MAX:
                dst = dst.with_suffix(".npz")
                np.savez_compressed(dst, out=np.load(src))
            else:
                shutil.copyfile(src, dst)
            saved.append(str(dst.relative_to(outdir)))
    return saved


def run(a: argparse.Namespace) -> dict[str, Any]:
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.TemporaryDirectory(dir=a.scratch)
    work = Path(tmp.name)
    only = set(a.only.split(","))
    served: dict[str, Any]
    served = (workload_setting() if a.served == "workload" else
              {"setting": "custom-off", "disable_custom_all_reduce": True, "source": "--served custom-off"})
    sp = spawns(served["setting"])
    doc: dict[str, Any] = {"schema": SCHEMA, "argv": sys.argv, "quick": a.quick, "workload": WORKLOAD, "served": served,
                           "spawns": sp, "environment": G._environment(), "gate": gate(a.min_driver, a.want_cc, a.want_sms),
                           "errors": {}}
    print(f"[glm53-tp8-ar] gate {json.dumps({k: v for k, v in doc['gate'].items() if k != 'topology'})}", flush=True)
    if not doc["gate"]["ok"]:
        (outdir / RECORD).write_text(json.dumps(seal_record(doc, False), indent=1) + "\n")
        print("GLM53-TP8-ALLREDUCE GATE-FAIL", flush=True)
        raise SystemExit(3)
    for mod in ("flashinfer",):
        try:
            doc["environment"][mod] = __import__(mod).__version__
        except Exception as e:  # noqa: BLE001
            doc["environment"][mod] = f"unavailable: {e}"[:160]
    case_list = cases(a.quick, only, sp)
    for c in case_list:
        c.update(make_operands(work, c))
        if "screen" in c:
            print(f"[glm53-tp8-ar] {c['key']} screened {c['screen']}", flush=True)
    doc["case_list"] = [{k: v for k, v in c.items() if k not in ("ops", "out")} for c in case_list]
    print(f"[glm53-tp8-ar] served {json.dumps(served)}; {len(case_list)} launches on {WORLD} ranks in "
          f"{sorted({c['spawn'] for c in case_list})}", flush=True)
    doc["ranks"], doc["communicators"], doc["dispatch"], doc["comparisons"], doc["nccl_log"] = {}, {}, {}, [], {}
    for spawn, s in sp.items():
        cs = [c for c in case_list if c["spawn"] == spawn]
        if not cs:
            continue
        try:
            doc["ranks"][spawn] = spawn_ranks(work / spawn, s["env"], s["custom_all_reduce"], cs)
        except Exception as e:  # noqa: BLE001
            doc["errors"][f"{spawn}/ranks"] = _error(e)
            continue
        finally:
            doc["nccl_log"][spawn] = nccl_log(work / spawn)
        print(f"[glm53-tp8-ar] {spawn} NCCL {doc['nccl_log'][spawn]['version']} all-reduce tuning "
              f"{json.dumps([t for t in doc['nccl_log'][spawn]['tuning'] if t['func'] == 'AllReduce'])}", flush=True)
        for r in doc["ranks"][spawn]:
            doc["errors"].update({f"{spawn}/rank{r['rank']}/{k}": v for k, v in r["errors"].items()})
        doc["communicators"][spawn] = doc["ranks"][spawn][0].get("communicators")
        doc["dispatch"][spawn] = dispatch_check(s, [r.get("communicators") for r in doc["ranks"][spawn]])
        print(f"[glm53-tp8-ar] {spawn} ({s['setting']}, H {s['H']}): dispatch {'ok' if doc['dispatch'][spawn]['ok'] else 'DIFFERS'} "
              f"{json.dumps(doc['dispatch'][spawn]['differ'], default=str)} communicators "
              f"{json.dumps(doc['communicators'][spawn], default=str)}", flush=True)
    ran = [c for c in case_list if c["spawn"] in doc["ranks"]]
    if TRTLLM:
        doc["nccl_ring"] = nccl_ring_of(doc["nccl_log"], sorted({c["M"] for c in ran if c.get("comm") == "pynccl_comm"}))
        print(f"[glm53-tp8-ar] NCCL ring {json.dumps(doc['nccl_ring'])}", flush=True)
    doc["probes"] = probe_analysis(ran)
    doc["h7168_probes"] = probe_analysis(ran, ("h7168_probe",))
    trees, ftz = doc["probes"]["trees"], doc["probes"]["ftz"]
    pins = {"h7168": (doc["h7168_probes"]["trees"], doc["h7168_probes"]["ftz"])}
    for key, p in {**doc["probes"]["per_probe"], **doc["h7168_probes"]["per_probe"]}.items():
        print(f"[glm53-tp8-ar] {key} trees={[tree_str(t) for t in (p['trees'] or [None])]} ftz={p['ftz']} "
              f"flush words={json.dumps(p.get('words'))} {p.get('error', '')}", flush=True)
    doc["nccl_probes"] = nccl_analysis(ran)
    for key, p in doc["nccl_probes"]["per_probe"].items():
        print(f"[glm53-tp8-ar] {key} runs={p.get('runs')} undecoded={p.get('undecoded')} first_undecoded={p.get('first_undecoded')} "
              f"model={p['model']} fit={json.dumps(p.get('fit'))} chains={p.get('chains')} {p.get('error', '')}", flush=True)
    if TRTLLM:
        doc["nccl_layout"] = ring_layout_check(doc["nccl_probes"], doc["nccl_ring"])
        print(f"[glm53-tp8-ar] NCCL ring layout {json.dumps(doc['nccl_layout'])}", flush=True)
    for name, cs, (tr, fz) in (("bind", [c for c in case_list if c["spawn"] in GLM_SPAWNS], (trees, ftz)),
                               ("h7168_bind", [c for c in case_list if c["spawn"] == "h7168"], pins["h7168"])):
        try:
            doc[name] = bind_check(cs, tr, fz, doc.get("nccl_ring")) if cs else {"ok": None}
        except Exception as e:  # noqa: BLE001
            doc["errors"][name] = _error(e)
            doc[name] = {"ok": False}
    spawn_of = {c["key"]: c["spawn"] for c in ran}
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for res in ex.map(compare, jobs_of(ran, trees, ftz, pins, doc["nccl_probes"]["runs"], doc.get("nccl_ring"))):
            if "error" in res:
                doc["errors"][f"{spawn_of[res['key']]}/compare/{res['key']}"] = res["error"]
            else:
                doc["comparisons"].append(res)
    doc["words"] = _save_words(outdir, ran, doc["comparisons"], getattr(a, "keep_words", False))
    if TRTLLM:
        doc["geometry"] = decide_geometry(doc)
        for key, r in sorted((r["key"], r) for r in doc["comparisons"] if "fits" in r):
            print(f"[glm53-tp8-ar] fused {key} residual!={r['mismatch']} fits={json.dumps(r['fits'])} differ={json.dumps(r['differ'])}",
                  flush=True)
        print(f"[glm53-tp8-ar] geometry {json.dumps(doc['geometry'])}", flush=True)
    doc["fma"] = {str(s): fma_of(_shot_totals(doc, s)) for s in (1, 2)}
    doc["shot_totals"] = {str(s): _shot_totals(doc, s) for s in (1, 2)}
    doc["totals"] = {k: sum(r[k] for r in doc["comparisons"]) for k in TOTALS}
    doc["cases"] = case_verdicts(doc)
    doc["routes"] = routes(doc)
    doc["prefill"] = prefill_of(doc["routes"])
    doc["switch_cost"] = switch_cost(doc)
    for key, c in doc["cases"].items():
        t = c["totals"]
        print(f"[glm53-tp8-ar] case {key:18s} {'GO' if c['ok'] else 'NO-GO':5s} M={c['M']:4d} path={c['path']} words={t['words']}!={t['mismatch']} "
              f"normed={t['normed_words']} fma1!={t['fma1_mismatch']} fma0!={t['fma0_mismatch']} differ={t['fma_differ']} "
              f"ranks!={t['rank_mismatch']} ref={t['reference']} twin!={t['twin_mismatch']} us={c.get('us')}", flush=True)
    print(f"[glm53-tp8-ar] routes {json.dumps(doc['routes'])} switch cost (us switched / served) {json.dumps(doc['switch_cost'])}", flush=True)
    doc["h7168"] = h7168_verdict(doc)
    doc["nccl"] = nccl_verdict(doc)
    for M, n in doc["nccl"].get("M", {}).items():
        print(f"[glm53-tp8-ar] nccl M={M} runs={n['runs']} model={n['model']} chains={n['chains']} tuning={json.dumps(n['tuning'])}",
              flush=True)
    ok = _verdict(doc)
    doc["coverage"] = coverage(doc, ok)
    for row in doc["coverage"]:
        print(f"[glm53-tp8-ar] covered {row['setting']} N={row['N']} {row['route']} M={row['M']}", flush=True)
    if getattr(a, "register", None):
        doc["register"] = register_verdict(doc)
        if doc["register"]["ok"]:
            rec = node_record(doc, _commit())
            Path(a.register).write_text(json.dumps(rec, indent=1) + "\n")
            node = (f"dispatch={json.dumps(rec['dispatch'])}" if TRTLLM else
                    f"trees={'|'.join(sorted({tree_str(t) for t in trees}))} ftz={ftz}")
            shown_routes = [(r["route"], r["lo"], r["hi"], *([r["statics"]] if TRTLLM else [])) for r in rec["routes"]]
            print(f"GLM53-TP8-NODE-RECORD GO {a.register} {node} nccl={rec['nccl'] and rec['nccl']['fit']} "
                  f"routes={json.dumps(shown_routes)}", flush=True)
        else:
            print("GLM53-TP8-NODE-RECORD NO-GO: no node record", flush=True)
    doc = seal_record(doc, ok)
    (outdir / RECORD).write_text(json.dumps(doc, indent=1, default=str) + "\n")
    tmp.cleanup()
    h = doc["h7168"]
    word = {True: "GO", False: "NO-GO", None: "skipped"}
    shown = lambda ts: "|".join(sorted({tree_str(t) for t in ts})) if ts else "none"  # noqa: E731
    print(f"GLM53-TP8-ALLREDUCE {'GO' if doc['ok'] else 'NO-GO'} {doc['digest']} served={served['setting']} "
          f"prefill={doc['prefill'] or 'none'} trees={shown(trees)} ftz={ftz} fma={json.dumps(doc['fma'])} h7168={word[h['ok']]} "
          f"h7168_trees={'same' if h.get('same_as_glm53') else shown(h.get('trees'))} h7168_ftz={h.get('ftz')} "
          f"nccl={word[doc['nccl']['ok']]} nccl_models={sorted({n['model'] for n in doc['nccl'].get('M', {}).values()})} "
          + (f"geometry={json.dumps({s: g.get('max_threads') for s, g in doc['geometry'].items()})} "
             f"ring={doc['nccl_ring']['ring']}x{doc['nccl_ring']['channels']} " if TRTLLM else "")
          + f"totals={json.dumps(doc['totals'])} no-go cases={[k for k, c in doc['cases'].items() if not c['ok']]} "
          f"errors={sorted(doc['errors'])}", flush=True)
    return doc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GLM-5.3's TP8 all-reduces on this 8-GPU Hopper node against their Programs")
    ap.add_argument("--out", required=True, help=f"directory for {RECORD} and the probes' words")
    ap.add_argument("--scratch", default=None, help="parent of the scratch directory (operands, every rank's words); default the system temp")
    ap.add_argument("--min-driver", type=int, default=575)
    ap.add_argument("--want-cc", default="9.0")
    ap.add_argument("--want-sms", type=int, default=132)
    ap.add_argument("--workers", type=int, default=C.cpu_workers())
    ap.add_argument("--quick", action="store_true",
                    help=f"fused M in {QUICK_FUSED_M}, all-reduce M in {QUICK_AR_M}, switch M in {QUICK_SWITCH_M}, h7168 M in "
                         f"{QUICK_DSV4_AR_M}, with every probe")
    ap.add_argument("--served", choices=SERVED, default="workload",
                    help="the served spawns' setting: the workload's disable_custom_all_reduce (default), or custom-off, the two GO "
                         "runs' (tp_allreduce.CAPTURE_RUNS)")
    ap.add_argument("--only", default=None, help=f"comma list of phases: {', '.join(PHASES)} (default all; --register's "
                                                  f"{', '.join(REGISTER_PHASES)})")
    ap.add_argument("--register", default=None, metavar="RECORD.json",
                    help="write this node's record (tp_allreduce_nodes.check_node_record) there when its probes hold one; exit 0 then")
    ap.add_argument("--keep-words", action="store_true",
                    help="also keep rank 0's words of every fused launch, of every launch of at most 2^24 words and of every launch "
                         "differing from its model")
    a = ap.parse_args(argv)
    use_profile(a.want_cc)
    a.only = a.only or ",".join(REGISTER_PHASES if a.register else PHASES)
    doc = run(a)
    return 0 if (doc["register"]["ok"] if a.register else doc["ok"]) else 1


if __name__ == "__main__":
    sys.exit(main())
