"""One training step as a Program: the forward, the backward and the optimizer of an ordinary `nn.Module`, derived through the same
front door as a served model (`derive_graph.derive_graph`), with the training rules (`rules/training.py`) added to the default ones.

    step_program(model, loss_fn, optimizer, example_batch, mode="reference", cc=None) -> Program | Unsupported
    structure_program(model, loss_fn, optimizer, example_batch, cc=cc) -> Program | Unsupported   the step at a cc, cells unread
    steps_program(step_fns, model, example_batch, measured=i, optimizers=opts) -> Program | Unsupported   consecutive steps

The step is one function of everything a step reads,

    (params, exp_avg, exp_avg_sq, decay, neg_step_size, bc2_sqrt, buffers, batch) -> (loss, params', exp_avg', exp_avg_sq')

built with `torch.func.functional_call` and `grad_and_value`, the optimizer a function (`AdamW.update`), and traced as one joint ATen
graph on fake tensors (`make_fx` of the functionalized step, SDPA's math path), which `derive_graph` derives. No value is read:
the parameters, the optimizer state, the step's three host scalars (`AdamW.scalars`), the module's buffers and the batch are the
Program's inputs, in that order, each tensor one parameter named after it (`param_<fqn>`, `exp_avg_<fqn>`, ...). The parameters
are the Program's theta (`Program.theta`: the start's weights); the optimizer state, the scalars and the batch are not.

At a compute capability (`cc`) the step is traced as that GPU runs it (`export_step(..., gpu=True)`): a `Tensor.is_cuda` the step's
own code reads is True, so it takes its CUDA branches (`x.bfloat16() if x.is_cuda else x.float()` is bf16); an attention call
the card gives its flash kernel is that kernel's op, which autograd pairs with the kernel's backward, one it gives its
memory-efficient kernel is that kernel's op, which no rule lowers, and one whose kernel the trace can't name is refused
(`_CardSdpa`, which takes torch's attention settings at their defaults: a step exported otherwise is refused); and the two
settings its calls run under that the traced graph doesn't show are the rules': TF32 (cuda.matmul.allow_tf32, `tf32`) and
deterministic algorithms (`deterministic`), which the flash backward reads.

A node no rule lowers is `Unsupported`, as for any derivation. `step_report(..., survey=True)` instead lowers every node it can and
takes each refused one's output as a field of the `run` input (a hole, `rules.training_survey`), and returns a `StepSurvey`: every
refusal at once and the census of everything else, without a Program. A hole is a value no gate checks, which a prover would
choose, so a Program with holes is no statement (`check_identity` refuses it); `step_program` never surveys.

Consecutive steps of one run, each any ``step_fn(model, batch, optimizers)`` with torch's own optimizers, are traced as one graph
by `export_steps` (`train_trace`: on a fake copy of the model and fresh copies of the optimizers, its markers giving each node's
step and phase), and derived as one Program by `steps_program`.

A witness block is a `query_ast.GateSet` over the step Program: its gates are `GateSet.size()`, and its reads beyond the start's
weights are `in_bits_beyond_theta(program, gates)`.
"""

from __future__ import annotations

import contextlib
import keyword
import math
import os
import re
import sys
import types
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import torch
import torch.nn.functional as F
import torch.utils._pytree as pytree
from torch.func import functional_call, grad_and_value
from torch.overrides import TorchFunctionMode
from verity.circuits import parts
from verity.circuits.boundary import gate_width, in_gates
from verity.circuits.defs import PrimitiveDefinition
from verity.circuits.program import Program, is_input
from verity.circuits.query_ast import GateSet
from verity.circuits.census import census

from verity_torch.frontend.derive_graph import derive_graph
from verity_torch.frontend.outcomes import Unsupported
from verity_torch.frontend.report import DeriveReport
from verity_torch.frontend.rules.base import RuleSet


@dataclass(frozen=True)
class AdamW:
    """`torch.optim.AdamW(foreach=False)`'s step on CPU (`_single_tensor_adam`: not capturable, not fused, no amsgrad, no maximize)
    as a function of (param, grad, exp_avg, exp_avg_sq) and the step's host scalars, each line one ATen op:

        p1 = p * decay                          `param.mul_(1 - lr * weight_decay)` (skipped at weight decay 0, as torch does)
        m1 = m.lerp(g, 1 - beta1)               `exp_avg.lerp_(grad, 1 - beta1)`
        v1 = (v * beta2).addcmul(g, g, 1 - beta2)
        denom = v1.sqrt() / bc2_sqrt + eps
        p2 = p1 + neg_step_size * m1 / denom    `param.addcdiv_(exp_avg, denom, value=-step_size)`: self + (value * t1) / t2

    The host scalars are the Python floats torch computes once a step from the step count t (`scalars`), which its kernels read
    as f32 words; they are inputs of the step, so one Program serves every step."""
    lr: float = 1e-3
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 1e-2

    SCALARS = ("decay", "neg_step_size", "bc2_sqrt")

    @classmethod
    def from_torch(cls, opt: torch.optim.Optimizer) -> AdamW:
        """The hyperparameters of a `torch.optim.AdamW` with one parameter group and the defaults this function computes."""
        if not isinstance(opt, torch.optim.AdamW) or len(opt.param_groups) != 1:
            raise ValueError("a torch.optim.AdamW with one parameter group")
        g = opt.param_groups[0]
        for k in ("amsgrad", "maximize", "capturable", "differentiable"):
            if g.get(k):
                raise ValueError(f"AdamW with {k}=True is not this function")
        return cls(lr=float(g["lr"]), betas=(float(g["betas"][0]), float(g["betas"][1])), eps=float(g["eps"]),
                   weight_decay=float(g["weight_decay"]))

    def scalars(self, step: int) -> dict[str, float]:
        """The host's Python floats at step `step` (1 for the first): `1 - lr * weight_decay`, `-(lr / (1 - beta1 ** t))` and
        `(1 - beta2 ** t) ** 0.5`; f32 inputs of the step, rounded as torch's kernels round them (`Scalar::to<float>`)."""
        b1, b2 = self.betas
        return {"decay": 1 - self.lr * self.weight_decay, "neg_step_size": -(self.lr / (1 - b1 ** step)),
                "bc2_sqrt": (1 - b2 ** step) ** 0.5}

    def update(self, p: torch.Tensor, g: torch.Tensor, m: torch.Tensor, v: torch.Tensor, decay: torch.Tensor,
               neg_step_size: torch.Tensor, bc2_sqrt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b1, b2 = self.betas
        if self.weight_decay != 0:
            p = p * decay
        m = m.lerp(g, 1 - b1)
        v = (v * b2).addcmul(g, g, value=1 - b2)
        denom = v.sqrt() / bc2_sqrt + self.eps
        return p + neg_step_size * m / denom, m, v


class _Loss(torch.nn.Module):
    def __init__(self, model: torch.nn.Module, loss_fn: Callable) -> None:
        super().__init__()
        self.model, self.loss_fn = model, loss_fn

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        return self.loss_fn(self.model, batch)


@dataclass
class StepLayout:
    """Which Program input and output is which: the parameters' and buffers' fqns in order, the host scalars, the batch; and how
    the step was traced: as a GPU runs it (`gpu`), and then with cuda.matmul.allow_tf32 on (`tf32`) and under deterministic
    algorithms (`deterministic`). Of consecutive steps (`export_steps`), whose graph reads the parameters and buffers as its
    attributes: each such attribute as (kind, fqn, aliases) (`attrs`), the optimizer state after the steps (`state`: optimizer,
    param, key, shape and dtype), the step measured (`measured`; None: the steps are not marked) and whether the first of them
    is not the run's first (`mid_run`)."""
    params: list[str]
    buffers: list[str]
    scalars: tuple[str, ...]
    inputs: list[str]
    outputs: list[str]
    gpu: bool = False
    tf32: bool = False
    deterministic: bool = False
    attrs: dict[str, tuple[str, str, tuple[str, ...]]] = field(default_factory=dict)
    state: list[dict] = field(default_factory=list)
    measured: int | None = None
    mid_run: bool = False

    def to_json(self) -> dict:
        return {"params": self.params, "buffers": self.buffers, "scalars": list(self.scalars), "inputs": self.inputs,
                "outputs": self.outputs}


def _ident(s: str) -> str:
    s = re.sub(r"\W", "_", s)
    return s + "_" if keyword.iskeyword(s) else s


_TORCH_DIR = os.path.dirname(torch.__file__) + os.sep


class _TF32Seen(TorchFunctionMode):
    """Collects the cuda.matmul.allow_tf32 each torch call of the traced step runs under."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: set[bool] = set()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        self.seen.add(bool(torch.backends.cuda.matmul.allow_tf32))
        return func(*args, **(kwargs or {}))


def _deterministic() -> bool:
    """Whether the flash attention backward runs its deterministic algorithm now: torch.use_deterministic_algorithms on and not
    warn-only, under which the kernel runs its non-deterministic one and warns. It is the one kernel of a step that reads it."""
    return torch.are_deterministic_algorithms_enabled() and not torch.is_deterministic_algorithms_warn_only_enabled()


#: the dtypes of q, k and v the flash kernel takes, and the memory-efficient kernel from sm_80 (cuDNN's are the flash kernel's)
_FLASH, _FUSED = (torch.float16, torch.bfloat16), (torch.float16, torch.bfloat16, torch.float32)

#: the backends `torch.backends.cuda` switches, each read by `<name>_sdp_enabled()` and set by `enable_<name>_sdp`
_SDP_BACKENDS = ("flash", "mem_efficient", "math", "cudnn")
#: torch's default priority order of the backends, by `SDPBackend` name (the last is the backend of non-CUDA devices)
_SDP_ORDER = ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "MATH", "CUDNN_ATTENTION", "OVERRIDEABLE")


def _sdp_unlike_card() -> list[str]:
    """torch's attention settings now that differ from those `_CardSdpa` takes, each with its cure: every backend switched on,
    the backends in torch's default priority order, and no flash attention implementation activated, so that the flash op is
    the FA2 kernel the rules lower. The order is read from `torch._C`, which has no public getter for it at the pinned torch."""
    import torch.nn.attention as attention
    from torch.nn.attention import SDPBackend

    unlike = []
    if off := [n for n in _SDP_BACKENDS if not getattr(torch.backends.cuda, f"{n}_sdp_enabled")()]:
        unlike.append(", ".join(f"torch.backends.cuda.enable_{n}_sdp" for n in off) + " off: export it with each on")
    if (order := tuple(SDPBackend(i).name for i in torch._C._get_sdp_priority_order())) != _SDP_ORDER:
        unlike.append(f"the backends' priority order {list(order)}, not torch's default {list(_SDP_ORDER)}: export it outside "
                      "any `sdpa_kernel(..., set_priority=True)`")
    if (impl := attention.current_flash_attention_impl()) is not None:
        unlike.append(f"the flash attention implementation {impl!r} activated: call "
                      "torch.nn.attention.restore_flash_attention_impl() before the export")
    return unlike


def _efficient_takes(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None, gqa: bool) -> bool:
    """Whether torch's memory-efficient kernel takes a 4-D call of one dtype of `_FUSED` on a card of sm_80 to sm_121, as
    `can_use_mem_efficient_attention` decides for dense inputs; a grouped-query call (`gqa`) is not decided here: False."""
    a = 4 if q.dtype == torch.float32 else 8   # `minimum_gemm_alignment`: 128 bits of the dtype, and at least 4
    D, Dv = q.shape[-1], v.shape[-1]
    return (not gqa and k.shape[-1] == D and D > 0 and Dv > 0 and D % a == 0 and Dv % a == 0
            and all(t.storage_offset() % a == 0 and t.stride(-1) == 1 for t in (q, k, v)) and (mask is None or mask.stride(-1) == 1)
            and q.shape[-2] > 0 and k.shape[-2] > 0 and q.shape[0] == k.shape[0] == v.shape[0]
            and (q.shape[1] == k.shape[1] == v.shape[1] or (q.shape[1] > 0 and k.shape[1] == v.shape[1] == 1)))


class _CardSdpa(TorchFunctionMode):
    """`F.scaled_dot_product_attention` as torch's composite dispatches it on a CUDA device of sm_80 to sm_121 whose order of
    backends is torch's default, flash, memory-efficient, math and cuDNN (torch puts cuDNN first only on some sm_9x and sm_10x
    cards), every backend enabled and no flash attention implementation activated (`export_step` refuses a step exported
    otherwise). A call with 3-D q, k and v is the call
    on a batch of one, its output that batch's. A call with no mask whose q, k and v are 4-D f16 or bf16 tensors is the flash
    kernel's op, `aten._scaled_dot_product_flash_attention`, at the head dim padded to a multiple of 8 and the scale written out
    (1 / sqrt(D) by default), its output cut back to D; autograd pairs it with
    `aten._scaled_dot_product_flash_attention_backward`. Another 4-D call of one dtype of `_FUSED` that the memory-efficient
    kernel takes (`_efficient_takes`) is that kernel's op, `aten._scaled_dot_product_efficient_attention`, its mask as the
    composite hands it over, which no rule lowers; one it doesn't take is refused (`ValueError`), naming the call, since it is
    then a card's math path only by checks this trace doesn't read. Only a call no fused kernel takes, its q, k and v not all
    4-D of one such dtype, is left to the trace, which decomposes it to the math path. Collects whether each call it sends to
    the flash kernel ran under deterministic algorithms, which the kernel's backward reads."""

    def __init__(self) -> None:
        super().__init__()
        self.deterministic: set[bool] = set()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is not F.scaled_dot_product_attention:
            return func(*args, **kwargs)
        call = {**dict(zip(("query", "key", "value", "attn_mask", "dropout_p", "is_causal"), args)), **kwargs}
        q, k, v, mask = call["query"], call["key"], call["value"], call.get("attn_mask")
        if all(t.dim() == 3 for t in (q, k, v)):
            q, k, v = (t.unsqueeze(0) for t in (q, k, v))
            while mask is not None and mask.dim() < 4:
                mask = mask.unsqueeze(0)
        if any(t.dim() != 4 for t in (q, k, v)) or len({t.dtype for t in (q, k, v)}) != 1 or q.dtype not in _FUSED:
            return func(*args, **kwargs)
        out = self._fused(q, k, v, mask, call)
        return out.squeeze(0) if q.dim() != call["query"].dim() else out

    def _fused(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None, call: dict) -> torch.Tensor:
        scale, dropout_p, is_causal = call.get("scale"), call.get("dropout_p", 0.0), call.get("is_causal", False)
        if mask is not None or q.dtype not in _FLASH:
            if not _efficient_takes(q, k, v, mask, call.get("enable_gqa", False)):
                raise ValueError(f"export_step: an attention call of q {list(q.shape)} {q.dtype}"
                                 f"{' with a mask' if mask is not None else ''} is not one torch's flash kernel takes, nor its "
                                 "memory-efficient kernel by the checks this trace reads, and no kernel is claimed for it")
            if mask is not None:
                if mask.dtype == torch.bool:
                    mask = torch.where(mask, 0.0, torch.scalar_tensor(-math.inf, dtype=q.dtype, device=mask.device))
                if not (mask.stride(-1) == 1 and all(s % 8 == 0 for s in mask.stride()[:-1])):
                    L = mask.shape[-1]
                    mask = F.pad(mask, (0, 8 - L % 8))[..., :L]
                mask = mask.expand(q.shape[0], q.shape[1], q.shape[2], k.shape[2])
            lse = torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v) + ((mask,) if mask is not None else ()))
            return torch.ops.aten._scaled_dot_product_efficient_attention(q, k, v, mask, lse, dropout_p, is_causal, scale=scale)[0]
        self.deterministic.add(_deterministic())
        D = q.shape[-1]
        pad = -D % 8
        if pad:
            q, k, v = (F.pad(t, (0, pad)) for t in (q, k, v))
        out = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, dropout_p, is_causal, False,
                                                                 scale=1.0 / math.sqrt(D) if scale is None else scale)[0]
        return out[..., :D] if pad else out


@contextlib.contextmanager
def _patched(owner, name: str, value):
    """``owner.name = value`` for the block. Afterwards ``owner`` holds under ``name`` what it held itself before: that attribute
    again, or none where it inherited the name, which it then inherits again."""
    absent = object()
    prior = vars(owner).get(name, absent)
    setattr(owner, name, value)
    try:
        yield
    finally:
        if prior is absent:
            delattr(owner, name)
        else:
            setattr(owner, name, prior)


@contextlib.contextmanager
def _gpu_branches():
    """The step as a GPU runs it, on meta tensors: a `Tensor.is_cuda` read from outside torch is True (torch's own reads keep the
    meta tensor's answer, so its dispatch is unchanged) and attention is dispatched as the card dispatches it (`_CardSdpa`); yields
    the set of TF32 settings the step's calls ran under and the set of deterministic-algorithms settings its flash attention calls
    ran under."""
    # read from the class this is the descriptor, where torch's stubs give the bool an instance answers with
    base = cast(types.GetSetDescriptorType, torch._C.TensorBase.is_cuda)

    def is_cuda(t: torch.Tensor) -> bool:
        return True if not sys._getframe(1).f_code.co_filename.startswith(_TORCH_DIR) else base.__get__(t)

    with _patched(torch.Tensor, "is_cuda", property(is_cuda)), _TF32Seen() as tf32, _CardSdpa() as sdpa:
        yield tf32.seen, sdpa.deterministic


def export_step(model: torch.nn.Module, loss_fn: Callable, optimizer: AdamW | torch.optim.Optimizer, example_batch: torch.Tensor, *,
                gpu: bool = False) -> tuple[torch.fx.GraphModule, list[torch.Tensor], StepLayout]:
    """The step's joint ATen graph (a `make_fx` `GraphModule`), its example inputs (meta tensors) and its `StepLayout`. `gpu`: traced
    as a GPU runs it (`_gpu_branches`): its CUDA branches, its attention the card's fused kernel where the card takes one, and the
    layout's `tf32` and `deterministic` the cuda.matmul.allow_tf32 its calls and the deterministic algorithms its flash attention
    ran under, each of which must be one setting for the whole step (a step that changes one between calls is refused). A `gpu`
    step exported with an attention backend switched off, the backends in another priority order or a flash attention
    implementation activated is refused (`_sdp_unlike_card`): the trace enters `sdpa_kernel(SDPBackend.MATH)`, under which the
    step's own switches can't be read, and `_CardSdpa` takes torch's defaults."""
    from torch.fx.experimental.proxy_tensor import make_fx
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if gpu and (unlike := _sdp_unlike_card()):
        raise ValueError("export_step: a step traced as a GPU runs it takes torch's attention settings at their defaults, and "
                         f"this one is exported with {'; and with '.join(unlike)}")

    adamw = AdamW.from_torch(optimizer) if isinstance(optimizer, torch.optim.Optimizer) else optimizer
    wrap = _Loss(model, loss_fn)
    pnames = [n for n, _ in wrap.named_parameters()]
    bnames = [n for n, _ in wrap.named_buffers()]
    P, NB = len(pnames), len(bnames)
    scalars = AdamW.SCALARS

    def step(*flat):
        params = dict(zip(pnames, flat[:P]))
        ms, vs = flat[P:2 * P], flat[2 * P:3 * P]
        decay, neg_step_size, bc2_sqrt = flat[3 * P:3 * P + 3]
        bufs = dict(zip(bnames, flat[3 * P + 3:3 * P + 3 + NB]))
        batch = flat[-1]
        grads, loss = grad_and_value(lambda p: functional_call(wrap, (p, bufs), (batch,)))(params)
        new_p, new_m, new_v = [], [], []
        for i, n in enumerate(pnames):
            p2, m2, v2 = adamw.update(params[n], grads[n], ms[i], vs[i], decay, neg_step_size, bc2_sqrt)
            new_p.append(p2)
            new_m.append(m2)
            new_v.append(v2)
        return (loss, *new_p, *new_m, *new_v)

    def meta(t: torch.Tensor) -> torch.Tensor:
        return torch.empty(t.shape, dtype=t.dtype, device="meta")

    tensors = dict(wrap.named_parameters())
    btensors = dict(wrap.named_buffers())
    # one distinct tensor per input: make_fx binds a tensor object passed twice to its last placeholder
    metas = ([meta(tensors[n]) for _ in range(3) for n in pnames] + [torch.empty((), dtype=torch.float32, device="meta") for _ in scalars]
             + [meta(btensors[n]) for n in bnames] + [meta(example_batch)])
    short = [n.removeprefix("model.") for n in pnames]
    bshort = [n.removeprefix("model.") for n in bnames]
    inputs = ([_ident(f"param_{n}") for n in short] + [_ident(f"exp_avg_{n}") for n in short] + [_ident(f"exp_avg_sq_{n}") for n in short]
              + list(scalars) + [_ident(f"buf_{n}") for n in bshort] + ["batch"])
    outputs = ["loss"] + [f"param:{n}" for n in short] + [f"exp_avg:{n}" for n in short] + [f"exp_avg_sq:{n}" for n in short]
    branches: contextlib.AbstractContextManager[tuple[set[bool], set[bool]]] = (
        _gpu_branches() if gpu else contextlib.nullcontext((set(), set())))
    with sdpa_kernel(SDPBackend.MATH), branches as (tf32, deterministic):
        gm = make_fx(torch.func.functionalize(step, remove="mutations"), tracing_mode="fake")(*metas)
    for seen, setting in ((tf32, "cuda.matmul.allow_tf32"), (deterministic, "torch.use_deterministic_algorithms")):
        if len(seen) > 1:
            raise ValueError(f"export_step: the step changes {setting} between its calls, and the rules take one setting for the "
                             "whole step: set it once, outside the step")
    return gm, metas, StepLayout(short, bshort, scalars, inputs, outputs, gpu=gpu,
                                 tf32=gpu and (tf32.pop() if tf32 else bool(torch.backends.cuda.matmul.allow_tf32)),
                                 deterministic=gpu and (deterministic.pop() if deterministic else _deterministic()))


@dataclass(frozen=True)
class StepSurvey:
    """A step's survey (`step_report(..., survey=True)`): what its rules refuse, every op at once, and the census of the rest. It
    holds no Program: the one it counts takes each refused node's outputs from fields of the `run` input that no gate checks."""
    unsupported: Unsupported | None   # the step's refusal (`step_program`'s); None: the step derives, and the survey has no holes
    holes: list[dict]                 # each refused node: node, op, reason, hint and its `run` fields
    census: dict | None               # `verity.circuits.census.census` of the step with its holes; None when `refused`
    primitives: dict[str, PrimitiveDefinition]   # the primitives it calls, by id: what a census prices
    theta: dict                       # theta's input names, input nodes and bits
    layout: StepLayout
    refused: Unsupported | None = None   # a refusal no hole stands in for (outside the rules): no census


def step_report(model: torch.nn.Module, loss_fn: Callable, optimizer: AdamW | torch.optim.Optimizer, example_batch: torch.Tensor, *,
                mode: str = "reference",
                survey: bool = False, rules: RuleSet | None = None, cc: tuple[int, int] | None = None, name: str = "TrainStep",
                exported: tuple[torch.fx.GraphModule, list[torch.Tensor], StepLayout] | None = None,
                structure: bool = False) -> DeriveReport | StepSurvey:
    """`step_program`'s derivation report. `rules`: the rule set (default `rules.training.training_rules(cc=cc, tf32=...,
    deterministic=...)`, with the step's two settings at a `cc`). `exported`: `export_step`'s result, at a `cc` traced as the GPU runs it (`gpu=True`).
    `survey`: a `StepSurvey` instead, of the step derived with every refused node a hole (`rules.training_survey.survey`).
    `structure`, at a `cc`: `structure_program`'s report, with `training_rules(cc=cc, structure=True)`, and its Program's
    `annotations["train_step"]["structure"]` True (no other step's annotation has the key)."""
    from verity_torch.frontend.rules.training import training_rules
    from verity_torch.frontend.rules.training_survey import (
        survey as survey_graph,
    )

    if rules is not None and cc is not None:
        raise ValueError("step_report: pass rules or cc, not both (training_rules(cc=...) is the rule set cc names)")
    if structure and (cc is None or survey):
        raise ValueError("step_report: a structure derivation is of a step at a cc, and has no survey")
    gpu = cc is not None
    gm, metas, layout = exported if exported is not None else export_step(model, loss_fn, optimizer, example_batch, gpu=gpu)
    if gpu and not layout.gpu:
        raise ValueError("step_report: at a cc the step is the GPU's, its CUDA branches, its attention kernel and its settings: "
                         "export it with export_step(..., gpu=True)")
    ruleset = rules if rules is not None else (training_rules(cc=cc, structure=True) if structure else
                                               training_rules(cc=cc, tf32=layout.tf32, deterministic=layout.deterministic))
    theta = layout.inputs[:len(layout.params)]
    rep = derive_graph(gm, metas, mode=mode, rules=ruleset, name=name, input_names=layout.inputs, theta=theta)
    ann = {**layout.to_json(), **({"structure": True} if structure else {})}
    rep.provenance["train_step"] = ann
    if rep.program is not None:
        rep.program.annotations["train_step"] = ann
    if not survey:
        return rep
    holes, prog = ([], rep.program) if rep.program is not None else survey_graph(gm, metas, mode=mode, rules=ruleset, name=name,
                                                                                 input_names=layout.inputs, theta=theta)
    if isinstance(prog, Unsupported):
        return StepSurvey(rep.unsupported, holes, None, {}, {}, layout, refused=prog)
    nodes = prog.root.body.nodes
    return StepSurvey(rep.unsupported, holes, census(prog), primitives(prog), {
        "names": list(prog.theta), "input_nodes": len(prog.root.theta),
        "bits": sum(nodes[i].n * nodes[i].fn.ret.w for i in prog.root.theta)}, layout)


def primitives(prog: Program) -> dict[str, PrimitiveDefinition]:
    """The primitives `prog` calls, at any depth, by id: what a census (`verity.circuits.census.census`) prices."""
    out, seen, stack = {}, set(), [prog.root]
    while stack:
        fn = stack.pop()
        if id(fn) in seen:
            continue
        seen.add(id(fn))
        if isinstance(fn, PrimitiveDefinition):
            out[fn.id] = fn
        else:
            stack.extend(nd.fn for nd in fn.body.nodes)
    return out


def step_program(model: torch.nn.Module, loss_fn: Callable, optimizer: AdamW | torch.optim.Optimizer, example_batch: torch.Tensor, *,
                 mode: str = "reference", cc: tuple[int, int] | None = None) -> Program | Unsupported:
    """One training step of `model` as a `Program`, or the `Unsupported` that says which op of the step no rule lowers.

    `loss_fn(model, batch)` returns the scalar loss; `optimizer` is an `AdamW` (or a `torch.optim.AdamW` with one parameter group);
    `example_batch` gives the batch's shape and dtype (its values are never read, nor are the model's). The Program's inputs are the
    parameters (tied ones once), the optimizer state, the step's host scalars (`AdamW.scalars`), the buffers and the batch; its
    outputs are the loss and the new parameters and state, in `annotations["train_step"]`'s order. `mode` is the derivation mode:
    "reference" lowers every op to the reference vocabulary's exact f32 arithmetic (`rules.training`). `cc` (the compute capability
    `matmul_backward.CAPTURED_CC`): the step as that GPU runs it (`export_step(..., gpu=True)`), its bf16 matrix products as its cuBLAS
    computes them instead, at the shapes its capture covers, and its f32 ones refused under cuda.matmul.allow_tf32 (TF32 GEMMs)."""
    report = step_report(model, loss_fn, optimizer, example_batch, mode=mode, cc=cc)
    assert isinstance(report, DeriveReport)  # a refusal is a DeriveReport too; a StepSurvey comes only with survey=True
    return report.result


def structure_program(model: torch.nn.Module, loss_fn: Callable, optimizer: AdamW | torch.optim.Optimizer,
                      example_batch: torch.Tensor, *, cc: tuple[int, int], mode: str = "reference") -> Program | Unsupported:
    """The step at a `cc` as a structure Program: `step_program`'s graph as that GPU runs it (`export_step(..., gpu=True)`), at
    `example_batch`'s shape, of which a reader takes only the occurrences and the views their inputs are read through, never a
    cell. So no capture fits it and none is read: its matrix products are lowered as without a `cc` and each flash attention op is
    its head Definition at a stand-in block size (`training_rules(cc=cc, structure=True)`). Its
    `annotations["train_step"]["structure"]` is True, which marks it as no step's Program."""
    report = step_report(model, loss_fn, optimizer, example_batch, mode=mode, cc=cc, structure=True)
    assert isinstance(report, DeriveReport)
    return report.result


def export_steps(step_fns: Sequence[Callable[[torch.nn.Module, Any, list[torch.optim.Optimizer]], object]],
                 model: torch.nn.Module, example_batch: Any, *, measured: int | None,
                 optimizers: Sequence[torch.optim.Optimizer] = (), mid_run: bool = False,
                 device: str | torch.device | None = None) -> tuple[torch.fx.GraphModule, list[torch.Tensor], StepLayout]:
    """Consecutive steps of one run, each written as ``step_fn(model, batch, optimizers)`` on one model and one set of fresh
    copies of `optimizers`, each on a batch of its own of `example_batch`'s shapes (a pytree of tensors), traced as one graph
    (`train_trace`): the `make_fx` `GraphModule`, its placeholders' fakes (each step's batch tensors in turn) and its
    `StepLayout`. The graph reads the parameters and buffers as its attributes (`StepLayout.attrs`) and writes them in place,
    so a step reads what the steps before it wrote, and the steps after it read what it writes. `measured`: the step the
    trace measures, whose nodes and every other step's carry their step (``meta["te_step"]``); None for steps not marked.
    `mid_run`: the first of `step_fns` is not the run's first, so the values the steps write are the run's own where the first
    reads them, not theta's. `device`: the device the fakes are on (default: each tensor's own, a meta tensor's CPU). A step
    the trace can't take raises `train_trace.CaptureRefused`."""
    from verity_torch.frontend.train_trace import _trace

    if measured is not None and not 0 <= measured < len(step_fns):
        raise ValueError(f"export_steps: measured is {measured}, and there are {len(step_fns)} steps")
    leaves, spec = pytree.tree_flatten(example_batch)
    gm, metas, attrs, state = _trace(list(step_fns), model, list(optimizers), leaves, spec, device, measured)
    params = [name for kind, name, _ in attrs.values() if kind == "parameter"]
    buffers = [name for kind, name, _ in attrs.values() if kind == "buffer"]
    inputs = [n.name for n in gm.graph.nodes if n.op == "placeholder"]
    return gm, metas, StepLayout(params, buffers, (), inputs, [], attrs=attrs, state=state, measured=measured, mid_run=mid_run)


def _written(gm: torch.fx.GraphModule, metas: list[torch.Tensor], layout: StepLayout) -> tuple[torch.fx.GraphModule,
                                                                                             list[torch.Tensor], list[str]]:
    """`export_steps`' graph as a function: each parameter and buffer attribute an input before the batches (named
    `param_<fqn>` or `buf_<fqn>`), no profiler marker, functionalized, and its outputs the value each such input holds after
    the steps. Returns it, its inputs' fakes and its inputs' names."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    g = gm.graph
    first = next(n for n in g.nodes if n.op == "placeholder")
    lifted, names = {}, []
    for target, (kind, fqn, _) in layout.attrs.items():
        names.append(_ident(f"{'param' if kind == 'parameter' else 'buf'}_{fqn}"))
        with g.inserting_before(first):
            lifted[target] = g.placeholder(names[-1])
        lifted[target].meta["val"] = getattr(gm, target)
    for n in list(g.nodes):
        if n.op == "get_attr" and n.target in lifted:
            n.replace_all_uses_with(lifted[n.target])
            g.erase_node(n)
    for n in reversed(list(g.nodes)):
        if n.op == "call_function" and getattr(n.target, "namespace", None) == "profiler" and not n.users:
            g.erase_node(n)
    gm.recompile()
    k = len(lifted)
    with FakeTensorMode(allow_non_fake_inputs=True):
        fakes = [torch.empty(t.shape, dtype=t.dtype, device=t.device) for t in [lifted[a].meta["val"] for a in lifted] + metas]

    def steps(*args):
        gm(*args)
        return tuple(args[:k])

    fg = make_fx(torch.func.functionalize(steps, remove="mutations"), tracing_mode="fake")(*fakes)
    phs = [n for n in fg.graph.nodes if n.op == "placeholder"]
    after = {}
    for n in list(fg.graph.nodes):
        if n.op == "call_function" and n.target is torch.ops.aten.copy_.default and n.args[0] in phs[:k]:
            after[n.args[0]] = n.args[1]
            n.replace_all_uses_with(n.args[1])
            fg.graph.erase_node(n)
    next(n for n in fg.graph.nodes if n.op == "output").args = (tuple(after.get(p, p) for p in phs[:k]),)
    fg.graph.eliminate_dead_code()
    fg.recompile()
    return fg, fakes, names + layout.inputs


def steps_program(step_fns: Sequence[Callable[[torch.nn.Module, Any, list[torch.optim.Optimizer]], object]],
                  model: torch.nn.Module, example_batch: Any, *, measured: int | None,
                  optimizers: Sequence[torch.optim.Optimizer] = (), mid_run: bool = False,
                  mode: str = "reference") -> Program | Unsupported:
    """Consecutive steps of one run as one `Program`, as `export_steps` exports them, or the `Unsupported` that says which op of
    them no rule lowers (`rules.training`). Its inputs are each parameter and buffer the steps read, then each step's batch
    tensors; its outputs are each of those parameters and buffers after the last step (`annotations["train_step"]`). The
    parameters are its theta, the start's weights, unless the steps are `mid_run`, whose first step reads the run's own
    weights and so has no theta. The optimizers' state is made inside it, by their first step."""
    from verity_torch.frontend.rules.training import training_rules

    gm, metas, layout = export_steps(step_fns, model, example_batch, measured=measured, optimizers=optimizers, mid_run=mid_run)
    fg, fakes, names = _written(gm, metas, layout)
    lifted = names[:len(layout.attrs)]
    theta = [] if mid_run else [n for n, (kind, _, _) in zip(lifted, layout.attrs.values()) if kind == "parameter"]
    layout.inputs = names
    layout.outputs = [f"{'param' if kind == 'parameter' else 'buf'}:{fqn}" for kind, fqn, _ in layout.attrs.values()]
    rep = derive_graph(fg, fakes, mode=mode, rules=training_rules(), name="TrainSteps", input_names=names, theta=theta)
    if rep.program is not None:
        rep.program.annotations["train_step"] = {**layout.to_json(), "measured": measured, "mid_run": mid_run}
    return rep.result


def in_bits_beyond_theta(program: Program, gates: GateSet) -> int | parts.Unsupported:
    """The bits a witness block `gates` reads beyond theta: the summed widths of the distinct gates outside it with a wire into it
    (`boundary.in_gates`), less theta's input gates (the start's weights, `Program.root.theta`) and structure (a constant, or a gate
    of constants alone, which a statement hardwires, as `partition_v2`'s units carry it). `Unsupported` where `boundary.in_gates` is:
    a read its compact index cannot resolve exactly."""
    offs = program.root.body.offsets
    theta = [(offs[j], offs[j + 1]) for j in sorted(program.root.theta)]
    reads: set[int] = set()
    for part in gates.parts:
        r = in_gates(part)
        if isinstance(r, parts.Unsupported):
            return r
        reads |= r
    memo: dict[int, bool] = {}
    return sum(gate_width(program, g) for g in sorted(reads)
               if g not in gates and not any(lo <= g < hi for lo, hi in theta) and not _structure(program.circuit, g, memo))


def _structure(circuit, g: int, memo: dict[int, bool]) -> bool:
    """Whether root gate `g` is a constant (no operands and no input) or computed from constants alone."""
    if g in memo:
        return memo[g]
    seen, stack = set(), [g]
    while stack:
        h = stack.pop()
        if h in seen or memo.get(h) is True:
            continue
        seen.add(h)
        gate = circuit.gate(h)
        if memo.get(h) is False or is_input(gate.prim):
            memo[g] = False
            return False
        stack.extend(gate.operands)
    memo.update(dict.fromkeys(seen, True))
    return True


__all__ = ["AdamW", "StepLayout", "StepSurvey", "export_step", "export_steps", "in_bits_beyond_theta", "primitives", "step_report",
           "step_program", "steps_program", "structure_program"]
