"""Kernels for vLLM's CPU backend that do their arithmetic in one stated order.

`install` replaces the kernels vLLM calls into C++ for: linear layers, the rotary embedding, attention and its cache
write. The first two become PyTorch code already in vLLM or PyTorch. `attend` is ours. The norm is vLLM's, called on the
sum of its two inputs. `InOrder` then runs the few
operations whose order PyTorch leaves open as float32 loops. `model.py` traces these same functions, and
`from_torch.py` translates the trace separately, so vLLM's numbers check the program's.
"""
import contextlib, ctypes, functools
import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

F = np.float32
libm = ctypes.CDLL("libm.so.6")


def c_library(name):
    """One of the C library's float32 functions, on each entry."""
    f = getattr(libm, name)
    f.restype, f.argtypes = ctypes.c_float, [ctypes.c_float]
    return lambda x: np.array([f(float(v)) for v in np.ravel(x)], F).reshape(np.shape(x))


exp, tanh, log = map(c_library, ("expf", "tanhf", "logf"))


def dot(xs, ys):
    acc = F(0)
    for x, y in zip(xs, ys):
        acc = F(acc + F(x * y))
    return acc


def total(xs):
    acc = F(0)
    for x in xs:
        acc = F(acc + x)
    return acc


def mean(xs):
    return F(total(xs) / F(len(xs)))


def softmax(xs):
    es = exp(xs - max(xs))
    return es / total(es)


def log_softmax(xs):
    shifted = xs - max(xs)
    return shifted - log(total(exp(shifted)))


def matmul(a, b):
    out = [[[dot(r, c) for c in y.T] for r in x] for x, y in zip(a, b)]
    return np.array(out, F).reshape(len(a), a.shape[1], b.shape[2])


def rows(f, x, dims=(-1,), keep=True):
    """Apply f along one axis."""
    axis, = dims
    x = np.moveaxis(x, axis, -1)
    out = np.array([f(r) for r in x.reshape(-1, x.shape[-1])], F)
    if out.ndim > 1:
        return np.moveaxis(out.reshape(x.shape), -1, axis)
    out = out.reshape(x.shape[:-1])
    return np.expand_dims(out, axis) if keep else out


def layer_norm(x, shape, weight, bias, eps):
    def one(row):
        middle = row - mean(row)
        return middle * (F(1) / np.sqrt(F(mean(middle * middle) + F(eps))))
    assert len(shape) == 1
    out = rows(one, x)
    out = out if weight is None else out * weight
    return out if bias is None else out + bias


def variance(x, dims, correction=None, keepdim=False):
    """The mean square of what is left of a row without its mean."""
    assert correction == 0
    return rows(lambda row: mean((row - mean(row)) * (row - mean(row))), x, dims, keepdim)


def erf(x):
    """Abramowitz and Stegun 7.1.26. The C library has one, but Lean does not. The two differ by about 1e-7."""
    size = np.where(x < 0, -x, x)
    t = F(1) / (F(1) + F(0.3275911) * size)
    acc = F(0)
    for c in (1.061405429, -1.453152027, 1.421413741, -0.284496736, 0.254829592):
        acc = (acc + F(c)) * t
    out = F(1) - acc * exp(-(size * size))
    return np.where(x < 0, -out, out)


def log1p(x):
    """log(1 + x), corrected for what 1 + x rounds away (Kahan)."""
    u = F(1) + x
    lost = u == 1
    return np.where(lost, x, log(u) * x / np.where(lost, F(1), u - F(1)))


def expm1(x):
    """exp(x) - 1, corrected the same way."""
    u = exp(x)
    lost, gone = u == 1, u - F(1) == -1
    return np.where(lost, x, np.where(gone, F(-1), (u - F(1)) * x / np.where(lost | gone, F(1), log(np.where(gone, F(1), u)))))


def gelu(x, approximate="none"):
    if approximate == "tanh":
        inner = F(0.7978845608028654) * (x + F(0.044715) * (x * x * x))
        return F(0.5) * x * (F(1) + tanh(inner))
    return F(0.5) * x * (F(1) + erf(x * F(0.7071067811865476)))


def power(x, n):
    if n == 0.5:
        return np.sqrt(x)
    assert n in (2, 3), f"a power of {n}"
    return x * x if n == 2 else x * x * x


def ascending(x, dim=-1, descending=False, stable=None):
    """Sorted from the least. Of equal ones, the first."""
    assert dim in (-1, x.ndim - 1) and not descending
    at = np.argsort(x, -1, kind="stable")
    return np.take_along_axis(x, at, -1), at


def running(x, dim, dtype=None):
    """Running sums along a row, from its start."""
    assert dim in (-1, x.ndim - 1)
    out, acc = np.empty_like(x), np.zeros(x.shape[:-1], F)
    for j in range(x.shape[-1]):
        acc = (acc + x[..., j]).astype(F)
        out[..., j] = acc
    return out


def largest(x, k, dim=-1, largest=True, sorted=True):
    """The k largest, the greatest first. Of equal ones, the first."""
    assert dim in (-1, x.ndim - 1) and largest
    at = np.argsort(-x, -1, kind="stable")[..., :k]
    return np.take_along_axis(x, at, -1), at


def greatest(x, dim, keep=False):
    out = largest(x, 1, dim)
    return out if keep else tuple(o[..., 0] for o in out)


# What PyTorch leaves open. `InOrder` computes these itself, from arrays.
ORDERED = {
    "mm.default": lambda a, b: matmul(a[None], b[None])[0],
    "bmm.default": matmul,
    "addmm.default": lambda c, a, b: matmul(a[None], b[None])[0] + c,
    "_softmax.default": lambda x, dim, _: rows(softmax, x, (dim,)),
    "_log_softmax.default": lambda x, dim, _: rows(log_softmax, x, (dim,)),
    "mean.dim": lambda x, dims, keep=False: rows(mean, x, dims, keep),
    "var.correction": variance,
    "sum.dim_IntList": lambda x, dims, keep=False: rows(total, x, dims, keep),
    "amax.default": lambda x, dims, keep=False: greatest(x, *dims, keep)[0],
    "max.dim": greatest,
    "topk.default": largest,
    "sort.default": ascending, "sort.stable": lambda x, stable=None, dim=-1, descending=False: ascending(x, dim, descending),
    "cumsum.default": running,
    "native_layer_norm.default": lambda *a: (layer_norm(*a),) * 3,  # the last two are never read
    "rsqrt.default": lambda x: F(1) / np.sqrt(x),
    "reciprocal.default": lambda x: F(1) / x, "log1p.default": log1p, "expm1.default": expm1,
    "minimum.default": lambda x, y: np.where(y < x, y, x), "sqrt.default": np.sqrt,
    "maximum.default": lambda x, y: np.where(x < y, y, x),
    "sigmoid.default": lambda x: F(1) / (F(1) + exp(-x)),
    "silu.default": lambda x: x * (F(1) / (F(1) + exp(-x))),
    "relu.default": lambda x: np.where(0 < x, x, F(0)),
    "abs.default": lambda x: np.where(x < 0, -x, x),
    "exp.default": exp, "log.default": log, "tanh.default": tanh, "gelu.default": gelu,
    "pow.Tensor_Scalar": power,
}

# These move data, or round each entry once.
EXACT = {f"{name}.{kind}" for kind, names in {
    "Tensor": "add sub mul div add_ sub_ mul_ div_ slice split clamp index lt le gt masked_fill masked_fill_ sub_",
    "default": "embedding index_select _to_copy copy_ copy cat stack split_with_sizes view _unsafe_view alias detach t permute "
               "unsqueeze expand clone detach_ zeros_like full_like scalar_tensor repeat bitwise_not gather constant_pad_nd arange "
               "empty_like empty_permuted full logical_and diagonal slice_scatter clamp neg _local_scalar_dense logical_not _assert_tensor_metadata lift_fresh flip equal argmax "
               "masked_fill_ index_put index_put_ max",
    "int": "select transpose", "dim": "squeeze", "dims": "squeeze any", "self": "where", "value": "scatter scatter_", "src": "scatter scatter_", "Scalar": "eq gt ge lt remainder masked_fill masked_fill_ rsub", "Tensor_mode": "div",
    "memory_format": "empty", "dtype": "view", "start_step": "arange"}.items() for name in names.split()} | {
        # vLLM's attention operations call `update` and `forward` below. Attention itself is in order.
        "vllm.unified_kv_cache_update.default", "vllm.unified_attention_with_output.default",
        "vllm.unified_mla_kv_cache_update.default", "vllm.unified_mla_attention_with_output.default",
        "verity.forced_matmul.default",  # `accounting.py` states its order
        "verity.round_fp8.default", "verity.outside.default", "verity.shares.default"}  # and `sparse.py` these


def ordered():
    """The stated order, unless it is already in force. A trace only notes the operations."""
    from torch.utils._python_dispatch import _get_current_dispatch_mode_stack
    on = torch.compiler.is_exporting() or any(isinstance(m, InOrderBase) for m in _get_current_dispatch_mode_stack())
    return contextlib.nullcontext() if on else InOrder()


class InOrder(TorchDispatchMode):
    """An operation is computed here, or is listed as exact, or is made of operations that are. Any other is refused."""
    apart = {}  # how far each result here is from PyTorch's own, relative to its largest number
    decompositions = None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name, kwargs = str(func).removeprefix("aten."), kwargs or {}
        if name.endswith(".out") and name.replace(".out", ".default") in ORDERED:
            with self:
                return kwargs["out"].copy_(getattr(torch, name.removesuffix(".out"))(*args))
        if name in ORDERED:
            # A bfloat16 is computed on as a float32, and the result rounded to the nearest bfloat16, ties to even.
            out = ORDERED[name](*(a.detach().float().numpy() if isinstance(a, torch.Tensor) and a.dtype == torch.bfloat16
                                  else a.detach().numpy() if isinstance(a, torch.Tensor) else a for a in args), **kwargs)
            theirs = func(*args, **kwargs)
            made = tuple(torch.from_numpy(np.array(o)) for o in (out if isinstance(out, tuple) else (out,)))
            made = tuple(m.to(t.dtype) if isinstance(t, torch.Tensor) and t.dtype == torch.bfloat16 else m
                         for m, t in zip(made, theirs if isinstance(theirs, tuple) else (theirs,)))
            self.compare(name, made[0], theirs)
            return made if isinstance(out, tuple) else made[0]
        if name in EXACT:
            return func(*args, **kwargs)
        if InOrder.decompositions is None:  # what the exporter uses
            InOrder.decompositions = torch.export.default_decompositions()
        with self:
            if func._can_decompose():
                return func.decompose(*args, **kwargs)
            if func in InOrder.decompositions:
                return InOrder.decompositions[func](*args, **kwargs)
        return self.unknown(name, func, args, kwargs)

    def unknown(self, name, func, args, kwargs):
        raise NotImplementedError(f"no stated order for {name}")

    @classmethod
    def compare(cls, name, ours, theirs):
        theirs = theirs if isinstance(theirs, torch.Tensor) else theirs[0]
        if name == "topk.default":  # PyTorch leaves the order open here too
            ours, theirs = ours.sort().values, theirs.sort().values
        assert ours.shape == theirs.shape and ours.dtype == theirs.dtype, f"{name}: {ours.shape} for {theirs.shape}"
        fine = theirs.isfinite()
        assert (ours[~fine] == theirs[~fine]).all(), name
        if fine.any():
            off = (ours[fine] - theirs[fine]).abs().max() / theirs[fine].abs().max().clamp(min=1e-30)
            cls.apart[name] = max(cls.apart.get(name, 0), float(off))


InOrderBase = InOrder


@torch.library.custom_op("verity::shares", mutates_args=())
def shares(scores: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
    """A softmax along the last axis whose largest score and total start from a sink's, as vLLM's Triton kernel has it."""
    xs = np.concatenate([sinks.detach().float().numpy(), scores.detach().float().numpy()], -1)
    return torch.from_numpy(rows(softmax, xs)[..., 1:].copy()).to(scores.dtype)


@shares.register_fake
def _(scores, sinks):
    return torch.empty_like(scores)


def attend(q, keys, values, scale, cap=None, slopes=None, mask=None, root=False, sinks=None):
    """One token's attention. `q` is heads × width. The cache is key heads × entries × width, newest entry first.
    `cap` bounds the scores, and `slopes` lowers each head's score with an entry's age, or its square root.
    `mask` is minus infinity for each entry a sparse attention leaves out. `sinks` is a score for each head that takes
    its share and gives nothing."""
    heads, width = q.shape
    q = q.view(keys.shape[0], -1, width)
    scores = torch.bmm(q, keys.transpose(1, 2)) * scale
    if cap:
        scores = torch.tanh(scores * (1 / cap)) * cap
    if slopes is not None:
        age = torch.arange(keys.shape[1], dtype=torch.float32)
        age = torch.sqrt(age) if root else age
        scores = (scores - slopes.view(keys.shape[0], -1, 1) * age).to(scores.dtype)  # in float32, rounded once
    if mask is not None:
        scores = (scores + mask).to(scores.dtype)
    if sinks is not None:
        return torch.bmm(shares(scores, sinks.to(scores.dtype).view(keys.shape[0], -1, 1)), values).reshape(heads, -1)
    return torch.bmm(torch.softmax(scores, -1), values).reshape(heads, -1)


def chunked(position, entries, size, lookback):
    """A mask that leaves out the entries older than the chunk of positions `lookback` before this token's."""
    reach = position % size + lookback * size  # the oldest one's age
    return torch.where(torch.arange(entries) > reach, -torch.inf, 0.0)


CHOSEN = []  # for each choice of experts: how many there are, and each token's choice


def note(count, ids):
    from torch._subclasses.fake_tensor import FakeTensor
    if not torch.compiler.is_exporting() and not isinstance(ids, FakeTensor):  # a full-size build has no numbers
        CHOSEN.append((count, ids.tolist()))


def gated(act):
    return lambda x: act(x[:, :x.shape[1] // 2]) * x[:, x.shape[1] // 2:]


def swiglu_oai(x):
    """As vLLM's CPU kernel has it: gate and rest alternate, and the limits and slope are fixed."""
    return swiglu_halves(torch.cat([x[:, ::2], x[:, 1::2]], 1))


def swiglu_halves(x):
    """The same, with the gate first and then the rest."""
    gate, up = x.chunk(2, 1)
    gate, up = gate.clamp(max=7.0), up.clamp(-7.0, 7.0)
    return (1.0 + up) * (gate * torch.sigmoid(gate * 1.702))


ACTIVATIONS = {"silu": gated(torch.nn.functional.silu), "gelu": gated(torch.nn.functional.gelu), "swigluoai": swiglu_oai, "swigluoai_uninterleave": swiglu_halves,
               "gelu_tanh": gated(lambda x: torch.nn.functional.gelu(x, approximate="tanh"))}


def limited(x, act):
    """vLLM's GPU kernels limit the gate from above, and the rest on both sides, where a model says so."""
    if act != "silu" or not LIMIT[-1]:
        return x
    gate, up = x.chunk(2, 1)
    return torch.cat([gate.clamp(max=LIMIT[-1]), up.clamp(-LIMIT[-1], LIMIT[-1])], 1)


LIMIT = [None]  # last, the limit of the gate and the rest in the experts being run


def experts(x, w13, w2, bias13, bias2, share, ids, act, isa, shared_already=False):
    """The chosen experts' gated layers, added up in the router's order. Each token reads only its own experts."""
    note(len(w13), ids)
    def layer(w, bias, at, x):
        x = torch.bmm(w.index_select(0, at), x)
        return x if bias is None else x + bias.index_select(0, at).unsqueeze(-1)
    kind, x, out = x.dtype, x.unsqueeze(-1), 0
    for k in range(ids.shape[1]):
        made = layer(w2, bias2, ids[:, k], ACTIVATIONS[act](limited(layer(w13, bias13, ids[:, k], x), act))).squeeze(-1)
        out = out + (made if shared_already else made * share[:, k:k + 1])
    return out.to(kind)  # a float32 router's weights make the sum a float32: it is rounded once, to the model's type


def by_score(scores, top_k, renormalize, bias, scale=1.0):
    """Each token's experts by the sigmoid or the softmax of its scores. This is vLLM's GPU kernel `moeTopK`:
    the bias counts for the choice only, and the weights are scaled by one number, their sum taken in the order chosen."""
    ids = torch.topk(scores if bias is None else scores + bias, top_k, dim=-1)[1]
    share = scores.gather(1, ids)
    if renormalize:
        whole = share.sum(dim=-1, keepdim=True)
        return share * (scale / torch.where(whole > 0, whole, 1.0)), ids.to(torch.int32)
    return share * scale, ids.to(torch.int32)


LINEAR = [torch.nn.functional.linear]  # the linear layers' kernel, which `gpu.py` replaces
KEPT = None  # if a dictionary: by row of the pass, each attention layer's keys and values so far, the newest first
ANSWERS = []  # what each accounting kernel answered besides its product, in call order
NOISE = []  # each random sample's noise rows, one list for each call


@functools.cache
def install():
    """Call before vLLM builds its model."""
    from . import recurrent, sparse, stand_ins
    sparse.install()
    recurrent.install()
    stand_ins.install()
    from vllm import ir
    from vllm.model_executor.layers import layernorm, utils
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
    from vllm.model_executor.layers.fused_moe.experts import cpu_moe
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import UnquantizedFusedMoEMethod
    from vllm.v1.attention.backends import cpu_attn
    from vllm.v1.attention.backends.mla import cpu_mla

    def linear(layer, remove_weight):
        layer.cpu_linear = LINEAR[0]

    def norm(self, x, residual=None):
        # vLLM's own reads `weight.data`, which a trace cannot follow.
        assert self.variance_size_override is None, "a norm over part of a row"
        total = x if residual is None else x + residual
        out = ir.ops.rms_norm(total, self.weight if self.has_weight else None, self.variance_epsilon)
        return out if residual is None else (out, total)

    def halves(cache, width):
        # As in vLLM's own forward: each block holds its keys, then its values. If those differ in width, each entry does.
        blocks, heads, size, both = cache.shape
        if both != 2 * width:
            return cache[..., :width], cache[..., width:]
        return cache.view(blocks, heads, size * 2, -1).chunk(2, dim=2)

    def update(self, layer, key, value, kv_cache, slot_mapping):
        for t, slot in enumerate(slot_mapping[:len(key)].tolist()):
            for half, new in zip(halves(kv_cache, self.head_size), (key, value)):
                half[slot // half.shape[2], :, slot % half.shape[2]] = new[t]

    def forward(self, layer, query, key, value, kv_cache, meta, output, *_, **__):
        if meta is None:  # vLLM warming up
            return output
        assert meta.causal is True, "attention that is not causal"
        keys, values = halves(kv_cache, self.head_size)
        size, starts = keys.shape[2], meta.query_start_loc.tolist()
        for r, length in enumerate(meta.seq_lens.tolist()):
            for t in range(starts[r], starts[r + 1]):
                newest = length - (starts[r + 1] - t)
                oldest = max(0, newest + 1 - self.sliding_window) if self.sliding_window != -1 else 0
                at = torch.arange(newest, oldest - 1, -1)
                block = meta.block_table[r][at // size].long()
                k, v = (h[block, :, at % size].transpose(0, 1) for h in (keys, values))
                if KEPT is not None and t == starts[r + 1] - 1:
                    KEPT.setdefault(r, {})[layer] = [k, v]
                with ordered():
                    mask = chunked(torch.tensor([newest]), len(at), *self.chunks) if self.chunks else None
                    output[t] = attend(query[t], k, v, self.scale, self.logits_soft_cap, self.alibi_slopes, mask, self.root, self.sinks)
        return output

    def latent(out, query, kv_cache, scale, block_table, lengths):
        """One generated token per row. The cache holds one compressed entry per position, shared by the heads."""
        blocks, size, width = kv_cache.shape
        for r, length in enumerate(lengths.tolist()):
            at = torch.arange(length - 1, -1, -1)
            entries = kv_cache[block_table[r][at // size].long(), at % size][None]
            with ordered():
                out[r] = attend(query[r], entries, entries[..., :out.shape[-1]], scale)

    def prompt(self, q, k, v, q_starts, kv_starts, causal, return_softmax_lse):
        """vLLM's route for prompt rows: each token of a row attends to the row's earlier tokens, newest first."""
        assert causal and not return_softmax_lse and torch.equal(q_starts, kv_starts), "a prompt with cached context"
        starts, out = q_starts.tolist(), []
        for start, end in zip(starts, starts[1:]):
            for t in range(start, end):
                with ordered():
                    out.append(attend(q[t], k[start:t + 1].flip(0).transpose(0, 1), v[start:t + 1].flip(0).transpose(0, 1),
                                      self.scale))
        return torch.stack(out).view(len(out), q.shape[1], -1)

    from vllm.v1.attention.backends.mla.prefill.cpu_sdpa import CPUSDPAMLAPrefillBackend
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention
    CPUSDPAMLAPrefillBackend._ragged_sdpa = prompt
    vllms = MLAAttention.forward_impl

    def forward_impl(self, *args, **kwargs):
        """vLLM runs this inside an operation of its own, which the order above does not reach. It has arithmetic of its
        own around the attention: the latent entries' expansion and the heads' absorbed weights."""
        with ordered():
            return vllms(self, *args, **kwargs)
    MLAAttention.forward_impl = forward_impl
    from vllm.v1.sample.ops.topk_topp_sampler import TopKTopPSampler

    def sample_at_random(self, logits, generators, k, p):
        """vLLM's `forward_cpu`, with its top-k and top-p, sort and softmax in the stated order. The noise is drawn as
        vLLM draws it, and kept."""
        from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p
        assert self.logprobs_mode == "raw_logprobs" and not self.use_fp64_gumbel
        with ordered():
            logits = apply_top_k_top_p(logits, k, p)
            probs = logits.softmax(dim=-1, dtype=torch.float32)
        q = torch.empty_like(probs)
        q.exponential_()
        for i, generator in generators.items():
            q[i].exponential_(generator=generator)
        NOISE.append(q.numpy().view(np.uint32).tolist())
        with ordered():
            return probs.div(q).argmax(dim=-1).view(-1), None
    TopKTopPSampler.forward_cpu = sample_at_random
    TopKTopPSampler.forward = sample_at_random
    from vllm.v1.sample.sampler import Sampler
    vllm_logprobs = Sampler.compute_logprobs

    def logprobs(logits):
        """vLLM's log probabilities, in the stated order."""
        with ordered():
            return vllm_logprobs(logits)
    Sampler.compute_logprobs = staticmethod(logprobs)
    from vllm.v1.sample.logits_processor.builtin import MinPLogitsProcessor
    vllm_min_p = MinPLogitsProcessor.apply

    def min_p(self, logits):
        """vLLM's min-p, with its softmax in the stated order."""
        with ordered():
            return vllm_min_p(self, logits)
    MinPLogitsProcessor.apply = min_p
    torch.cpu._is_amx_tile_supported = lambda: False  # vLLM's plain kernels, not Intel's matrix unit
    utils.dispatch_cpu_unquantized_gemm = linear
    vllm_choice, asked = cpu_moe.select_experts, []
    from vllm.model_executor.layers.fused_moe.router.zero_expert_router import ZeroExpertRouter
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
    vllm_run = MoERunner._apply_quant_method

    def run_experts(self, *args, **kwargs):
        """vLLM's CPU kernel chooses the experts itself, so it knows none that do nothing. Their router does."""
        if not isinstance(self.router, ZeroExpertRouter):
            return vllm_run(self, *args, **kwargs)
        asked.append(self.router)
        try:
            return vllm_run(self, *args, **kwargs)
        finally:
            asked.pop()
    MoERunner._apply_quant_method = run_experts

    def choose(hidden_states, router_logits, top_k, use_grouped_topk, renormalize, custom_routing_function=None,
               scoring_func="softmax", routed_scaling_factor=1.0, e_score_correction_bias=None, **groups):
        if asked:
            asked[-1].e_score_correction_bias = e_score_correction_bias  # the layer's own, which the exporter follows
            return asked[-1].select_experts(hidden_states=hidden_states, router_logits=router_logits, topk_indices_dtype=torch.int32)
        if scoring_func == "sigmoid" and not use_grouped_topk and custom_routing_function is None:
            return by_score(router_logits.float().sigmoid(), top_k, renormalize, e_score_correction_bias, routed_scaling_factor)
        return vllm_choice(hidden_states, router_logits, top_k, use_grouped_topk, renormalize, scoring_func=scoring_func,
                           custom_routing_function=custom_routing_function, routed_scaling_factor=routed_scaling_factor,
                           e_score_correction_bias=e_score_correction_bias, **groups)
    cpu_moe.select_experts = choose
    cpu_moe.cpu_fused_moe = experts
    cpu_moe.cpu_prepack_moe_weight = lambda weight, isa: weight
    cpu_moe.CPUUnquantizedExperts._supports_grouped_gemm = classmethod(lambda cls, config: (True, None))  # it needs multiples of 32
    vllm_apply = cpu_moe.CPUUnquantizedExperts.apply

    def apply(self, *args, **kwargs):
        LIMIT.append(self.moe_config.swiglu_limit)
        try:
            return vllm_apply(self, *args, **kwargs)
        finally:
            LIMIT.pop()
    cpu_moe.CPUUnquantizedExperts.apply = apply
    vllm_activation, vllm_numbers = cpu_moe.CPUUnquantizedExperts._supports_activation, UnquantizedFusedMoEMethod.get_fused_moe_quant_config

    def numbers(self, layer):
        """An activation's limits and slope, which the kernel has fixed."""
        given = [getattr(layer, f"swiglu_{k}", None) for k in ("limit", "alpha", "beta")]
        assert self.moe.activation.value != "swigluoai_uninterleave" or given == [7.0, 1.702, 1.0], f"SwiGLU with {given}"
        return vllm_numbers(self, layer)
    UnquantizedFusedMoEMethod.get_fused_moe_quant_config = numbers
    cpu_moe.CPUUnquantizedExperts._supports_activation = staticmethod(lambda act: act.value == "swigluoai_uninterleave" or vllm_activation(act))
    cpu_mla.ops.mla_decode_kvcache_cpu = latent
    for backend in (cpu_mla.MLACommonBackend, cpu_mla.CPUMLABackend):
        backend.get_supported_head_sizes = classmethod(lambda cls: [])
    layernorm.RMSNorm.forward_native = norm
    RotaryEmbedding.forward_cpu = RotaryEmbedding.forward_native
    cpu_attn.CPUAttentionBackendImpl.do_kv_cache_update = update
    cpu_attn.CPUAttentionBackendImpl.forward = forward
    vllm_init = cpu_attn.CPUAttentionBackendImpl.__init__

    def init(self, *args, use_alibi_sqrt=False, **kwargs):
        vllm_init(self, *args, **kwargs)
        self.root, self.chunks = use_alibi_sqrt, ()
    cpu_attn.CPUAttentionBackendImpl.__init__ = init
    from vllm.model_executor.layers.attention import Attention
    vllm_attention = Attention.__init__

    def attention(self, *args, chunk_lookback=-1, **kwargs):
        """vLLM lets only its Triton backend attend by chunks of positions. This does as that kernel does."""
        vllm_attention(self, *args, **kwargs)
        if chunk_lookback > -1 and (self.impl.sliding_window or -1) > 0:
            self.impl.chunks = self.impl.sliding_window // (chunk_lookback + 1), chunk_lookback
    Attention.__init__ = attention
    cpu_attn.CPUAttentionBackend.supports_alibi_sqrt = classmethod(lambda cls: True)
    # The C++ kernels limit head widths, and plan their threads for each pass. These do neither.
    cpu_attn.CPUAttentionBackend.get_supported_head_sizes = classmethod(lambda cls: [])
    cpu_attn.ops.cpu_attn_get_scheduler_metadata = lambda **_: None


def watch(model):
    """Run a loaded model's passes in order. Returns the bits of what it made: for each pass, each token's hidden state
    from `forward`, the scores of each row `compute_logits` was asked for, and the experts each layer chose."""
    passes, kept = [], lambda t: t.float().numpy().view(np.uint32).tolist()

    def wrap(f, name):
        def run(*args, **kwargs):
            if name == "hidden":
                passes.append({"hidden": [], "scores": [], "experts": []})
            CHOSEN.clear()
            with ordered():
                out = f(*args, **kwargs)
            passes[-1]["experts"] += CHOSEN
            passes[-1][name] += kept(out)
            return out
        return run
    model.forward, model.compute_logits = wrap(model.forward, "hidden"), wrap(model.compute_logits, "scores")
    return passes
