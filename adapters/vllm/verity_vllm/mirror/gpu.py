"""Kernels for vLLM's CPU backend that compute what a GPU's do, bit for bit.

`install` replaces the calls vLLM makes into GPU kernels: embeddings, linear layers, norms, the rotary embedding, attention,
activations, and the choice, the products and the sum of experts. Each is a circuit of `library/circuits`, chosen by the rules
below from the card, vLLM's mode and the shapes of the call, never by the model. While vLLM serves, the library's reference of
the circuit computes the numbers. It is written apart from the circuit. In the program the call is the circuit itself: `circuit` leaves a place for it in the program
on numbers, and `verity_program.lower` puts its gates there.

The rules cover vLLM's batch-invariant mode, where no kernel's arithmetic depends on which other requests share its pass, so one
program serves every schedule. A call that no rule covers keeps the order of `fixed_order.py`, and `MISSING` names it.
"""
import functools, json
import numpy as np
import torch
from verity_program import places
from verity_program.frontend import array, cond, gate, here, size

CARDS = {"sm_120a": "sm120"}  # by compute capability: the name the library's attention rules have for it
MISSING = {}  # by kind of call, why no rule covers some
CARD = None


@functools.cache
def library():
    """The operations the rules name, and each one's reference on words."""
    from types import SimpleNamespace
    from operations import embedding, embedding_reference
    from operations.activation import gated, gated_reference
    from operations.attention import flash, flash_reference
    from operations.linear import matmul, matmul_reference
    from operations.moe import combine, combine_reference, experts, experts_reference, router, router_reference
    from operations.norm import rmsnorm, rmsnorm_reference
    from operations.position import rope, rope_reference
    from verity.circuits.ops.boolean.gemm import HopperBF16WgmmaDot16
    steps = {d.id: d for d in (HopperBF16WgmmaDot16,)}

    def norm(s, x, w, eps, residual=None):
        return rmsnorm_reference.rms_norm(s["routine"], s["block"], x, w, int(eps[0]), residual, s["warps"])

    def rotate(s, x, turn):
        return rope_reference.rotary_embedding(x.reshape(s["heads"], -1), turn, pairing=s["pairing"], routine=s["routine"])

    def attend(s, q, k, v, *words):
        shape = s["keys"], s["kv_heads"], s["width"]
        return flash_reference.flash_attention(q.reshape(s["heads"], -1), k.reshape(shape), v.reshape(shape), int(words[-1][0]),
                                               softcap=int(words[0][0]) if s["softcap"] else None,
                                               **{n: s[n] for n in ("tile", "step", "routine", "masked_from")})

    def expert(s, x, chosen, *rest):
        *share, weight = rest
        return experts_reference.experts(s | {"step": s["step"].rsplit("_v", 1)[0]}, x[None], chosen, *share, weight.reshape(1, s["experts"], s["width"], s["depth"]))
    made = {
        "embedding": (embedding.TokenEmbedding, lambda s, token, table: embedding_reference.embedding(
            token, table.reshape(1, s["rows"], s["width"]), s["start"])),
        "linear": (matmul.Matmul, lambda s, x, w: matmul_reference.matmul(x, w.reshape(s["width"], -1), **(s | {"step": steps[s["step"]]}))),
        "norm": (rmsnorm.RmsNorm, norm),
        "rope": (rope.RotaryEmbedding, rotate),
        "attention": (flash.FlashAttention, attend),
        "router": (router.ExpertRouter, lambda s, *given: router_reference.expert_router(*given, **s)),
        "expert": (experts.ExpertMatmul, expert),
        "experts' sum": (combine.ExpertCombine, lambda s, parts: combine_reference.expert_combine(parts.reshape(s["k"], -1), routine=s["routine"])),
        "activation": (gated.GatedActivation, lambda s, *given: gated_reference.gated_activation(s["activation"], s["routine"], *given)),
    }
    return SimpleNamespace(made=made, steps=steps, dot=HopperBF16WgmmaDot16, embedding=embedding, matmul=matmul, rmsnorm=rmsnorm, rope=rope, flash=flash,
                           experts=experts, router=router)


def key(operation, statics):
    return json.dumps([operation, {k: getattr(v, "id", v) for k, v in statics.items()}], sort_keys=True)


@functools.cache
def bound(name):
    """A call's circuit, its settings and its reference."""
    from verity.circuits.defs import bind
    operation, s = json.loads(name)
    definition, reference = library().made[operation]
    return bind(definition, **{k: library().steps[v] if k == "step" and v in library().steps else v for k, v in s.items()}), s, reference


def words(t):
    """How many words a circuit's port has, and the bits of each."""
    each = {t.n} if type(t.elem).__name__ == "Value" else {w for _, w in [words(t.elem)]}
    (w,) = each
    return t.leaves // w, w


@functools.cache
def ports(name):
    """The words of each input and each output."""
    given, out = bound(name)[0].signature()
    return [words(t) for _, t in given], [words(t) for t in ([out] if hasattr(out, "elem") else out.fields)]


def types(name):
    """Each output's type. A router's second is the experts' numbers."""
    return [torch.int32 if i and bound(name)[0].name == "ExpertRouter" else torch.bfloat16 if w == 16 else torch.float32
            for i, (_, w) in enumerate(ports(name)[1])]


def raw(t):
    t = t.detach().contiguous()
    return t.reshape(-1).view(torch.int16).numpy().view(np.uint16) if t.dtype == torch.bfloat16 else (
        t.reshape(-1).view(torch.int32).numpy().view(np.uint32) if t.dtype == torch.float32 else t.reshape(-1).numpy())


def tensor(x, w):
    x = np.ascontiguousarray(x).reshape(-1)
    return torch.from_numpy(x.astype(np.uint16).view(np.int16).copy()).view(torch.bfloat16) if w == 16 else torch.from_numpy(
        x.astype(np.uint32).view(np.float32).copy())


@torch.library.custom_op("verity::circuit", mutates_args=())
def circuit(name: str, given: list[torch.Tensor]) -> list[torch.Tensor]:
    _, s, reference = bound(name)
    assert [(g.numel(), 16 if g.dtype == torch.bfloat16 else 32) for g in given] == ports(name)[0], name
    out = reference(s, *map(raw, given))
    return [tensor(x, w).view(kind) for x, (_, w), kind in zip(out if isinstance(out, tuple) else (out,), ports(name)[1], types(name), strict=True)]


@circuit.register_fake
def _(name, given):
    return [given[0].new_empty(n, dtype=kind) for (n, _), kind in zip(ports(name)[1], types(name))]


@torch.library.custom_op("verity::attention", mutates_args=())
def attention(q: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, scale: float, cap: float) -> torch.Tensor:
    """One token's attention over a cache of any length: key heads × entries × width, newest entry first."""
    oldest = [t.flip(1).transpose(0, 1) for t in (keys, values)]
    return circuit(attention_rule(keys.shape[1], *q.shape, len(keys), cap), [q, *oldest, *map(torch.tensor, scaled(scale, cap))])[0].view(q.shape)


@attention.register_fake
def _(q, keys, values, scale, cap):
    return torch.empty_like(q)


def scaled(scale, cap):
    """The softmax's scale as FlashAttention holds it, times log2 e. With a soft cap the scores are scaled inside the cap's tanh."""
    f = np.float32
    return [f(scale) / f(cap), f(float(f(cap)) * 1.4426950408889634)] if cap else [f(float(f(scale)) * 1.4426950408889634)]


# The rules: which circuit vLLM's call is, on this card in this mode.
def attention_rule(entries, heads, width, kv_heads, cap):
    return key("attention", library().flash.launch(CARDS[CARD], entries, heads, kv_heads, width, softcap=bool(cap)))


def linear_rule(k, n):
    """cuBLASLt with its split along K off, which is what vLLM's batch-invariant mode calls: one chain over the row whatever the
    number of rows."""
    return key("linear", library().matmul.launch_statics({"kernel": "nosplit"}, depth=k, width=n, step=library().dot))


def norm_rule(n, added):
    """vLLM's own Triton kernel, or its C++ one where a residual is added first."""
    return key("norm", library().rmsnorm.launch("cuda_scalar" if added else "triton_chunked", 1, n, "add" if added else None))


def expert_rule(count, k, n, shared):
    """vLLM's Triton product with the weights of the expert a token chose, at the tile every batch-invariant call has."""
    return key("expert", library().experts.launch(routine="triton", capability=(12, 0), experts=count, depth=k, width=n, routed_weight=shared,
                                                  tile=(64, 64, 32, 4), step=library().dot))


def rows(name, *given):
    """A kernel on each row. An argument with no rows is shared."""
    made = [circuit(name, [g[i] if per else g for g, per in given]) for i in range(len(given[0][0]))]
    return [torch.stack(c) for c in zip(*made)]


def lacking(what, why):
    if why not in MISSING.setdefault(what, []):
        MISSING[what].append(why)


def install(card):
    """Call after `fixed_order.install` and before vLLM builds its model."""
    global CARD
    if card not in CARDS:
        raise NotImplementedError(f"no kernel rules for {card}")
    CARD = card
    from vllm.model_executor.layers import activation, layernorm, vocab_parallel_embedding
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
    from vllm.model_executor.layers.fused_moe.experts import cpu_moe
    from vllm.model_executor.layers.fused_moe.router import gate_linear as gate
    from . import fixed_order
    from .from_torch import SUPPLIED, MOVES
    fixed_order.EXACT |= {"verity.circuit.default", "verity.attention.default"}
    MOVES.update(("verity.circuit.default", "verity.attention.default"))
    SUPPLIED.update({"verity.circuit.default": in_program, "verity.attention.default": attention_in_program})
    half = torch.bfloat16

    def replace(holder, name, f):
        vllms = getattr(holder, name)
        setattr(holder, name, functools.wraps(vllms)(f))
        return vllms

    def linear(x, weight, bias=None):
        if x.dtype != half or weight.dtype != half:
            lacking("linear", f"{x.dtype} times {weight.dtype}")
            return torch.nn.functional.linear(x, weight, bias)
        flat = x.reshape(-1, x.shape[-1])
        y, = rows(linear_rule(*reversed(weight.shape)), (flat, True), (weight, False))
        y = y.view(*x.shape[:-1], -1)
        return y if bias is None else y + bias
    fixed_order.LINEAR[0] = linear

    def norm(self, x, residual=None):
        if x.dtype != half or not self.has_weight or self.variance_size_override is not None or self.weight.dtype != half:
            lacking("norm", "one without weights, or not in bfloat16")
            return vllm_norm(self, x, residual)
        if residual is None and x.shape[-1] % 8:
            lacking("norm", "a row whose width is not a multiple of 8")
            return vllm_norm(self, x, residual)
        eps = x.new_full((1,), self.variance_epsilon, dtype=torch.float32)
        flat = lambda t: (t.reshape(-1, t.shape[-1]), True)
        made = rows(norm_rule(x.shape[-1], residual is not None), flat(x), (self.weight, False), (eps, False),
                    *(flat(t) for t in (residual,) if t is not None))
        made = [m.view(x.shape) for m in made]
        return made[0] if residual is None else tuple(made)
    vllm_norm = replace(layernorm.RMSNorm, "forward_native", norm)

    def rotate(self, positions, query, key_=None):
        if query.dtype != half or type(self).forward_native is not RotaryEmbedding.forward_native:
            lacking("rope", f"{query.dtype}" if query.dtype != half else f"vLLM's {type(self).__name__}")
            return vllm_rotate(self, positions, query, key_)
        turns = self._match_cos_sin_cache_dtype(query)[positions]

        def turn(x):
            flat = x.reshape(len(positions), -1, self.head_size)
            part, rest = flat[..., :self.rotary_dim], flat[..., self.rotary_dim:]
            name = key("rope", library().rope.launch(routine="vllm", heads=flat.shape[1], head_dim=self.rotary_dim,
                                                      rotary_dim=self.rotary_dim, is_neox=self.is_neox_style))
            made = rows(name, (part, True), (turns, True))[0].view(part.shape)
            return torch.cat([made, rest], -1).view(x.shape)
        return turn(query), None if key_ is None else turn(key_)
    vllm_rotate = replace(RotaryEmbedding, "forward_cpu", rotate)

    def activate(name, routine, *given):
        statics = dict(width=given[0].shape[1], activation=name, routine=routine, gated=len(given) == 2, quantization=None)
        return rows(key("activation", statics), *((g, True) for g in given))[0]

    def silu(gate_, up):
        return activate("silu", "cuda_expf", gate_, up)

    def gated(self, x):
        if x.dtype != half:
            lacking("activation", f"{x.dtype}")
            return self.forward_native(x)
        gate_, up = x.reshape(-1, x.shape[-1]).chunk(2, 1)
        return silu(gate_, up).view(*x.shape[:-1], -1)
    replace(activation.SiluAndMul, "forward_cpu", gated)

    def gelu(halves, form):
        """PyTorch's GELU, or vLLM's with a product."""
        def run(self, x):
            if x.dtype != half:
                lacking("activation", f"{x.dtype}")
                return self.forward_native(x)
            flat, kind = x.reshape(-1, x.shape[-1]), form or ("gelu_tanh" if self.approximate == "tanh" else "gelu_erf")
            return activate(kind, "cuda", *(flat.chunk(2, 1) if halves else [flat])).view(*x.shape[:-1], -1)
        return run
    replace(activation.GeluAndMul, "forward_cpu", gelu(True, None))
    replace(activation.GELU, "forward_cpu", gelu(False, "gelu_erf"))
    replace(activation.GELUTanh, "forward_cpu", gelu(False, "gelu_tanh"))

    def embed(self, layer, tokens):
        if layer.weight.dtype != half:
            lacking("embedding", f"{layer.weight.dtype}")
            return torch.nn.functional.embedding(tokens, layer.weight)
        n, w = layer.weight.shape
        return rows(key("embedding", library().embedding.launch(n, w, 1, 0)), (tokens.view(-1, 1), True), (layer.weight, False))[0].view(
            *tokens.shape, w)
    replace(vocab_parallel_embedding.UnquantizedEmbeddingMethod, "embedding", embed)

    vllms = fixed_order.attend

    def attend(q, keys, values, scale, cap=None, slopes=None, mask=None, root=False, sinks=None):
        odd = [n for n, x in dict(slopes=slopes, mask=mask, sinks=sinks).items() if isinstance(x, torch.Tensor) or x]
        why = f"with {', '.join(odd)}" if odd else f"{q.dtype}" if q.dtype != half else \
            "with keys and values of two widths" if not q.shape[1] == keys.shape[2] == values.shape[2] else \
            f"with heads {q.shape[1]} wide" if q.shape[1] % 16 else None
        if why:
            lacking("attention", why)
            return vllms(q, keys, values, scale, cap, slopes, mask, root, sinks)
        return attention(q, keys, values, float(scale), float(cap or 0)).reshape(len(q), -1)
    fixed_order.attend = attend

    def gate_linear(self, x):
        if self.out_dtype == torch.float32 and self.weight.dtype == half and self.bias is None:
            lacking("router's product", "cuBLAS's, with 32-bit results, which batch invariance leaves as it is")
        return vllm_gate(self, x)
    vllm_gate = replace(gate.GateLinear, "forward", gate_linear)

    def choose(hidden_states, router_logits, top_k, use_grouped_topk, renormalize, custom_routing_function=None, scoring_func="softmax",
               routed_scaling_factor=1.0, e_score_correction_bias=None, **groups):
        count, scale, bias = router_logits.shape[-1], routed_scaling_factor or 1.0, e_score_correction_bias
        try:
            one = all((n or 1) == 1 for n in (groups.get("num_expert_group"), groups.get("topk_group")))
            if custom_routing_function is not None or not one or scoring_func not in ("softmax", "sigmoid"):
                raise ValueError("a choice of its own, or by groups")
            if scoring_func == "softmax" and (bias is not None or scale != 1 or router_logits.dtype != half):
                raise ValueError("a softmax with a bias, a scale or 32-bit scores")
            s = library().router.router_launch(*(("topk_softmax", count, 1, top_k, renormalize) if scoring_func == "softmax" else
                                                 ("grouped_topk", count, 1, top_k, renormalize, scale)))
        except ValueError as e:
            lacking("router", str(e))
            return vllm_choose(hidden_states, router_logits, top_k, use_grouped_topk, renormalize, custom_routing_function=custom_routing_function,
                                         scoring_func=scoring_func, routed_scaling_factor=routed_scaling_factor, e_score_correction_bias=bias, **groups)
        if scoring_func == "softmax":
            return tuple(rows(key("router", s), (router_logits, True)))
        bias = router_logits.new_zeros(count, dtype=torch.float32) if bias is None else bias.float()
        return tuple(rows(key("router", s), (router_logits.float(), True), (bias, False)))
    vllm_choose = replace(cpu_moe, "select_experts", choose)

    def experts(x, w13, w2, bias13, bias2, share, ids, act, isa, shared_already=False):
        count, limit = len(w13), fixed_order.LIMIT[-1]
        why = "a bias" if bias13 is not None or bias2 is not None else f"activation {act}" if act != "silu" or limit else \
            f"{x.dtype} times {w13.dtype}" if {x.dtype, w13.dtype, w2.dtype} != {half} else "weights on the input" if shared_already else \
            f"{x.shape[1]} and {w2.shape[2]} wide" if x.shape[1] % 16 or w2.shape[2] % 16 else None
        if why:
            lacking("experts", why)
            return vllm_experts(x, w13, w2, bias13, bias2, share, ids, act, isa, shared_already)
        fixed_order.note(count, ids)
        parts = []
        for k in range(ids.shape[1]):
            at = ids[:, k:k + 1]
            y, = rows(expert_rule(count, x.shape[1], w13.shape[1], False), (x, True), (at, True), (w13, False))
            y, = rows(expert_rule(count, w2.shape[2], w2.shape[1], True), (silu(*y.chunk(2, 1)), True), (at, True), (share[:, k:k + 1], True), (w2, False))
            parts.append(y)
        return rows(key("experts' sum", dict(k=len(parts), width=w2.shape[1], routine="vllm")), (torch.stack(parts, 1), True))[0]
    vllm_experts = replace(cpu_moe, "cpu_fused_moe", experts)


# In a program.
def place(name, *given):
    """The place of a circuit: its inputs and outputs as words, one to a wire. Lowering puts its gates there."""
    module, (ins, outs) = here_module(), ports(name)
    assert [size_of(g) for g in given] == [n for n, _ in ins], f"{name}: {[size_of(g) for g in given]} words for {ins}"
    d = module.intern("circuit", name, tuple(ins), tuple(outs))
    return here().bind(d, given, array(sum(n for n, _ in outs)))


def here_module():
    from verity_program import frontend
    return frontend.MODULE


def size_of(x):
    from verity_program.frontend import shape
    return size(shape(x))


def in_program(t, node, name, given):
    from .from_torch import Tensor, located
    made, at, out = located(place(name, *(t.one(g.at) for g in given))), 0, []
    for n, _ in ports(name)[1]:
        out.append(Tensor(made[at:at + n]))
        at += n
    return out


def attention_in_program(t, node, q, keys, values, scale, cap):
    """FlashAttention's tiles depend on the number of entries, so the program has a circuit for each number, and takes the
    one for the entries in use."""
    from .from_torch import Tensor, located, const
    heads, width = q.at.shape
    room, (kv_heads, _, _) = keys.room, keys.at.shape

    def over(k):
        name = attention_rule(k, heads, width, kv_heads, cap)

        def run(count, q, keys, values, *words):
            oldest = [places.Places(x.wires.runs).reshape(kv_heads, room, width) for x in (keys, values)]
            oldest = [places.concat([x[:, k - 1 - i][None] for i in range(k)]) for x in oldest]
            return place(name, q, *(t.one(x) for x in oldest), *words)
        return run

    def choose(k):
        if k == room:
            return over(k)
        return lambda count, *rest: cond(gate("eq", count, gate("const", param=k)), over(k), choose(k + 1), count, *rest)
    made = choose(1)(t.counts[room], *(t.one(x.at) for x in (q, keys, values)), *(const(float(w)) for w in scaled(scale, cap)))
    return Tensor(located(made).reshape(heads, width))
