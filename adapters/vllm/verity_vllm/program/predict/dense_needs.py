"""What a dense decoder's engine calls for one step on one rank under vLLM's batch-invariant eager launch, counted from the
advice alone: each Definition by id with its calls (`served_needs.Need`).

Per step, over its R rows: the embedding and layer 0's input norm of each row; in each layer the q/k/v projection, the
rotation of each row's query and key heads, each row's attention over its keys at the launch's statics, the output
projection, the two fused add-and-norms (the post-attention norm and the next layer's input norm, or the final norm), the
gate/up projection, the gated activation and the down projection; then the LM head and the token select of each request's
last row.  A request that does not sample greedily is refused its select (`Need.gap`).
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

from verity.circuits.defs import bind
from verity_vllm.engine.profiles.model_description import MLP, Attention, ModelDescription
from verity_vllm.program.frontend import targets

from .served_needs import Need, Unexpressible

__all__ = ["DenseNeeds"]


class DenseNeeds:
    """The needs of ``desc`` (a dense description) on ``target``, which must be batch-invariant, at one rank of ``world``."""

    def __init__(self, desc: ModelDescription, target: Any, world: int = 1) -> None:
        layer = desc.layers[0]
        a, mlp = layer.attention, layer.ffn
        if not isinstance(a, Attention) or not isinstance(mlp, MLP) or any(other != layer for other in desc.layers):
            raise Unexpressible(f"vocabulary cannot express: {desc.model_type} (a dense decoder of grouped-query attention)")
        other = [f for f, on in (
            ("attention biases", a.bias), ("a per-head q/k norm", a.qk_norm), ("a sliding window", a.window is not None),
            ("attention logit softcapping", a.softcap is not None), ("a query scalar", a.scale is not None),
            ("a q/k/v clip", a.clip is not None), ("a partial rotary width", a.rotary != a.D), (f"activation {mlp.act!r}", mlp.act != "silu"),
            ("MLP biases", mlp.bias), (f"{layer.norms} norms a layer", layer.norms != 2), ("a parallel residual", layer.parallel),
            (f"norm {desc.norm!r}", desc.norm != "rms"), ("a scaled embedding", desc.embed_scale),
            ("final logit softcapping", desc.logit_softcap is not None), (f"{desc.weights} weights", desc.weights != "bf16")) if on]
        if other:
            raise Unexpressible(f"vocabulary cannot express: {desc.model_type} with " + ", ".join(other))
        if int(world) != 1:
            raise Unexpressible(f"vocabulary cannot express: a dense decoder at {world} ranks (one rank)")
        if not target.batch_invariant:
            raise Unexpressible("vocabulary cannot express: a dense decoder under vLLM's default kernels (batch-invariant only)")
        self.d, self.a, self.mlp, self.tp = desc, a, mlp, target
        self._memo: dict[tuple, Need] = {}

    def _need(self, make: Any, *args: Any, **kw: Any) -> Need:
        """The Need of ``make(*args, **kw)``, a Definition's specialization."""
        key = (make, args, tuple(sorted(kw.items())))
        if key not in self._memo:
            f = make(*args, **kw)
            self._memo[key] = Need(f.name, f.id)
        return self._memo[key]

    def step(self, rows: Sequence[tuple[int, int]], greedy: Sequence[bool]) -> Counter[Need]:
        """One step of requests' rows ``rows``, each ``(start, n)``: n rows from position start; ``greedy[i]`` is whether
        request i samples greedily."""
        from verity_vllm.definitions.registry import act, b1
        d, a, tp = self.d, self.a, self.tp
        H, V, NL, EPS = d.H, d.V, d.NL, d.EPS
        R, q, seqlen_q = sum(n for _, n in rows), len(rows), max((n for _, n in rows), default=0)
        need: Counter[Need] = Counter()
        need[self._need(bind, b1.Embedding, V=V, H=H)] += R
        need[self._need(targets.rmsnorm_spec, tp, H, EPS, R)] += R
        per_layer: Counter[Need] = Counter()
        for K, N in ((H, (a.NH + 2 * a.KVH) * a.D), (a.NH * a.D, H), (H, 2 * self.mlp.width), (self.mlp.width, H)):
            per_layer[self._need(targets.gemm_spec, tp, K, N)] += R
        per_layer[self._need(bind, b1.RoPE, NHEADS=a.NH, D=a.D)] += R
        per_layer[self._need(bind, b1.RoPE, NHEADS=a.KVH, D=a.D)] += R
        for start, n in rows:
            for i in range(n):
                per_layer[self._need(targets.attention_spec, tp, start + i + 1, a.NH, a.KVH, a.D, seqlen_q, i, n)] += 1
        per_layer[self._need(targets.rmsnorm_fused_spec, tp, H, EPS, M=R)] += 2 * R
        per_layer[self._need(bind, act.SiluMul, I=self.mlp.width)] += R
        for nd, n in per_layer.items():
            need[nd] += NL * n
        need[self._need(targets.gemm_spec, tp, H, V)] += q
        for g in greedy:
            need[self._need(bind, b1.TokenSelect, V=V) if g else
                 Need("token-select", f"select-sampled{{V={V}}}", "sampling other than greedy", "no")] += 1
        return need
