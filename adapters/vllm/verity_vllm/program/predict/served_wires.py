"""The wires of a step of the served engine `program.predict.served_needs.ServedNeeds` counts: every call of the step in the
order the fold names them (`observe.fold`), its site, and where each of its operands is read from, stated as a
`program.predict.wiring` wiring of segments and the step's parameters.

A step of q decoding requests is one wiring, whatever its requests' positions and kept rows: those are its parameters,
four a request (its start, its kept rows, and the class and settings size of the row its later draft passes continue
from) and two a row (its class and its settings size).  A segment is one section of the step, a decoder layer of the
target, the target's embedding or head, a draft pass: the layers of one kind are one segment, their weights and what they
read of the layers before them its arguments.

Every weight a call reads, the draft layer's included, is a registered field (`registered_weight_fields`).  A carried value
(``["h"]``) is read only where no call of the step wrote what it reads: the requests' tokens the embedding looks up and the
drafts the acceptance verifies (the step before sampled them), the cache's rows of the keys before the step's (the steps
before wrote them), and a pass's launch padding rows where the calls before them ran on the pass's rows alone (what the
buffers held).  The wires follow the fold's naming of the served engine's logged calls, accidents included: the draft
layer's sites lose their layer, and their position where the fold attributes none, as the fold names them.  A step this
states no wires for has its reason (`ServedWires.refusal`).
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from verity.circuits.ops.prims import const
from verity.circuits.types import Array, RecordType, Type

from .served_needs import CACHE_BITS, EH_NORM_WARPS, INDEXER_K_EPS, Q_SCALE, TOPK, Request, ServedNeeds
from .step_needs import Need
from .wiring import named

__all__ = ["ServedWires", "registered_weight_fields", "weight_fields"]

#: a carried value: what no call of the step wrote (the module's docstring says which)
H_ = ["h"]
_T, _t, _L = "t=N/layers.{L}/", "t=N/", "layers.{L}/"
#: where the fold names the first draft pass's calls: its position and layer, its position alone, or its layer alone
FIRST_DRAFT = {"eh_proj": _T, "input_layernorm": _T, "fused_qkv_a_proj": _T, "wk_weights_proj": _T, "q_b_proj": _T, "W_UK_T": _T,
               "wq_b": _T, "W_UV": _T, "o_proj": _T}
#: where the fold names a later draft pass's calls (none: neither), and the padding rows of its gate and routed experts
LATER_DRAFT = {"eh_proj": _L, "input_layernorm": _L, "fused_qkv_a_proj": _L, "q_b_proj": _L, "W_UK_T": _L, "o_proj": _L, "W_UV": _T,
               "q_a_layernorm": _t, "mqa_q": _t, "fused_allreduce_rms_norm": _t, "gate": _t, "routed": _t, "lm_head": _t,
               "all_gather": _t, "argmax": _t}
_TOKEN_KEYS = re.compile(r"(?<=[{,])(\w+)=[^,{}]*")


class Unwired(Exception):
    """A step whose wires this does not state, and why."""


def weight_fields(t: Type) -> dict[str, tuple[int, int]]:
    """Each leaf field of the registered weights' type ``t`` by its dotted path (``layers.3.w13``), with its first leaf and
    its leaves."""
    out: dict[str, tuple[int, int]] = {}

    def walk(t: Type, base: int, path: tuple[str, ...]) -> None:
        if isinstance(t, RecordType):
            for name, ft in t.fields:
                walk(ft, base, (*path, name))
                base += ft.leaves
        elif isinstance(t, Array) and isinstance(t.elem, RecordType):
            for i in range(t.n):
                walk(t.elem, base + i * t.elem.leaves, (*path, str(i)))
        else:
            out[".".join(path)] = (base, t.leaves)
    walk(t, 0, ())
    return out


def registered_weight_fields(phi: Any, kv_cache_dtype: str) -> dict[str, tuple[int, int]]:
    """`weight_fields` of the weights φ registers, as the fold lays them out (`observe.fold.fold.weights_type_of`, its
    block-FP8 scales in the target's layout)."""
    from verity_vllm.observe.fold import fold as F
    from verity_vllm.observe.fold.profiles.generic import build_profile
    profile = build_profile(str(phi.model.get("role") or phi.model.get("repo")), int(phi.tp["world"]), hf_config=dict(phi.hf_config),
                            repo=phi.model.get("repo"), revision=phi.model.get("revision"), kv_cache_dtype=kv_cache_dtype)
    config = dict(profile.config or {})
    layout = F._targets().fp8_weight_scale_layout(phi.target_profile())
    if config.get("FP8_BLOCK") and layout != "f32_blocks":
        config["FP8_WEIGHT_SCALES"] = layout
    return weight_fields(F.weights_type_of(profile, config))


def _x(e: int | str) -> int | str:
    return e if isinstance(e, int) else f"$({e})"


def _pid(need: Need, **exprs: str) -> str:
    """``need``'s id with each named static the expression in its place."""
    if need.gap:
        raise Unwired(f"a call no Definition states: {need.route} {need.id} ({need.gap})")
    return _TOKEN_KEYS.sub(lambda m: f"{m.group(1)}=$({exprs[m.group(1)]})" if m.group(1) in exprs else m.group(0), need.id)


class _N:
    """A read of call ``node``'s result from ``base``, ``count`` leaves (``shape``: `check.match.recorded`'s), the call
    ``less`` (an expression) after ``node``."""
    __slots__ = ("node", "base", "count", "shape", "less")

    def __init__(self, node: int, base: int, count: int | str, shape: tuple = (), less: str = "") -> None:
        self.node, self.base, self.count, self.shape, self.less = node, base, count, shape, less


class _Emit:
    """The step's calls as segments: each section's units, numbers before the section's first call and weights its args."""

    def __init__(self, world: int) -> None:
        self.world, self.n, self.start = world, 0, 0
        self.sections: list[tuple[list, list]] = []
        self.units: list[list] = []
        self.args: list[int] = []
        self.keys: dict[tuple[str, int], int] = {}

    def section(self) -> None:
        if self.units:
            self.sections.append((self.units, self.args))
        self.units, self.args, self.keys, self.start = [], [], {}, self.n

    def arg(self, kind: str, value: int) -> str:
        i = self.keys.get((kind, value))
        if i is None:
            i = self.keys[(kind, value)] = len(self.args)
            self.args.append(value)
        return f"a{i}"

    def back(self, node: int, less: str = "") -> int | str:
        if node >= self.start:
            e: int | str = self.n - node
        else:
            e = f"{self.arg('back', self.start - node)}+{self.n - self.start}"
        if less:
            e = f"{e}-({less})"
        return _x(e)

    def read(self, s: Any) -> list:
        if isinstance(s, _N):
            return ["n", self.back(s.node, s.less), s.base, _x(s.count), list(s.shape)]
        if isinstance(s, tuple) and s[0] == "w":
            _, base, count, shape, more = s
            a = self.arg("w", base)
            return ["w", _x(f"{a}+{more}" if more else a), count, json.loads(json.dumps(shape))]
        if isinstance(s, tuple) and s[0] == "ring":
            _, own, n, merged = s
            return ["ring", self.read(own), n, self.world, merged]
        if isinstance(s, tuple) and s[0] == "rows":
            _, first, parts, base, count = s
            return ["rows", self.back(first.node), _x(parts), base, count]
        return s

    def call(self, did: str, site: str, *ops: Sequence[Any]) -> int:
        u = [did, site, [[self.read(s) for s in op] for op in ops], 1]
        if self.units and self.units[-1][:3] == u[:3]:
            self.units[-1][3] += 1
        else:
            self.units.append(u)
        self.n += 1
        return self.n - 1


class ServedWires:
    """The wires of ``served``'s steps over the registered weights' fields ``fields`` (`weight_fields`)."""

    def __init__(self, served: ServedNeeds, fields: Mapping[str, tuple[int, int]]) -> None:
        self.s, self.f = served, fields
        self._wirings: dict[int, tuple[list, dict[str, list]]] = {}
        self._settings: dict[int, int] = {}

    def refusal(self, requests: Sequence[Request], launch: int) -> str | None:
        """Why a step of ``requests`` at ``launch`` has no wires stated, or None."""
        from verity_vllm.definitions.registry import tp_allreduce as AR
        s = self.s
        if s.world == 1:
            return "one rank: the embedding fused with layer 0's norm and the fused add and norm, whose wires are not stated"
        if not requests or any(r.drafts != s.k or r.rows != s.k + 1 for r in requests):
            return "a request that is not one verified token and its k drafts (a prompt's rows)"
        if any(r.kept is None for r in requests):
            return "a request whose kept rows the advice does not state (a finishing request's)"
        if any(not r.greedy for r in requests):
            return "a request that does not sample greedily"
        if any(r.start + 1 <= TOPK for r in requests):
            return f"a row of at most {TOPK} keys, which selects no keys"
        if any((r.start + i + 1) % TOPK == 0 for r in requests for i in range(r.rows)):
            return f"a row whose keys fill its class (a multiple of {TOPK}), whose rows the concentrator reads unpadded"
        if launch != sum(r.rows for r in requests):
            return "a target launch past the step's rows (its padding rows' wires are not stated)"
        device = (s.tp.compute_capability, s.tp.num_sms)
        if max(launch, s.launch(len(requests))) > AR.fused_max_tokens(s.H, s.world, device):
            return "a launch past the fused all-reduce norm's, its all-reduce and add and norm apart"
        return None

    def settings(self, N: int) -> int:
        """The leaves of the concentrator's settings over a class of N keys, the bits `DsaButterflySettings` declares."""
        from verity_vllm.definitions.registry.dsa_topk_mask import butterfly_switches
        if N not in self._settings:
            self._settings[N] = int(butterfly_switches(N, TOPK))
        return self._settings[N]

    def params(self, requests: Sequence[Request]) -> list[int]:
        """A step's parameters: each request's start, kept rows, and the class and settings size of the row its later draft
        passes continue from, then each row's class and settings size."""
        from verity_vllm.program.frontend.rules.vllm_dsa import long_row_keys
        out: list[int] = []
        for r in requests:
            assert r.kept is not None
            N = long_row_keys(r.start + r.kept, TOPK)
            out += [r.start, r.kept, N, self.settings(N)]
        for r in requests:
            for i in range(r.rows):
                N = long_row_keys(r.start + i + 1, TOPK)
                out += [N, self.settings(N)]
        return out

    def wiring(self, q: int) -> tuple[list, dict[str, list]]:
        """The wiring of a step of q decoding requests, ``[segment, args]`` items, and its segments by name."""
        if q not in self._wirings:
            e = _Emit(self.s.world)
            _Step(self, e, q).build()
            e.section()
            segments: dict[str, list] = {}
            items = []
            for units, args in e.sections:
                name = named(units)
                segments.setdefault(name, units)
                items.append([name, args])
            self._wirings[q] = (items, segments)
        return self._wirings[q]


class _Step:
    """The calls of a step of q decoding requests, emitted in the fold's order."""

    def __init__(self, wires: ServedWires, e: _Emit, q: int) -> None:
        s = self.s = wires.s
        self.f, self.e, self.q = wires.f, e, q
        self.Q = s.k + 1
        self.R = q * self.Q
        self.cos = self.f["cos_sin"][0]

    # the step's parameters (`ServedWires.params`)
    def ps(self, r: int) -> str:
        return f"p{4 * r}"

    def pk(self, r: int) -> str:
        return f"p{4 * r + 1}"

    def pNk(self, r: int) -> str:
        return f"p{4 * r + 2}"

    def pSk(self, r: int) -> str:
        return f"p{4 * r + 3}"

    def pN(self, i: int) -> str:
        return f"p{4 * self.q + 2 * i}"

    def pS(self, i: int) -> str:
        return f"p{4 * self.q + 2 * i + 1}"

    def rope(self, pos: str) -> tuple:
        R = self.s.R
        return ("wx", f"{self.cos}+{R}*({pos})", R)

    def w(self, path: str, more: int = 0, count: int | None = None, shape: tuple = ()) -> tuple:
        base, leaves = self.f[path]
        return ("w", base, leaves if count is None else count, shape, more)

    def grid(self, base: int, N: int, K: int) -> tuple:
        """TRT-LLM's shuffled BlockMajorK expert stack [E, N, K] at ``base`` as the routed experts read it."""
        E = self.s.E
        return ("w", base, E * N * K, ("grid", 128, 1, ((K // 128, 128 * N), (2, 1024), (8, 128), (N // 16, 2048), (E, N * K))), 0)

    def call(self, did: str, site: str, *ops: Sequence[Any]) -> int:
        return self.e.call(did, site, *[[self._wx(s) for s in op] for op in ops])

    @staticmethod
    def _wx(s: Any) -> Any:
        if isinstance(s, tuple) and s[0] == "wx":
            return ["w", f"$({s[1]})", s[2], []]
        return s

    def ring(self, node: int, n: int, merged: bool) -> tuple:
        return ("ring", _N(node, 0, n), n, merged)

    # Definitions
    def ids(self) -> None:
        from verity_vllm.definitions.registry import b1, b1_tp2, dsa, dsa_ds_mla, dsa_e4m3, dsa_topk_mask, mtp_draft, spec, trtllm_moe_routed
        from verity_vllm.definitions.registry import deepgemm as DG
        from verity_vllm.definitions.registry.dsa_norm import DsaRMSNorm
        from verity_vllm.definitions.registry.sparse_mla_trtllm import SPARSE_MLA_E4M3_TRTLLM_GLM53, SparseMlaE4m3Trtllm, ctas_kv
        s, b = self.s, self.s._bind
        H, W = s.H, s.KVL + s.R
        self.quant = {K: _pid(b(DG.Fp8GroupQuantUe8m0Byte, K=K)) for K in (H, s.QL, s.NH * s.VH, s.I, s.SI)}
        self.mm: Callable[[int, int], str] = lambda K, N: _pid(b(DG.ScaledMmMxf8Rows, K=K, N=N))
        self.shard = _pid(s.shard(), **({"START": f"{s.VS}*r"} if "START=" in s.shard().id else {}))
        ar = b1_tp2.all_reduce(s.world, H)
        self.all_reduce = _pid(Need(ar.name, ar.id))
        g = b1_tp2.all_gather(s.world, s.VS)
        self.gather = _pid(Need(g.name, g.id))
        self.rms = lambda M: _pid(s._rmsnorm(M))
        self.arn = lambda M: _pid(s._all_reduce_norm(M))
        self.cublas = lambda M, K, N: _pid(s._cublas(M, K, N))
        self.router = lambda M: _pid(s._router(M))
        self.dsa_rms = _pid(b(DsaRMSNorm, N=s.QL, EPS=s.EPS))
        self.latent = _pid(b(dsa_ds_mla.DsaLatentRowFp8, KVL=s.KVL, R=s.R, EPS=s.EPS))
        self.k_row = _pid(b(dsa.DsaIndexerKRow, D=s.ID, ROPE=s.R, EPS=INDEXER_K_EPS))
        self.mqa_q = _pid(b(dsa_e4m3.DsaMqaQCuteDsl, NH=s.NH, NOPE=s.KVL, R=s.R, SCALE=Q_SCALE))
        self.index_q = _pid(b(dsa_e4m3.DsaIndexerQCuteDsl, H=s.IH, D=s.ID, ROPE=s.R))
        self.uk = _pid(s._kind("batched_gemm", B=s.NH, K=s.NOPE, N=s.KVL, DOT=s.dot))
        self.uv = _pid(s._kind("batched_gemm", B=s.NH, K=s.KVL, N=s.VH, DOT=s.dot))
        long_ = TOPK + 1
        self.logits = lambda T: _pid(b(dsa.DsaMqaLogitsBlackwell, N=long_, H=s.IH, D=s.ID), N=T)
        self.topk = lambda T: _pid(b(dsa_topk_mask.DsaTopKRow, N=long_, TOPK=TOPK), N=T)
        self.mask = lambda N: _pid(b(dsa_topk_mask.DsaTopKMask, N=2 * TOPK, TOPK=TOPK), N=N)
        self.settings = lambda N: _pid(b(dsa_topk_mask.DsaButterflySettings, N=2 * TOPK, K=TOPK), N=N)
        self.rows_pad = lambda T, N: _pid(b(dsa_topk_mask.DsaButterflyRowsPad, T=long_, N=2 * TOPK, K=TOPK, W=W, E=CACHE_BITS), T=T, N=N)
        self.ns = {n: ctas_kv(n, sms=int(s.tp.num_sms), max_seq_len=TOPK, top_k=TOPK) for n in (self.R, self.q)}
        self.sparse = {n: _pid(b(SparseMlaE4m3Trtllm, T=TOPK, NS=NS, **SPARSE_MLA_E4M3_TRTLLM_GLM53)) for n, NS in self.ns.items()}
        self.silu = {I: _pid(s._kind("silu_mul", I=I)) for I in (s.I, s.SI)}
        self.routed_quant = _pid(b(DG.Fp8GroupQuantUe8m0, K=H, G=128))
        self.moe = _pid(b(trtllm_moe_routed.MoeFfnTrtllm, E=s.E, TOPK=s.TOPK_E, SCALE=s.RSF, H=H, I=s.SI))
        self.res_add = _pid(b(b1.ResidualAdd, N=H))
        self.select = _pid(b(b1.TokenSelect, V=s.V))
        self.accept = _pid(b(spec.Accept, K=s.k))
        block = 1 << (H - 1).bit_length()
        self.eh_norm = _pid(b(mtp_draft.MtpEhNorm, H=H, BLOCK=block, WARPS=EH_NORM_WARPS, EPS=s.EPS))
        self.pad32 = const(32, 0xFFFFFFFF).id
        self.pad8 = const(8, 0).id
        self.pos = lambda e: const(64, 0).id.replace("0" * 16, f"$h16({e})")

    def build(self) -> None:
        s, e, q, Q, R = self.s, self.e, self.q, self.Q, self.R
        self.ids()
        H = s.H
        e.section()
        emb = [self.call(self.shard, "t=N/embed_tokens", [H_], [self.w("embed")]) for _ in range(R)]
        ar = [self.call(self.all_reduce, "t=N/all_reduce", [self.ring(emb[i], H, Q == 1)]) for i in range(R)]
        rows = [(r, j) for r in range(q) for j in range(Q)]
        out, resid, sel = ar, (ar, 0), None
        indexers = sorted(s.indexer_layers)
        for L in range(s.NL):
            e.section()
            path = f"dense_layers.{L}" if L < s.dense else f"layers.{L - s.dense}"
            ix = f"indexers.{indexers.index(L)}" if L in s.indexer_layers else None

            def site(op: str, L: int = L) -> str:
                return f"t=N/layers.$({e.arg('layer', L)})/{op}"

            def wf(name: str, path: str = path) -> tuple:
                return self.w(f"{path}.{name}")

            def iwf(name: str, ix: str | None = ix) -> tuple:
                return self.w(f"{ix}.{name}")
            if L == 0:
                x = [self.call(self.rms(R), site("input_layernorm"), [_N(ar[i], 0, H)], [wf("ln1")]) for i in range(R)]
                resid = (ar, 0)
            else:
                x = [self.call(self.arn(R), site("fused_allreduce_rms_norm"), [self.ring(out[i], H, False)],
                               [_N(resid[0][i], resid[1], H)], [wf("ln1")]) for i in range(R)]
                resid = (x, H)
            got = self.attention(x, rows, site, wf, iwf if ix else None, sel, lambda r, j: f"{self.ps(r)}+{j}")
            sel = got["sel"]
            post = [self.call(self.arn(R), site("fused_allreduce_rms_norm"), [self.ring(got["o"][i], H, False)],
                              [_N(resid[0][i], resid[1], H)], [wf("ln2")]) for i in range(R)]
            out = self.moe_ffn(post, R, R, site, wf) if L >= s.dense else self.mlp(post, R, site, wf)
            resid = (post, H)
        e.section()
        fin = [self.call(self.arn(R), "t=N/fused_allreduce_rms_norm", [self.ring(out[i], H, False)], [_N(post[i], H, H)],
                         [self.w("norm")]) for i in range(R)]
        lm = [self.call(self.cublas(R, H, s.VS), "t=N/lm_head", [_N(fin[i], 0, H)], [self.w("lm_head")]) for i in range(R)]
        ag = [self.call(self.gather, "t=N/all_gather", [self.ring(lm[i], s.VS, Q == 1)]) for i in range(R)]
        bonus = [self.call(self.select, "t=N/argmax", [_N(ag[r * Q + s.k], 0, s.V)]) for r in range(q)]
        drafts = [[self.call(self.select, "t=N/argmax", [_N(ag[r * Q + j], 0, s.V)]) for j in range(s.k)] for r in range(q)]
        for r in range(q):
            self.call(self.accept, "t=N/accept", [H_], [*(_N(d, 0, 1) for d in drafts[r]), _N(bonus[r], 0, 1)])
        prev = self.first_draft(fin)
        for p in range(2, s.k + 1):
            prev = self.later_draft(p, prev)

    def attention(self, x: list[int], rows: list[tuple[int, int]], site: Callable[[str], str], wf: Callable[[str], Any],
                  iwf: Callable[[str], Any] | None, sel: list[int] | None, pos: Callable[[int, int], str]) -> dict[str, Any]:
        """A layer's attention over a pass whose launch is its rows (the target's, the first draft pass's), each row
        selecting its keys (``iwf``: its indexer's weights) or reading the selection ``sel`` its indexer layer made."""
        s = self.s
        H, QL, KVL, RD, NOPE, NH, IH, ID, M = s.H, s.QL, s.KVL, s.R, s.NOPE, s.NH, s.IH, s.ID, len(rows)
        W = KVL + RD
        q8 = [self.call(self.quant[H], site("fp8_quant"), [_N(x[i], 0, H)]) for i in range(M)]
        qkv = [self.call(self.mm(H, QL + W), site("fused_qkv_a_proj"), [_N(q8[i], 0, H)], [_N(q8[i], H, H // 128)],
                         [wf("qkv_a_w")], [wf("qkv_a_ws")]) for i in range(M)]
        if iwf:
            wk = [self.call(self.cublas(M, H, ID + IH), site("wk_weights_proj"), [_N(x[i], 0, H)], [iwf("wk_w")]) for i in range(M)]
        qa = [self.call(self.dsa_rms, site("q_a_layernorm"), [_N(qkv[i], 0, QL)], [wf("q_a_ln")]) for i in range(M)]
        lat = [self.call(self.latent, site("kv_a_layernorm"), [_N(qkv[i], QL, W)], [wf("kv_a_ln")], [self.rope(pos(*rows[i]))],
                         [wf("k_scale")]) for i in range(M)]
        if iwf:
            ik = [self.call(self.k_row, site("indexer_k"), [_N(wk[i], 0, ID)], [iwf("k_norm_w")], [iwf("k_norm_b")],
                            [self.rope(pos(*rows[i]))]) for i in range(M)]
        qq = [self.call(self.quant[QL], site("fp8_quant"), [_N(qa[i], 0, QL)]) for i in range(M)]
        qb = [self.call(self.mm(QL, NH * (NOPE + RD)), site("q_b_proj"), [_N(qq[i], 0, QL)], [_N(qq[i], QL, QL // 128)],
                        [wf("q_b_w")], [wf("q_b_ws")]) for i in range(M)]
        uk = [self.call(self.uk, site("W_UK_T"), [_N(qb[i], 0, NH * NOPE, (NOPE, NOPE + RD, 1))], self.heads_of(wf, "w_uk_t", NOPE, KVL))
              for i in range(M)]
        if iwf:
            iq8 = [self.call(self.quant[QL], site("fp8_quant"), [_N(qa[i], 0, QL)]) for i in range(M)]
            iqb = [self.call(self.mm(QL, IH * ID), site("wq_b"), [_N(iq8[i], 0, QL)], [_N(iq8[i], QL, QL // 128)],
                             [iwf("wq_b_w")], [iwf("wq_b_ws")]) for i in range(M)]
        mq = [self.call(self.mqa_q, site("mqa_q"), [_N(uk[i], 0, NH * KVL)], [_N(qb[i], NOPE, NH * RD, (RD, NOPE + RD, 1))],
                        [self.rope(pos(*rows[i]))]) for i in range(M)]
        if iwf:
            iq = [self.call(self.index_q, site("indexer_q"), [_N(iqb[i], 0, IH * ID)], [self.rope(pos(*rows[i]))],
                            [_N(wk[i], ID, IH)]) for i in range(M)]
            lg = []
            for i, (r, j) in enumerate(rows):
                mine = range(i - j, i + 1)
                lg.append(self.call(self.logits(f"{pos(r, j)}+1"), site("mqa[t=N]"), [_N(iq[i], 0, IH * ID)], [_N(iq[i], IH * ID, IH)],
                                    [H_, *(_N(ik[m], 0, ID) for m in mine)], [H_, *(_N(ik[m], ID, 1) for m in mine)]))
            sel, pad = [], None
            for i, (r, j) in enumerate(rows):
                T, N = f"{pos(r, j)}+1", self.pN(i)
                self.call(self.topk(T), site("topk[t=N]"), [_N(lg[i], 0, T)])
                if pad is None:
                    pad = self.call(self.pad32, "t=N/topk_mask[t=N]/pad")
                mk = self.call(self.mask(N), site("topk_mask[t=N]"), [_N(lg[i], 0, T), _N(pad, 0, f"{N}-({T})", (1, 0, 0))])
                sel.append(self.call(self.settings(N), site("topk_settings[t=N]"), [_N(mk, 0, N)]))
        assert sel is not None
        pad = self.call(self.pad8, "t=N/sparse_mla_rows[t=N]/pad")
        sp = []
        for i, (r, j) in enumerate(rows):
            T, N = f"{pos(r, j)}+1", self.pN(i)
            rp = self.call(self.rows_pad(T, N), site("sparse_mla_rows[t=N]"), [_N(sel[i], 0, self.pS(i))],
                           [H_, *(_N(lat[m], W, W) for m in range(i - j, i + 1))], [_N(pad, 0, f"({N}-({T}))*{W}", (1, 0, 0))])
            sp.append(self.call(self.sparse[M], site(f"sparse_mla[t=N,ctas={self.ns[M]}]"), [_N(mq[i], 0, NH * KVL, (KVL, W, 1))],
                                [_N(mq[i], KVL, NH * RD, (RD, W, 1))], [_N(rp, 0, TOPK * W)]))
        o = self.out_proj(sp, M, M, site, wf)
        return {"o": o, "sel": sel, "lat": lat}

    def heads_of(self, wf: Callable[[str], Any], name: str, K: int, N: int) -> list:
        w = wf(name)
        return [("w", w[1], K * N, (K, 1, N), h * K * N) for h in range(self.s.NH)]

    def out_proj(self, sp: list[int], n: int, M: int, site: Callable[[str], str], wf: Callable[[str], Any]) -> list[int]:
        """The absorbed values of a pass's n rows, and o_proj at its launch M (its padding rows' quant reads carried values)."""
        s = self.s
        HV = s.NH * s.VH
        uv = [self.call(self.uv, site("W_UV"), [_N(sp[i], 0, s.NH * s.KVL)], self.heads_of(wf, "w_uv", s.KVL, s.VH)) for i in range(n)]
        oq = [self.call(self.quant[HV], site("fp8_quant"), [_N(uv[i], 0, HV)] if i < n else [H_]) for i in range(M)]
        return [self.call(self.mm(HV, s.H), site("o_proj"), [_N(oq[i], 0, HV)], [_N(oq[i], HV, HV // 128)], [wf("o_w")], [wf("o_ws")])
                for i in range(M)]

    def mlp(self, post: list[int], M: int, site: Callable[[str], str], wf: Callable[[str], Any]) -> list[int]:
        s, H, I = self.s, self.s.H, self.s.I
        q8 = [self.call(self.quant[H], site("fp8_quant"), [_N(post[i], 0, H)]) for i in range(M)]
        gu = [self.call(self.mm(H, 2 * I), site("gate_up_proj"), [_N(q8[i], 0, H)], [_N(q8[i], H, H // 128)], [wf("gate_up_w")],
                        [wf("gate_up_ws")]) for i in range(M)]
        si = [self.call(self.silu[I], site("silu_and_mul"), [_N(gu[i], 0, 2 * I)]) for i in range(M)]
        sq = [self.call(self.quant[I], site("fp8_quant"), [_N(si[i], 0, I)]) for i in range(M)]
        return [self.call(self.mm(I, s.H), site("down_proj"), [_N(sq[i], 0, I)], [_N(sq[i], I, I // 128)], [wf("down_w")],
                          [wf("down_ws")]) for i in range(M)]

    def moe_ffn(self, post: list[int], n: int, M: int, site: Callable[[str], str], wf: Callable[[str], Any],
                pad_site: Callable[[str], str] | None = None) -> list[int]:
        """The shared and routed experts of a pass's n rows at its launch M: the calls at the launch whose input is a call of
        the pass's rows read carried values in its padding rows, at ``pad_site``."""
        H, SI, E = self.s.H, self.s.SI, self.s.E
        ps = pad_site or site

        def first(i: int, node: list[int]) -> list:
            return [_N(node[i], 0, H)] if i < n else [H_]
        pq = [self.call(self.quant[H], site("per_token_group_fp8_quant_packed"), first(i, post)) for i in range(M)]
        sgu = [self.call(self.mm(H, 2 * SI), site("fp8_gemm_nt_op"), [_N(pq[i], 0, H)], [_N(pq[i], H, H // 128)],
                         [wf("sh_gate_up_w")], [wf("sh_gate_up_ws")]) for i in range(M)]
        si = [self.call(self.silu[SI], site("silu_and_mul"), [_N(sgu[i], 0, 2 * SI)]) for i in range(M)]
        sq = [self.call(self.quant[SI], site("per_token_group_fp8_quant_packed"), [_N(si[i], 0, SI)]) for i in range(M)]
        sd = [self.call(self.mm(SI, H), site("fp8_gemm_nt_op"), [_N(sq[i], 0, SI)], [_N(sq[i], SI, SI // 128)],
                        [wf("sh_down_w")], [wf("sh_down_ws")]) for i in range(M)]
        g = [self.call(self.router(M), (site if i < n else ps)("gate"), first(i, post), [wf("gate_w")]) for i in range(M)]
        rq = [self.call(self.routed_quant, site("routed_input_quant"), first(i, post)) for i in range(M)]
        experts = [wf("w13_ws"), wf("w2_ws")]
        w13, w2 = self.grid(wf("w13")[1], 2 * SI, H), self.grid(wf("w2")[1], H, SI)
        mo = [self.call(self.moe, (site if i < n else ps)("routed"), [_N(g[i], 0, E)], [wf("gate_bias")], [_N(rq[i], 0, H)],
                        [_N(rq[i], H, H // 128)], [w13], [experts[0]], [w2], [experts[1]]) for i in range(M)]
        return [self.call(self.res_add, site("residual"), [_N(sd[i], 0, H)], [_N(mo[i], 0, H)]) for i in range(M)]

    def draft_site(self, table: Mapping[str, str], default: str) -> Callable[[str], str]:
        L = self.s.NL

        def site(op: str) -> str:
            key = op.split("[")[0]
            return (table.get(key, default)).format(L=L) + op
        return site

    def first_draft(self, fin: list[int]) -> dict[str, Any]:
        """The draft layer's first pass over the target's rows at its launch, with its own indexer, and the one token a
        request it drafts from the row its sample kept last."""
        s, q, Q, R, H = self.s, self.q, self.Q, self.R, self.s.H
        self.e.section()
        rows = [(r, j) for r in range(q) for j in range(Q)]
        emb = [self.call(self.shard, "t=N/embed_tokens", [H_], [self.w("embed")]) for _ in range(R)]
        ar = [self.call(self.all_reduce, "t=N/all_reduce", [self.ring(emb[i], H, Q == 1)]) for i in range(R)]
        c = [self.call(self.pos(f"{self.ps(r)}+{j}"), "t=N/eh_norm/pos") for r, j in rows]
        eh = [self.call(self.eh_norm, f"t=N/layers.{s.NL}/eh_norm", [_N(c[i], 0, 1)], [_N(ar[i], 0, H)], [_N(fin[i], 0, H)],
                        [self.w("draft.enorm")], [self.w("draft.hnorm")]) for i in range(R)]
        return self.draft_layer(eh, rows, None, FIRST_DRAFT, _t, R, 1)

    def draft_layer(self, eh: list[int], rows: list[tuple[int, int]], prev: dict[str, Any] | None, table: Mapping[str, str],
                    default: str, M: int, p: int) -> dict[str, Any]:
        """Draft pass ``p``'s decoder layer and head after its eh-norms ``eh``, at its launch M: the first pass (``prev``
        None) selects each row's keys, a later one reads the first pass's selection and rows (``prev``)."""
        s, H, n, q, Q = self.s, self.s.H, len(eh), self.q, self.Q
        site = self.draft_site(table, default)

        def wf(name: str) -> tuple:
            return self.w(f"draft.layer.{name}")

        def iwf(name: str) -> tuple:
            return self.w(f"draft.indexer.{name}")
        ep = [self.call(self.cublas(M, 2 * H, H), site("eh_proj"), [_N(eh[i], 0, 2 * H)] if i < n else [H_], [self.w("draft.eh_proj")])
              for i in range(M)]
        x = [self.call(self.rms(M), site("input_layernorm"), [_N(ep[i], 0, H)], [wf("ln1")]) for i in range(M)]
        if prev is None:
            got = self.attention(x, rows, site, wf, iwf, None, lambda r, j: f"{self.ps(r)}+{j}")
            o = got["o"]
        else:
            o = self.later_attention(x, M, site, wf, prev, p)
            got = {"o": o}
        post = [self.call(self.arn(M), site("fused_allreduce_rms_norm"), [self.ring(o[i], H, prev is not None)], [_N(ep[i], 0, H)],
                          [wf("ln2")]) for i in range(n)]
        pad_site = self.draft_site({}, "") if prev is not None else None
        out = self.moe_ffn(post, n, M, site, wf, pad_site)
        fin = [self.call(self.arn(M), site("fused_allreduce_rms_norm"), [self.ring(out[i], H, prev is not None)], [_N(post[i], H, H)],
                         [self.w("draft.shared_head_norm")]) for i in range(n)]
        if prev is None:
            lm = [self.call(self.cublas(q, H, s.VS), "lm_head", [_N(fin[r * Q], 0, H, less=f"{self.pk(r)}-1")], [self.w("lm_head")])
                  for r in range(q)]
            ag = [self.call(self.gather, "t=N/all_gather", [self.ring(lm[r], s.VS, True)]) for r in range(q)]
            sel = [self.call(self.select, "argmax", [_N(ag[r], 0, s.V)]) for r in range(q)]
            return {"fin": fin, "sel": sel, "settings": got["sel"], "lat": got["lat"], "first": True}
        lm = [self.call(self.cublas(q, H, s.VS), site("lm_head"), [_N(fin[r], 0, H)], [self.w("lm_head")]) for r in range(q)]
        ag = [self.call(self.gather, site("all_gather"), [self.ring(lm[r], s.VS, True)]) for r in range(q)]
        sel = [self.call(self.select, site("argmax"), [_N(ag[r], 0, s.V)]) for r in range(q)]
        return {"fin": fin, "sel": sel, "settings": prev["settings"], "lat": prev["lat"], "first": False}

    def later_draft(self, p: int, prev: dict[str, Any]) -> dict[str, Any]:
        """Draft pass p (2 to k) over one row a request at the capture size covering them, continuing from the row its
        sample kept last and reading the selection the first pass made for that row."""
        s, q, Q, H = self.s, self.q, self.Q, self.s.H
        self.e.section()
        M = s.launch(q)
        emb = [self.call(self.shard, "t=N/embed_tokens", [_N(prev["sel"][r], 0, 1)], [self.w("embed")]) for r in range(q)]
        ar = [self.call(self.all_reduce, "t=N/all_reduce", [self.ring(emb[r], H, True)]) for r in range(q)]
        c = [self.call(self.pos(f"{self.ps(r)}+{self.pk(r)}+{p - 2}"), "t=N/eh_norm/pos") for r in range(q)]
        hidden = [_N(prev["fin"][r * Q], 0, H, less=f"{self.pk(r)}-1") if prev["first"] else _N(prev["fin"][r], 0, H) for r in range(q)]
        eh = [self.call(self.eh_norm, f"t=N/layers.{s.NL}/eh_norm", [_N(c[r], 0, 1)], [_N(ar[r], 0, H)], [hidden[r]],
                        [self.w("draft.enorm")], [self.w("draft.hnorm")]) for r in range(q)]
        return self.draft_layer(eh, [(r, 0) for r in range(q)], prev, LATER_DRAFT, "", M, p)

    def later_attention(self, x: list[int], M: int, site: Callable[[str], str], wf: Callable[[str], Any], prev: dict[str, Any],
                        p: int) -> list[int]:
        """A later draft pass's attention over its one row a request at its launch M, each row reading the first pass's
        selection and latent rows for the row its request continues from."""
        s, q, Q = self.s, self.q, self.Q
        H, QL, KVL, RD, NOPE, NH = s.H, s.QL, s.KVL, s.R, s.NOPE, s.NH
        W = KVL + RD
        q8 = [self.call(self.quant[H], site("fp8_quant"), [_N(x[i], 0, H)]) for i in range(M)]
        qkv = [self.call(self.mm(H, QL + W), site("fused_qkv_a_proj"), [_N(q8[i], 0, H)], [_N(q8[i], H, H // 128)], [wf("qkv_a_w")],
                         [wf("qkv_a_ws")]) for i in range(M)]
        qa = [self.call(self.dsa_rms, site("q_a_layernorm"), [_N(qkv[r], 0, QL)], [wf("q_a_ln")]) for r in range(q)]
        pos = [f"{self.ps(r)}+{self.pk(r)}+{p - 2}" for r in range(q)]
        for r in range(q):
            self.call(self.latent, site("kv_a_layernorm"), [_N(qkv[r], QL, W)], [wf("kv_a_ln")], [self.rope(pos[r])], [wf("k_scale")])
        qq = [self.call(self.quant[QL], site("fp8_quant"), [_N(qa[i], 0, QL)] if i < q else [H_]) for i in range(M)]
        qb = [self.call(self.mm(QL, NH * (NOPE + RD)), site("q_b_proj"), [_N(qq[i], 0, QL)], [_N(qq[i], QL, QL // 128)], [wf("q_b_w")],
                        [wf("q_b_ws")]) for i in range(M)]
        uk = [self.call(self.uk, site("W_UK_T"), [_N(qb[i], 0, NH * NOPE, (NOPE, NOPE + RD, 1))], self.heads_of(wf, "w_uk_t", NOPE, KVL))
              for i in range(M)]
        mq = [self.call(self.mqa_q, site("mqa_q"), [_N(uk[r], 0, NH * KVL)], [_N(qb[r], NOPE, NH * RD, (RD, NOPE + RD, 1))],
                        [self.rope(pos[r])]) for r in range(q)]
        pad = self.call(self.pad8, "t=N/sparse_mla_rows[t=N]/pad")
        sp = []
        for r in range(q):
            T, N, k = f"{self.ps(r)}+{self.pk(r)}", self.pNk(r), self.pk(r)
            rp = self.call(self.rows_pad(T, N), "t=N/sparse_mla_rows[t=N]", [_N(prev["settings"][r * Q], 0, self.pSk(r), less=f"3*({k}-1)")],
                           [H_, ("rows", _N(prev["lat"][r * Q], 0, 0), k, W, W)], [_N(pad, 0, f"({N}-({T}))*{W}", (1, 0, 0))])
            sp.append(self.call(self.sparse[q], f"t=N/sparse_mla[t=N,ctas={self.ns[q]}]", [_N(mq[r], 0, NH * KVL, (KVL, W, 1))],
                                [_N(mq[r], KVL, NH * RD, (RD, W, 1))], [_N(rp, 0, TOPK * W)]))
        return self.out_proj(sp, q, M, site, wf)
