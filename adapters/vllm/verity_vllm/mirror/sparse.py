"""Sparse attention on the CPU, which vLLM serves only on GPUs.

An indexer scores every cached entry for a token, and the attention reads the `index_topk` best. vLLM's own layers make
the queries, keys and head weights. Here are the kernels they call: rounding to 8-bit floats, the scores, the choice and
the attention over it. As on Intel's GPUs, every token takes the one sparse route: vLLM's others read a short prompt
whole, by a route that rounds differently.

    round_fp8(x, floor)   each block of 128 numbers as 8-bit floats times one power of two, held as the float32s they equal
    outside(scores, k)    0 for the k best entries of a cache, and minus infinity for the others
"""
import types
import numpy as np
import torch
from verity_program.frontend import fill, gate, named, rotate, scan
from . import fixed_order, from_torch
from .from_torch import Tensor, absolute, const, located

F = np.float32
BLOCK, LARGEST = 128, 448.0
SCALES, STEPS = (2.0 ** -42, 64), (2.0 ** -9, 14)  # the least of each, and how often it may double


def rounded(x, floor):
    """The scale is the least power of two that brings the block within 448. The step doubles with a number's size: an
    8-bit float has four significant bits, and none is finer than 2^-9. Ties go to even, by adding a large number."""
    raw, scale = F(max(np.abs(x).max(), F(floor)) / F(LARGEST)), F(SCALES[0])
    for _ in range(SCALES[1]):
        scale = scale + scale if scale < raw else scale
    y, step = x / scale, np.full(x.shape, STEPS[0], F)
    for _ in range(STEPS[1]):
        step = np.where(np.abs(y) < F(16) * step, step, step + step)
    large = F(3 * 2 ** 22) * step
    return ((y + large) - large) * scale


@torch.library.custom_op("verity::round_fp8", mutates_args=())
def round_fp8(x: torch.Tensor, floor: float) -> torch.Tensor:
    a = x.detach().float().numpy()
    rows = a.reshape(-1, a.shape[-1])
    return torch.from_numpy(np.concatenate([np.array([rounded(r, floor) for r in rows[:, i:i + BLOCK]], F)
                                            for i in range(0, a.shape[-1], BLOCK)], 1).reshape(a.shape))


@round_fp8.register_fake
def _(x, floor):
    return torch.empty_like(x, dtype=torch.float32)


@torch.library.custom_op("verity::outside", mutates_args=())
def outside(scores: torch.Tensor, k: int) -> torch.Tensor:
    """The last axis is the cache, the newest entry first. Of equal ones, the newest."""
    out = torch.full_like(scores, -torch.inf)
    best = np.argsort(-scores.detach().numpy(), -1, kind="stable")[..., :k]
    return out.scatter(-1, torch.from_numpy(best), 0.0)


@outside.register_fake
def _(scores, k):
    return torch.empty_like(scores)


def rounded_in_program(t, node, x, floor):
    def body(zero, x, floor, largest, least, start, sixteen, magic):
        top = scan(lambda s, x: ((gate("fmax", s[0], absolute(x, s[1])), s[1]), ()), (floor[0], zero), x)[0][0]
        grow = lambda s, _: ((gate("select", gate("flt", s[0], s[1]), gate("fadd", s[0], s[0]), s[0]), s[1]), ())
        scale = scan(grow, (least[0], gate("fdiv", top, largest[0])), fill(from_torch.array(SCALES[1]), zero))[0][0]

        def each(s, x):
            scale, start, sixteen, magic, zero = s
            y = gate("fdiv", x, scale)

            def wider(s, _):
                step, size, sixteen = s
                return (gate("select", gate("flt", size, gate("fmul", sixteen, step)), step, gate("fadd", step, step)), size, sixteen), ()
            step = scan(wider, (start, absolute(y, zero), sixteen), fill(from_torch.array(STEPS[1]), zero))[0][0]
            large = gate("fmul", magic, step)
            return s, gate("fmul", gate("fsub", gate("fadd", y, large), large), scale)
        return scan(each, (scale, start[0], sixteen[0], magic[0], zero), x)[1]
    given = [t.constant(v).at for v in (floor, LARGEST, SCALES[0], STEPS[0], 16.0, float(3 * 2 ** 22))]
    n = x.at.shape[-1]
    parts = [t.along("round_fp8", body, Tensor(x.at.along(x.at.ndim - 1, i, min(i + BLOCK, n))), -1, *given) for i in range(0, n, BLOCK)]
    return t.like(node, from_torch.places.concat(parts, x.at.ndim - 1))


def outside_in_program(t, node, scores, k):
    """An entry is among the k best if fewer than k in use come before it: larger, or as large and newer."""
    assert scores.cache == scores.at.ndim - 1

    def body(zero, n, x):
        one, k_, inf = gate("const", param=1), gate("const", param=k), const(-float("inf"))

        def each(s, x):
            here, xs, n, k, inf, zero, one = s

            def before(s, y):
                many, there, x, here, n, zero, one = s
                newer = gate("and", gate("lt", there, here), gate("eq", gate("flt", y, x), zero))
                first = gate("and", gate("lt", there, n), gate("select", newer, newer, gate("flt", x, y)))
                return (gate("add", many, first), gate("add", there, one), x, here, n, zero, one), ()
            many = scan(before, (zero, zero, x, here, n, zero, one), xs)[0][0]
            return (gate("add", here, one), *s[1:]), gate("select", gate("lt", many, k), zero, inf)
        return scan(each, (zero, x, n, k_, inf, zero, one), x)[1]
    rows = [located(named("outside")(body)(t.zero, t.counts[scores.room], t.one(x))) for x in scores.at.reshape(-1, scores.room)]
    return t.like(node, from_torch.places.concat(rows))


from_torch.SUPPLIED["verity.round_fp8.default"] = rounded_in_program
from_torch.SUPPLIED["verity.outside.default"] = outside_in_program


def score(q, weights, keys):
    """One token's score for each entry: over the heads, each one's weight times what is positive of query times key.
    `q` is heads × width, and `keys` is 1 × entries × width."""
    agree = torch.relu(torch.bmm(q[None], keys.transpose(1, 2)))
    return torch.bmm(weights[None, None], agree)[0]


CHOICE = {}  # in a trace: by the buffer in which vLLM's layers share a choice, that choice


def is_indexer(m):
    """An indexer's own cache, which holds one key for each token."""
    from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache
    return isinstance(m, DeepseekV32IndexerCache)


def traced(m, with_old):
    """An indexer for one token, given its older keys."""
    def forward(q, k, weights, top_k, buffer):
        keys, = with_old(k)
        CHOICE[id(buffer)] = outside(score(q[0], weights[0], keys), top_k)
    return forward


class Metadata:
    """What every kernel here reads. Each token is a `decode` to vLLM, which is its name for the sparse route."""
    def __init__(self, common, block_size):
        self.num_actual_tokens = self.num_decode_tokens = common.num_actual_tokens
        self.num_decodes, self.num_prefills = common.num_reqs, 0
        self.slot_mapping, self.block_size = common.slot_mapping, block_size
        starts, self.tokens = common.query_start_loc.tolist(), []
        for r, length in enumerate(common.seq_lens.tolist()):
            for t in range(starts[r], starts[r + 1]):
                at = torch.arange(length - (starts[r + 1] - t), -1, -1)  # the newest first
                self.tokens.append((common.block_table_tensor[r][at // block_size].long(), at % block_size))


def install():
    """Call with `fixed_order.install`."""
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer
    from vllm.model_executor.models import deepseek_v2
    from vllm.platforms.cpu import CpuPlatform
    from vllm.v1.attention.backend import AttentionMetadataBuilder
    from vllm.v1.attention.backends.mla.cpu_mla import CPUMLABackend, CPUMLAImpl
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    class Builder(AttentionMetadataBuilder):
        def __init__(self, spec, layer_names, vllm_config, device):
            super().__init__(spec, layer_names, vllm_config, device)

        def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
            return Metadata(common_attn_metadata, self.kv_cache_spec.block_size)

    class Attend(CPUMLAImpl):
        is_sparse, supports_dense_mha_prefill = True, False

        def __init__(self, *args, topk_indices_buffer=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.topk_indices_buffer = topk_indices_buffer

        def forward_mqa(self, q, kv_cache, meta, layer):
            q = torch.cat(q, -1) if isinstance(q, tuple) else q
            out = torch.empty(len(q), q.shape[1], self.kv_lora_rank, dtype=q.dtype)
            for t, (block, at) in enumerate(meta.tokens):
                entries, chosen = kv_cache[block, at][None], self.topk_indices_buffer[t].numpy()
                mask = np.full((1, len(at)), -np.inf, F)
                mask[0, len(at) - 1 - chosen[chosen >= 0]] = 0
                mask = torch.from_numpy(mask)
                with fixed_order.ordered():
                    out[t] = fixed_order.attend(q[t], entries, entries[..., :self.kv_lora_rank], self.scale, mask=mask)
            return out, None

    class Backend(CPUMLABackend):
        get_name = staticmethod(lambda: "CPU_MLA")
        get_impl_cls = staticmethod(lambda: Attend)
        get_builder_cls = staticmethod(lambda: Builder)
        is_sparse = classmethod(lambda cls: True)
    globals()["Backend"] = Backend
    vllms = CpuPlatform.get_attn_backend_cls.__func__

    def backend(cls, selected_backend, attn_selector_config, **kwargs):
        if attn_selector_config.use_sparse and attn_selector_config.use_mla:
            return f"{__name__}.Backend"
        return vllms(cls, selected_backend, attn_selector_config, **kwargs)
    CpuPlatform.get_attn_backend_cls = classmethod(backend)

    def spec(self, vllm_config):
        """A key is kept as the numbers its 8-bit floats stand for."""
        return MLAAttentionSpec(block_size=self.cache_config.block_size, num_kv_heads=1, head_size=self.width, dtype=torch.float32)

    def look(self, q, k, weights, top_k, buffer):
        meta = get_forward_context().attn_metadata
        if not isinstance(meta, dict):  # vLLM warming up
            return
        meta = meta[self.prefix]
        for t, slot in enumerate(meta.slot_mapping[:len(meta.tokens)].tolist()):
            self.kv_cache[slot // meta.block_size, slot % meta.block_size] = k[t]
        chosen = buffer.numpy()  # positions in the request, and -1 for no entry
        chosen[:len(meta.tokens)] = -1
        for t, (block, at) in enumerate(meta.tokens):
            with fixed_order.ordered():
                mask = outside(score(q[t], weights[t], self.kv_cache[block, at][None]), top_k)[0]
            places = len(at) - 1 - np.flatnonzero(mask.numpy() == 0)
            chosen[t, :len(places)] = places
    cache = deepseek_v2.DeepseekV32IndexerCache
    cache.get_kv_cache_spec, cache.forward = spec, look
    cache.get_attn_backend = lambda self: Backend

    made = SparseAttnIndexer.__init__

    def init(self, k_cache, *args, **kwargs):
        made(self, k_cache, *args, **kwargs)
        assert not self.skip_k_cache_insert and self.compress_ratio == 1, "an indexer over pooled keys"
        k_cache.width = self.head_dim

    def choose(self, hidden_states, q, k, weights):
        self.k_cache.forward(q, round_fp8(k, 1e-4), weights.float(), self.topk_tokens, self.topk_indices_buffer)
        return self.topk_indices_buffer
    SparseAttnIndexer.__init__, SparseAttnIndexer.forward = init, choose
    # The queries' scales go into the numbers, as the keys' do, and not into the heads' weights.
    deepseek_v2.per_token_group_quant_fp8 = lambda x, *_, **__: (round_fp8(x, 1e-10), torch.ones(len(x), 1))
