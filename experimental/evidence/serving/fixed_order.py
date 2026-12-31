"""Kernels for vLLM's CPU backend that do their arithmetic in one stated order.

`install` replaces the kernels vLLM calls into C++ for: linear layers, the rotary embedding, attention and its cache
write. The first two become PyTorch code already in vLLM or PyTorch. `attend` is ours. The norm is vLLM's, called on the
sum of its two inputs. `InOrder` then runs the few
operations whose order PyTorch leaves open as float32 loops. `llama.py` traces these same functions, and
`from_torch.py` translates the trace separately, so vLLM's numbers check the program's.
"""
import ctypes
import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

F = np.float32
libm = ctypes.CDLL("libm.so.6")
libm.expf.restype, libm.expf.argtypes = ctypes.c_float, [ctypes.c_float]


def exp(x):
    return F(libm.expf(float(x)))


def dot(xs, ys):
    acc = F(0)
    for x, y in zip(xs, ys):
        acc = F(acc + F(x * y))
    return acc


def softmax(xs):
    top = max(xs)
    es = [exp(F(x - top)) for x in xs]
    total = F(0)
    for e in es:
        total = F(total + e)
    return [F(e / total) for e in es]


def sigmoid(x):
    return F(F(1) / F(F(1) + exp(-x)))


def matmul(a, b):
    out = [[[dot(r, c) for c in y.T] for r in x] for x, y in zip(a, b)]
    return np.array(out, F).reshape(len(a), a.shape[1], b.shape[2])


def along(f):
    """Apply f to each row of the last axis."""
    return lambda x: np.array([f(r) for r in x.reshape(-1, x.shape[-1])], F)


# These move data, or round each entry once.
EXACT = {"add.Tensor", "sub.Tensor", "mul.Tensor", "pow.Tensor_Scalar", "embedding.default", "index_select.default",
         "_to_copy.default", "copy_.default", "empty.memory_format", "arange.start_step", "cat.default", "split.Tensor", "split_with_sizes.default",
         "slice.Tensor", "select.int", "view.default", "_unsafe_view.default", "alias.default", "detach.default", "t.default",
         "transpose.int", "permute.default", "unsqueeze.default", "_assert_tensor_metadata.default",
         # vLLM's two attention operations call `update` and `forward` below. The second is in order itself.
         "vllm.unified_kv_cache_update.default", "vllm.unified_attention_with_output.default"}


class InOrder(TorchDispatchMode):
    """An operation is computed here, or is listed as exact, or is made of operations that are. Any other is refused."""
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func).removeprefix("aten.")
        n = [a.detach().numpy() if isinstance(a, torch.Tensor) else a for a in args]
        match name:
            case "mm.default":
                out = matmul(n[0][None], n[1][None])[0]
            case "bmm.default":
                out = matmul(*n)
            case "_softmax.default":
                assert n[1] in (-1, n[0].ndim - 1)
                out = along(softmax)(n[0]).reshape(n[0].shape)
            case "mean.dim":
                assert list(n[1]) == [-1] and n[2]
                out = along(lambda r: F(dot(r, np.ones_like(r)) / F(len(r))))(n[0]).reshape(*n[0].shape[:-1], 1)
            case "rsqrt.default":
                out = F(1) / np.sqrt(n[0])
            case "silu.default":
                out = np.array([F(x * sigmoid(x)) for x in n[0].ravel()], F).reshape(n[0].shape)
            case "sigmoid.default":
                out = np.array([sigmoid(x) for x in n[0].ravel()], F).reshape(n[0].shape)
            case _ if name in EXACT:
                return func(*args, **(kwargs or {}))
            case _:
                if func._can_decompose():
                    with self:
                        return func.decompose(*args, **(kwargs or {}))
                raise NotImplementedError(f"no stated order for {name}")
        return torch.from_numpy(out)


def attend(q, keys, values, scale):
    """One token's attention. `q` is heads × width. The cache is key heads × entries × width, newest entry first."""
    heads, width = q.shape
    q = q.view(keys.shape[0], -1, width)
    share = torch.softmax(torch.bmm(q, keys.transpose(1, 2)) * scale, -1)
    return torch.bmm(share, values).reshape(heads, width)


def install():
    """Call before vLLM builds its model."""
    from vllm import ir
    from vllm.model_executor.layers import layernorm, utils
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
    from vllm.v1.attention.backends import cpu_attn

    def linear(layer, remove_weight):
        layer.cpu_linear = torch.nn.functional.linear

    def norm(self, x, residual=None):
        # vLLM's own reads `weight.data`, which a trace cannot follow.
        assert self.has_weight and self.variance_size_override is None
        total = x if residual is None else x + residual
        out = ir.ops.rms_norm(total, self.weight, self.variance_epsilon)
        return out if residual is None else (out, total)

    def halves(cache):
        # As in vLLM's own forward: each block holds its keys, then its values.
        blocks, heads, size, _ = cache.shape
        return cache.view(blocks, heads, size * 2, -1).chunk(2, dim=2)

    def update(self, layer, key, value, kv_cache, slot_mapping):
        for t, slot in enumerate(slot_mapping[:len(key)].tolist()):
            for half, new in zip(halves(kv_cache), (key, value)):
                half[slot // half.shape[2], :, slot % half.shape[2]] = new[t]

    def forward(self, layer, query, key, value, kv_cache, meta, output, *_, **__):
        if meta is None:  # vLLM warming up
            return output
        assert meta.causal and self.sliding_window == -1 and self.alibi_slopes is None and not self.logits_soft_cap
        keys, values = halves(kv_cache)
        size, starts = keys.shape[2], meta.query_start_loc.tolist()
        for r, length in enumerate(meta.seq_lens.tolist()):
            for t in range(starts[r], starts[r + 1]):
                newest = length - (starts[r + 1] - t)
                at = torch.arange(newest, -1, -1)
                block = meta.block_table[r][at // size].long()
                k, v = (h[block, :, at % size].transpose(0, 1) for h in (keys, values))
                with InOrder():
                    output[t] = attend(query[t], k, v, self.scale)
        return output

    utils.dispatch_cpu_unquantized_gemm = linear
    layernorm.RMSNorm.forward_native = norm
    RotaryEmbedding.forward_cpu = RotaryEmbedding.forward_native
    cpu_attn.CPUAttentionBackendImpl.do_kv_cache_update = update
    cpu_attn.CPUAttentionBackendImpl.forward = forward
    # The C++ kernels limit head widths, and plan their threads for each pass. These do neither.
    cpu_attn.CPUAttentionBackend.get_supported_head_sizes = classmethod(lambda cls: [])
    cpu_attn.ops.cpu_attn_get_scheduler_metadata = lambda **_: None


def watch(model):
    """Run a loaded model's passes in order. Returns what each layer made, as float32 bits: one list per pass, of
    layers, of tokens. For a token: its hidden state, key and value. vLLM adds a layer's two results at the start of
    the next, so they are added here."""
    passes, bits = [], lambda t: t.flatten(1).numpy().view(np.uint32).tolist()

    def after(layer, _, out):
        passes[-1].append([list(made) for made in zip(bits(out[0] + out[1]), *layer.cached)])

    def keep(layer):
        impl = layer.self_attn.attn.impl
        update = impl.do_kv_cache_update

        def run(owner, key, value, *rest):
            layer.cached = bits(key), bits(value)
            return update(owner, key, value, *rest)
        impl.do_kv_cache_update = run
    for layer in model.model.layers:
        layer.register_forward_hook(after)
        keep(layer)

    def wrap(f, new):
        def run(*args, **kwargs):
            if new:
                passes.append([])
            with InOrder():
                return f(*args, **kwargs)
        return run
    model.forward, model.compute_logits = wrap(model.forward, True), wrap(model.compute_logits, False)
    return passes
