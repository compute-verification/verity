"""The circuits whose structure `calibration/circuit_properties` measures, made from `library/circuits`: one matrix product, and
one served transformer layer at one position for each configuration.

A layer is `LayerPre_v1`, attention and `LayerPost_v1`, wired as `op_circuits.registry.b1` wires any layer but the first.
"""
import library  # noqa: F401  (sets the path)

from verity.circuits.boolean import bit_type
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.refs import Coll, concat
from verity.circuits.types import Array, Tuple


def circuits():
    from op_circuits.registry import b1
    from verity.circuits.ops.boolean import gemm

    def shaped(width, heads, kv_heads, head, inner, **more):
        return b1.B1_CONFIG | dict(H=width, NH=heads, KVH=kv_heads, D=head, I=inner, QKV=(heads + 2 * kv_heads) * head,
                                   GU=2 * inner) | more
    configs = {"smollm2-135m": b1.B0_CONFIG, "smollm2-360m": b1.SMOL360_CONFIG, "qwen25-1b5": b1.B1_CONFIG,
               "qwen25-7b": shaped(3584, 28, 4, 128, 18944),
               "llama3-405b": shaped(16384, 128, 8, 128, 53248, EPS=1e-5, BIAS=False)}
    return {"gemm": bind(gemm.Gemm, K=32, N=4, **gemm.GEMM_AMPERE), **{name: layer_fn(C) for name, C in configs.items()}}


def on_bits(word: CompositeDefinition, version: int, **bindings):
    """σ(``word``) at ``bindings`` (`boolean.lift_body`: each Call the Boolean version of its Definition), with the QKV bias
    add, `BiasAdd_v1`, which has no registered Boolean version, as σ(`BiasAdd_v1`) (its `Bf16Add`s on bits)."""
    from verity.circuits.ops.boolean import versions as BB
    from op_circuits.registry import b1
    bias = BB.sigma_lift(b1.BiasAdd, 2, register=False)

    def override(fn):
        return bind(bias, **fn.bindings) if getattr(fn, "base_id", None) == "BiasAdd_v1" else None

    w = bind(word, **bindings)
    body = BB.lift_body(w, override)
    params, ret = w.signature()
    sig = (tuple((n, bit_type(t)) for n, t in params), bit_type(ret))
    return bind(CompositeDefinition(word.name, version, tuple(word.statics), lambda S: sig, body, register=False), **bindings)


def layer_fn(C: dict, T: int = 1):
    """One b1 layer (not layer 0) at T positions on bits, as an unregistered root Definition."""
    from verity.circuits.ops.boolean import versions as BB
    from op_circuits.registry import b1
    BB.load()
    H, NH, KVH, D = C["H"], C["NH"], C["KVH"], C["D"]
    pre = on_bits(b1.LayerPre, 3, C=C, L0=False)
    post = on_bits(b1.LayerPost, 3, C=C)
    BN = b1.fa2_kblock_n(D)
    attn = [BB.boolean_version(bind(b1.AttentionV3, T=t + 1, NH=NH, KVH=KVH, D=D, BN=BN)) for t in range(T)]
    row = Array(T, Array(H, b1.BF16))
    params = (("h", bit_type(row)), ("res", bit_type(row)), ("w", bit_type(b1.layer_weights_type(C))),
              ("cs", bit_type(Array(T, Array(D, b1.BF16)))))
    ret = Tuple(bit_type(row), bit_type(row))
    kv = bit_type(b1.kv_type(C, T))

    def body(B, S, h, res, w, cs):
        ps = [B.call(pre, h[i], res[i], w, cs[i], name=f"t={i}/pre") for i in range(T)]
        kc = Coll(kv, concat([p[2].refs for p in ps]))
        vc = Coll(kv, concat([p[3].refs for p in ps]))
        outs = []
        for i in range(T):
            a = B.call(attn[i], ps[i][1], kc[0:i + 1], vc[0:i + 1], name=f"t={i}/attn")
            outs.append(B.call(post, a, ps[i][0], w, name=f"t={i}/post"))
        hs = Coll(bit_type(row), concat([o[0].refs for o in outs]))
        rs = Coll(bit_type(row), concat([o[1].refs for o in outs]))
        return Coll(ret, concat([hs.refs, rs.refs]))

    return bind(CompositeDefinition("CircuitPropertiesLayer", 1, ("C", "T"), lambda S: (params, ret), body, register=False),
                C=C, T=T)
