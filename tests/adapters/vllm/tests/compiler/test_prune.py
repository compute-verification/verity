"""verity_torch.prune: a body's dead units (the nodes no output reads) and the body without them, each reference renumbered
in its own form; on one rank, the request wrapper's dead units are the last layer's rows before the prefill's last, its
RMSNormTriton and TokenSelect Calls are at their versions without dead gates (on bits, at the v1s their lift reads), and those rows'
fused qkv is narrowed to their keys and values (`dead_free`)."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import Body, BodyNode, bind
from verity.circuits.evaluation.reference import evaluate
from verity.circuits.liveness import dead_gates
from verity.circuits.ops import gemm as G
from verity.circuits.ops.prims import BF16
from verity.circuits.program import Program
from verity.circuits.refs import Affine, Coll, Concat, Explicit, PartLog, Strided
from verity.circuits.types import Array
from verity_torch import prune as PR
from verity_torch.prune import (
    _read,
    _renumbered,
    kept_records,
    narrowed,
    swapped,
)

from op_circuits.registry import b1, gemm_bias
from op_circuits.registry import topp_words as TW
from verity_vllm.compiler.phi import Phi

TINY: dict = {"model_type": "llama", "architectures": ["LlamaForCausalLM"], "hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 4,
              "num_key_value_heads": 2, "num_hidden_layers": 2, "vocab_size": 256, "rms_norm_eps": 1e-5, "tie_word_embeddings": True,
              "max_position_embeddings": 64, "hidden_act": "silu"}
PHI = Phi(model={"repo": "org/m", "revision": "r", "hf_config": TINY}, target={"compute_capability": [12, 0], "num_sms": 188},
          execution="bi-eager")


def test_the_dead_free_form_binds_the_top_p_select_to_v3():
    """A request at the registered split count selects with `GumbelTopPTokenSelect_v2{V,S}` (`registry.topp_words`); `swapped`
    binds it to v3 at the same V and S, with v2's arguments and output and none of its dead gates."""
    sd = bind(TW.GumbelTopPTokenSelectV2, V=3, S=2)
    args = tuple(Coll(t, Affine("p", i, 0, t.leaves)) for i, (_, t) in enumerate(sd.body.params))
    body = Body(sd.body.params, sd.body.ret_type, [BodyNode("call", sd, args, sd.body.ret_type)], Affine("n", 0, 0, 1), [0, sd.gates])
    (a,), (b,) = body.nodes, swapped(body).nodes
    assert (a.fn.id, b.fn.id) == ("GumbelTopPTokenSelect_v2{V=3,S=2}", "GumbelTopPTokenSelect_v3{V=3,S=2}")
    assert (b.form, b.args, b.out) == (a.form, a.args, a.out)
    assert dead_gates(Program(b.fn), limit=0, transitive=True).computed == 0 < dead_gates(Program(a.fn), limit=0, transitive=True).computed


def test_the_dead_free_form_passes_a_batch_of_a_primitive_through():
    """A batch node's function can be a primitive (the mask form's top-level batches of a `Const`), which has no `base_id`;
    `swapped` leaves it as it is rather than reading one."""
    from verity.circuits.ops.prims import const
    c = const(16, 0)
    body = Body((), Array(4, c.ret), [BodyNode("batch", c, (), Array(4, c.ret), axes=(), n=4)], Affine("n", 0, 0, 4), [0, 4])
    assert swapped(body) is body


def test_each_reference_is_renumbered_in_its_own_form():
    new = [0, 1, 1, 3, 2]  # nodes 1 and 3 dead: 0, 2, 4 become 0, 1, 2
    memo: dict = {}
    a, p, empty = Affine("n", 2, 5, 3), Affine("p", 2, 0, 3), Affine("n", 3, 0, 0)
    s = Strided("n", 4, 1, 2, 8, 1, 6)
    e = Explicit((("n", 4, 0), ("p", 4, 1), ("n", 2, 3)))
    c = Concat([Affine("n", 0, 0, 2), Concat([s, e])])
    got = {k: _renumbered(r, new, memo, {}) for k, r in {"a": a, "p": p, "empty": empty, "s": s, "e": e, "c": c}.items()}
    assert got["p"] is p and got["empty"] is empty
    assert got["a"].to_json() == Affine("n", 1, 5, 3).to_json()
    assert type(got["s"]) is Strided and got["s"].to_json() == Strided("n", 2, 1, 2, 8, 1, 6).to_json()
    assert got["e"].to_json() == Explicit((("n", 2, 0), ("p", 4, 1), ("n", 1, 3))).to_json()
    assert type(got["c"]) is Concat and type(got["c"].parts[1]) is Concat and got["c"].parts[0] is c.parts[0]
    assert got["c"].parts[1].parts == [got["s"], got["e"]]
    unchanged = Concat([Affine("n", 0, 0, 2), p])
    assert _renumbered(unchanged, new, memo, {}) is unchanged
    read: set[int] = set()
    _read(c, read, {})
    _read(empty, read, {})
    assert read == {0, 2, 4}


def test_an_attentions_key_sequences_renumber_as_cuts_of_one_renumbered_log():
    """The cuts of one `PartLog` (an attention's key rows, each call's one row longer) renumber as cuts of one log of the renumbered
    parts, each part renumbered once and each cut with the parts a plain `Concat`'s renumbering has; a cut none of whose parts
    moves is itself. Liveness reads a log's parts once over all its cuts."""
    log = PartLog()
    for k in (0, 2, 4, 6):
        log.append(Affine("n", k, 0, 2))
    cuts = [log.cut(j) for j in (2, 3, 4)] + [log.cut(3, [Affine("n", 7, 0, 1)])]
    assert all(c.prefix is not None for c in cuts)
    new = [0, 1, 2, 3, 3, 4, 5, 6]  # node 3 dead: 4, 6 and 7 become 3, 5 and 6
    memo: dict = {}
    logs: dict = {}
    got = [_renumbered(c, new, memo, logs) for c in cuts]
    assert got[0] is cuts[0] and got[1].prefix[0] is got[2].prefix[0] is got[3].prefix[0] is not log
    assert got[1].parts[0] is log.parts[0] and got[3].parts[2] is got[2].parts[2]
    for c, g in zip(cuts, got):
        assert [p.to_json() for p in g.parts] == [p.to_json() for p in _renumbered(Concat(list(c.parts)), new, {}, {}).parts]
    read: set = set()
    done: dict = {}
    for g in reversed(got):
        _read(g, read, done)
    assert read == {0, 2, 3, 5, 6}


class _Stepped(list):
    """A log's parts that count the parts a walk steps over, by iteration or by slice."""

    def __init__(self) -> None:
        super().__init__()
        self.stepped = 0

    def __iter__(self):
        for p in list.__iter__(self):
            self.stepped += 1
            yield p

    def __getitem__(self, i):
        got = list.__getitem__(self, i)
        self.stepped += len(got) if isinstance(i, slice) else 1
        return got


def test_liveness_steps_over_each_part_of_a_layers_key_rows_once_reading_the_longest_cut_first():
    """A layer's key rows, one cut a row, each one row longer: liveness reads them last cut first (it walks the body backward), and
    steps over each part of the log once in all, not the log's longest prefix once a cut (O(rows^2) a layer at a long context)."""
    log, n = PartLog(), 512
    log.parts = parts = _Stepped()
    cuts = []
    for k in range(n):
        log.append(Affine("n", k, 0, 1))
        cuts.append(log.cut(k + 1, [Affine("n", n + k, 0, 1)]))
    parts.stepped = 0
    read: set = set()
    done: dict = {}
    for c in reversed(cuts):
        _read(c, read, done)
    assert read == set(range(2 * n)) and parts.stepped == n


DOT = G.GEMM_HOPPER["DOT"]


def _bf16(rng, n: int) -> list[int]:
    return ((rng.standard_normal(n) * 0.2).astype(np.float32).view(np.uint32) >> 16).astype(np.int64).tolist()


def _linears() -> Body:
    """x[16], W[6][16], b[6] -> Gemm_v2 (words 2-3 read), GemmBias_v2 (words 1, 2, 4, 5 read, through a Strided and an Explicit)
    and Gemm_v1 (read whole)."""
    fns = [bind(G.Gemm, K=16, N=6, DOT=DOT), bind(gemm_bias.GemmBiasV2, K=16, N=6, DOT=DOT), bind(b1.Gemm, K=16, N=6)]
    params = tuple(fns[1].body.params)
    nodes = [BodyNode("call", fn, tuple(Coll(t, Affine("p", i, 0, t.leaves)) for i, (_, t) in enumerate(fn.body.params)), fn.body.ret_type)
             for fn in fns]
    ret = Concat([Affine("n", 0, 2, 2), Strided("n", 1, 1, 2, 3, 1, 4), Explicit((("n", 0, 3), ("n", 1, 1))), Affine("n", 2, 0, 6)])
    offsets = [0]
    for n in nodes:
        offsets.append(offsets[-1] + n.gates)
    return Body(params, Array(ret.count, BF16), nodes, ret, offsets)


def test_each_columns_linear_is_one_coordinate_batched_over_its_column_arguments():
    """`narrowed` is exact by construction: each `COLUMNS` Definition is one batch over its output words, its column arguments
    mapped on axis 0 and the rest shared, so word j of `Name{N}(x, W, ...)` is word j - a of `Name{N=b-a}(x, W[a:b], ...)`."""
    fns = [bind(b1.Gemm, K=16, N=3), bind(G.Gemm, K=16, N=3, DOT=DOT), bind(gemm_bias.GemmBias, K=16, N=3),
           bind(gemm_bias.GemmBiasV2, K=16, N=3, DOT=DOT)]
    assert sorted(fn.base_id for fn in fns) == sorted(PR.COLUMNS)
    for fn in fns:
        (n,) = fn.body.nodes
        cols = PR.COLUMNS[fn.base_id]
        assert n.form == "batch" and n.n == 3 and n.axes == tuple(0 if i in cols else None for i in range(len(n.args)))
        assert [a.refs.to_json() for a in n.args] == [Affine("p", i, 0, t.leaves).to_json() for i, (_, t) in enumerate(fn.body.params)]
        assert list(fn.body.ret) == [("n", 0, j) for j in range(3)]


def test_a_linear_read_in_part_is_narrowed_to_the_columns_read():
    """Each Gemm read in part is bound at the words read over its weight's (and bias's) rows, computes those words as the whole
    Gemm does, and every reference to it, in each form, reads the same word; a Gemm read whole is the same node."""
    body = _linears()
    form, cols = narrowed(body)
    assert cols == {0: (2, 4), 1: (1, 6)} and form.nodes[2] is body.nodes[2]
    assert [n.fn.id for n in form.nodes[:2]] == [f"Gemm_v2{{K=16,N=2,DOT={DOT.id}}}", f"GemmBias_v2{{K=16,N=5,DOT={DOT.id}}}"]
    assert type(form.ret.parts[1]) is Strided and type(form.ret.parts[2]) is Explicit and form.ret.parts[3] is body.ret.parts[3]
    assert list(form.ret) == [(s, i, j - cols.get(i, (0,))[0]) for s, i, j in body.ret]
    assert form.offsets[-1] == sum(n.gates for n in form.nodes) < body.offsets[-1] and narrowed(form) == (form, {})
    rng = np.random.default_rng(3)
    vals = [_bf16(rng, t.leaves) for _, t in body.params]
    for k, (a, b) in cols.items():
        old, new = body.nodes[k], form.nodes[k]
        run = lambda n: evaluate(n.fn, *([vals[i][j] for _, i, j in c.refs] for c in n.args))  # noqa: E731
        assert list(run(new)) == list(run(old))[a:b]


def test_a_narrowed_nodes_call_record_keeps_the_columns_it_computes():
    """`kept_records` cuts a narrowed node's output slot and its column arguments' slots (a located run, or spans across fx
    inputs) to the words it computes; the shared argument's slot and an unnarrowed node's record are kept."""
    body = _linears()
    x, w = {"input": 0, "leaves": [0, 16]}, {"input": 1, "leaves": [96, 192]}
    spans = {"input": None, "leaves": None, "spans": [{"input": 2, "leaves": [0, 3]}, {"input": 3, "leaves": [10, 13]}]}
    calls = [{"occ": k, "returns": [{"port": 0, "output": 0, "leaves": [6, 12]}], "args": [x, w] + ([spans] if k == 1 else [])}
             for k in range(3)]
    form, recs, hints = kept_records(body, calls, {1: "h"}, registered=True)
    assert form.nodes[0].fn.bindings["N"] == 2 and hints == {1: "h"} and recs[2] is calls[2]
    assert recs[0]["returns"] == [{"port": 0, "output": 0, "leaves": [8, 10]}] and recs[0]["args"] == [x, {**w, "leaves": [128, 160]}]
    assert recs[1]["returns"][0]["leaves"] == [7, 12] and recs[1]["args"][:2] == [x, {**w, "leaves": [112, 192]}]
    assert recs[1]["args"][2]["spans"] == [{"input": 2, "leaves": [1, 3]}, {"input": 3, "leaves": [10, 13]}]
    assert kept_records(body, calls, {}, registered=False)[1] is calls




def test_a_phi_states_its_execution_and_its_mode():
    doc = PHI.to_json()
    with pytest.raises(ValueError, match="states no execution"):
        Phi.from_json({k: v for k, v in doc.items() if k != "execution"})
    with pytest.raises(ValueError, match="no label of either mode"):
        Phi.from_json({**doc, "execution": "fast"}).target_profile()
