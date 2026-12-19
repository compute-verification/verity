"""The canonical top-k row (`dsa_topk.reference`): rows of at most k keys are vLLM's, a longer row takes the registered
relation's top-k set (`topk_set`: the fast kernels' key, ties to the smaller index) in ascending order; the torch
reference agrees with it; the wrappers run the real op first and the pass only on calls that can hold a row longer than k, in
the right row mode; install wraps once; the plugin is off unless asked; a process's kept counters are in its file after
every call, by one write, and outlive its kill; and, where Triton is importable, its kernels (in Triton's interpreter)
rewrite any fast selection, right, wrong or garbage, into the reference."""
import builtins
import io
import json
import math
import os
import random
import signal
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

# Triton builds its own library's kernels (tl.min, tl.sum) for the interpreter only when this is set at its first import
os.environ["TRITON_INTERPRET"] = "1"
sys.path.insert(0, str((Path(__file__).resolve().parents[3] / "adapters" / "vllm" / "serving_kernels" / "dsa_topk")))
import dsa_topk


def f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


WORDS = [0xFFFFFFFF, 0xFFC00000, 0xFF800001, 0xFF800000, 0xFF7FFFFF, 0xBF800000, 0x80000001, 0x80000000, 0x00000000,
         0x00000001, 0x00800000, 0x3F800000, 0x7F7FFFFF, 0x7F800000, 0x7F800001, 0x7FC00000, 0x7FFFFFFF]


def signed(word: int) -> int:
    return struct.unpack("<i", struct.pack("<I", word))[0]


def test_ordered_is_the_fast_kernels_key():
    # -NaN < -inf < ... < -0 < +0 < ... < +inf < +NaN, the registered relation's key less 2**31
    keys = [dsa_topk.ordered(signed(w)) for w in WORDS]
    assert keys == sorted(set(keys))
    assert all(-(1 << 31) <= k < (1 << 31) for k in keys)
    assert [k + (1 << 31) for k in keys] == [registered().topk_key(w) for w in WORDS]


def registered():
    from op_circuits.registry import dsa_topk as T

    return T


def test_short_rows_are_vllms():
    assert dsa_topk.reference([], 4) == [-1, -1, -1, -1]
    assert dsa_topk.reference([5.0, -1.0, 2.0], 4) == [0, 1, 2, -1]
    assert dsa_topk.reference([5.0, -1.0, 2.0, 0.0], 4) == [0, 1, 2, 3]


def test_long_row_takes_largest_keys_ties_to_smaller_index_ascending():
    assert dsa_topk.reference([3.0, 9.0, 1.0, 7.0, 5.0], 3) == [1, 3, 4]
    assert dsa_topk.reference([1.0, 1.0, 1.0, 1.0, 0.0], 2) == [0, 1]
    assert dsa_topk.reference([1.0, 1.0, 1.0, 1.0, 2.0], 3) == [0, 1, 4]
    assert dsa_topk.reference([-0.0, 0.0, -0.0, 0.0], 2) == [1, 3]
    assert dsa_topk.reference([math.inf, -math.nan, 1.0, math.nan], 2) == [0, 3]
    assert dsa_topk.reference([-math.nan, -math.inf, -1.0, -math.nan], 2) == [1, 2]


@pytest.mark.parametrize("dist", ["randn", "int", "edge"])
def test_reference_is_the_registered_relations_set(dist):
    T = registered()
    k = 6
    data, lo, n = rows_case(2, 60, 24, k, dist)
    for row, a, m in zip(data, lo, n):
        vals = [struct.unpack("<f", struct.pack("<f", v))[0] for v in row[a:a + m]]
        if m <= k:
            continue
        got = dsa_topk.reference(vals, k)
        words = [struct.unpack("<I", struct.pack("<f", v))[0] for v in vals]
        assert set(got) == T.topk_set(words, k) and T.order_ok(words, got, k) == 1


def rows_case(seed: int, rows: int, cols: int, k: int, dist: str):
    rng = random.Random(seed)
    data, lo, n = [], [], []
    for _ in range(rows):
        if dist == "int":
            row = [float(rng.randrange(4)) for _ in range(cols)]
        elif dist == "edge":
            row = [rng.choice([math.nan, -math.nan, 0.0, -0.0, math.inf, -math.inf, rng.gauss(0, 1)]) for _ in range(cols)]
        else:
            row = [rng.gauss(0, 1) for _ in range(cols)]
        a = rng.randrange(cols - 2 * k)
        m = rng.choice([-3, 0, 1, k - 1, k, k + 1, cols - a, cols - a, rng.randrange(k + 1, cols - a + 1),
                        rng.randrange(cols - a + 1)])
        data.append(row)
        lo.append(a)
        n.append(min(m, cols - a))
    return data, lo, n


@pytest.mark.parametrize("dist", ["randn", "int", "edge"])
def test_torch_reference_agrees(dist):
    torch = pytest.importorskip("torch")
    k = 6
    data, lo, n = rows_case(1, 40, 24, k, dist)
    got = dsa_topk.reference_rows(torch.tensor(data, dtype=torch.float32), lo, n, k).tolist()
    want = [dsa_topk.reference([struct.unpack("<f", struct.pack("<f", v))[0] for v in row[a:a + max(m, 0)]], k)
            for row, a, m in zip(data, lo, n)]
    assert got == want


class Recorder(dsa_topk.Canon):
    def __init__(self):
        super().__init__()
        self.runs = []

    def run(self, op, logits, out, k, mode, a, b=None, **kw):
        self.runs.append((op, mode, kw))


def fake_ns(log):
    def op(name):
        def real(*args):
            log.append((name, args))
        return real
    return SimpleNamespace(**{name: op(name) for name in dsa_topk.OPS})


def test_wrappers_dispatch(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(dsa_topk, "_capturing", lambda: False)
    log, canon = [], Recorder()
    ns = fake_ns(log)
    assert dsa_topk.install(ns, canon) is canon
    k = 4
    out = torch.empty(3, k, dtype=torch.int32)
    wide, narrow = torch.zeros(3, 16), torch.zeros(3, 4)
    ks = ke = torch.zeros(3, dtype=torch.int32)

    ns.top_k_per_row_prefill(narrow, ks, ke, out, 3, 4, 1, k)
    ns.top_k_per_row_prefill(wide, ks, ke, out, 0, 16, 1, k)
    assert canon.runs == []
    ns.top_k_per_row_prefill(wide, ks, ke, out, 3, 16, 1, k)
    assert canon.runs[-1] == ("top_k_per_row_prefill", 0, dict(rows=3, ncols=16, ls0=16, ls1=1))
    assert log[-1][0] == "top_k_per_row_prefill" and log[-1][1][0] is wide

    ns.top_k_per_row_decode(wide, 1, torch.zeros(3, 1, dtype=torch.int32), out, 3, 16, 1, k)
    assert canon.runs[-1] == ("top_k_per_row_decode", 1, dict(rows=3, ncols=16, ls0=16, ls1=1, next_n=1))
    ns.top_k_per_row_decode(wide, 3, torch.zeros(1, dtype=torch.int32), out, 3, 16, 1, k)
    assert canon.runs[-1] == ("top_k_per_row_decode", 2, dict(rows=3, ncols=16, ls0=16, ls1=1, next_n=3))

    n = len(canon.runs)
    ns.persistent_topk(wide, ks, out, None, k, 4)  # every row clamped to max_seq_len <= k
    ns.persistent_topk(narrow, ks, out, None, k, 16)
    ns.cooperative_topk(wide, ks, out, None, k, 4)  # the batch's longest row is at most k
    assert len(canon.runs) == n
    ns.persistent_topk(wide, ks, out, None, k, 12)
    assert canon.runs[-1] == ("persistent_topk", 1, dict(rows=3, ncols=12, ls0=16, ls1=1))
    ns.cooperative_topk(wide, ks, out, None, k, 5)
    assert canon.runs[-1] == ("cooperative_topk", 1, dict(rows=3, ncols=16, ls0=16, ls1=1))
    monkeypatch.setattr(dsa_topk, "_capturing", lambda: True)
    ns.cooperative_topk(wide, ks, out, None, k, 4)  # a captured graph replays with other lengths
    assert canon.runs[-1][0] == "cooperative_topk" and len(canon.runs) == n + 3
    assert canon.calls == {"top_k_per_row_prefill": 3, "top_k_per_row_decode": 2, "persistent_topk": 3,
                           "cooperative_topk": 3}


def test_cooperative_topk_with_no_image_runs_persistent_topk(monkeypatch):
    """On a device the pin's wheel built no cooperative_topk for (a B300), the wrapper calls persistent_topk at the
    logits' width, as vLLM does past its gate, and the pass then runs as for the cooperative call."""
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(dsa_topk, "_capturing", lambda: False)
    monkeypatch.setattr(dsa_topk, "cooperative_built", lambda device: False)
    log, canon = [], Recorder()
    ns = fake_ns(log)
    dsa_topk.install(ns, canon)
    k, wide = 4, torch.zeros(3, 16)
    lens, out, ws = torch.zeros(3, dtype=torch.int32), torch.empty(3, k, dtype=torch.int32), object()
    ns.cooperative_topk(wide, lens, out, ws, k, 5)
    assert [name for name, _ in log] == ["persistent_topk"]
    assert log[0][1] == (wide, lens, out, ws, k, 16)
    assert canon.runs == [("cooperative_topk", 1, dict(rows=3, ncols=16, ls0=16, ls1=1))]
    assert canon.calls["cooperative_topk"] == 1 and canon.calls["persistent_topk"] == 0
    assert canon.record(read=False)["rerouted"] == 1


def test_cooperative_built_is_the_pins_capabilities(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(dsa_topk, "_COOPERATIVE", {})
    capability = {0: (9, 0), 1: (10, 3), 2: (10, 0)}
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: capability[d.index])
    assert [dsa_topk.cooperative_built(torch.device("cuda", i)) for i in capability] == [True, False, True]
    assert dsa_topk.cooperative_built(torch.device("cpu"))


def test_install_wraps_once_and_skips_absent_ops():
    log = []
    ns = fake_ns(log)
    del ns.cooperative_topk
    first = dsa_topk.install(ns)
    wrapped = ns.persistent_topk
    assert dsa_topk.install(ns) is first and ns.persistent_topk is wrapped
    assert not hasattr(ns, "cooperative_topk")
    assert ns.persistent_topk.real.__name__ == "real"


#: the pin's schemas (csrc/libtorch_stable/torch_bindings.cpp), for toy CPU ops of the same names
SCHEMAS = {
    "top_k_per_row_prefill": "(Tensor logits, Tensor row_starts, Tensor row_ends, Tensor(a!) indices, int num_rows, "
                             "int stride0, int stride1, int top_k) -> ()",
    "top_k_per_row_decode": "(Tensor logits, int next_n, Tensor seq_lens, Tensor(a!) indices, int num_rows, "
                            "int stride0, int stride1, int top_k) -> ()",
    "persistent_topk": "(Tensor logits, Tensor lengths, Tensor(a!) output, Tensor workspace, int k, "
                       "int max_seq_len) -> ()",
    "cooperative_topk": "(Tensor logits, Tensor lengths, Tensor(a!) output, Tensor workspace, int k, "
                        "int max_seq_len) -> ()",
}
TOY_OUT = {"top_k_per_row_prefill": 3, "top_k_per_row_decode": 3, "persistent_topk": 2, "cooperative_topk": 2}


def toy_ops(torch, ns: str, names):
    """``torch.ops.<ns>`` with toy CPU ops of `SCHEMAS`'s names, each filling its output with 7."""
    lib = torch.library.Library(ns, "DEF")
    for name in names:
        def impl(*args, i=TOY_OUT[name]):
            args[i].fill_(7)
        lib.define(name + SCHEMAS[name])
        lib.impl(name, impl, "CPU")
    return lib, getattr(torch.ops, ns)


def toy_args(torch, name):
    k, logits = 4, torch.zeros(2, 16)
    out, lens, ws = torch.zeros(2, k, dtype=torch.int32), torch.zeros(2, dtype=torch.int32), torch.zeros(1)
    return out, {"top_k_per_row_prefill": (logits, lens, lens, out, 2, 16, 1, k),
                 "top_k_per_row_decode": (logits, 1, lens.reshape(2, 1), out, 2, 16, 1, k),
                 "persistent_topk": (logits, lens, out, ws, k, 16),
                 "cooperative_topk": (logits, lens, out, ws, k, 16)}[name]


def test_wrapped_ops_keep_their_overloads_under_a_dispatch_mode(monkeypatch):
    """A TorchDispatchMode (a capture's recorder) makes torch look the op up as ``torch.ops.<ns>.<name>.default``,
    which a bare wrapper lacks: the control fails that way, and `install`'s wrappers pass."""
    torch = pytest.importorskip("torch")
    from torch.utils._python_dispatch import TorchDispatchMode

    class Seen(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.funcs = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.funcs.append(func)
            return func(*args, **(kwargs or {}))

    monkeypatch.setattr(dsa_topk, "_capturing", lambda: False)
    _bare_lib, bare = toy_ops(torch, "dsa_topk_bare", ["persistent_topk"])
    real = bare.persistent_topk
    bare.persistent_topk = lambda *a: real(*a)
    _, args = toy_args(torch, "persistent_topk")
    with Seen(), pytest.raises(AttributeError, match="default"):
        bare.persistent_topk(*args)

    _lib, ns = toy_ops(torch, "dsa_topk_toy", dsa_topk.OPS)
    canon = Recorder()
    dsa_topk.install(ns, canon)
    for name in dsa_topk.OPS:
        out, args = toy_args(torch, name)
        with Seen() as seen:
            getattr(ns, name)(*args)
        fn = getattr(ns, name)
        assert fn.dsa_topk_canon is canon and seen.funcs == [fn.real.default] and fn.default is fn.real.default
        assert bool((out == 7).all())
    assert [r[0] for r in canon.runs] == list(dsa_topk.OPS)


def test_register_is_off_unless_asked(monkeypatch):
    calls = []
    monkeypatch.setattr(dsa_topk, "install", lambda canon=None, ext=None: calls.append((canon, ext)))
    for v in (None, "", "0"):
        if v is None:
            monkeypatch.delenv(dsa_topk.ENV, raising=False)
        else:
            monkeypatch.setenv(dsa_topk.ENV, v)
        dsa_topk.register()
    assert calls == []
    monkeypatch.setenv(dsa_topk.ENV, "sorted")
    with pytest.raises(ValueError, match="canonical"):
        dsa_topk.register()
    monkeypatch.delenv(dsa_topk.LOG_ENV, raising=False)
    monkeypatch.delenv(dsa_topk.STEPS_ENV, raising=False)
    monkeypatch.delenv(dsa_topk.EXT_ENV, raising=False)
    for mode in ("canonical", "canonical-bisect"):
        monkeypatch.setenv(dsa_topk.ENV, mode)
        dsa_topk.register()
    assert [(c.refine, ext) for c, ext in calls] == [(True, None), (False, None)]
    monkeypatch.setenv(dsa_topk.ENV, dsa_topk.EXT_MODE)
    with pytest.raises(ValueError, match=dsa_topk.EXT_ENV):
        dsa_topk.register()
    monkeypatch.setenv(dsa_topk.EXT_ENV, "/nonexistent")
    dsa_topk.register()
    assert callable(calls[-1][1]) and calls[-1][0].fast


def test_the_canonical_selectors_replace_the_pass_where_built():
    """Under ``ext``, a device it gives ops runs theirs (``persistent_topk`` for ``cooperative_topk``, at the logits'
    width) with no pass after, and counts them; a device it gives none runs the op and the pass."""
    ran = []

    def op(name):
        return lambda *a: ran.append((name, a[-1] if "prefill" not in name else None))
    built = SimpleNamespace(top_k_per_row_prefill=op("ext.prefill"), persistent_topk=op("ext.persistent"))
    canon = dsa_topk.Canon()
    canon.run = lambda op, *a, **kw: ran.append(("pass", op))
    for has in (True, False):
        ran.clear()
        reals = {name: op(name) for name in dsa_topk.OPS}
        w = {n: f(reals[n]) for n, f in dsa_topk.wrappers(canon, reals, ext=lambda d: built if has else None).items()}
        x = logits(4, 9000)
        w["top_k_per_row_prefill"](x, None, None, None, 4, 9000, 1, 2048)
        w["persistent_topk"](x, None, None, None, 2048, 9000)
        w["cooperative_topk"](x, None, None, None, 2048, 5000)
        if has:
            assert ran == [("ext.prefill", None), ("ext.persistent", 9000), ("ext.persistent", 9000)]
        else:
            assert [r[0] for r in ran] == ["top_k_per_row_prefill", "pass", "persistent_topk", "pass",
                                           "cooperative_topk", "pass"]
    assert canon.ext == {op: 1 for op in dsa_topk.EXT_OPS}
    assert canon.record(read=False)["ext"] == canon.ext


def test_extension_gives_no_ops_off_cuda_or_without_a_build(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"name": dsa_topk.EXT_NAME, "builds": {}}))
    assert dsa_topk.extension(str(tmp_path))(SimpleNamespace(type="cpu")) is None
    assert dsa_topk.extension(str(tmp_path / "none"))(SimpleNamespace(type="cpu")) is None


def test_stock_rebuilt_routes_cooperative_topk_alone_to_vllms_own_where_built(monkeypatch, tmp_path):
    """``stock-rebuilt`` replaces no op but ``cooperative_topk``, which runs the stock build's op of that name with the
    call's own arguments where the device has a build and vLLM's elsewhere; it needs ``VERITY_DSA_TOPK_EXT``, refuses a
    manifest of the canonical selectors, and routes once."""
    ran = []

    def op(name):
        return lambda *a: ran.append((name, a))
    ns = SimpleNamespace(**{name: op(name) for name in dsa_topk.OPS})
    before = dict(vars(ns))
    built = SimpleNamespace(cooperative_topk=op("stock.cooperative"))
    has = [True]
    dsa_topk.route_stock(lambda device: built if has[0] else None, ns)
    dsa_topk.route_stock(lambda device: None, ns)
    assert {n: getattr(ns, n) for n in dsa_topk.OPS if n != "cooperative_topk"} == \
        {n: f for n, f in before.items() if n != "cooperative_topk"}
    x = logits(4, 9000)
    for has[0] in (True, False):
        ns.cooperative_topk(x, "lengths", "out", "ws", 2048, 5000)
    assert ran == [("stock.cooperative", (x, "lengths", "out", "ws", 2048, 5000)),
                   ("cooperative_topk", (x, "lengths", "out", "ws", 2048, 5000))]

    routed = []
    monkeypatch.setattr(dsa_topk, "route_stock", lambda ext, ns=None: routed.append(ext))
    monkeypatch.setattr(dsa_topk, "install", lambda **kw: pytest.fail("stock-rebuilt installs no canonical pass"))
    monkeypatch.setenv(dsa_topk.ENV, dsa_topk.STOCK_MODE)
    monkeypatch.delenv(dsa_topk.EXT_ENV, raising=False)
    with pytest.raises(ValueError, match="--stock"):
        dsa_topk.register()
    monkeypatch.setenv(dsa_topk.EXT_ENV, str(tmp_path))
    (tmp_path / "manifest.json").write_text(json.dumps({"name": dsa_topk.EXT_NAME, "builds": {}}))
    with pytest.raises(ValueError, match=f"not {dsa_topk.STOCK_NAME}"):
        dsa_topk.register()
    (tmp_path / "manifest.json").write_text(json.dumps({"name": dsa_topk.STOCK_NAME, "builds": {}}))
    dsa_topk.register()
    assert len(routed) == 1 and routed[0](SimpleNamespace(type="cpu")) is None


def logits(rows: int, cols: int):
    """A call's logits as far as a wrapper reads them: their shape, strides and device."""
    return SimpleNamespace(shape=(rows, cols), stride=lambda i: (cols, 1)[i], device=SimpleNamespace(type="cpu"))


#: what else on the host could write a file, make or rename one, or sync one to the disk
OTHER_IO = ("write", "writev", "pwritev", "open", "replace", "rename", "ftruncate", "fsync", "fdatasync", "sync")


def test_log_keeps_the_record_at_every_call_by_one_write_and_no_sync(monkeypatch, tmp_path):
    """Under `log_to` the file holds the record from then on and after every call, a capture's too, and a call costs
    the host one ``os.pwrite`` of the record: no other write, no file opened or renamed, and nothing synced to the
    disk. The devices' counters are read every `ROWS_EVERY` calls and never in a capture: a read that falls due in
    one is made at the first call after it, and the record says at how many calls its rows were read."""
    capturing, counted = [False], [0, 0, 0]
    monkeypatch.setattr(dsa_topk, "_capturing", lambda: capturing[0])
    monkeypatch.setattr(dsa_topk, "ROWS_EVERY", 3)
    canon = Recorder()
    canon._stats["dev%d"] = SimpleNamespace(tolist=lambda: list(counted))  # a name no formatting may take for its own
    ns = fake_ns([])
    dsa_topk.install(ns, canon)
    dsa_topk.log_to(canon, str(tmp_path))
    path = tmp_path / f"dsa_topk.{os.getpid()}.json"
    assert [f.name for f in tmp_path.iterdir()] == [path.name]
    assert json.loads(path.read_text()) == {"pid": os.getpid(), "calls": dict.fromkeys(dsa_topk.OPS, 0),
                                            "launches": dict.fromkeys(dsa_topk.OPS, 0),
                                            "ext": dict.fromkeys(dsa_topk.EXT_OPS, 0), "rerouted": 0, "rows": {},
                                            "rows_at": 0}

    k, wide, narrow, two = 4, logits(3, 16), logits(3, 4), SimpleNamespace(dim=lambda: 2)
    calls = [  # the op, its arguments, whether a capture is on, the rows the device has counted by then
        ("top_k_per_row_prefill", (narrow, None, None, None, 3, 4, 1, k), False, 0),
        ("persistent_topk", (wide, None, None, None, k, 12), False, 2),
        ("cooperative_topk", (wide, None, None, None, k, 5), False, 5),      # the third call: the rows are read
        ("top_k_per_row_decode", (wide, 1, two, None, 3, 16, 1, k), True, 6),
        ("persistent_topk", (narrow, None, None, None, k, 16), True, 6),
        ("cooperative_topk", (wide, None, None, None, k, 4), True, 9),       # due again, inside the capture
        ("top_k_per_row_prefill", (wide, None, None, None, 3, 16, 1, k), False, 11),  # so read here
        ("top_k_per_row_decode", (wide, 1, two, None, 0, 16, 1, k), False, 12),
    ]
    reader, pwrite, writes, kept = os.open(path, os.O_RDONLY), os.pwrite, [], []

    def refused(name):
        def other(*args, **kw):
            raise AssertionError(f"a call of the top-k ran {name}")
        return other

    with monkeypatch.context() as m:
        m.setattr(os, "pwrite", lambda fd, data, at: writes.append((fd, at)) or pwrite(fd, data, at))
        for name in OTHER_IO:
            m.setattr(os, name, refused(f"os.{name}"), raising=False)
        m.setattr(builtins, "open", refused("open"))
        m.setattr(io, "open", refused("io.open"))
        for name, args, capturing[0], counted[0] in calls:
            getattr(ns, name)(*args)
            kept.append(json.loads(os.pread(reader, 1 << 16, 0)))
    os.close(reader)

    assert len(writes) == len(calls) and len(set(writes)) == 1 and writes[0][1] == 0
    assert [sum(rec["calls"].values()) for rec in kept] == [1, 2, 3, 4, 5, 6, 7, 8]
    assert [rec["rows_at"] for rec in kept] == [0, 0, 3, 3, 3, 3, 7, 7]
    assert [rec["rows"].get("dev%d", {}).get("rows_long") for rec in kept] == [None, None, 5, 5, 5, 5, 11, 11]
    assert kept[-1] == canon.record(read=False) == json.loads(path.read_text())
    assert kept[-1]["calls"] == dict.fromkeys(dsa_topk.OPS, 2) and len(canon.runs) == 5
    # an op first launched since is in the next record; so are rows read again with no call between, as at an exit
    # after a CUDA graph's replays, which add rows and no call
    canon.launches["other"] = 3
    ns.persistent_topk(narrow, None, None, None, k, 16)
    assert json.loads(path.read_text()) == canon.record(read=False) and canon.launches["other"] == 3
    for counted[0] in (20, 21):
        canon.read_rows()
        canon.on_call()
        rec = json.loads(path.read_text())
        assert (rec["rows"]["dev%d"]["rows_long"], rec["rows_at"]) == (counted[0], 9)
        assert rec == canon.record(read=False)
    assert [f.name for f in tmp_path.iterdir()] == [path.name]


class NoKernel:
    """A Triton kernel's stand-in: any grid, any arguments, nothing launched."""

    def __getitem__(self, grid):
        return lambda *args, **kw: None


def test_a_launching_calls_one_write_holds_its_launch(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(dsa_topk, "_capturing", lambda: False)
    monkeypatch.setattr(dsa_topk, "kernels", lambda: dict.fromkeys(dsa_topk.KERNELS, NoKernel()))
    canon, ns = dsa_topk.Canon(), fake_ns([])
    dsa_topk.install(ns, canon)
    dsa_topk.log_to(canon, str(tmp_path))
    k, wide = 4, torch.zeros(3, 16)
    canon._sms[wide.device] = 64
    pwrite, writes = os.pwrite, []
    with monkeypatch.context() as m:
        m.setattr(os, "pwrite", lambda fd, data, at: writes.append(at) or pwrite(fd, data, at))
        ns.persistent_topk(wide, torch.zeros(3, dtype=torch.int32), torch.empty(3, k, dtype=torch.int32), None, k, 12)
    rec = json.loads((tmp_path / f"dsa_topk.{os.getpid()}.json").read_text())
    assert writes == [0]
    assert rec["calls"]["persistent_topk"] == 1 and rec["launches"]["persistent_topk"] == 1
    assert sum(rec["calls"].values()) == 1 and sum(rec["launches"].values()) == 1


#: a process that loads the plugin as vLLM does (the entry point's `register`, under the two variables) over stand-in
#: torch and vLLM modules, calls the wrapped ops, says so and then waits for its input's end, which it never sees
#: when it is killed
WORKER = """
import sys
import types

ops = types.SimpleNamespace(**{name: lambda *args: None for name in sys.argv[2:]})
torch = types.ModuleType("torch")
torch.ops = types.SimpleNamespace(_C=ops)
torch.cuda = types.SimpleNamespace(is_current_stream_capturing=lambda: False)
sys.modules.update({"torch": torch, "vllm": types.ModuleType("vllm"),
                    "vllm._custom_ops": types.ModuleType("vllm._custom_ops")})
sys.path.insert(0, sys.argv[1])
import dsa_topk

dsa_topk.register()
logits = types.SimpleNamespace(shape=(0, 16), stride=lambda i: (16, 1)[i])
for _ in range(5):
    ops.persistent_topk(logits, None, None, None, 4, 16)
for _ in range(2):
    ops.top_k_per_row_prefill(logits, None, None, None, 0, 16, 1, 4)
print("served", flush=True)
sys.stdin.read()
"""


@pytest.mark.parametrize("end", ["killed", "exits"])
def test_counts_outlive_their_process(tmp_path, end):
    """vLLM ends a serving worker with SIGKILL, which runs no exit handler. A process killed that way after its calls
    leaves them in its file, as one that exits in order does; only the second reads its devices' rows once more."""
    env = {**os.environ, dsa_topk.ENV: "canonical", dsa_topk.LOG_ENV: str(tmp_path)}
    argv = [sys.executable, "-c", WORKER, str(Path(dsa_topk.__file__).parent), *dsa_topk.OPS]
    with subprocess.Popen(argv, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
        said = worker.stdout.readline()
        if end == "killed":
            worker.kill()
        else:
            worker.stdin.close()
        code = worker.wait()
    assert said == b"served\n" and code == (-signal.SIGKILL if end == "killed" else 0)
    assert [f.name for f in tmp_path.iterdir()] == [f"dsa_topk.{worker.pid}.json"]
    rec = json.loads((tmp_path / f"dsa_topk.{worker.pid}.json").read_text())
    assert rec["calls"] == {**dict.fromkeys(dsa_topk.OPS, 0), "persistent_topk": 5, "top_k_per_row_prefill": 2}
    assert rec == {"pid": worker.pid, "calls": rec["calls"], "launches": dict.fromkeys(dsa_topk.OPS, 0),
                   "ext": dict.fromkeys(dsa_topk.EXT_OPS, 0), "rerouted": 0, "rows": {},
                   "rows_at": 0 if end == "killed" else 7}


class Copy:
    """A queued copy of a device's counters (`dsa_topk._queue`'s stand-in): its counts as of the queueing, landed once
    ``landed`` says so; waiting on it is refused unless ``wait`` is allowed."""

    def __init__(self, counts, landed, wait):
        self.counts, self.landed, self.wait = list(counts), landed, wait

    def tolist(self):
        return self.counts

    def query(self):
        return self.landed[0]

    def synchronize(self):
        if not self.wait[0]:
            raise AssertionError("a step waited on its device")


def test_each_steps_counts_are_kept_by_card_with_no_device_sync(tmp_path):
    """At a step's start and end each device's counters are copied on its stream, and the step's line, its end's
    counts less its start's, is written once the end's copy has landed, at a later step's end, in order; only
    `Steps.drain`, at the process's exit, waits for one. A step is one that scheduled tokens, outside a capture and a
    dummy run, numbered as the step trace numbers them; what runs between steps counts in none."""
    landed, wait, lines = [False], [False], []
    canon = dsa_topk.Canon()

    def queue(stats):
        c = Copy(stats, landed, wait)
        return c, c

    steps = dsa_topk.Steps(canon, lines.append, queue)
    capturing = [False]
    work = []

    def execute(self, so, **kw):
        for device, add in work.pop(0).items():
            canon._stats[device] = [(a + b + (1 << 31)) % (1 << 32) - (1 << 31)    # as an int32 holds it
                                    for a, b in zip(canon._stats.get(device, [0, 0, 0]), add)]
        return "out"

    runner = dsa_topk.step_runner(execute, steps, capturing=lambda: capturing[0])
    so = lambda t: SimpleNamespace(total_num_scheduled_tokens=t)  # noqa: E731
    line = lambda step, t, d, c: {"step": step, "tokens": t, "device": d, **dict(zip(dsa_topk.STATS, c))}  # noqa: E731
    work.append({})
    assert runner(None, so(5)) == "out"                 # step 0, no device has counted yet: no line
    assert lines == []
    work.extend([{"cuda:0": [9, 9, 9]}] * 3)            # between steps: no tokens, a dummy run, a capture
    runner(None, so(0))
    runner(None, so(7), dummy_run=True)
    capturing[0] = True
    runner(None, so(7))
    capturing[0] = False
    work.append({"cuda:0": [3, 1, 0], "cuda:1": [2, 0, 1]})
    runner(None, so(7))                                 # step 1, queued, not landed
    assert (steps.step, lines) == (2, [])
    landed[0] = True
    canon._stats["cuda:0"][0] = (1 << 31) - 1           # the int32 wraps within step 2
    work.append({"cuda:0": [2, 0, 1]})
    runner(None, so(9))                                 # step 2: step 1's copies landed, so both steps' lines
    assert lines == [line(1, 7, "cuda:0", [3, 1, 0]), line(1, 7, "cuda:1", [2, 0, 1]),
                     line(2, 9, "cuda:0", [2, 0, 1]), line(2, 9, "cuda:1", [0, 0, 0])]
    landed[0] = False
    work.append({"cuda:1": [1, 1, 0]})
    runner(None, so(3))
    assert len(lines) == 4
    wait[0] = True
    steps.drain()
    assert lines[4:] == [line(3, 3, "cuda:0", [0, 0, 0]), line(3, 3, "cuda:1", [1, 1, 0])]


def test_steps_to_keeps_a_file_a_process_and_wraps_each_runner_once(tmp_path, monkeypatch):
    class Runner:
        def execute_model(self, so, **kw):
            return "out"

    canon = dsa_topk.Canon()
    steps = dsa_topk.steps_to(canon, str(tmp_path), runners=[Runner])
    assert Runner.execute_model.dsa_topk_steps is steps
    dsa_topk.steps_to(canon, str(tmp_path), runners=[Runner])
    assert Runner.execute_model.dsa_topk_steps is steps
    assert dsa_topk._importable("json.decoder") and not dsa_topk._importable("json.no.runner")
    assert not dsa_topk._importable("no_such_package.runner")
    steps.write({"step": 0, "tokens": 4, "device": "cuda:0", "rows_long": 1})
    path = tmp_path / f"dsa_topk_steps.{os.getpid()}.jsonl"
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    assert lines[0] == {"pid": os.getpid(), "stats": list(dsa_topk.STATS)} and lines[-1]["rows_long"] == 1
    # the plugin keeps them only where asked
    calls = []
    monkeypatch.setattr(dsa_topk, "install", lambda *a, **k: canon)
    monkeypatch.setattr(dsa_topk, "steps_to", lambda c, d: calls.append((c, d)))
    monkeypatch.setenv(dsa_topk.ENV, "canonical")
    monkeypatch.delenv(dsa_topk.LOG_ENV, raising=False)
    monkeypatch.delenv(dsa_topk.STEPS_ENV, raising=False)
    dsa_topk.register()
    monkeypatch.setenv(dsa_topk.STEPS_ENV, str(tmp_path))
    dsa_topk.register()
    assert calls == [(canon, str(tmp_path))]


def test_site_declares_the_plugin(tmp_path):
    d = dsa_topk.site(tmp_path)
    eps = (d / "verity_dsa_topk-0.0.dist-info" / "entry_points.txt").read_text()
    assert "[vllm.general_plugins]" in eps and "verity_dsa_topk = dsa_topk:register" in eps
    for name in ("dsa_topk.py", "dsa_topk_kernels.py"):
        assert (d / name).read_text() == Path(dsa_topk.__file__).with_name(name).read_text()


def fast_selection(torch, x, lo, n, k, how, rng):
    """What a fast kernel might write: the right set in a shuffled order with ties broken at random (``atomic``), or a
    wrong selection (``dup``: the right set with one index other than the k-th key's written twice; ``wrong``: random
    distinct indices; ``garbage``: anything, out of range included)."""
    out = torch.full((x.shape[0], k), -1, dtype=torch.int32)
    for r in range(x.shape[0]):
        m = max(int(n[r]), 0)
        if m <= k:
            out[r, :m] = torch.arange(m, dtype=torch.int32)
            continue
        if how in ("atomic", "dup"):
            key = [dsa_topk.ordered(int(b)) for b in x[r, lo[r]:lo[r] + m].contiguous().view(torch.int32)]
            order = sorted(range(m), key=lambda i: (key[i], rng.random()), reverse=True)[:k]
            if how == "dup":
                order[1] = order[0]
            rng.shuffle(order)
            out[r] = torch.tensor(order, dtype=torch.int32)
        elif how == "wrong":
            out[r] = torch.tensor(rng.sample(range(m), k), dtype=torch.int32)
        else:
            out[r] = torch.tensor([rng.randrange(-5, m + 5) for _ in range(k)], dtype=torch.int32)
    return out


def interpreted(monkeypatch):
    pytest.importorskip("triton")
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(dsa_topk, "_KERNELS", {})
    return torch


@pytest.mark.parametrize("fast", [True, False])
@pytest.mark.parametrize("seg_min_keys", [1 << 20, 24])
@pytest.mark.parametrize("dist", ["randn", "int", "edge"])
def test_kernels_canonicalize_in_interpreter(monkeypatch, dist, seg_min_keys, fast):
    torch = interpreted(monkeypatch)
    rng = random.Random(3)
    k, rows, cols = 12, 10, 90
    data, lo, n = rows_case(5, rows, cols, k, dist)
    x = torch.tensor(data, dtype=torch.float32)
    lo_t, n_t = torch.tensor(lo, dtype=torch.int32), torch.tensor(n, dtype=torch.int32)
    ref = dsa_topk.reference_rows(x, lo, n, k)
    assert sum(m > k for m in n) >= rows // 3
    for how in ("atomic", "dup", "wrong", "garbage"):
        canon = dsa_topk.Canon(seg_min_keys=seg_min_keys, block=32, fast=fast, count_block=32, exact_keys=40)
        canon._sms[x.device] = 64
        assert (canon.segments(x.device, rows, cols) > 1) == (seg_min_keys < cols)
        out = fast_selection(torch, x, lo, n, k, how, rng)
        canon.run("top_k_per_row_prefill", x, out, k, 0, lo_t, lo_t + n_t, rows=rows, ncols=cols, ls0=cols, ls1=1)
        assert torch.equal(out, ref), how
        stats = dict(zip(dsa_topk.STATS, canon.stats(x.device).tolist()))
        assert stats["rows_long"] == sum(m > k for m in n)
        if how == "atomic" and dist == "randn":
            assert stats["rows_bisected"] == stats["rows_refined"] == 0


def concentrated_case(seed: int, rows: int, cols: int, k: int, dist: str):
    """``shift``: 32 plus a normal; ``steps``: 32 plus a multiple of 1/64, so ties at the k-th key."""
    rng = random.Random(seed)
    data = [[32.0 + (rng.gauss(0, 1) if dist == "shift" else rng.randrange(12) / 64) for _ in range(cols)]
            for _ in range(rows)]
    n = [rng.choice([k - 3, k, cols, cols, rng.randrange(k + 1, cols + 1)]) for _ in range(rows)]
    return data, [0] * rows, n


def missed(torch, x, lo, n, k, rng):
    """The pin's miss: the true top-k set with its smallest few keys swapped for keys just below the k-th."""
    out = torch.full((x.shape[0], k), -1, dtype=torch.int32)
    for r in range(x.shape[0]):
        m = max(int(n[r]), 0)
        if m <= k:
            out[r, :m] = torch.arange(m, dtype=torch.int32)
            continue
        key = [dsa_topk.ordered(int(b)) for b in x[r, lo[r]:lo[r] + m].contiguous().view(torch.int32)]
        order = sorted(range(m), key=lambda i: (-key[i], i))
        drop = rng.randrange(1, min(4, m - k) + 1)
        sel = order[:k - drop] + order[k:k + drop]
        rng.shuffle(sel)
        out[r] = torch.tensor(sel, dtype=torch.int32)
    return out


def coarse_bins(torch, values):
    """The pin's cooperative_topk's coarse bin of each float32: the top 10 bits of its fp16 rounding's ordered key."""
    b = values.to(torch.float16).view(torch.int16).to(torch.int64)
    return torch.where(b < 0, b ^ 0x7FFF, b) >> 6


def overflowed(torch, x, lo, n, k, rng):
    """The pin's cooperative_topk past its limit on candidates: every key above the k-th key's coarse bin, then keys of
    that bin in no order of score."""
    out = torch.full((x.shape[0], k), -1, dtype=torch.int32)
    for r in range(x.shape[0]):
        m = max(int(n[r]), 0)
        if m <= k:
            out[r, :m] = torch.arange(m, dtype=torch.int32)
            continue
        key = [dsa_topk.ordered(int(b)) for b in x[r, lo[r]:lo[r] + m].contiguous().view(torch.int32)]
        cb = coarse_bins(torch, x[r, lo[r]:lo[r] + m]).tolist()
        win = cb[sorted(range(m), key=lambda i: (-key[i], i))[k - 1]]
        above = [i for i in range(m) if cb[i] > win]
        sel = above + rng.sample([i for i in range(m) if cb[i] == win], k - len(above))
        rng.shuffle(sel)
        out[r] = torch.tensor(sel, dtype=torch.int32)
    return out


def paths(torch, x, lo, n, k, first):
    """(bisected, refined): a failed row is refined where its k-th key's 13-bit prefix is the candidate's or a
    neighbour's."""
    bisected = refined = 0
    for r in range(x.shape[0]):
        m = int(n[r])
        if m <= k:
            continue
        key = [dsa_topk.ordered(int(b)) for b in x[r, lo[r]:lo[r] + m].contiguous().view(torch.int32)]
        sel = [int(i) for i in first[r] if 0 <= int(i) < m]
        tau = min((key[i] for i in sel), default=(1 << 31) - 1)
        if sum(v > tau for v in key) < k <= sum(v >= tau for v in key):
            continue
        kth = sorted(key, reverse=True)[k - 1]
        near = abs((kth >> 19) - (tau >> 19)) <= 1
        refined += near
        bisected += not near
    return bisected, refined


@pytest.mark.parametrize("dist", ["randn", "int", "edge", "shift", "steps"])
def test_refined_pass_is_the_present_one_bit_for_bit(monkeypatch, dist):
    torch = interpreted(monkeypatch)
    rng = random.Random(7)
    k, rows, cols = 16, 8, 160
    if dist in ("shift", "steps"):
        data, lo, n = concentrated_case(9, rows, cols, k, dist)
    else:
        data, lo, n = rows_case(9, rows, cols, k, dist)
    x = torch.tensor(data, dtype=torch.float32)
    lo_t, n_t = torch.tensor(lo, dtype=torch.int32), torch.tensor(n, dtype=torch.int32)
    ref = dsa_topk.reference_rows(x, lo, n, k)
    refined = 0
    guess = {"missed": missed, "overflow": overflowed}
    for how in ("atomic", "missed", "overflow", "dup", "wrong", "garbage"):
        if how in guess:
            first = guess[how](torch, x, lo, n, k, rng)
        else:
            first = fast_selection(torch, x, lo, n, k, how, rng)
        outs, stats = [], []
        for canon in (dsa_topk.Canon(seg_min_keys=24, block=32, fast=False, refine=False),
                      dsa_topk.Canon(seg_min_keys=24, block=32, fast=False)):
            canon._sms[x.device] = 64
            assert canon.segments(x.device, rows, cols) > 1
            out = first.clone()
            canon.run("top_k_per_row_prefill", x, out, k, 0, lo_t, lo_t + n_t, rows=rows, ncols=cols, ls0=cols, ls1=1)
            outs.append(out)
            stats.append(dict(zip(dsa_topk.STATS, canon.stats(x.device).tolist())))
            assert all(int(t.abs().sum()) == 0 for t in canon._fine.values()), how
        assert torch.equal(outs[1], outs[0]) and torch.equal(outs[0], ref), how
        present, new = stats
        bisected, refined_here = paths(torch, x, lo, n, k, first)
        assert (present["rows_bisected"], present["rows_refined"]) == (bisected + refined_here, 0), how
        assert (new["rows_bisected"], new["rows_refined"]) == (bisected, refined_here), how
        assert new["rows_long"] == present["rows_long"] == sum(m > k for m in n)
        assert new["rows_tied"] == present["rows_tied"], how
        if how == "missed" and dist in ("randn", "shift"):
            assert present["rows_bisected"] == sum(m > k for m in n)
        if how == "overflow" and dist != "edge":
            assert bisected == 0
        refined += refined_here
    if dist in ("shift", "steps"):
        assert refined > 0


@pytest.mark.parametrize("fast", [True, False])
@pytest.mark.parametrize("sms", [1, 64])
@pytest.mark.parametrize("mode", [1, 2])
def test_kernels_decode_rows_in_interpreter(monkeypatch, mode, sms, fast):
    torch = interpreted(monkeypatch)
    rng = random.Random(4)
    k, rows, cols, next_n = 8, 6, 64, 2
    x = torch.tensor([[float(rng.randrange(6)) for _ in range(cols)] for _ in range(rows)])
    if mode == 1:
        seq = torch.tensor([3, 70, 9, 40, 64, -2], dtype=torch.int32)
        n = seq.clamp(0, cols)
    else:
        seq = torch.tensor([30, 9, 64], dtype=torch.int32)
        r = torch.arange(rows)
        n = (seq[r // next_n] - next_n + r % next_n + 1).clamp(0, cols)
    lo = [0] * rows
    ref = dsa_topk.reference_rows(x, lo, n.tolist(), k)
    out = fast_selection(torch, x, lo, n.tolist(), k, "atomic", rng)
    canon = dsa_topk.Canon(seg_min_keys=16, block=32, fast=fast, count_block=32, exact_keys=k)
    canon._sms[x.device] = sms
    assert (canon.segments(x.device, rows, cols) > 1) == (sms > 1)
    canon.run("top_k_per_row_decode", x, out, k, mode, seq, rows=rows, ncols=cols, ls0=cols, ls1=1, next_n=next_n)
    assert torch.equal(out, ref)
    # six rows exceed two a multiprocessor on one: that call takes the exact pass, which flags nothing
    assert (canon.stats(x.device)[dsa_topk.STATS.index("rows_flagged")] > 0) == (fast and sms > 1)


def ties_last(torch, x, lo, n, k):
    """A selector that admits the keys tied at the k-th key from the largest index down: a right set by the selector's
    contract, and where a tie crosses the k-th key, never the canonical one."""
    out = torch.full((x.shape[0], k), -1, dtype=torch.int32)
    for r in range(x.shape[0]):
        m = max(int(n[r]), 0)
        if m <= k:
            out[r, :m] = torch.arange(m, dtype=torch.int32)
            continue
        key = [dsa_topk.ordered(int(b)) for b in x[r, lo[r]:lo[r] + m].contiguous().view(torch.int32)]
        out[r] = torch.tensor(sorted(range(m), key=lambda i: (-key[i], -i))[:k][::-1], dtype=torch.int32)
    return out


def flagged(torch, x, lo, n, k, first, exact):
    """The rows ``sort_row`` must leave to the exact pass: a row past ``exact`` keys whose selection is not k distinct
    keys of the row, or whose row holds other than k keys at or above the selection's smallest key."""
    count = 0
    for r in range(x.shape[0]):
        m = int(n[r])
        if m <= max(k, exact):
            continue
        key = [dsa_topk.ordered(int(b)) for b in x[r, lo[r]:lo[r] + m].contiguous().view(torch.int32)]
        sel = [int(i) for i in first[r]]
        if not all(0 <= i < m for i in sel) or len(set(sel)) != k:
            count += 1
        else:
            count += sum(v >= min(key[i] for i in sel) for v in key) != k
    return count


@pytest.mark.parametrize("exact_keys", [0, 80])
@pytest.mark.parametrize("seg_min_keys", [1 << 20, 24])
@pytest.mark.parametrize("dist", ["randn", "int", "edge", "steps", "flat"])
def test_sort_row_sorts_exactly_the_rows_with_no_tie_across_the_kth_key(monkeypatch, dist, seg_min_keys, exact_keys):
    """The fast path sorts a row's selection in place only when it is k distinct keys and the row holds no other key
    at or above its smallest: then it is the canonical set. Every other row, among them each tie across the k-th key
    however the selector broke it, takes the exact pass, and every row comes out canonical."""
    torch = interpreted(monkeypatch)
    rng = random.Random(11)
    k, rows, cols = 16, 8, 160
    if dist == "steps":
        data, lo, n = concentrated_case(13, rows, cols, k, dist)
    else:
        data, lo, n = rows_case(13, rows, cols, k, "int" if dist == "flat" else dist)
        if dist == "flat":
            data = [[1.5] * cols for _ in data]
    x = torch.tensor(data, dtype=torch.float32)
    lo_t, n_t = torch.tensor(lo, dtype=torch.int32), torch.tensor(n, dtype=torch.int32)
    ref = dsa_topk.reference_rows(x, lo, n, k)
    long_rows = sum(m > k for m in n)
    for how in ("last", "atomic", "missed", "overflow", "dup", "wrong", "garbage"):
        if how == "last":
            first = ties_last(torch, x, lo, n, k)
        elif how == "missed":
            first = missed(torch, x, lo, n, k, rng)
        elif how == "overflow":
            first = overflowed(torch, x, lo, n, k, rng)
        else:
            first = fast_selection(torch, x, lo, n, k, how, rng)
        canon = dsa_topk.Canon(seg_min_keys=seg_min_keys, block=32, count_block=32, exact_keys=exact_keys)
        canon._sms[x.device] = 64
        assert (canon.segments(x.device, rows, cols) > 1) == (seg_min_keys < cols)
        out = first.clone()
        canon.run("top_k_per_row_prefill", x, out, k, 0, lo_t, lo_t + n_t, rows=rows, ncols=cols, ls0=cols, ls1=1)
        assert torch.equal(out, ref), how
        stats = dict(zip(dsa_topk.STATS, canon.stats(x.device).tolist()))
        assert stats["rows_long"] == long_rows, how
        assert stats["rows_flagged"] == flagged(torch, x, lo, n, k, first, exact_keys), how
        assert all(int(t.abs().sum()) == 0 for t in canon._ticks.values()), how
        if dist == "randn" and how in ("last", "atomic"):
            assert stats["rows_flagged"] == 0
        if dist == "flat" and how != "garbage":
            assert stats["rows_tied"] == long_rows
            assert stats["rows_flagged"] == sum(m > max(k, exact_keys) for m in n)
