"""One full causal Transformer update from the compact reference circuit."""

import math

import torch
from torch.nn import functional as F

from .. import compiler, corpus, require

DEPTH = 6
WIDTH = 8
TARGET = 0.01
SEEDS = range(8101, 8109)


def initial(seed, t):
    g = torch.Generator().manual_seed(seed)
    d = WIDTH

    def matrix(r, c, scale=0.15):
        return torch.randn(r, c, generator=g) * scale

    return (
        matrix(256, d),
        matrix(t, d, 0.05),
        *(
            matrix(r, c)
            for _ in range(DEPTH)
            for r, c in [(d, d)] * 4 + [(d, 2 * d), (2 * d, d)]
        ),
        matrix(d, 256, 0.02),
    )


def norm(x):
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-5)


def predict(p, x):
    embed, pos, *layers, head = p
    z = F.embedding(x, embed) + pos
    for i in range(0, len(layers), 6):
        q, k, v, o, a, b = layers[i : i + 6]
        n = norm(z)
        att = F.scaled_dot_product_attention(
            *[(n @ m).reshape(-1, 1, *n.shape[-2:]) for m in (q, k, v)], is_causal=True
        )
        z = z + att.reshape_as(n) @ o
        z = z + (norm(z) @ a).square() @ b
    return norm(z) @ head


def loss(p, x, y):
    return F.cross_entropy(predict(p, x).reshape(-1, 256), y.reshape(-1))


def step(p, x, y):
    grads, before = torch.func.grad_and_value(loss)(p, x, y)
    updated = tuple(w - 0.125 * dw for w, dw in zip(p, grads, strict=True))
    return updated, before, predict(updated, x)


def evaluate(p, args, valid):
    # Reference reductions and exponentials may differ from CPU eager.
    words = list(compiler.output_words(p, args))
    actual = torch.tensor(words, dtype=torch.int64).to(torch.int32)
    eager = step(*args)
    expected = torch.cat(
        [t.reshape(-1) for t in torch.utils._pytree.tree_leaves(eager)]
    )
    outputs = actual.view(torch.float32)
    require(
        outputs.shape == expected.shape and torch.isfinite(outputs).all(),
        "invalid reference output",
    )
    require(
        torch.allclose(outputs, expected, rtol=1e-4, atol=1e-5),
        "eager deviation exceeds tolerance",
    )
    params, x, y = args
    t = len(x)
    sizes = [a.numel() for a in params]
    parts = outputs.split(sizes + [1, t * 256])
    updated = tuple(u.view_as(a) for u, a in zip(parts[:-2], params, strict=True))

    def score(weights):
        return loss(
            weights, valid[:-1].view(-1, t), valid[1:].view(-1, t)
        ).item() / math.log(2)

    start, end = score(params), score(updated)
    require(math.isfinite(start) and math.isfinite(end), "nonfinite validation")
    return dict(
        start=start,
        end=end,
        gain=start - end,
        success=start - end >= TARGET,
        train_before=parts[-2].item() / math.log(2),
        train_after=F.cross_entropy(parts[-1].reshape(-1, 256), y).item() / math.log(2),
        changed=sum(int((a != b).sum()) for a, b in zip(updated, params, strict=True)),
        eager_max_abs=float((outputs - expected).abs().max()),
        bit_differences=int((expected.view(torch.int32) != actual).sum()),
        output_words=len(words),
    )


def run(train, valid, root, *, seeds=SEEDS, contexts=(2, 4)):
    compiler.imports()
    from verity.circuits import codec, count

    validation = valid[:4097].long()
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        for t in contexts:
            p = None
            for seed in seeds:
                record = dict(
                    experiment="transformer-update",
                    context=t,
                    depth=DEPTH,
                    width=WIDTH,
                    seed=seed,
                    target=TARGET,
                    torch=torch.__version__,
                )
                try:
                    start = int(
                        torch.randint(
                            0,
                            72_000_000 - 4,
                            (1,),
                            generator=torch.Generator().manual_seed(seed + 100),
                        )
                    )
                    batch = train[start : start + t + 1].long()
                    args = initial(seed, t), batch[:-1], batch[1:]
                    if p is None:
                        p = compiler.derive(step, args, theta=range(len(args[0])))
                        raw = b"".join(codec.descriptor_chunks(p))
                        key = corpus.store_bytes(root, "circuits", raw)
                        total = count.count(p)[codec.descriptor_id(p.root)]
                    record.update(
                        circuit=key,
                        boolean=total.gates,
                        ands=total.ands,
                        word_gates=p.circuit.size,
                    )
                    record.update(evaluate(p, args, validation), ok=True)
                except Exception as exc:
                    corpus.append(
                        root, dict(record, ok=False, error=type(exc).__name__)
                    )
                    raise
                corpus.append(root, record)
                print(
                    t,
                    seed,
                    record["gain"],
                    record["eager_max_abs"],
                    total.gates,
                    flush=True,
                )
