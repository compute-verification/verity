"""CPU-only TP8 charge at the compiler's input check, before constructing the program body."""
from pathlib import Path

import pytest

from verity_vllm import advice as A
from verity_vllm.compiler import circuit as C
from verity_vllm.compiler.plan import EMPTY, Carry, Constant, plan_step
from verity_vllm.configuration import load
from verity_vllm.extensions import DEFAULT

CONFIG = Path(__file__).parent / "fixtures/configs/GLM53.config.json"


class Charged(Exception):
    """Stop at the exact compiler charge. No GPU execution or circuit verdict."""


@pytest.mark.parametrize("suffix, batch, width, bits", [
    ("", 3, 24, 1_845_479_424),
    ("-decode18", 3, 18, 506_880),
    ("-decode-through-10", 5, 30, 844_800),
])
def test_uniform_decode_advice(suffix: str, batch: int, width: int, bits: int) -> None:
    cfg = load("glm53-fp8-b300-tp8-mtp5" + suffix)
    dispatch = DEFAULT.resolve(cfg, CONFIG.read_bytes())
    assert cfg.drafting is not None
    length = 1 + cfg.drafting.tokens
    prompt = 16
    requests = {i: A.Arrive(request=i, before_step=0, prompt_tokens=prompt, sampling=A.Sampling.GREEDY, seed=None)
                for i in range(batch)}
    tokens = {(rank, i): {k: Constant(words=(0,), bits=32) for k in range(prompt, prompt + length)}
              for i in requests for rank in range(cfg.world)}
    launch = min(n for n in cfg.capture_sizes if n >= len(requests) * length)
    assert launch == width
    step = A.Step(step=0, spans=tuple(A.Span(request=i, start=prompt, length=length) for i in requests),
                  cached={}, preempted=(), launch_tokens=launch, accepted={i: 0 for i in requests})
    plan, _ = plan_step(dispatch, requests, step, 0, Carry(tokens=tokens, caches=EMPTY.caches))
    held = C.Held(prompts=dict.fromkeys(requests, prompt), before=frozenset(requests), written={})

    def check(charge: int) -> None:
        assert charge == bits
        raise Charged

    with pytest.raises(Charged):
        C.circuit([plan], [A.Boundary(boundary=0, before_step=0)], dispatch.registered, held, check_advice=check)
