"""What vLLM's linear layers compute with accounting in them: one function for a layer, written out of kernels.

    def both(x, fresh, key, encoded, tweak):
        weight, receipt = forced_read(key, encoded, fresh[:ROWS])
        left, right = masks(fresh[ROWS:], tweak, weight)
        y, checkpoint = forced_matmul(x, weight, left, right)
        return y, receipt, checkpoint

vLLM runs this function, and its program is traced from it. Each kernel has a program of its own (`verity_program.constructions`),
and only such a pair has two descriptions. `Linear` adds what a layer holds instead of its weight, and how many words
are fresh in each step. `install` puts it in every linear layer through vLLM's registry of quantization methods, which
is public. vLLM then treats it as it does FP8 or AWQ, and compiles it.

The kernels show where accounting plugs in. They are not secure: the masks come from a generator with 16 bits of state, one
left mask serves every row of a step, and the read's receipt is a linear digest.
"""
import dataclasses
from typing import Callable
import numpy as np
import torch
from . import from_torch
from .from_torch import Tensor
from ..errors import Refused
from verity_program import constructions, places
from verity_program.constructions import ROWS
from verity_program.frontend import Array, array, gate, scan, scan_with

# The kernels. A 16-bit word is held in an int32.
@torch.library.custom_op("verity::forced_read", mutates_args=())
def forced_read(key: torch.Tensor, encoded: torch.Tensor, challenge: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    weight, receipt = constructions.read_on_arrays(key, encoded, challenge)
    return torch.from_numpy(weight.view(np.int16)).view(torch.bfloat16), torch.from_numpy(receipt.astype(np.int32))


@forced_read.register_fake
def _(key, encoded, challenge):
    return key.new_empty(key.shape, dtype=torch.bfloat16), key.new_empty(-(-key.numel() // ROWS ** 2), ROWS)


@torch.library.custom_op("verity::drawn", mutates_args=())
def drawn(salt: torch.Tensor, tweak: torch.Tensor, n: int) -> torch.Tensor:
    return torch.from_numpy(constructions.masks_on_arrays(salt, tweak, n))


@drawn.register_fake
def _(salt, tweak, n):
    return salt.new_empty(n, dtype=torch.float32)


@torch.library.custom_op("verity::forced_matmul", mutates_args=())
def forced_matmul(x: torch.Tensor, weight: torch.Tensor, left: torch.Tensor, right: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The product, and the masked product it is made from. `weight` and `right` have a row for each output, as vLLM's do."""
    y, checked = constructions.multiply_on_arrays(*(t.detach().float().numpy() for t in (left, right.t(), x, weight.t())))
    return torch.from_numpy(y).to(x.dtype), torch.from_numpy(checked)


@forced_matmul.register_fake
def _(x, weight, left, right):
    made = x.shape[0], weight.shape[0]  # `len` would fix the number of rows when vLLM compiles this
    return x.new_empty(made), x.new_empty(made, dtype=torch.float32)


# Their programs.
def read_in_program(t, node, key, encoded, challenge):
    def each(s, _, block):
        weight, receipt = constructions.read(*block, s)
        return (), (scan(lambda _, w: ((), gate("to32", w)), (), weight)[1], receipt)
    shape, size, area = key.at.shape, key.at.size, ROWS ** 2
    pad = [t.constant(0.0).at.broadcast((-size % area,))] * (size % area > 0)
    given = places.concat([places.concat([a.at.reshape(-1), *pad]).reshape(-1, area) for a in (key, encoded)], 1)
    given = Array(len_ := given.shape[0], ("record", tuple, (array(area), array(area))), t.wires(given))
    made = from_torch.located(scan_with(each, t.one(challenge.at), (), given)[1]).reshape(len_, -1)
    return [Tensor(made[:, :area].reshape(-1)[:size].reshape(shape)), Tensor(made[:, area:])]


def masks_in_program(t, node, salt, tweak, n):
    return Tensor(from_torch.located(constructions.masks(t.wires(salt.at), t.wires(tweak.at), n)))


def matmul_in_program(t, node, x, weight, left, right):
    """The constructions' program, for each row."""
    turned = [t.one(w.at.transpose((1, 0))) for w in (right, weight)]
    rows = [from_torch.located(constructions.multiply(t.one(left.at), turned[0], t.one(x.at[i]), turned[1])) for i in range(x.at.shape[0])]
    both = places.concat(rows).reshape(-1, 2, weight.at.shape[0])
    return [Tensor(both[:, 0]), Tensor(both[:, 1])]


from_torch.SUPPLIED |= {"verity.forced_read.default": read_in_program, "verity.drawn.default": masks_in_program,
                        "verity.forced_matmul.default": matmul_in_program}
from_torch.MOVES |= {"verity.forced_read.default"}  # its weight is already a bfloat16
from_torch.COMPUTE |= {"verity.forced_read.default", "verity.drawn.default"}


# What vLLM's layers run. These compose the kernels, and nothing else says how.
def reads(x, fresh, key, encoded):
    weight, receipt = forced_read(key, encoded, fresh)
    return torch.nn.functional.linear(x, weight), receipt


def multiplies(x, fresh, weight, tweak):
    left, right = masks(fresh, tweak, weight)
    return forced_matmul(x, weight, left, right)


def both(x, fresh, key, encoded, tweak):
    weight, receipt = forced_read(key, encoded, fresh[:ROWS])
    left, right = masks(fresh[ROWS:], tweak, weight)
    y, checkpoint = forced_matmul(x, weight, left, right)
    return y, receipt, checkpoint


def masks(salt, tweak, weight):
    n, k = weight.shape
    made = drawn(salt, tweak, k + n * k)
    return made[:k], made[k:].view(n, k)


# What they hold.
DRAW = np.random.default_rng(0)


def encode(weight):
    """A key, and the key less the weight, as 16-bit words."""
    if weight.dtype != torch.bfloat16:
        raise Refused("setting-mismatch", "a forced read of weights that are not bfloat16 is not expressed")
    key = DRAW.integers(0, 1 << 16, weight.shape, np.uint16)
    encoded = key - weight.contiguous().view(torch.int16).numpy().view(np.uint16)
    return {"key": torch.from_numpy(key.astype(np.int32)), "encoded": torch.from_numpy(encoded.astype(np.int32))}


def tweak():
    return torch.from_numpy(DRAW.integers(0, 1 << 16, 1).astype(np.int32))


@dataclasses.dataclass(frozen=True)
class Linear:
    """`compute(x, fresh, **held)` gives a layer's product and then its answers. `hold(weight)` is what the layer keeps
    instead of its weight. `fresh` is how many 16-bit words each step brings, the same for every layer."""
    compute: Callable
    hold: Callable
    fresh: int


READS = Linear(reads, encode, ROWS)
MULTIPLIES = Linear(multiplies, lambda w: {"weight": w, "tweak": tweak()}, 1)
BOTH = Linear(both, lambda w: {**encode(w), "tweak": tweak()}, ROWS + 1)


# In vLLM.
@torch.library.custom_op("verity::put", mutates_args=("room",))
def put(room: torch.Tensor, value: torch.Tensor) -> None:
    """Leave an answer where it is read after the step. On a GPU this is a copy inside the step's graph."""
    room[:len(value)] = value


@put.register_fake
def _(room, value):
    pass


TRACED = None  # while the model is traced: each answer and its layer, in the order they are made


def install(linear):
    """Register `linear` under a name for vLLM's `quantization` setting. Every process that loads the model has to."""
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization import register_quantization_config
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
    fresh = torch.zeros(linear.fresh, dtype=torch.int32)

    class Method(UnquantizedLinearMethod):
        def process_weights_after_loading(self, layer):
            held, (_, k), dtype = linear.hold(layer.weight.data), layer.weight.shape, layer.weight.dtype
            del layer.weight
            layer.verity_held = tuple(held)
            for name, t in {**held, "fresh": fresh}.items():
                layer.register_buffer(f"verity_{name}", t, persistent=False)
            # A call on one row, and one on two, say which answers there is one of for each token.
            one, two = (self.compute(layer, torch.zeros(n, k, dtype=dtype))[1:] for n in (1, 2))
            layer.verity_answers = [(f"verity_answer{i}", len(a) != len(b)) for i, (a, b) in enumerate(zip(one, two))]
            for (name, each), a in zip(layer.verity_answers, one):
                layer.register_buffer(name, torch.zeros(self.tokens if each else len(a), *a.shape[1:], dtype=a.dtype), persistent=False)

        def compute(self, layer, x):
            return linear.compute(x, layer.verity_fresh, **{n: getattr(layer, f"verity_{n}") for n in layer.verity_held})

        def apply(self, layer, x, bias=None):
            y, *answers = self.compute(layer, x)
            for (name, each), a in zip(layer.verity_answers, answers):
                if TRACED is None:
                    put(getattr(layer, name), a)
                else:
                    TRACED.append((layer, name, each, a))
            return y if bias is None else y + bias

    @register_quantization_config("verity")
    class Config(QuantizationConfig):
        get_name = lambda self: "verity"
        get_supported_act_dtypes = lambda self: [torch.bfloat16, torch.float32]
        get_min_capability = classmethod(lambda cls: 0)
        get_config_filenames = staticmethod(lambda: [])
        from_config = classmethod(lambda cls, config: cls())

        def get_quant_method(self, layer, prefix):
            if not isinstance(layer, LinearBase):
                return None
            from vllm.config import get_current_vllm_config
            method = Method()
            method.tokens = get_current_vllm_config().scheduler_config.max_num_batched_tokens
            return method
    return fresh
