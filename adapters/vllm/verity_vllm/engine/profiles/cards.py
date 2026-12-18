"""The GPU card files a row's target reads (``CARD_FILES``): a row-id target token's card, its capability, SM count and arch."""
from __future__ import annotations

import functools
import re

from verity_vllm.engine.profiles.engine_pin import ROOT
from verity_vllm.options import UsageError

__all__ = ["CARD_FILES", "card_arch", "cuda_arch", "target_card", "target_cc", "target_num_sms", "target_tokens"]

CARD_FILES = ROOT.parents[1] / "calibration/hardware/cards"


def card_arch(sku: str) -> str:
    """Card `sku`'s `arch` (sm_90a), refused unless it is a GPU card's sm_<major><minor>[a|f]."""
    from verity.site.device import compute_capability, load_card

    card = load_card(sku, directory=CARD_FILES)
    compute_capability(card)
    return card["arch"]


def cuda_arch(sku: str) -> str:
    """The `TORCH_CUDA_ARCH_LIST` entry of card `sku`'s `arch` (sm_90a -> 9.0a), which an extension built for it compiles to."""
    m = re.fullmatch(r"sm_(\d+)(\d)([af]?)", card_arch(sku))
    return f"{m[1]}.{m[2]}{m[3]}"


@functools.cache
def _gpu_cards() -> tuple[dict, ...]:
    from verity.site.device import load_card, skus

    return tuple(load_card(sku, directory=CARD_FILES) for sku in skus("gpu", directory=CARD_FILES))


def _token(card: dict) -> str:
    return str(card.get("short", "")).replace("-", "")


def target_tokens() -> list[str]:
    """The row-id target tokens: each GPU card file's `short` without its hyphens (rtx-pro-6000 is ``rtxpro6000``)."""
    return sorted(_token(c) for c in _gpu_cards())


def target_card(token: str) -> dict:
    """The GPU card file a row id's target token names (`target_tokens`); a token no card file names is refused by name: its
    rows wait for a card file in ``CARD_FILES``. A row's whole Build target (capability and SM count) is its card's, so its Build
    derives on any host, a GPU-free one included."""
    found = [c for c in _gpu_cards() if _token(c) == token]
    if len(found) != 1:
        raise UsageError(f"row target {token!r}: no GPU card file names it (the targets are {target_tokens()}, each a card's `short` "
                         f"without hyphens); its rows wait for a card file under {CARD_FILES}")
    return found[0]


def target_cc(token: str) -> tuple[int, int]:
    from verity.site.device import compute_capability

    return compute_capability(target_card(token))


def target_num_sms(token: str) -> int:
    return int(target_card(token)["sm"]["count"]["value"])
