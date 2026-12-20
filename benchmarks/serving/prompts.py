"""Synthetic reading-comprehension control for the GLM-5.3 first-token comparison."""
from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable, Sequence
from pathlib import Path

PROFILES = ("original", "shipping")
TOKENIZER = "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d"
CITIES = ("Boston Austin Dallas Seattle London Denver Tokyo Atlanta Chicago Miami Berlin Rome Toronto Sydney Madrid "
          "Lisbon Shanghai Beijing Dubai Cairo Moscow Detroit Portland Washington Dublin Seoul Melbourne Houston "
          "Vancouver Philadelphia Phoenix Baltimore Manchester Mumbai").split()
COLORS = "red blue green black white yellow orange silver".split()
DOCKS = "ABCDEFGHIJKLMNOP"


def shipping(tokens: Sequence[int]) -> tuple[str, str]:
    """Map the original prompt deterministically to a table and a question with a one-token answer."""
    if len(tokens) != 256:
        raise ValueError("shipping needs 256 prompt tokens")
    rng = random.Random(hashlib.sha256(json.dumps(list(tokens)).encode()).digest())
    cities = rng.sample(CITIES, len(DOCKS))
    dock = rng.choice(DOCKS)
    rows = ["Dispatch manifest for the morning shift at the central warehouse. "
            "Each entry gives a destination, a truck and a loading dock."]
    for city, letter in zip(cities, DOCKS, strict=True):
        rows.append(f"The shipment for {city} is on the {rng.choice(COLORS)} truck at dock {letter}.")
    rows.append(f"Which city is served by the truck at dock {dock}? Give only the city.")
    rows.append(f"The truck at dock {dock} is going to")
    return "\n".join(rows), cities[DOCKS.index(dock)]


def profile_plan(spec: str, count: int) -> list[str]:
    """A single profile applies to every pass. Explicit plans follow the workload order."""
    profiles = spec.split(",")
    if any(p not in PROFILES for p in profiles) or len(profiles) not in (1, count):
        raise ValueError(f"--prompt-profile needs one of {PROFILES} or one profile per workload")
    return profiles * count if len(profiles) == 1 else profiles


def encoder(profile: str, tokenizer: Path | None) -> Callable[[Sequence[int]], list[int]] | None:
    """Load once per engine arm. Use the same bytes for pin validation and encoding."""
    if set(profile.split(",")) == {"original"}:
        return None
    if not set(profile.split(",")) <= set(PROFILES) or tokenizer is None:
        raise ValueError("shipping requires the pinned GLM-5.3 tokenizer.json")
    data = tokenizer.read_bytes()
    if hashlib.sha256(data).hexdigest() != TOKENIZER:
        raise ValueError("shipping tokenizer differs from the pinned GLM-5.3 vocabulary")
    from tokenizers import Tokenizer

    model = Tokenizer.from_str(data.decode())

    def encode(tokens: Sequence[int]) -> list[int]:
        text, answer = shipping(tokens)
        ids = model.encode(text, add_special_tokens=False).ids
        completed = model.encode(text + " " + answer, add_special_tokens=False).ids
        if len(ids) != len(tokens) or completed[:-1] != ids or any(t >= 154820 for t in completed):
            raise ValueError("shipping prompt or answer violates its token contract")
        return ids

    return encode
