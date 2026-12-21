"""Fixed-length reading and extraction controls for GLM-5.3."""
from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable, Sequence
from pathlib import Path

TOKENIZER = "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d"
CITIES = ("Boston Austin Dallas Seattle London Denver Tokyo Atlanta Chicago Miami Berlin Rome Toronto Sydney Madrid "
          "Lisbon Shanghai Beijing Dubai Cairo Moscow Detroit Portland Washington Dublin Seoul Melbourne Houston "
          "Vancouver Philadelphia Phoenix Baltimore Manchester Mumbai").split()
COLORS = "red blue green black white yellow orange silver".split()
DOCKS = "ABCDEFGHIJKLMNOP"


def _manifest(tokens: Sequence[int]) -> tuple[list[str], list[str], str]:
    """Preserve the original random draw order so both tasks use the identical source table."""
    if len(tokens) != 256:
        raise ValueError("shipping needs 256 prompt tokens")
    rng = random.Random(hashlib.sha256(json.dumps(list(tokens)).encode()).digest())
    cities = rng.sample(CITIES, len(DOCKS))
    dock = rng.choice(DOCKS)
    rows = ["Dispatch manifest for the morning shift at the central warehouse. "
            "Each entry gives a destination, a truck and a loading dock."]
    for city, letter in zip(cities, DOCKS, strict=True):
        rows.append(f"The shipment for {city} is on the {rng.choice(COLORS)} truck at dock {letter}.")
    return rows, cities, dock


def shipping(tokens: Sequence[int]) -> tuple[str, str]:
    """Find a single destination by dock."""
    rows, cities, dock = _manifest(tokens)
    rows.append(f"Which city is served by the truck at dock {dock}? Give only the city.")
    rows.append(f"The truck at dock {dock} is going to")
    return "\n".join(rows), cities[DOCKS.index(dock)]


def extract(tokens: Sequence[int]) -> tuple[str, str]:
    """Return a manifest prompt and its 32-token reference continuation, without constraining sampling."""
    rows, cities, _ = _manifest(tokens)
    rows.append("List all 16 destination cities in dock order, separated by commas and spaces. End with a period.")
    rows.append("Destinations:")
    return "\n".join(rows), ", ".join(cities) + "."


TASKS = {"shipping": (shipping, 1), "extract": (extract, 32)}
PROFILES = ("original", *TASKS)
Transform = Callable[[str, Sequence[int]], list[int]]


def profile_plan(spec: str, count: int) -> list[str]:
    """A single profile applies to every pass. Explicit plans follow the workload order."""
    profiles = spec.split(",")
    if any(p not in PROFILES for p in profiles) or len(profiles) not in (1, count):
        raise ValueError(f"--prompt-profile needs one of {PROFILES} or one profile per workload")
    return profiles * count if len(profiles) == 1 else profiles


def encoder(profile: str, tokenizer: Path | None) -> Transform | None:
    """Load once per engine arm. Use the same bytes for pin validation and encoding."""
    selected = set(profile.split(",")) - {"original"}
    if not selected:
        return None
    if not selected <= TASKS.keys() or tokenizer is None:
        raise ValueError("readable traffic requires the pinned GLM-5.3 tokenizer.json")
    data = tokenizer.read_bytes()
    if hashlib.sha256(data).hexdigest() != TOKENIZER:
        raise ValueError("prompt tokenizer differs from the pinned GLM-5.3 vocabulary")
    from tokenizers import Tokenizer

    model = Tokenizer.from_str(data.decode())

    def encode(name: str, tokens: Sequence[int]) -> list[int]:
        if name not in selected:
            raise ValueError(f"unconfigured prompt profile {name}")
        render, length = TASKS[name]
        text, answer = render(tokens)
        ids = model.encode(text, add_special_tokens=False).ids
        completed = model.encode(text + " " + answer, add_special_tokens=False).ids
        if len(ids) != len(tokens) or completed[:-length] != ids or any(t >= 154820 for t in completed):
            raise ValueError(f"{name} prompt or answer violates its token contract")
        return ids

    return encode
