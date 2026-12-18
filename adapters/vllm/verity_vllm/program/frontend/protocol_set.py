"""The protocol-set grammar: the protocols a run can enable, each ``name:scheme``, and the set a row runs by default."""
from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

__all__ = ["DEFAULT_ROW_PROTOCOLS", "PROTOCOLS", "RETIRED", "parse_protocols", "retired"]

#: The protocols a run can enable, each with its adapter module in `verity_vllm.protocols`, in install order, innermost
#: first: SPOT commits what the model computed.
PROTOCOLS = {"sampled-proofs": "spot"}
#: The protocols a run once enabled, each (name, why), refused by name (`retired`).
RETIRED = (("pouw", "the first stage is deleted; useful work is Pearl+'s, attached by its declared name"),)


def retired(name: str) -> str | None:
    """Why the protocol ``name`` is refused by name (`RETIRED`), or None."""
    return dict(RETIRED).get(name)
#: The set a row runs when its target declares none: SPOT alone, the Commit under its committer's scheme
#: (rows-sha512 by default, `pipeline.commit --commit-scheme`).
DEFAULT_ROW_PROTOCOLS = ("sampled-proofs:rows-sha512",)
_SCHEME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/+-]*")


def parse_protocols(value: str | Mapping[str, str] | Any | None) -> tuple[str, ...]:
    """A protocol set in its one spelling: ``name:scheme`` entries, one per protocol, in `PROTOCOLS` order.

    ``value`` is None, ``""`` or ``"none"`` (the empty set), a comma-separated string, an iterable of entries, or a mapping
    ``{name: scheme}``.  Refuses (ValueError) a retired protocol by name (`RETIRED`), an unknown protocol, an entry without a scheme, a malformed scheme and two
    entries of one protocol.  Whether a scheme is registered is the protocol package's to say
    (`verity_vllm.protocols.refusals`)."""
    if value is None or (isinstance(value, str) and value.strip() in ("", "none")):
        return ()
    if isinstance(value, Mapping):
        items = [f"{k}:{v}" for k, v in value.items()]
    elif isinstance(value, str):
        items = [x.strip() for x in value.split(",")]
    else:
        items = [str(x).strip() for x in value]
    got: dict[str, str] = {}
    for item in items:
        name, sep, scheme = item.partition(":")
        if why := retired(name):
            raise ValueError(f"protocol entry {item!r}: {why}")
        if name not in PROTOCOLS:
            raise ValueError(f"protocol entry {item!r}: unknown protocol {name!r} (known: {', '.join(PROTOCOLS)})")
        if not sep or not _SCHEME.fullmatch(scheme):
            raise ValueError(f"protocol entry {item!r}: expected {name}:<scheme>, the scheme a name its protocol registers")
        if name in got:
            raise ValueError(f"protocol {name!r} is enabled twice ({got[name]!r} and {scheme!r}); a run enables one scheme per protocol")
        got[name] = scheme
    return tuple(f"{n}:{got[n]}" for n in PROTOCOLS if n in got)
