"""The hardware a measurement or a build is on, read from the data sheets (`calibration/hardware`, through
`verity.site.device`) by the name nvidia-smi gives a card, and from the run's machine's record, which
`research run --on` copies into the run."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any

from verity_config.settings import of

from verity_measure.result import gpus

S = of(__file__)


def cards_directory() -> Path:
    return Path(__file__).resolve().parents[3] / "calibration/hardware/cards"


def nodes_directory() -> Path:
    return cards_directory().parent / "nodes"


def _gpu_cards(directory: Path) -> list[dict]:
    from verity.site.device import load_card, skus

    return [load_card(sku, directory=directory) for sku in skus("gpu", directory=directory)]


def card_record(name: str, *, directory: Path | None = None) -> dict:
    """The card record in ``directory`` (`cards_directory` by default) whose ``driver`` has ``name``, the name nvidia-smi
    gives the card (a stamp's `card`), exactly (`verity.site.device.gpu_card_reporting`); refused, naming what to add, unless
    exactly one record holds it and has a ``short``, the card's name in a measurement's member."""

    from verity.site.device import gpu_card_reporting

    directory = directory or cards_directory()
    try:
        card = gpu_card_reporting(name, directory=directory)
    except KeyError as e:
        raise SystemExit(f"{e.args[0]}, and give it a `short`, the card's name in a measurement's member") from None
    if not card.get("short"):
        raise SystemExit(f"card record {card['sku']!r} under {directory} has {name!r} in `driver` and no `short`: give it "
                         "one, the card's name in a measurement's member")
    return card


def card_short(name: str, *, directory: Path | None = None) -> str:
    """The ``short`` of `card_record`'s record for ``name``."""
    return card_record(name, directory=directory)["short"]


def card_sku(name: str, *, directory: Path | None = None) -> str:
    """The ``sku`` of `card_record`'s record for ``name``: its file's name in ``directory``."""
    return card_record(name, directory=directory)["sku"]


def card_nodes(sku: str, *, directory: Path | None = None, cards: Path | None = None) -> list[str]:
    """The node files' kinds in ``directory`` (`nodes_directory` by default) whose ``device.sku`` is ``sku``."""
    from verity.site.device import load_node, node_kinds

    cards = cards or cards_directory()
    directory = directory or nodes_directory()
    return [k for k in node_kinds(directory=directory)
            if load_node(k, directory=directory, cards_directory=cards)["device"]["sku"] == sku]


def session_node(name: str | None, slot: str | int, *, kind: str | None = None, directory: Path | None = None,
                 cards: Path | None = None) -> str:
    """The node a PoUB session registers, ``local/<kind>/<slot>``: ``kind`` where given, else the one node file carrying
    the card nvidia-smi names ``name``, else that card's ``sku`` where none does, and ``cpu`` for a session with no card
    (``name`` None); refused, naming the files, where several node files carry the card."""
    if kind is not None:
        return f"local/{kind}/{slot}"
    if name is None:
        return f"local/cpu/{slot}"
    sku = card_sku(name, directory=cards)
    nodes = card_nodes(sku, directory=directory, cards=cards)
    if len(nodes) > 1:
        raise SystemExit(f"the node files {', '.join(nodes)} all carry {sku}, the card here: name the session's node "
                         "with --node")
    return f"local/{nodes[0] if nodes else sku}/{slot}"


def card() -> str | None:
    """The name nvidia-smi gives the GPUs the process may use (`result.gpus`), None on a host with none; refused where
    they are of more than one card."""
    names = sorted(set(gpus()[0]))
    if len(names) > 1:
        raise SystemExit(f"the GPUs here are of several cards ({', '.join(names)}): lease those of one")
    return names[0] if names else None


def run_card_sku(*, directory: Path | None = None) -> str:
    """The ``sku`` of the card the run is on: `card_sku` of `card`; refused by name on a host with no GPU."""
    name = card()
    if name is None:
        raise SystemExit("no GPU here, so no card the run is on: run it on its GPU, or name the card's sku")
    return card_sku(name, directory=directory)


def card_arch(name: str | None = None, *, sku: str | None = None, directory: Path | None = None) -> str:
    """The ``arch`` of `card_record`'s record for ``name``, or, for a build on a machine with no card, of the record
    ``sku`` (its file's name in ``directory``): the target (``sm_90a``) machine code is built for."""
    from verity.site.device import load_card

    if (name is None) == (sku is None):
        raise TypeError("card_arch takes the name nvidia-smi gives a card or a card file's sku, one of them")
    if sku is None:
        return card_record(name, directory=directory)["arch"]
    directory = directory or cards_directory()
    try:
        card = load_card(sku, directory=directory)
    except KeyError as e:
        raise SystemExit(e.args[0]) from None
    if card["kind"] != "gpu" or not card.get("arch"):
        raise SystemExit(f"card {sku!r} ({directory}/{sku}.toml) is no build target: it needs kind \"gpu\" and an `arch`")
    return card["arch"]


def _gencode(arch: str) -> str:
    from verity.site.device import load_architecture

    found = load_architecture(arch, directory=cards_directory().parent / "architectures")
    return f"arch={found['virtual']},code={found['name']}"


def arch_gencode(arch: str) -> str:
    """nvcc's ``-gencode`` value for the target ``arch`` (``sm_90a``): ``arch=<virtual>,code=<name>`` of its architecture
    file (`verity.site.device.load_architecture`, in the architectures beside the cards); refused by name where none states it."""
    try:
        return _gencode(arch)
    except KeyError as e:
        raise SystemExit(f"target {arch!r}: {e.args[0]}") from None


def card_gencode(name: str | None = None, *, sku: str | None = None, directory: Path | None = None) -> str:
    """`arch_gencode` of the card `card_arch` finds for ``name`` or ``sku``; refused by the card's name where no
    architecture file states its ``arch``."""
    try:
        return _gencode(card_arch(name, sku=sku, directory=directory))
    except KeyError as e:
        raise SystemExit(f"{f'card {sku!r}' if sku else f'the card nvidia-smi names {name!r}'}: {e.args[0]}") from None


def machine_arch(*, directory: Path | None = None) -> str:
    """The ``arch`` of the run's machine's card: `machine_properties()`'s ``card``, a card record's name in ``directory``,
    with no card needed; refused by name where it is unread."""
    from verity.site.device import load_card

    card = machine_properties()["card"]["value"]
    if card == "unread":
        raise SystemExit(f"machine {S.RESEARCH_MACHINE!r}: its [properties] have card unread: read it there")
    return load_card(card, directory=directory or cards_directory())["arch"]


def _text(v: Any) -> bool:
    return isinstance(v, str) and v != ""


def _count(v: Any) -> bool:
    return type(v) is int and v > 0


def _texts(v: Any, *keys: str) -> bool:
    return isinstance(v, dict) and all(_text(v.get(k)) for k in keys)


#: a machine record's `[properties]`, each field with the check its value passes unless it is ``"unread"``
MACHINE_PROPERTIES: dict[str, Any] = {
    "kind": _text, "card": _text, "cards": lambda v: type(v) is int and v >= 0, "cpus": _count, "threads_per_core": _count,
    "numa": lambda v: isinstance(v, list) and all(
        isinstance(e, dict) and set(e) == {"card", "node", "cpus"} and type(e["card"]) is int and type(e["node"]) is int
        and _text(e["cpus"]) for e in v),
    "toolkit": lambda v: v == "none" or _texts(v, "directory", "version", "loader") and isinstance(v.get("others", []), list)
    and all(_texts(o, "directory", "version") for o in v.get("others", [])),
    "compiler": lambda v: type(v) is bool, "profiler": lambda v: v in ("allowed", "needs-root", "refused"),
    "clock_lock": lambda v: type(v) is bool, "root": lambda v: type(v) is bool, "lease": _text,
    "launcher": lambda v: _texts(v, "start") and isinstance(v.get("sets"), list) and all(_text(s) for s in v["sets"]),
    "python": _text, "job_cap_minutes": lambda v: v == "none" or _count(v)}


def machine_properties(name: str | None = None, *, directory: Path | None = None) -> dict:
    """The `[properties]` of machine `name`'s record, ``directory/<name>.toml`` (the notes' `machines.d`), as written: each
    field of `MACHINE_PROPERTIES` ``{ value, read }``, `read` the command that read `value`, and `value` ``"unread"`` or one
    its check takes: a `toolkit` is ``{ directory, version, loader }`` (`others`: more ``{ directory, version }``) or
    ``"none"``, `numa` a list of ``{ card, node, cpus }``, `launcher` ``{ start, sets }``, `profiler` ``"allowed"``,
    ``"needs-root"`` or ``"refused"``, `job_cap_minutes` minutes or ``"none"``; `cards` 0 for a machine with no card, which
    then names none (`card` ``"none"`` or ``"unread"``, `numa` empty). Refused by name otherwise.
    Unnamed, the machine is ``$RESEARCH_MACHINE`` and the directory ``$RESEARCH_RUN_DIR/inputs``, where `research run --on`
    puts the copy; a run with no ``RESEARCH_MACHINE`` (a local one) is refused."""
    run_copy = directory is None
    if name is None:
        if not S.is_set("RESEARCH_MACHINE"):
            raise SystemExit("no machine named: RESEARCH_MACHINE is unset, which `research run --on` sets; outside such a run, "
                             "name the machine and the directory of its record")
        name = S.RESEARCH_MACHINE
    path = (Path(S.RESEARCH_RUN_DIR) / "inputs" if run_copy else directory) / f"{name}.toml"

    def refuse(why: str) -> SystemExit:
        return SystemExit(f"machine {name!r}: {path} {why}")

    if run_copy and not path.is_file():
        raise refuse("is not there: the launch copies a machine's [properties] into the run only where its record has the table")
    try:
        table = tomllib.loads(path.read_text()).get("properties")
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise refuse(f"is unreadable ({type(e).__name__}: {e})") from None
    if not isinstance(table, dict):
        raise refuse("has no [properties] table")
    if missing := sorted(MACHINE_PROPERTIES.keys() - table.keys()):
        raise refuse(f"lacks {', '.join(missing)} in [properties]: give each {{ value, read }}, value \"unread\" if not read")
    if extra := sorted(table.keys() - MACHINE_PROPERTIES.keys()):
        raise refuse(f"has {', '.join(extra)} in [properties], which are none of {', '.join(MACHINE_PROPERTIES)}")
    for field_, check in MACHINE_PROPERTIES.items():
        entry = table[field_]
        if not isinstance(entry, dict) or set(entry) != {"value", "read"} or not _text(entry["read"]):
            raise refuse(f"gives {field_} as {entry!r}, not {{ value, read }} with read the command that read it")
        if entry["value"] != "unread" and not check(entry["value"]):
            raise refuse(f"gives {field_} the value {entry['value']!r}, which its check refuses (machine_properties' docstring)")
    if table["cards"]["value"] == 0:
        if (card := table["card"]["value"]) not in ("none", "unread"):
            raise refuse(f"gives cards 0 and yet names the card {card!r}: a machine with no card gives card \"none\"")
        if isinstance(numa := table["numa"]["value"], list) and numa:
            raise refuse(f"gives cards 0 and yet places cards {[e['card'] for e in numa]} in numa: a machine with no card "
                         "gives numa []")
    return table


class NotListed(SystemExit):
    """The run's machine's `[properties]` are read and list no CUDA toolkit at the version asked for."""


def toolkit(version: str) -> str:
    """The directory of CUDA toolkit `version` (major.minor, as a machine's `[properties]` write it): ``$CUDA_HOME`` where it
    is set and its ``version.json``, where it has one, is that version; else the one the run's machine's properties
    (`machine_properties()`) list at exactly that version, the version asked for and not the first listed. Refused by name
    otherwise, as `NotListed` where the properties list none, and where ``$CUDA_HOME``'s ``version.json`` gives no
    ``cuda.version``."""
    if home := S.get("CUDA_HOME"):
        if not (said_in := Path(home) / "version.json").is_file():
            return home
        try:
            said = json.loads(said_in.read_text())["cuda"]["version"]
        except (ValueError, KeyError, TypeError) as e:
            raise SystemExit(f"CUDA_HOME={home}: {said_in} gives no cuda.version ({type(e).__name__}: {e})") from None
        if said == version or said.startswith(f"{version}."):
            return home
    try:
        found = machine_properties()["toolkit"]["value"]
    except SystemExit as e:
        raise SystemExit(f"no CUDA toolkit {version}: set CUDA_HOME to its directory, or run on a machine `research run --on` "
                         f"names: {e}") from None
    name = S.RESEARCH_MACHINE
    if found == "unread":
        raise SystemExit(f"machine {name!r}: its [properties] have toolkit unread: read it there, or set CUDA_HOME")
    listed = [] if found == "none" else [found, *found.get("others", [])]
    at = [t["directory"] for t in listed if t["version"] == version]
    if not at:
        raise NotListed(f"machine {name!r}: its [properties] list no CUDA toolkit {version} under toolkit (they list "
                        f"{', '.join(t['version'] for t in listed) or 'none'}): set CUDA_HOME")
    return at[0]


def machine_toolkit() -> str:
    """The directory of the CUDA toolkit the run's machine's properties (`machine_properties()`) list first, its
    default; refused by name where they list none or it is unread."""
    found = machine_properties()["toolkit"]["value"]
    name = S.RESEARCH_MACHINE
    if found in ("unread", "none"):
        raise SystemExit(f"machine {name!r}: its [properties] have toolkit {found}: set CUDA_HOME")
    return found["directory"]


# ---- the paired ratio --------------------------------------------------------------------------------------------------------
