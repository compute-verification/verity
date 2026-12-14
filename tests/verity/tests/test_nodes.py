"""The node files: every number an entry under the cards' rules, each naming a GPU card and a host card and no
machine, address or provider. Every memory leaf states the most its bytes are read back at, a ceiling, which
`leaves` gives in whole bits a second beside the rate that bounds a tier's leaves together. `ways_out`
gives a node's ways out: its interfaces, each with its line rate or with none where it reads none, and its storage
path, at the rate that bounds its disks together. A node whose file states its host's DRAM and disks and an interface
gives a log accepted for `remote` against the auditor the card files give; a file without them gives no entry. Every
entry holds a link for each way out, none of which a network attester splits. The storage path's link and that of an interface
that reads no line rate say why (`Link.unmediated`), so no node's site is mediated; an interface with a rate says
nothing, so `onsite` refuses the eight-card node by `uncertified`, with a network attester standing in front of the
node or without one, and takes the H100 and H200 nodes once a challenger reaches the host. An auditor's device's time base card
gives the host's clock drift, a premise or the auditor's figure by its mark, and a number marked `premise` never
becomes `Auditor.drift`."""

from __future__ import annotations

import math
import re
import shutil
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from verity.errors import InvalidArtifact
from verity.hardware import device as S
from verity.hardware.device import (MARKS, OUTSIDE, SCHEMES, TIERS, Auditor, ClockPremise, HostFigures, Link, Loc, Malformed,
                           Sheet, auditor_host, clock_drift, node_figures)
from verity.protocols.registration.verifier.site_log import (NO_LINE_RATE, STORAGE_PATH, Entry, Refused, Registration,
                                                             check, of_log, refusal)

CARD_FILES = Path(__file__).resolve().parents[3] / "calibration/hardware/cards"
NODE_FILES = Path(__file__).resolve().parents[3] / "calibration/hardware/nodes"
HOST = "host0"
"""The id a test registers a node's host under: a node file names none."""
CHALLENGER = "challenger0"
SCHEME = SCHEMES[0]
ATTESTER = ("attester0", "dummy-attester0-key", SCHEME)
"""A network attester's id, key and the key's scheme, as whoever registers a node gives them: a node file names
none of them."""
READ = [kind for kind in S.node_kinds(directory=NODE_FILES)
        if {"dram", "disk"} <= {leaf["tier"] for leaf in S.load_node(kind, directory=NODE_FILES, cards_directory=CARD_FILES).get("memory", {}).values()}]
"""The nodes whose file states the host's DRAM and a disk: the ones an entry can be built of."""
WIRED = [kind for kind in READ if any(way.split and way.bw for way in S.ways_out(S.load_node(kind, directory=NODE_FILES, cards_directory=CARD_FILES), "host0", cards_directory=CARD_FILES))]
"""Those with an interface that states a line rate: the ones a network attester can be registered in front of."""
ART = re.compile(r"\bart:[0-9a-f]{12}")
NAMED = re.compile(r"\bvy-[a-z0-9-]+|\bcomputeinstance-\w+|\b(?:\d{1,3}\.){3}\d{1,3}\b|\b(?:nebius|runpod)\b", re.I)
"""What a node file never holds: a machine's name or instance id, an address, or a provider's name. A machine's name
is matched by the prefix every one of the team's machines carries, and a provider by the names of the two that host
them."""


def entries(table: dict, at: str = "") -> dict[str, dict]:
    """Every number entry of a node file, by its dotted key."""
    out = {}
    for key, item in table.items():
        if isinstance(item, dict) and "value" in item:
            out[at + key] = item
        elif isinstance(item, dict):
            out |= entries(item, f"{at}{key}.")
    return out


def auditor(kind: str, **keys: str) -> Auditor:
    """The auditor whose data sheets are the GPU card files', with these keys of its own devices, each of `SCHEME`,
    and its figures for node `kind` registered as `HOST`, which `node_figures` reads from the node's files."""
    node = S.load_node(kind, directory=NODE_FILES, cards_directory=CARD_FILES)
    memory, host = node_figures(node, S.load_card(node["host"]["sku"], directory=CARD_FILES), HOST, ways=S.ways_out(node, HOST, cards_directory=CARD_FILES),
                                leaves=S.leaves(node, HOST, cards_directory=CARD_FILES))
    return Auditor.of_files((S.load_card(sku, directory=CARD_FILES) for sku in S.skus("gpu", directory=CARD_FILES)), keys={i: (k, SCHEME) for i, k in keys.items()},
                            memory=memory, hosts=[(HOST, host)])


def log_of(kind: str, composite: str, attester: tuple[str, str, str] | None = None,
           directory: Path = NODE_FILES) -> Registration:
    """The composite's log of one entry, the node's, with this network attester standing in front of the node."""
    node = S.load_node(kind, directory=directory, cards_directory=CARD_FILES)
    log = Registration(composite)
    return log.append(log.node_entry(node, S.load_card(node["device"]["sku"], directory=CARD_FILES), HOST, attester=attester,
                                     host_card=S.load_card(node["host"]["sku"], directory=CARD_FILES), ways=S.ways_out(node, HOST, cards_directory=CARD_FILES),
                                     leaves=S.leaves(node, HOST, cards_directory=CARD_FILES)))


def reached(entry: Entry) -> Entry:
    """`entry` with a memory attester of the auditor's linked to the host."""
    return replace(entry, locs=(*entry.locs, Loc(CHALLENGER, "challenger", "site", "auditor", key="dummy-key",
                                                         scheme=SCHEME)),
                   links=(*entry.links, Link(f"{CHALLENGER}-link", (CHALLENGER, HOST), 1, 1)))


def test_the_nodes_we_run() -> None:
    """Each states its host's DRAM and disks, so the acceptance tests below hold each one's log. Each states one
    interface: the eight-card node's reads a line rate, and the H100 and H200 nodes' read none."""
    assert S.node_kinds(directory=NODE_FILES) == READ == ["h100-sxm-80gb-x1", "h200-sxm-141gb-x1", "rtx-pro-6000-server-x8"]
    assert WIRED == ["rtx-pro-6000-server-x8"]
    assert all(list(S.load_node(kind, directory=NODE_FILES, cards_directory=CARD_FILES)["interface"]) == ["eth0"] for kind in READ)


@pytest.mark.parametrize("kind", S.node_kinds(directory=NODE_FILES))
def test_a_node_file_states_what_no_card_does(kind: str) -> None:
    """Its kind is its card and count; it names a GPU card and a host card; and its only numbers are the count, each
    memory leaf's bytes, in bytes and whole, under a tier of the host's own, with the leaf's read rate, and the line
    rate, in bits a second, of each interface that reads one. An interface that reads none states its driver and the
    read, and no number. The storage path is stated once, naming every disk leaf, each a network disk on both nodes,
    with no rate of its own. A leaf, an interface and the storage path share no name, since each is registered as
    `host/NAME`."""
    node = S.load_node(kind, directory=NODE_FILES, cards_directory=CARD_FILES)
    device, count = node["device"], S.number(node["device"]["count"])
    assert kind == f"{device['sku']}-x{count}" and count >= 1
    assert S.load_card(device["sku"], directory=CARD_FILES)["kind"] == "gpu" and S.load_card(node["host"]["sku"], directory=CARD_FILES)["kind"] == "host"
    assert set(node) <= {"node", "name", "device", "host", "memory", "interface", "storage"}
    leaves, ports = node.get("memory", {}), node.get("interface", {})
    rated = [name for name, port in ports.items() if "rate" in port]
    assert sorted(entries(node)) == sorted(["device.count", *(f"memory.{name}.{key}" for name in leaves
                                                              for key in ("bytes", "rate")),
                                            *(f"interface.{name}.rate" for name in rated)])
    for name, leaf in leaves.items():
        assert sorted(leaf) == ["bytes", "rate", "tier"] and leaf["tier"] in set(TIERS) - {"hbm"}, name
        assert leaf["bytes"]["unit"] == "B" and S.number(leaf["bytes"]) > 0, name
    for name, port in ports.items():
        if name in rated:
            assert sorted(port) == ["rate"] and port["rate"]["unit"] == "bit/s" and S.number(port["rate"]) > 0, name
        else:
            assert sorted(port) == ["driver", "source"] and port["driver"].strip() and ART.search(port["source"]), name
    path = node["storage"]
    assert sorted(path) == ["leaves", "source"] and ART.search(path["source"])
    assert path["leaves"] == [name for name, leaf in leaves.items() if leaf["tier"] == "disk"]
    names = (*leaves, *ports, S.STORAGE)
    assert len(set(names)) == len(names) and not any(re.fullmatch(r"gpu\d+", name) for name in names)


@pytest.mark.parametrize("kind", S.node_kinds(directory=NODE_FILES))
def test_every_number_is_sourced_as_a_cards_is(kind: str) -> None:
    """The cards' rules: a mark and a source on every number, evidence cited by its `art:` id, never by a run id, and
    a measurement citing the record of what measured it."""
    numbers = entries(S.load_node(kind, directory=NODE_FILES, cards_directory=CARD_FILES))
    assert all(e["mark"] in MARKS and e["source"].strip() for e in numbers.values())
    text = (NODE_FILES / f"{kind}.toml").read_text(encoding="utf-8")
    assert not re.findall(r"\br\d{8}-\d{6}-[0-9a-f]{4}\b", text), \
        "cite the run's record (`research data show RUN`: outputs.run_record) as art:<12 hex>"
    uncited = sorted(key for key, e in numbers.items() if e["mark"] == "measurement" and not ART.search(e["source"]))
    assert not uncited, (f"{kind}: marked `measurement` with no record cited: {uncited}; add the record of the run "
                         "or the read that measured each to its source as art:<12 hex>, or leave the leaf out until "
                         "one reads it")


@pytest.mark.parametrize("kind", S.node_kinds(directory=NODE_FILES))
def test_a_node_file_names_no_machine_address_or_provider(kind: str) -> None:
    """The node files are public, and a kind of node is not a machine: a file says "a VM of this kind" and
    "the node", and cites what read it by its `art:` id."""
    text = (NODE_FILES / f"{kind}.toml").read_text(encoding="utf-8")
    assert not NAMED.findall(text), (f"{kind}.toml names {sorted(set(NAMED.findall(text)))}; name the node by its "
                                     "kind and the read by its art:<12 hex>, and leave the machine, its address and "
                                     "its provider out")


@pytest.mark.parametrize("text", ["read on vy-example-9", "computeinstance-e00example", "ssh 192.0.2.7", "a Nebius VM"])
def test_what_a_node_file_never_holds_is_matched(text: str) -> None:
    assert NAMED.search(text)


@pytest.mark.parametrize("kind", READ)
def test_remote_accepts_a_nodes_log(kind: str) -> None:
    """The site holds the node's count of devices, each naming the sheet its card file gives and holding that sheet's
    device memory, whole, and the host's leaves at the file's bytes, by tier. Its links are the file's ways out, each
    from the host to the outside at its rate in bits a second: an interface at the line rate its table states, or at
    none, saying so, where it reads none, then the storage path at the rate that bounds the node's disks together,
    saying it is the storage path. They are boundary links, none of them certified, and neither site is mediated."""
    node = S.load_node(kind, directory=NODE_FILES, cards_directory=CARD_FILES)
    sheet = Sheet.of_file(S.load_card(node["device"]["sku"], directory=CARD_FILES))
    count, leaves = int(S.number(node["device"]["count"])), node.get("memory", {}).values()
    site = check(log_of(kind, "remote"), auditor(kind))
    assert site.units == tuple(f"{HOST}/gpu{i}" for i in range(count))
    assert all(site.sheet(d) == sheet and site.held(d) == sheet.mem for d in site.units)
    assert site.tiers(HOST) == {"hbm": count * sheet.mem} | {
        tier: sum(int(S.number(leaf["bytes"])) for leaf in leaves if leaf["tier"] == tier) for tier in ("dram", "disk")}
    ports = [Link(f"{HOST}/{name}", (HOST, OUTSIDE), math.ceil(S.number(port["rate"])), 0) if "rate" in port
             else Link(f"{HOST}/{name}", (HOST, OUTSIDE), None, 0, NO_LINE_RATE)
             for name, port in node["interface"].items()]
    path = Link(f"{HOST}/storage", (HOST, OUTSIDE), S.leaves(node, HOST, cards_directory=CARD_FILES)[1]["disk"], 0, STORAGE_PATH)
    assert site.links == (*ports, path) and len(ports) == 1
    assert site.boundary(HOST) == list(site.links) and not any(site.certified(k) for k in site.links)
    assert not site.mediated


@pytest.mark.parametrize("kind", sorted(set(READ) - set(WIRED)))
def test_a_node_whose_interface_reads_no_rate_says_why_no_attester_splits_it(kind: str) -> None:
    """The H100 and H200 nodes' one interface reads no line rate, so its link states no capacity and says so, and the storage
    path's link says it is the storage path. Each says why no certifier splits it, so `onsite` refuses neither: it
    refuses the node by `challenger-reach` alone, and accepts it once a challenger reaches the host, with a site that
    is not mediated. A network attester named on the node is refused under either composite: its links would have
    no rate."""
    assert [way.bw for way in S.ways_out(S.load_node(kind, directory=NODE_FILES, cards_directory=CARD_FILES), HOST, cards_directory=CARD_FILES) if way.split] == [None]
    entry = log_of(kind, "onsite").entries[0]
    assert [(k.id, k.beta, k.unmediated) for k in entry.links] == [
        (f"{HOST}/eth0", None, NO_LINE_RATE), (f"{HOST}/storage", 5_293_292_307_696, STORAGE_PATH)]
    keys = auditor(kind, **{CHALLENGER: "dummy-key"})
    assert refusal(Registration("onsite"), entry, keys) == "challenger-reach"
    assert not check(Registration("onsite", (reached(entry),)), keys).mediated
    for composite in ("remote", "onsite"):
        with pytest.raises(Malformed, match=rf"network attester '{ATTESTER[0]}': the interfaces \['{HOST}/eth0'\].*"
                                            "takes no attester"):
            log_of(kind, composite, ATTESTER)


@pytest.mark.parametrize("attester", [None, ATTESTER])
@pytest.mark.parametrize("kind", WIRED)
def test_onsite_refuses_a_nodes_own_ways_out(kind: str, attester: tuple[str, str] | None) -> None:
    """The node's interface is a boundary link that no attester splits and that says no reason, so `onsite` refuses
    the node by `uncertified`, naming it and not the storage path, which says why, before and once a challenger
    reaches the host, and with a network attester standing in front of the node as without one: the network attester's
    links are registered beside the node's own, which stay."""
    keys = {CHALLENGER: "dummy-key", **({} if attester is None else {attester[0]: attester[1]})}
    entry = log_of(kind, "onsite", attester).entries[0]
    bare = [f"{HOST}/{name}" for name in S.load_node(kind, directory=NODE_FILES, cards_directory=CARD_FILES)["interface"]]
    for e in (entry, reached(entry)):
        with pytest.raises(Refused) as refused:
            check(Registration("onsite", (e,)), auditor(kind, **keys))
        assert refused.value.name == "uncertified"
        assert sorted(re.findall(rf"{HOST}/\w+", refused.value.detail)) == bare


@pytest.mark.parametrize("kind", WIRED)
def test_a_attester_links_to_one_host_and_the_outside(kind: str) -> None:
    """The stand-in's two links are the hardware description's shape of a certified way out, at the interfaces' rates summed: the
    storage path's rate is not in the sum, and no attester is at an end of its link. A network attester with its link to
    the outside missing, or linked to a second host, is refused by `kind`."""
    log = log_of(kind, "remote", ATTESTER)
    cert, entry = ATTESTER[0], log.entries[0]
    beta = sum(way.bw for way in S.ways_out(S.load_node(kind, directory=NODE_FILES, cards_directory=CARD_FILES), HOST, cards_directory=CARD_FILES) if way.split)
    assert entry.links[-2:] == (Link(f"{HOST}/{cert}", (HOST, cert), beta, 0),
                                Link(f"{cert}/{OUTSIDE}", (cert, OUTSIDE), beta, 0))
    assert check(log, auditor(kind, **{ATTESTER[0]: ATTESTER[1]})).far(cert) == [HOST, OUTSIDE]
    assert [k.id for k in entry.links if cert in k.ends] == [f"{HOST}/{cert}", f"{cert}/{OUTSIDE}"]
    blind = replace(entry, links=entry.links[:-1])
    second = replace(entry, locs=(*entry.locs, Loc("host1", "host", "site")),
                     links=(*entry.links, Link(f"host1/{cert}", ("host1", cert), beta, 0)))
    for e in (blind, second):
        assert refusal(Registration("remote"), e, auditor(kind, **{ATTESTER[0]: ATTESTER[1]})) == "kind"


@pytest.mark.parametrize("kind", WIRED)
def test_only_onsites_uncertified_refuses_a_host_with_a_bare_link_beside_its_attester(kind: str) -> None:
    """No rule of the hardware description refuses a host that has a bare link out beside a certified one: `remote` accepts the entry
    with both. `onsite` refuses it by `uncertified`. With a network attester named and the interface's bare link taken out,
    takes the eight-card node's entry, storage path and all, since that link says why no certifier splits it: a
    network attester on the interface does not mediate the disks, so the site is not mediated. Without the path's link too,
    it is. Either log is refused at its end by `inventory`: the auditor's figures list the ways the entry left out."""
    keys = {CHALLENGER: "dummy-key", **{ATTESTER[0]: ATTESTER[1]}}
    ports = [f"{HOST}/{name}" for name in S.load_node(kind, directory=NODE_FILES, cards_directory=CARD_FILES)["interface"]]
    site = check(log_of(kind, "remote", ATTESTER), auditor(kind, **keys))
    assert [(k.id, site.certified(k)) for k in site.boundary(HOST)] == [
        *((port, False) for port in ports), (f"{HOST}/storage", False), (f"{HOST}/{ATTESTER[0]}", True)]
    entry = reached(log_of(kind, "onsite", ATTESTER).entries[0])
    assert refusal(Registration("onsite"), entry, auditor(kind, **keys)) == "uncertified"
    stored = replace(entry, links=tuple(k for k in entry.links if k.id not in ports))
    certified = replace(entry, links=tuple(k for k in entry.links if OUTSIDE not in k.ends or ATTESTER[0] in k.ends))
    for e, mediated in ((stored, False), (certified, True)):
        assert refusal(Registration("onsite"), e, auditor(kind, **keys)) is None
        assert of_log([e]).mediated is mediated
        with pytest.raises(Refused) as refused:
            check(Registration("onsite", (e,)), auditor(kind, **keys))
        assert (refused.value.name, refused.value.entry) == ("inventory", 1) and ports[0] in refused.value.detail


@pytest.mark.parametrize("kind", WIRED)
@pytest.mark.parametrize("held", [{}, {ATTESTER[0]: "dummy-another-key"}, {"attester1": ATTESTER[1]}])
def test_a_attesters_key_is_the_one_the_auditor_holds_for_its_id(kind: str, held: dict[str, str]) -> None:
    """An auditor that holds no key for the network attester's id, another key for it, or the key under another id
    refuses the entry by `owner`; with the caller's key under the caller's id it is accepted."""
    log = log_of(kind, "remote", ATTESTER)
    with pytest.raises(Refused) as refused:
        check(log, auditor(kind, **held))
    assert refused.value.name == "owner" and ATTESTER[0] in refused.value.detail
    assert check(log, auditor(kind, **{ATTESTER[0]: ATTESTER[1]})).registered(ATTESTER[0])


def test_the_quoted_bytes() -> None:
    """Each node's tiers, so a changed entry is a changed number here."""
    assert check(log_of("rtx-pro-6000-server-x8", "remote"), auditor("rtx-pro-6000-server-x8")).tiers(HOST) == {
        "hbm": 8 * 103_079_215_104, "dram": 1_872_605_741_056, "disk": 274_877_906_944 + 1_048_576 + 5_991_479_377_920}
    assert check(log_of("h200-sxm-141gb-x1", "remote"), auditor("h200-sxm-141gb-x1")).tiers(HOST) == {
        "hbm": 154_618_822_656, "dram": 214_748_364_800, "disk": 274_877_906_944 + 1_048_576 + 499_289_948_160}


def test_the_quoted_rates() -> None:
    """Each node's links out, in bits a second: the eight-card node's one interface at 400 Gbit/s and its storage path
    at the 5,584,738,461,544 bit/s that bound its disks together, and the H200 node's interface at none, since it
    reads no rate, and its storage path at 5,293,292,307,696 bit/s. The storage paths and the interface that reads no
    rate say why no attester splits them."""
    assert check(log_of("rtx-pro-6000-server-x8", "remote"), auditor("rtx-pro-6000-server-x8")).links == (
        Link(f"{HOST}/eth0", (HOST, OUTSIDE), 400_000_000_000, 0),
        Link(f"{HOST}/storage", (HOST, OUTSIDE), 5_584_738_461_544, 0, "storage path"))
    assert check(log_of("h200-sxm-141gb-x1", "remote"), auditor("h200-sxm-141gb-x1")).links == (
        Link(f"{HOST}/eth0", (HOST, OUTSIDE), None, 0, "no line rate stated"),
        Link(f"{HOST}/storage", (HOST, OUTSIDE), 5_293_292_307_696, 0, "storage path"))


def test_the_quoted_host_figures() -> None:
    """Each node's host figures as `node_figures` reads them, so a changed card or node file is a changed number
    here: the host's on-chip state, eight times its host card's `store.chip` in bytes; its cards; each tier's shared
    rate, the leaves' together; and its ways out at their rates. The node's entry states the same, which its check
    holds it to."""
    def figures(kind: str) -> HostFigures:
        node = S.load_node(kind, directory=NODE_FILES, cards_directory=CARD_FILES)
        return node_figures(node, S.load_card(node["host"]["sku"], directory=CARD_FILES), HOST, ways=S.ways_out(node, HOST, cards_directory=CARD_FILES),
                            leaves=S.leaves(node, HOST, cards_directory=CARD_FILES))[1]

    assert figures("rtx-pro-6000-server-x8") == HostFigures(
        8_002_732_032, (("rtx-pro-6000-server", 8),), (("dram", 9_011_200_000_000), ("disk", 5_584_738_461_544)),
        ((f"{HOST}/eth0", 400_000_000_000), (f"{HOST}/storage", 5_584_738_461_544)))
    assert figures("h200-sxm-141gb-x1") == HostFigures(
        3_519_021_056, (("h200-sxm-141gb", 1),), (("dram", 4_915_200_000_000), ("disk", 5_293_292_307_696)),
        ((f"{HOST}/eth0", None), (f"{HOST}/storage", 5_293_292_307_696)))
    for kind in READ:
        node = S.load_node(kind, directory=NODE_FILES, cards_directory=CARD_FILES)
        host = next(x for x in log_of(kind, "remote").entries[0].locs if x.id == HOST)
        assert (host.chip, host.shared) == (figures(kind).chip, figures(kind).shared)
        assert host.chip == 8 * S.number(S.load_card(node["host"]["sku"], directory=CARD_FILES)["store"]["chip"])


def test_the_quoted_ways_out() -> None:
    """Each node's ways out as `ways_out` gives them, so a changed table is a changed line here: the interface,
    which a network attester may split, with its line rate in whole bits a second or with none, then the storage path, which
    none may, at the one rate for the node's disks together that `leaves` returns."""
    assert S.ways_out(S.load_node("rtx-pro-6000-server-x8", directory=NODE_FILES, cards_directory=CARD_FILES), HOST, cards_directory=CARD_FILES) == (
        S.Way(f"{HOST}/eth0", 400_000_000_000, True), S.Way(f"{HOST}/storage", 5_584_738_461_544, False))
    assert S.ways_out(S.load_node("h200-sxm-141gb-x1", directory=NODE_FILES, cards_directory=CARD_FILES), HOST, cards_directory=CARD_FILES) == (
        S.Way(f"{HOST}/eth0", None, True), S.Way(f"{HOST}/storage", 5_293_292_307_696, False))
    for kind in S.node_kinds(directory=NODE_FILES):
        node = S.load_node(kind, directory=NODE_FILES, cards_directory=CARD_FILES)
        assert S.ways_out(node, HOST, cards_directory=CARD_FILES)[-1].bw == S.leaves(node, HOST, cards_directory=CARD_FILES)[1]["disk"]
        assert "rate" not in node["storage"]


@pytest.mark.parametrize("kind", S.node_kinds(directory=NODE_FILES))
def test_every_leaf_states_a_ceiling_on_its_read(kind: str) -> None:
    """Every memory leaf of every node file states a rate in bytes a second, above 0 and marked `ceiling`: the hardware description's
    check of a leaf's rate refuses 0, and a measured rate or a limit somebody sets bounds nothing. The DRAM leaf's is
    its host card's `memory.bandwidth_max`, and a disk's is at most its host card's `disk.read_max`, the lanes every
    disk's bytes enter the server by."""
    node = S.load_node(kind, directory=NODE_FILES, cards_directory=CARD_FILES)
    host = S.load_card(node["host"]["sku"], directory=CARD_FILES)
    assert node["memory"]
    for name, leaf in node["memory"].items():
        rate = leaf["rate"]
        assert (rate["unit"], rate["mark"]) == ("B/s", "ceiling") and S.number(rate) > 0, name
        bound = host["memory"]["bandwidth_max"] if leaf["tier"] == "dram" else host["disk"]["read_max"]
        assert bound["mark"] == "ceiling" and S.number(rate) <= S.number(bound), name
        assert leaf["tier"] != "dram" or S.number(rate) == S.number(bound), name


def test_the_quoted_leaf_rates() -> None:
    """Each node's leaves as `leaves` gives them, in the file's order, and the rate of each tier's leaves
    together, in whole bits a second, so a changed entry is a changed number here. Each disk states its host's lanes:
    2 x (88 lanes at 32 GT/s and four USB ports at 5 GT/s) on the eight-card node's host, and 2 x (80 lanes at
    32 GT/s and a chipset link of 8 at 16 GT/s) on the H200 node's, less the coding, rounded up to a whole byte a
    second."""
    assert S.leaves(S.load_node("rtx-pro-6000-server-x8", directory=NODE_FILES, cards_directory=CARD_FILES), HOST, cards_directory=CARD_FILES) == ((
        S.Leaf(f"{HOST}/dram", "dram", 1_872_605_741_056, 9_011_200_000_000),
        S.Leaf(f"{HOST}/vda", "disk", 274_877_906_944, 5_584_738_461_544),
        S.Leaf(f"{HOST}/vdb", "disk", 1_048_576, 5_584_738_461_544),
        S.Leaf(f"{HOST}/vdc", "disk", 5_991_479_377_920, 5_584_738_461_544),
    ), {"dram": 9_011_200_000_000, "disk": 5_584_738_461_544})
    assert S.leaves(S.load_node("h200-sxm-141gb-x1", directory=NODE_FILES, cards_directory=CARD_FILES), HOST, cards_directory=CARD_FILES) == ((
        S.Leaf(f"{HOST}/dram", "dram", 214_748_364_800, 4_915_200_000_000),
        S.Leaf(f"{HOST}/vda", "disk", 274_877_906_944, 5_293_292_307_696),
        S.Leaf(f"{HOST}/vdb", "disk", 1_048_576, 5_293_292_307_696),
        S.Leaf(f"{HOST}/vdc", "disk", 499_289_948_160, 5_293_292_307_696),
    ), {"dram": 4_915_200_000_000, "disk": 5_293_292_307_696})
    assert 5_584_738_461_544 == 8 * math.ceil(2 * (88 * 32 + 4 * 5) * 10 ** 9 * 128 / 130 / 8)
    assert 5_293_292_307_696 == 8 * math.ceil(2 * (80 * 32 + 8 * 16) * 10 ** 9 * 128 / 130 / 8)


@pytest.mark.parametrize("kind", READ)
def test_the_leaves_are_the_ones_the_entry_registers(kind: str) -> None:
    """`leaves` and the hardware description's entry read one file: the same leaves under the host, by id, tier and bytes, in
    the same order, and each tier's rate is the host card's ceiling in bits."""
    node = S.load_node(kind, directory=NODE_FILES, cards_directory=CARD_FILES)
    each, together = S.leaves(node, HOST, cards_directory=CARD_FILES)
    site = check(log_of(kind, "remote"), auditor(kind))
    registered = [(loc.id, loc.tier, loc.bytes) for loc in site.locs if loc.kind == "memory" and loc.parent == HOST]
    assert [(leaf.id, leaf.tier, leaf.bytes) for leaf in each] == registered
    host = S.load_card(node["host"]["sku"], directory=CARD_FILES)
    assert together == {"dram": math.ceil(8 * S.number(host["memory"]["bandwidth_max"])),
                        "disk": math.ceil(8 * S.number(host["disk"]["read_max"]))}
    assert all(0 < leaf.bw <= together[leaf.tier] for leaf in each)


def test_a_ceiling_is_no_less_than_the_measured_rate() -> None:
    """Where a host card has a rate a run measured, the node's ceilings are at or above it: every disk leaf's rate
    and the disks' together are above the disks' measured read, which sums the disks, and the DRAM leaf's is above
    DRAM's measured read. The eight-card node has both on record."""
    seen = []
    for kind in S.node_kinds(directory=NODE_FILES):
        node = S.load_node(kind, directory=NODE_FILES, cards_directory=CARD_FILES)
        host = S.load_card(node["host"]["sku"], directory=CARD_FILES)
        each, together = S.leaves(node, HOST, cards_directory=CARD_FILES)
        for tier, (table, key) in {"dram": ("memory", "read"), "disk": ("disk", "read")}.items():
            measured = host.get(table, {}).get(key)
            if measured is None or measured["mark"] != "measurement":
                continue
            assert measured["unit"] == "B/s"
            bits = 8 * S.number(measured)
            assert 0 < bits <= together[tier] and all(bits <= leaf.bw for leaf in each if leaf.tier == tier), (kind, tier)
            seen.append((kind, tier))
    assert seen == [("rtx-pro-6000-server-x8", "dram"), ("rtx-pro-6000-server-x8", "disk")]


def test_an_unknown_node_names_the_nodes() -> None:
    with pytest.raises(KeyError, match="h200-sxm-141gb-x1.*rtx-pro-6000-server-x8"):
        S.load_node("rtx-pro-6000-server", directory=NODE_FILES, cards_directory=CARD_FILES)


def sheets(tmp_path: Path) -> tuple[Path, Path]:
    """The node files and the card files, copied to directories of their own."""
    there = tmp_path / "nodes", tmp_path / "cards"
    for source, copy in zip((NODE_FILES, CARD_FILES), there, strict=True):
        shutil.copytree(source, copy, ignore=shutil.ignore_patterns("*.py", "__pycache__"))
    return there


def test_a_copy_of_the_node_files_elsewhere_loads_as_they_do(tmp_path) -> None:
    """The node files and the cards copied to other directories, named as ``directory`` and ``cards_directory``, give
    the same kinds, tables, leaves and ways out as the default."""
    there, card_files = sheets(tmp_path)
    assert sorted(p.name for p in there.iterdir()) == [f"{kind}.toml" for kind in S.node_kinds(directory=NODE_FILES)]
    assert S.node_kinds(directory=there) == S.node_kinds(directory=NODE_FILES)
    for kind in S.node_kinds(directory=NODE_FILES):
        node = S.load_node(kind, directory=there, cards_directory=card_files)
        assert node == S.load_node(kind, directory=NODE_FILES, cards_directory=CARD_FILES)
        assert S.leaves(node, HOST, cards_directory=card_files) == S.leaves(node, HOST, cards_directory=CARD_FILES)
        assert S.ways_out(node, HOST, cards_directory=card_files) == S.ways_out(node, HOST, cards_directory=CARD_FILES)


def test_a_directory_without_the_sheet_names_itself(tmp_path) -> None:
    """A node file missing from the directory given is refused as one missing from the default is, naming that
    directory and the kinds in it; a card missing from the cards' directory given refuses the node file that names it
    and its leaves, and the leaves' refusal names that directory."""
    there, card_files = sheets(tmp_path)
    kind = "rtx-pro-6000-server-x8"
    (there / "h200-sxm-141gb-x1.toml").unlink()
    with pytest.raises(KeyError, match=re.escape(f"the nodes are ['h100-sxm-80gb-x1', '{kind}'] ({there}/<kind>.toml)")):
        S.load_node("h200-sxm-141gb-x1", directory=there, cards_directory=card_files)
    node = S.load_node(kind, directory=NODE_FILES, cards_directory=CARD_FILES)
    host = node["host"]["sku"]
    (card_files / f"{host}.toml").unlink()
    with pytest.raises(InvalidArtifact, match=re.escape(f"host.sku = '{host}'; name a host card, one of ['xeon-p")):
        S.load_node(kind, directory=there, cards_directory=card_files)
    for read in (S.leaves, S.ways_out):
        with pytest.raises(InvalidArtifact, match=re.escape(f"no card '{host}'") + ".*" + re.escape(f"({card_files}/")):
            read(node, HOST, cards_directory=card_files)


COUNT = 'count = { value = 2, unit = "card", mark = "measurement", source = "s (art:0123456789ab)" }'
DEVICE = f'[device]\nsku = "h200-sxm-141gb"\n{COUNT}\n'
HOST_TABLE = '[host]\nsku = "xeon-platinum-8468-2s"\n'


@pytest.mark.parametrize(("body", "refusal"), [
    (f'node = "y"\n{DEVICE}{HOST_TABLE}', "set it to the file's name"),
    (f'node = "x"\n[device]\nsku = "h200-sxm-141gb"\ncount = 2\n{HOST_TABLE}', "device: count is a bare number"),
    (f'node = "x"\n{DEVICE}{HOST_TABLE}[memory.dram]\ntier = "dram"\nbytes = {{ value = 1, unit = "B" }}\n',
     "an entry has exactly"),
    (f'node = "x"\n[device]\nsku = "xeon-platinum-8468-2s"\n{COUNT}\n{HOST_TABLE}', "device.sku = .*name a gpu card"),
    (f'node = "x"\n{DEVICE}[host]\nsku = "h200-sxm-141gb"\n', "host.sku = .*name a host card"),
    (f'node = "x"\n{DEVICE}', "host.sku = None"),
])
def test_a_node_file_that_breaks_a_rule_is_refused(tmp_path, body: str, refusal: str) -> None:
    (tmp_path / "x.toml").write_text(body, encoding="utf-8")
    with pytest.raises(InvalidArtifact, match=refusal):
        S.load_node("x", directory=tmp_path, cards_directory=CARD_FILES)


def test_a_node_file_within_the_rules_loads(tmp_path) -> None:
    """The bodies above differ from this one in the one thing each has wrong."""
    (tmp_path / "x.toml").write_text(f'node = "x"\n{DEVICE}{HOST_TABLE}', encoding="utf-8")
    assert S.load_node("x", directory=tmp_path, cards_directory=CARD_FILES)["device"]["count"]["value"] == 2 and S.node_kinds(directory=tmp_path) == ["x"]


DRAM = '[memory.dram]\ntier = "dram"\nbytes = { value = 1, unit = "B", mark = "measurement", source = "s (art:0123456789ab)" }\n'


@pytest.mark.parametrize(("leaves", "refusal"), [
    ("", "no dram and no disk leaf.*lsmem -b --summary=only; lsblk -b -d -n -o NAME,SIZE"),
    (DRAM + 'rate = { value = 6.144e11, unit = "B/s", mark = "ceiling", source = "s" }\n', "no disk leaf"),
])
@pytest.mark.parametrize("composite", ["remote", "onsite"])
def test_a_node_file_without_its_hosts_memory_gives_no_entry(tmp_path, composite: str, leaves: str,
                                                             refusal: str) -> None:
    """A file may state the card, the count and the host card alone, before anything has read its host: it loads. An
    entry of it would pass `check` for `remote` with a host holding less than the node has, so the builder refuses it
    and says what to read."""
    (tmp_path / "x.toml").write_text(f'node = "x"\n{DEVICE}{HOST_TABLE}{leaves}', encoding="utf-8")
    with pytest.raises(Malformed, match=refusal):
        log_of("x", composite, directory=tmp_path)


def leaf(name: str, tier: str, rate: str | None) -> str:
    """A leaf's table of one byte, with this text as its rate."""
    return (f'[memory.{name}]\ntier = "{tier}"\n{DRAM.splitlines()[2]}\n' + (f"rate = {rate}\n" if rate else ""))


def ceiling(value: float | int, unit: str = "B/s", mark: str = "ceiling") -> str:
    return f'{{ value = {value}, unit = "{unit}", mark = "{mark}", source = "s (art:0123456789ab)" }}'


HOST_DRAM = 6.144e11
"""`memory.bandwidth_max` of the host card `HOST_TABLE` names, in B/s."""


def test_a_drive_of_the_servers_own_states_its_link(tmp_path) -> None:
    """A leaf's rate is the leaf's: a drive behind its own link (four lanes at 16 GT/s, less the coding) states it,
    under its host's lanes, and the tier's rate beside it stays the host's. A rate is rounded up to a whole bit."""
    drive = math.ceil(4 * 16 * 10 ** 9 * 128 / 130 / 8)
    body = (f'node = "x"\n{DEVICE}{HOST_TABLE}{leaf("dram", "dram", ceiling(HOST_DRAM))}'
            f'{leaf("nvme0n1", "disk", ceiling(drive))}{leaf("vda", "disk", ceiling(0.3))}')
    (tmp_path / "x.toml").write_text(body, encoding="utf-8")
    each, together = S.leaves(S.load_node("x", directory=tmp_path, cards_directory=CARD_FILES), HOST, cards_directory=CARD_FILES)
    assert each == (S.Leaf(f"{HOST}/dram", "dram", 1, 4_915_200_000_000),
                    S.Leaf(f"{HOST}/nvme0n1", "disk", 1, 8 * drive), S.Leaf(f"{HOST}/vda", "disk", 1, 3))
    assert together == {"dram": 4_915_200_000_000, "disk": 5_293_292_307_696} and 8 * drive < together["disk"]


def test_the_host_card_given_is_the_one_read(tmp_path) -> None:
    """A caller that holds the host card's table gives it, and the tiers' rates are that table's."""
    (tmp_path / "x.toml").write_text(f'node = "x"\n{DEVICE}{HOST_TABLE}{leaf("dram", "dram", ceiling(16))}'
                                     f'{leaf("vda", "disk", ceiling(2))}', encoding="utf-8")
    entry = {"unit": "B/s", "mark": "ceiling", "source": "s"}
    card = {"memory": {"bandwidth_max": entry | {"value": 16}}, "disk": {"read_max": entry | {"value": 2.5}}}
    each, together = S.leaves(S.load_node("x", directory=tmp_path, cards_directory=CARD_FILES), HOST, card)
    assert [leaf.bw for leaf in each] == [128, 16] and together == {"dram": 128, "disk": 20}
    with pytest.raises(InvalidArtifact, match="the host card has memory.bandwidth_max and disk.read_max"):
        S.leaves(S.load_node("x", directory=tmp_path, cards_directory=CARD_FILES), HOST, {"memory": card["memory"]})
    with pytest.raises(InvalidArtifact, match="the host card's disk.read_max is in 'B/s', marked 'measurement'"):
        S.leaves(S.load_node("x", directory=tmp_path, cards_directory=CARD_FILES), HOST, card | {"disk": {"read_max": entry | {"value": 2.5, "mark": "measurement"}}})


@pytest.mark.parametrize(("leaves", "refusal"), [
    (leaf("dram", "dram", None), "memory.dram states no rate.*state memory.dram.rate.*memory.bandwidth_max"),
    (leaf("dram", "dram", ceiling(HOST_DRAM)) + leaf("vda", "disk", None),
     "memory.vda states no rate.*disk.read_max, or for a drive of the server's own its link's lanes"),
    (leaf("vda", "disk", ceiling(4.4e9, mark="measurement")), "marked 'measurement'.*no ceiling"),
    (leaf("vda", "disk", ceiling(4.4e9, mark="placeholder")), "marked 'placeholder'"),
    (leaf("vda", "disk", ceiling(4.4e9, unit="bit/s")), "memory.vda.rate is in 'bit/s'.*unit = \"B/s\""),
    (leaf("vdb", "disk", ceiling(0)), "memory.vdb.rate is 0.*above 0"),
    (leaf("vda", "disk", ceiling(661661538463)), "memory.vda.rate is 5293292307704 bit/s.*disk.read_max.*5293292307696"),
    (leaf("dram", "dram", ceiling(HOST_DRAM - 1)), "memory.dram.rate is .*memory.bandwidth_max.*state that figure"),
    (leaf("dram", "dram", ceiling(HOST_DRAM + 1)), "memory.dram.rate is .*memory.bandwidth_max.*state that figure"),
    (leaf("hbm", "hbm", ceiling(1)), "memory.hbm.tier is 'hbm'.*one of \\['disk', 'dram'\\]"),
    (leaf("vda", "disk", ceiling(1)).replace("value = 1, unit = \"B\"", "value = 1.5, unit = \"B\""),
     "memory.vda.bytes is 1.5; state a whole number of bytes"),
    (leaf("vda", "disk", ceiling(1)).replace("value = 1, unit = \"B\"", "value = 1, unit = \"GiB\""),
     "memory.vda.bytes is .*state it as an entry in B"),
])
def test_a_leaf_without_a_ceiling_on_its_read_is_refused(tmp_path, leaves: str, refusal: str) -> None:
    """A leaf that states no rate, a rate that is no ceiling in bytes a second above 0, a rate above its host's for
    the tier, a DRAM rate that is not its host's, a tier that is no host's own, or a size that is no whole number of
    bytes gives no leaves: the file loads, as one that states no memory does, and the reader of its rates refuses it
    and says what to state."""
    (tmp_path / "x.toml").write_text(f'node = "x"\n{DEVICE}{HOST_TABLE}{leaves}', encoding="utf-8")
    with pytest.raises(InvalidArtifact, match=refusal):
        S.leaves(S.load_node("x", directory=tmp_path, cards_directory=CARD_FILES), HOST, cards_directory=CARD_FILES)


def test_a_file_with_no_memory_has_no_leaves(tmp_path) -> None:
    """A file that states no leaf gives none, with its host's rates for the tiers: the entry's builder is what
    refuses a node whose host's memory nothing has read."""
    (tmp_path / "x.toml").write_text(f'node = "x"\n{DEVICE}{HOST_TABLE}', encoding="utf-8")
    assert S.leaves(S.load_node("x", directory=tmp_path, cards_directory=CARD_FILES), HOST, cards_directory=CARD_FILES) == ((), {"dram": 4_915_200_000_000, "disk": 5_293_292_307_696})


SOURCE = "s (art:0123456789ab)"
PORT = f'[interface.eth0]\nrate = {{ value = 25000000000, unit = "bit/s", mark = "measurement", source = "{SOURCE}" }}\n'
"""An interface that reads a line rate, 25 Gbit/s."""
UNRATED = f'[interface.eth0]\ndriver = "virtio_net"\nsource = "{SOURCE}"\n'
"""An interface that reads none: its driver and the read."""
PATH = f'[storage]\nleaves = ["vda"]\nsource = "{SOURCE}"\n'
"""The storage path of a file whose disk `vda` is not the server's own."""
DISKS = 5_293_292_307_696
"""The rate that bounds the disks together on the host card `HOST_TABLE` names, in bits a second."""


def body(*tables: str, disk: str = "vda") -> str:
    """A node file's text: two cards, the host, its DRAM and one disk, and these tables."""
    return (f'node = "x"\n{DEVICE}{HOST_TABLE}{leaf("dram", "dram", ceiling(HOST_DRAM))}'
            f'{leaf(disk, "disk", ceiling(2))}' + "".join(tables))


def test_a_server_whose_disks_are_its_own_has_no_storage_link(tmp_path) -> None:
    """A file with no `storage` table has no storage path: its ways out are its interfaces, and its entry's links are
    theirs alone. With the table, the path is a way out after them, at the disks' rate together."""
    (tmp_path / "x.toml").write_text(body(PORT, disk="nvme0n1"), encoding="utf-8")
    assert S.ways_out(S.load_node("x", directory=tmp_path, cards_directory=CARD_FILES), HOST, cards_directory=CARD_FILES) == (S.Way(f"{HOST}/eth0", 25 * 10 ** 9, True),)
    assert log_of("x", "remote", directory=tmp_path).entries[0].links == (Link(f"{HOST}/eth0", (HOST, OUTSIDE), 25 * 10 ** 9, 0),)
    (tmp_path / "x.toml").write_text(body(PORT, PATH), encoding="utf-8")
    assert S.ways_out(S.load_node("x", directory=tmp_path, cards_directory=CARD_FILES), HOST, cards_directory=CARD_FILES) == (S.Way(f"{HOST}/eth0", 25 * 10 ** 9, True),
                                                     S.Way(f"{HOST}/storage", DISKS, False))
    assert log_of("x", "remote", directory=tmp_path).entries[0].links == (Link(f"{HOST}/eth0", (HOST, OUTSIDE), 25 * 10 ** 9, 0),
                                                      Link(f"{HOST}/storage", (HOST, OUTSIDE), DISKS, 0, STORAGE_PATH))


def test_the_storage_paths_rate_is_the_host_card_givens(tmp_path) -> None:
    """A caller that holds the host card's table gives it, and the storage path's rate is that table's for the disks
    together: the file writes none."""
    (tmp_path / "x.toml").write_text(body(UNRATED, PATH), encoding="utf-8")
    entry = {"unit": "B/s", "mark": "ceiling", "source": "s"}
    card = {"memory": {"bandwidth_max": entry | {"value": HOST_DRAM}}, "disk": {"read_max": entry | {"value": 2.5}}}
    assert S.ways_out(S.load_node("x", directory=tmp_path, cards_directory=CARD_FILES), HOST, card) == (S.Way(f"{HOST}/eth0", None, True),
                                                           S.Way(f"{HOST}/storage", 20, False))


@pytest.mark.parametrize(("tables", "refusal"), [
    ((), "states no interface, so its entry would not say how the node reaches the outside.*ip route"),
    ((PATH,), "states no interface, so its entry would not say how the node reaches the outside"),
])
@pytest.mark.parametrize("composite", ["remote", "onsite"])
def test_a_node_file_with_no_link_out_gives_no_entry(tmp_path, composite: str, tables: tuple[str, ...],
                                                     refusal: str) -> None:
    """An entry always registers a link out. A file that states no interface gives none, with a storage path or
    without one: its entry would not say how the node reaches the outside. Each loads, and the builder refuses it and
    says what to state. The same file with an interface gives an entry, one whose only way out has no rate too: its
    link states no capacity and says why no certifier splits it."""
    (tmp_path / "x.toml").write_text(body(*tables), encoding="utf-8")
    with pytest.raises(Malformed, match=refusal):
        log_of("x", composite, directory=tmp_path)
    (tmp_path / "x.toml").write_text(body(UNRATED), encoding="utf-8")
    assert log_of("x", composite, directory=tmp_path).entries[0].links == (Link(f"{HOST}/eth0", (HOST, OUTSIDE), None, 0, NO_LINE_RATE),)


RATE = {"value": 25 * 10 ** 9, "unit": "bit/s", "mark": "measurement", "source": SOURCE}


@pytest.mark.parametrize(("port", "refusal"), [
    ({}, "interface.eth0 is {}; state its rate alone.*or, where the interface reads none, its driver and the source"),
    ({"rate": 25 * 10 ** 9}, "interface.eth0.rate is 25000000000, not an entry"),
    ({"rate": RATE | {"value": 25, "unit": "Gbit/s"}}, "interface.eth0.rate is 25 Gbit/s.*in bit/s"),
    ({"rate": RATE | {"value": 3125000000, "unit": "B/s"}}, "interface.eth0.rate is 3125000000 B/s.*in bit/s"),
    ({"rate": RATE | {"value": 0}}, "interface.eth0.rate is 0 bit/s.*above 0"),
    ({"rate": RATE | {"value": -1}}, "interface.eth0.rate is -1 bit/s.*above 0"),
    ({"rate": RATE, "driver": "mlx5_core"}, "state its rate alone"),
    ({"rate": RATE, "source": SOURCE}, "state its rate alone"),
    ({"driver": "virtio_net"}, "its driver and the source of that read alone"),
    ({"source": SOURCE}, "its driver and the source of that read alone"),
    ({"driver": "virtio_net", "source": " "}, "its driver and the source of that read alone"),
    ({"driver": 7, "source": SOURCE}, "each a string"),
    ("virtio_net", "interface.eth0 is 'virtio_net'"),
])
def test_an_interface_states_its_rate_or_what_was_read_of_it(port: object, refusal: str) -> None:
    """An interface's table is its line rate, an entry in bits a second above 0, and nothing else, or, where the
    interface reads none, its driver and the source of that read, and nothing else: a table that is neither is
    refused by the reader of the ways out, which says what to state. A rate is rounded up to a whole bit."""
    with pytest.raises(InvalidArtifact, match=refusal):
        S.ways_out({"interface": {"eth0": port}}, HOST, cards_directory=CARD_FILES)
    assert S.ways_out({"interface": {"eth0": {"rate": RATE | {"value": "1000000000.5"}},
                                         "eth1": {"driver": "virtio_net", "source": SOURCE}}}, HOST, cards_directory=CARD_FILES) == (
        S.Way(f"{HOST}/eth0", 1_000_000_001, True), S.Way(f"{HOST}/eth1", None, True))


@pytest.mark.parametrize(("path", "more", "refusal"), [
    ('[storage]\nleaves = ["vda"]\n', "", "storage is .*state the storage path as leaves.*and source"),
    (f'[storage]\nsource = "{SOURCE}"\n', "", r"state the storage path as leaves.*disk leaves are \['vda'\]"),
    (f'[storage]\nleaves = []\nsource = "{SOURCE}"\n', "", r"storage.leaves is \[\]"),
    (f'[storage]\nleaves = "vda"\nsource = "{SOURCE}"\n', "", "storage.leaves is 'vda'"),
    (f'[storage]\nleaves = ["dram"]\nsource = "{SOURCE}"\n', "", r"storage.leaves is \['dram'\].*disk leaves"),
    (f'[storage]\nleaves = ["vdz"]\nsource = "{SOURCE}"\n', "", r"storage.leaves is \['vdz'\]"),
    (f'[storage]\nleaves = ["vda", "vda"]\nsource = "{SOURCE}"\n', "", r"storage.leaves is \['vda', 'vda'\]"),
    ('[storage]\nleaves = ["vda"]\nsource = ""\n', "", "storage.source is ''"),
    (f'{PATH}rate = {ceiling(2)}\n', "", "storage is .*state the storage path as leaves"),
    (PATH, leaf("storage", "disk", ceiling(2)), f"memory.storage would register as {HOST}/storage"),
    (PATH, PORT.replace("eth0", "storage"), f"interface.storage would register as {HOST}/storage"),
    ("", leaf("storage", "disk", ceiling(2)), f"memory.storage would register as {HOST}/storage"),
    ("", PORT.replace("eth0", "storage"), f"interface.storage would register as {HOST}/storage"),
    (PATH, leaf("vdb", "disk", None), "memory.vdb states no rate"),
])
def test_a_storage_path_that_breaks_a_rule_is_refused(tmp_path, path: str, more: str,
                                                      refusal: str) -> None:
    """The storage path names, each once, disk leaves of the file's and says why they leave, and states nothing
    else: no rate of its own, since its rate is the disks' together. No leaf and no interface takes its name, in a
    file that states the path or in one that does not. Its rate is read through `leaves`, so a disk leaf that
    breaks a rule there refuses it too. The file loads, and the reader of the ways out refuses it and says what to
    state."""
    (tmp_path / "x.toml").write_text(body(PORT, more, path), encoding="utf-8")
    with pytest.raises(InvalidArtifact, match=refusal):
        S.ways_out(S.load_node("x", directory=tmp_path, cards_directory=CARD_FILES), HOST, cards_directory=CARD_FILES)


TIMEBASE = "nebius-vm-monotonic-raw"
"""The time base card of the virtual machines an auditor's device runs in; its `drift.max` is marked `premise`."""
VM = ("vy-auditor-1", "dummy-auditor-host-key", SCHEME)
"""An auditor's device's id, key and the key's scheme, as whoever registers it gives them."""


def _marked(mark: str, **entry: object) -> dict:
    card = S.load_card(TIMEBASE, directory=CARD_FILES)
    return {**card, "drift": {**card["drift"], "max": {**card["drift"]["max"], "mark": mark, **entry}}}


def test_a_hosts_clock_on_a_premise_is_its_premise() -> None:
    """The time base's `drift.max`, marked `premise`, gives the host's premise as the card states it: its name with
    the host and the number as the card writes it, the number, its mark and its source."""
    card = S.load_card(TIMEBASE, directory=CARD_FILES)
    premise = clock_drift("vy-auditor-1", card)
    assert premise == ClockPremise("vy-auditor-1", "ClockRateWithin(vy-auditor-1, 5e-4)", Fraction(1, 2000), "premise",
                                   card["drift"]["max"]["source"])
    assert S.number(card["drift"]["max"]) == premise.drift


def test_a_number_marked_premise_never_becomes_the_auditors_drift() -> None:
    """A premise is not a figure: the auditor takes none from it for its host, so a row that reads a device's drift
    from the hardware description prints no premise only where the card's mark is `ceiling`, and the same number then gives the
    figure and no premise."""
    premise = clock_drift("vy-auditor-1", S.load_card(TIMEBASE, directory=CARD_FILES))
    assert isinstance(premise, ClockPremise) and not isinstance(premise, Fraction)
    with pytest.raises(Malformed, match="not a nonnegative rational"):
        Auditor((), drift=((VM[0], premise),))
    figure = clock_drift("vy-auditor-1", _marked("ceiling"))
    assert figure == Fraction(1, 2000) and not isinstance(figure, ClockPremise)
    assert Auditor((), drift=((VM[0], figure),)).drift == ((VM[0], Fraction(1, 2000)),)


@pytest.mark.parametrize(("host", "card", "refusal"), [
    ("vy-auditor-1", lambda: S.load_card("h200-sxm-141gb", directory=CARD_FILES), "is no time base"),
    ("vy-auditor-1", lambda: S.load_card("xeon-6776p-2s", directory=CARD_FILES), "is no time base"),
    ("vy-auditor-1", lambda: _marked("measurement"), "marked 'measurement', which bounds no clock"),
    ("vy-auditor-1", lambda: _marked("placeholder"), "marked 'placeholder', which bounds no clock"),
    ("vy-auditor-1", lambda: _marked("premise", unit="ppm"), "state it in s/s"),
    ("vy-auditor-1", lambda: _marked("ceiling", value=1.0), "below 1"),
    ("vy-auditor-1", lambda: _marked("premise", value="fast"), "no drift.max entry"),
    ("vy-auditor-1", lambda: {**S.load_card(TIMEBASE, directory=CARD_FILES), "drift": {}}, "no drift.max entry"),
    ("", lambda: S.load_card(TIMEBASE, directory=CARD_FILES), "the host's name is empty"),
])
def test_a_clock_the_card_does_not_bound_is_refused(host: str, card, refusal: str) -> None:
    """A card of another kind, a drift a measurement or a placeholder states, one in another unit or of a whole
    second or more, a card with no drift.max, and a host with no name give no drift, and each message says what to
    give."""
    with pytest.raises(Malformed, match=refusal):
        clock_drift(host, card())


def test_an_auditor_holds_its_hosts_time_bases_by_their_cards() -> None:
    """`Auditor.of_files(timebases=)` takes, by a host's id, the card of the time base its clock runs on, and holds the
    card's SKU for the host, which `owner` holds the host's own to, and the card's drift only where it is a figure,
    after the drifts given; a card of another kind is refused."""
    held = Auditor.of_files((), timebases={VM[0]: S.load_card(TIMEBASE, directory=CARD_FILES)})
    assert (held.timebases, held.drift) == (((VM[0], TIMEBASE),), ())
    held = Auditor.of_files((), drift=[("vm1", Fraction(1, 10))], timebases={VM[0]: _marked("ceiling")})
    assert (held.timebases, held.drift) == (((VM[0], TIMEBASE),), (("vm1", Fraction(1, 10)), (VM[0], Fraction(1, 2000))))
    with pytest.raises(Malformed, match="is no time base"):
        Auditor.of_files((), timebases={VM[0]: S.load_card("xeon-6776p-2s", directory=CARD_FILES)})


def _clocked(kind: str, card: dict) -> tuple[Registration, Auditor]:
    """Node `kind`'s remote log with `ATTESTER` in front of it, in the auditor's device `VM` whose time base's card is
    `card`, and the auditor holding the network attester's and the host's keys and the host's time base."""
    node, log = S.load_node(kind, directory=NODE_FILES, cards_directory=CARD_FILES), Registration("remote")
    log = log.append(log.node_entry(node, S.load_card(node["device"]["sku"], directory=CARD_FILES), HOST, attester=ATTESTER,
                                    attester_host=auditor_host(*VM, card),
                                    host_card=S.load_card(node["host"]["sku"], directory=CARD_FILES), ways=S.ways_out(node, HOST, cards_directory=CARD_FILES),
                                    leaves=S.leaves(node, HOST, cards_directory=CARD_FILES)))
    clocked = Auditor.of_files((), timebases={VM[0]: card})
    return log, replace(auditor(kind, **{ATTESTER[0]: ATTESTER[1], VM[0]: VM[1]}), drift=clocked.drift,
                        timebases=clocked.timebases)


@pytest.mark.parametrize("kind", WIRED)
def test_a_attester_reads_its_hosts_clock_and_a_premise_is_no_figure(kind: str) -> None:
    """A network attester registered in an auditor's device reads that host's clock. Where the time base's drift is a premise
    the host states its time base and no drift, the auditor takes none for it, the log is accepted, the network attester
    reads no drift from the hardware description, and the premise is the host's `Account.Premised`. Marked a ceiling, the same number
    is the host's drift and the auditor's, the network attester's as the hardware description reads it, and the log is accepted only by
    an auditor that holds it. Held as the auditor's figure while the host states none, the premise's number is refused
    by `owner`, as is another time base than the host's."""
    cert, vm = ATTESTER[0], VM[0]
    premise = clock_drift(vm, S.load_card(TIMEBASE, directory=CARD_FILES))
    log, held = _clocked(kind, S.load_card(TIMEBASE, directory=CARD_FILES))
    site = of_log(log)
    assert (site.loc(vm).timebase, site.loc(vm).drift, held.drift) == (TIMEBASE, None, ())
    assert (site.loc(cert).parent, site.clock(cert), site.drift(cert), site.loc(cert).drift) == (vm, vm, None, None)
    assert check(log, held) == site
    assert premise.premised() == (vm, Fraction(1, 2000), "ClockRateWithin(vy-auditor-1, 5e-4)")
    for other in (replace(held, drift=((vm, premise.drift),)), replace(held, timebases=((vm, "tb1"),)),
                  replace(held, timebases=())):
        with pytest.raises(Refused) as e:
            check(log, other)
        assert (e.value.name, e.value.entry) == ("owner", 0)
    log, held = _clocked(kind, _marked("ceiling"))
    site = of_log(log)
    assert (site.loc(vm).drift, site.drift(cert), site.loc(cert).drift) == (Fraction(1, 2000), Fraction(1, 2000), None)
    assert held.drift == ((vm, Fraction(1, 2000)),)
    assert check(log, held) == site
    with pytest.raises(Refused) as e:
        check(log, replace(held, drift=()))
    assert (e.value.name, e.value.entry) == ("owner", 0)


def test_a_attester_at_the_site_reads_no_clock() -> None:
    """A network attester registered with no host of the auditor's is under the site, where it reads no clock and no drift.
    A host given with no attester, and one that is no auditor's device at the entry's site, are refused; a host the log
    already holds is not registered twice."""
    kind = WIRED[0]
    node, cert = S.load_node(kind, directory=NODE_FILES, cards_directory=CARD_FILES), ATTESTER[0]
    site = of_log(log_of(kind, "remote", ATTESTER))
    assert (site.loc(cert).parent, site.clock(cert), site.drift(cert)) == ("site", None, None)

    def entry(log: Registration, host: str = HOST, **given: object):
        return log.node_entry(node, S.load_card(node["device"]["sku"], directory=CARD_FILES), host, **given,
                              host_card=S.load_card(node["host"]["sku"], directory=CARD_FILES), ways=S.ways_out(node, host, cards_directory=CARD_FILES),
                              leaves=S.leaves(node, host, cards_directory=CARD_FILES))

    vm = auditor_host(*VM, S.load_card(TIMEBASE, directory=CARD_FILES))
    with pytest.raises(Malformed, match="no attester is given"):
        entry(Registration("remote"), attester_host=vm)
    for other in (replace(vm, parent="site1"), replace(vm, kind="host"), VM[0]):
        with pytest.raises(Malformed, match="an auditor's device at site site"):
            entry(Registration("remote"), attester=ATTESTER, attester_host=other)
    log = Registration("remote")
    log = log.append(entry(log, attester=ATTESTER, attester_host=vm))
    second = entry(log, "host1", attester=("attester1", "dummy-attester1-key", SCHEME), attester_host=vm)
    assert [x.id for x in second.locs if x.kind == "auditor-host"] == []
    assert of_log(log.append(second)).clock("attester1") == VM[0]
