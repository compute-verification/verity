"""`check.py --slots` and `--record --on auto`: each machine's check slots, windows and Lean audit slots, read over ssh by this
tree's slot.py and lean_slot.py, and the machine a check is placed on from them."""
from __future__ import annotations

import fcntl
import importlib.util
import json
import os
import subprocess
import sys
from datetime import datetime, UTC
from pathlib import Path

import pytest
from research import vqueue

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("repo_check_placement", ROOT / "tools" / "check" / "check.py")
CHECK = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CHECK)
NOW = datetime(2026, 10, 3, 17, 50, tzinfo=UTC)
#: placement among two machines, whatever AUTO lists today (this module's own copy of check.py)
N1, N2 = CHECK.AUTO = ("vy-nebius-1", "vy-nebius-2")
HOLDER = {"pid": 11, "since": "2026-10-03T17:00Z", "minutes": 50, "cmd": "uv run python tools/check/check.py", "run": "r-held",
          "tree": "/workspace/research/src/" + "6b3d704c8" * 4 + "abcd", "by": "https://cursor.com/agents/bc-1",
          "took": "2026-10-03T17:10Z", "held_minutes": 40, "joined": "2026-10-03T17:00Z", "waited_minutes": 10}


@pytest.fixture(autouse=True)
def _placed(tmp_path, monkeypatch):
    monkeypatch.setattr(CHECK, "PLACED", tmp_path / "placed.json")


@pytest.fixture(autouse=True)
def roomy_disk(monkeypatch, tmp_path):
    """The machine's own /workspace and check cache never block a slot `status_doc` reads in these tests."""
    monkeypatch.setattr(CHECK.SLOT, "DISK", tmp_path / "no-disk")
    monkeypatch.setattr(CHECK.SLOT, "cache_disk", lambda: tmp_path / "no-disk")


def slot(name: str, holder: dict | None = None, blocked: str | None = None, upcoming: list | None = None) -> dict:
    return {"name": name, "cpus": "0-47", "windows": None, "lead": 30, "holder": holder, "blocked": blocked, "upcoming": upcoming or []}


def waiter(priority: bool = False, by: str = "proofs") -> dict:
    return {"since": "2026-10-03T17:40Z", "minutes": 10, "priority": priority, "pid": 12, "run": "r-wait", "by": by}


def lean(free: int = 2, n: int = 2, waiting: int = 0, pool: str = "check") -> dict:
    return {pool: {"n": n, "slots": [{"index": i, "past_n": False, "holder": None if i < free else HOLDER} for i in range(n)],
                   "waiters": [waiter() for _ in range(waiting)]}}


def machine(slots: list[dict], waiters: list[dict] = (), pools: dict | None = None) -> dict:
    return {"check": {"file": "/workspace/research/locks/slots", "now": "2026-10-03T17:50Z", "slots": slots, "waiters": list(waiters)},
            "lean": {"file": "/workspace/research/locks/lean-slots", "now": "2026-10-03T17:50Z", "pools": pools}}


def test_the_first_machine_with_a_free_check_slot_and_a_free_lean_check_slot_is_taken():
    busy = machine([slot("c", HOLDER), slot("a")], pools=lean(free=0))        # a check slot, but both Lean check slots held
    free = machine([slot("d")])                                                 # no lean-slots file: Lean audits run unslotted
    got, why, skipped = CHECK.choose([N1, N2], {N1: busy, N2: free})
    assert (got, skipped) == (N2, [])
    assert why == "a check slot and a Lean check slot are free (check slots: d free; 0 waiting ahead; no Lean audit limit)"
    both = machine([slot("c", HOLDER), slot("a")], pools=lean(free=1))
    assert CHECK.choose([N1, N2], {N1: both, N2: free})[0] == N1                # both free: the first listed
    assert CHECK.choose([N2, N1], {N1: both, N2: free})[0] == N2
    assert CHECK.placement(both) == (True, 0, "check slots: c held, a free; 0 waiting ahead; Lean check: 1 of 2 free")
    assert CHECK.placement(machine([slot("a")], pools=lean(free=1, waiting=1)))[0] is False   # its one free Lean slot is spoken for
    assert CHECK.placement(machine([slot("a")], pools=lean(free=1, pool="any")))[0] is True  # no `check` pool: lean_slot takes `any`


def test_a_slot_a_window_blocks_now_or_within_its_lead_is_not_free(tmp_path, monkeypatch):
    """Node 2's slot d with the 18:05Z timed window 15 min away: free, but a check there would run into the window."""
    w = tmp_path / "windows"
    w.write_text("2026-10-03T18:05Z 20 # served qwen3-8b timed, compute-accounting\n2026-10-03T21:00Z 30 # served window 6\n")
    (tmp_path / "slots").write_text(f"d 0-47 windows={w} lead=30\n")
    monkeypatch.setattr(CHECK.SLOT, "SLOTS", tmp_path / "slots")
    n2 = {"check": CHECK.SLOT.status_doc(NOW), "lean": {"file": "/absent", "pools": None}}
    assert n2["check"]["slots"][0]["blocked"] == "window 2026-10-03T18:05Z (20 min) is open or starts within 30 min"
    n1 = machine([slot("c", HOLDER)], [waiter()], pools=lean())
    got, why, _ = CHECK.choose([N1, N2], {N1: n1, N2: n2})
    assert got == N2 and why.startswith("the fewest waiting ahead, as no machine has a check slot and a Lean check slot free")
    assert "check slots: d blocked; 0 waiting ahead" in why
    w.write_text("2026-10-03T18:25Z 20 # 35 min away: past the lead\n")
    n2["check"] = CHECK.SLOT.status_doc(NOW)
    assert CHECK.placement(n2)[0] is True
    assert [ln for ln in CHECK.slots_block(N2, n2) if "window" in ln] == [
        "    window 2026-10-03T18:25Z (20 min), starts in 35 min: 35 min away: past the lead"]


def test_otherwise_the_fewest_waiters_ahead_and_with_priority_only_the_priority_ones():
    n1 = machine([slot("c", HOLDER)], [waiter(), waiter()], pools=lean())          # two lane checks waiting
    n2 = machine([slot("d", HOLDER)], [waiter(priority=True, by="lander")])         # one train check waiting
    assert CHECK.choose([N1, N2], {N1: n1, N2: n2})[0] == N2                       # a lane check: 1 ahead beats 2
    got, why, _ = CHECK.choose([N1, N2], {N1: n1, N2: n2}, priority=True)
    assert got == N1 and "0 waiting ahead with priority" in why                    # a train check goes ahead of lane waiters
    tied = machine([slot("d", HOLDER)], [waiter()])
    assert CHECK.choose([N1, N2], {N1: machine([slot("c", HOLDER)], [waiter()]), N2: tied})[0] == N1   # a tie: the first listed
    spoken = machine([slot("a")], [waiter()])                                      # a free slot the waiter ahead takes next
    assert CHECK.placement(spoken)[:2] == (False, 1) and CHECK.placement(spoken, priority=True)[:2] == (True, 0)
    trains = machine([{**slot("d"), "trains": True}, slot("e", HOLDER)])           # node 2's d is only=trains
    assert CHECK.placement(trains) == (False, 0, "check slots: e held; 0 waiting ahead; no Lean audit limit")
    assert CHECK.placement(trains, priority=True)[:2] == (True, 0)
    with pytest.raises(ValueError, match="every slot in .* is for train checks"):
        CHECK.placement(machine([{**slot("d"), "trains": True}]))


def test_a_train_that_needs_a_train_slots_memory_skips_a_machine_of_smaller_slots_even_with_one_free():
    small = machine([{**slot("c"), "mem": 64}, {**slot("d", HOLDER), "mem": 64}])     # cpu-3's lane slots
    big = machine([{**slot("b", HOLDER), "mem": 300, "trains": True}])                 # a train slot, held
    got, why, skipped = CHECK.choose([N1, N2], {N1: small, N2: big}, priority=True, min_mem=CHECK.TRAIN_GB)
    assert got == N2 and "b held" in why and skipped == [f"{N1}: no slot in /workspace/research/locks/slots holds this check's "
                                                         f"{CHECK.TRAIN_GB} GB (c 64 GB, d 64 GB): it takes a train slot"]
    assert CHECK.choose([N1, N2], {N1: small, N2: big}, priority=True)[0] == N1         # a light run takes the free small one
    assert CHECK.placement(machine([{**slot("a"), "mem": None}]), True, CHECK.TRAIN_GB)[0] is True   # no mem=: any size


def test_a_shard_of_lean_alone_asks_a_train_slot_and_neither_takes_nor_twins_on_a_small_one():
    """A train slot of 30 GB shares a train slot's cores, so a light run starts beside a check there; a shard of Lean steps
    alone (an auto plan's, a records run) builds and replays far past it, so it asks a train slot's memory like every other
    shard: a machine whose only free slot is that small one has no room for it, and one with no bigger slot gets no twin."""
    ask = CHECK.train_gb(True, None, ["lean-build", "lean-unit-cut", "lean-audit:*"], False)
    assert ask == CHECK.TRAIN_GB
    beside = machine([{**slot("c", HOLDER), "mem": 300, "trains": True}, {**slot("d"), "mem": 30, "trains": True}])
    small = machine([{**slot("d"), "mem": 30, "trains": True}])
    busy = machine([{**slot("b", HOLDER), "mem": 300, "trains": True}])
    assert CHECK.placement(beside, True)[0] is True and CHECK.placement(beside, True, ask)[0] is False
    got, why, skipped = CHECK.choose([N1, N2, "m3"], {N1: small, N2: beside, "m3": busy}, True, ask)
    assert got == N2 and why.startswith("the fewest waiting ahead") and skipped[0].startswith(f"{N1}: no slot")
    assert CHECK.twins([N1, N2, "m3"], {N1: small, N2: beside, "m3": busy}, got, True, ask) == ([N2, "m3"], 0)
    assert CHECK.choose([N1, N2], {N1: small, N2: beside}, True)[0] == N1           # a light run takes the free small one


#: two machines' train slots as plain data, both mem=300, with slices (`slot.slice_gib`) of 234 and 604 GiB
SMALL, BIG = "vy-nebius-cpu-10", "vy-nebius-cpu-4"


def sliced(gib, holder: dict | None = None) -> dict:
    return machine([{**slot("t", holder), "mem": 300, "trains": True}]) | {"slice_gib": gib}


@pytest.mark.parametrize("names,gib", CHECK.SHARD_ASKS_GIB, ids=[",".join(n) for n, _ in CHECK.SHARD_ASKS_GIB])
def test_each_shard_kind_goes_only_where_its_slice_holds_its_ask(names, gib):
    """slot.py raises a slot's mem= to the shard's ask and waits for that much free, so a shard placed where its machine's slice
    is under its ask never starts: with the smaller machine listed first and free, a shard whose ask is over its slice goes to
    the bigger one, and one whose ask fits takes the first, as before. A held bigger machine gets it in line, never a twin on
    the small one."""
    ask = CHECK.shard_ask_gib(list(names), ["lean-agreement"])
    assert ask == gib
    docs = {SMALL: sliced(234), BIG: sliced(604)}
    got, _, skipped = CHECK.choose([SMALL, BIG], docs, True, CHECK.TRAIN_GB, ask)
    assert got == (BIG if ask > 234 else SMALL)
    assert skipped == ([f"{SMALL}: its slice is 234 GiB, under this shard's {ask} GiB ask, so it would never start there"]
                       if ask > 234 else [])
    docs |= {BIG: sliced(604, HOLDER), "m3": sliced(None, HOLDER)}
    got, _, _ = CHECK.choose([SMALL, BIG, "m3"], docs, True, CHECK.TRAIN_GB, ask)
    assert got == (BIG if ask > 234 else SMALL)
    assert CHECK.twins([SMALL, BIG, "m3"], docs, got, True, CHECK.TRAIN_GB, ask) == (
        ([BIG, "m3"], 0) if ask > 234 else ([SMALL, BIG, "m3"], CHECK.TWIN_AFTER_S))


def test_a_late_twin_never_goes_where_its_slice_is_under_the_shards_ask():
    """With home's slot free, the late twins (`TWIN_AFTER_S`) go to the machines with the most spare slots: a 234 GiB machine
    with two free slots is the first of them for a shard that fits it, and no twin at all for one whose ask is over it."""
    big = max(g for _, g in CHECK.SHARD_ASKS_GIB)
    docs = {SMALL: machine([{**slot(s), "mem": 300, "trains": True} for s in "tu"]) | {"slice_gib": 234},
            BIG: sliced(604), "m3": sliced(None, HOLDER)}
    assert CHECK.twins([SMALL, BIG, "m3"], docs, BIG, True, CHECK.TRAIN_GB, 200) == ([BIG, SMALL, "m3"], CHECK.TWIN_AFTER_S)
    assert CHECK.twins([SMALL, BIG, "m3"], docs, BIG, True, CHECK.TRAIN_GB, big) == ([BIG, "m3"], CHECK.TWIN_AFTER_S)


def test_with_no_slice_that_holds_the_ask_the_refusal_names_it_and_the_largest_slice():
    docs = {SMALL: sliced(234), "vy-nebius-cpu-7": sliced(300), BIG: sliced(604)}
    got, why, skipped = CHECK.choose([SMALL, "vy-nebius-cpu-7", BIG], docs, True, CHECK.TRAIN_GB, 700)
    assert got is None and len(skipped) == 3
    assert why == (f"no machine's slice holds this shard's 700 GiB ask (the largest is {BIG}'s, 604 GiB): name one whose slice "
                   "(`check.py --slots --json M...`'s slice_gib) holds 700 GiB with --on")
    docs["m4"] = {**sliced(None), "deadline_in_s": 0}                 # unlimited but skipped for its deadline: that reason stands
    got, why, skipped = CHECK.choose([*docs], docs, True, CHECK.TRAIN_GB, 700)
    assert got is None and why == "no machine can take it: " + "; ".join(skipped) and skipped[-1].startswith("m4: its deadline")


def test_a_slice_that_can_t_be_read_skips_only_a_shard_with_an_ask_and_no_limit_fits_any():
    """A whole check (parts None) and a run with no ask go where they went, whatever the slice says; a shard with an ask skips
    a machine whose slice is missing or unread, by that reason; a slice with no limit (null) holds any ask."""
    unread = {SMALL: machine([{**slot("t"), "mem": 300, "trains": True}]), BIG: sliced({"error": "PermissionError: memory.max"})}
    for name in (SMALL, BIG):
        assert CHECK.choose([name], unread, True, CHECK.TRAIN_GB)[0] == name
        assert CHECK.choose([name], unread, True)[0] == name
    assert CHECK.choose([SMALL, BIG], {SMALL: sliced(10), BIG: sliced(604)}, True, CHECK.TRAIN_GB)[0] == SMALL
    got, why, skipped = CHECK.choose([SMALL, BIG], unread, True, CHECK.TRAIN_GB, 390)
    assert got is None and why == "no machine can take it: " + "; ".join(skipped)
    assert skipped == [f"{SMALL}: its slice can't be read (its slots documents carry no slice_gib), and this shard asks 390 GiB",
                       f"{BIG}: its slice can't be read (PermissionError: memory.max), and this shard asks 390 GiB"]
    assert CHECK.choose([SMALL, BIG], {SMALL: sliced(None), BIG: sliced(604)}, True, CHECK.TRAIN_GB, 9999)[0] == SMALL


def test_record_places_a_shard_by_the_ask_it_books_and_refuses_where_none_holds_it(monkeypatch, capsys):
    """`record` works out the shard's ask before it places it, and books what it placed by: the audit's shard of a change that
    meets a Lean input (330 GiB) skips the free 234 GiB machine listed first, and asks 330 there; a whole train check takes
    the small one, as before."""
    monkeypatch.setattr(vqueue, "meets", lambda files, inputs: True)
    docs = {SMALL: sliced(234), BIG: sliced(604)}
    monkeypatch.setattr(CHECK, "read_slots", lambda names: json.loads(json.dumps({n: docs[n] for n in names})))
    monkeypatch.setattr(CHECK, "verdict_url_file", lambda d, **k: None)
    monkeypatch.setattr(CHECK, "lean_deps_url_file", lambda d: None)
    real, launched = subprocess.run, []

    def run(cmd, *a, **k):
        if cmd[:4] == [sys.executable, "-m", "research", "run"]:
            launched.append(cmd)
            return subprocess.CompletedProcess(cmd, 0)
        return real(cmd, *a, **k)

    real_popen = subprocess.Popen

    class Launched:
        def wait(self):
            return 0

    def popen(cmd, *a, **k):
        if cmd[:4] == [sys.executable, "-m", "research", "run"]:
            launched.append(cmd)
            return Launched()
        return real_popen(cmd, *a, **k)

    monkeypatch.setattr(CHECK.subprocess, "run", run)
    monkeypatch.setattr(CHECK.subprocess, "Popen", popen)
    shard = ["--base", "HEAD", "--on", f"{SMALL},{BIG}", "--priority", "--deferred", "lean-audit"]
    assert CHECK.record(shard) == 0
    head = launched[-1][:launched[-1].index("--", launched[-1].index("--on"))]
    assert head[head.index("--on") + 1] == BIG and f"{CHECK.SLOT.RUN_MEM_ENV}={CHECK.ask_gb(330)}" in head
    assert f"check: --on {SMALL},{BIG}: skipping {SMALL}: its slice is 234 GiB, under this shard's 330 GiB ask" in capsys.readouterr().out
    launched.clear()
    assert CHECK.record(["--base", "HEAD", "--on", f"{SMALL},{BIG}", "--priority"]) == 0      # home free: BIG a late twin
    assert [c[c.index("--on") + 1] for c in launched] == [SMALL, BIG]
    docs[BIG] = sliced(300)
    launched.clear()
    assert CHECK.record(shard) == 2 and launched == []
    assert (f"check: --on {SMALL},{BIG} refused: no machine's slice holds this shard's 330 GiB ask (the largest is {BIG}'s, "
            f"300 GiB)") in capsys.readouterr().err


def test_a_machine_whose_slots_can_t_be_read_is_skipped_by_name():
    free = machine([slot("d")])
    docs = {N1: "exit 255: ssh: connect to host 192.0.2.11 port 22: Connection timed out", N2: free}
    assert CHECK.choose([N1, N2], docs) == (N2, CHECK.choose([N2], docs)[1], [f"{N1}: {docs[N1]}"])
    for bad, why in ((machine([slot("a")]) | {"lean": {"error": "Refused: 'audit two' is not `POOL N`"}},
                      "its Lean audit slots can't be read: Refused"),
                     ({"check": {"error": "FileNotFoundError: /workspace/pouw/fill/windows"}, "lean": {"pools": None}},
                      "its check slots can't be read: FileNotFoundError"),
                     (machine([slot("a")], pools=lean(pool="audit")), "lists neither pool check nor any"),
                     (machine([]), "lists no slots"),
                     ({"check": {"slots": []}}, "malformed (KeyError: 'lean')")):
        got, _, skipped = CHECK.choose([N1, N2], {N1: bad, N2: free})
        assert got == N2 and len(skipped) == 1 and skipped[0].startswith(f"{N1}: ") and why in skipped[0], (why, skipped)


def test_a_machine_whose_deadline_is_nearer_than_a_full_check_is_skipped_by_name():
    """A full check placed on a machine that stops before the check would end is cut off, so that machine is skipped."""
    n1 = machine([slot("c", HOLDER)], [waiter()], pools=lean())
    n2 = {**machine([slot("d")]), "deadline_in_s": CHECK.FULL_CHECK_S - 60}
    got, _, skipped = CHECK.choose([N1, N2], {N1: n1, N2: n2})
    assert got == N1 and skipped == [f"{N2}: its deadline is 149 min away, under the 150 min a full check takes"]
    assert CHECK.twins([N1, N2], {N1: n1, N2: n2}, N1) == ([], 0)                 # and it gets no twin
    assert CHECK.choose([N1, N2], {N1: n1, N2: {**n2, "deadline_in_s": CHECK.FULL_CHECK_S + 60}})[0] == N2
    assert CHECK.choose([N1, N2], {N1: n1, N2: {**n2, "deadline_in_s": None}})[0] == N2      # no deadline file


def test_a_check_part_that_starts_at_once_goes_nearer_a_deadline_than_a_full_check():
    """A shard (it carries an ask) takes a free slot on a machine whose deadline is under FULL_CHECK_S but at least PART_S
    away, since it ends before then; one that would wait for a slot there, or a deadline under PART_S, skips the machine by
    name; a whole check keeps FULL_CHECK_S."""
    near = CHECK.PART_S + 60
    free, held = {**sliced(604), "deadline_in_s": near}, {**sliced(604, HOLDER), "deadline_in_s": near}
    assert CHECK.choose([BIG], {BIG: free}, True, CHECK.TRAIN_GB, 200)[0] == BIG
    got, _, skipped = CHECK.choose([BIG], {BIG: held}, True, CHECK.TRAIN_GB, 200)
    assert got is None and skipped[0].startswith(f"{BIG}: its deadline is 91 min away, under the 150 min a part that waits for "
                                                 "a slot may take, and none is free for it now"), skipped
    got, _, skipped = CHECK.choose([BIG], {BIG: {**free, "deadline_in_s": CHECK.PART_S - 60}}, True, CHECK.TRAIN_GB, 200)
    assert got is None and skipped == [f"{BIG}: its deadline is 89 min away, under the 90 min a check part takes"], skipped
    got, _, skipped = CHECK.choose([BIG], {BIG: free}, True, CHECK.TRAIN_GB)
    assert got is None and skipped == [f"{BIG}: its deadline is 91 min away, under the 150 min a full check takes"], skipped


def test_with_no_machine_readable_auto_refuses_and_launches_nothing(monkeypatch, capsys):
    monkeypatch.setattr(CHECK, "read_slots", lambda names: {n: CHECK.Unreachable("exit 255: no route to host") for n in names})
    calls = []
    monkeypatch.setattr(CHECK.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", ""))
    assert CHECK.choose([N1, N2], {N1: "x", N2: "y"})[0] is None
    assert CHECK.record(["--on", "auto"]) == CHECK.UNPLACED_RC and [c for c in calls if c[0] != "git"] == []
    out = capsys.readouterr()
    assert out.err.splitlines()[-1] == (f"check: --on auto refused: no machine can take it now: {N1}: exit 255: no route to "
                                        f"host; {N2}: exit 255: no route to host; nothing launched")


def test_record_on_auto_or_a_list_launches_on_the_machine_chosen(monkeypatch, capsys):
    docs = {N1: machine([slot("c", HOLDER)], [waiter()], pools=lean()), N2: machine([slot("d")])}
    monkeypatch.setattr(CHECK, "verdict_url_file", lambda d, **k: None)
    asked = []
    monkeypatch.setattr(CHECK, "read_slots", lambda names: asked.append(names) or {n: docs[n] for n in names})
    monkeypatch.setattr(CHECK, "lean_deps_url_file", lambda d: None)
    calls = []
    monkeypatch.setattr(CHECK.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", ""))
    class Popen:
        def __init__(self, cmd, **kw):
            calls.append(cmd)

        def wait(self):
            return 0

    monkeypatch.setattr(CHECK.subprocess, "Popen", Popen)
    assert CHECK.record(["--on", "auto", "--priority"]) == 0
    cmd = calls[-2]                                                                # the pick's, then its delayed twin's
    assert asked[-1] == [N1, N2] and cmd[cmd.index("--on") + 1] == N2 and cmd.count("--on") == 1
    assert cmd[cmd.index("--") + 1:][:4] == ["python3", "tools/check/slot.py", "--priority", "--twin"]
    assert f"check: --on auto: {N2}: a check slot and a Lean check slot are free (check slots: d free" in capsys.readouterr().out
    assert CHECK.record(["--on", f"{N1},{N2}"]) == 0 and asked[-1] == [N1, N2]
    assert calls[-2][calls[-2].index("--on") + 1] == N2
    assert CHECK.record(["--on", N1]) == 0 and len(asked) == 2                     # one machine named: no reading
    assert calls[-1][calls[-1].index("--on") + 1] == N1 and "--twin" not in calls[-1]


def test_with_no_slot_free_anywhere_auto_launches_twins_on_every_machine_that_can_run_it(monkeypatch, capsys):
    """A check placed when no slot is free waits in each line as twins (`slot.py --twin`) and runs in the first slot to free,
    rather than in one machine's line while another's slot frees."""
    docs = {N1: machine([slot("c", HOLDER)], [waiter()], pools=lean()), N2: machine([slot("d", HOLDER)])}
    monkeypatch.setattr(CHECK, "read_slots", lambda names: {n: docs[n] for n in names})
    monkeypatch.setattr(CHECK, "lean_deps_url_file", lambda d: None)
    monkeypatch.delenv("RESEARCH_LANE", raising=False)
    monkeypatch.delenv("RESEARCH_AGENT_URL", raising=False)
    calls, launched, rcs = [], [], []
    monkeypatch.setattr(CHECK.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", ""))

    class Popen:
        def __init__(self, cmd, **kw):
            launched.append(cmd)
            self.rc = rcs[len(launched) - 1]

        def wait(self):
            return self.rc

    monkeypatch.setattr(CHECK.subprocess, "Popen", Popen)
    rcs[:] = [CHECK.SLOT.NOT_STARTED, 0]
    assert CHECK.record(["--on", "auto"]) == 0                                    # the twin that ran passed
    assert [c[c.index("--on") + 1] for c in launched] == [N2, N1]                  # choose's pick (fewest ahead) holds the claims
    pair = launched[0][launched[0].index("--twin") + 1]
    assert [c[c.index("--") + 1:][:5] for c in launched] == [["python3", "tools/check/slot.py", "--twin", t, "--"]
                                                             for t in (pair, f"{pair}@{N2}")]   # both join their lines at once
    out = capsys.readouterr().out
    assert f"check: --on: twins {pair} on {N2}, {N1}: the first to take a check slot runs" in out and "join their lines after" not in out
    launched.clear()
    rcs[:] = [1, CHECK.SLOT.NOT_STARTED]
    assert CHECK.record(["--on", "auto"]) == 1                                    # it ran and failed
    launched.clear()
    docs[N1] = "exit 255: no route to host"                                       # one machine left: it waits there alone
    assert CHECK.record(["--on", "auto"]) == 0 and launched == [] and "--twin" not in calls[-1]


def test_with_a_slot_free_on_its_pick_a_check_twins_on_every_other_machine_that_join_their_lines_only_after_a_delay(
        monkeypatch, capsys):
    """A shard placed beside a free slot that a check or memory takes before it does would wait out that machine's line alone
    while another machine's slot stood free. It twins on every machine that can run it; the twins off its pick join their lines
    only after TWIN_AFTER_S (`slot.py --twin-after`), so a shard that took its place costs no other line a waiter."""
    docs = {N1: machine([slot("c")], pools=lean()), N2: machine([slot("d", HOLDER)])}
    monkeypatch.setattr(CHECK, "read_slots", lambda names: {n: docs[n] for n in names})
    monkeypatch.setattr(CHECK, "lean_deps_url_file", lambda d: None)
    monkeypatch.setattr(CHECK, "verdict_url_file", lambda d, **k: None)
    monkeypatch.delenv("RESEARCH_LANE", raising=False)
    monkeypatch.delenv("RESEARCH_AGENT_URL", raising=False)
    launched = []
    monkeypatch.setattr(CHECK.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", ""))

    class Popen:
        def __init__(self, cmd, **kw):
            launched.append(cmd)
            self.rc = 0 if len(launched) == 1 else CHECK.SLOT.NOT_STARTED       # home ran; the delayed twin left unstarted

        def wait(self):
            return self.rc

    monkeypatch.setattr(CHECK.subprocess, "Popen", Popen)
    assert CHECK.record(["--on", f"{N2},{N1}"]) == 0
    assert [c[c.index("--on") + 1] for c in launched] == [N1, N2]                  # its pick, with the slot free, holds the claims
    pair = launched[0][launched[0].index("--twin") + 1]
    wraps = [c[c.index("--") + 1:] for c in launched]
    assert [w[:w.index("--") + 1] for w in wraps] == [
        ["python3", "tools/check/slot.py", "--twin", pair, "--"],
        ["python3", "tools/check/slot.py", "--twin", f"{pair}@{N1}", "--twin-after", str(CHECK.TWIN_AFTER_S), "--"]]
    assert (f"check: --on: twins {pair} on {N1}, {N2}: the first to take a check slot runs, and the others leave their line "
            f"(exit 75, not started); {N1} has a slot free, so the others join their lines after {CHECK.TWIN_AFTER_S} s, and "
            "only if none has started by then") in capsys.readouterr().out
    assert CHECK.slot_wrap(False, "p1") == ["python3", "tools/check/slot.py", "--twin", "p1", "--"]


def test_with_a_slot_free_at_home_late_twins_go_to_the_two_machines_with_most_slots_free_and_with_none_to_every_machine():
    """Each delayed twin ships its tree and makes its clone at the launch, though it mostly never joins a line, on machines
    whose inodes run short: a check with a free slot at home twins on LATE_TWINS others at most, those with the most slots free
    for it (free, less the waiters ahead), ties in its list's order. A check with none free at home twins on every machine at
    once, as before."""
    assert CHECK.LATE_TWINS == 2
    m = ["m0", "m1", "m2", "m3", "m4", "m5"]
    docs = {"m0": machine([slot("a")]),                                            # home: a slot free
            "m1": machine([slot("a", HOLDER)]),                                     # 0 free
            "m2": machine([slot("a"), slot("b")], [waiter(priority=True)]),         # 2 free, 1 ahead: 1
            "m3": machine([slot("a"), slot("b"), slot("c", HOLDER)]),               # 2 free
            "m4": machine([slot("a")]),                                            # 1 free, after m2 in the list
            "m5": machine([slot("a", HOLDER)], [waiter(priority=True), waiter()])}   # 0 free, 1 ahead (a train's): -1
    assert [CHECK.spare(docs[n], True) for n in m] == [1, 0, 1, 2, 1, -1]
    assert CHECK.twins(m, docs, "m0", True) == (["m0", "m3", "m2"], CHECK.TWIN_AFTER_S)
    assert CHECK.twins(["m0", "m1"], docs, "m0", True) == (["m0", "m1"], CHECK.TWIN_AFTER_S)
    docs["m0"] = machine([slot("a", HOLDER)])                                       # home full: every machine, at once
    assert CHECK.twins(m, docs, "m0", True) == (m, 0)


def test_a_quick_tier_on_auto_goes_where_a_check_slot_is_free_whatever_its_lean_audit_slots():
    """A quick tier must not wait past its timeout in one machine's line while another has free check slots. The quick tier
    takes no Lean audit slot, so a machine whose Lean slots are all held, or can't be read, is no worse for it."""
    from research import queue as Q

    n1 = machine([slot("a", HOLDER), slot("c", HOLDER)], [waiter() for _ in range(10)], pools=lean())
    n2 = machine([slot("d"), slot("e", HOLDER)], pools=lean(free=0, waiting=2))
    got, why, twins, _ = Q.place("auto", ROOT, read=lambda names: {N1: n1, N2: n2})
    assert twins == [] and got == N2 and why.startswith("a check slot and a Lean check slot are free (check slots: d free, e held; 0 waiting ahead")
    assert CHECK.choose([N1, N2], {N1: n1, N2: n2})[1].startswith("the fewest waiting ahead")       # a check's pick: no room on n2
    n2_lean_unread = n2 | {"lean": {"error": "PermissionError: /workspace/research/locks/lean-slots"}}
    assert Q.place(f"{N1},{N2}", ROOT, read=lambda names: {N1: n1, N2: n2_lean_unread})[:3:2] == (N2, [N2, N1]), \
        "a twin waits in the other line too, as check.py's `twins` places a check's"
    got, why, *_ = Q.place(f"{N1},{N2}", ROOT, read=lambda names: {n: "exit 255: no route to host" for n in names})
    assert got is None and why == f"no machine can take it: {N1}: exit 255: no route to host; {N2}: exit 255: no route to host"


def test_a_quick_tier_with_priority_takes_a_slot_only_train_checks_take_and_a_lane_check_does_not():
    """The loop's quick tier runs with priority (`landing.quick_launch`), so a machine whose slots are all only=trains is free for
    it; placed as a lane check it is refused there, and placed by sha instead it went to a stopped machine as often as not."""
    from research import queue as Q

    trains = machine([{**slot("d"), "trains": True}, {**slot("e", HOLDER), "trains": True}])
    stopped = CHECK.Unreachable("it is marked stopped since 2026-12-15T14:32:45Z in the register")
    docs = {N1: trains, N2: stopped}
    got, why, *_ = Q.place(f"{N2},{N1}", ROOT, read=lambda names: docs)
    assert got is None and "only=trains" in why and "marked stopped" in why
    got, why, twins, _ = Q.place(f"{N2},{N1}", ROOT, read=lambda names: docs, priority=True)
    assert got == N1 and why.startswith("a check slot and a Lean check slot are free") and N2 not in twins


def test_read_slots_runs_the_payload_on_each_machine_and_names_why_one_can_t_be_read():
    from research.remote import Refused

    good = machine([slot("d")])
    answers = {"m-ok": subprocess.CompletedProcess([], 0, json.dumps(good).encode(), b""),
               "m-down": subprocess.CompletedProcess([], 255, b"", b"Warning: ...\nssh: connect to host 10.0.0.1 port 22: No route to host\n"),
               "m-garbled": subprocess.CompletedProcess([], 0, b"Traceback", b""),
               "m-list": subprocess.CompletedProcess([], 0, b"[]", b"")}
    seen = []

    def reach(name):
        if name == "m-unlisted":
            raise Refused(f"machine {name!r} is not in the registry; only listed machines may be used")
        return ["ssh", f"research@{name}", "python3 -"]

    def run(argv, payload):
        seen.append((argv, payload))
        if argv[1] == "research@m-slow":
            raise subprocess.TimeoutExpired(argv, CHECK.SLOTS_TIMEOUT_S)
        return answers[argv[1].split("@")[1]]

    names = ["m-ok", "m-down", "m-garbled", "m-list", "m-unlisted", "m-slow", "m-stopped"]
    stopped = "it is marked stopped since 2026-12-04T15:00:00Z in the register"
    got = CHECK.read_slots(names, reach=reach, run=run, marked=lambda n: stopped if n == "m-stopped" else None)
    assert list(got) == names and got["m-ok"] == good and got["m-stopped"] == stopped
    assert got["m-down"] == "exit 255: ssh: connect to host 10.0.0.1 port 22: No route to host"
    assert got["m-garbled"] == "its answer is not JSON: b'Traceback'" and got["m-list"].startswith("its answer is not a JSON object")
    assert got["m-unlisted"] == "machine 'm-unlisted' is not in the registry; only listed machines may be used"
    assert got["m-slow"] == f"no answer in {CHECK.SLOTS_TIMEOUT_S} s"
    assert {p for _, p in seen} == {CHECK.slots_payload()} and len(seen) == 5
    assert {n for n, why in got.items() if isinstance(why, CHECK.Unreachable)} == {"m-down", "m-unlisted", "m-slow", "m-stopped"}


def test_a_machine_is_reached_as_research_run_reaches_it(tmp_path, monkeypatch):
    """The registry entry `research run --on` resolves (bound to project verity), over its ssh target, with no prompt."""
    from research.pods import runpod
    from research.remote import Refused

    monkeypatch.setattr(runpod, "SSH_KEY", tmp_path / "key")
    monkeypatch.setattr(runpod, "KNOWN_HOSTS", tmp_path / "known_hosts")
    monkeypatch.delenv("RUNPOD_SSH_KEY_B64", raising=False)
    machines = {N1: {"provider": "ssh", "host": "192.0.2.11", "user": "research", "project": "verity"},
                "other": {"provider": "ssh", "host": "10.0.0.2", "project": "veritor"}}
    argv = CHECK.reach(N1, machines)
    assert argv[0] == "ssh" and argv[-2:] == ["research@192.0.2.11", "python3 -"]
    assert argv[argv.index("-i") + 1] == str(tmp_path / "key") and argv[argv.index("-p") + 1] == "22"
    assert {"BatchMode=yes", "ConnectTimeout=15", f"UserKnownHostsFile={tmp_path / 'known_hosts'}"} <= set(argv)
    with pytest.raises(Refused, match="belongs to project"):
        CHECK.reach("other", machines)
    with pytest.raises(Refused, match="is not in"):
        CHECK.reach("vy-nebius-9", machines)


def _hold(path: Path) -> int:
    fd = os.open(path, os.O_RDWR | os.O_CREAT)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return fd


def test_the_payload_reads_both_files_from_stdin_where_neither_script_is_on_disk(tmp_path):
    """The real program a machine runs (`python3 -`), from a directory without slot.py beside it: lean_slot.py takes the slot.py
    loaded before it rather than its own file's neighbour."""
    locks = tmp_path / "locks"
    locks.mkdir()
    (locks / "slots").write_text(f"c 8-31\na 32-63 windows={tmp_path / 'windows'} lead=30\n")
    (tmp_path / "windows").write_text("2099-01-01T00:00Z 30 # far off\n")
    (locks / "lean-slots").write_text("check 2\naudit 2\n")
    held = [_hold(locks / "check-c.lock"), _hold(locks / "lean-check-0.lock")]
    env = {"PATH": os.environ["PATH"], "CHECK_SLOTS": str(locks / "slots"), "LEAN_SLOTS": str(locks / "lean-slots")}
    floors = b"DISK_MIN_INODES, DISK_MIN_GB = 400_000, 50"      # the payload reads the machine's own disks, which this test can't set
    assert floors in (payload := CHECK.slots_payload())
    payload = payload.replace(floors, b"DISK_MIN_INODES, DISK_MIN_GB = 0, 0")
    absent = f"slot.Path({str(tmp_path / 'absent')!r})"
    unread = payload.replace(b'"slice_gib": doc(slot.slice_gib)', f'"slice_gib": doc(lambda: slot.slice_gib({absent}))'.encode())
    assert unread != payload               # the slice read raising, as where /proc/self/cgroup can't be read: an error, and a skip
    gone = json.loads(subprocess.run([sys.executable, "-"], input=unread, cwd=tmp_path, env=env, capture_output=True, check=True).stdout)
    assert gone["slice_gib"]["error"].startswith("FileNotFoundError: ")
    gone["deadline_in_s"] = None
    with pytest.raises(ValueError, match=r"its slice can't be read \(FileNotFoundError: .*\), and this shard asks 390 GiB"):
        CHECK.placement(gone, True, None, 390)
    r = subprocess.run([sys.executable, "-"], input=payload, cwd=tmp_path, env=env, capture_output=True, check=True)
    doc = json.loads(r.stdout)
    doc["deadline_in_s"] = None             # the payload reads the machine's own /etc/research/deadline, which this test can't set
    assert doc["slice_gib"] is None or type(doc["slice_gib"]) is int     # and this host's cgroups (`slot.slice_gib`'s own test)
    assert [(s["name"], s["holder"]["pid"] if s["holder"] else None, s["blocked"]) for s in doc["check"]["slots"]] == [
        ("c", os.getpid(), None), ("a", None, None)]
    pools = doc["lean"]["pools"]
    assert [s["holder"]["pid"] if s["holder"] else None for s in pools["check"]["slots"]] == [os.getpid(), None]
    assert CHECK.placement(doc) == (True, 0, "check slots: c held, a free; 0 waiting ahead; Lean check: 1 of 2 free")
    (locks / "lean-slots").write_text("check two\n")
    doc = json.loads(subprocess.run([sys.executable, "-"], input=payload, cwd=tmp_path, env=env,
                                    capture_output=True, check=True).stdout)
    assert doc["lean"]["error"].startswith("Refused: ") and doc["check"]["slots"][0]["name"] == "c"
    for fd in held:
        os.close(fd)


def test_the_view_shows_each_machine_s_slots_windows_lean_slots_and_waiters_then_auto_s_pick(capsys):
    window = {"start": "2026-10-03T18:05Z", "minutes": 20, "starts_in_min": 15, "note": "served qwen3-8b timed"}
    n1 = machine([slot("c", HOLDER), slot("a")], [waiter(priority=True, by="lander")], pools=lean(free=1, waiting=1))
    n2 = machine([slot("d", blocked="window 2026-10-03T18:05Z (20 min) is open or starts within 30 min", upcoming=[window])])
    assert CHECK.slots_view([], read=lambda names: {N1: n1, N2: n2}) == 0
    out = capsys.readouterr().out.splitlines()
    assert out == [
        f"{N1} (at 2026-10-03T17:50Z)",
        "  check c  cores 0-47  held since 2026-10-03T17:10Z (40 min; waited 10 min), run r-held, tree 6b3d704c86b3, by bc-1",
        "  check a  cores 0-47  free",
        "  check line: 1 waiting (1 with priority): since 2026-10-03T17:40Z (10 min), run r-wait, by lander, priority",
        "  Lean check: 1 of 2 free; check/1 held since 2026-10-03T17:10Z (40 min; waited 10 min), run r-held, tree 6b3d704c86b3, "
        "by bc-1; "
        "1 waiting: since 2026-10-03T17:40Z (10 min), run r-wait, by proofs",
        f"{N2} (at 2026-10-03T17:50Z)",
        "  check d  cores 0-47  free; blocked: window 2026-10-03T18:05Z (20 min) is open or starts within 30 min",
        "    window 2026-10-03T18:05Z (20 min), starts in 15 min: served qwen3-8b timed",
        "  check line: nobody waiting",
        "  Lean audit slots: no limit (/workspace/research/locks/lean-slots): audits run unslotted",
        f"--on auto would take {N2}: the fewest waiting ahead, as no machine has a check slot and a Lean check slot free "
        "(check slots: d blocked; 0 waiting ahead; no Lean audit limit)"]
    assert CHECK.slots_view(["--json", N2], read=lambda names: {n: n2 for n in names}) == 0
    assert json.loads(capsys.readouterr().out) == {N2: n2}
    assert CHECK.slots_view(["m"], read=lambda names: {"m": CHECK.Unreachable("exit 255: ssh")}) == 1
    assert capsys.readouterr().out.splitlines() == ["m: can't be read: exit 255: ssh", "--on m would refuse: no machine can take it now: m: exit 255: ssh"]
    unrecorded = {k: v for k, v in HOLDER.items() if k in ("pid", "since", "minutes", "cmd", "run")}     # no record of the slot's taking
    assert CHECK.slots_block(N1, machine([slot("c", unrecorded)]))[1] == (
        "  check c  cores 0-47  held for a time not recorded (its process started 2026-10-03T17:00Z, 50 min ago), run r-held")
    assert CHECK.slots_view(["--bogus"]) == 2


def test_checks_placed_at_once_go_to_different_machines_until_each_shows_in_its_line(tmp_path):
    """Parallel launches must not all read one machine's one free slot as theirs and queue there while another machine's
    slot stands free."""
    docs = {N1: machine([slot("a")]), N2: machine([slot("b")])}
    def read(names):
        return json.loads(json.dumps({n: docs[n] for n in names}))
    path, t = tmp_path / "placed.json", [1000.0]
    first = CHECK.place([N1, N2], "a" * 40, True, read=read, path=path, now=lambda: t[0])[1]
    second = CHECK.place([N1, N2], "b" * 40, True, read=read, path=path, now=lambda: t[0])[1]
    assert (first, second) == (N1, N2)
    assert CHECK.place([N1, N2], "a" * 40, True, read=read, path=path, now=lambda: t[0])[1] == N1     # a relaunch: its own claim
    docs[N1] = machine([slot("a", HOLDER | {"tree": "/workspace/research/src/" + "a" * 40})])
    docs[N2] = machine([slot("b")])
    got = CHECK.place([N1, N2], "c" * 40, True, read=read, path=path, now=lambda: t[0])  # a runs; b's claim holds N2:
    assert got[1] == N1 and CHECK.twins([N1, N2], got[0], N1, True) == ([N1, N2], 0)                  # no room: twins at once
    t[0] += CHECK.PLACED_S                                                                              # until b's claim expires
    assert CHECK.place([N1, N2], "d" * 40, True, read=read, path=path, now=lambda: t[0])[1] == N2


def test_a_candidates_shards_launched_together_each_take_a_free_slot_and_never_one_a_sibling_was_placed_on(tmp_path):
    """The queue launches a candidate's shards at once, all of one commit, each on its own machines first and then every other
    (the lists `research.landing.shard_machines` gives two shards over four machines).  A shard whose own machines are busy
    takes a free slot on another's rather than waiting; and a slot a sibling was just placed on (its run not yet in the line)
    is no free slot for it, else it would wait there behind the sibling while another machine's slot freed."""
    on = ["m1", "m2", "m3", "m4"]
    s1, s2 = ["m1", "m3", "m2", "m4"], ["m2", "m4", "m3", "m1"]
    sha, t = "e" * 40, [1000.0]

    def placed(free: set[str], tag: str) -> tuple[tuple[str | None, int], tuple[str | None, int]]:
        docs = {m: machine([slot(m, None if m in free else HOLDER)]) for m in on}
        path = tmp_path / f"placed-{tag}.json"
        out = []
        for spec, names in (("1/2", s1), ("2/2", s2)):
            got = CHECK.place(names, sha, True, read=lambda ns: json.loads(json.dumps({n: docs[n] for n in ns})), path=path,
                              now=lambda: t[0], min_mem=CHECK.TRAIN_GB, shard=spec)
            both, after = CHECK.twins(names, got[0], got[1], True, CHECK.TRAIN_GB)
            assert both[0] == got[1] and len(both) == (1 + CHECK.LATE_TWINS if after else len(names))   # its pick first
            out.append((got[1], after))
        return out[0], out[1]

    late = CHECK.TWIN_AFTER_S
    assert placed({"m1", "m2"}, "own") == (("m1", late), ("m2", late))             # each on its own free slot
    assert placed({"m1", "m3"}, "fallback") == (("m1", late), ("m3", late))        # shard 2's own busy: shard 1's free m3
    assert placed({"m1"}, "sibling") == (("m1", late), ("m2", 0))                  # one free slot, shard 1's: shard 2's twins
                                                                                     # join every line at once


def test_a_machine_the_register_marks_stopped_is_named_so_and_never_reached(monkeypatch, capsys):
    from research.pods import registry

    marks = {N1: {"stopped_since": "2026-12-04T15:00:00Z"}, N2: {"unreachable_since": "2026-12-04T15:00:00Z"}}
    monkeypatch.setattr(registry, "recorded", lambda name, path: marks.get(name))
    assert CHECK.stopped_mark(N1) == "it is marked stopped since 2026-12-04T15:00:00Z in the register"
    assert CHECK.stopped_mark(N2) is None and CHECK.stopped_mark("m-unregistered") is None
    monkeypatch.setattr(registry, "recorded", lambda name, path: (_ for _ in ()).throw(OSError("unreadable")))
    assert CHECK.stopped_mark(N1) is None
    from research import remote
    assert capsys.readouterr().err == (f"check: the register {remote.machines_path()} can't be read for {N1}'s stopped mark "
                                       "(OSError: unreadable); its slots are read instead\n")


def _refused(monkeypatch, capsys, docs, on):
    monkeypatch.setattr(CHECK, "read_slots", lambda names: {n: docs[n] for n in names})
    monkeypatch.setattr(CHECK, "stopped_mark", lambda name: None)
    calls = []
    monkeypatch.setattr(CHECK.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", ""))
    rc = CHECK.record(["--on", on])
    assert [c for c in calls if c[0] != "git"] == []
    return rc, capsys.readouterr().err.splitlines()[-1]


def test_a_launch_every_machine_of_which_is_skipped_for_its_state_refuses_naming_each_reason_with_its_own_exit(monkeypatch,
                                                                                                           capsys):
    """Each machine skipped for its deadline, no ssh reaching it or the register's stopped mark: the refusal names
    each machine's reason, not that no machine's slots could be read, and exits `UNPLACED_RC`, which the verified queue reads
    as a launch that placed nothing through no fault of the commit's. A machine whose configuration refuses the check makes
    it the plain refusal."""
    near = {**machine([slot("d")]), "deadline_in_s": 142 * 60}
    docs = {N1: near, N2: near, "m3": CHECK.Unreachable("it is marked stopped since 2026-12-04T15:00:00Z in the register"),
            "m4": machine([])}
    rc, line = _refused(monkeypatch, capsys, docs, f"{N1},{N2}")
    deadline = "its deadline is 142 min away, under the 150 min a full check takes"
    assert (rc, line) == (CHECK.UNPLACED_RC, f"check: --on {N1},{N2} refused: no machine can take it now: {N1}: {deadline}; "
                                              f"{N2}: {deadline}; nothing launched")
    rc, line = _refused(monkeypatch, capsys, docs, f"{N1},m3")
    assert rc == CHECK.UNPLACED_RC and "m3: it is marked stopped since 2026-12-04T15:00:00Z in the register; nothing" in line
    rc, line = _refused(monkeypatch, capsys, docs, f"{N1},m4")
    assert (rc, line) == (2, f"check: --on {N1},m4 refused: no machine can take it: {N1}: {deadline}; "
                             f"m4: {machine([])['check']['file']} lists no slots; nothing launched")


def test_a_launch_every_machine_of_which_fails_its_slot_program_is_the_commits_refusal_counted_with_exit_2(monkeypatch,
                                                                                                         capsys):
    """The slot program is the commit's own (`slots_payload` inlines its slot.py and lean_slot.py), so a machine reached whose
    program exits nonzero, answers what isn't JSON or a document `{"error": ...}` refuses with exit 2, which the verified queue
    counts, as a commit that breaks its slot program is ejected; reaching no machine is `UNPLACED_RC`."""
    unread = {**machine([slot("d")]), "check": {"error": "AttributeError: module has no attribute 'status_doc'"}}
    docs = {N1: "exit 1: NameError: name 'SLOT_SRC' is not defined", N2: "its answer is not JSON: b'Traceback'", "m3": unread,
            "m4": CHECK.Unreachable("exit 255: ssh: connect to host m4 port 22: No route to host")}
    for on in (f"{N1},m4", f"{N2},m4", "m3,m4"):
        rc, line = _refused(monkeypatch, capsys, docs, on)
        assert rc == 2 and line.startswith(f"check: --on {on} refused: no machine can take it: "), line
    assert "m3: its check slots can't be read: AttributeError" in line
    assert CHECK.choose(["m4"], docs)[1].startswith(f"{CHECK.UNPLACED}: m4: exit 255")


def test_a_launch_on_one_machine_the_register_marks_stopped_refuses_with_the_unplaced_exit(monkeypatch, capsys):
    monkeypatch.setattr(CHECK, "stopped_mark", lambda name: "it is marked stopped since 2026-12-04T15:00:00Z in the register")
    calls = []
    monkeypatch.setattr(CHECK.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", ""))
    assert CHECK.record(["--on", N1]) == CHECK.UNPLACED_RC and [c for c in calls if c[0] != "git"] == []
    assert capsys.readouterr().err.splitlines()[-1] == (
        f"check: --on {N1} refused: no machine can take it now: {N1}: it is marked stopped since 2026-12-04T15:00:00Z in the "
        "register; nothing launched")


def test_the_verified_queue_reads_a_train_whose_check_placed_nothing_by_its_exit():
    """train.sh says check.py's exit on the last line of its output, where `vqueue.UNPLACED_RE` finds `UNPLACED_RC`."""
    from research.vqueue import UNPLACED_RE

    said = 'echo "train: check.py exited $rc before launching a run'
    assert said in (ROOT / "tools" / "check" / "train.sh").read_text()
    line = said.removeprefix('echo "').replace("$rc", str(CHECK.UNPLACED_RC)) + "; see /tmp/train.log"
    assert UNPLACED_RE.search(line) and not UNPLACED_RE.search(line.replace(str(CHECK.UNPLACED_RC), "2"))
