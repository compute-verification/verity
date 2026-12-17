"""The verified queue: `main` moves only to a candidate tree with no new failure: each gating task passed or fails on its base.
Where the land verdicts gate (the loop's `--gate verdict`), a plain candidate's gating task is the quick tier on its own merge,
and `main`'s whole check follows its landing (`culprit`).

A candidate is `main`'s tip, or the candidate below it, with one `Queue: #N` merge per member on top (built by `Queue._merge`), pushed
to `queue/<sha12>` and checked by graph2 as `ready:<sha>`.  Its verdict decides what happens:

    pass     `main` fast-forwards to it, so its members are on `main` and the candidate above it now sits on `main`
    fail     a failure its base has too (at its base's key, with its failing tests among the base's, or as a read outside its
             task's declared inputs that the base's task makes too, whatever files) is inherited and blames nobody: a candidate whose every failure is inherited passes once every other gating task has, so `main`'s
             reds only shrink, and each is rung once (`Red`).  The members whose changed files meet one of its own failures'
             inputs are the suspects: one suspect is ejected (its ready mark withdrawn, its owner told which tasks failed),
             several are bisected; none meeting them makes every member a suspect, and the failed keys are rerun once,
             afresh, before the candidate and those above it are dropped: a lone member's, and, once, a candidate of several,
             unless a passing rerun of the same test was recorded within 24 hours.  It and the candidates above it are dropped
             and, in the same tick, built
             again in order without the suspects (`_restack`), which go into the batches after them.
             A fail that names no failed task is rung, and nothing else happens.
    infra    an infra outcome is never a red and never blames a PR: `main` stays, the check is enqueued again at every
             reading (its run beside it on other machines of its shard's set where it has them), and infra is rung from
             `rings` enqueues on (2 at most), in words that change only with the erring tasks, so the loop tells infra once
             for each set; a listing failure is handled alike.  A failed task whose records say its machine failed it
             (`MACHINE_KINDS`: a timeout, a kill, a full disk or no memory, a shared store's or build tree's state) is an
             infra error, not a failure, unless its base fails it too; a test that failed or flaked is a failure.  With
             `tree_ejects`, infra errors graph2 saw on two or more nodes (`tree`) follow the tree: they are bisected like a
             fail, on the members whose files meet their inputs, else on every member, and eject a lone member.  Without
             it, the default, infra that persists until infra is rung, from runs that started the candidate's own steps,
             splits a multi-member candidate the same way to find a tree that breaks machines, ejecting nobody and recorded
             as infra (an `infra-split` outcome, `INFRA_SPLIT`: its suspects capped as a fail's are, no red against any
             of them; `main`'s own reds it shows are rung as a fail's are): a lone member
             whose check keeps erring is rung to its owner and set aside behind the other PRs while any waits or it isn't
             marked at the head it was built at (`infra` outcome; set aside again, nobody is rung), else retried.
             Infra from launches that started none of the candidate's steps (`Failed.launch`: no run registered, a twin
             that never took a slot, a run that ended before any step, as check.py refusing its own plan does) points at
             the machines or the loop's own configuration, not the members: the check is enqueued again and infra rung from
             `rings` on, and no candidate is split for it, however often; a lone member is set aside for it only after
             `launch_tries` readings.  A candidate above the lowest whose check ended in such infra alone is enqueued
             again in that tick, once, so launches that never started rerun side by side rather than one candidate at a
             time; what follows a second reading waits until it is the lowest.  A launch that placed nothing for its
             machines' state (`_unplaced`: each machine of the set skipped for its deadline, unreachable or marked
             stopped) is no reading of the candidate's: its check, and each above it, is enqueued again each tick,
             uncounted (`Retry.unplaced`), nobody is set aside or split, and infra is rung once
    pending  wait; a check still pending `pending_s` after its first enqueue, or its last enqueue after a launch that
             placed nothing (`Candidate.enqueued`), is enqueued again, and rung at twice that

A batch with a member that changes Lean, a lock or a spec (`Ready.lean`) has its lock records regenerated before its check, as
drive's lock run regenerated them once such a change landed (`Build.records`): it is staged off main's chain, its members
merged onto the chain's top, and its records run, drive's lock run on that tree, runs there (`Candidate.waits`).  Nothing is
built on a staged batch and it counts toward no `depth`, so the chain goes on filling with batches of PRs with no Lean change
while the run runs; only no second Lean batch is staged meanwhile, and no PR changing a Lean input (`Ready.lean_input`) is
taken until the staged batch is on the chain, so none built beside it changes the Lean inputs of the top it goes onto.  Once
the run passed, the chain has room and every candidate on the chain that lands on the quick tier (its members all
`Snapshot.plain`) has passed it, so a red under the batch can't cost its check, the batch goes onto the chain's top (`Commit`;
while one is pending nothing is built on the chain, which drains, `Wait` saying so): as staged when that top is still its
base, else its members merged again onto it, and checked there with its records included, on a records commit of what the
run regenerated, whatever its records change of what a guarantee says, or as built when it regenerated nothing.  Records
regenerated on one tree go onto another only when the two trees' Lean inputs are the same (`vqueue_slim.lean_key`), which
are all the records depend on; else (a change below it left the chain, or `main` moved elsewhere) the batch is staged again
there, its records run first again.  A run that ended in infra is launched once more (`Regenerate`).  One that failed or
ended in infra twice refuses them: the staged batch is dropped and its Lean members are ejected, and infra is rung of
infra.  A launch that placed nothing for its machines' state (`RecordsRun.unplaced`) is no infra of the batch's: it is
launched again each tick, uncounted, and infra is rung once.  A records commit still held `pending_s` after it was first drops its staged batch, whose members are built again.
The tick that stages a batch builds the PRs with no Lean change beside it, and the tick that puts one on the chain builds on
it there (`Build.after`).

Where the land verdicts gate (`Snapshot.apart`), a batch needing the whole check, a Lean one too when no records run starts
(with one it is staged as above), never sits below plain candidates: it is built apart (`Build.apart`), on `main` off main's chain, and its whole check runs
there while plain candidates go on building and landing on the chain; it takes a place under `depth`.  Once it passed it goes
onto the chain's top (`Commit`): on its own base as it is, else its members merged again onto that top, where the quick tier
gates the merge as it gates a plain candidate when the merge's Lean inputs are those its check saw (else the merge takes the
whole check), and `main`'s whole check after the landing reverts a culprit.  With records runs, no Lean batch is staged while
a candidate built apart holds a PR changing a Lean input, as none is built beside a staged batch, so a staged batch's records
always carry onto the top it goes onto.  A member that
doesn't merge, or isn't marked at the head it was checked at, sends its members back to building.

`decide` is the whole policy: a pure function from a `Snapshot` (what the refs, the labels and graph2's results say now) to
the `Action`s that bring the world closer to it.  The loop builds the snapshot, applies the actions and keeps nothing between
ticks but what the next snapshot reads (the refs, the labels, graph2's results, and the outcomes it recorded), so a restart
repeats nothing that matters: a candidate's ref is named by its sha and enqueueing a check twice queues it once.

Only the lowest candidate's verdict is read whole: one above it is checked on a base that may still fail, so its pass counts
once the candidates below it are on `main`, in the tick that advances to the one below it too: a tick advances through the
passed candidates at the chain's bottom in order, one `Advance` and drop each, up to the first that hasn't passed.  Its fail
counts at once, as the lowest's would, once its base's word on each of its own failures is known (`Failed.base_tests`), or,
for a failure whose inputs meet its own members and none below it, `main`'s (`Failed.main_tests`, `_said`).  Until then it
is built again at once on its base without its suspects, who wait for its base's check: when that passes they are
bisected as a fail's suspects, and when its base leaves main's chain otherwise or lands on inherited failures, the failure
maybe its base's, they go back in (`_unsaid`).  The lowest fail
on the chain is the one read, and nothing is built on a candidate that failed.  A fail is read as soon as a gating task has
failed, while others still run (not `Verdict.ended`), unless each of its failures is inherited.  Bisecting keeps no state of
its own: a suspect's limit (half the suspects of the newest failed or infra-split outcome it was in) bounds the batches it
goes into until it reaches `main` or is ejected.

A candidate in flight lands as built: a member whose owner withdrew its mark, pushed a new head or closed it stays in it,
its new head waits for the next batch, and a fail blames it by its files as built without ejecting it.  Only a red or a
member others took from the queue (`Snapshot.pulled`: a hold, a withdrawal or an ejection by another) drops a candidate, with
every one above it, and the same tick builds each again without what the red suspects or without that member alone
(`_restack`): a candidate rebuilt for any cause leaves out a member not ready at the head it was built at.

Lean changes (`Ready.lean`) and changes with none go in batches of their own, so no Lean failure drops a PR with no Lean
change.  A Lean batch opens whenever none is staged, whether or not PRs with no Lean change wait (`_next`): the Lean PRs first
in rank, up to `lean`, so none at 0; or, while a pinned Lean PR (`Snapshot.pinned`) that a batch may take waits, the pinned
ones alone, up to `batch` and under no `lean` limit.  A pin orders a Lean batch or cuts it, and at `lean` 0 it is the only way
into one.  Staged, the batch takes no build from the PRs with no Lean change: the tick that stages it builds theirs beside it.
It keeps those changing a Lean input out for its whole records run, though, so they go first (`_goes_first`): no Lean
batch is staged, pinned or not, while one of them that a batch may take waits, whatever its rank, where a batch could
take it now (main's chain has room) or where the chain holds a Lean change; and while a Lean batch waits for it, it opens the
tick's batches ahead of rank, so the chain's next room is its.  On a full chain holding no Lean change no batch could
take it: the Lean batch is staged, and it waits beside that batch, which, once on the chain, no other follows while it
waits.  With no records run (`Snapshot.records` off) a
Lean batch takes a place on the chain, on top of the tick's batches of PRs with no Lean change, so it is built only on
`main` or on a top candidate holding no Lean change, at most every second build; while it waits for such a top the tick's
batches are of PRs with no Lean change, and with none to take nothing is built (`Wait`), as while the chain holds a wide Lean change (`Snapshot.wide`) or, with a records
run, a lone PR set aside before that changes a Lean input, whose next erring check would stage again a batch staged on it.
"""
from __future__ import annotations

import functools
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace

from .store.tool import glob_re

PENDING, PASS, FAIL, INFRA, LIST_FAILED = "pending", "pass", "fail", "infra", "list-failed"
STATES = (PENDING, PASS, FAIL, INFRA, LIST_FAILED)
#: an outcome's state when infra that persisted split a multi-member candidate (`decide`): its suspects' limits bound the
#: batches they go into as a fail's do (`_batch`), and it is infra, no red against any member: nobody is ejected
INFRA_SPLIT = "infra-split"


@dataclass(frozen=True)
class Ready:
    """A PR the queue may take: marked ready at ``head``, with a land verdict by a non-owner or under the low-risk rule."""
    number: int
    head: str
    files: frozenset[str]          # the paths its change touches, against its merge base with `main`
    lean: bool = False             # its Lean change compiles (a spec's or a Lean source's, not a lock's alone): it goes in a
                                   # batch of such members only (`_next`), at most `Snapshot.lean` of them, but for a batch
                                   # of pinned ones (`Snapshot.pinned`)
    rank: int = 0                  # the queue's order, lowest first (drive's priority file, then mark time)
    conflict: bool = False         # it doesn't merge onto `main`: the queue skips it until its head changes
    lean_input: bool = False       # a path of ``files`` is a Lean input (`vqueue_slim.lean_inputs`, what `lean_key` hashes),
                                   # Lean change or not: no batch takes it beside a staged batch (`_pool`), and with no Lean
                                   # change it goes first while a batch could take it (`_goes_first`)
    move: bool = False             # a move PR, whose move the loop regenerates on what its batch merged below it: a batch
                                   # holds at most one, last (`_moves_last`), and one on a candidate holding one takes only
                                   # the PRs that cross it (`_crossing`)
    scripts: bool = False          # it changes `tools/move/`'s scripts (`queue.MOVE_SCRIPTS`): no move is built on or beside it
    staged_conflict: bool = False  # a build left it out at this head for conflicting with the staged batch's members, which go
                                   # onto main's chain's top above it (`vqueue_loop.World._under_staged`): no batch beside
                                   # that batch takes it (`_pool`)
    crosses: frozenset[str] = frozenset()  # the heads of the move PRs, ready or in flight, whose maps retire nothing its own
                                   # change names (`queue.crossed`): a batch on a candidate holding such a move, at such a
                                   # head, or in the tick that advances to one, may take it (`_crossing`)


@dataclass(frozen=True)
class Failed:
    """A gating task that failed (or, in `Verdict.infra`, ran out of attempts on infra errors)."""
    task: str
    key: str
    inputs: frozenset[str]         # its declared inputs and those of every task it reads, transitively: paths and globs
    base_key: str | None = None    # the same task id's key in the base's listed graph, None when unknown
    tests: frozenset[str] = frozenset()       # its failing test ids, empty when unknown
    base_tests: frozenset[str] | None = None  # the base's failing tests of the same task id: None when it passed or is unknown
    tree: bool = False             # infra: graph2 saw it err on two or more nodes, so the tree breaks the machines
    launch: bool = False           # infra: its launch started none of the candidate's steps (it registered no run, its twins
                                   # never took a slot, or its run ended before any step), so no candidate is split for it
    reads: frozenset[str] | None = None  # every path it can have read, paths and globs as `meets` reads them (its declared
                                         # inputs, narrowed by what its run traced): None when nothing bounds them
    named: frozenset[str] = frozenset()  # the repository paths and `art:` ids its records name: its failing tests' files,
                                         # its frames, what its report says; what it read only where `reads` holds them
    kind: str | None = None        # what its records say failed (`KINDS`), None when they don't say
    main_tests: frozenset[str] | None = None  # `main`'s failing tests of the same task id, of a candidate above another: none
                                              # when `main` passed it, None when unknown (`_said`)


#: what a failure's records can say failed (`Failed.kind`): the change's own work; the machine (its disk or memory full); a
#: kill (a signal, 128+N); a timeout; a flake (a test that failed and passed on one tree); the state of a store or a build
#: tree the run shares (its build's outputs changed under it, an unreachable store)
KINDS = ("own", "infra", "killed", "timeout", "flaky", "store-state")
#: the kinds that say the machine or a state the run shares failed it, not the change: such a failure that its base doesn't
#: share is an infra error (`_erred`), never a red
MACHINE_KINDS = ("infra", "killed", "timeout", "store-state")


@dataclass(frozen=True)
class Verdict:
    """graph2's results for the candidate's newest enqueue or rerun: pending after a `Retry` or a `Rerun` until it says
    something newer."""
    state: str = PENDING
    failed: tuple[Failed, ...] = ()
    infra: tuple[Failed, ...] = ()
    ended: bool = False            # fail: no gating task still runs: each passed, failed, erred on infra, or reads a failed task


@dataclass(frozen=True)
class RecordsRun:
    """A candidate's records run (`Build.records`, `Regenerate`): drive's lock run on its tree, before its check, which
    regenerates the lock records it finds stale.  Pending while it launches or runs, or with ``why`` while its passed run's
    records can't be read yet; pass once it passed (`Commit`); fail when it failed; infra when it registered no run or never
    ran, launched again while ``starts`` is under 2, or whatever ``starts`` when its launch placed nothing (``unplaced``)."""
    state: str = PENDING
    why: str = ""
    starts: int = 1                # how many times it was launched, its launches that placed nothing aside
    unplaced: bool = False         # infra: its launch placed nothing for its machines' state (each skipped for its deadline,
                                   # no ssh reaching it or the register's stopped mark), no fault of its members


@dataclass(frozen=True)
class Candidate:
    sha: str
    base: str                      # `main`'s tip when it was built, or the candidate below it
    members: tuple[int, ...]       # in merge order
    heads: tuple[str, ...]         # each member's head when it was merged
    verdict: Verdict = Verdict()
    tries: int = 1                 # how many times `ready:<sha>` was enqueued
    reruns: int = 0                # how many times its failed keys were rerun (`Rerun`)
    enqueued: float | None = None  # when `ready:<sha>` was first enqueued, or last enqueued again after a launch that placed
                                   # nothing (`Retry.unplaced`), in seconds since the epoch; None when unknown
    reran: tuple[Failed, ...] = ()  # the failures its rerun covered, once that rerun passed (`Rerun`): a candidate of several
                                   # whose files meet none of them rings their owners (`_passed_rings`)
    records: RecordsRun | None = None   # its records run, None while none was launched
    repairs: str | None = None     # the staged batch (`waits`) it was built for by `Commit`, which it replaces: with its records,
                                   # on main's chain, or staged again on another tree
    waits: bool = False            # staged off main's chain, its records run first (`Build.records`): its check never started, no
                                   # verdict of it is read and nothing is built on it
    apart: bool = False            # built apart (`Build.apart`), off main's chain, its whole check running, until `Commit` puts it
                                   # there
    held: float | None = None      # when its records commit was first held (`Commit`), in seconds since the epoch


@dataclass(frozen=True)
class Outcome:
    """A decided candidate, as the loop recorded it from a `Drop`: what bisecting and a red's ring read."""
    members: tuple[int, ...]
    heads: tuple[str, ...]
    state: str                     # pass | fail | infra: a lone member whose check kept erring, set aside behind the rest |
                                   # infra-split (`INFRA_SPLIT`): a candidate whose check kept erring, split on its suspects |
                                   # unsaid (`UNSAID`): a fail above the lowest decided before its base's word (`_unsaid`)
    suspects: tuple[int, ...] = () # fail: the members its own failures (or, with `tree_ejects`, the infra errors that follow
                                   # its tree) suspect; infra-split: those its infra errors suspect
    base: str | None = None        # the candidate's base: of a fail, and of a pass with inherited failures
    inherited: tuple[Failed, ...] = ()  # its inherited failures, which its base fails too
    sha: str | None = None         # the candidate, as its drop names it


@dataclass(frozen=True)
class Snapshot:
    main: str
    ready: tuple[Ready, ...]
    candidates: tuple[Candidate, ...] = ()
    history: tuple[Outcome, ...] = ()   # oldest first
    batch: int = 6                 # the most members a candidate takes
    depth: int = 2                 # the most candidates checked at once, each on the one below
    rings: int = 2                 # infra verdicts on one candidate before infra is rung; 2 at most
    lean: int = 1                  # the most members of a Lean batch (`_next`); 0: only a pinned Lean PR opens one
    now: float | None = None       # when the snapshot was taken, in seconds since the epoch; None: nothing times out
    pending_s: float = 4 * 3600    # how long the lowest candidate is pending after its enqueue (`Candidate.enqueued`) before it is retried
    tree_ejects: bool = False      # infra errors marked `tree` are bisected and eject; off while graph2 marks `tree` on any
                                   # error that ran out of attempts on two or more nodes, as an outage's do
    launch_tries: int = 3          # readings of launch-only infra (`Failed.launch`) on a lone member before it is set aside
                                   # as for any other infra; a candidate of several is never split for it
    records: bool = False          # a Lean batch's records are regenerated before its check (`Build.records`); off, they aren't
    left: tuple[tuple[int, str, str], ...] = ()  # each other open PR into `main`, as (number, head, why the queue doesn't
                                   # take it now): what a candidate's drop for a member that left `ready` says
    wide: frozenset[int] = frozenset()  # the PRs whose Lean change is wide: one of them that `lean` counts (`Ready.lean`)
                                   # fills that limit alone, and a batch on a candidate holding one takes none `lean` counts
    pinned: frozenset[int] = frozenset()  # the PRs the pins file names: while a Lean PR of them that a batch may take waits,
                                   # a Lean batch holds pinned Lean PRs only, under no `lean` limit (`_next`)
    pulled: frozenset[int] = frozenset()  # the PRs of `left` taken from the queue by others than their owners, at their
                                   # heads or at the heads candidates in flight hold them at (a mark withdrawn by another,
                                   # as a red's eject is, a reviewer's hold, the freeze, or a PR holding the head of one):
                                   # a candidate holding one is dropped
    flying: tuple[Ready, ...] = ()  # each member of a candidate on the chain not ready at its head as built, at that head:
                                   # the files a fail's blame reads of it
    fill: int = 1                  # the most batches a tick builds on main's chain, each on the one before (`Build.name`)
    plain: frozenset[int] = frozenset()  # the ready PRs that land on the quick tier (`vqueue_loop.Loop._plain`): a batch of PRs
                                   # with no Lean change holds only them or none, so one needing the whole check holds none back
    apart: bool = False            # a batch of PRs not `plain` is built apart (`Build.apart`), a Lean one only with no records run
    cured: tuple[tuple[str, float], ...] = ()  # passing reruns of an unreached test the decision log holds, oldest first:
                                   # (test id, when), which a candidate of several reads (`_fresh`)
    owners: tuple[tuple[str, str], ...] = ()  # (test id, @handle) a ring of an unreached rerun names, as the loop resolved them


@dataclass(frozen=True)
class Build:
    """Merge ``members`` in order onto ``base``, push the result to `queue/<sha12>` and enqueue `ready:<sha>` at ``priority``;
    with ``records`` (a member changes Lean, a lock or a spec), launch its records run instead: the batch is staged off main's
    chain (`Candidate.waits`) until it goes onto it (`Commit`).  A member that doesn't merge onto what is built so far is left
    out and its owner told, unless what it merges onto or `main` already holds its head: the candidate's members are what
    merged.  With ``after``, a staged batch this tick's `Commit` puts on ``base``, the build is on what that put there (the
    batch as built, its records commit, or its members merged again), and nothing is built when it put nothing there (it is
    staged again, its records commit is held, or no member merges): the next tick decides on what it left.  With
    ``replaces``, it rebuilds that candidate, which the same actions drop, without the members a red or a leave subtracts
    (`decide`): a later Build of them whose ``base`` is that candidate goes on what this one built, or, when no member
    merged, on what this one went on.  With ``name`` (`BUILT` and its place in the tick), a later Build of the tick whose
    ``base`` is that name goes on what this one built so too, and nowhere when this one was built nowhere.  With ``apart``
    (`Snapshot.apart`), the batch, needing the whole check, is built on ``base``, `main`, off main's chain
    (`Candidate.apart`), and its whole check runs there while the chain goes on building and landing: once it passes,
    `Commit` puts its members on the chain's top, and they land on the quick tier there."""
    members: tuple[int, ...]
    base: str
    priority: int
    records: bool = False
    after: str | None = None
    replaces: str | None = None
    name: str | None = None
    apart: bool = False


@dataclass(frozen=True)
class Advance:
    """Fast-forward `main` to ``sha``: only while `main` is still the candidate's base."""
    sha: str


@dataclass(frozen=True)
class Drop:
    """Cancel `ready:<sha>` but where, in shadow, it runs to its verdict to be compared, delete `queue/<sha12>` and record
    ``outcome`` when it was decided (None when it only went stale)."""
    sha: str
    why: str
    outcome: Outcome | None = None


@dataclass(frozen=True)
class Eject:
    """Withdraw #``number``'s ready mark at ``head`` and tell its owner ``why`` with the tasks that failed."""
    number: int
    head: str
    why: str
    failed: tuple[Failed, ...] = ()


@dataclass(frozen=True)
class Retry:
    """Enqueue `ready:<sha>` again: graph2 reruns only what ended in infra errors, lists a check whose listing failed, or takes
    up again a check that stayed pending.  With ``unplaced``, after a launch that placed nothing (`_unplaced`), which counts
    toward no `Candidate.tries`."""
    sha: str
    unplaced: bool = False


@dataclass(frozen=True)
class Rerun:
    """Run ``keys`` on `ready:<sha>` again, afresh, their cached results set aside (the same tree built again has the same
    keys, which graph2 answers from its cache); the candidate counts it in `reruns`."""
    sha: str
    keys: tuple[str, ...]


@dataclass(frozen=True)
class Ring:
    """Tell infra that ``sha``'s check keeps ending in infra errors or failing to list, or stays pending, or that its verdict is
    malformed, or that its records run's records can't be read or ended in infra twice; or tell the owner of ``pr``, its lone
    member, that its check keeps erring; or tell ``to`` (handles) that its records commit is held.  With ``test``, tell that
    test's owner: a passing rerun of it (``passed``), which the loop records, or that it flakes and must be deleted."""
    sha: str
    why: str
    pr: int | None = None
    to: tuple[str, ...] = ()
    test: str = ""                 # an unreached test this ring is about, empty for any other ring
    passed: bool = False           # the rerun of ``test`` passed: the loop records it; otherwise the test is deleted


@dataclass(frozen=True)
class Red:
    """Tell ci and the owners of ``failed``'s tasks that ``base`` fails them too: `main` stays red on them until a fix lands,
    while the queue lands what fails nothing more.  Said with the outcome that records them, once for each."""
    sha: str
    base: str
    why: str
    failed: tuple[Failed, ...]


@dataclass(frozen=True)
class Regenerate:
    """Launch ``sha``'s records run (again): drive's lock run on its tree, of every Lean package with a lock; with
    ``unplaced``, after a launch that placed nothing, which doesn't count among its starts."""
    sha: str
    unplaced: bool = False


@dataclass(frozen=True)
class Commit:
    """Put staged batch ``sha``, whose records run passed, onto main's chain at ``base``, its top, and enqueue its check at
    ``priority``.  Of a candidate built apart (`Build.apart`) whose whole check passed: on its own base it goes on the chain
    as it is, and lands; on another, its members are merged again onto ``base`` in its place, checked on the quick tier when
    that tree's Lean inputs are ``sha``'s and with the whole check when not, or, when not every member merges, it is dropped
    and its members built again.  A staged batch on ``base`` as staged is checked on ``sha`` as built when the run
    regenerated nothing, else on a records commit of what it regenerated on top of ``sha``, made as drive commits a lock
    run's.  On another ``base`` its members are
    merged again onto it, and that tree is checked as built or with those records committed on it only when its Lean inputs
    are ``sha``'s (`vqueue_slim.lean_key`); else it is staged again, its records run first.  Whatever is pushed `repairs`
    ``sha``, which the next tick drops.  A records commit that can't be made yet is held, and ``sha`` stays staged."""
    sha: str
    base: str
    priority: int


@dataclass(frozen=True)
class Wait:
    """Build nothing, for ``why``: Lean PRs wait for a chain holding no wide Lean change and no PR set aside before that
    changes a Lean input or, with no records run, for a top candidate holding no Lean change, and no PR with no Lean change
    is ready to take.  The loop logs each ``why`` once."""
    why: str


Action = Build | Advance | Drop | Eject | Retry | Rerun | Ring | Red | Regenerate | Commit | Wait


@dataclass(frozen=True)
class Leave:
    """Ready PR #``number`` at ``head`` is in no candidate once the tick's actions are applied, for ``why`` (`left_out`):
    ``cause`` names the reason in words that stay the same while it holds, which the loop's stats count by; the loop logs each
    (number, head, cause, why) once."""
    number: int
    head: str
    cause: str
    why: str


#: the prefix of a task's test for each file it read outside its declared inputs, a fault graph2 names by file
UNDECLARED = "undeclared:"
ON_MAIN = "on main"
#: the state of the outcome of a fail above the lowest decided before its base's word (`_unsaid`)
UNSAID = "unsaid"
#: the start of a `Build.name`: the base a later Build of the tick names for what that one built
BUILT = "built:"
BASE_FAILED = "its base failed"
BASE_DROPPED = "its base was dropped"
#: how long a passing rerun of an unreached test keeps a second one from being granted (`_fresh`)
CURE_S = 24 * 3600


def left_out(s: Snapshot) -> list[Leave]:
    """Why each PR of ``s.ready`` that `decide`'s actions put in no candidate (nor leave in one at its head, nor on `main`)
    waits, in the order of ``s.ready``."""
    leaves: list[Leave] = []
    _decide(s, leaves)
    return leaves


def decide(s: Snapshot) -> list[Action]:
    """The actions ``s`` calls for, in the order they are applied: the drops of the candidates off main's chain, what the
    lowest candidate's verdict calls for (a pass advances `main` through it and each passed candidate above it in turn, up to
    the first that hasn't passed), what the lowest fail above it calls for (as the lowest's fail would, once its base's
    word on each of its own failures is known, or `main`'s where only its own members meet the failure: `_said`; until then
    its drop, built again without its suspects, `_unsaid`), what each staged batch's records run calls for, the rebuilds of what a red or a
    leave dropped (`_restack`), then the tick's builds on the chain's top: a Lean batch while none is staged (`_next`), and
    as many batches of PRs with no Lean change as the chain has room for under `depth`, up to `fill` with the Lean batch
    built on it, each on the one built before it (`Build.name`), each holding only PRs that land on the quick tier
    (`Snapshot.plain`) or none of them.  The Lean batch is staged with its records run first (`Build.records`), ahead of the batches built
    beside it; it takes no place in the chain, so it is built on the top of a full chain too, and none is staged while a PR
    changing a Lean input that a batch may take waits where a batch could take it now or the chain holds a Lean change: it
    goes first, ahead of rank in the tick's batches while a Lean batch waits for it (`_goes_first`).  With no records run
    (`Snapshot.records` off) it takes the chain's last place this tick, on top of the tick's other batches, so long as its members cross
    every move those hold.  While the chain holds a wide member
    (`Snapshot.wide`), no Lean batch opens: built on it, a Lean change would build again what the wide one built; nor while
    it holds a PR set aside before that changes a Lean input (`_next`); and while Lean PRs wait so with no PR with no Lean
    change to take, nothing is built and `Wait` says why.  A batch holds at most one move PR (`Ready.move`), last, and none
    beside or on a member that changes `tools/move/`'s scripts (`Ready.scripts`, `_moves_last`).  A batch on a candidate
    holding a move takes only the PRs that cross it (`_crossing`): no move, and only a PR whose own change names nothing its
    map retires, at the head it was built at (`Ready.crosses`), which merges onto the moved tree as onto `main`; so too a
    rebuild there (`_restack`), a `Commit` there and the builds after a `Commit` that puts a move there.  The tick that
    advances to a move builds on it so too: the ready PRs were read on the `main` before it, and those it lets through were
    judged against that move, as on its candidate a tick before; the rest wait for the next tick to read them on the moved
    `main`, where `queue.lacked_moves` judges them.

    A candidate already on `main` (the loop advanced to it and stopped before its drop, or `main` was moved to it) is dropped
    `on main`, with a pass outcome when its verdict passed, and its members stay out of the next batch, as does a PR whose
    head a pass outcome holds: it is on `main`.  A staged batch (`Candidate.waits`) is off the chain and has no verdict to read:
    what its records run calls for (`_first`), and nothing is built on it.  Once its run passed it goes onto the chain's top
    (`Commit`) as soon as the chain has room, in a tick that rebuilds nothing, and the tick's builds go on it there
    (`Build.after`), as the next tick's would; one whose member isn't marked at the head it was staged at, or isn't taken
    there (its drop names why: `_untaken`), goes only onto its own base, as built, and is dropped, built again without that
    member, when that is no longer the top.  Beside a staged
    batch, one kept or the one this tick stages, the tick's other batch takes no Lean PR, so one is staged at a time, nor a
    PR changing a Lean input (`Ready.lean_input`), so its records carry onto the top it goes onto, nor a lone PR set aside
    (`_aside`), which goes behind it as behind any PR waiting.

    With `Snapshot.apart`, a batch of PRs not plain (`Snapshot.plain`) is built apart (`Build.apart`) on `main`, each taking a
    place under `depth`; with no records run a Lean one too, which then opens on no condition of the chain, and with one no
    Lean batch is staged while a candidate built apart holds a PR changing a Lean input.  A
    candidate built apart (`Candidate.apart`) is read as the lowest is (`_settle`; its reds are rung only while its base is
    `main`), and nothing on the chain is dropped for it.  Once it passed it goes onto the chain's top as a staged batch does,
    after the staged ones; one whose member isn't marked at the head it was checked at is dropped, its members back in the
    pool.

    A red or a member set aside drops its candidate and every one above it, a refused records run drops its staged batch, and
    a member others took from the queue drops its own candidate and every one above it, or its staged batch (`_chain`); a
    candidate dropped but on `main` drops the staged batch built on it, whatever its records run's state; in
    the same tick each is built again (`_restack`), in order on what is left of the chain, without the suspects, the ejected,
    the members set aside and the members not ready at the heads they were built at: no other member leaves, and each keeps
    its place.  One with a Lean member is staged again off the chain (`Build.records`) while no other batch stays staged,
    else its members wait for a Lean batch as any Lean PR does, and the rest go on the chain's top."""
    return _decide(s, None)


def _decide(s: Snapshot, leaves: list[Leave] | None) -> list[Action]:
    """`decide`, adding to ``leaves``, unless None, why each ready PR its actions build into no candidate waits (`_left`)."""
    ready = {r.number: r for r in s.ready}
    built = {**ready, **{r.number: r for r in s.flying}}
    acts: list[Action] = []
    chain, landed, staged, apart, rest = _chain(s, ready, acts)
    whole = list(chain)
    main, ejected, out, hold = s.main, set(), set(), frozenset()
    c1 = chain[0] if chain else None
    if c1 is not None and _reading(c1.verdict) == PASS:
        while chain and _reading(chain[0].verdict) == PASS:
            c, chain = chain[0], chain[1:]
            acts += _red(c, _outcomes(s, acts))
            acts += _passed_rings(s, c, built)
            acts += [Advance(c.sha), Drop(c.sha, ON_MAIN, _passed(c))]
            main, landed, hold = c.sha, landed | set(c.members), hold | _moves((c,), built)
    elif c1 is not None and (got := _settle(s, c1, ready, built, acts, lambda outcomes: _waiting(
            s, ready, chain, landed, outcomes, staged))) is not None:
        ejected, out = got
        acts += [Drop(c.sha, BASE_FAILED) for c in chain[1:]]
        chain, rest = [], [*chain, *rest]
    for k, c in enumerate(chain):
        if c is c1 or _reading(c.verdict) != FAIL or not c.verdict.failed:
            continue
        under = [built[m] for d in whole[:whole.index(c)] for m in d.members if m in built]
        if (said := _said(c, under, built)) is None:
            acts.append(drop := _unsaid(c, built))
            acts += [Drop(d.sha, BASE_DROPPED) for d in chain[k + 1:]]
            out |= set(drop.outcome.suspects)
            chain, rest = chain[:k], [*chain[k:], *rest]
            break
        if _reading(said.verdict) != FAIL:
            continue
        if (rerun := _rerun(s, said, built)) is not None:
            acts.append(rerun)
        else:
            acts += _delete_rings(s, said, built)
            got, sus = _failed(said, ready, _outcomes(s, acts), acts, red=c.base == s.main, built=built)
            ejected, out = ejected | got, out | sus
            acts += [Drop(d.sha, BASE_FAILED) for d in chain[k + 1:]]
            chain, rest = chain[:k], [*chain[k:], *rest]
        break
    acts += [Retry(c.sha, unplaced=_unplaced(c.verdict)) for c in chain if c is not c1 and _reading(c.verdict) == INFRA
             and (_unplaced(c.verdict) or _unlaunched(c.verdict) and c.tries < min(s.rings, 2))]
    kept, passed, moved = [], [], []
    dead = {a.sha for a in acts if isinstance(a, Drop) and a.why != ON_MAIN}
    for c in staged:
        first, got = _first(s, c, ready)
        if got is None and c.base in dead:
            acts.append(Drop(c.sha, BASE_DROPPED))
            moved.append(c)
            continue
        acts += first
        if got is None:
            kept.append(c)
            passed += [c] if c.records is not None and c.records.state == PASS and not first else []
        else:
            ejected, out = ejected | got[0], out | got[1]
            rest.append(c)
    kept_apart, passed_apart = [], []
    for c in apart:
        if _reading(c.verdict) == PASS:
            acts += _passed_rings(s, c, built)
            kept_apart.append(c)
            passed_apart.append(c)
        elif (got := _settle(s, c, ready, built, acts, lambda outcomes: True)) is None:
            kept_apart.append(c)
        else:
            ejected, out = ejected | got[0], out | got[1]
    apart = kept_apart
    n = len(acts)
    kept += _restack(s, ready, chain, [*moved, *rest], landed | ejected | out, main, acts, kept, hold)
    settled = landed | ejected
    base, after, moves = chain[-1].sha if chain else main, None, hold | _moves(chain, built)
    due, committed = passed[:1] or passed_apart[:1], False
    ok = bool(due) and len(chain) < s.depth and len(acts) == n and all(
        _crossing(r if (r := ready.get(m)) is not None and r.head == h else None, moves)
        for m, h in zip(due[0].members, due[0].heads))
    quick = [c for c in chain if _reading(c.verdict) != PASS and set(c.members) <= s.plain] if ok and passed[:1] else []
    if ok and not quick:
        c = due[0]
        (apart if c.apart else kept).remove(c)
        if c.base == base or (lost := _unmarked(c, ready)) is None:
            acts.append(Commit(c.sha, base, s.depth - len(chain)))
            chain, after, committed = [*chain, c], c.sha, not c.apart
        else:
            at = "checked apart" if c.apart else "staged"
            cause = (f"#{lost} isn't taken at the head it was {at} at ({why})" if (why := _untaken(c, lost, s))
                     else f"#{lost} isn't marked at the head it was {at} at")
            acts.append(Drop(c.sha, f"{cause}, so it isn't merged again onto {base[:12]}, main's chain's top now: its "
                                    "other members are built again"))
            kept += [] if c.apart else _restack(s, ready, chain, [c], landed | ejected | out, main, acts, kept, hold)
            base = chain[-1].sha if chain else main
        moves = hold | _moves(chain, built)
    scripts = any(built[m].scripts for d in chain for m in d.members if m in built)
    beside_chain, lean_apart = s.apart, s.apart and not s.records
    outcomes, places = _outcomes(s, acts), len(chain) + len(apart)
    room, priority = places < s.depth, max(s.depth - places, 0)
    busy = landed | ejected | {m for d in (*chain, *kept, *apart) for m in d.members}
    pool = [r for r in _pool(ready, busy, bool(kept)) if not (r.move and scripts) and _crossing(r, moves)]
    lean, why = _next(s, pool, outcomes, [] if lean_apart else chain, built, room)
    lean = _moves_last(lean, ready)
    # ahead of rank only while this hold-back is what kept the Lean batch from opening, not a later clear
    first = s.records and not lean and bool(_next(s, [r for r in pool if not r.lean_input or r.lean], outcomes, chain,
                                                  built, room)[0])
    if lean and s.records and (inputs := [m for c in apart for m in c.members if m in built and built[m].lean_input]):
        lean, why = (), (f"no Lean batch is staged while #{inputs[0]}, which changes a Lean input, is built apart: its records "
                         "wouldn't carry onto the chain's top once that lands there")
    free = min(max(s.depth - places, 0), max(s.fill, 1))
    drain = (f"the staged batch {passed[0].sha[:12]} goes onto main's chain's top once the quick tier of every candidate on "
             f"it has passed, so a red under it can't cost its check ({', '.join(c.sha[:12] for c in quick)} pending): nothing "
             "is built on the chain meanwhile") if quick else ""
    if drain:
        free, why = 0, drain
    builds = [Build(lean, base, priority, True, after)] if lean and s.records else []
    builds += [Build(lean, main, priority, apart=True)] if lean and lean_apart and free else []
    plain: tuple[int, ...] = ()
    beside = bool(kept or builds and s.records or beside_chain and committed)
    taken, top, made, stacked = set(lean), base, len(builds) * lean_apart, 0
    last = -1

    def stack(batch: tuple[int, ...]) -> None:
        """Builds ``batch`` on the top of what the tick stacked on main's chain, naming the build below it (`Build.name`)."""
        nonlocal top, stacked, last
        if stacked:
            builds[last] = replace(builds[last], name=f"{BUILT}{stacked}")
            top = builds[last].name
        last = len(builds)
        builds.append(Build(batch, top, max(priority - made, 0), after=after if stacked == 0 else None))
        stacked += 1

    def fits() -> bool:
        """Whether a Lean batch with no records run goes on what the tick built so far: one that doesn't cross its moves or
        is a move above a change to the move scripts is picked again from the PRs that do."""
        nonlocal lean, why
        if lean and not s.records and not all(on(ready[m]) for m in lean):
            lean, why = _next(s, [r for r in pool if r.number not in taken - set(lean) and on(r)], outcomes, chain, built)
            lean = _moves_last(lean, ready)
        return bool(lean) and not s.records and not lean_apart

    def on(r: Ready) -> bool:
        return _crossing(r, moves) and not (r.move and scripts)

    while made < free and not (made == free - 1 and fits()):
        batch = _moves_last(_batch(sorted((r for r in _pool(ready, busy | taken, beside) if not (r.move and scripts)
                                           and _crossing(r, moves)), key=lambda r: not (first and r.lean_input and not r.lean)),
                                   outcomes, s.batch, 0, s.wide, s.plain), ready)
        if not batch or (beside and _aside(batch, ready, outcomes)):
            break
        if beside_chain and batch[0] not in s.plain:
            builds.append(Build(batch, main, max(priority - made, 0), apart=True))
        else:
            stack(batch)
            moves |= frozenset(ready[m].head for m in batch if ready[m].move)
            scripts = scripts or any(ready[m].scripts for m in batch)
        plain, taken, made = batch, taken | set(batch), made + 1
    if made < free and fits():
        stack(lean)
        made += 1
    acts += builds or ([Wait(why)] if why and room else [])
    return _leaving(s, leaves, acts, [*chain, *apart], kept, settled, None,
                    _Tried(lean, why, plain, room, scripts, pool, hold, moves, _leans(chain, built), drain))


def _pool(ready: dict[int, Ready], busy: set[int], staged: bool) -> list[Ready]:
    """The PRs a batch may take, in rank order: ready, merging onto `main`, and in no candidate on main's chain, on `main` or
    staged (``busy``); beside a staged batch (``staged``: one kept, the one this tick stages, or, with batches built apart,
    the one this tick commits, which may be staged again while they are built on `main`), no Lean PR and no PR
    changing a Lean input (`Ready.lean_input`): one Lean batch is staged at a time, and no batch built beside it changes the
    Lean inputs (`vqueue_slim.lean_key`) of the chain's top it goes onto, so its records carry there rather than its records
    run starting again (`Commit`), nor a PR that conflicts with the staged batch's members (`Ready.staged_conflict`)."""
    return sorted((r for r in ready.values() if r.number not in busy and not r.conflict
                   and not (staged and (r.lean or r.lean_input or r.staged_conflict))), key=lambda r: (r.rank, r.number))


#: why a ready PR that doesn't cross a move (`_crossing`) waits, as a `Leave`'s (cause, why)
ADVANCED_TO_MOVE = ("move on chain", "the tick moved `main` to a candidate holding a move it doesn't cross: it waits for the "
                                     "next tick to read it on the moved `main`")
MOVE_ON_CHAIN = ("move on chain", "a candidate on main's chain holds a move it doesn't cross: it isn't built on it until it is "
                                  "on `main`")


@dataclass(frozen=True)
class _Tried:
    """What a tick that builds on the chain's top tried (`decide`): its Lean batch and why it opened none, its batch of PRs
    with no Lean change, whether the chain had room, whether it holds a member changing `tools/move/`'s scripts, the
    pool the Lean batch was sampled from, the heads of the moves it advanced to (``hold``) and of every move its builds
    sit on (``moves``), the Lean members of main's chain it built on (`_leans`), and why it built nothing on the chain while
    a staged batch waits to go onto it (``drain``)."""
    lean: tuple[int, ...]
    why: str
    plain: tuple[int, ...]
    room: bool
    scripts: bool
    pool: list[Ready]
    hold: frozenset[str] = frozenset()
    moves: frozenset[str] = frozenset()
    leans: tuple[int, ...] = ()
    drain: str = ""


def _leaving(s: Snapshot, leaves: list[Leave] | None, acts: list[Action], chain: list[Candidate], kept: list[Candidate],
             settled: set[int], blocked: tuple[str, str] | None, tried: _Tried | None = None) -> list[Action]:
    """``acts``, adding to ``leaves`` (unless None) why each ready PR they build into no candidate waits: the tick's chain and
    staged batches (``chain``, ``kept``) once they are applied, the PRs on `main` or ejected (``settled``), and what stopped
    every build (``blocked``) or what the builds tried."""
    if leaves is None:
        return acts
    ready = {r.number: r for r in s.ready}
    taken = {m for a in acts if isinstance(a, Build) for m in a.members}
    holds = {m: h for c in (*chain, *kept) for m, h in zip(c.members, c.heads)}
    outcomes = _outcomes(s, acts)
    newest = _newest(outcomes, {r.number: r.head for r in s.ready})
    for r in s.ready:
        o = newest.get(r.number)
        if r.number in taken or r.number in settled or holds.get(r.number) == r.head or (o is not None and o.state == PASS):
            continue
        cause, why = (("in flight", f"a candidate holds it at {holds[r.number][:12]}, an older head: its new head waits for "
                                    "that one to leave the chain") if r.number in holds else
                      blocked or _left(s, r, newest, outcomes, ready, bool(kept), tried))
        leaves.append(Leave(r.number, r.head, cause, why))
    return acts


def _left(s: Snapshot, r: Ready, newest: dict[int, Outcome], outcomes: list[Outcome], ready: dict[int, Ready], kept: bool,
          t: _Tried) -> tuple[str, str]:
    """Why a tick that tried ``t`` built ready PR ``r`` into no candidate (``newest``: `_newest` of the ready PRs, from
    ``outcomes``; ``kept``: a staged batch stays staged), as a `Leave`'s (cause, why)."""
    o = newest.get(r.number)
    full = ("chain full", f"main's chain is full at --depth {s.depth}")
    aside = ("set aside", "set aside after its check kept erring: it goes behind the PRs waiting")
    if r.conflict:
        return "conflict", "it doesn't merge onto `main`: no batch takes it until its head changes"
    if r.staged_conflict and kept:
        return "conflicts with staged batch", ("it conflicts with the staged Lean batch's members, which go onto main's chain's "
                                               "top above it: no batch beside it takes it until that staged batch is on "
                                               "main's chain or the PR's head moves")
    if o is not None and _unsaid_holds(o, r.number):
        return "base's word", (f"a fail above the lowest suspects it: it waits for {o.base[:12]}'s check, which says whose "
                               "failure it was")
    if r.move and t.scripts:
        return "move", "a candidate on main's chain changes `tools/move/`'s scripts: no move is built on it"
    if not _crossing(r, t.moves):
        return ADVANCED_TO_MOVE if not _crossing(r, t.hold) else MOVE_ON_CHAIN
    if r.lean and kept:
        return "Lean batch staged", "it is a Lean change, and a Lean batch is staged: one is staged at a time"
    if r.lean_input and not r.lean and (kept or t.lean and s.records):
        return "Lean input beside a staged batch", ("it changes a Lean input, and a Lean batch is staged: no batch beside it "
                                                    "takes one until it is on main's chain")
    if r.lean:
        first = _goes_first(t.pool, newest, outcomes, t.room, t.leans)
        if t.lean and any(m in s.pinned for m in t.lean) and r.number not in s.pinned:
            return "Lean limit", "pinned Lean PRs go first: a Lean batch holds them alone while one waits"
        if t.lean and (_wide(r, s.wide) or any(_wide(ready[m], s.wide) for m in t.lean)):
            return "Lean limit", "a wide Lean change fills a Lean batch alone"
        if t.lean:
            return "Lean limit", f"behind the Lean PRs ranked before it: a Lean batch holds at most {s.lean} (--lean)"
        if t.why:
            return "Lean waits", t.why
        if s.lean == 0 and r.number not in s.pinned:
            return "Lean limit", "--lean is 0: only a pinned Lean PR opens a Lean batch"
        if s.records and first:
            return "Lean waits", (f"no Lean batch is staged while #{first.number}, which changes a Lean input, waits "
                                  + ("and main's chain has room for a batch to take it: it goes first" if t.room else
                                     f"and main's chain holds #{t.leans[0]}'s Lean change: no other Lean batch is staged "
                                     "while that one is on the chain, until it is too"))
        if not s.records and not t.room:
            return full
        if not _takes(r, newest):
            return aside
        return "Lean waits", "no Lean batch took it"
    if not t.room:
        return full
    if t.drain:
        return "staged batch first", t.drain
    if o is not None and o.state == INFRA:
        return aside
    if r.move and any(ready[m].scripts for m in t.plain):
        return "move", "a batch holds no move beside a PR changing `tools/move/`'s scripts"
    if r.move and any(ready[m].move for m in t.plain):
        return "move", "a batch holds one move PR, last"
    allowed = max(1, len(o.suspects) // 2) if o is not None and o.state == FAIL and r.number in o.suspects else None
    if allowed is not None and allowed <= len(t.plain):
        return "suspect limit", f"a suspect of a failed candidate goes in a batch of at most {allowed}"
    if t.plain and (r.number in s.plain) != (t.plain[0] in s.plain):
        return "kind", ("a batch holds only PRs that land on the quick tier or only PRs that take the whole check: the "
                        "tick's last batch was of the other kind")
    if t.plain and ready[t.plain[0]].lean_input and (ready[t.plain[0]].rank, t.plain[0]) > (r.rank, r.number):
        return "batch full", (f"behind #{t.plain[0]}, which changes a Lean input and goes first, ahead of rank, while a Lean "
                              f"batch waits for it: a batch holds at most {len(t.plain)} "
                              + ("(--batch)" if len(t.plain) >= s.batch else "(a suspect's limit)"))
    if t.plain:
        return "batch full", (f"behind the PRs ranked before it: a batch holds at most {len(t.plain)} "
                              + ("(--batch)" if len(t.plain) >= s.batch else "(a suspect's limit)"))
    if t.lean and not s.records:
        return "Lean's turn", "with no records run, a Lean batch takes the last place on main's chain its tick builds"
    return "other", "no batch took it"


def _aside(members: tuple[int, ...], ready: dict[int, Ready], outcomes: list[Outcome]) -> bool:
    """Whether ``members`` is a lone PR set aside at its head (an `infra` outcome), which goes behind the PRs waiting, a staged
    batch's among them."""
    newest = _newest(outcomes, {m: ready[m].head for m in members})
    return len(members) == 1 and (o := newest.get(members[0])) is not None and o.state == INFRA


def _unmarked(c: Candidate, ready: dict[int, Ready]) -> int | None:
    """The first member of ``c`` not marked ready at the head it was built at, None when none is."""
    return next((m for m, h in zip(c.members, c.heads) if m not in ready or ready[m].head != h), None)


def _untaken(c: Candidate, m: int, s: Snapshot) -> str | None:
    """Why the loop doesn't take member ``m`` of ``c`` at the head ``c`` holds it at, where `Snapshot.left` gives a cause
    there other than its mark (a move `main` landed that it lacks, `queue.lacked_moves`); None when its mark is withdrawn or
    missing there, or its head moved."""
    head = c.heads[c.members.index(m)]
    why = next((w for n, h, w in s.left if n == m and h == head), None)
    return None if why is None or why.startswith(("it isn't marked", "its ready mark")) else why


def meets(files: Iterable[str], inputs: Iterable[str]) -> bool:
    """Whether a path of ``files`` meets one of ``inputs``.  An input with `*` or `?` is a glob (`**` crosses directories,
    `*` and `?` don't); any other is a repository path, which covers itself and, as a directory (with or without a trailing
    `/`), everything under it."""
    paths, globs = _inputs(inputs if isinstance(inputs, frozenset) else frozenset(inputs))
    for f in files:
        p = f
        while True:
            if p in paths:
                return True
            cut = p.rfind("/")
            if cut <= 0:
                break
            p = p[:cut]
        if any(g.match(f) for g in globs):
            return True
    return False


_glob = functools.lru_cache(maxsize=4096)(glob_re)


@functools.lru_cache(maxsize=64)
def _inputs(inputs: frozenset[str]) -> tuple[frozenset[str], tuple[re.Pattern[str], ...]]:
    paths, globs = set(), []
    for i in inputs:
        i = i.rstrip("/")
        if "*" in i or "?" in i:
            globs.append(_glob(i))
        elif i:
            paths.add(i)
    return frozenset(paths), tuple(globs)


def _chain(s: Snapshot, ready: dict[int, Ready], acts: list[Action]
           ) -> tuple[list[Candidate], set[int], list[Candidate], list[Candidate], list[Candidate]]:
    """Main's chain, lowest first, up to its first candidate with a member that left (`_stale`); the members of the
    candidates already on `main`; the staged batches kept (`Candidate.waits`), first in rank first; the candidates built
    apart kept (`Candidate.apart`), whatever their bases, first in rank first, while no member of one left; and the candidates
    dropped for `_restack` to build again: that first stale candidate with every one above it on the chain, then each
    staged batch with a member that left.  The drops of the other candidates go to ``acts``, each with every candidate above
    it.  A staged batch another candidate `repairs` is dropped for it, whatever their ranks; one is kept, while no member of
    it is in a candidate on the chain, on `main`, in a staged batch first in rank or taken from the queue by others, and
    `decide` drops it, built again, once its base is dropped but on `main`."""
    by_sha: dict[str, Candidate] = {}
    for c in sorted(s.candidates, key=lambda c: c.sha):
        by_sha.setdefault(c.sha, c)
    above: dict[str, list[Candidate]] = {}
    for c in by_sha.values():
        above.setdefault(c.base, []).append(c)
    fixed = {c.repairs: c for c in sorted(by_sha.values(), key=lambda c: c.sha) if c.repairs in by_sha}
    done: set[str] = set()

    def drop(c: Candidate, why: str) -> None:
        todo = [(c, why)]
        while todo:
            c, why = todo.pop(0)
            if c.sha not in done:
                done.add(c.sha)
                acts.append(Drop(c.sha, why))
                todo += [(d, BASE_DROPPED) for d in above.get(c.sha, ())]

    on_main: list[Candidate] = []
    c = by_sha.get(s.main)
    while c is not None and c.sha not in done:
        done.add(c.sha)
        on_main.append(c)
        c = by_sha.get(c.base)
    for c in reversed(on_main):
        acts.append(Drop(c.sha, ON_MAIN, _passed(c) if _reading(c.verdict) == PASS else None))
    for sha, by in fixed.items():
        if sha not in done:
            drop(by_sha[sha], f"its members are merged again in {by.sha[:12]}, on {by.base[:12]}, which lands in its place"
                 if by_sha[sha].apart else
                 f"its records were regenerated in {by.sha[:12]}, which is checked in its place" if not by.waits
                 else f"it is staged again in {by.sha[:12]}, on {by.base[:12]}, whose Lean inputs aren't those its records "
                      "were regenerated on: its records run first again")

    chain: list[Candidate] = []
    cut: list[Candidate] = []
    below: set[int] = set()
    untaken = {n: (head, why) for n, head, why in s.left}
    top = s.main
    while on := [c for c in above.get(top, ()) if c.sha not in done and not c.waits and not c.apart]:
        keep = min(on, key=lambda c: (_ranks(c, ready), c.sha))
        for c in on:
            if c is not keep:
                drop(c, f"a second candidate on {top[:12]}: {keep.sha[:12]}'s members come first in rank")
        done.add(keep.sha)
        if (why := _stale(keep, below, untaken, s.pulled)) or cut:
            acts.append(Drop(keep.sha, why or BASE_DROPPED))
            cut.append(keep)
        else:
            chain.append(keep)
        below.update(keep.members)
        top = keep.sha

    landed = {m for c in on_main for m in c.members}
    staged: list[Candidate] = []
    for c in sorted((c for c in by_sha.values() if c.sha not in done and c.waits), key=lambda c: (_ranks(c, ready), c.sha)):
        if why := _stale(c, below | landed | {m for k in staged for m in k.members}, untaken, s.pulled,
                         "a candidate on main's chain, on `main` or staged first"):
            drop(c, why)
            cut.append(c)
        else:
            done.add(c.sha)
            staged.append(c)
    apart: list[Candidate] = []
    for c in sorted((c for c in by_sha.values() if c.sha not in done and c.apart), key=lambda c: (_ranks(c, ready), c.sha)):
        done.add(c.sha)
        if why := _stale(c, below | landed | {m for k in (*staged, *apart) for m in k.members}, untaken, s.pulled,
                         "a candidate on main's chain, on `main`, staged or built apart first"):
            acts.append(Drop(c.sha, why))
        else:
            apart.append(c)
    rest = [c for c in by_sha.values() if c.sha not in done]
    left = {c.sha for c in rest}
    for c in rest:
        if c.base not in left:
            drop(c, f"not on main's chain: its base {c.base[:12]} is neither main nor a chain member")
    for c in rest:
        drop(c, "not on main's chain: its bases make a cycle")
    return chain, landed, staged, apart, cut


def _ranks(c: Candidate, ready: dict[int, Ready]) -> list[tuple[int, int, int]]:
    return sorted((0, ready[m].rank, m) if m in ready else (1, 0, m) for m in c.members)


def _stale(c: Candidate, below: set[int], untaken: dict[int, tuple[str, str]], pulled: frozenset[int],
           where: str = "a candidate below it") -> str | None:
    """Why ``c`` is built again without a member, naming its first member's cause: a candidate below it (``where``) holding
    it too, or the queue no longer taking it for a cause its owner didn't give (``pulled``, `Snapshot.pulled`; why:
    ``untaken``, by number, is `Snapshot.left`); None while no member has one.  A member whose owner withdrew its mark,
    pushed a new head or closed it lands as built."""
    for m in c.members:
        if m in below:
            return f"#{m} is in {where} too"
        if m in pulled:
            return f"#{m} isn't taken now: {untaken[m][1] if m in untaken else 'taken from the queue'}"
    return None


def _inherited(f: Failed) -> bool:
    """Whether the base fails ``f`` too, so no member is to blame: at the same key (graph2 keys a task by everything it reads,
    so no member touched it, and a fail stands), with its failing tests among the base's failing tests of it, or, for a task
    failed by reading files outside its declared inputs (tests `UNDECLARED`), when the base fails that task so too, whatever
    files each names, and every other test it fails (what its run failed beside the reads) is among the base's: a task that
    faults stays faulted, so nothing stale passes, and the base stays red on it until its declarations land."""
    if f.base_key is not None and f.key == f.base_key:
        return True
    if not f.tests or f.base_tests is None:
        return False
    rest = {t for t in f.tests if not t.startswith(UNDECLARED)}
    return f.tests <= f.base_tests or (len(rest) < len(f.tests) and rest <= f.base_tests
                                       and any(t.startswith(UNDECLARED) for t in f.base_tests))


def _reading(v: Verdict) -> str:
    """What ``v`` calls for with its inherited failures set aside and its failures the machine made (`MACHINE_KINDS`) read as
    infra errors (`_erred`): a fail with one of its own failures left is a fail; one whose every failure is inherited is a
    pass once no other gating task runs, infra while one ended in infra errors, and pending until then; one with an own
    failure the machine made is infra once no other gating task runs (or one ended in infra errors), pending until then.  A
    listing failure reads as infra."""
    if v.state == LIST_FAILED:
        return INFRA
    if v.state != FAIL or not v.failed or _blamed(v):
        return v.state
    return INFRA if v.infra or (_erred(v) and v.ended) else PASS if v.ended else PENDING


def _blamed(v: Verdict) -> tuple[Failed, ...]:
    """``v``'s own failures: those not inherited (`_inherited`) whose records don't say the machine made them (`MACHINE_KINDS`)."""
    return tuple(f for f in v.failed if not _inherited(f) and f.kind not in MACHINE_KINDS)


def _erred(v: Verdict) -> tuple[Failed, ...]:
    """``v``'s infra errors: its `Verdict.infra`, and each failure not inherited whose records say the machine made it
    (`MACHINE_KINDS`)."""
    return (*v.infra, *(f for f in v.failed if not _inherited(f) and f.kind in MACHINE_KINDS))


def _tree(v: Verdict) -> tuple[Failed, ...]:
    """``v``'s infra errors that follow the tree: graph2 saw each on two or more nodes."""
    return tuple(f for f in v.infra if f.tree)


NEVER_RAN = "waited for a check slot until its --wait-max and never ran the tier"
#: the tail of a train.sh whose check.py placed nothing for its machines' state (each skipped for its deadline, no ssh
#: reaching it or the register's stopped mark: check.py's `UNPLACED_RC`, which `test_placement.py` holds this to)
UNPLACED_RE = re.compile(r"\btrain: check\.py exited 75 before launching a run\b")
#: the log of a launch, which each launch names afresh: no part of what a ring's words dedupe on (`_ring_why`)
LAUNCH_LOG_RE = re.compile(r" \(log \S+\)")


def _unlaunched(v: Verdict) -> bool:
    """Whether ``v`` erred only in launches that started none of the candidate's steps (`Failed.launch`, or a quick tier's run
    that left its slot line unrun, `NEVER_RAN`, as verdicts recorded before that flag was set for it say)."""
    return bool(erred := _erred(v)) and all(f.launch or NEVER_RAN in f.task for f in erred)


def _unplaced(v: Verdict) -> bool:
    """Whether ``v`` erred only in launches that placed nothing for their machines' state (`UNPLACED_RE`): no machine of the
    queue's set could take the check, which says nothing of the candidate."""
    return bool(erred := _erred(v)) and all(f.launch and UNPLACED_RE.search(f.task) for f in erred)


def _passed(c: Candidate) -> Outcome:
    if inherited := tuple(f for f in c.verdict.failed if _inherited(f)):
        return Outcome(c.members, c.heads, PASS, base=c.base, inherited=inherited)
    return Outcome(c.members, c.heads, PASS)


def _outcomes(s: Snapshot, acts: list[Action]) -> list[Outcome]:
    """The snapshot's history and the outcomes ``acts`` records, oldest first, each `UNSAID` one as its base's word has it:
    a fail once its base's check passed or it landed failing nothing, so its suspects are bisected as a fail's, and none
    once it left main's chain otherwise, inherited failures and all, so they go back in as before."""
    out = [*s.history, *(replace(a.outcome, sha=a.sha) for a in acts if isinstance(a, Drop) and a.outcome is not None)]
    live = {c.sha for c in s.candidates} - {a.sha for a in acts if isinstance(a, Drop)}
    passed = {o.sha for o in out if o.state == PASS and not o.inherited} | {c.sha for c in s.candidates if c.verdict.state == PASS}
    return [replace(o, state=FAIL) if o.state == UNSAID and o.base in passed else o for o in out
            if o.state != UNSAID or o.base in live | passed]


def _red(c: Candidate, outcomes: list[Outcome]) -> list[Red]:
    """The ring of ``c``'s inherited failures no outcome records yet: none holds the task as inherited at its key, or at its
    base's key, which is the same red."""
    said = {(f.task, k) for o in outcomes for f in o.inherited for k in (f.key, f.base_key) if k is not None}
    new = tuple(f for f in c.verdict.failed if _inherited(f) and not {(f.task, f.key), (f.task, f.base_key)} & said)
    if not new:
        return []
    return [Red(c.sha, c.base, f"{c.base[:12]} fails {', '.join(f.task for f in new)} too, as {c.sha[:12]} does: `main` stays "
                               "red on them until a fix lands, while the queue lands what fails nothing more", new)]


def _files(built: dict[int, Ready], m: int) -> frozenset[str]:
    return built[m].files if m in built else frozenset()


def _tests_of(f: Failed) -> tuple[str, ...]:
    """``f``'s failing test ids, or its task when it names none."""
    return tuple(sorted(f.tests)) or ((f.task,) if f.task else ())


def _unreached(c: Candidate, built: dict[int, Ready]) -> tuple[Failed, ...] | None:
    """``c``'s own failures when no member's files meet any of their inputs (``built``: the members as built), else None."""
    own = _blamed(c.verdict)
    if not own or not any(f.key for f in own) or any(meets(_files(built, m), f.inputs) for m in c.members for f in own):
        return None
    return own


def _fresh(s: Snapshot) -> set[str]:
    """Test ids a passing unreached rerun recorded within 24 hours of ``s.now``, or all of them when it is unknown."""
    return {t for t, at in s.cured if s.now is None or s.now - at < CURE_S}


def _owner_of(s: Snapshot, test: str) -> tuple[str, ...]:
    return next(((h,) for t, h in s.owners if t == test), ())


def _test_ring(s: Snapshot, c: Candidate, test: str, passed: bool) -> Ring:
    if passed:
        why = (f"{test} passed when rerun afresh, and no member's files meet its inputs: its owner cures or deletes it "
               "within 24 hours")
    else:
        why = f"{test} flakes and must be deleted by the rule: a passing rerun of it was recorded within 24 hours"
    return Ring(c.sha, why, to=_owner_of(s, test), test=test, passed=passed)


def _passed_rings(s: Snapshot, c: Candidate, built: dict[int, Ready]) -> list[Ring]:
    """The rings of a candidate of several whose rerun of an unreached failure passed: one per test, to its owner."""
    if len(c.members) < 2 or not c.reruns or not c.reran:
        return []
    if any(meets(_files(built, m), f.inputs) for m in c.members for f in c.reran):
        return []
    return [_test_ring(s, c, t, True) for t in dict.fromkeys(t for f in c.reran for t in _tests_of(f))]


def _delete_rings(s: Snapshot, c: Candidate, built: dict[int, Ready]) -> list[Ring]:
    """The rings of an unreached failure a candidate of several is not rerun for: a passing rerun of its test within 24 hours."""
    if len(c.members) < 2 or c.reruns or (own := _unreached(c, built)) is None:
        return []
    fresh = _fresh(s)
    return [_test_ring(s, c, t, False) for t in dict.fromkeys(t for f in own for t in _tests_of(f) if t in fresh)]


def _rerun(s: Snapshot, c1: Candidate, built: dict[int, Ready]) -> Rerun | None:
    """The rerun of ``c1``'s own failures that meet none of its members' files (``built``: the members as built), the first
    time: the same tree's keys, which graph2 answers from its cache.  A candidate of several is not rerun when a passing
    rerun of one of the failing tests was recorded within 24 hours (`_fresh`)."""
    own = _unreached(c1, built)
    if own is None or c1.reruns or (len(c1.members) > 1 and any(t in _fresh(s) for f in own for t in _tests_of(f))):
        return None
    return Rerun(c1.sha, tuple(dict.fromkeys(f.key for f in own if f.key)))


def _first(s: Snapshot, c: Candidate, ready: dict[int, Ready]
           ) -> tuple[list[Action], tuple[set[int], set[int]] | None]:
    """What staged batch ``c`` calls for, with the PRs it ejects and those its rebuild leaves out (`_restack`): None while it
    stays staged.  Its run is launched (`Regenerate`; once more when it ended in infra); while it runs nothing happens, and
    infra is rung while its passed run's records can't be read; once it passed, nothing here: it waits for the chain's room
    (`Commit`, `decide`), and a records commit still held `pending_s` after it was first drops it, its members built again
    in the next batch.  A launch that placed nothing for its machines' state (`RecordsRun.unplaced`) is launched again, each
    tick and uncounted, and infra is rung once.  A run that failed or ended in infra twice refuses its records: infra is rung of infra, its Lean
    members are ejected, and it is dropped, an outcome suspecting them.  A member no longer marked at the head it was built
    at (its owner withdrew the mark, pushed or closed it) is suspected whatever its change, and, as `_failed` reads one,
    isn't ejected."""
    r = c.records
    if r is not None and r.state == INFRA and r.unplaced:
        return [Ring(c.sha, f"{c.sha[:12]}'s records run placed nothing: no machine of its set can take it now (each "
                            "skipped for its deadline, no ssh reaching it or the register's stopped mark), so it is launched again "
                            "each tick and ejects nobody"), Regenerate(c.sha, unplaced=True)], None
    if r is None or (r.state == INFRA and r.starts < 2):
        return [Regenerate(c.sha)], None
    if r.state == PENDING:
        return [Ring(c.sha, f"{c.sha[:12]}'s records run: {r.why}")] if r.why else [], None
    if r.state == PASS and c.held is not None and s.now is not None and s.now - c.held > s.pending_s:
        return [Drop(c.sha, f"its records commit is still held {s.pending_s / 3600:g} h after it was first: its members are "
                            "built again")], (set(), set(c.members))
    if r.state == PASS:
        return [], None
    said = f"refused its records: {r.why}" if r.state == FAIL else f"ended in infra twice: {r.why}"
    heads = dict(zip(c.members, c.heads))
    marked = {m for m in c.members if m in ready and ready[m].head == heads[m]}
    lean = tuple(m for m in c.members if m not in marked or ready[m].lean) or c.members
    out = tuple(n for n in lean if n in marked)
    acts: list[Action] = [Ring(c.sha, f"{c.sha[:12]}'s records run {said}")] if r.state == INFRA else []
    acts += [Eject(n, heads[n], f"its records run {said}") for n in out]
    acts.append(Drop(c.sha, f"its records run {said}", Outcome(c.members, c.heads, FAIL, lean, c.base)))
    return acts, (set(out), set(lean))


def _failed(c1: Candidate, ready: dict[int, Ready], outcomes: list[Outcome], acts: list[Action], tree: bool = True,
            red: bool = True, built: dict[int, Ready] | None = None) -> tuple[set[int], set[int]]:
    """What a failed candidate calls for: the ring of the reds it shows (with ``red``: its base is `main`, which they say is
    red; else none is rung or recorded), the ejection its own failures make (`_blamed`; or, with none, its infra errors that
    follow the tree; with ``tree`` False, every infra error of a check that keeps erring, `_erred`, which ejects nobody and
    is recorded as infra, `INFRA_SPLIT`), if any, and its drop; the PRs it ejects, and its suspects.  Only those suspect
    anyone, by their files as built (``built``, else ``ready``); a suspect no longer marked at the head it was built at (its
    owner withdrew the mark, pushed or closed it) isn't ejected."""
    v, heads, built = c1.verdict, dict(zip(c1.members, c1.heads)), ready if built is None else built
    own = _blamed(v)
    by_inputs = [m for m in c1.members
                 if any(meets(_files(built, m), f.inputs) for f in own or (_tree(v) if tree else _erred(v)))]
    eject = None
    if own and len(by_inputs) == 1:
        n = by_inputs[0]
        hit = ", ".join(f.task for f in own if meets(_files(built, n), f.inputs))
        eject = Eject(n, heads[n], f"{hit} failed, and its changed files meet their inputs, no other member's", own)
    elif own and len(c1.members) == 1:
        n = c1.members[0]
        again = " and again when rerun afresh" if c1.reruns else ""
        eject = Eject(n, heads[n], f"{', '.join(f.task for f in own)} failed alone at {heads[n][:12]}{again}, and no failing "
                                   "task's inputs meet its files: if a test flaked, delete it (a test that flakes is deleted, "
                                   "not rerun)", own)
    elif len(c1.members) == 1 and tree:
        n = c1.members[0]
        eject = Eject(n, heads[n], f"{_tree_why(c1)}, with only it merged on {c1.base[:12]}: a check that keeps erring on a "
                                   "change (an undeclared read, a hang, an untraced program) is the change's to fix", _tree(v))
    suspects = (eject.number,) if eject is not None else tuple(by_inputs) if by_inputs else c1.members
    if eject is not None and ((r := ready.get(eject.number)) is None or r.head != eject.head):
        eject = None
    acts += _red(c1, outcomes) if red else []
    if eject is not None:
        acts.append(eject)
    why = (f"failed: {', '.join(f.task for f in v.failed)}" if own else _tree_why(c1) if tree else
           f"{_ring_why(c1)}, again after it was enqueued again: bisected on them as infra, ejecting nobody")
    acts.append(Drop(c1.sha, why, Outcome(c1.members, c1.heads, FAIL if own or tree else INFRA_SPLIT, suspects, c1.base,
                                          tuple(f for f in v.failed if _inherited(f)) if red else ())))
    return set() if eject is None else {eject.number}, set(suspects)


def culprit(failed: Iterable[Failed], files: dict[int, frozenset[str]]) -> tuple[int | None, str]:
    """The one PR a red of `main`'s own check names among those landed since it last passed (``files``: each one's change as it
    landed), and why; None and why not unless every failure is a change's own (`Failed.kind` none or `own`) and bounded in what
    it read (`Failed.reads`), and that PR's change meets what each one read while no other's meets any: nothing is reverted on
    a guess."""
    if not (failed := list(failed)):
        return None, "it names no failure"
    if odd := [f for f in failed if f.kind not in (None, "own")]:
        return None, f"{', '.join(f'{f.task} failed as {f.kind}' for f in odd)}, not by a change"
    if unbounded := [f.task for f in failed if f.reads is None]:
        return None, f"nothing bounds what {', '.join(unbounded)} read"
    hit = sorted({n for n, fs in files.items() for f in failed if meets(fs, f.reads)})
    if len(hit) != 1:
        return None, (f"{', '.join(f'#{n}' for n in hit)} each meet what they read" if hit else
                      "no PR landed since meets what they read")
    if missed := [f.task for f in failed if not meets(files[hit[0]], f.reads)]:
        return None, f"#{hit[0]} meets what some read, not what {', '.join(missed)} read"
    return hit[0], f"#{hit[0]}'s change meets what {', '.join(f.task for f in failed)} read, and no other's landed since"


def _settle(s: Snapshot, c: Candidate, ready: dict[int, Ready], built: dict[int, Ready], acts: list[Action],
            waiting: Callable[[list[Outcome]], bool]) -> tuple[set[int], set[int]] | None:
    """What the verdict of ``c``, the lowest candidate or one built apart, calls for but a pass, added to ``acts``: (the
    members ejected, those out: suspected or set aside) once ``c`` is dropped, else None (pending, retried, rerun or rung).
    A lone member whose check kept erring is set aside while another PR waits (``waiting``, given the outcomes so far),
    else retried."""
    reading = _reading(c.verdict)
    if c.verdict.state == FAIL and not c.verdict.failed:
        acts.append(Ring(c.sha, f"{c.sha[:12]}'s verdict is fail but names no failed task: nothing is blamed or dropped "
                                "until it names one"))
    elif reading == FAIL and (rerun := _rerun(s, c, built)) is not None:
        acts.append(rerun)
    elif reading == FAIL or (reading == INFRA and s.tree_ejects and _tree(c.verdict)):
        if reading == FAIL:
            acts += _delete_rings(s, c, built)
        return _failed(c, ready, _outcomes(s, acts), acts, red=c.base == s.main, built=built)
    elif reading == INFRA and _unplaced(c.verdict):
        acts += [Retry(c.sha, unplaced=True),
                 Ring(c.sha, f"{c.sha[:12]}'s check placed nothing: no machine of its set can take it now (each skipped for "
                             "its deadline, no ssh reaching it or the register's stopped mark), so it is enqueued again each "
                             "tick, uncounted, and ejects nobody")]
    elif reading == INFRA and (s.tree_ejects or c.tries < min(s.rings, 2)
                               or (_unlaunched(c.verdict) and (len(c.members) > 1 or c.tries < s.launch_tries))):
        acts.append(Retry(c.sha))
        if c.tries >= min(s.rings, 2):
            acts.append(Ring(c.sha, _ring_why(c)))
    elif reading == INFRA and len(c.members) > 1:
        acts.append(Ring(c.sha, _ring_why(c)))
        return _failed(c, ready, _outcomes(s, acts), acts, tree=False, red=c.base == s.main, built=built)
    elif reading == INFRA:
        outcomes, m = _outcomes(s, acts), c.members[0]
        gone = m not in ready or ready[m].head != c.heads[0]
        aside, told = gone or waiting(outcomes), _told(c, outcomes)
        if not aside:
            acts.append(Retry(c.sha))
        if not (aside and told):
            acts.append(Ring(c.sha, _ring_why(c)))
        if not told:
            acts.append(Ring(c.sha, _owner_why(c), m))
        if aside:
            why = _untaken(c, m, s) if gone else None
            acts.append(Drop(c.sha, f"{_ring_why(c)}, with only #{m} merged"
                                    + (f", which isn't taken at {c.heads[0][:12]} now ({why})" if why else
                                       f", which isn't marked at {c.heads[0][:12]} now" if gone else "")
                                    + ": it goes behind the PRs waiting, and nobody is ejected for it",
                             Outcome(c.members, c.heads, INFRA, c.members, c.base)))
            return set(), set(c.members)
    elif reading == PENDING and s.now is not None and c.enqueued is not None:
        if s.now - c.enqueued > s.pending_s and c.tries == 1:
            acts.append(Retry(c.sha))
        if s.now - c.enqueued > 2 * s.pending_s:
            acts.append(Ring(c.sha, f"{c.sha[:12]}'s check is still pending {2 * s.pending_s / 3600:g} h after its first "
                                    f"enqueue, or its last enqueue after a launch that placed nothing, {c.tries} times "
                                    "enqueued"))
    return None


def _unsaid(c: Candidate, built: dict[int, Ready]) -> Drop:
    """The drop of ``c``, a failed candidate above the lowest whose base hasn't said whose its failures are (`_said`): it is
    built again at once without its suspects, the members its unsaid failures' inputs meet (every member when they meet
    none), which wait out of every batch while its base is on main's chain (`UNSAID`, `_outcomes`)."""
    unsaid = [f for f in c.verdict.failed if not _inherited(f) and f.base_tests is None]
    suspects = tuple(m for m in c.members if any(meets(_files(built, m), f.inputs) for f in unsaid)) or c.members
    return Drop(c.sha, f"failed {', '.join(f.task for f in unsaid)} before {c.base[:12]}'s check said whose failure it is: "
                       f"built again without {', '.join(f'#{m}' for m in suspects)}, who wait{'s' * (len(suspects) == 1)} for that check",
                Outcome(c.members, c.heads, UNSAID, suspects, c.base))


def _unsaid_holds(o: Outcome, m: int) -> bool:
    """Whether ``o``, the newest outcome holding ``m``, keeps it out of every batch: it is an `UNSAID` one suspecting it."""
    return o.state == UNSAID and m in o.suspects


def _said(c: Candidate, under: list[Ready], built: dict[int, Ready]) -> Candidate | None:
    """``c``, a failed candidate above the lowest, with its base's word on each of its own failures, or None while one has
    none, so it waits for its base's check.  Where that check hasn't said (`Failed.base_tests`), `main`'s word stands for it
    (`Failed.main_tests`) when a member of ``c`` meets the failure's inputs and no member of the candidates below it does
    (``under``, as built): those leave them as `main` has them."""
    failed = []
    for f in c.verdict.failed:
        if not _inherited(f) and f.base_tests is None:
            if (f.main_tests is None or any(meets(r.files, f.inputs) for r in under)
                    or not any(meets(_files(built, m), f.inputs) for m in c.members)):
                return None
            f = replace(f, base_tests=f.main_tests)
        failed.append(f)
    return replace(c, verdict=replace(c.verdict, failed=tuple(failed)))


def _restack(s: Snapshot, ready: dict[int, Ready], chain: list[Candidate], rest: list[Candidate], out: set[int], main: str,
             acts: list[Action], staged: list[Candidate], hold: bool = False) -> list[Candidate]:
    """Build ``rest``, the candidates this tick dropped for a red, a refusal, a member set aside, a leave or a dropped base, lowest first,
    again in order on ``chain``'s top (``main`` when it is empty), each `Build.replaces` its own, without the members of
    ``out`` (on `main`, ejected, suspected or set aside), those not ready at the heads they were built at, and those a
    candidate below or a staged batch kept (``staged``) holds; one with none left is not built.  ``chain`` gains each, as a
    candidate at its old sha, which a Build on it names, but for one with a Lean member: that one is staged off the chain,
    its records run first (`Build.records`), and those after it go on the chain's top as before; while another batch stays
    staged it is not built, and its members wait for a Lean batch, as one is staged at a time.  On a move, in flight below
    it or advanced to this tick (``hold``: the moves' heads), each keeps only the members that cross it (`_crossing`, as
    `decide` builds there): the rest wait in the pool until it is on `main`.  What it stages."""
    base, below = chain[-1].sha if chain else main, {m for c in [*chain, *staged] for m in c.members}
    built = {**ready, **{r.number: r for r in s.flying}}
    again: list[Candidate] = []
    for c in rest:
        moves = hold | _moves(chain, built)
        keep = [(m, h) for m, h in zip(c.members, c.heads) if m not in out and m not in below and m in ready
                and ready[m].head == h and _crossing(ready[m], moves)]
        if not keep:
            continue
        members, heads = tuple(m for m, _ in keep), tuple(h for _, h in keep)
        records = s.records and any(ready[m].lean for m in members)
        if records and (staged or again):
            continue
        acts.append(Build(members, base, max(s.depth - len(chain), 0), records, replaces=c.sha))
        below.update(members)
        if records:
            again.append(Candidate(c.sha, base, members, heads, waits=True))
            continue
        chain.append(Candidate(c.sha, base, members, heads))
        base = c.sha
    return again


def _ring_why(c: Candidate) -> str:
    """Words that change with the tasks ``c``'s check erred on, not with its enqueues or the logs their launches named: the
    loop rings each why once."""
    if c.verdict.state == LIST_FAILED:
        return f"{c.sha[:12]}'s check failed to list"
    tasks = ", ".join(sorted({LAUNCH_LOG_RE.sub("", f.task) for f in _erred(c.verdict)}))
    return f"{c.sha[:12]}'s check ended in infra errors" + (f": {tasks}" if tasks else "")


def _owner_why(c: Candidate) -> str:
    erred = "failed to list" if c.verdict.state == LIST_FAILED else "ended in infra errors: " + ", ".join(
        sorted({LAUNCH_LOG_RE.sub("", f.task) for f in _erred(c.verdict)}))
    return (f"#{c.members[0]}'s check, with only it merged on {c.base[:12]}, {erred}, again after it was enqueued again.  "
            "Nobody is ejected for it: it waits behind the other PRs, enqueued again, until its check passes or a push "
            "changes it (a hang, an out-of-memory kill and an undeclared read are a change's to fix)")


def _told(c: Candidate, outcomes: list[Outcome]) -> bool:
    """Whether ``c``'s lone member was set aside at its head before (`_set_aside`): its owner and infra were rung then."""
    return _set_aside(c.members[0], c.heads[0], outcomes)


def _set_aside(number: int, head: str, outcomes: list[Outcome]) -> bool:
    """Whether PR ``number`` was set aside at ``head`` before: an infra outcome of ``outcomes`` holds it there.  It stays so
    until it has a new head, as a clean check at that head lands it."""
    return any(o.state == INFRA and (number, head) in zip(o.members, o.heads) for o in outcomes)


def _waiting(s: Snapshot, ready: dict[int, Ready], chain: list[Candidate], landed: set[int], outcomes: list[Outcome],
             staged: list[Candidate]) -> bool:
    """Whether another PR waits behind the lowest candidate: in a candidate above it, in a staged batch whose records run
    passed, in a batch `main` alone would get, a Lean one or one of PRs with no Lean change, or suspected by a fail above
    before its base's word (`_unsaid`)."""
    if len(chain) > 1 or any(c.records is not None and c.records.state == PASS for c in staged):
        return True
    pool = _pool(ready, landed | {m for c in (chain[0], *staged) for m in c.members}, bool(staged))
    return bool(_next(s, pool, outcomes, [], ready)[0] or _batch(pool, outcomes, s.batch, 0, s.wide)) or any(
        _unsaid_holds(o, m) for m, o in _newest(outcomes, {r.number: r.head for r in pool}).items())


def _tree_why(c: Candidate) -> str:
    return f"{c.sha[:12]}'s check ended in infra errors on two or more nodes, which follow its tree: " + ", ".join(
        f.task for f in _tree(c.verdict))


def _wide(r: Ready, wide: frozenset[int]) -> bool:
    """Whether ``r`` is a wide member: ``wide`` names it and the `lean` limit counts it (`Ready.lean`)."""
    return r.lean and r.number in wide


def _next(s: Snapshot, pool: list[Ready], outcomes: list[Outcome], chain: list[Candidate],
          built: dict[int, Ready], room: bool | None = None) -> tuple[tuple[int, ...], str]:
    """The Lean batch to open on ``chain``'s top from ``pool`` (in rank order), and why it is none while its PRs wait for a top
    it may go on ('' otherwise; ``built``: the chain's members as built).  It holds Lean PRs only, whether or not a PR with
    no Lean change waits: while a pinned one (`Snapshot.pinned`) that a batch may take (`_takes`) waits, the pinned ones alone,
    up to `batch` and under no `lean` limit; else the first in rank, up to `lean`, so at 0 none but a pinned one set aside.  A
    lone one set aside opens a batch only in its turn, behind every PR of ``pool`` a batch may take and every one set aside
    longer, whatever their change (`_batch`; at `lean` 0, no Lean PR but a pinned one).  With a records run, none opens,
    pinned or not, while ``pool`` holds a PR with no Lean change that changes a Lean input (`Ready.lean_input`) and that a
    batch may take, whatever its rank, where a batch could take it now (``room``: the chain's room under `depth`, counting
    batches built apart; unset, ``chain`` itself is under `depth`), or ``chain`` holds a Lean change (`_goes_first`): staged,
    the batch would keep that PR out of every build for its whole run, and each batch staged after it again, so the PR goes
    first, in the tick's batch or a later one.  On a full chain holding no Lean change no batch could take it, and the batch
    opens.  None opens
    while the chain holds a wide Lean change; nor, with a records run, while it holds a lone PR set aside before at its
    head (`_told`) that has a Lean change: when its check errs again it leaves the chain, and a batch staged on it is
    staged again (one with no Lean change, set aside at its head, `_set_aside`, holds none back, as it goes first no
    more, `_goes_first`); nor, with a records run, on a top candidate that is a lone PR set aside before, which its check
    decides first; nor, with no records run (`Snapshot.records` off: it takes a place on the chain), on a top candidate
    holding a Lean change, so at most every second build is one."""
    newest = _newest(outcomes, {r.number: r.head for r in pool})
    leans = {r.number: r for r in pool if r.lean}
    pinned = [r for r in leans.values() if r.number in s.pinned]
    members = () if any(_takes(r, newest) for r in pinned) else _batch(list(leans.values()), outcomes, s.batch, s.lean, s.wide)
    members = members or _batch(pinned, outcomes, s.batch, s.batch, s.wide)
    if members and not _takes(leans[members[0]], newest) and members != _batch(
            [r for r in pool if not r.lean or s.lean or r in pinned], outcomes, s.batch, s.batch, s.wide):
        return (), ""
    if s.records and members and _goes_first(
            pool, newest, outcomes, len(chain) < s.depth if room is None else room, _leans(chain, built)):
        return (), ""
    wide = [m for c in chain for m in c.members if m in built and _wide(built[m], s.wide)]
    aside = [c.members[0] for c in chain if s.records and len(c.members) == 1 and _told(c, outcomes)
             and (r := built.get(c.members[0])) is not None and (r.lean or r.lean_input)
             and not (not r.lean and _set_aside(r.number, r.head, outcomes))]
    under = [c.members[0] for c in chain[-1:] if s.records and len(c.members) == 1 and _told(c, outcomes)]
    top = [m for m in chain[-1].members if m in built and built[m].lean] if chain and not s.records else []
    if not members or not (wide or aside or under or top):
        return members, ""
    held = (f"the chain holds #{wide[0]}'s wide Lean change" if wide else
            f"the chain holds #{aside[0]}, set aside before, which changes a Lean input" if aside else
            f"the chain's top, {chain[-1].sha[:12]}, holds only #{under[0]}, set aside before, whose check decides it first"
            if under else f"the newest candidate, {chain[-1].sha[:12]}, holds #{top[0]}'s Lean change")
    return (), (f"nothing built: with a Lean change, {', '.join(f'#{n}' for n in members)} wait{'s' * (len(members) == 1)} "
                f"while {held}, and no PR with no Lean change is ready to take")


def _leans(chain: list[Candidate], built: dict[int, Ready]) -> tuple[int, ...]:
    """The Lean members (`Ready.lean`, as ``built``) of the candidates on main's chain ``chain``."""
    return tuple(m for c in chain for m in c.members if m in built and built[m].lean)


def _goes_first(pool: list[Ready], newest: dict[int, Outcome], outcomes: list[Outcome], room: bool, leans: tuple[int, ...]
                ) -> Ready | None:
    """The PR of ``pool`` with no Lean change that changes a Lean input (`Ready.lean_input`), which a batch may take (`_takes`),
    first in rank, that no Lean batch opens ahead of with a records run (`_next`), or None.  It goes first while a batch of
    PRs with no Lean change could take it now, main's chain having ``room`` under `depth`; or while the chain holds a Lean
    change (``leans``, `_leans`), as with a records run only a batch once staged puts one there: a Lean batch staged on a
    full chain while it waited, which kept it out of every build for its run, is followed by no other while that batch is
    on the chain.  On a full chain holding no Lean change it waits beside the batch staged, as no batch could take it.  A
    batch already ahead of it when it began to wait, on main's chain or staged, that a red or infra outcome below drops and
    `_restack` stages again with the same or fewer members is no new batch for it, so it is staged again without this.  One
    set aside at its head (`_set_aside`, of ``outcomes``) goes first no more until it has a new head: it is batched as any PR,
    and holds no Lean batch back, so a PR whose check keeps erring can't keep stopping them."""
    waiting = [r for r in pool if r.lean_input and not r.lean and _takes(r, newest) and not _set_aside(r.number, r.head, outcomes)]
    return waiting[0] if waiting and (room or leans) else None


def _moves(cs: Iterable[Candidate], built: dict[int, Ready]) -> frozenset[str]:
    """The heads, as built, of the move PRs (`Ready.move`) candidates ``cs`` hold."""
    return frozenset(h for c in cs for m, h in zip(c.members, c.heads) if m in built and built[m].move)


def _crossing(r: Ready | None, moves: frozenset[str]) -> bool:
    """Whether a batch on the moves ``moves`` (their PRs' heads as built: on a candidate holding them, or in the tick that
    advances to one) may take ``r``: any PR with none; else no move, and only one that crosses each (`Ready.crosses`)."""
    return not moves or r is not None and not r.move and moves <= r.crosses


def _moves_last(members: tuple[int, ...], ready: dict[int, Ready]) -> tuple[int, ...]:
    """``members`` with their first move PR (`Ready.move`) last, the loop regenerating its move on what the rest merged, and
    any other move left for a later batch; with no move at all beside a member that changes `tools/move/`'s scripts
    (`Ready.scripts`), since a move and the restacks across it run `main`'s.  A batch on a candidate holding a move takes
    only the PRs that cross it (`_crossing`, `decide`), so no PR naming what it retires merges above it."""
    moves = [m for m in members if ready[m].move]
    rest = tuple(m for m in members if not ready[m].move)
    return rest if not moves or any(ready[m].scripts for m in rest) else (*rest, moves[0])


def _takes(r: Ready, newest: dict[int, Outcome]) -> bool:
    """Whether a batch may take ``r`` as any other PR: no pass or infra outcome holds it at its head (``newest``, `_newest`)."""
    return (o := newest.get(r.number)) is None or o.state not in (PASS, INFRA) and not _unsaid_holds(o, r.number)


def _batch(pool: list[Ready], outcomes: list[Outcome], size: int, lean: int, wide: frozenset[int],
           plain: frozenset[int] = frozenset()) -> tuple[int, ...]:
    """The next batch from ``pool`` (in rank order): each PR whose own limit allows it, while the batch is under its limit, with at
    most ``lean`` Lean PRs, a wide one (`_wide`) only as its first Lean PR, which fills that limit, and only PRs of ``plain``
    or none, as its first is.  A suspect's limit is
    half the suspects of the newest outcome holding it at its head (a fail or an infra split, `INFRA_SPLIT`), at least 1; a
    PR set aside (`infra`) comes after every other, alone, the longest set aside first, and none while a fail above suspects
    a PR of ``pool`` before its base's word (`_unsaid`): built below it, one that keeps erring would hold that word off."""
    newest = _newest(outcomes, {r.number: r.head for r in pool})
    unsaid = any(_unsaid_holds(o, m) for m, o in newest.items())
    at = {id(o): i for i, o in enumerate(outcomes)}
    batch: list[int] = []
    limit, leans = size, 0
    for r in sorted(pool, key=lambda r: at[id(o)] if (o := newest.get(r.number)) is not None and o.state == INFRA else -1):
        if len(batch) >= limit:
            break
        o, w = newest.get(r.number), _wide(r, wide)
        if (o is not None and (o.state == PASS or _unsaid_holds(o, r.number))) or (r.lean and (leans >= lean or w and leans > 0)) or (
                batch and (r.number in plain) != (batch[0] in plain)):
            continue
        if o is not None and o.state == INFRA and (batch or unsaid):
            break
        allowed = (max(1, len(o.suspects) // 2) if o is not None and o.state in (FAIL, INFRA_SPLIT) and r.number in o.suspects else
               1 if o is not None and o.state == INFRA else size)
        if len(batch) < allowed:
            batch.append(r.number)
            limit, leans = min(limit, allowed), lean if w else leans + r.lean
    return tuple(batch)


def _newest(outcomes: list[Outcome], want: dict[int, str]) -> dict[int, Outcome]:
    """For each PR of ``want`` ({number: head}), the newest of ``outcomes`` that holds it at that head."""
    found: dict[int, Outcome] = {}
    for o in reversed(outcomes):
        if len(found) == len(want):
            break
        for m, h in zip(o.members, o.heads):
            if m not in found and want.get(m) == h:
                found[m] = o
    return found
