module

public import constructions.PoUS.Join
public import constructions.PoUS.Open

/-! # Proof of useful space, by timed probes

The prover declares a payload by its commitment, picks a salt and holds the ENCODED MEMORY: n words,
word i decoding under the salt to the payload's word i. It sends both, and the verifier decodes them
against the declaration. Then k probes, one after another: the memory attester draws an address, the
prover replies with a word, and the attester reads its clock and tests the reply. The graph (`graph`)
is one chain of turns. Core's `Rounds.pous` is the probes without the setup (`coreProbes`).

In Core's design. Computation: the payload W itself, which `payload` reads back from the memory.
Construction: `Encoder.memory`, whose additional values T are the encoded memory; its c is the prover's own
salt, not a challenge; `y = f x` is `Encoder.correct`, where every encoding decodes, which is proved of the
toy codec alone (`Toy.correct`). Response: T itself, the whole memory at setup and then one word a probe. Handoff: no
`Matches` theorem; missing is that each reply's bits sit on fixed wires over a family of runs; the consumer
here, Core's `Verity.Storage.space`, reads the replies and not a `Matches`. Program form: plain Lean
functions called from the graph's rounds; none is in Core's Dataflow yet.

## (i) What the prover has to solve

Fixed before each challenge:
* Before any message: the declaration (the payload's commitment), the graph's input; the primitives and
  sizes (`Scheme`), a Lean parameter no message carries.
* Before the first address: the salt and the memory, the prover's reply to the declaration alone
  (`setup_fixed`: ONE prover as the attester's inputs vary, no assumption). A payload and a salt have
  one encoded memory (`one_memory`, the encoder's law).
* Before address j: the replies to the earlier addresses, by the graph's order. The theorem is Core's, for
  any graph (`Rounds.Execution.Strategy.fixed`: a reply is fixed by what was delivered up to it); this
  library states none of its own past the setup.

Still the prover's choice:
* After each address: its reply, any function of all it has seen.
* At any time: what it RETAINS of the memory. No message of a run shows it.

## (ii) What acceptance establishes

Kept apart: the check passed; the bound holds with the codec idealized; the bound applies here.

* The check passed: `accepted`, `accepts_holds`. ONE execution, any prover. The first message is a
  salt and n words that decode to a payload the declaration opens to, and each probe's reply came within
  `limit` on the attester's clock and is that memory's word at the address; or, break returned, the finder
  `findProbeBreak` returns the two words, of one digest. Trust in a device, the memory attester: fresh
  addresses and a right clock, whose first reading was taken when the address was sent: the graph gives
  both readings after the reply.
* The bound holds with the codec idealized: `headline_runs`, the headline. COUNT over runs of `graph` against
  the prover any devices induce (`Device.prover`: one device after each sequence of addresses). Counted over: a
  family of memories, each once, and every sequence of the attester's k addresses, each uniform. The
  payload and the salt are fixed and may be known to the device; the codec is the execution's. The
  accepted runs are at most a share (1 − (e+1)/n)^k + 2^-s/n^k, and κ runs more, for a family of at least
  2^(S + n·g + e·c + 2·a·k + s) memories of n words below q, n·q + 1 ≤ 2^c and n + 1 ≤ 2^a.
  - Primitive idealized: the codec at each address a uniform permutation of the q words. Then the
    memories of one payload are all q^n, equally often (argued, not in Lean). Error 2^-s/n^k; none is
    stated for the idealization, which the deployed codec is not known to meet.
  - Hardware bound: the device retains S bits before each probe, and between an address and the
    deadline obtains at most g bits that vary with the memory: bits received, and decode tests at one
    bit each. This excludes running the encoder in that interval. Derived from no machine.
  - Break returned; bounded by the finder's success κ: the runs on which `findBreak`, `findProbeBreak` at
    each probe of the audit, returns one. Nothing bounds κ yet for the deployed digest. `headline_unbroken`:
    the device-level count off those runs, with no κ.
  - Two steps. `headline`, about the devices alone: a COUNT over the pairs of a memory and k addresses on
    which every probe passes. `joins`, ONE execution, no assumption: the run of `graph` against the prover the
    devices induce is accepted exactly when `accepts` accepts the memory and the devices' replies at the
    addresses drawn. So the accepted runs are among those pairs (`accepted_le`).
  - Which provers. The runs counted are those of the prover devices induce. That another prover replies as
    devices that retain S bits and obtain g do is a hypothesis, the hardware bound above, and no theorem
    here. The form of a device alone restricts nothing: after given addresses, any function of the memory
    and the address is some device's reply (`Device.any`), if what it obtains is not bounded.

* `satisfiable`, `runs_satisfiable`, `point_satisfiable`, `point_listed_satisfiable` (`Satisfiable.lean`): the hypotheses
  of `headline`, `headline_runs`, `point` and `point_listed` hold together, each at a bound below one, with a device
  that passes on some pair (`runs_satisfiable`: some run of the graph accepted), at toy primitives whose digest is the
  word itself, so κ = 0.

Not established:
* That the bound applies to this implementation, at any parameters. With the deployed codec a
  function, the family is one memory and `large` fails (`one_memory_fails`). `Applies` (`Open.lean`), a `Prop` still to be
  proved, is what is needed: no device a stated machine can be within the deadline answers all but e
  addresses. It is a restriction on what the prover computes, so it is in no headline.
* `SharpTests` (`Open.lean`), a `Prop` still to be proved: T decode tests priced below T bits an address.

## (iii) How Verity uses it

First missing hypothesis: `Verity.Storage.space`, Core's storage theorem, takes a duplicate-free
family of memories on which the prover's replies are a function of what it retains and obtains.
Acceptance gives the replies. The family exists only with the codec idealized.

The deployed check (`Verity.Constructions.PoUS.refines`): ONE execution. Where it accepts, `accepts`
accepts the run's values at the deployed primitives, or a break is returned: a SHA-512 collision or an LMS
forgery in the run's data. The converse is open.
There the prover relays the attester's signed record, the memory's commitment is a Merkle root, and the
attester commits to all the addresses at once.

Parameter points, both values of `headline` over the whole family, with g = 128 bits a probe; by
`accepted_le` each bounds the accepted runs of `graph` too:
* `point`: 2^19 words of 16,448 bits, 105 probes. A device that retains 8,101,957,840 bits, 93.95% of
  the memory, passes on a share under 1% + 2^-128 (`point_error`), and κ pairs more.
* `point_listed`, the deployed list: 9 words, 8 probes. For a device that retains 146,688 of 148,032
  bits the bound is (8/9)^8 + 2^-128/9^8, over 38% (`point_listed_error`), and κ pairs more.
  The deployed check publishes no certificate there.

Do not conclude: anything about what the prover retained, computed or received from an accept alone.
The served summary's `certified: true` can mean the first statement only. -/

@[expose] public section
