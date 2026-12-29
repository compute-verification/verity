import constructions.PoUS.Open

/-! # Proof of useful space, by timed probes

The prover declares a payload by its commitment, picks a salt and holds the ENCODED MEMORY: n words,
word i decoding under the salt to the payload's word i. It sends both, and the verifier decodes them
against the declaration. Then k probes, one after another: the memory attester draws an address, the
prover replies with a word, and the attester reads its clock and tests the reply. The graph (`graph`)
is one chain of turns. Core's `Rounds.pous` is the probes without the setup (`coreProbes`).

In Core's design. Computation: the payload W itself, which `payload` reads back from the memory.
Construction: `Encoder.memory`, whose additional values T are the encoded memory; its c is the prover's own
salt, not a challenge; `y = f x` is `Encoder.correct`, where every encoding decodes, which is proved of the
toy codec alone. Response: T itself, the whole memory at setup and then one word a probe. Handoff: no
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

Three statements, kept apart: the check passed; the bound holds with the codec idealized; the bound
applies to this implementation at this point.

* The check passed: `accepted`, `accepts_sound`. ONE execution, any prover. Break returned: at each probe the
  finder `collision` (`Common.HashCollision`) returns the memory's word and the reply, different and of one
  digest. The first message is a salt and n words that decode to a payload the declaration opens to, and
  each probe's reply is that memory's word at the address or the finder returns, read within `limit` on
  the attester's clock. Trust in a device, the memory attester: fresh addresses and a right clock. The
  graph gives both readings of a probe in one input, after the reply: that the first was taken when the
  address was sent is this trust.
* The bound holds with the codec idealized: `headline`. COUNT, any device. Counted over: a family of
  memories, each once, and every sequence of k addresses, each uniform. The payload and the salt are
  fixed and may be known to the device. The pairs on which every probe passes are at most a share
  (1 − (e+1)/n)^k + 2^-s/n^k, and κ pairs more, for a family of at least
  2^(S + n·g + e·c + 2·a·k + s) memories of n words below q, n·q + 1 ≤ 2^c and n + 1 ≤ 2^a.
  - Primitive idealized: the codec at each address a uniform permutation of the q words. Then the
    memories of one payload are all q^n, equally often (argued, not in Lean). Error 2^-s/n^k in the
    count, and none stated for the idealization, which the deployed codec is not known to meet.
  - Hardware bound: the device retains S bits before each probe, and between an address and the
    deadline obtains at most g bits that vary with the memory: bits received, and decode tests at one
    bit each. This excludes running the encoder in that interval. Derived from no machine.
  - Break returned; bounded by the finder's success κ: the pairs on which `auditCollision`, `collision` at
    each probe of the audit, returns one. Nothing bounds κ yet for the deployed digest. `headline_unbroken`
    is the count on the other pairs, with no κ; it takes no assumption on the digest (`audit`).

Not established:
* That the bound applies to this implementation, at any parameters. With the deployed codec a
  function, the family is one memory and `large` fails. `Applies` (`Open.lean`), a `Prop` still to be
  proved, is what is needed: no device a stated machine can be within the deadline answers all but e
  addresses. It is a restriction on what the prover computes, so it is in no headline.
* `SharpTests` (`Open.lean`), a `Prop` still to be proved: T decode tests at about 2·log2(T+1) bits an
  address in place of T.
* The join: that a run of `graph` against the prover a device induces is one the count counts.

## (iii) How Verity uses it

First missing hypothesis: `Verity.Storage.space`, Core's storage theorem, takes a duplicate-free
family of memories on which the prover's replies are a function of what it retains and obtains.
Acceptance gives the replies. The family exists only with the codec idealized.

The deployed check (`Verity.Constructions.Pous.refines`): ONE execution. Where it accepts, `accepts`
accepts the run's values at the deployed primitives, or a break is returned. The converse is open.
There the attester's bit is a signed record the prover relays, the memory's commitment is a Merkle
root, and the attester commits to all the addresses at once.

Parameter points, both values of the headline over the whole family, with g = 128 bits a probe:
* `point`: 2^19 words of 16,448 bits, 105 probes. A device that retains 8,101,957,840 bits, 93.95% of
  the memory, passes on a share under 1% + 2^-128 (`point_error`), and κ pairs more.
* `point_listed`, the deployed list: 9 words, 8 probes. For a device that retains 146,688 of 148,032
  bits the bound is (8/9)^8 + 2^-128/9^8, over 38% (`point_listed_error`), and κ pairs more. The deployed check publishes no
  certificate there.

Do not conclude: anything about what the prover retained, computed or received from an accept alone.
The served summary's `certified: true` can mean the first statement only. -/
