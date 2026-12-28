import Proofs.Constructions.Wipe.Relation
import Proofs.Constructions.Wipe.Codec
import Proofs.Constructions.Wipe.Verifier
import Proofs.Constructions.Wipe.Sound
import Proofs.Constructions.Wipe.Complete
import Proofs.Constructions.Wipe.Listed

/-!
# The wipe: memory accounting by overwriting

The memory attester streams `n` labels of 64 bytes into a server's memory, then asks for `k` of them at random, one at a
time, each due within a deadline, and signs the session. A server that kept much of what it held cannot hold them all.

## What can be claimed today

* The accept of onsite's list (`verity/wipe/v0`, entry `wiped`) certifies nothing (`certifies_nothing`): it publishes
  `certified` false and all of memory as what may survive, since no attester signs the server's egress.
* The counted wipe (`verity/wipe/counted/v0`), which can certify, runs only in the development composite
  `onsite-counted`.
* The list's parameters bound little (`list_threshold`): at 4 labels and 3 reads, 1,671 of 2,048 bits may survive,
  before egress. There the counted wipe's published bound exceeds the memory (`list_says_nothing`).

## (i) What is fixed before what

1. The verifier's parameters (`WipeSpec.Params`): server, labels, reads, deadline, tiers and trusted keys. Then its
   session id.
2. The attester draws a secret, which gives the labels' key, and sends the fill, which the prover acknowledges. It then
   draws its coins, which give the `k` reads, and sends the verifier a commitment to them.
3. Read by read, the attester names a label and the prover answers. After a late answer it asks nothing more.
4. The attester sends the prover its record and signature, the prover sends the verifier the evidence, and the attester
   opens its coins to the verifier. The verifier decides (`verify`).

The prover chooses what it keeps when the fill ends, every answer, and the evidence it relays.

## (ii) What acceptance establishes

* `relation_or_break` (ONE execution): the evidence is a session of the verifier's own wipe under a trusted key, the
  attester ran it with every read answered by its label in time, and its coins open (`Relation`); or an explicit break,
  a SHA-512 collision or an LMS signature the attester never made (`Break`). No other assumption.
* `erasure` (a PROBABILITY over the server's `q` bits of prior content, the reads and the key): the server passes with
  no break and still recovers those `q` bits with probability at most `2^-128 + prfAdvantage`, once `q ≥ foreignBits +
  E`. Hypotheses:
  * the labels are a pseudorandom function: an idealized primitive, SHA-512 under a secret key, with error term
    `prfAdvantage`, which nothing here bounds and which cannot be dropped (`erasure_needs_prf`);
  * the key and the reads are uniform: an idealized primitive, the SHA-512 derivation of both from fresh bytes, with NO
    error term stated;
  * `Faithful`, the attester's half: trust in the memory attester, that it uses that key and those reads and nothing
    else gives the server a label;
  * `Faithful`, the server's half: its answers are a function of the `M` bits it holds when the fill ends, the `E` bits
    it sent out and the reads so far. A `Prop` still to be proved, about the hardware: every tier is in `M`, all egress
    in `E`. It limits what the server stores, not the kind of computation it performs.
* `counted_session_or_break` (ONE execution): the same session or explicit break, without the coins' openings.
* `counted_erasure` (a PROBABILITY, over the same): both checks accept, tied, certify at most `foreignBits + E` and show
  no break while `q ≥ foreignBits + E` bits are recovered, with the same bound. Hypotheses: `erasure`'s first two, and
  `Model`: trust in both attesters (`counter`, `uses`), and two `Prop`s still to be proved, `started` and `onlyWayOut`.
* `complete`, `premises_hold`, `model_holds`: honest wipes are accepted, and each bound's hypotheses hold at one.
* `Composite.composite_accepts` (ONE execution): `onsite-counted` accepts only where both do, tied. No assumption.

What acceptance does not establish: any bound on `E`, so the list's accept alone bounds nothing that survives; that
memory is empty; that a tier not declared was wiped; or anything after the one wipe.

## (iii) How Verity uses it

No theorem of Core's reads these results. The first missing hypothesis is a bound on the server's egress `E`: the list
measures none, and the counted wipe needs `onlyWayOut`, that the one counted link is the only way out.

The check is not yet a graph. It has three parties: the prover, the memory attester and the verifier. `Rounds.pous` is
closest: with the fill as its input 0, its probes are the wipe's reads, each a challenge, a reply and a timed test by
the attester. It lacks:
* two turns before the probes: the attester sends the fill, and the prover receives and acknowledges it. `pous` shows
  its input 0 to the attester alone;
* the messages `verify` reads: the attester's commitment before the first read, its signed record to the prover, the
  evidence the prover relays, the attester's openings, and the verifier's test on them. In `pous` the attester's bit
  goes straight to the verifier, unsigned;
* a stop after a late answer: `pous` sends every challenge;
* any limit on what the prover keeps. Core's `Strategy` answers from everything it was delivered, the fill included, so
  one passes every read whatever else it keeps. The server's half of `Faithful` would have to restrict the strategies.

The counted wipe also needs a fourth party, the network attester, whose two marks enclose the fill and the reads.

## Findings

* The deployed `WipeSurvivorBound` assumes a certified accept of `check`, which never happens (`survivorBound_vacuous`,
  `survivorBound_misses_counted`), and `wipeCountTied`'s bound in bits says nothing (`egress_saturated`).
* The openings show the reads were committed to before they were asked, but no check compares them with the session.
* A counted certificate can bound nothing (`short_wipe_says_nothing`, `informative_iff`), its size is the case's and not
  the verifier's (`memory_unheld`), and `started` is checked by nothing (`started_unchecked`).

The counted wipe (`Counted`, `CountedComplete`, `Composite`) builds by name: imported here it passes the limit on memory
mappings.
-/
