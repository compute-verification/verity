module

public import Proofs.Constructions.PoUS.Setup
public import Proofs.Constructions.PoUS.Signed

/-!
# PoUS: what ties the deployed checks to the library

The protocol, its headline and its hypotheses are stated in `experimental/constructions/PoUS.lean`. This folder holds
what reads the deployed checks:

* `Refines.lean` (a root of its own): the deployed run check refines the library's (`refines`, `setup_refines`). It
  reads `Sound`, `Relation` and `Verifier`: what an accept of `RunProtocol.check` establishes.
* `Complete`, `Witness`: when `RunProtocol.check` accepts, and which hypotheses hold together with an accept.
* `accepted_of_verify`: at the deployed point an accept of the check is the decision `storage` bounds. `instantiates_iff`:
  `storage`'s premise `Instantiates` is the open `AnswersAreCode`, at a session id of 32 bytes.
* `Decoder`: the deployed tree's open `DecodeIsModel`, proved (`Decoder.decodeIsModel`): the code's block decoder is
  the ring model's.
* Checks of other deployed executables, which the library does not state: `Setup` (`SetupProtocol.check`), `Verdict`
  (`MemoryAttester.Judge.judge`), `Timed` (`TimedAudit.verdict`), `Signed` (`SignedRun.check`).

What the deployed check does not establish:

* `not_indexCoin`: that the recorded indices are the drawn ones is false of the certified honest witness, which meets
  every premise of `storage` but its conjecture; `zeroAudit_indexCoin`, `zeroAudit_accepts`: it holds with an accept at a
  degenerate audit. Both on `PrimeP16448`, a `Prop` still to be proved, or the certified play holds a collision.
* `setup_record_not_session`: a setup record's signed message is no session's, or SHA-512 has a collision, so a key that
  also signs setup records adds no forgery.
* `certify_deployed`: the state bound is published with nothing of the chip or the side channels subtracted.
* `certify_small`: a store of `2^8` blocks is certified, on a theorem about ideal permutations and not P2.
* `list_outside`, `list_refusals`, `list_rounds`: at the list's 9 blocks and 8 rounds no statement here applies, the
  registered certificate's gate refuses the audit, and the per-round bound is above `7/10`.
-/

@[expose] public section
