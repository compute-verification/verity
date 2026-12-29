import Proofs.Constructions.PoUS.Setup
import Proofs.Constructions.PoUS.Signed

/-!
# PoUS: what ties the deployed checks to the library

The protocol, its headline and its hypotheses are stated in `experimental/constructions/PoUS.lean`. This folder holds
what reads the deployed checks:

* `Refines.lean` (a root of its own): the deployed run check refines the library's (`refines`, `setup_refines`). It
  reads `Sound`, `Relation` and `Verifier`: what an accept of `RunProtocol.check` establishes.
* `Complete`, `Witness`: when `RunProtocol.check` accepts, and which hypotheses hold together with an accept.
* Checks of other deployed executables, which the library does not state: `Setup` (`SetupProtocol.check`), `Verdict`
  (`MemoryAttester.Judge.judge`), `Timed` (`TimedAudit.verdict`), `Signed` (`SignedRun.check`).
-/
