module

public import Proofs.Constructions.Pouw.Sound
public import Proofs.Properties.Pouw.PearlPlus.Witnesses

/-!
# PoUW, a run that is accepted

The kernel evaluates `check` on a run of one tile that opens and passes, so `accept_checks` isn't vacuous. The umbrella
doesn't import this file: the evaluation takes more memory than the rest of the package together.
-/

@[expose] public section

namespace Verity.Constructions.Pouw

open PouwVerifier.PearlPlus Properties.Pouw.PearlPlus

/-- The one-tile run is accepted, and its tile was opened and accepted. It is a test instance's, so it credits nothing. -/
theorem accepted_run : (check testRun testOpener).accept = true ∧
    Accepted testPass 0 testOpening :=
  ⟨acceptMeans_drawn, .inl tileAcceptMeans_derived⟩

end Verity.Constructions.Pouw
