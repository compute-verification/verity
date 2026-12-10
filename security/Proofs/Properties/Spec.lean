module

public import Proofs.Properties.Spec.List
public import Proofs.Properties.Spec.Adaptive

/-!
# Proofs of `Properties.Spec`

`allAccepts` is `Loop.all_verdictAt` and `adaptiveAccepts` is `Loop.adaptive_verdictAt`: each simulates the walk of the
importing spec, on every log the verdict's loop reaches, by the walk of the imported spec's run on the part of the log
inside it.
-/

@[expose] public section

namespace Properties.Spec

theorem allAccepts : AllAccepts := fun specs pp x now held fuel kept h =>
  Loop.all_verdictAt specs pp x now held fuel kept h

theorem adaptiveAccepts : AdaptiveAccepts := fun S id most read pp now held fuel kept h =>
  Loop.adaptive_verdictAt S id most read pp now held fuel kept h

end Properties.Spec
