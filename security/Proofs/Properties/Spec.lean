module

public import Proofs.Properties.Spec.List
public import Proofs.Properties.Spec.Stated

/-!
# Proofs of `Properties.Spec`

`listAccepts` is `Loop.list_verdictAt` and `statedAccepts` is `Loop.stated_verdictAt`: each simulates the walk of the
importing spec, on every log the verdict's loop reaches, by the walk of the imported spec's run on the part of the log
inside it.
-/

@[expose] public section

namespace Properties.Spec

theorem listAccepts : ListAccepts := fun specs pp x now held fuel kept h =>
  Loop.list_verdictAt specs pp x now held fuel kept h

theorem statedAccepts : StatedAccepts := fun S id most read pp now held fuel kept h =>
  Loop.stated_verdictAt S id most read pp now held fuel kept h

end Properties.Spec
