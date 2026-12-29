import Proofs.Constructions.FlockTyped.LincheckLaw
import Proofs.Constructions.FlockTyped.ZerocheckLaw
import Proofs.Constructions.FlockTyped.LoopLaw
import Proofs.Constructions.FlockTyped.MaskedLaw
import Proofs.Constructions.FlockTyped.Game
import Proofs.Constructions.FlockTyped.Sound
import Proofs.Constructions.FlockTyped.Clear

/-!
# Flock's two sumchecks as functions: their laws and ties

The functions are `experimental/constructions/FlockTyped.lean`'s. `LincheckLaw.lean`: the lincheck's completeness,
at a field of characteristic 2 (`lincheck_correct`). `Game.lean`: the game's zerocheck is `zerocheck` on the messages
received and the coins drawn (`zerocheck_eq`). `Sound.lean`: the zerocheck's phase lemma, stated on it
(`zerocheck_sound`). `Clear.lean`: at `F128`, a round of `zerocheck` is a round of the dataflow program's zerocheck,
for any way of holding a number (`zerocheck_round`), and a run of its rounds in the clear ends at the fold
(`clear_zerocheck_rounds`).
-/
