import Proofs.Constructions.FlockTyped.Game
import Proofs.Constructions.FlockTyped.Sound
import Proofs.Constructions.FlockTyped.Clear

/-!
# Flock's two sumchecks as functions: the ties

The functions are `experimental/constructions/FlockTyped.lean`'s. `Game.lean`: the game's `lincheck` and `zerocheck`
are those functions on the messages received and the coins drawn (`lincheck_eq`, `zerocheck_eq`). `Sound.lean`: the
two phase lemmas, stated on them (`lincheck_sound`, `zerocheck_sound`). `Clear.lean`: at `F128`, a round of each is a
round of the dataflow program's sumchecks, for any way of holding a number (`lincheck_round`, `zerocheck_round`), and
a run of the rounds in the clear ends at the fold (`clear_lincheck_rounds`, `clear_zerocheck_rounds`).
-/
