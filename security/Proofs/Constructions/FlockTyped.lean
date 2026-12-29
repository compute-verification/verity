import Proofs.Constructions.FlockTyped.LincheckLaw
import Proofs.Constructions.FlockTyped.ZerocheckLaw
import Proofs.Constructions.FlockTyped.LoopLaw
import Proofs.Constructions.FlockTyped.MaskedLaw
import Proofs.Constructions.FlockTyped.Game
import Proofs.Constructions.FlockTyped.Sound
import Proofs.Constructions.FlockTyped.Clear

/-!
# Flock's two sumchecks: their laws and ties

The functions and the graph are `experimental/constructions/FlockTyped.lean`'s. At a field of characteristic 2:
`LincheckLaw.lean` and `ZerocheckLaw.lean`, completeness of each computation (`lincheck_correct`, `zerocheck_rounds`,
`zerocheck_correct`); `LoopLaw.lean`, the graph's honest run ends at the computation's claim (`lincheckLoop_honest`,
`zerocheckLoop_honest`); `MaskedLaw.lean`, the masked claim at the true pads is the claim in the clear
(`masked_rounds`, `masked_zerocheckRounds`, `maskedLincheckLoop_honest`). `Game.lean` and `Sound.lean` tie the rounds
and the zerocheck to the game and its phase lemma; `Clear.lean`, at `F128`, ties `update` and `zerocheckRound` to the
dataflow program's rounds for any way of holding a number.
-/
