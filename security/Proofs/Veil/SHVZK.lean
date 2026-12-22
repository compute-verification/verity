import Proofs.Veil.Hiding
import security.Definitions.Argument

/-!
# VEIL's inner proof as an instance of `Verity.Security.SHVZK`

The instance reads the inner proof as an argument: the statement is the rows `x` (public, fixed by the masked
transcript), the witness is the base pads `b` (`InnerRel`), the honest verifier's coins are `InnerCoins`, the tape is
`Tape`, and the transcript is `InnerView`, what the verifier sees at those coins. The pads code `C` and the sacrifice's
indices `tr` are protocol structure. `Dist` is `PMF`, `close` is equality, and efficiency stays an abstract predicate,
which must accept the explicit simulator (`innerSim` over a uniform tape).

The simulator receives exactly what `SHVZK` discloses: the statement (the rows) and the honest verifier's coins. It
receives no pads, no witness and no verdict.
-/

set_option autoImplicit false

namespace Veil

open Verity.Security

variable {F : Type} [Field F] [Fintype F] [DecidableEq F] [CharP F 2] {s nA : ℕ}

/-- The honest prover with tape `t`: at each coin vector, its messages and the entries the verifier opens. -/
def innerHonest (C : PadCode F s) (tr : Triple s) (x : Fin nA → Lin F s) (b : Fin s → F) (t : Tape F s C.nP) :
    InnerCoins F nA C.q → InnerView F s C.nP C.q :=
  fun c => innerProver C x tr b c t

/-- **The inner proof is SHVZK**, in the generic definition, at every coin vector, with error zero. -/
theorem inner_SHVZK (C : PadCode F s) (hC : C.Hiding) (tr : Triple s) (htr : tr.Apart)
    (efficient : ((Fin nA → Lin F s) × InnerCoins F nA C.q → PMF (InnerView F s C.nP C.q)) → Prop)
    (heff : efficient fun xc => (PMF.uniformOfFintype (Tape F s C.nP)).map (innerSim C xc.1 tr xc.2)) :
    SHVZK (Dist := PMF) (InnerRel tr) (innerHonest C tr) id (fun P c _ => P c)
      (PMF.uniformOfFintype (Tape F s C.nP)) efficient Eq := by
  intro _
  refine ⟨_, heff, fun r => ?_⟩
  obtain ⟨⟨⟨x, b⟩, hxb⟩, c⟩ := r
  show (PMF.uniformOfFintype (Tape F s C.nP)).map (innerProver C x tr b c) =
    (PMF.pure (x, c)).bind fun xc => (PMF.uniformOfFintype (Tape F s C.nP)).map (innerSim C xc.1 tr xc.2)
  rw [PMF.pure_bind]
  exact inner_shvzk C x tr htr b hxb.1 hxb.2 c (C.hides hC c.w)

end Veil
