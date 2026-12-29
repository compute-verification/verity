module

public import Proofs.Flock.Claims.ZK.SplitInner
import Mathlib.Algebra.Order.Floor.Extended
import Mathlib.Algebra.Order.Interval.Basic
import Mathlib.Analysis.Complex.UpperHalfPlane.Basic
import Mathlib.Analysis.SpecialFunctions.Bernstein
import Mathlib.Analysis.SpecialFunctions.Gamma.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Combinatorics.Enumerative.DyckWord
import Mathlib.Combinatorics.SimpleGraph.Triangle.Removal
import Mathlib.Data.NNRat.Floor
import Mathlib.Data.Nat.Choose.Multinomial
import Mathlib.Geometry.Euclidean.Altitude
import Mathlib.NumberTheory.Chebyshev
import Mathlib.NumberTheory.Height.NumberField
import Mathlib.NumberTheory.Height.Projectivization
import Mathlib.NumberTheory.LucasLehmer
import Mathlib.NumberTheory.SelbergSieve
import Mathlib.RingTheory.Radical.NatInt
import Mathlib.Tactic.Echelon.Zsqrtd
import Mathlib.Tactic.NormNum.Irrational
import Mathlib.Tactic.NormNum.IsCoprime
import Mathlib.Tactic.NormNum.IsSquare
import Mathlib.Tactic.NormNum.LegendreSymbol
import Mathlib.Tactic.NormNum.ModEq
import Mathlib.Tactic.NormNum.NatFib
import Mathlib.Tactic.NormNum.NatLog
import Mathlib.Tactic.NormNum.NatSqrt
import Mathlib.Tactic.NormNum.Ordinal
import Mathlib.Tactic.NormNum.Parity
import Mathlib.Tactic.NormNum.Prime
import Mathlib.Tactic.NormNum.RealSqrt
import Mathlib.Topology.Sheaves.Init
import Proofs.Flock.Claims.ZK.SentE
import Proofs.Flock.Soundness.Refine.Arith

/-!
# The cut's `Y` is the session's (`Masked.InnerY`)

Where the shared phases reach table `j`'s rep `r`'s inner proof and `β`'s round (the slot's `+ 2`) is answered, the cut's
source sends `Y` (`repSrcCut`'s `y`) as the session's `InZ.y` at the honest pads:

* the cut sent rep `r`'s `Y` (`famSent`'s `fin r`): no refusal is seen by round `n`, past `β`'s round, so every check up
  to rep `r`'s inner proof passes (`famPasses_of`);
* where the cut sent `Y`, it is `InZ.y`'s array at the honest pads (`innerYE`).
-/

@[expose] public section

namespace Claims.ZKMal.Masked

open Claims FlockSoundness FlockSoundness.Refine FlockSoundness.Discharge
open CoinLayer

local notation "𝔽" => FlockLevel3.GF128

/-! ## The cut's `Y` -/

/-- **The cut sent rep `r`'s `Y₁`** once `β`'s round is seen: `h + β·μ` at the cell's base, `β` the coin at its round. -/
private theorem cutE_Y1 {x : Msg} (hx : Live x) {c : Fin (refK x) → FlockDeploy.Coin} {n : ℕ} (hn : ¬ Refused x c n)
    {s spec} (hs : FlockDeploy.setupOf true x = some (s, spec, stsOf x)) (w : Claims.Flock.Wit) (τ : UE.Tape)
    (j : Fin (jOf x)) (r : Fin 2) (h : betaSlot x j.val r.val + 1 ≤ n) :
    (cutE x c w τ j).Y1 r = some fun i =>
      ((tabC PE x j).T (czExe PE x c j)).tab.hFull (((UE.tape x τ).1 j).2.2.1 r) i +
        fOf (betaAt c j.val r.val) * ((UE.tape x τ).1 j).2.2.2.2.2.1 r i := by
  have hpass := famPasses_of (pointReads_czExe PE) (coinReads_czExe PE) hx hn hs j r .inner h
  rw [← ((coinReads_czExe PE) x c j r).1]
  exact ite_eq_left hpass

/-- **`InnerY`**: once `β`'s round is answered, the cut's `Y` is `InZ.y` at the honest pads. -/
theorem innerY : InnerY := by
  intro x w τ c n j r cons L hA hlt _
  obtain ⟨hx, -, hn, s, spec, hs, -⟩ := hA
  have hj := lt_of_jOf j
  obtain ⟨y⟩ := hx.2 j.val hj
  have hst : (stsOf x)[(2 * j.val + r.val) / 2]! = (stsOf x)[j.val] := by
    rw [show (2 * j.val + r.val) / 2 = j.val by omega]
    exact getElem!_pos (stsOf x) j.val hj
  have hz : _root_.Flock.Zk.schedule (stsOf x)[(2 * j.val + r.val) / 2]!.wideLeaf (stsOf x)[(2 * j.val + r.val) / 2]!.m = .ok (y.sch, y.tPad) := by
    rw [hst]
    exact y.hz
  have hβs : betaSlot x j.val r.val = innerSlotE x j r + 2 := by
    show repSlot x _ _ = repSlot x _ _ + 2
    rw [repSlot_eq hs hz, repSlot_eq hs hz]
    simp only [innerOff]
    omega
  exact innerYE hs c w τ j r rfl (by rw [cutE_Y1 hx hn hs w τ j r (by omega)]; exact Option.some_ne_none _)

end Claims.ZKMal.Masked
