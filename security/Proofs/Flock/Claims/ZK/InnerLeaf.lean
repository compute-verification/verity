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
import Proofs.Flock.Soundness.Refine.Arith

/-!
# The triple's openings and `τ`'s leaf on the cut

Two of `SplitInner`'s statements, each read off the tape at the executable's layout:

* `innerTriple`: the cut's `ρ_in`, `σ_in` are `ε·h_fa + h_tx` and `h_fb + h_ty` at the honest pads (`innerTripleE`),
  with `ε` the coin `czExe` reads `ζ` from.
* `innerTauLeaf`: the cut's `τ` commitment is the real view's (`cutV_viewsAt`), `leafT` of its `τ` and `y_τ`, and
  `y_τ`'s bytes are the honest pads' `τ` salt (`ytau_saltBytes`).
-/

@[expose] public section

namespace Claims.ZKMal

open Claims FlockSoundness.ZK
open FlockSoundness.Discharge
open CoinLayer

namespace Masked

/-- **The tape's `y_τ` bytes are the honest pads' `τ` salt** at any table, rep and layout: `padsOf` fits the
cell's bytes to `TAU_SALT_BYTES`. -/
theorem ytau_padsOf (τ : UE.Tape) {i : ℕ} (hc : i < Claims.Flock.zkTableCap) (r : Fin 2)
    (L : _root_.Flock.Zk.PadLayout) :
    ZkView.saltBytes ((τ ⟨i, hc⟩).2.1.2.2 r) = (FlockComplete.padsOf (UE.tapeZk τ) i r.val L).tauSalt := by
  show _ = FlockComplete.fitBytes 192 (fAt ByteArray.empty (fun r => ZkView.saltBytes ((cellAt τ i).2.1.2.2 r)) r.val)
  rw [cellAt_lt τ hc, fAt_lt _ _ r.isLt, fitBytes_of_size (saltBytes_size _)]

/-- **`y_τ`'s bytes are the honest pads' `τ` salt**: table `j`'s rep `r` real view reads `y_τ` from the tape's cell `j`,
and `padsOf` fits the same bytes to `TAU_SALT_BYTES`. -/
theorem ytau_saltBytes (x : Msg) (c : Fin (refK x) → FlockDeploy.Coin) (w : Claims.Flock.Wit) (τ : UE.Tape)
    (j : Fin (jOf x)) (r : Fin 2) :
    ZkView.saltBytes (((session (fun _ _ => 0) (tableData PE QE UE)).viewsAt x c (wtOf PE x w) τ j).ytau r) =
      (innerPadsE x τ j r).tauSalt :=
  ytau_padsOf τ (lt_of_lt_of_le j.isLt (jOf_le_cap x)) r (innerLayE x j)

/-- Table `j`'s rep `r` source on the cut is `repSrcCut` of the cut. -/
private theorem innerSrcRepE_eq (x : Msg) (c : Fin (refK x) → FlockDeploy.Coin) (w : Claims.Flock.Wit) (τ : UE.Tape)
    (j : Fin (jOf x)) (r : Fin 2) :
    innerSrcRepE x c w τ j r = repSrcCut PE x (czExe PE x c) (cutE x c w τ) j r := by
  unfold innerSrcRepE srcE tabSrcCut
  rw [dite_eq_left j.isLt]
  exact dite_eq_left r.isLt

private theorem tcOf_sha512 (t : _root_.Flock.F128) (s : ByteArray) :
    FlockComplete.Replay.InZ.tcOf _root_.Flock.Sha512.hash t s = _root_.Flock.Zk.tauCommitment t s := rfl

/-- **`InnerTauLeaf`**: the cut's `τ` commitment is the real view's, `leafT` of its `τ` under `y_τ`, which is the
executable's `τ` commitment through SHA-512 under the honest pads' `τ` salt (`ytau_saltBytes`). -/
theorem innerTauLeaf : InnerTauLeaf := by
  intro x w τ c n j r cons L _
  have hV := (RefSession.cutV_viewsAt (session (fun _ _ => 0) (tableData PE QE UE)) x c (wtOf PE x w) τ).trans
    (cutOf_eq (fun _ _ => 0) x c w τ)
  rw [innerSrcRepE_eq, ← ytau_saltBytes x c w τ j r, tcOf_sha512]
  show (cutE x c w τ j).tauCom r = _
  rw [← hV]
  show ((session (fun _ _ => 0) (tableData PE QE UE)).viewsAt x c (wtOf PE x w) τ j).tauCom r = _
  show ZkView.leafT (((session (fun _ _ => 0) (tableData PE QE UE)).viewsAt x c (wtOf PE x w) τ j).tau r)
    (((session (fun _ _ => 0) (tableData PE QE UE)).viewsAt x c (wtOf PE x w) τ j).ytau r) = _
  rfl

/-- **`InnerTriple`**: the cut's `ρ_in`, `σ_in` are the session's at the honest pads (`innerTripleE`), `ε` the coin at
the rep's slot. -/
theorem innerTriple : InnerTriple := fun x w τ c _ j r _ _ _ _ => innerTripleE x c w τ j r rfl

end Masked

end Claims.ZKMal
