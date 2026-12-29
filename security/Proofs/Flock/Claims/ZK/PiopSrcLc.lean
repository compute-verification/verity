module

public import Proofs.Flock.Claims.ZK.PiopSrcVals
public import Proofs.Flock.Claims.ZK.SimPiopGo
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
import Proofs.Flock.Claims.Complete.Replay.LincheckAlgebra
import Proofs.Flock.Claims.Complete.Replay.RingSwitchAlgebra
import Proofs.Flock.Level3.FoldedBase
import Proofs.Flock.Soundness.Refine.Arith

/-!
# The deployed source's lincheck values at the opened coins

`PiopSrcE`'s lincheck fields: at the deployed source (`srcE`), table `j`'s rep `r` masks at the lincheck's layout
indices the plain prover's messages and `z_partial` at `lcCoins` after the zerocheck's `3 + (m − 6)` coins, plus the
session's pads.

* `Replay.Lc.combT_lcU`, `zrT_lcV`: the prover's halved circuit and witness columns after `j` rounds are the model's
  `lcU`, `lcV` folded at the first `j` round coins (`foldl_halve`, `FoldRealizes.fold`, `zr0_hcol`), so its round-`j`
  message is the model's (`msg_lcMsg`).
* `Masked.LcReads`, `lcReads_any`, `lcH_any`, `lcH_msg_any`, `PiopRead.lc`, `PiopRead.zp`: the lincheck's values at any
  `--zk` table, coin reader and trace; the deployed session's are their instances.
* `Masked.rhoF_out`, `tsF_lc`, `lcH_exe`: the sample's residual and round coins are the zerocheck's output `ρ` and the
  `lcCoins` round coins, so the cut's honest lincheck message is `lcMsg` at the executable's coins.
* `Masked.src_lc0`, `src_lc1`, `src_zp`: `PiopSrc`'s lincheck fields at the deployed source.
-/

@[expose] public section

namespace FlockComplete.Replay.Lc

open Flock FlockLevel3 FlockSoundness FlockSoundness.Refine

local notation "𝔽" => FlockLevel3.GF128

/-- **The prover's halved circuit after `j` rounds is the model's `lcU`** folded at the first `j` round coins. -/
theorem combT_lcU (S : Model.Statement) (c : CircuitFold) (hc : FoldRealizes c S) (zc : ZcOut)
    (hrho : zc.rho.size = S.m - 6) (cs : Challenges) (full : Array F128) (hf : full.size = 2 ^ S.kLog)
    (hfold : c.fold (cs.ca 0) (skipWeights zc.z) (zc.rho.extract 0 (c.kLog - 6)) = .ok full) (j : ℕ) {k : ℕ}
    (hk : k < 2 ^ S.kLog / 2 ^ j) :
    GF128.of (combT c full cs j)[k]! = Model.foldAll ((pushes cs.τ j).toList.map fOf) (2 ^ S.kLog)
      (Discharge.Composed.Lincheck.lcU S zc.z (cs.ca 0) (cs.cb 0) zc.rho) k := by
  have hk6 := S.hk6
  have hkm := S.hk
  have hK : c.kLog = S.kLog := hc.kLog
  have hρsz : (zc.rho.extract 0 (c.kLog - 6)).size = S.kLog - 6 := by
    rw [Array.size_extract, hrho, hK]; omega
  have hρv : vecOf (S.kLog - 6) (zc.rho.extract 0 (c.kLog - 6)) = fun j : Fin (S.kLog - 6) => fOf zc.rho[j.val]! := by
    funext j
    simp only [vecOf]
    rw [getElem!_pos _ _ (by rw [hρsz]; exact j.isLt), getElem!_pos _ _ (by rw [hrho]; omega),
      Array.getElem_extract]
    simp
  show fOf (combT c full cs j)[k]! = _
  rw [← foldl_pushes (c := c) (full := full) (cs := cs) j, ← Array.foldl_toList,
    foldl_halve _ _ k (by rw [Array.size_modify, hf, Array.length_toList, pushes_size]; exact hk),
    Array.size_modify, hf]
  refine foldAll_congr _ _ _ _ (fun col hcol => ?_) k
    (by rw [List.length_map, Array.length_toList, pushes_size]; exact hk)
  show GF128.of (full.modify c.pin (· + cs.cb 0))[col]! = _
  rw [modify_get! full c.pin col _ (by rw [hf]; exact hcol), hc.pin]
  have hsum : GF128.of full[col]! = ∑ i : Fin (2 ^ S.kLog),
      execArith.lagS (fOf zc.z) ⟨i.val % 64, Nat.mod_lt _ (by norm_num)⟩ *
        Model.eqAt (fun j : Fin (S.kLog - 6) => fOf zc.rho[j.val]!) (i.val / 64) *
          (fOf (cs.ca 0) * ((S.A₀ i ⟨col, hcol⟩).val : 𝔽) + ((S.B₀ i ⟨col, hcol⟩).val : 𝔽)) := by
    have hfr := hc.fold (cs.ca 0) (skipWeights zc.z) (zc.rho.extract 0 (c.kLog - 6)) full (skipWeights_size _)
      hρsz hfold ⟨col, hcol⟩
    rw [hρv] at hfr
    exact hfr
  unfold Discharge.Composed.Lincheck.lcU Model.comb
  rw [dite_eq_left hcol]
  by_cases hp : S.pin.val = col
  · rw [ite_eq_left hp, ite_eq_left hp.symm]
    show GF128.of (full[col]! + cs.cb 0) = _
    rw [of_add, hsum]
  · rw [ite_eq_right hp, ite_eq_right (Ne.symm hp), add_zero, hsum]

/-- **The prover's halved witness columns after `j` rounds are the model's `lcV`** folded at the first `j` round
coins. -/
theorem zrT_lcV (S : Model.Statement) (c : CircuitFold) (hK : c.kLog = S.kLog) (tr : Trace) (zc : ZcOut)
    (hrho : zc.rho.size = S.m - 6) (w : Model.Witness S.m)
    (hz : ∀ a : Fin (2 ^ S.m), Zc.bitF tr.z a.val = ((w a).val : 𝔽)) (cs : Challenges) (j : ℕ) {k : ℕ}
    (hk : k < 2 ^ S.kLog / 2 ^ j) :
    GF128.of (zrT c S.m tr zc cs j)[k]! = Model.foldAll ((pushes cs.τ j).toList.map fOf) (2 ^ S.kLog)
      (Discharge.Composed.Lincheck.lcV S zc.rho w) k := by
  have hzs : (zr0 c S.m tr zc).size = 2 ^ S.kLog := by simp [zr0, hK]
  show fOf (zrT c S.m tr zc cs j)[k]! = _
  rw [← zrT_foldl, ← Array.foldl_toList,
    foldl_halve _ _ k (by rw [hzs, Array.length_toList, pushes_size]; exact hk), hzs]
  exact foldAll_congr _ _ _ (Discharge.Composed.Lincheck.lcV S zc.rho w)
    (fun i hi => zr0_hcol S c hK tr zc hrho w hz (fun j => fOf zc.rho[S.kLog - 6 + j.val]!) (fun _ => rfl) i hi) k
    (by rw [List.length_map, Array.length_toList, pushes_size]; exact hk)

/-- **The prover's round-`j` lincheck message is the model's** (`lcMsg`) on `lcU`, `lcV` at its round coins. -/
theorem msg_lcMsg (S : Model.Statement) (c : CircuitFold) (hc : FoldRealizes c S) (tr : Trace) (zc : ZcOut)
    (hrho : zc.rho.size = S.m - 6) (w : Model.Witness S.m)
    (hz : ∀ a : Fin (2 ^ S.m), Zc.bitF tr.z a.val = ((w a).val : 𝔽)) (cs : Challenges) (full : Array F128)
    (hf : full.size = 2 ^ S.kLog)
    (hfold : c.fold (cs.ca 0) (skipWeights zc.z) (zc.rho.extract 0 (c.kLog - 6)) = .ok full) {j : ℕ}
    (hj : j < S.kLog - 6) :
    (GF128.of (msg c S.m tr zc full cs j).1, GF128.of (msg c S.m tr zc full cs j).2) =
      Discharge.Composed.Lincheck.lcMsg (2 ^ S.kLog)
        (Discharge.Composed.Lincheck.lcU S zc.z (cs.ca 0) (cs.cb 0) zc.rho)
        (Discharge.Composed.Lincheck.lcV S zc.rho w) ((pushes cs.τ (S.kLog - 6)).toList.map fOf) j := by
  have hK : c.kLog = S.kLog := hc.kLog
  have hf' : full.size = 2 ^ c.kLog := by rw [hK]; exact hf
  have h2 : 2 ^ S.kLog / 2 ^ j = 2 * (2 ^ S.kLog / 2 ^ (j + 1)) := half_pow (by omega)
  have hH : (combT c full cs j).size / 2 = 2 ^ S.kLog / 2 ^ (j + 1) := by
    rw [combT_size hf' j, hK, h2]
    exact Nat.mul_div_cancel_left _ (by norm_num)
  have hA : ∀ k, k < 2 ^ S.kLog / 2 ^ j → GF128.of (combT c full cs j)[k]! =
      Model.foldAll ((pushes cs.τ j).toList.map fOf) (2 ^ S.kLog)
        (Discharge.Composed.Lincheck.lcU S zc.z (cs.ca 0) (cs.cb 0) zc.rho) k :=
    fun k hk => combT_lcU S c hc zc hrho cs full hf hfold j hk
  have hV : ∀ k, k < 2 ^ S.kLog / 2 ^ j → GF128.of (zrT c S.m tr zc cs j)[k]! =
      Model.foldAll ((pushes cs.τ j).toList.map fOf) (2 ^ S.kLog) (Discharge.Composed.Lincheck.lcV S zc.rho w) k :=
    fun k hk => zrT_lcV S c hK tr zc hrho w hz cs j hk
  have htake : ((pushes cs.τ (S.kLog - 6)).toList.map fOf).take j = (pushes cs.τ j).toList.map fOf := by
    refine List.ext_getElem ?_ fun i h₁ h₂ => ?_
    · simp only [List.length_take, List.length_map, Array.length_toList, pushes_size]
      omega
    · simp [pushes_eq_map]
  unfold Discharge.Composed.Lincheck.lcMsg Discharge.Composed.Lincheck.roundMsg
  rw [htake]
  simp only [msg]
  rw [hH]
  refine Prod.ext ?_ ?_
  · dsimp only
    rw [Zc.of_sumF]
    refine Finset.sum_congr rfl fun k hk => ?_
    have hk' := Finset.mem_range.1 hk
    rw [of_mul, hA (k + 2 ^ S.kLog / 2 ^ (j + 1)) (by rw [h2]; omega),
      hV (k + 2 ^ S.kLog / 2 ^ (j + 1)) (by rw [h2]; omega)]
  · dsimp only
    rw [Zc.of_sumF]
    refine Finset.sum_congr rfl fun k hk => ?_
    have hk' := Finset.mem_range.1 hk
    rw [of_mul, of_add, of_add, hA k (by rw [h2]; omega), hA (k + 2 ^ S.kLog / 2 ^ (j + 1)) (by rw [h2]; omega),
      hV k (by rw [h2]; omega), hV (k + 2 ^ S.kLog / 2 ^ (j + 1)) (by rw [h2]; omega)]
    ring

end FlockComplete.Replay.Lc

namespace Claims.ZKMal

open Claims FlockSoundness.ZK
open FlockSoundness.Discharge
open CoinLayer

namespace Masked

local notation "𝔽" => FlockLevel3.GF128

/-- Table `j`'s rep `r` lincheck coins at the opened coins, after the zerocheck's `3 + (m − 6)`. -/
noncomputable abbrev lcE {x : Msg} (c : Fin (refK x) → FlockDeploy.Coin) (j : Fin (jOf x)) (r : Fin 2) :
    FlockComplete.Replay.Lc.Challenges :=
  FlockComplete.lcCoins (fun k i => slotAt c k i)
    (repBase x (2 * j.val + r.val) + 3 + ((zkTab x j).table.S.m - 6)) ((zkTab x j).table.S.kLog - 6)

/-- An array of `n` entries, each `f k`, is `pushes f n`. -/
theorem arr_eq_pushes {α : Type} [Inhabited α] {a : Array α} {f : ℕ → α} {n : ℕ} (hs : a.size = n)
    (h : ∀ k < n, a[k]! = f k) : a = FlockComplete.Replay.pushes f n := by
  refine Array.ext (hs.trans (FlockComplete.Replay.pushes_size f n).symm) fun k h1 h2 => ?_
  rw [← getElem!_pos a k h1, ← getElem!_pos (FlockComplete.Replay.pushes f n) k h2, h k (lt_of_lt_of_eq h1 hs),
    FlockComplete.Replay.pushes_get f n k (lt_of_lt_of_eq h1 hs)]

/-- Every lincheck message index is below `h_ab`. -/
theorem lc_lt_hab (L : _root_.Flock.Zk.PadLayout) {i t : ℕ} (hi : i < L.nLc) (ht : t < 2) : L.lc i t < L.hab := by
  simp only [_root_.Flock.Zk.PadLayout.hab, _root_.Flock.Zk.PadLayout.zp, _root_.Flock.Zk.PadLayout.lc]
  omega

/-- Every `z_partial` index is below `h_ab`. -/
theorem zp_lt_hab (L : _root_.Flock.Zk.PadLayout) {i : ℕ} (hi : i < 64) : L.zp i < L.hab := by
  simp only [_root_.Flock.Zk.PadLayout.hab, _root_.Flock.Zk.PadLayout.zp]
  omega

/-! ## At any table and coin reader -/

section AnyTable
variable {t : _root_.Flock.Stmt} {z : ZkHidden.ZkTab t} {cz : Composed.CoinsZK (Composed.RestOf z.table t)} {r : Fin 2}

/-- **A table's residual coins are the zerocheck's output `ρ`** at coins `cs` it reads them from. -/
theorem rhoF_out_any {cs : FlockComplete.Replay.Zc.Challenges}
    (h : ∀ k < z.table.S.m - 6, (Composed.rhoF z.table t cz r)[k]! = cs.ρ k) (tr : FlockComplete.Trace) :
    Composed.rhoF z.table t cz r = (FlockComplete.Replay.Zc.out z.table.S.m cs tr).rho :=
  arr_eq_pushes (by unfold Composed.rhoF; exact Array.size_ofFn) h

/-- **A table's lincheck coins are `ls`**: `α`, `β` and the round coins. -/
structure LcReads (z : ZkHidden.ZkTab t) (cz : Composed.CoinsZK (Composed.RestOf z.table t)) (r : Fin 2)
    (ls : FlockComplete.Replay.Lc.Challenges) : Prop where
  α : cz.rest.lcAlpha r = ls.ca 0
  β : cz.rest.lcBeta r = ls.cb 0
  τ : Composed.tsF z.table t cz r = FlockComplete.Replay.pushes ls.τ (z.table.S.kLog - 6)

/-- **A table's lincheck coins are `coin`'s** (`lcCoins`) where it reads each at its round after the rep's first, `b`. -/
theorem lcReads_any (coin : ℕ → ℕ → _root_.Flock.F128) (b : ℕ)
    (hα : cz.rest.lcAlpha r = coin (b + (3 + (t.m - 6))) 0) (hβ : cz.rest.lcBeta r = coin (b + (4 + (t.m - 6))) 0)
    (hτ : ∀ i, cz.rest.ts r i = coin (b + (5 + (t.m - 6) + i.val)) 0) :
    LcReads z cz r (FlockComplete.lcCoins coin (b + 3 + (z.table.S.m - 6)) (z.table.S.kLog - 6)) where
  α := hα.trans (congrArg (fun q => coin q 0) (Nat.add_assoc _ _ _).symm)
  β := hβ.trans (show coin (b + (4 + (t.m - 6))) 0 = coin (b + 3 + (t.m - 6) + 1) 0 from
    congrArg (fun q => coin q 0) (by omega))
  τ := by
    refine arr_eq_pushes (by unfold Composed.tsF; exact Array.size_ofFn) fun k hk => ?_
    unfold Composed.tsF
    rw [getElem!_pos _ k (by rw [Array.size_ofFn]; exact hk), Array.getElem_ofFn, hτ]
    show coin (b + (5 + (t.m - 6) + k)) 0 = coin (b + 3 + (t.m - 6) + 2 + k) 0
    exact congrArg (fun q => coin q 0) (by omega)

variable {cs : FlockComplete.Replay.Zc.Challenges} {ls : FlockComplete.Replay.Lc.Challenges}

/-- **A table's honest lincheck message is `lcMsg`** at the coins it reads. -/
theorem lcH_any (hρ : ∀ k < z.table.S.m - 6, (Composed.rhoF z.table t cz r)[k]! = cs.ρ k)
    (hz : Composed.zcF z.table t cz r = cs.z) (hl : LcReads z cz r ls)
    (zw : FlockSoundness.Model.Witness z.table.S.m) (tr : FlockComplete.Trace) (i : ℕ) :
    Composed.lcH z.table t cz r zw i =
      Composed.Lincheck.lcMsg (2 ^ z.table.S.kLog)
        (Composed.Lincheck.lcU z.table.S (FlockComplete.Replay.Zc.out z.table.S.m cs tr).z (ls.ca 0) (ls.cb 0)
          (FlockComplete.Replay.Zc.out z.table.S.m cs tr).rho)
        (Composed.Lincheck.lcV z.table.S (FlockComplete.Replay.Zc.out z.table.S.m cs tr).rho zw)
        ((FlockComplete.Replay.pushes ls.τ (z.table.S.kLog - 6)).toList.map FlockSoundness.Refine.fOf) i := by
  unfold Composed.lcH
  rw [show Composed.zcF z.table t cz r = (FlockComplete.Replay.Zc.out z.table.S.m cs tr).z from hz, hl.α, hl.β,
    rhoF_out_any hρ tr, hl.τ]

/-- A trace with a table's bits has its `z` bits. -/
theorem BitsOf.z_eq {tr : FlockComplete.Trace} {zw : FlockSoundness.Model.Witness z.table.S.m} (h : BitsOf z tr zw) :
    ∀ a : Fin (2 ^ z.table.S.m), FlockComplete.Replay.Zc.bitF tr.z a.val = ((zw a).val : 𝔽) := fun a => by
  rw [h.2.2]
  unfold Composed.cT
  exact dite_eq_left a.isLt

/-- **A table's honest lincheck message is the prover's** at the coins it reads, wherever the circuit fold returns
`full`. -/
theorem lcH_msg_any {zw : FlockSoundness.Model.Witness z.table.S.m} {tr : FlockComplete.Trace}
    (hρ : ∀ k < z.table.S.m - 6, (Composed.rhoF z.table t cz r)[k]! = cs.ρ k)
    (hz : Composed.zcF z.table t cz r = cs.z) (hl : LcReads z cz r ls) (hb : BitsOf z tr zw)
    {full : Array _root_.Flock.F128}
    (hfold : t.circuitFold.fold (ls.ca 0)
      (_root_.Flock.skipWeights (FlockComplete.Replay.Zc.out z.table.S.m cs tr).z)
      ((FlockComplete.Replay.Zc.out z.table.S.m cs tr).rho.extract 0 (t.circuitFold.kLog - 6)) = .ok full)
    {i : ℕ} (hi : i < t.c.kLog - 6) :
    Composed.lcH z.table t cz r zw i =
      (FlockLevel3.GF128.of (FlockComplete.Replay.Lc.msg t.circuitFold z.table.S.m tr
          (FlockComplete.Replay.Zc.out z.table.S.m cs tr) full ls i).1,
        FlockLevel3.GF128.of (FlockComplete.Replay.Lc.msg t.circuitFold z.table.S.m tr
          (FlockComplete.Replay.Zc.out z.table.S.m cs tr) full ls i).2) :=
  (lcH_any hρ hz hl zw tr i).trans (FlockComplete.Replay.Lc.msg_lcMsg z.table.S t.circuitFold
    (FlockSoundness.Refine.stmtOf_fold t z.wf.1 (FlockSoundness.Refine.regionsOf t)) tr
    (FlockComplete.Replay.Zc.out z.table.S.m cs tr) (FlockComplete.Replay.pushes_size _ _) zw hb.z_eq ls full
    (FlockLevel3.fold_size t _ _ _ full hfold) hfold hi).symm

namespace PiopRead
variable {zw : FlockSoundness.Model.Witness z.table.S.m} {tr : FlockComplete.Trace}
  {mk : ℕ → _root_.Flock.F128} {h : Array _root_.Flock.F128} {L : ℕ}
  {R : Fin 2 → Fin L → 𝔽} (H : PiopRead z cz r mk h tr cs zw R) (hl : LcReads z cz r ls)
include H hl
local notation "lay" => Composed.layOf z.table t

theorem lc {full : Array _root_.Flock.F128}
    (hfold : t.circuitFold.fold (ls.ca 0)
      (_root_.Flock.skipWeights (FlockComplete.Replay.Zc.out z.table.S.m cs tr).z)
      ((FlockComplete.Replay.Zc.out z.table.S.m cs tr).rho.extract 0 (t.circuitFold.kLog - 6)) = .ok full)
    {i k : ℕ} (hi : i < t.c.kLog - 6) (hk : k < 2) :
    mk ((lay).lc i k) =
      (if k = 0 then (FlockComplete.Replay.Lc.msg t.circuitFold z.table.S.m tr
          (FlockComplete.Replay.Zc.out z.table.S.m cs tr) full ls i).1
        else (FlockComplete.Replay.Lc.msg t.circuitFold z.table.S.m tr
          (FlockComplete.Replay.Zc.out z.table.S.m cs tr) full ls i).2) + h[(lay).lc i k]! := by
  refine H.of_clear (lc_lt_hab _ hi hk) ?_
  rw [Composed.honestAt_lc z.table t cz r zw R i k hi hk, lcH_msg_any H.rho H.zc hl H.bits hfold hi]
  split <;> rfl

theorem zp {i : ℕ} (hi : i < 64) :
    mk ((lay).zp i) =
      (FlockComplete.Replay.Lc.zrT t.circuitFold z.table.S.m tr (FlockComplete.Replay.Zc.out z.table.S.m cs tr) ls
        (z.table.S.kLog - 6))[i]! + h[(lay).zp i]! := by
  refine H.of_clear (zp_lt_hab _ hi) ?_
  have h6 := z.table.S.hk6
  have h64 : 2 ^ z.table.S.kLog / 2 ^ (z.table.S.kLog - 6) = 64 := by
    rw [Nat.pow_div (by omega) (by norm_num), show z.table.S.kLog - (z.table.S.kLog - 6) = 6 by omega]
  rw [Composed.honestAt_zp z.table t cz r zw R i hi]
  unfold Composed.zpH
  rw [rhoF_out_any H.rho tr, hl.τ]
  exact (FlockComplete.Replay.Lc.zrT_lcV z.table.S t.circuitFold rfl tr
    (FlockComplete.Replay.Zc.out z.table.S.m cs tr) (FlockComplete.Replay.pushes_size _ _) zw H.bits.z_eq ls
    (z.table.S.kLog - 6) (k := i) (by rw [h64]; exact hi)).symm

end PiopRead
end AnyTable

/-! ## At the deployed session -/

/-- **The sample's residual coins are the zerocheck's output `ρ`** at the opened coins. -/
theorem rhoF_out {x : Msg} (c : Fin (refK x) → FlockDeploy.Coin) (j : Fin (jOf x)) (r : Fin 2)
    (tr : FlockComplete.Trace) :
    Composed.rhoF (zkTab x j).table (stAt x j) (czExe PE x c j) r =
      (FlockComplete.Replay.Zc.out (zkTab x j).table.S.m (zcE c j r) tr).rho :=
  rhoF_out_any (rhoF_czExe c j r) tr

/-- **The sample's lincheck coins are `lcCoins`** at the opened coins. -/
theorem lcReadsE {x : Msg} (c : Fin (refK x) → FlockDeploy.Coin) (j : Fin (jOf x)) (r : Fin 2) :
    LcReads (zkTab x j) (czExe PE x c j) r (lcE c j r) :=
  lcReads_any (slotAt c) _ rfl rfl fun _ => rfl

/-- **The sample's round coins are the lincheck's** (`lcCoins`) at the opened coins. -/
theorem tsF_lc {x : Msg} (c : Fin (refK x) → FlockDeploy.Coin) (j : Fin (jOf x)) (r : Fin 2) :
    Composed.tsF (zkTab x j).table (stAt x j) (czExe PE x c j) r =
      FlockComplete.Replay.pushes (lcE c j r).τ ((zkTab x j).table.S.kLog - 6) :=
  (lcReadsE c j r).τ

/-- **The cut's honest lincheck message is `lcMsg` at the executable's coins**: the zerocheck's output `ζ` and `ρ`,
and `lcCoins`' `α`, `β` and round coins. -/
theorem lcH_exe {x : Msg} (c : Fin (refK x) → FlockDeploy.Coin) (w : Claims.Flock.Wit) (τ : UE.Tape)
    (j : Fin (jOf x)) (r : Fin 2) (tr : FlockComplete.Trace) (i : ℕ) :
    Composed.lcH (zkTab x j).table (stAt x j) (czExe PE x c j) r (zwE x w τ j) i =
      Composed.Lincheck.lcMsg (2 ^ (zkTab x j).table.S.kLog)
        (Composed.Lincheck.lcU (zkTab x j).table.S
          (FlockComplete.Replay.Zc.out (zkTab x j).table.S.m (zcE c j r) tr).z ((lcE c j r).ca 0) ((lcE c j r).cb 0)
          (FlockComplete.Replay.Zc.out (zkTab x j).table.S.m (zcE c j r) tr).rho)
        (Composed.Lincheck.lcV (zkTab x j).table.S
          (FlockComplete.Replay.Zc.out (zkTab x j).table.S.m (zcE c j r) tr).rho (zwE x w τ j))
        ((FlockComplete.Replay.pushes (lcE c j r).τ ((zkTab x j).table.S.kLog - 6)).toList.map
          FlockSoundness.Refine.fOf) i :=
  lcH_any (rhoF_czExe c j r) rfl (lcReadsE c j r) _ tr i

/-- The session's trace's `z` bits are `w`'s share with the tape's mask words (`trsE_bits`). -/
theorem bits_z {x : Msg} {w : Claims.Flock.Wit} (hw : RZk x w) (τ : UE.Tape) (j : Fin (jOf x)) :
    ∀ a : Fin (2 ^ (zkTab x j).table.S.m),
      FlockComplete.Replay.Zc.bitF ((trsE x w (UE.tapeZk τ))[j.val]!).z a.val = ((zwE x w τ j a).val : 𝔽) :=
  BitsOf.z_eq (trsE_bits hw τ j)

/-! ## `PiopSrc`'s lincheck fields at the deployed source -/

section Lincheck

variable {x : Msg} (c : Fin (refK x) → FlockDeploy.Coin) {w : Claims.Flock.Wit} (hw : RZk x w) (τ : UE.Tape)
  (j : Fin (jOf x)) (r : Fin 2)

include hw

/-- **The cut's honest lincheck message is the prover's** at the opened coins, wherever the circuit fold returns
`full`. -/
theorem lcH_msg {full : Array _root_.Flock.F128}
    (hfold : (stAt x j).circuitFold.fold ((lcE c j r).ca 0)
      (_root_.Flock.skipWeights
        (FlockComplete.Replay.Zc.out (zkTab x j).table.S.m (zcE c j r) ((trsE x w (UE.tapeZk τ))[j.val]!)).z)
      ((FlockComplete.Replay.Zc.out (zkTab x j).table.S.m (zcE c j r) ((trsE x w (UE.tapeZk τ))[j.val]!)).rho.extract 0
        ((stAt x j).circuitFold.kLog - 6)) = .ok full)
    {i : ℕ} (hi : i < (stAt x j).c.kLog - 6) :
    Composed.lcH (zkTab x j).table (stAt x j) (czExe PE x c j) r (zwE x w τ j) i =
      (FlockLevel3.GF128.of (FlockComplete.Replay.Lc.msg (stAt x j).circuitFold (zkTab x j).table.S.m
          ((trsE x w (UE.tapeZk τ))[j.val]!)
          (FlockComplete.Replay.Zc.out (zkTab x j).table.S.m (zcE c j r) ((trsE x w (UE.tapeZk τ))[j.val]!)) full
          (lcE c j r) i).1,
        FlockLevel3.GF128.of (FlockComplete.Replay.Lc.msg (stAt x j).circuitFold (zkTab x j).table.S.m
          ((trsE x w (UE.tapeZk τ))[j.val]!)
          (FlockComplete.Replay.Zc.out (zkTab x j).table.S.m (zcE c j r) ((trsE x w (UE.tapeZk τ))[j.val]!)) full
          (lcE c j r) i).2) :=
  lcH_msg_any (rhoF_czExe c j r) rfl (lcReadsE c j r) (trsE_bits hw τ j) hfold hi

theorem src_lc0 {full : Array _root_.Flock.F128}
    (hfold : (stAt x j).circuitFold.fold ((lcE c j r).ca 0)
      (_root_.Flock.skipWeights
        (FlockComplete.Replay.Zc.out (zkTab x j).table.S.m (zcE c j r) ((trsE x w (UE.tapeZk τ))[j.val]!)).z)
      ((FlockComplete.Replay.Zc.out (zkTab x j).table.S.m (zcE c j r) ((trsE x w (UE.tapeZk τ))[j.val]!)).rho.extract 0
        ((stAt x j).circuitFold.kLog - 6)) = .ok full)
    {i : ℕ} (hi : i < (stAt x j).c.kLog - 6) :
    ((srcE x c w τ j.val).rep r.val).masked ((layE x j).lc i 0) =
      (FlockComplete.Replay.Lc.msg (stAt x j).circuitFold (zkTab x j).table.S.m ((trsE x w (UE.tapeZk τ))[j.val]!)
        (FlockComplete.Replay.Zc.out (zkTab x j).table.S.m (zcE c j r) ((trsE x w (UE.tapeZk τ))[j.val]!)) full
        (lcE c j r) i).1 +
      (FlockComplete.padsOf (UE.tapeZk τ) j.val r.val (layE x j)).h[(layE x j).lc i 0]! :=
  (piopReadE c hw τ j r).lc (lcReadsE c j r) hfold hi Nat.zero_lt_two

theorem src_lc1 {full : Array _root_.Flock.F128}
    (hfold : (stAt x j).circuitFold.fold ((lcE c j r).ca 0)
      (_root_.Flock.skipWeights
        (FlockComplete.Replay.Zc.out (zkTab x j).table.S.m (zcE c j r) ((trsE x w (UE.tapeZk τ))[j.val]!)).z)
      ((FlockComplete.Replay.Zc.out (zkTab x j).table.S.m (zcE c j r) ((trsE x w (UE.tapeZk τ))[j.val]!)).rho.extract 0
        ((stAt x j).circuitFold.kLog - 6)) = .ok full)
    {i : ℕ} (hi : i < (stAt x j).c.kLog - 6) :
    ((srcE x c w τ j.val).rep r.val).masked ((layE x j).lc i 1) =
      (FlockComplete.Replay.Lc.msg (stAt x j).circuitFold (zkTab x j).table.S.m ((trsE x w (UE.tapeZk τ))[j.val]!)
        (FlockComplete.Replay.Zc.out (zkTab x j).table.S.m (zcE c j r) ((trsE x w (UE.tapeZk τ))[j.val]!)) full
        (lcE c j r) i).2 +
      (FlockComplete.padsOf (UE.tapeZk τ) j.val r.val (layE x j)).h[(layE x j).lc i 1]! :=
  (piopReadE c hw τ j r).lc (lcReadsE c j r) hfold hi Nat.one_lt_two

theorem src_zp {i : ℕ} (hi : i < 64) :
    ((srcE x c w τ j.val).rep r.val).masked ((layE x j).zp i) =
      (FlockComplete.Replay.Lc.zrT (stAt x j).circuitFold (zkTab x j).table.S.m ((trsE x w (UE.tapeZk τ))[j.val]!)
        (FlockComplete.Replay.Zc.out (zkTab x j).table.S.m (zcE c j r) ((trsE x w (UE.tapeZk τ))[j.val]!))
        (lcE c j r) ((zkTab x j).table.S.kLog - 6))[i]! +
      (FlockComplete.padsOf (UE.tapeZk τ) j.val r.val (layE x j)).h[(layE x j).zp i]! :=
  (piopReadE c hw τ j r).zp (lcReadsE c j r) hi

end Lincheck

end Masked

end Claims.ZKMal
