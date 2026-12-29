module

public import Proofs.Flock.Claims.Complete.Replay.ZerocheckAlgebra
public import Proofs.Flock.Claims.Complete.ZkTables.RunsGo
public import Proofs.Flock.Claims.ZK.Round3Vals
public import Proofs.Flock.Claims.ZK.SimPiopOf
public import Proofs.Flock.Claims.ZK.SimZerocheck
public import Proofs.Flock.Claims.ZK.Split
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
import Proofs.Flock.Claims.Complete.ZkTables.Trace
import Proofs.Flock.Claims.Scope.InScope
import Proofs.Flock.Claims.Scope.StmtOf

/-!
# The deployed source's zerocheck values at the opened coins

`PiopSrcE`'s zerocheck fields: at the deployed source (`srcE`), table `j`'s rep `r` masks at the zerocheck's layout
indices the plain prover's messages at `zcCoins` from the rep's first round, plus the session's pads.

* `Replay.Zc.bitF_eq`, `rounds_honest`, `finalA_honest`, `finalB_honest`, `finalC_honest`: the soundness analysis's
  honest zerocheck on the trace's bits sends the executable's residual rounds and finals (`msg_eq`, `of_tab`, `c_eval`).
* `Masked.rF_any`, `rhoF_any`, `trace_bits_any`, `zcH_any`, `PiopRead`: the same facts at any `--zk` table, coin reader,
  first round and trace; the deployed session's are their instances (`piopReadE`).
* `Masked.srcE_masked_pad`: the source's masked value at a sent index `k < h_ab` is the clear value the cut's view masks
  (`Composed.honestAt`) plus the session's pad `k` (`padsOf`), the tape's cell read back (`cellAt`, `fAt`).
* `Masked.trsE_bits`: the model's tables (`aT`, `bT`, `cT`) are the session's trace's bits (`trace_bits`, `zOf_ofLayout`),
  so the sample's honest zerocheck is `Zerocheck.honest` on them at the opened coins (`zcH_exe`: `rF_czExe`, the outer coins
  of the round after the rep's first, and `rhoF_czExe`).
* `Masked.src_r1ab`, `src_r1c`, `src_ml0`, `src_ml1`, `src_fa`, `src_fb`, `src_fc`: `PiopSrc`'s zerocheck fields at the
  deployed source.
-/

@[expose] public section

namespace FlockComplete.Replay.Zc

open Flock FlockLevel3 FlockSoundness.Discharge.Composed.Zerocheck

local notation "𝔽" => FlockLevel3.GF128

/-- A bit table of `2^M` entries as field values is any table agreeing with it below `2^M` and `0` past it. -/
theorem bitF_eq {bits : Array Bool} {M : ℕ} (hs : bits.size = 2 ^ M) {f : ℕ → 𝔽}
    (hlt : ∀ i, i < 2 ^ M → bitF bits i = f i) (hge : ∀ i, ¬ i < 2 ^ M → f i = 0) : bitF bits = f := by
  funext i
  by_cases hi : i < 2 ^ M
  · exact hlt i hi
  · rw [hge i hi]
    unfold bitF
    rw [getElem!_neg bits i (by rw [hs]; exact hi)]
    rfl

/-- **The honest residual round `j` is the prover's** on the trace's `A·z`, `B·z` bits (`msg_eq`). -/
theorem rounds_honest (tr : Trace) (n : ℕ) (r : Array F128) (hr : r.size = n) (z : F128) (ρ : ℕ → F128)
    (rho : Array F128) (hρ : ∀ k < n, rho[k]! = ρ k) (c : ℕ → 𝔽) {j : ℕ} (hj : j < n) :
    (honest n (bitF tr.az) (bitF tr.bz) c r rho z).rounds[j]! = msg tr n r z ρ j := by
  simp only [honest]
  rw [get_map_range _ hj]
  exact (msg_eq tr n r hr z ρ rho hρ j hj).symm

/-- **The honest `final_a` is the prover's**: its `A·z` table folded through every residual round (`of_tab`). -/
theorem finalA_honest (tr : Trace) (n : ℕ) (z : F128) (ρ : ℕ → F128) (rho : Array F128)
    (hρ : ∀ k < n, rho[k]! = ρ k) (b c : ℕ → 𝔽) (r : Array F128) :
    (honest n (bitF tr.az) b c r rho z).finalA = (tab n z ρ tr.az n)[0]! := by
  apply eq_of_of
  rw [of_tab n z ρ tr.az rho hρ n le_rfl 0 (by simp)]
  rfl

/-- **The honest `final_b` is the prover's**: its `B·z` table folded through every residual round (`of_tab`). -/
theorem finalB_honest (tr : Trace) (n : ℕ) (z : F128) (ρ : ℕ → F128) (rho : Array F128)
    (hρ : ∀ k < n, rho[k]! = ρ k) (a c : ℕ → 𝔽) (r : Array F128) :
    (honest n a (bitF tr.bz) c r rho z).finalB = (tab n z ρ tr.bz n)[0]! := by
  apply eq_of_of
  rw [of_tab n z ρ tr.bz rho hρ n le_rfl 0 (by simp)]
  rfl

/-- **The honest `final_c` is the prover's**: `round1_c` evaluated at `z` (`r1c_eq`, `c_eval`). -/
theorem finalC_honest (tr : Trace) (n : ℕ) (r : Array F128) (hrs : r.size = n) (a b : ℕ → 𝔽) (rho : Array F128)
    (z : F128) :
    (honest n a b (bitF tr.z) r rho z).finalC =
      _root_.Flock.dot (_root_.Flock.lagrange _root_.Flock.nodesL _root_.Flock.den6Inv z) (r1c tr n r) := by
  rw [r1c_eq tr n r hrs a b rho z]
  exact (c_eval n a b (bitF tr.z) r rho z).symm

end FlockComplete.Replay.Zc

namespace Claims.ZKMal

open Claims FlockSoundness.ZK
open FlockSoundness.Discharge
open CoinLayer

namespace Masked

local notation "𝔽" => FlockLevel3.GF128

/-- Table `j`'s pad layout at the executable's schedule. -/
noncomputable abbrev layE (x : Msg) (j : Fin (jOf x)) : _root_.Flock.Zk.PadLayout :=
  _root_.Flock.Zk.PadLayout.new (stAt x j).m (stAt x j).c.kLog (zkTab x j).sch.k0

/-- Table `j`'s witness as the cut's view reads it: `w`'s share with the tape's mask words (`Composed.zWith`). -/
noncomputable abbrev zwE (x : Msg) (w : Claims.Flock.Wit) (τ : UE.Tape) (j : Fin (jOf x)) :
    FlockSoundness.Model.Witness (tabC PE x j).S.m :=
  Composed.zWith (stAt x j) (wtOf PE x w j) ((UE.tape x τ).1 j).1

/-- Table `j`'s rep `r` zerocheck coins at the opened coins, from the rep's first round. -/
abbrev zcE {x : Msg} (c : Fin (refK x) → FlockDeploy.Coin) (j : Fin (jOf x)) (r : Fin 2) :
    FlockComplete.Replay.Zc.Challenges :=
  FlockComplete.zcCoins (fun k i => slotAt c k i) (repBase x (2 * j.val + r.val))

/-- The session's setup of table `j` is its statement's. -/
theorem tabsOf_live (x : Msg) (j : Fin (jOf x)) :
    (FlockDeploy.tabsOf (stsOf x))[j.val]! = _root_.Flock.Setup.ofCircuit (stAt x j) := by
  rw [getElem!_pos _ _ (by simpa [FlockDeploy.tabsOf] using lt_of_jOf j)]
  simp [FlockDeploy.tabsOf, stAt]

/-- Every zerocheck index is below `h_ab`. -/
theorem lt_hab (L : _root_.Flock.Zk.PadLayout) {k : ℕ} (hk : k ≤ L.fc) : k < L.hab := by
  simp only [_root_.Flock.Zk.PadLayout.hab, _root_.Flock.Zk.PadLayout.zp, _root_.Flock.Zk.PadLayout.lc]
  omega

/-! ## At any table and coin reader -/

section AnyTable

variable {t : _root_.Flock.Stmt} (z : ZkHidden.ZkTab t) (cz : Composed.CoinsZK (Composed.RestOf z.table t)) (r : Fin 2)

/-- **A table's zerocheck vector is `coin`'s** where its outer coins are those of the round after the rep's first, `b`. -/
theorem rF_any (coin : ℕ → ℕ → _root_.Flock.F128) (b : ℕ)
    (h : ∀ i, cz.rest.rOuter r i = coin (b + 1) i.val) :
    Composed.rF z.table t cz r = (FlockComplete.zcCoins coin b).r z.table.S.m := by
  show _root_.Flock.pinned ++ Array.ofFn (cz.rest.rOuter r) =
    _root_.Flock.pinned ++ (Array.range (z.table.S.m - 13)).map fun i => coin (b + 1) i
  refine congrArg (_root_.Flock.pinned ++ ·) ?_
  ext i h1 h2
  · simp only [Array.size_ofFn, Array.size_map, Array.size_range]
    rfl
  · simp only [Array.getElem_ofFn, Array.getElem_map, Array.getElem_range]
    exact h _

/-- **A table's residual coins are `coin`'s** where they are coin `0` of the rounds `b + 3 …`. -/
theorem rhoF_any (coin : ℕ → ℕ → _root_.Flock.F128) (b : ℕ)
    (h : ∀ i, cz.rest.rho r i = coin (b + (3 + i.val)) 0) :
    ∀ k < z.table.S.m - 6, (Composed.rhoF z.table t cz r)[k]! = (FlockComplete.zcCoins coin b).ρ k := fun k hk => by
  unfold Composed.rhoF
  rw [getElem!_pos _ k (by rw [Array.size_ofFn]; exact hk), Array.getElem_ofFn, h]
  exact congrArg (fun q => coin q 0) (Nat.add_assoc b 3 k).symm

/-- **A trace holds the model's tables' bits**: `A·z`, `B·z` and `z` on the table `zw`. -/
def BitsOf (tr : FlockComplete.Trace) (zw : FlockSoundness.Model.Witness z.table.S.m) : Prop :=
  FlockComplete.Replay.Zc.bitF tr.az = Composed.aT z.table zw ∧
    FlockComplete.Replay.Zc.bitF tr.bz = Composed.bT z.table zw ∧
    FlockComplete.Replay.Zc.bitF tr.z = Composed.cT z.table zw

/-- **The trace of a witness holds the model's tables' bits** on the table `zw` the witness reads as. -/
theorem trace_bits_any (hmat : ∀ a b : Fin (2 ^ t.c.kLog), FlockLevel3.placedA t a b =
      FlockSoundness.Refine.matA t a.val b.val ∧ FlockLevel3.placedB t a b = FlockSoundness.Refine.matB t a.val b.val)
    (w : Claims.Flock.Wit) {zw : FlockSoundness.Model.Witness z.table.S.m}
    (hzw : _root_.Flock.Readable.zOf 1 w 0 t.m = zw) : BitsOf z (FlockComplete.traceOf t w.hid.toArray 0) zw := by
  subst hzw
  obtain ⟨bz, ba, bb⟩ := FlockComplete.ZkTables.trace_bits t z.wf.1 hmat w
  have hm : z.table.S.m = t.m := rfl
  have hsz : (FlockComplete.traceOf t w.hid.toArray 0).z.size = 2 ^ z.table.S.m ∧
      (FlockComplete.traceOf t w.hid.toArray 0).az.size = 2 ^ z.table.S.m ∧
      (FlockComplete.traceOf t w.hid.toArray 0).bz.size = 2 ^ z.table.S.m := by
    rw [hm]
    simp [FlockComplete.traceOf, FlockComplete.mulBlocks]
  refine ⟨FlockComplete.Replay.Zc.bitF_eq hsz.2.1 (fun i hi => ?_) (fun i hi => ?_),
    FlockComplete.Replay.Zc.bitF_eq hsz.2.2 (fun i hi => ?_) (fun i hi => ?_),
    FlockComplete.Replay.Zc.bitF_eq hsz.1 (fun i hi => ?_) (fun i hi => ?_)⟩
  · unfold Composed.aT
    rw [dite_eq_left hi]
    exact ba ⟨i, hi⟩
  · unfold Composed.aT
    exact dite_eq_right hi
  · unfold Composed.bT
    rw [dite_eq_left hi]
    exact bb ⟨i, hi⟩
  · unfold Composed.bT
    exact dite_eq_right hi
  · unfold Composed.cT
    rw [dite_eq_left hi]
    exact bz ⟨i, hi⟩
  · unfold Composed.cT
    exact dite_eq_right hi

variable {z cz r} {zw : FlockSoundness.Model.Witness z.table.S.m} {tr : FlockComplete.Trace}

/-- **A table's honest zerocheck is the executable's** on a trace with its tables' bits. -/
theorem zcH_any (hb : BitsOf z tr zw) :
    Composed.zcH z.table t cz r zw = Composed.Zerocheck.honest (z.table.S.m - 6)
      (FlockComplete.Replay.Zc.bitF tr.az) (FlockComplete.Replay.Zc.bitF tr.bz) (FlockComplete.Replay.Zc.bitF tr.z)
      (Composed.rF z.table t cz r) (Composed.rhoF z.table t cz r) (Composed.zcF z.table t cz r) := by
  unfold Composed.zcH
  rw [← hb.1, ← hb.2.1, ← hb.2.2]

/-- **What a rep's masked PIOP values are read from**: below `h_ab` the masked values `mk` are the clear values
(`Composed.honestAt`) plus the pads `h`, the clear values' table has the trace's bits, and the residual coins and the
zerocheck's point are `cs`'s. -/
structure PiopRead (z : ZkHidden.ZkTab t) (cz : Composed.CoinsZK (Composed.RestOf z.table t)) (r : Fin 2)
    (mk : ℕ → _root_.Flock.F128) (h : Array _root_.Flock.F128) (tr : FlockComplete.Trace)
    (cs : FlockComplete.Replay.Zc.Challenges) (zw : FlockSoundness.Model.Witness z.table.S.m) {L : ℕ}
    (R : Fin 2 → Fin L → 𝔽) : Prop where
  pad : ∀ {k}, k < (Composed.layOf z.table t).hab →
    mk k = FlockLevel3.GF128.val (Composed.honestAt z.table t cz r zw R k) + h[k]!
  bits : BitsOf z tr zw
  rho : ∀ k < z.table.S.m - 6, (Composed.rhoF z.table t cz r)[k]! = cs.ρ k
  zc : Composed.zcF z.table t cz r = cs.z

/-- **A rep's pad below `h_ab`** is the tape's. -/
theorem padsOf_lt_hab (ω : FlockComplete.TapeZk) (i r : ℕ) (L : _root_.Flock.Zk.PadLayout) {k : ℕ} (hk : k < L.hab) :
    (FlockComplete.padsOf ω i r L).h[k]! = ω.h i r k := by
  have hlen : L.len = L.tw + 1 := rfl
  have htw : L.tw = L.hab + 3 := rfl
  exact FlockComplete.padsOf_get ω i r L k (by omega) (by omega) (by omega)

namespace PiopRead

variable {mk : ℕ → _root_.Flock.F128} {h : Array _root_.Flock.F128} {cs : FlockComplete.Replay.Zc.Challenges} {L : ℕ}
  {R : Fin 2 → Fin L → 𝔽}

local notation "lay" => Composed.layOf z.table t

/-- A masked value whose clear value is `a`. -/
theorem of_clear (H : PiopRead z cz r mk h tr cs zw R) {k : ℕ} (hk : k < (lay).hab) {a : _root_.Flock.F128}
    (e : Composed.honestAt z.table t cz r zw R k = FlockLevel3.GF128.of a) : mk k = a + h[k]! :=
  (H.pad hk).trans (congrArg (· + _) (congrArg FlockLevel3.GF128.val e))

section Zerocheck

variable (H : PiopRead z cz r mk h tr cs zw R) (hr : Composed.rF z.table t cz r = cs.r z.table.S.m)
include H hr

theorem r1ab {i : ℕ} (hi : i < 64) : mk ((lay).r1ab i) =
    (FlockComplete.Replay.Zc.r1ab tr (z.table.S.m - 6) (cs.r z.table.S.m))[i]! + h[(lay).r1ab i]! := by
  refine H.of_clear (lt_hab _ ?_) ?_
  · simp only [Composed.layOf, _root_.Flock.Zk.PadLayout.new, _root_.Flock.Zk.PadLayout.r1ab,
      _root_.Flock.Zk.PadLayout.fc, _root_.Flock.Zk.PadLayout.fa]
    omega
  · rw [Composed.honestAt_r1ab z.table t cz r zw R i hi, zcH_any H.bits, hr,
      ← FlockComplete.Replay.Zc.r1ab_eq tr _ _ (FlockComplete.Replay.Zc.r_size z.table.S.m z.table.hm cs)]

theorem r1c {i : ℕ} (hi : i < 64) : mk ((lay).r1c i) =
    (FlockComplete.Replay.Zc.r1c tr (z.table.S.m - 6) (cs.r z.table.S.m))[i]! + h[(lay).r1c i]! := by
  refine H.of_clear (lt_hab _ ?_) ?_
  · simp only [Composed.layOf, _root_.Flock.Zk.PadLayout.new, _root_.Flock.Zk.PadLayout.r1c,
      _root_.Flock.Zk.PadLayout.fc, _root_.Flock.Zk.PadLayout.fa]
    omega
  · rw [Composed.honestAt_r1c z.table t cz r zw R i hi, zcH_any H.bits, hr,
      ← FlockComplete.Replay.Zc.r1c_eq tr _ _ (FlockComplete.Replay.Zc.r_size z.table.S.m z.table.hm cs)]

theorem ml {i k : ℕ} (hi : i < t.m - 6) (hk : k < 2) : mk ((lay).ml i k) =
    (if k = 0 then
        (FlockComplete.Replay.Zc.msg tr (z.table.S.m - 6) (cs.r z.table.S.m) cs.z cs.ρ i).1
      else (FlockComplete.Replay.Zc.msg tr (z.table.S.m - 6) (cs.r z.table.S.m) cs.z cs.ρ i).2) +
      h[(lay).ml i k]! := by
  refine H.of_clear (lt_hab _ ?_) ?_
  · simp only [Composed.layOf, _root_.Flock.Zk.PadLayout.new, _root_.Flock.Zk.PadLayout.ml,
      _root_.Flock.Zk.PadLayout.fc, _root_.Flock.Zk.PadLayout.fa]
    omega
  · rw [Composed.honestAt_ml z.table t cz r zw R i k hi hk, zcH_any H.bits, hr, H.zc,
      FlockComplete.Replay.Zc.rounds_honest tr (z.table.S.m - 6) _
        (FlockComplete.Replay.Zc.r_size z.table.S.m z.table.hm cs) _ cs.ρ _ H.rho _ hi]
    split <;> rfl

omit hr in
theorem fa : mk (lay).fa =
    (FlockComplete.Replay.Zc.tab (z.table.S.m - 6) cs.z cs.ρ tr.az (z.table.S.m - 6))[0]! + h[(lay).fa]! := by
  refine H.of_clear (lt_hab _ ?_) ?_
  · simp only [_root_.Flock.Zk.PadLayout.fc]
    omega
  · rw [Composed.honestAt_fa, zcH_any H.bits, H.zc,
      FlockComplete.Replay.Zc.finalA_honest tr (z.table.S.m - 6) _ cs.ρ _ H.rho]

omit hr in
theorem fb : mk (lay).fb =
    (FlockComplete.Replay.Zc.tab (z.table.S.m - 6) cs.z cs.ρ tr.bz (z.table.S.m - 6))[0]! + h[(lay).fb]! := by
  refine H.of_clear (lt_hab _ ?_) ?_
  · simp only [_root_.Flock.Zk.PadLayout.fb, _root_.Flock.Zk.PadLayout.fc]
    omega
  · rw [Composed.honestAt_fb, zcH_any H.bits, H.zc,
      FlockComplete.Replay.Zc.finalB_honest tr (z.table.S.m - 6) _ cs.ρ _ H.rho]

theorem fc : mk (lay).fc =
    _root_.Flock.dot (_root_.Flock.lagrange _root_.Flock.nodesL _root_.Flock.den6Inv cs.z)
      (FlockComplete.Replay.Zc.r1c tr (z.table.S.m - 6) (cs.r z.table.S.m)) + h[(lay).fc]! := by
  refine H.of_clear (lt_hab _ le_rfl) ?_
  rw [Composed.honestAt_fc, zcH_any H.bits, hr, H.zc, FlockComplete.Replay.Zc.finalC_honest tr (z.table.S.m - 6) _
    (FlockComplete.Replay.Zc.r_size z.table.S.m z.table.hm cs)]

end Zerocheck
end PiopRead
end AnyTable

/-! ## At the deployed session -/

/-- **The deployed source's masked value at a sent index** `k < n_E` is the clear value the cut's view masks
(`Composed.honestAt`) plus the tape's pad `k` of table `j`'s rep `r`. -/
theorem srcE_masked (x : Msg) (c : Fin (refK x) → FlockDeploy.Coin) (w : Claims.Flock.Wit) (τ : UE.Tape)
    (j : Fin (jOf x)) (r : Fin 2) {k : ℕ} (hk : k < (tabC PE x j).z.nE) :
    ((srcE x c w τ j.val).rep r.val).masked k =
      FlockLevel3.GF128.val (Composed.honestAt (zkTab x j).table (stAt x j) (czExe PE x c j) r (zwE x w τ j)
        (((UE.tape x τ).1 j).2.1.2.1 r) k) + (UE.tapeZk τ).h j.val r.val k := by
  obtain ⟨t, rfl⟩ : ∃ t' : Fin Claims.Flock.zkTableCap → ExeCell, t' = τ := ⟨τ, rfl⟩
  have hc : j.val < Claims.Flock.zkTableCap := lt_of_lt_of_le j.isLt (jOf_le_cap x)
  have hz := fits_zkTab PE (zkTab x j)
  have hE64 : (tabC PE x j).z.nE ≤ 2 ^ 64 := hz.nE
  have tH : ∀ q : Fin (2 ^ 64 + 4), FlockLevel3.GF128.of ((UE.tapeZk t).h j.val r.val q.val) =
      (t ⟨j.val, hc⟩).1.2.2.1 r q := fun q => by
    show FlockLevel3.GF128.of (fAt 0 (fun r => fAt 0 ((cellAt t j.val).1.2.2.1 r) q.val) r.val) = _
    rw [cellAt_lt t hc, fAt_lt _ _ r.isLt]
    exact fAt_lt _ _ q.isLt
  unfold srcE tabSrcCut
  rw [dite_eq_left j.isLt]
  show (if hr : r.val < 2 then repSrcCut PE x (czExe PE x c) (cutE x c w t) j ⟨r.val, hr⟩ else default).masked k = _
  rw [dite_eq_left r.isLt]
  show (if h : k < ((tabC PE x j).T (czExe PE x c j)).tab.nE then
      FlockLevel3.GF128.val ((cutE x c w t j).masked r ⟨k, h⟩) else 0) = _
  rw [dite_eq_left (show k < ((tabC PE x j).T (czExe PE x c j)).tab.nE from hk)]
  show FlockLevel3.GF128.val (Composed.honestAt (zkTab x j).table (stAt x j) (czExe PE x c j) r (zwE x w t j)
      (((UE.tape x t).1 j).2.1.2.1 r) k + (t ⟨j.val, hc⟩).1.2.2.1 r (hEmb hz (.inl ⟨k, hk⟩))) = _
  rw [FlockLevel3.val_add]
  congr 1
  exact (congrArg FlockLevel3.GF128.val (tH ⟨k, by omega⟩)).symm

/-- **The deployed source's masked value below `h_ab`** is the clear value plus the session's pad (`padsOf`). -/
theorem srcE_masked_pad (x : Msg) (c : Fin (refK x) → FlockDeploy.Coin) (w : Claims.Flock.Wit) (τ : UE.Tape)
    (j : Fin (jOf x)) (r : Fin 2) {k : ℕ} (hk : k < (layE x j).hab) :
    ((srcE x c w τ j.val).rep r.val).masked k =
      FlockLevel3.GF128.val (Composed.honestAt (zkTab x j).table (stAt x j) (czExe PE x c j) r (zwE x w τ j)
        (((UE.tape x τ).1 j).2.1.2.1 r) k) + (FlockComplete.padsOf (UE.tapeZk τ) j.val r.val (layE x j)).h[k]! := by
  have hE : (tabC PE x j).z.nE = (layE x j).hab := by
    show (layE x j).len - 4 = (layE x j).hab
    simp only [_root_.Flock.Zk.PadLayout.len, _root_.Flock.Zk.PadLayout.tw]
    omega
  rw [srcE_masked x c w τ j r (k := k) (by omega), padsOf_lt_hab _ _ _ _ hk]

/-- **The sample's zerocheck vector is the opened coins'**: the pinned coordinates, then the outer coins of the round
after the rep's first (`outerAt_eq`). -/
theorem rF_czExe {x : Msg} (c : Fin (refK x) → FlockDeploy.Coin) {s spec}
    (hsx : FlockDeploy.setupOf true x = some (s, spec, stsOf x)) (j : Fin (jOf x)) (r : Fin 2) :
    Composed.rF (zkTab x j).table (stAt x j) (czExe PE x c j) r = (zcE c j r).r (zkTab x j).table.S.m :=
  rF_any (zkTab x j) (czExe PE x c j) r (slotAt c) _ fun i => outerAt_eq c hsx j.val r.val i.val

/-- **The sample's residual coins are the opened coins'**, coin `0` of the rep's rounds `3 …`. -/
theorem rhoF_czExe {x : Msg} (c : Fin (refK x) → FlockDeploy.Coin) (j : Fin (jOf x)) (r : Fin 2) :
    ∀ k < (zkTab x j).table.S.m - 6,
      (Composed.rhoF (zkTab x j).table (stAt x j) (czExe PE x c j) r)[k]! = (zcE c j r).ρ k :=
  rhoF_any (zkTab x j) (czExe PE x c j) r (slotAt c) _ fun _ => rfl

/-- **The model's tables are the session's trace's bits**: at a witness in the deployed relation, table `j`'s `A·z`,
`B·z` and `z` tables on `w`'s share with the tape's mask words (`zwE`) are the bits of its trace (`trace_bits`, the share
as `zOf_ofLayout` reads it), each `0` past `2^m`. -/
theorem trsE_bits {x : Msg} {w : Claims.Flock.Wit} (hw : RZk x w) (τ : UE.Tape) (j : Fin (jOf x)) :
    FlockComplete.Replay.Zc.bitF ((trsE x w (UE.tapeZk τ))[j.val]!).az = Composed.aT (zkTab x j).table (zwE x w τ j) ∧
      FlockComplete.Replay.Zc.bitF ((trsE x w (UE.tapeZk τ))[j.val]!).bz =
        Composed.bT (zkTab x j).table (zwE x w τ j) ∧
      FlockComplete.Replay.Zc.bitF ((trsE x w (UE.tapeZk τ))[j.val]!).z =
        Composed.cT (zkTab x j).table (zwE x w τ j) := by
  obtain ⟨t, rfl⟩ : ∃ t' : Fin Claims.Flock.zkTableCap → ExeCell, t' = τ := ⟨τ, rfl⟩
  have hj := lt_of_jOf j
  obtain ⟨s, spec, hset⟩ := setupOf_of_pos (lt_of_le_of_lt (Nat.zero_le _) hj)
  obtain ⟨p, hp, -, ht, hpi, hpe, -, -, -⟩ := _root_.Flock.Readable.parsed_zk (live_of_lt j).1 hw hset
  have hs : p.toRead.tablesOf = some (stsOf x) := by
    rw [← hpe]
    exact _root_.Flock.Readable.tablesOf_of_parses hp
  obtain ⟨-, -, hmat⟩ := _root_.Flock.Readable.tableAt_model hs ht hpi hj
  have htr : (trsE x w (UE.tapeZk t))[j.val]! = FlockComplete.traceOf (stAt x j)
      (_root_.Flock.Readable.tableWit (stsOf x).size (FlockComplete.ZkTables.maskWOf x w (UE.tapeZk t).mask)
        j.val).hid.toArray 0 :=
    FlockComplete.ZkTables.traces_getElem _ _ hj
  have hzw : _root_.Flock.Readable.zOf 1 (_root_.Flock.Readable.tableWit (stsOf x).size
      (FlockComplete.ZkTables.maskWOf x w (UE.tapeZk t).mask) j.val) 0 (stAt x j).m = zwE x w t j :=
    (_root_.Flock.Readable.zOf_tableWit hj _ _).trans (zOf_ofLayout (TapeLayout.exe PE) exeTape x t w j)
  rw [htr]
  exact trace_bits_any (zkTab x j) hmat _ hzw

/-- **The sample's honest zerocheck is the executable's**: `Zerocheck.honest` on the session's trace's bits, at the opened
coins' zerocheck vector (`trsE_bits`, `rF_czExe`). -/
theorem zcH_exe {x : Msg} (c : Fin (refK x) → FlockDeploy.Coin) {w : Claims.Flock.Wit} (hw : RZk x w) (τ : UE.Tape)
    {s spec} (hsx : FlockDeploy.setupOf true x = some (s, spec, stsOf x)) (j : Fin (jOf x)) (r : Fin 2) :
    Composed.zcH (zkTab x j).table (stAt x j) (czExe PE x c j) r (zwE x w τ j) =
      Composed.Zerocheck.honest ((zkTab x j).table.S.m - 6)
        (FlockComplete.Replay.Zc.bitF ((trsE x w (UE.tapeZk τ))[j.val]!).az)
        (FlockComplete.Replay.Zc.bitF ((trsE x w (UE.tapeZk τ))[j.val]!).bz)
        (FlockComplete.Replay.Zc.bitF ((trsE x w (UE.tapeZk τ))[j.val]!).z)
        ((zcE c j r).r (zkTab x j).table.S.m) (Composed.rhoF (zkTab x j).table (stAt x j) (czExe PE x c j) r)
        (Composed.zcF (zkTab x j).table (stAt x j) (czExe PE x c j) r) := by
  rw [← rF_czExe c hsx j r]
  exact zcH_any (trsE_bits hw τ j)

/-- **What the deployed rep's masked PIOP values are read from.** -/
theorem piopReadE {x : Msg} (c : Fin (refK x) → FlockDeploy.Coin) {w : Claims.Flock.Wit} (hw : RZk x w) (τ : UE.Tape)
    (j : Fin (jOf x)) (r : Fin 2) :
    PiopRead (zkTab x j) (czExe PE x c j) r ((srcE x c w τ j.val).rep r.val).masked
      (FlockComplete.padsOf (UE.tapeZk τ) j.val r.val (layE x j)).h (trsE x w (UE.tapeZk τ))[j.val]! (zcE c j r)
      (zwE x w τ j) (((UE.tape x τ).1 j).2.1.2.1 r) :=
  ⟨fun hk => srcE_masked_pad x c w τ j r hk, trsE_bits hw τ j, rhoF_czExe c j r, rfl⟩

/-! ## `PiopSrc`'s zerocheck fields at the deployed source -/

section Fields

variable {x : Msg} (c : Fin (refK x) → FlockDeploy.Coin) {w : Claims.Flock.Wit} (hw : RZk x w) (τ : UE.Tape) {s spec}
  (hsx : FlockDeploy.setupOf true x = some (s, spec, stsOf x)) (j : Fin (jOf x)) (r : Fin 2)

include hw hsx

theorem src_r1ab {i : ℕ} (hi : i < 64) :
    ((srcE x c w τ j.val).rep r.val).masked ((layE x j).r1ab i) =
      (FlockComplete.Replay.Zc.r1ab ((trsE x w (UE.tapeZk τ))[j.val]!) ((zkTab x j).table.S.m - 6)
        ((zcE c j r).r (zkTab x j).table.S.m))[i]! +
      (FlockComplete.padsOf (UE.tapeZk τ) j.val r.val (layE x j)).h[(layE x j).r1ab i]! :=
  (piopReadE c hw τ j r).r1ab (rF_czExe c hsx j r) hi

theorem src_r1c {i : ℕ} (hi : i < 64) :
    ((srcE x c w τ j.val).rep r.val).masked ((layE x j).r1c i) =
      (FlockComplete.Replay.Zc.r1c ((trsE x w (UE.tapeZk τ))[j.val]!) ((zkTab x j).table.S.m - 6)
        ((zcE c j r).r (zkTab x j).table.S.m))[i]! +
      (FlockComplete.padsOf (UE.tapeZk τ) j.val r.val (layE x j)).h[(layE x j).r1c i]! :=
  (piopReadE c hw τ j r).r1c (rF_czExe c hsx j r) hi

theorem src_ml0 {i : ℕ} (hi : i < (stAt x j).m - 6) :
    ((srcE x c w τ j.val).rep r.val).masked ((layE x j).ml i 0) =
      (FlockComplete.Replay.Zc.msg ((trsE x w (UE.tapeZk τ))[j.val]!) ((zkTab x j).table.S.m - 6)
        ((zcE c j r).r (zkTab x j).table.S.m) (zcE c j r).z (zcE c j r).ρ i).1 +
      (FlockComplete.padsOf (UE.tapeZk τ) j.val r.val (layE x j)).h[(layE x j).ml i 0]! :=
  (piopReadE c hw τ j r).ml (rF_czExe c hsx j r) hi Nat.zero_lt_two

theorem src_ml1 {i : ℕ} (hi : i < (stAt x j).m - 6) :
    ((srcE x c w τ j.val).rep r.val).masked ((layE x j).ml i 1) =
      (FlockComplete.Replay.Zc.msg ((trsE x w (UE.tapeZk τ))[j.val]!) ((zkTab x j).table.S.m - 6)
        ((zcE c j r).r (zkTab x j).table.S.m) (zcE c j r).z (zcE c j r).ρ i).2 +
      (FlockComplete.padsOf (UE.tapeZk τ) j.val r.val (layE x j)).h[(layE x j).ml i 1]! :=
  (piopReadE c hw τ j r).ml (rF_czExe c hsx j r) hi Nat.one_lt_two

set_option linter.unusedSectionVars false in
theorem src_fa :
    ((srcE x c w τ j.val).rep r.val).masked (layE x j).fa =
      (FlockComplete.Replay.Zc.tab ((zkTab x j).table.S.m - 6) (zcE c j r).z (zcE c j r).ρ
        ((trsE x w (UE.tapeZk τ))[j.val]!).az ((zkTab x j).table.S.m - 6))[0]! +
      (FlockComplete.padsOf (UE.tapeZk τ) j.val r.val (layE x j)).h[(layE x j).fa]! :=
  (piopReadE c hw τ j r).fa

set_option linter.unusedSectionVars false in
theorem src_fb :
    ((srcE x c w τ j.val).rep r.val).masked (layE x j).fb =
      (FlockComplete.Replay.Zc.tab ((zkTab x j).table.S.m - 6) (zcE c j r).z (zcE c j r).ρ
        ((trsE x w (UE.tapeZk τ))[j.val]!).bz ((zkTab x j).table.S.m - 6))[0]! +
      (FlockComplete.padsOf (UE.tapeZk τ) j.val r.val (layE x j)).h[(layE x j).fb]! :=
  (piopReadE c hw τ j r).fb

theorem src_fc :
    ((srcE x c w τ j.val).rep r.val).masked (layE x j).fc =
      _root_.Flock.dot (_root_.Flock.lagrange _root_.Flock.nodesL _root_.Flock.den6Inv (zcE c j r).z)
        (FlockComplete.Replay.Zc.r1c ((trsE x w (UE.tapeZk τ))[j.val]!) ((zkTab x j).table.S.m - 6)
          ((zcE c j r).r (zkTab x j).table.S.m)) +
      (FlockComplete.padsOf (UE.tapeZk τ) j.val r.val (layE x j)).h[(layE x j).fc]! :=
  (piopReadE c hw τ j r).fc (rF_czExe c hsx j r)

end Fields

end Masked

end Claims.ZKMal
