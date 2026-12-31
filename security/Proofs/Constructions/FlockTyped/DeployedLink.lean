module

public import Proofs.Constructions.FlockTyped.DeployedRingSwitch
public import Proofs.Flock.Soundness.Refine.Regions

/-! The deployed link claims (`Flock.Stmt.extraClaims`) against the typed `link`, at the same link points: where each
typed region is the deployed one (`RegionIs`), every claim the deployed verifier hands the ring switch is the typed one,
in the same order (`extraClaims_link`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine
open _root_.Flock (F128 Stmt PT_LOCAL)

/-- A typed region is the deployed one: the same free bits in order, the bits the deployed `regionPoint` fixes on the
    others, and bit i of a block its bytes' bit i mod 8 of byte i / 8. -/
structure RegionIs (S : Constraints) (R : Region S.kLog S.blocksLog) (reg : _root_.Flock.Region) : Prop where
  free : R.free.map Fin.val = reg.free.toList
  fixed : ∀ j : Fin S.kLog, j ∉ R.free →
    R.fixed.testBit j.val = ((reg.mask >>> j.val) % 2 == 1 && (reg.fixed >>> j.val) % 2 == 1)
  bits : ∀ o i, R.bits o i = (((reg.bytes o.val).get! (i.val / 8) >>> (i.val % 8).toUInt8) % 2 == 1)

theorem idxOf?_val {k : ℕ} (l : List (Fin k)) (a : Fin k) :
    (l.map Fin.val).idxOf? a.val = if a ∈ l then some (l.idxOf a) else none := by
  induction l with
  | nil => simp
  | cons b l ih =>
    rw [List.map_cons, List.idxOf?_cons, ih]
    by_cases e : b = a
    · subst e; simp
    · have ne : (b.val == a.val) = false := by simpa [Fin.val_inj] using e
      rw [ne]
      by_cases h : a ∈ l
      · simp [h, List.idxOf_cons_ne _ e]
      · simp [h, Ne.symm e]

section region
variable (S : Constraints) (st : Stmt) (hm : st.m = st.c.kLog + st.nbl) (hk : st.c.kLog = S.kLog)
  (hb : st.nbl = S.blocksLog) (reg : _root_.Flock.Region) (hw : RegionWF st.c.kLog reg)
  (R : Region S.kLog S.blocksLog) (hR : RegionIs S R reg) (r : Array F128)
include hm hk hb hw hR

/-- **The deployed region point is the typed one**, coordinate by coordinate. -/
theorem point_get (j : Fin S.m) : (st.regionPoint reg r)[j.val]! = regionPoint S R (fun t => r[t.val]!) j := by
  have hj := j.isLt
  unfold Constraints.m at hj
  rw [regionPoint_get st reg r hm hw j.val (by omega)]
  unfold regionPoint
  by_cases h : j.val < S.kLog
  · rw [ite_eq_left (by omega), dite_eq_left h, ← hR.free, idxOf?_val R.free ⟨j.val, h⟩]
    by_cases hf : (⟨j.val, h⟩ : Fin S.kLog) ∈ R.free
    · rw [ite_eq_left hf, dite_eq_left hf]
    · rw [ite_eq_right hf, dite_eq_right hf, hR.fixed ⟨j.val, h⟩ hf]
  · rw [ite_eq_right (by omega), dite_eq_right h]
    simp only [PT_LOCAL, hk]

omit hm hk in
/-- **The deployed region value is the typed one.** -/
theorem value_eq (hr : r.size = 24 + S.blocksLog) (v : F128) (hv : st.regionValue reg r = .ok v) :
    v = regionValue S R (fun t => r[t.val]!) := by
  obtain ⟨hbytes, hv⟩ := regionValue_ok st reg r v hv
  have hn : R.free.length = reg.free.size := by
    have := congrArg List.length hR.free
    simpa using this
  apply read.injective
  rw [hv]
  conv_lhs => rw [show ∀ x : F128, read x = FlockLevel3.GF128.of x from fun _ => rfl]
  rw [of_foldl_range_add, show FlockLevel3.GF128.of 0 = 0 from fOf_zero, zero_add, hb, Finset.sum_range]
  unfold regionValue
  rw [finRange_foldl, zero_add, map_sum]
  refine Finset.sum_congr rfl fun o _ => ?_
  rw [show FlockLevel3.GF128.of (_ * _) = fOf _ * fOf _ from fOf_mul _ _, map_mul, finRange_foldl_ite, zero_add,
    map_sum]
  congr 1
  · rw [show fOf _ = FlockLevel3.GF128.of _ from rfl, eqTable_extract r PT_LOCAL S.blocksLog (by simp [PT_LOCAL]; omega)
      o.val o.isLt, read_eqAt, Model.eqAt, Finset.prod_range]
    rfl
  · have hsz := hbytes o.val (by rw [hb]; exact o.isLt)
    rw [show fOf _ = FlockLevel3.GF128.of _ from rfl, show r.extract 0 reg.free.size = r.extract 0 (0 + reg.free.size)
      by rw [Nat.zero_add], of_bitSum, show 8 * (reg.bytes o.val).size = 2 ^ R.free.length by rw [hn]; omega,
      Finset.sum_range]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [hR.bits o i]
    split
    · rw [eqTable_extract r 0 reg.free.size (by have := hw.free_size; simp [PT_LOCAL] at this; omega) i.val
        (by rw [← hn]; exact i.isLt), read_eqAt, Model.eqAt, ← hn, Finset.prod_range]
      simp only [Nat.zero_add]
      rfl
    · exact (map_zero read).symm

/-- **A deployed region claim is the typed one.** -/
theorem region_isClaim (hr : r.size = 24 + S.blocksLog) (v : F128) (hv : st.regionValue reg r = .ok v) :
    IsClaim S (regionClaimOf st reg r v) (regionClaim S R (fun t => r[t.val]!)) := by
  have hmS : st.m = S.m := by unfold Constraints.m; omega
  have six := S.six
  have hp : (st.regionPoint reg r).size = st.m := regionPoint_size st reg r
  refine ⟨value_eq S st hb reg hw R hR r hr v hv, ?_, fun s => ?_, ?_, fun i => ?_⟩
  · simp only [regionClaimOf, FlockLevel3.eqTable_size, Array.size_extract, hp]
    rw [show min 6 st.m - 0 = 6 by omega]; rfl
  · apply read.injective
    conv_lhs => rw [show ∀ x : F128, read x = FlockLevel3.GF128.of x from fun _ => rfl]
    simp only [regionClaimOf, regionClaim]
    rw [show (st.regionPoint reg r).extract 0 6 = (st.regionPoint reg r).extract 0 (0 + 6) from rfl,
      eqTable_extract _ 0 6 (by omega) s.val s.isLt, read_eqAt, Model.eqAt, Finset.prod_range]
    refine Finset.prod_congr rfl fun i _ => ?_
    rw [Nat.zero_add, point_get S st hm hk hb reg hw R hR r ⟨i.val, by omega⟩]
    rfl
  · simp only [regionClaimOf, Array.size_extract, hp]; omega
  · simp only [regionClaimOf, regionClaim]
    rw [FlockLevel3.extract_get! _ 6 _ i.val (by rw [hp]; have := i.isLt; omega) (by rw [hp]),
      point_get S st hm hk hb reg hw R hR r ⟨6 + i.val, by omega⟩]

end region

theorem flatMap_two {α β : Type} (f g : α → β) :
    ∀ (L : List α) (i : ℕ), (L.flatMap fun a => [f a, g a])[i]? = L[i / 2]?.map fun a => if i % 2 = 0 then f a else g a
  | [], i => by simp
  | a :: L, 0 => by simp
  | a :: L, 1 => by simp
  | a :: L, i + 2 => by
    rw [List.flatMap_cons, show [f a, g a] ++ L.flatMap (fun a => [f a, g a]) =
      f a :: g a :: L.flatMap (fun a => [f a, g a]) from rfl, List.getElem?_cons_succ, List.getElem?_cons_succ,
      flatMap_two f g L i, show (i + 2) / 2 = i / 2 + 1 by omega, List.getElem?_cons_succ,
      show (i + 2) % 2 = i % 2 by omega]

theorem regions_isClaim (S : Constraints) (st : Stmt) (hm : st.m = st.c.kLog + st.nbl) (hk : st.c.kLog = S.kLog)
    (hb : st.nbl = S.blocksLog) (p₀ p₁ : Array F128) (h₀ : p₀.size = 24 + S.blocksLog)
    (h₁ : p₁.size = 24 + S.blocksLog) :
    ∀ (L : List (Region S.kLog S.blocksLog)) (L' : List _root_.Flock.Region) (ess : List (List _root_.Flock.Claim)),
      (∀ reg ∈ L', RegionWF st.c.kLog reg) → List.Forall₂ (RegionIs S) L L' →
      List.Forall₂ (fun reg es => List.Forall₂ (fun r e => ∃ v, st.regionValue reg r = .ok v ∧
        e = regionClaimOf st reg r v) [p₀, p₁] es) L' ess →
      List.Forall₂ (IsClaim S) ess.flatten
        (L.flatMap fun R => [regionClaim S R (fun t => p₀[t.val]!), regionClaim S R (fun t => p₁[t.val]!)])
  | [], [], [], _, _, _ => .nil
  | R :: L, reg :: L', es :: ess, wf, .cons hR rel, .cons hes hess => by
    rcases hes with _ | ⟨⟨v₀, hv₀, rfl⟩, hrest⟩
    rcases hrest with _ | ⟨⟨v₁, hv₁, rfl⟩, hnil⟩
    rcases hnil
    have hw := wf reg List.mem_cons_self
    exact .cons (region_isClaim S st hm hk hb reg hw R hR p₀ h₀ v₀ hv₀)
      (.cons (region_isClaim S st hm hk hb reg hw R hR p₁ h₁ v₁ hv₁)
        (regions_isClaim S st hm hk hb p₀ p₁ h₀ h₁ L L' ess (fun x hx => wf x (List.mem_cons_of_mem _ hx)) rel hess))

/-- **The deployed link claims are the typed ones.** Where the typed regions are the deployed ones, in order, at two link
    points of 24 + blocksLog coordinates, the claims `Stmt.extraClaims` hands on are `link`'s, claim i of each. -/
theorem extraClaims_link (S : Constraints) (st : Stmt) (wf : RegionsWF st) (hk : st.c.kLog = S.kLog)
    (hb : st.nbl = S.blocksLog) (rel : List.Forall₂ (RegionIs S) S.regions st.regions.toList)
    (pts : Array (Array F128)) (hpts : pts.size = 2) (hsz : ∀ p ∈ pts.toList, p.size = 24 + S.blocksLog)
    (extras : Array _root_.Flock.Claim) (h : st.extraClaims pts = .ok extras) :
    extras.size = 2 * S.regions.length ∧
      ∀ i : Fin (2 * S.regions.length), IsClaim S extras[i.val]! (link S (fun k t => (pts[k.val]!)[t.val]!) i) := by
  obtain ⟨ess, hess, heq⟩ := extraClaims_ok st pts extras h
  have hlist : pts.toList = [pts[0]!, pts[1]!] := by
    rw [getElem!_pos pts 0 (by omega), getElem!_pos pts 1 (by omega)]
    apply List.ext_getElem (by simp [hpts])
    intro n hn _
    have : n < 2 := by simpa [hpts] using hn
    interval_cases n <;> simp
  rw [hlist] at hess
  have hF := regions_isClaim S st wf.hm hk hb pts[0]! pts[1]! (hsz _ (by rw [hlist]; simp)) (hsz _ (by rw [hlist]; simp))
    S.regions st.regions.toList ess wf.regions rel hess
  rw [← heq] at hF
  have len : extras.toList.length = 2 * S.regions.length := by
    rw [hF.length_eq, List.length_flatMap]
    simp [Nat.mul_comm]
  refine ⟨by simpa using len, fun i => ?_⟩
  have h₁ : i.val < extras.toList.length := by omega
  have h₂ : i.val < (S.regions.flatMap fun R =>
      [regionClaim S R (fun t => (pts[0]!)[t.val]!), regionClaim S R (fun t => (pts[1]!)[t.val]!)]).length := by
    rw [← hF.length_eq]; exact h₁
  have get := hF.get h₁ h₂
  rw [getElem!_pos extras i.val (by simpa using h₁), ← Array.getElem_toList]
  convert get using 1
  have e := flatMap_two (fun R => regionClaim S R (fun t => (pts[0]!)[t.val]!))
    (fun R => regionClaim S R (fun t => (pts[1]!)[t.val]!)) S.regions i.val
  rw [List.getElem?_eq_getElem h₂, List.getElem?_eq_getElem (by omega : i.val / 2 < S.regions.length)] at e
  rw [List.get_eq_getElem, Option.some.inj (e.trans (Option.map_some ..))]
  unfold link
  rcases Nat.mod_two_eq_zero_or_one i.val with hi | hi
  · simp only [hi, ↓reduceIte, List.get_eq_getElem]
  · simp only [hi, one_ne_zero, ↓reduceIte, List.get_eq_getElem]

end Constructions.FlockTyped.Deployed
