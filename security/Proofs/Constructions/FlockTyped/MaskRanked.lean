module

public import Proofs.Constructions.FlockTyped.DeployedPacking
public import Proofs.Constructions.FlockTyped.DeployedFold
public import Proofs.Flock.Claims.Complete.Zk.RankDeployed
public import constructions.FlockTyped.MaskedSession

/-! The mask slot's rank test as a span: elimination over GF(2) decides whether the rows' columns span
(`columnsIndependent_iff`), so the rank test passes exactly where the claims' weights over the slot's words generate
every vector of claim values (`maskRanked_iff`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common

/-! ## Elimination over GF(2) -/

section eliminate

/-- Columns j, …, j + n − 1 of a row, over GF(2). -/
def bitWindow (j n : ℕ) (r : List Bool) : Fin n → ZMod 2 := fun t => if r.getD (j + t.val) false then 1 else 0

theorem ite_xor (a b : Bool) :
    (if (a ^^ b) then (1 : ZMod 2) else 0) = (if a then 1 else 0) + (if b then 1 else 0) := by
  cases a <;> cases b <;> decide

theorem bitWindow_xor {j n : ℕ} {p q : List Bool} (hp : j + n ≤ p.length) (hq : j + n ≤ q.length) :
    bitWindow j n (List.zipWith xor p q) = bitWindow j n p + bitWindow j n q := by
  funext t
  have hp' : j + t.val < p.length := by omega
  have hq' : j + t.val < q.length := by omega
  simp only [bitWindow, Pi.add_apply, List.getD_eq_getElem?_getD, List.getElem?_zipWith, List.getElem?_eq_getElem hp',
    List.getElem?_eq_getElem hq', Option.getD_some]
  exact ite_xor _ _

theorem bitWindow_zero {j n : ℕ} (r : List Bool) : bitWindow j (n + 1) r 0 = if r.getD j false then 1 else 0 := by
  simp [bitWindow]

theorem bitWindow_succ {j n : ℕ} (r : List Bool) (t : Fin n) :
    bitWindow j (n + 1) r t.succ = bitWindow (j + 1) n r t := by
  simp only [bitWindow, Fin.val_succ, show j + (t.val + 1) = j + 1 + t.val by omega]

/-- A vector's last n coordinates. -/
def tailHom (n : ℕ) : (Fin (n + 1) → ZMod 2) →+ (Fin n → ZMod 2) where
  toFun v t := v t.succ
  map_zero' := rfl
  map_add' _ _ := rfl

theorem add_self_two {n : ℕ} (v : Fin n → ZMod 2) : v + v = 0 := by
  funext t
  simp only [Pi.add_apply, Pi.zero_apply]
  generalize v t = x
  revert x
  decide

theorem zero_or_one (a : ZMod 2) : a = 0 ∨ a = 1 := by
  revert a
  decide

/-- **Elimination decides the span**: with every row at least j + n long, columns j, …, j + n − 1 are independent
    (`columnsIndependent`) exactly where the rows' windows on them generate GF(2)^n. -/
theorem columnsIndependent_iff : ∀ (n j : ℕ) (rows : List (List Bool)), (∀ r ∈ rows, j + n ≤ r.length) →
    (columnsIndependent j n rows = true ↔ AddSubgroup.closure {v | ∃ r ∈ rows, bitWindow j n r = v} = ⊤)
  | 0, j, rows, _ => by
    simp only [columnsIndependent, true_iff]
    rw [eq_top_iff]
    intro x _
    rw [Subsingleton.elim x 0]
    exact zero_mem _
  | n + 1, j, rows, long => by
    let ev : (Fin (n + 1) → ZMod 2) →+ ZMod 2 := Pi.evalAddMonoidHom (fun _ => ZMod 2) 0
    rw [columnsIndependent]
    have memF : ∀ r, r ∈ rows.filter (·.getD j false) ↔ r ∈ rows ∧ r.getD j false = true := fun r => by
      simp [List.mem_filter]
    unfold eliminate
    cases hf : rows.filter (·.getD j false) with
    | nil =>
      simp only [Bool.false_eq_true, false_iff]
      intro top
      have le : AddSubgroup.closure {v | ∃ r ∈ rows, bitWindow j (n + 1) r = v} ≤ ev.ker := by
        rw [AddSubgroup.closure_le]
        rintro _ ⟨r, hr, rfl⟩
        have off : r.getD j false = false := by
          cases e : r.getD j false
          · rfl
          · have := (memF r).2 ⟨hr, e⟩
            rw [hf] at this
            cases this
        exact AddMonoidHom.mem_ker.2 (by
          simp only [ev, Pi.evalAddMonoidHom_apply, bitWindow_zero, off, Bool.false_eq_true, ↓reduceIte])
      have := le (top ▸ AddSubgroup.mem_top (Pi.single 0 1))
      simp [ev] at this
    | cons p ps =>
      simp only
      have hp := (memF p).1 (hf ▸ List.mem_cons_self)
      have hps : ∀ q ∈ ps, q ∈ rows ∧ q.getD j false = true := fun q hq => (memF q).1 (hf ▸ List.mem_cons_of_mem _ hq)
      let rest := ps.map (List.zipWith xor p) ++ rows.filter (!·.getD j false)
      have memR : ∀ r, r ∈ rest ↔ (∃ q ∈ ps, List.zipWith xor p q = r) ∨ (r ∈ rows ∧ r.getD j false = false) :=
        fun r => by simp [rest, List.mem_filter]
      have longR : ∀ r ∈ rest, j + 1 + n ≤ r.length := by
        intro r hr
        rcases (memR r).1 hr with ⟨q, hq, rfl⟩ | ⟨hr, -⟩
        · have := long p hp.1
          have := long q (hps q hq).1
          rw [List.length_zipWith]
          omega
        · have := long r hr
          omega
      rw [columnsIndependent_iff n (j + 1) rest longR]
      let W := bitWindow j (n + 1)
      let S0 := {v | ∃ r ∈ rest, W r = v}
      let G := {v | ∃ r ∈ rows, W r = v}
      have Wp0 : W p 0 = 1 := by simp only [W, bitWindow_zero, hp.2, ↓reduceIte]
      have xorW : ∀ q ∈ ps, W (List.zipWith xor p q) = W p + W q := fun q hq =>
        bitWindow_xor (long p hp.1) (long q (hps q hq).1)
      have A : AddSubgroup.closure S0 ≤ ev.ker := by
        rw [AddSubgroup.closure_le]
        rintro _ ⟨r, hr, rfl⟩
        rcases (memR r).1 hr with ⟨q, hq, rfl⟩ | ⟨-, off⟩
        · refine AddMonoidHom.mem_ker.2 ?_
          rw [xorW q hq]
          simp only [ev, map_add, Pi.evalAddMonoidHom_apply, W, bitWindow_zero, hp.2, (hps q hq).2, ↓reduceIte]
          decide
        · exact AddMonoidHom.mem_ker.2 (by
            simp only [ev, Pi.evalAddMonoidHom_apply, W, bitWindow_zero, off, Bool.false_eq_true, ↓reduceIte])
      have B : (AddSubgroup.closure S0).map (tailHom n) =
          AddSubgroup.closure {v | ∃ r ∈ rest, bitWindow (j + 1) n r = v} := by
        rw [AddMonoidHom.map_closure]
        congr 1
        ext v
        constructor
        · rintro ⟨_, ⟨r, hr, rfl⟩, rfl⟩
          exact ⟨r, hr, funext fun t => (bitWindow_succ r t).symm⟩
        · rintro ⟨r, hr, rfl⟩
          exact ⟨W r, ⟨r, hr, rfl⟩, funext fun t => bitWindow_succ r t⟩
      have C : AddSubgroup.closure S0 ≤ AddSubgroup.closure G := by
        rw [AddSubgroup.closure_le]
        rintro _ ⟨r, hr, rfl⟩
        rcases (memR r).1 hr with ⟨q, hq, rfl⟩ | ⟨hr, -⟩
        · rw [xorW q hq]
          exact add_mem (AddSubgroup.subset_closure ⟨p, hp.1, rfl⟩)
            (AddSubgroup.subset_closure ⟨q, (hps q hq).1, rfl⟩)
        · exact AddSubgroup.subset_closure ⟨r, hr, rfl⟩
      have D : ∀ g ∈ AddSubgroup.closure G, ∃ a : ZMod 2, ∃ g0 ∈ AddSubgroup.closure S0, g = a • W p + g0 := by
        intro g hg
        induction hg using AddSubgroup.closure_induction with
        | mem x hx =>
          obtain ⟨r, hr, rfl⟩ := hx
          cases e : r.getD j false
          · exact ⟨0, W r, AddSubgroup.subset_closure ⟨r, (memR r).2 (Or.inr ⟨hr, e⟩), rfl⟩, by simp⟩
          · have := (memF r).2 ⟨hr, e⟩
            rw [hf, List.mem_cons] at this
            rcases this with rfl | hq
            · exact ⟨1, 0, zero_mem _, by simp⟩
            · refine ⟨1, W (List.zipWith xor p r),
                AddSubgroup.subset_closure ⟨_, (memR _).2 (Or.inl ⟨r, hq, rfl⟩), rfl⟩, ?_⟩
              rw [xorW r hq, one_smul, ← add_assoc, add_self_two, zero_add]
        | zero => exact ⟨0, 0, zero_mem _, by simp⟩
        | add x y _ _ hx hy =>
          obtain ⟨a, g0, hg0, rfl⟩ := hx
          obtain ⟨b, h0, hh0, rfl⟩ := hy
          exact ⟨a + b, g0 + h0, add_mem hg0 hh0, by rw [add_smul]; abel⟩
        | neg x _ hx =>
          obtain ⟨a, g0, hg0, rfl⟩ := hx
          exact ⟨-a, -g0, neg_mem hg0, by rw [neg_smul]; abel⟩
      change AddSubgroup.closure _ = ⊤ ↔ AddSubgroup.closure G = ⊤
      rw [← B]
      constructor
      · intro top
        rw [eq_top_iff]
        intro T _
        set g : Fin (n + 1) → ZMod 2 := T - T 0 • W p
        have : tailHom n g ∈ (AddSubgroup.closure S0).map (tailHom n) := top ▸ AddSubgroup.mem_top _
        obtain ⟨g0, hg0, tail⟩ := this
        have z0 : g0 0 = 0 := A hg0
        have hT : T = T 0 • W p + g0 := by
          funext t
          cases t using Fin.cases with
          | zero => simp [Wp0, z0]
          | succ i =>
            have := congrFun tail i
            simp only [tailHom, AddMonoidHom.coe_mk, ZeroHom.coe_mk, g, Pi.sub_apply, Pi.smul_apply,
              smul_eq_mul] at this
            simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, this]
            ring
        rw [hT]
        refine add_mem ?_ (C hg0)
        rcases zero_or_one (T 0) with h | h
        · rw [h, zero_smul]
          exact zero_mem _
        · rw [h, one_smul]
          exact AddSubgroup.subset_closure ⟨p, hp.1, rfl⟩
      · intro top
        rw [eq_top_iff]
        intro t _
        obtain ⟨a, g0, hg0, hT⟩ := D (Fin.cons 0 t) (top ▸ AddSubgroup.mem_top _)
        have z0 : g0 0 = 0 := A hg0
        have a0 : a = 0 := by
          have := congrFun hT 0
          simp only [Fin.cons_zero, Pi.add_apply, Pi.smul_apply, smul_eq_mul, Wp0, z0, mul_one, add_zero] at this
          exact this.symm
        rw [a0, zero_smul, zero_add] at hT
        refine ⟨g0, hg0, funext fun i => ?_⟩
        show g0 i.succ = t i
        rw [← hT, Fin.cons_succ]

end eliminate

/-! ## The rank test as a span -/

section span
variable {F : Type} [Field F] (p : Packing F) (facts : PackingFacts p)

theorem getD_flatMap_ofFn {A B : Type} (g : A → Fin 128 → B) (d : B) : ∀ (l : List A) (t : ℕ),
    (l.flatMap fun a => List.ofFn (g a)).getD t d =
      (l[t / 128]?.map fun a => g a ⟨t % 128, Nat.mod_lt _ (by norm_num)⟩).getD d
  | [], t => by simp only [List.flatMap_nil, List.getD_nil, List.getElem?_nil, Option.map_none, Option.getD_none]
  | a :: l, t => by
    rw [List.flatMap_cons]
    by_cases lt : t < 128
    · have len : t < (List.ofFn (g a)).length := by rw [List.length_ofFn]; exact lt
      rw [List.getD_append _ _ _ _ len, List.getD_eq_getElem _ _ len, List.getElem_ofFn, Nat.div_eq_of_lt lt,
        List.getElem?_cons_zero, Option.map_some, Option.getD_some]
      exact congrArg (g a) (Fin.ext (Nat.mod_eq_of_lt lt).symm)
    · have len : (List.ofFn (g a)).length ≤ t := by rw [List.length_ofFn]; omega
      rw [List.getD_append_right _ _ _ _ len, List.length_ofFn, getD_flatMap_ofFn g d l (t - 128),
        show t / 128 = (t - 128) / 128 + 1 by omega, List.getElem?_cons_succ]
      have hm : (⟨(t - 128) % 128, Nat.mod_lt _ (by norm_num)⟩ : Fin 128) = ⟨t % 128, Nat.mod_lt _ (by norm_num)⟩ :=
        Fin.ext (show (t - 128) % 128 = t % 128 by omega)
      rw [hm]

theorem length_flatMap_ofFn {A B : Type} (g : A → Fin 128 → B) : ∀ l : List A,
    (l.flatMap fun a => List.ofFn (g a)).length = 128 * l.length
  | [] => rfl
  | a :: l => by
    rw [List.flatMap_cons, List.length_append, List.length_ofFn, length_flatMap_ofFn g l, List.length_cons]
    ring

/-- k elements as their 128·k bits, element t / 128's bit t % 128 at t. -/
def bitsHom (k : ℕ) : (Fin k → F) →+ (Fin (128 * k) → ZMod 2) where
  toFun v t := if p.bit (v ⟨t / 128, by have := t.isLt; omega⟩) ⟨t % 128, Nat.mod_lt _ (by norm_num)⟩ then 1 else 0
  map_zero' := by
    funext t
    show (if p.bit 0 _ then (1 : ZMod 2) else 0) = 0
    rw [bit_zero p facts]
    rfl
  map_add' v w := by
    funext t
    show (if p.bit (v _ + w _) _ then (1 : ZMod 2) else 0) = (if p.bit (v _) _ then 1 else 0) + (if p.bit (w _) _ then 1 else 0)
    rw [facts.bit_add]
    exact ite_xor _ _

include facts in
theorem bitsHom_bijective (k : ℕ) : Function.Bijective (bitsHom p facts k) := by
  constructor
  · intro v w h
    funext i
    rw [← facts.pack_bit (v i), ← facts.pack_bit (w i)]
    congr 1
    funext u
    have := congrFun h ⟨128 * i.val + u.val, by have := i.isLt; have := u.isLt; omega⟩
    have d : (128 * i.val + u.val) / 128 = i.val := by omega
    have m : (128 * i.val + u.val) % 128 = u.val := by omega
    simp only [bitsHom, AddMonoidHom.coe_mk, ZeroHom.coe_mk, d, m] at this
    cases e : p.bit (v i) u <;> cases e' : p.bit (w i) u <;> simp_all
  · intro T
    refine ⟨fun i => p.pack fun u => decide (T ⟨128 * i.val + u.val, by have := i.isLt; have := u.isLt; omega⟩ = 1),
      funext fun t => ?_⟩
    simp only [bitsHom, AddMonoidHom.coe_mk, ZeroHom.coe_mk, facts.bit_pack]
    have e : 128 * (t.val / 128) + t.val % 128 = t.val := Nat.div_add_mod _ _
    simp only [e]
    rcases zero_or_one (T t) with h | h <;> simp [h]

/-- The weights of the claims' points `cs` mask at word x: eq(p_k, x) at each of their points p_k. -/
def maskWeights (pinned : Fin 7 → F) {S : Constraints} (cs : List (MaskedCoins F S)) (x : ℕ) :
    Fin (cs.flatMap (·.maskPoints pinned)).length → F :=
  fun i => eqAt (cs.flatMap (·.maskPoints pinned))[i] x

theorem closure_map_bijective {G H : Type} [AddGroup G] [AddGroup H] (f : G →+ H) (bij : Function.Bijective f)
    (T : Set G) : AddSubgroup.closure (f '' T) = ⊤ ↔ AddSubgroup.closure T = ⊤ := by
  rw [← AddMonoidHom.map_closure, ← AddSubgroup.map_top_of_surjective f bij.2]
  exact (AddSubgroup.map_injective bij.1).eq_iff

include facts in
/-- **The rank test is the span** (no assumption beyond the packing's facts): it passes at the coins `cs` exactly
    where their claims' weights over the slot's words generate every vector of claim values over GF(2). -/
theorem maskRanked_iff [DecidableEq F] (pinned : Fin 7 → F) (S : Constraints) (sl : MaskSlot) (cs : List (MaskedCoins F S)) :
    maskRanked p pinned S sl cs = true ↔
      AddSubgroup.closure {v | ∃ x ∈ sl.words S, maskWeights pinned cs x = v} = ⊤ := by
  unfold maskRanked
  simp only [independentColumns_eq]
  set pts := cs.flatMap (·.maskPoints pinned)
  rw [columnsIndependent_iff _ 0 _ (by
    intro r hr
    obtain ⟨x, -, rfl⟩ := List.mem_map.1 hr
    rw [length_flatMap_ofFn, zero_add])]
  rw [← closure_map_bijective _ (bitsHom_bijective p facts pts.length)]
  apply Iff.of_eq
  congr 2
  ext v
  simp only [List.mem_map, Set.mem_image]
  constructor
  · rintro ⟨_, ⟨x, hx, rfl⟩, rfl⟩
    refine ⟨_, ⟨x, hx, rfl⟩, funext fun t => ?_⟩
    simp only [bitsHom, AddMonoidHom.coe_mk, ZeroHom.coe_mk, bitWindow, zero_add, maskWeights]
    rw [getD_flatMap_ofFn, List.getElem?_eq_getElem
      ((Nat.div_lt_iff_lt_mul (by norm_num)).2 (lt_of_lt_of_eq t.isLt (Nat.mul_comm _ _))),
      Option.map_some, Option.getD_some]
    rfl
  · rintro ⟨_, ⟨x, hx, rfl⟩, rfl⟩
    refine ⟨_, ⟨x, hx, rfl⟩, funext fun t => ?_⟩
    simp only [bitsHom, AddMonoidHom.coe_mk, ZeroHom.coe_mk, bitWindow, zero_add, maskWeights]
    rw [getD_flatMap_ofFn, List.getElem?_eq_getElem
      ((Nat.div_lt_iff_lt_mul (by norm_num)).2 (lt_of_lt_of_eq t.isLt (Nat.mul_comm _ _))),
      Option.map_some, Option.getD_some]
    rfl

end span

/-! ## At the deployed field -/

namespace Deployed
open _root_.Flock (F128)
open FlockLevel3 FlockComplete.MaskRank FlockSoundness FlockSoundness.Refine
open FlockSoundness.Discharge.Composed (eqWord)

/-- The claims' points of the coins `cs`, as the arrays `maskRankOk` reads. -/
def pointsArray {S : Constraints} (cs : List (MaskedCoins F128 S)) : Array (List F128) :=
  ((cs.flatMap (·.maskPoints pinned)).map List.ofFn).toArray

theorem size_pointsArray {S : Constraints} (cs : List (MaskedCoins F128 S)) :
    (pointsArray cs).size = (cs.flatMap (·.maskPoints pinned)).length := by
  simp [pointsArray]

theorem eqWord_ofFn {n : ℕ} (q : Fin n → F128) (x : ℕ) : GF128.of (eqWord (List.ofFn q) x) = read (eqAt q x) := by
  rw [of_eqWord, read_eqAt, Model.eqAt, List.length_ofFn, ← Fin.prod_univ_eq_prod_range
    (fun t => if x.testBit t then GF128.of (List.ofFn q)[t]! else 1 + GF128.of (List.ofFn q)[t]!)]
  refine Finset.prod_congr rfl fun i _ => ?_
  rw [getElem!_pos (List.ofFn q) i.val (by simp), List.getElem_ofFn]
  rfl

/-- **The rank test is `maskRankOk`** at the claims' points of `cs` (no assumption). -/
theorem maskRanked_iff_maskRankOk (S : Constraints) (sl : MaskSlot) (cs : List (MaskedCoins F128 S)) :
    maskRanked packing pinned S sl cs = true ↔ maskRankOk (pointsArray cs) (sl.words S) = true := by
  rw [maskRanked_iff packing packing_facts, maskRankOk_iff]
  set pts := cs.flatMap (·.maskPoints pinned)
  have hs := size_pointsArray cs
  let e : (Fin pts.length → F128) →+ (Fin (pointsArray cs).size → GF128) :=
    { toFun := fun v i => read (v (Fin.cast hs i))
      map_zero' := by funext i; simp
      map_add' := fun v w => by funext i; simp }
  have bij : Function.Bijective e := by
    constructor
    · intro v w h
      funext i
      have := congrFun h (Fin.cast hs.symm i)
      simpa [e] using this
    · intro T
      exact ⟨fun i => read.symm (T (Fin.cast hs.symm i)), funext fun i => by simp [e]⟩
  rw [← closure_map_bijective e bij]
  apply Iff.of_eq
  congr 2
  ext v
  simp only [Set.mem_image, Set.mem_range]
  have we : ∀ x, e (maskWeights pinned cs x) = weights (pointsArray cs) x := fun x => by
    funext i
    simp only [e, AddMonoidHom.coe_mk, ZeroHom.coe_mk, maskWeights, weights]
    rw [← eqWord_ofFn]
    congr 2
    show _ = (pointsArray cs)[i.val]
    simp only [pointsArray, List.getElem_toArray, List.getElem_map]
    rfl
  constructor
  · rintro ⟨_, ⟨x, hx, rfl⟩, rfl⟩
    obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.1 hx
    exact ⟨⟨j, hj⟩, (we _).symm⟩
  · rintro ⟨j, rfl⟩
    exact ⟨_, ⟨_, List.getElem_mem j.isLt, rfl⟩, we _⟩

end Deployed

end Constructions.FlockTyped
