module

public import Proofs.Constructions.FlockTyped.Counts.Draws
public import Mathlib.Data.Fintype.BigOperators
public import Mathlib.Data.Fintype.Pi
public import Mathlib.Logic.Equiv.Fintype
public import Mathlib.SetTheory.Cardinal.Finite

/-! Counts through a map whose every value is taken equally often (`Spread`): an event of the map's value holds on as
many entries as its values times that multiplicity (`Spread.hits`); spreads compose over products of lists
(`spread_flatMap`) and through maps whose fibres are equal (`Spread.comp`), and a restriction of functions to an
injective image has equal fibres (`card_restrict`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security
open Constructions.Common (sum_two hits_congr hits_map)

/-- **Each value of φ is taken on c of the entries of L.** -/
def Spread {X Y : Type} (L : List X) (φ : X → Y) (c : ℕ) : Prop := ∀ y, hits L (fun x => φ x = y) = c

theorem hits_fibres {X Y : Type} [Fintype Y] (L : List X) (φ : X → Y) (P : Y → Prop) [DecidablePred P] :
    hits L (fun x => P (φ x)) = ∑ y ∈ Finset.univ.filter P, hits L (fun x => φ x = y) := by
  induction L with
  | nil => simp [hits]
  | cons a L ih =>
    rw [hits.cons, ih]
    simp only [hits.cons a L (fun x => φ x = _), Finset.sum_add_distrib]
    congr 1
    by_cases h : P (φ a)
    · rw [Finset.sum_eq_single_of_mem (φ a) (by simp [h])
        (fun y _ ne => hits.zero _ (by simp only [List.mem_singleton]; rintro _ rfl e; exact ne e.symm)),
        hits.all _ (by simp only [List.mem_singleton]; rintro _ rfl; exact h), hits.all _ (by simp)]
    · rw [hits.zero _ (by simp only [List.mem_singleton]; rintro _ rfl; exact h),
        Finset.sum_eq_zero fun y hy => hits.zero _ (by
          simp only [List.mem_singleton]
          rintro _ rfl e
          exact h (e ▸ (Finset.mem_filter.1 hy).2))]

/-- **A spread map's event**: it holds on c entries for each value where it holds. -/
theorem Spread.hits {X Y : Type} [Fintype Y] {L : List X} {φ : X → Y} {c : ℕ} (h : Spread L φ c) (P : Y → Prop)
    [DecidablePred P] :
    Verity.hits L (fun x => P (φ x)) = c * (Finset.univ.filter P).card := by
  rw [hits_fibres, Finset.sum_congr rfl fun y _ => h y, Finset.sum_const, smul_eq_mul, Nat.mul_comm]

theorem Spread.length {X Y : Type} [Fintype Y] {L : List X} {φ : X → Y} {c : ℕ} (h : Spread L φ c) :
    L.length = c * Fintype.card Y := by
  have := h.hits fun _ => True
  rw [hits.all _ fun _ _ => trivial] at this
  rw [this]
  congr 1
  convert Finset.card_univ (α := Y)
  ext
  simp

/-- **A spread through a map of equal fibres** is a spread. -/
theorem Spread.comp {X Y Z : Type} [Fintype Y] [DecidableEq Z] {L : List X} {φ : X → Y} {c : ℕ} (h : Spread L φ c)
    (g : Y → Z) (k : ℕ) (fibres : ∀ z, (Finset.univ.filter fun y => g y = z).card = k) : Spread L (fun x => g (φ x)) (c * k) :=
  fun z => by rw [h.hits fun y => g y = z, fibres]

/-- Every entry of a list, at its one value. -/
theorem spread_unit {X : Type} (L : List X) : Spread L (fun _ => ()) L.length :=
  fun _ => hits.all _ fun _ _ => rfl

/-- **A product of spreads**: where φ reads the outer entry through φ₁ and the inner through φ₂, it spreads by the
    product of their multiplicities. -/
theorem spread_flatMap {A X Y₁ Y₂ : Type} (as : List A) (g : A → List X) (φ : X → Y₁ × Y₂) (φ₁ : A → Y₁)
    (φ₂ : X → Y₂) (c₁ c₂ : ℕ) (reads : ∀ a, ∀ x ∈ g a, (φ x).1 = φ₁ a) (inner : ∀ x, (φ x).2 = φ₂ x)
    (h₁ : Spread as φ₁ c₁) (h₂ : ∀ a, Spread (g a) φ₂ c₂) : Spread (as.flatMap g) φ (c₁ * c₂) := by
  intro y
  rw [hits.flatMap, sum_two (fun a => φ₁ a = y.1) _ c₂ 0 as
    (fun a _ e => by
      rw [← h₂ a y.2]
      exact hits_congr _ fun x mem => by rw [Prod.ext_iff, reads a x mem, inner, e]; simp)
    (fun a _ ne => hits.zero _ fun x mem e => ne (by rw [← reads a x mem, e]))]
  simp [h₁ y.1]

theorem spread_map {X W Y : Type} (L : List X) (f : X → W) (φ : W → Y) (c : ℕ) (h : Spread L (fun x => φ (f x)) c) :
    Spread (L.map f) φ c := fun y => by rw [Constructions.Common.hits_map]; exact h y

/-- Every draw of n coins once each, from a list of every value once each. -/
theorem spread_draws {E : Type} (elements : List E) (nodup : elements.Nodup)
    (every : ∀ e, e ∈ elements) : ∀ n, Spread (draws elements n) id 1
  | 0 => fun y => by
    simp only [draws, id]
    rw [hits.cons, hits.zero [] fun _ m => by cases m]
    simp [hits, Subsingleton.elim Fin.elim0 y]
  | n + 1 => fun y => by
    have inner := spread_draws elements nodup every n
    have one : hits elements (fun e => e = y 0) = 1 := by
      classical
      have := List.count_eq_one_of_mem nodup (every (y 0))
      rw [List.count_eq_countP] at this
      unfold hits
      exact (List.countP_congr fun e _ => by simp).trans this
    rw [draws, hits.flatMap, sum_two (fun e => e = y 0) _ 1 0 elements
      (fun e _ he => by
        rw [hits_map]
        refine (hits_congr _ fun t _ => ?_).trans (inner (Fin.tail y))
        constructor
        · intro h
          subst h
          simp [Fin.tail_cons]
        · intro h
          simp only [id] at h ⊢
          rw [h, he]
          exact Fin.cons_self_tail y)
      (fun e _ ne => by
        rw [hits_map]
        exact hits.zero _ fun t _ h => ne (by rw [← h]; rfl)), one]
    simp

/-- **A spread of the inner factor alone**, over every outer entry. -/
theorem spread_inner {A X Y : Type} (as : List A) (g : A → List X) (φ : X → Y) (c : ℕ) (h : ∀ a, Spread (g a) φ c) :
    Spread (as.flatMap g) φ (as.length * c) := fun y => by
  rw [hits.flatMap, List.map_congr_left fun a _ => h a y, Verity.sum_const]

/-- **A spread of the outer factor alone**, where every outer entry has n inner ones. -/
theorem spread_outer {A X Y : Type} (as : List A) (g : A → List X) (φ : X → Y) (φ₁ : A → Y) (c n : ℕ)
    (reads : ∀ a, ∀ x ∈ g a, φ x = φ₁ a) (len : ∀ a, (g a).length = n) (h : Spread as φ₁ c) :
    Spread (as.flatMap g) φ (c * n) := fun y => by
  rw [hits_reads as g n (fun a => φ₁ a = y) _ len fun a x mem => by rw [reads a x mem], h y]

/-- **A spread through an injective map** of its values. -/
theorem Spread.of_injective {X Y Z : Type} {L : List X} {φ : X → Y} {c : ℕ} (e : Y → Z) (inj : Function.Injective e)
    (h : Spread L (fun x => e (φ x)) c) : Spread L φ c := fun y => by
  rw [← h (e y)]
  exact hits_congr _ fun x _ => inj.eq_iff.symm

/-- **A restriction's fibres**: the functions on B that restrict along an injective ι to f number |E|^(|B| − |A|). -/
theorem card_restrict {A B E : Type} [Fintype A] [Fintype B] [Fintype E] [DecidableEq A] [DecidableEq B]
    [DecidableEq E] (ι : A → B)
    (inj : Function.Injective ι) (f : A → E) :
    (Finset.univ.filter fun g : B → E => (fun a => g (ι a)) = f).card =
      Fintype.card E ^ (Fintype.card B - Fintype.card A) := by
  let p : B → Prop := fun b => b ∈ Set.range ι
  let e := Equiv.ofInjective ι inj
  have hcompl : Fintype.card {b // ¬ p b} = Fintype.card B - Fintype.card A := by
    rw [Fintype.card_subtype_compl, Fintype.card_congr e.symm]
  rw [← hcompl, ← Fintype.card_fun]
  rw [← Fintype.card_coe]
  refine Fintype.card_congr ?_
  refine
    { toFun := fun g b => g.1 b.1
      invFun := fun h => ⟨fun b => if hb : p b then f (e.symm ⟨b, hb⟩) else h ⟨b, hb⟩, by
        simp only [Finset.mem_filter, Finset.mem_univ, true_and]
        funext a
        have : p (ι a) := ⟨a, rfl⟩
        simp only [this, ↓reduceDIte]
        exact congrArg f (Equiv.ofInjective_symm_apply inj a)⟩
      left_inv := fun g => by
        apply Subtype.ext
        funext b
        simp only
        split
        · rename_i hb
          have hg := (Finset.mem_filter.1 g.2).2
          obtain ⟨a, rfl⟩ := hb
          rw [Equiv.ofInjective_symm_apply inj a]
          exact (congrFun hg a).symm
        · rfl
      right_inv := fun h => by
        funext b
        simp only [b.2, ↓reduceDIte] }

theorem hits_univ {X : Type} [Fintype X] (P : X → Prop) [DecidablePred P] :
    hits (Finset.univ : Finset X).toList P = (Finset.univ.filter P).card := by
  unfold hits
  have same : ∀ w, (@decide (P w) (Classical.propDecidable _)) = decide (P w) := fun w => by congr
  simp only [same]
  rw [List.countP_eq_length_filter, Finset.card_def, Finset.filter_val, ← Finset.coe_toList Finset.univ,
    Multiset.filter_coe, Multiset.coe_card]

/-- **An event of a restriction**: the functions on B whose restriction along an injective ι meets P number those on A
    that meet it, times |E|^(|B| − |A|). -/
theorem card_filter_restrict {A B E : Type} [Fintype A] [Fintype B] [Fintype E] [DecidableEq A] [DecidableEq B]
    (ι : A → B) (inj : Function.Injective ι) (P : (A → E) → Prop) [DecidablePred fun g : B → E => P fun a => g (ι a)]
    [DecidablePred P] :
    (Finset.univ.filter fun g : B → E => P fun a => g (ι a)).card =
      Fintype.card E ^ (Fintype.card B - Fintype.card A) * (Finset.univ.filter P).card := by
  classical
  have sp : Spread (Finset.univ : Finset (B → E)).toList (fun g a => g (ι a))
      (Fintype.card E ^ (Fintype.card B - Fintype.card A)) := fun f => by
    rw [hits_univ]
    convert card_restrict ι inj f using 2
  have h := sp.hits P
  rw [hits_univ] at h
  convert h using 2

/-- **Equal counts through an equivalence** that carries one event to the other. -/
theorem card_filter_equiv {α β : Type} [Fintype α] [Fintype β] {p : α → Prop} {q : β → Prop}
    [DecidablePred p] [DecidablePred q] (e : α ≃ β) (h : ∀ a, p a ↔ q (e a)) :
    (Finset.univ.filter p).card = (Finset.univ.filter q).card := by
  rw [← Fintype.card_subtype, ← Fintype.card_subtype]
  exact Fintype.card_congr (e.subtypeEquiv h)

/-! ## Counts as cardinalities -/

/-- **A spread map's event**, its values counted by `Nat.card`. -/
theorem Spread.card {X Y : Type} [Finite Y] {L : List X} {φ : X → Y} {c : ℕ} (h : Spread L φ c) (P : Y → Prop) :
    Verity.hits L (fun x => P (φ x)) = c * Nat.card {y // P y} := by
  classical
  have := Fintype.ofFinite Y
  rw [h.hits P, ← Fintype.card_subtype, Nat.card_eq_fintype_card]

theorem Spread.size {X Y : Type} [Finite Y] {L : List X} {φ : X → Y} {c : ℕ} (h : Spread L φ c) :
    L.length = c * Nat.card Y := by
  have := Fintype.ofFinite Y
  rw [h.length, Nat.card_eq_fintype_card]

/-- **A restriction's fibre**, counted by `Nat.card`. -/
theorem card_fibre {A B E : Type} [Finite A] [Finite B] [Finite E] (ι : A → B) (inj : Function.Injective ι)
    (f : A → E) : Nat.card {g : B → E // (fun a => g (ι a)) = f} = Nat.card E ^ (Nat.card B - Nat.card A) := by
  classical
  have := Fintype.ofFinite A
  have := Fintype.ofFinite B
  have := Fintype.ofFinite E
  simp only [Nat.card_eq_fintype_card]
  rw [Fintype.card_subtype]
  exact card_restrict ι inj f

/-- **An event of a restriction**, counted by `Nat.card`. -/
theorem card_restricted {A B E : Type} [Finite A] [Finite B] [Finite E] (ι : A → B) (inj : Function.Injective ι)
    (P : (A → E) → Prop) :
    Nat.card {g : B → E // P fun a => g (ι a)} = Nat.card E ^ (Nat.card B - Nat.card A) * Nat.card {f // P f} := by
  classical
  have := Fintype.ofFinite A
  have := Fintype.ofFinite B
  have := Fintype.ofFinite E
  simp only [Nat.card_eq_fintype_card]
  rw [Fintype.card_subtype, Fintype.card_subtype]
  exact card_filter_restrict ι inj P

end Constructions.FlockTyped
