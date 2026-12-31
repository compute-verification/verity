module

public import constructions.Common.Count
public import Mathlib.Data.List.Dedup
public import Mathlib.Tactic.Set
public import Mathlib.Tactic.Ring

/-! The plurality row of one cell, a count over any runs that each show a list of rows there: the row the fewest runs
contradict (`plurality`) is contradicted by u runs with u² at most the ordered pairs of runs that show two different
rows (`plurality_sq`). No assumption. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Common

section plurality
variable {A R : Type} (shows : A → List R)

/-- The runs that show a row other than r. -/
noncomputable def contradicting (runs : List A) (r : R) : Nat := hits runs fun a => ∃ r' ∈ shows a, r' ≠ r

/-- The ordered pairs of runs, a run with itself among them, that show two different rows. -/
noncomputable def clashes (runs : List A) : Nat :=
  hits (Transfer.pairs runs runs) fun p => ∃ r ∈ shows p.1, ∃ r' ∈ shows p.2, r ≠ r'

/-- The candidate of least u, the first such from d on. -/
def fewest (u : R → Nat) : R → List R → R
  | d, [] => d
  | d, r :: rs => fewest u (if u r < u d then r else d) rs

theorem fewest_le (u : R → Nat) : ∀ (d : R) (rs : List R) (a : R), a = d ∨ a ∈ rs → u (fewest u d rs) ≤ u a
  | d, [], a, h => by
    rcases h with rfl | h
    · exact Nat.le_refl _
    · exact absurd h List.not_mem_nil
  | d, r :: rs, a, h => by
    have ih := fewest_le u (if u r < u d then r else d) rs
    have pick : u (if u r < u d then r else d) ≤ u r ∧ u (if u r < u d then r else d) ≤ u d := by
      by_cases lt : u r < u d <;> simp only [lt, ite_true, ite_false] <;> omega
    rcases h with rfl | h
    · exact Nat.le_trans (ih _ (Or.inl rfl)) pick.2
    · rcases List.mem_cons.mp h with rfl | h
      · exact Nat.le_trans (ih _ (Or.inl rfl)) pick.1
      · exact ih a (Or.inr h)

/-- **The plurality row**: of the rows the runs show, the one the fewest runs contradict; d where they show none. -/
noncomputable def plurality (runs : List A) (d : R) : R := fewest (contradicting shows runs) d (runs.flatMap shows)

private theorem sum_ge (E : A → Prop) (f : A → Nat) (u : Nat) :
    ∀ l : List A, (∀ a ∈ l, E a → u ≤ f a) → hits l E * u ≤ (l.map f).sum
  | [], _ => by simp [hits]
  | a :: l, each => by
    have ih := sum_ge E f u l fun b m => each b (List.mem_cons_of_mem _ m)
    rw [hits.cons, List.map_cons, List.sum_cons, Nat.add_mul]
    by_cases e : E a
    · have one : hits [a] E = 1 := by simp [hits, e]
      have := each a List.mem_cons_self e
      rw [one]; omega
    · have zero : hits [a] E = 0 := by simp [hits, e]
      rw [zero]; omega

/-- **The plurality bound**: the runs that contradict the plurality row number u with u² at most the ordered pairs of
    runs that show two different rows. Each run that contradicts it shows some row r, and clashes with every run that
    shows a row other than r, at least u runs since the plurality is contradicted by the fewest. -/
theorem plurality_sq (runs : List A) (d : R) :
    contradicting shows runs (plurality shows runs d) ^ 2 ≤ clashes shows runs := by
  set u := contradicting shows runs (plurality shows runs d)
  unfold clashes Transfer.pairs
  rw [hits.rows, Nat.pow_two]
  refine sum_ge (fun a => ∃ r' ∈ shows a, r' ≠ plurality shows runs d) _ u runs fun a mem ⟨r, hr, _⟩ => ?_
  have least : u ≤ contradicting shows runs r :=
    fewest_le (contradicting shows runs) d _ r (Or.inr (List.mem_flatMap.mpr ⟨a, mem, hr⟩))
  refine least.trans (hits.mono_mem runs fun b _ ⟨r', hr', ne⟩ => ⟨r, hr, r', hr', fun eq => ne eq.symm⟩)

end plurality

/-! ## Over classes and positions -/

section classes
variable {A R X : Type} [DecidableEq X] (cls : A → X) (shows : A → Nat → List R) (n Q : Nat)
  (d : R)

/-- The runs of class x. -/
def classOf (runs : List A) (x : X) : List A := runs.filter fun a => cls a = x

/-- The classes the runs fall in, each once. -/
def classes (runs : List A) : List X := (runs.map cls).dedup

theorem hits_filter (l : List A) (p : A → Prop) [DecidablePred p] (G : A → Prop) :
    hits (l.filter fun a => decide (p a)) G = hits l fun a => p a ∧ G a := by
  unfold hits; rw [List.countP_filter]; congr 1; funext a; by_cases p a <;> by_cases G a <;> simp [*]

private theorem sum_ite_eq (y : X) (k : Nat) : ∀ D : List X, D.Nodup → y ∈ D →
    (D.map fun x => if y = x then k else 0).sum = k
  | [], _, mem => absurd mem List.not_mem_nil
  | x :: D, nd, mem => by
    obtain ⟨out, nd'⟩ := List.nodup_cons.mp nd
    rw [List.map_cons, List.sum_cons]
    by_cases h : y = x
    · subst h
      rw [sum_zero D _ fun z hz => by simp only [ite_eq_right_iff]; rintro rfl; exact absurd hz out]
      simp
    · rw [sum_ite_eq y k D nd' (by simpa [h] using mem)]
      simp [h]

/-- **Counting by classes**: over a list of classes without repeats that holds every run's, the runs of an event
    number its runs of each class, summed. -/
theorem sum_by_class (G : A → Prop) (D : List X) (nd : D.Nodup) :
    ∀ runs : List A, (∀ a ∈ runs, cls a ∈ D) → (D.map fun x => hits runs fun a => cls a = x ∧ G a).sum = hits runs G
  | [], _ => sum_zero D _ fun _ _ => rfl
  | a :: runs, cover => by
    have ih := sum_by_class G D nd runs fun b m => cover b (List.mem_cons_of_mem _ m)
    have step : ∀ x, (hits (a :: runs) fun b => cls b = x ∧ G b) =
        (if cls a = x then hits [a] G else 0) + hits runs fun b => cls b = x ∧ G b := fun x => by
      rw [hits.cons]
      by_cases h : cls a = x
      · subst h; by_cases g : G a <;> simp [hits, g]
      · simp [hits, h]
    simp only [step, sum_add]
    rw [ih, sum_ite_eq (cls a) _ D nd (cover a List.mem_cons_self), ← hits.cons]

theorem classes_nodup (runs : List A) : (classes cls runs).Nodup := List.nodup_dedup _

theorem mem_classes (runs : List A) (a : A) (mem : a ∈ runs) : cls a ∈ classes cls runs :=
  List.mem_dedup.mpr (List.mem_map_of_mem mem)

/-- Pairs of runs of two filters are the pairs of runs where both hold. -/
theorem hits_pairs_filter (l m : List A) (p q : A → Prop) [DecidablePred p] [DecidablePred q] (E : A × A → Prop) :
    hits (Transfer.pairs (l.filter fun a => decide (p a)) (m.filter fun b => decide (q b))) E =
      hits (Transfer.pairs l m) fun w => p w.1 ∧ q w.2 ∧ E w := by
  unfold Transfer.pairs
  rw [hits.rows, hits.rows, sum_filter]
  refine congrArg List.sum (List.map_congr_left fun a _ => ?_)
  by_cases h : p a
  · simp only [h, decide_true, ite_true, hits_filter, true_and]
  · simp only [h, decide_false, Bool.false_eq_true, ite_false]
    exact (hits.zero _ fun _ _ e => by simp_all).symm

/-- The pairs of runs of one class, over the classes, are the pairs of runs of one class. -/
theorem sum_pairs_by_class (runs : List A) (E : A × A → Prop) :
    ((classes cls runs).map fun x => hits (Transfer.pairs (classOf cls runs x) (classOf cls runs x)) E).sum =
      hits (Transfer.pairs runs runs) fun w => cls w.1 = cls w.2 ∧ E w := by
  simp only [classOf, hits_pairs_filter]
  calc ((classes cls runs).map fun x => hits (Transfer.pairs runs runs) fun w => cls w.1 = x ∧ cls w.2 = x ∧ E w).sum
      = ((classes cls runs).map fun x => hits (Transfer.pairs runs runs) fun w =>
          cls w.1 = x ∧ (cls w.2 = cls w.1 ∧ E w)).sum :=
        congrArg List.sum (List.map_congr_left fun x _ => hits_congr _ fun w _ =>
          ⟨fun ⟨h₁, h₂, h⟩ => ⟨h₁, h₂.trans h₁.symm, h⟩, fun ⟨h₁, h₂, h⟩ => ⟨h₁, h₂.trans h₁, h⟩⟩)
    _ = hits (Transfer.pairs runs runs) fun w => cls w.2 = cls w.1 ∧ E w :=
        sum_by_class (fun w : A × A => cls w.1) _ (classes cls runs) (classes_nodup cls runs) _ fun w m =>
          mem_classes cls runs w.1 ((mem_pairs (xs := runs) (ys := runs)).mp m).1
    _ = _ := hits_congr _ fun w _ => ⟨fun ⟨e, h⟩ => ⟨e.symm, h⟩, fun ⟨e, h⟩ => ⟨e.symm, h⟩⟩

private theorem sum_le_hits {B : Type} (f : B → Nat) (G : B → Prop) (c : Nat) :
    ∀ P : List B, (∀ p ∈ P, f p ≤ c) → (∀ p ∈ P, ¬G p → f p = 0) → (P.map f).sum ≤ hits P G * c
  | [], _, _ => by simp [hits]
  | p :: P, le, zero => by
    have ih := sum_le_hits f G c P (fun b m => le b (List.mem_cons_of_mem _ m))
      (fun b m => zero b (List.mem_cons_of_mem _ m))
    rw [List.map_cons, List.sum_cons, hits.cons, Nat.add_mul]
    by_cases g : G p
    · have one : hits [p] G = 1 := by simp [hits, g]
      have := le p List.mem_cons_self
      rw [one]; omega
    · have zero' : hits [p] G = 0 := by simp [hits, g]
      rw [zero p List.mem_cons_self g, zero']; omega

/-- The words of each class: at each position, the plurality row of the class's runs. -/
noncomputable def classWords (runs : List A) (x : X) (q : Nat) : R := plurality (fun a => shows a q) (classOf cls runs x) d

/-- A run off its class's words: at a position below n it shows a row other than its class's word there. -/
def OffWords (runs : List A) (a : A) : Prop := ∃ q < n, ∃ r ∈ shows a q, r ≠ classWords cls shows d runs (cls a) q

/-- Two runs clash at a position below n: they show two different rows there. -/
def ClashBelow (w : A × A) : Prop := ∃ q < n, ∃ r ∈ shows w.1 q, ∃ r' ∈ shows w.2 q, r ≠ r'

/-- **The plurality bound over classes and positions**: where each run shows rows at at most Q positions below n, the
    runs off their class's words number u with u² at most the classes' number, times n, times Q, times the pairs of
    runs of one class that clash at a position below n. Cauchy–Schwarz over the classes and over the positions, with
    `plurality_sq` at each class and position. -/
theorem classWords_sq (runs : List A) (few : ∀ a ∈ runs, hits (List.range n) (fun q => shows a q ≠ []) ≤ Q) :
    hits runs (OffWords cls shows n d runs) ^ 2 ≤ (classes cls runs).length * n * Q *
      hits (Transfer.pairs runs runs) fun w => cls w.1 = cls w.2 ∧ ClashBelow shows n w := by
  set D := classes cls runs
  set off := OffWords cls shows n d runs
  have total : hits runs off = (D.map fun x => hits (classOf cls runs x) off).sum := by
    simp only [classOf, hits_filter]
    exact (sum_by_class cls off D (classes_nodup cls runs) runs fun a m => mem_classes cls runs a m).symm
  have each : ∀ x ∈ D, hits (classOf cls runs x) off ^ 2 ≤
      n * Q * hits (Transfer.pairs (classOf cls runs x) (classOf cls runs x)) (ClashBelow shows n) := by
    intro x _
    set K := classOf cls runs x
    set u := fun q => contradicting (fun a => shows a q) K (classWords cls shows d runs x q)
    have le : hits K off ≤ ((List.range n).map u).sum := by
      refine (hits.mono_mem K fun a m h => ?_).trans (hits.union K (List.range n) _ u fun _ _ => le_refl _)
      obtain ⟨q, hq, r, hr, ne⟩ := h
      have : cls a = x := by simpa [K, classOf] using (List.mem_filter.mp m).2
      exact ⟨q, List.mem_range.mpr hq, r, hr, this ▸ ne⟩
    have cs := sum_mul_sum_le (List.range n) u
    rw [List.length_range] at cs
    have sq : ((List.range n).map fun q => u q * u q).sum ≤
        ((List.range n).map fun q => clashes (fun a => shows a q) K).sum :=
      sum_le _ fun q _ => by rw [← Nat.pow_two]; exact plurality_sq _ K d
    have swap : ((List.range n).map fun q => clashes (fun a => shows a q) K).sum =
        ((Transfer.pairs K K).map fun w => hits (List.range n) fun q =>
          ∃ r ∈ shows w.1 q, ∃ r' ∈ shows w.2 q, r ≠ r').sum := by
      unfold clashes
      exact (hits.rows (List.range n) (Transfer.pairs K K) fun x =>
        ∃ r ∈ shows x.2.1 x.1, ∃ r' ∈ shows x.2.2 x.1, r ≠ r').symm.trans (hits.columns _ _ _)
    have per : ((Transfer.pairs K K).map fun w => hits (List.range n) fun q =>
        ∃ r ∈ shows w.1 q, ∃ r' ∈ shows w.2 q, r ≠ r').sum ≤ hits (Transfer.pairs K K) (ClashBelow shows n) * Q := by
      refine sum_le_hits _ _ Q _ (fun w m => ?_) (fun w _ no => hits.zero _ fun q hq ⟨r, hr, r', hr', ne⟩ =>
        no ⟨q, List.mem_range.mp hq, r, hr, r', hr', ne⟩)
      have : w.1 ∈ runs := (List.mem_filter.mp ((mem_pairs (xs := K) (ys := K)).mp m).1).1
      refine (hits.mono_mem _ fun q _ ⟨r, hr, _⟩ => ?_).trans (few _ this)
      exact List.ne_nil_of_mem hr
    rw [Nat.pow_two]
    calc hits K off * hits K off ≤ ((List.range n).map u).sum * ((List.range n).map u).sum := Nat.mul_le_mul le le
      _ ≤ n * ((List.range n).map fun q => u q * u q).sum := cs
      _ ≤ n * (hits (Transfer.pairs K K) (ClashBelow shows n) * Q) :=
          Nat.mul_le_mul_left _ (sq.trans (swap ▸ per))
      _ = n * Q * hits (Transfer.pairs K K) (ClashBelow shows n) := by ring
  have cs := sum_mul_sum_le D fun x => hits (classOf cls runs x) off
  rw [total, Nat.pow_two, ← sum_pairs_by_class cls runs (ClashBelow shows n), Nat.mul_assoc, Nat.mul_assoc]
  refine cs.trans (Nat.mul_le_mul_left _ ?_)
  rw [← Nat.mul_assoc, ← sum_mul]
  exact sum_le _ fun x m => by rw [← Nat.pow_two]; exact each x m

end classes

end Constructions.FlockTyped
