module

public import Proofs.Constructions.FlockTyped.OpeningFold

/-! The honest weight through the opening's levels: the prover's front after its levels below the last carries the
weight its lane rounds, splits, samples and queries make, whatever it commits; and the list sums and products the
last weight reads. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

variable {F : Type} [Field F] [Extension F]

/-- The lane rounds' weight, the last splitting when asked. -/
def roundsW (split : Bool) : List (Wide F) → (ℕ → Wide F) → ℕ → Wide F
  | [], w => w
  | r :: rs, w => roundsW split rs (if split && rs.isEmpty then splitW (halveLow r w) else halveLow r w)

theorem rounds_weight (split : Bool) (rs : List (Wide F)) (f : Front F) :
    (f.rounds split rs).1.weight = roundsW split rs f.weight := by
  induction rs generalizing f with
  | nil => rfl
  | cons r rs ih =>
    rw [Front.rounds_cons, ih, roundsW]
    congr 1
    split_ifs <;> rfl

theorem roundsW_false (rs : List (Wide F)) (w : ℕ → Wide F) : roundsW false rs w = foldList rs w := by
  induction rs generalizing w with
  | nil => rfl
  | cons r rs ih => simp [roundsW, ih, foldList]

theorem roundsW_true (rs : List (Wide F)) (hr : rs ≠ []) (w : ℕ → Wide F) : roundsW true rs w = splitW (foldList rs w) := by
  induction rs generalizing w with
  | nil => exact absurd rfl hr
  | cons r rs ih =>
    cases rs with
    | nil => rfl
    | cons r' rs => simp only [roundsW, List.isEmpty_cons, Bool.and_false, Bool.false_eq_true, ↓reduceIte]; exact ih (by simp) _

variable (ω : ℕ → F) {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (low : F → ℕ)
  (pack : Word → F) (unpack : F → Word)

/-- What a level below the last does to the weight: its rounds and split, its samples, its queries. -/
def stepW (sch : List Level) (l : ℕ) (fc : FoldCoins F) (w : ℕ → Wide F) : ℕ → Wide F := fun i =>
  roundsW true fc.rounds w i + (fc.samples.map fun zb => Wide.ofE (eqList zb.1 i) * zb.2).sum +
    consistency ω (sch.getD l noLevel) (positions low (sch.getD l noLevel) fc.query.queries) fc.query.alpha i *
      fc.query.batch

omit [Extension F] in
theorem foldl_weight {α β : Type} (s : Front F × β → α → Front F × β)
    (g : α → ℕ → Wide F) (hs : ∀ x a, (s x a).1.weight = fun i => x.1.weight i + g a i) :
    ∀ (L : List α) x, (L.foldl s x).1.weight = fun i => x.1.weight i + (L.map fun a => g a i).sum
  | [], x => by simp
  | a :: L, x => by
    rw [List.foldl_cons, foldl_weight s g hs L, hs]
    funext i; simp [add_assoc]

theorem foldLevel_weight (sch : List Level) (l : ℕ) (tape : List Bool) (cm : Committed Digest) (f : Front F) (c : FoldCoins F) :
    (foldLevel ω node leaf low saltBits unpack sch l tape cm f c).1.1.weight = stepW ω low sch l c f.weight := by
  simp only [foldLevel, Front.tabled_eq, sample_eq, ask_eq]
  rw [Front.join, foldl_weight _ (fun zb i => Wide.ofE (eqList zb.1 i) * zb.2) (fun x a => rfl), rounds_weight]
  rfl

omit [Field F] [Extension F] in
theorem foldl_front {α γ : Type} (s : Front F × γ → α → Front F × γ) (t : α → (ℕ → Wide F) → ℕ → Wide F)
    (hs : ∀ x a, (s x a).1.weight = t a x.1.weight) :
    ∀ (L : List α) x, (L.foldl s x).1.weight = L.foldl (fun W a => t a W) x.1.weight
  | [], _ => rfl
  | a :: L, x => by rw [List.foldl_cons, foldl_front s t hs L, hs]; rfl

theorem openingLevels_weight (S : Constraints) (w : Witness S) (b : Batched F F S) (c : OpeningCoins F) :
    (openingLevels ω node leaf low saltBits pack unpack S w b c).1.weight =
      ((List.range ((schedule S.m).length - 1)).zip c.folds).foldl (fun W p => stepW ω low (schedule S.m) p.1 p.2 W)
        (fun y => Wide.ofE (if h : y < 2 ^ (S.m - 7) then b.basis[y] else 0) +
          Wide.ofE (eqList c.point y) * c.batch) := by
  simp only [openingLevels, prepareOpening, firstFront, initialFront, memo_fn, Front.tabled_eq, sample_eq]
  refine (foldl_front _ (fun (p : ℕ × FoldCoins F) W => stepW ω low (schedule S.m) p.1 p.2 W)
    (fun x a => ?_) _ _).trans rfl
  exact foldLevel_weight ω node leaf saltBits low unpack _ a.1 w.tape x.2.1 x.1 a.2

section lists
variable [CharP F 2]

/-! ## Lists, products and bits -/

omit [Field F] [CharP F 2] [Extension F] in
theorem foldl_tails {α : Type} (L : List (List α)) (a : List α) :
    L.foldl (fun acc l => acc ++ l.tail) a = a ++ (L.map List.tail).flatten := by
  induction L generalizing a with
  | nil => simp
  | cons l L ih => simp [ih]

omit [Field F] [CharP F 2] [Extension F] in
theorem foldl_cat {α : Type} (L₀ : List α) (h : L₀ ≠ []) (rest : List (List α)) :
    (L₀ :: rest).foldl (fun acc l => if acc.isEmpty then l else acc ++ l.tail) [] = L₀ ++ (rest.map List.tail).flatten := by
  have : ∀ (L : List (List α)) (a : List α), a ≠ [] →
      L.foldl (fun acc l => if acc.isEmpty then l else acc ++ l.tail) a = a ++ (L.map List.tail).flatten := by
    intro L
    induction L with
    | nil => simp
    | cons l L ih =>
      intro a ha
      rw [List.foldl_cons, show (if a.isEmpty = true then l else a ++ l.tail) = a ++ l.tail by simp [ha],
        ih _ (by simp [ha])]
      simp
  simpa using this rest L₀ h

theorem range_prod {R : Type} [CommMonoid R] (g : ℕ → R) (N : ℕ) : ((List.range N).map g).prod = ∏ i ∈ range N, g i := rfl

theorem foldl_range_mul {R : Type} [CommRing R] (g : ℕ → R) (N : ℕ) :
    (List.range N).foldl (fun acc t => acc * g t) 1 = ∏ t ∈ range N, g t := by
  rw [foldl_mul_eq, one_mul, range_prod]

theorem foldl_range_if {R : Type} [CommRing R] (P : ℕ → Prop) [DecidablePred P] (g : ℕ → R) (N : ℕ) :
    (List.range N).foldl (fun acc i => if P i then acc * g i else acc) 1 = ∏ i ∈ range N, if P i then g i else 1 := by
  rw [← foldl_range_mul]
  congr 1
  funext acc i
  split_ifs <;> simp

omit [Field F] [CharP F 2] [Extension F] in
theorem shift_bit (y j : ℕ) : ((y >>> j) % 2 = 1) ↔ y.testBit j = true := by
  rw [Nat.testBit, Nat.shiftRight_eq_div_pow]
  constructor
  · intro h; simp [Nat.one_and_eq_mod_two, h]
  · intro h; simpa [Nat.one_and_eq_mod_two, Nat.shiftRight_eq_div_pow] using h

theorem ofE_prod (s : Finset ℕ) (g : ℕ → F) : Wide.ofE (∏ i ∈ s, g i) = ∏ i ∈ s, Wide.ofE (g i) :=
  map_prod ofERing g s

end lists

end Constructions.FlockTyped
