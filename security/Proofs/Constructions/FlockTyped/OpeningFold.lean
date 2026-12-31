module

public import Proofs.Constructions.FlockTyped.OpeningAsk

/-! The weights of the opening's prover, folded: a weight folded at a list of lane coins (`foldList`), split
(`splitW`), and carried through the levels that remain (`pipe`), with the closed forms the last weight reads: through
the levels a split costs its head coin's `cff`, and a weight of product form folds factor by factor. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

variable {F : Type} [Field F] [Extension F]

/-- A weight folded at the coins, the lowest bit first. -/
def foldList : List (Wide F) → (ℕ → Wide F) → ℕ → Wide F
  | [], v => v
  | r :: rs, v => foldList rs (halveLow r v)

/-- The split's weight: w on a number's first word and u·w on its second. -/
def splitW (w : ℕ → Wide F) : ℕ → Wide F := fun i => if i % 2 = 0 then w (i / 2) else Wide.u * w (i / 2)

/-- A weight carried through levels: each but the last folds its coins and splits, the last folds its coins. -/
def pipe : List (List (Wide F)) → (ℕ → Wide F) → ℕ → Wide F
  | [], w => w
  | [rs], w => foldList rs w
  | rs :: r :: rest, w => pipe (r :: rest) (splitW (foldList rs w))

/-- A factor folded at the coin r. -/
def foldFactor (φ : Bool → Wide F) (r : Wide F) : Wide F := φ false + r * (φ true + φ false)


theorem foldList_append (a b : List (Wide F)) (v : ℕ → Wide F) : foldList (a ++ b) v = foldList b (foldList a v) := by
  induction a generalizing v with
  | nil => rfl
  | cons r a ih => exact ih _

theorem foldList_eq (rs : List (Wide F)) (v : ℕ → Wide F) :
    foldList rs v = foldLow rs.length (fun i => rs.getD i.val 0) v := by
  induction rs generalizing v with
  | nil => rfl
  | cons r rs ih => simp only [foldList, ih, List.length_cons, foldLow]; rfl

variable [CharP F 2]

/-- A weight of product form: factor i read at bit i. -/
def prodF (φ : ℕ → Bool → Wide F) (N : ℕ) (x : ℕ) : Wide F := ∏ i ∈ range N, φ i (x.testBit i)

theorem foldList_add (rs : List (Wide F)) (v w : ℕ → Wide F) :
    foldList rs (fun i => v i + w i) = fun i => foldList rs v i + foldList rs w i := by
  induction rs generalizing v w with
  | nil => rfl
  | cons r rs ih =>
    simp only [foldList]
    rw [← ih]
    congr 1; funext i; simp only [halveLow]; ring

theorem foldList_smul (rs : List (Wide F)) (c : Wide F) (v : ℕ → Wide F) :
    foldList rs (fun i => c * v i) = fun i => c * foldList rs v i := by
  induction rs generalizing v with
  | nil => rfl
  | cons r rs ih =>
    simp only [foldList]
    rw [← ih]
    congr 1; funext i; simp only [halveLow]; ring

theorem foldList_sum {α : Type} (rs : List (Wide F)) (l : List α) (g : α → ℕ → Wide F) :
    foldList rs (fun i => (l.map fun a => g a i).sum) = fun i => (l.map fun a => foldList rs (g a) i).sum := by
  induction l with
  | nil =>
    simp only [List.map_nil, List.sum_nil]
    have := foldList_smul rs 0 (fun _ => 0)
    simpa using this
  | cons a l ih => simp only [List.map_cons, List.sum_cons]; rw [foldList_add, ih]

theorem splitW_add (v w : ℕ → Wide F) : splitW (fun i => v i + w i) = fun i => splitW v i + splitW w i := by
  funext i; simp only [splitW]; split_ifs <;> ring

theorem splitW_smul (c : Wide F) (v : ℕ → Wide F) : splitW (fun i => c * v i) = fun i => c * splitW v i := by
  funext i; simp only [splitW]; split_ifs <;> ring

/-- A split bit folded at its coin: the weight times `cff`. -/
theorem halve_splitW (h : Wide F) (v : ℕ → Wide F) : halveLow h (splitW v) = fun i => cff h * v i := by
  funext i
  have h0 : 2 * i % 2 = 0 := by omega
  have h1 : (2 * i + 1) % 2 = 1 := by omega
  simp only [halveLow, splitW, cff, h0, h1, ↓reduceIte, one_ne_zero, show 2 * i / 2 = i by omega,
    show (2 * i + 1) / 2 = i by omega]
  ring

theorem pipe_add : ∀ (L : List (List (Wide F))) (v w : ℕ → Wide F),
    pipe L (fun i => v i + w i) = fun i => pipe L v i + pipe L w i
  | [], _, _ => rfl
  | [rs], v, w => foldList_add rs v w
  | rs :: r :: rest, v, w => by simp only [pipe]; rw [foldList_add, splitW_add, pipe_add]

theorem pipe_smul : ∀ (L : List (List (Wide F))) (c : Wide F) (v : ℕ → Wide F),
    pipe L (fun i => c * v i) = fun i => c * pipe L v i
  | [], _, _ => rfl
  | [rs], c, v => foldList_smul rs c v
  | rs :: r :: rest, c, v => by simp only [pipe]; rw [foldList_smul, splitW_smul, pipe_smul]

theorem pipe_cons_cons (rs₀ t : List (Wide F)) (h : Wide F) (rest : List (List (Wide F))) (w : ℕ → Wide F) :
    pipe (rs₀ :: (h :: t) :: rest) w = fun y => cff h * pipe ((rs₀ ++ t) :: rest) w y := by
  cases rest with
  | nil => simp only [pipe, foldList, halve_splitW, foldList_smul, foldList_append]
  | cons r rest => simp only [pipe, foldList, halve_splitW, foldList_smul, splitW_smul, pipe_smul, foldList_append]

/-- **Through the levels**: each split costs its head coin's `cff`, and the rest of the coins fold in order. -/
theorem pipe_closed (more : List (List (Wide F))) (hm : ∀ l ∈ more, l ≠ []) (rs₀ : List (Wide F))
    (w : ℕ → Wide F) (y : ℕ) :
    pipe (rs₀ :: more) w y = (more.map fun l => cff (l.headD 0)).prod * foldList (rs₀ ++ (more.map List.tail).flatten) w y := by
  induction more generalizing rs₀ with
  | nil => simp [pipe]
  | cons l more ih =>
    obtain ⟨h, t, rfl⟩ : ∃ h t, l = h :: t := List.exists_cons_of_ne_nil (hm l (by simp))
    rw [pipe_cons_cons]
    simp only
    rw [ih (fun l hl => hm l (by simp [hl]))]
    simp only [List.map_cons, List.prod_cons, List.headD_cons, List.tail_cons, List.flatten_cons, List.append_assoc]
    ring

/-! ## Weights of product form -/

theorem halve_prodF (φ : ℕ → Bool → Wide F) (N : ℕ) (r : Wide F) :
    halveLow r (prodF φ (N + 1)) = fun i => foldFactor (φ 0) r * prodF (fun j => φ (j + 1)) N i := by
  funext i
  have t0 : ∀ j, (2 * i).testBit (j + 1) = i.testBit j := fun j => by
    rw [Nat.testBit_succ, show 2 * i / 2 = i by omega]
  have t1 : ∀ j, (2 * i + 1).testBit (j + 1) = i.testBit j := fun j => by
    rw [Nat.testBit_succ, show (2 * i + 1) / 2 = i by omega]
  have b0 : (2 * i).testBit 0 = false := by simp [Nat.testBit_zero]
  have b1 : (2 * i + 1).testBit 0 = true := by simp [Nat.testBit_zero]
  simp only [halveLow, prodF, prod_range_succ', t0, t1, b0, b1, foldFactor]
  ring

/-- **A product form folded**: each coin folds its factor, and the factors past the coins stay. -/
theorem foldList_prodF (rs : List (Wide F)) (φ : ℕ → Bool → Wide F) (N : ℕ) (hN : rs.length ≤ N) :
    foldList rs (prodF φ N) = fun y => (∏ t ∈ range rs.length, foldFactor (φ t) (rs.getD t 0)) *
      prodF (fun j => φ (rs.length + j)) (N - rs.length) y := by
  induction rs generalizing φ N with
  | nil => funext y; simp [foldList]
  | cons r rs ih =>
    obtain ⟨N, rfl⟩ : ∃ k, N = k + 1 := ⟨N - 1, by simp at hN; omega⟩
    simp only [foldList, halve_prodF, foldList_smul]
    rw [ih _ _ (by simpa using hN)]
    funext y
    simp only [List.length_cons, prod_range_succ', List.getD_cons_succ, List.getD_cons_zero,
      show N + 1 - (rs.length + 1) = N - rs.length by omega, show ∀ j, rs.length + j + 1 = rs.length + 1 + j from
        fun j => by omega]
    ring

/-! ## The last word's bits -/

/-- Folded at y's bits, the lowest first, a weight's entry 0 is its entry y. -/
theorem foldList_bits (ext : ℕ) : ∀ (y : ℕ) (v : ℕ → Wide F), y < 2 ^ ext → foldList ((List.range ext).map fun j => if (y >>> j) % 2 = 1 then (1 : Wide F) else 0) v 0 = v y := by
  induction ext with
  | zero => intro y v hy; simp at hy; subst hy; rfl
  | succ ext ih =>
    intro y v hy
    have hmap : ((List.range (ext + 1)).map fun j => if (y >>> j) % 2 = 1 then (1 : Wide F) else 0) =
        (if y % 2 = 1 then (1 : Wide F) else 0) ::
          (List.range ext).map fun j => if ((y / 2) >>> j) % 2 = 1 then (1 : Wide F) else 0 := by
      simp only [List.range_succ_eq_map, List.map_cons, List.map_map, Nat.shiftRight_zero]
      congr 2
      funext j
      simp only [Function.comp, Nat.shiftRight_eq_div_pow, Nat.div_div_eq_div_mul, pow_succ]
      rw [mul_comm (2 ^ j)]
    rw [hmap, foldList, ih (y / 2) _ (by rw [pow_succ] at hy; omega)]
    simp only [halveLow]
    rcases Nat.mod_two_eq_zero_or_one y with h | h
    · simp only [h, zero_ne_one, ↓reduceIte, zero_mul, add_zero]; congr 1; omega
    · simp only [h, ↓reduceIte, one_mul]
      rw [show 2 * (y / 2) + 1 = y by omega]
      linear_combination v (2 * (y / 2)) * wide_two (F := F)

end Constructions.FlockTyped
