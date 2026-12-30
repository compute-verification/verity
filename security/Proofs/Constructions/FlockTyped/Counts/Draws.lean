import constructions.Common.Count
import security.Definitions.Goals
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.Ring

/-! The draws of n coins and the counts of events over them, by Core's method: a false claim in and a true claim out
means some round's event happened (`sound_of_cover`, `flip`), and each event is counted over the draws of the coins it
reads (`hits_coin`, `hits_block`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity
open Constructions.Common (hits_map sum_two)

/-- Core's pattern: if every accepted run on a false statement is in a listed event, and each event is counted, the
accepted runs on a false statement number at most the sum of the counts. -/
theorem sound_of_cover {R S W J : Type} (runs : List R) (checks : List J) (relation : S → W → Prop)
    (statement : R → S) (accepts : R → Prop) (bad : J → R → Prop) (budget : J → Nat)
    (cover : ∀ r, accepts r → (¬ ∃ w, relation (statement r) w) → ∃ i ∈ checks, bad i r)
    (small : ∀ i ∈ checks, hits runs (bad i) ≤ budget i) :
    Security.Sound accepts statement (fun x => ¬ ∃ w, relation x w)
      (fun event => hits runs event ≤ (checks.map budget).sum) :=
  Nat.le_trans (hits.mono runs (fun r h => cover r h.1 h.2)) (hits.union runs checks bad budget small)

/-- A false start and a true end flip at some step. -/
theorem flip (P : ℕ → Prop) : ∀ n, ¬ P 0 → P n → ∃ i < n, ¬ P i ∧ P (i + 1)
  | 0, h0, hn => absurd hn h0
  | n + 1, h0, hn => by
    by_cases h : P n
    · obtain ⟨i, hi, a, b⟩ := flip P n h0 h
      exact ⟨i, by omega, a, b⟩
    · exact ⟨n, by omega, h, hn⟩

variable {E : Type}

/-- Every n coins with values from `elements`, the first coin outermost. -/
def draws (elements : List E) : (n : ℕ) → List (Fin n → E)
  | 0 => [Fin.elim0]
  | n + 1 => elements.flatMap fun e => (draws elements n).map fun t => Fin.cons e t

theorem length_draws (elements : List E) : ∀ n, (draws elements n).length = elements.length ^ n
  | 0 => rfl
  | n + 1 => by
    simp only [draws, List.length_flatMap, List.length_map, length_draws elements n, sum_const, pow_succ,
      Nat.mul_comm]

theorem sum_hits_const {X Y : Type} (L : List X) (D : List Y) (P : X → Prop) :
    (L.map fun e => hits D fun _ => P e).sum = hits L P * D.length := by
  rw [sum_two P _ D.length 0 L (fun e _ h => hits.all D fun _ _ => h) fun e _ h => hits.zero D fun _ _ => h]
  simp

/-- **Counting one coin.** If Q r reads only the coins before i and holds at no more than b values of a coin, the
draws whose coin i is such a value number at most b·|elements|^(n−1). -/
theorem hits_coin (elements : List E) (b : ℕ) : ∀ (n : ℕ) (i : Fin n) (Q : (Fin n → E) → E → Prop),
    (∀ r r', (∀ j : Fin n, j.val < i.val → r j = r' j) → Q r = Q r') → (∀ r, hits elements (Q r) ≤ b) →
    hits (draws elements n) (fun r => Q r (r i)) ≤ b * elements.length ^ (n - 1)
  | n + 1, ⟨0, _⟩, Q, dep, few => by
    rcases elements with _ | ⟨e₀, es⟩
    · simp [draws, hits]
    · have same : ∀ r, Q r = Q fun _ => e₀ := fun r => dep r _ fun j hj => absurd hj (Nat.not_lt_zero _)
      rw [draws, hits.flatMap, Nat.add_sub_cancel]
      have each : ∀ e, hits ((draws (e₀ :: es) n).map fun t => Fin.cons e t) (fun r => Q r (r ⟨0, by omega⟩)) =
          hits (draws (e₀ :: es) n) fun _ => Q (fun _ => e₀) e := by
        intro e; rw [hits_map]; congr 1; funext t; rw [same]; rfl
      simp only [each, sum_hits_const, length_draws]
      exact Nat.mul_le_mul_right _ (few _)
  | n + 1, ⟨i + 1, hi⟩, Q, dep, few => by
    rw [draws, hits.flatMap]
    have each : ∀ e, hits ((draws elements n).map fun t => Fin.cons e t) (fun r => Q r (r ⟨i + 1, hi⟩)) ≤
        b * elements.length ^ (n - 1) := by
      intro e
      rw [hits_map]
      exact hits_coin elements b n ⟨i, by omega⟩ (fun t => Q (Fin.cons e t))
        (fun t t' agree => dep _ _ fun j hj => by
          cases j using Fin.cases with
          | zero => rfl
          | succ j => exact agree j (by simp at hj; omega))
        (fun t => few _)
    refine Nat.le_trans (sum_le _ fun e _ => each e) ?_
    rw [sum_const]
    obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
    exact Nat.le_of_eq (by simp [pow_succ]; ring)

/-- **Coordinates of a draw.** An event that reads only the k coordinates of the draw from a on holds on as many of
the draws of n coins as it does of the draws of k, times |elements|^(n−k) for the coordinates it does not read. -/
theorem hits_block (elements : List E) : ∀ (n a k : ℕ) (h : a + k ≤ n) (P : (Fin k → E) → Prop),
    hits (draws elements n) (fun r => P fun j => r ⟨a + j.val, by omega⟩) ≤
      hits (draws elements k) P * elements.length ^ (n - k)
  | 0, a, k, h, P => by
    obtain ⟨rfl, rfl⟩ : a = 0 ∧ k = 0 := by omega
    exact Nat.le_of_eq (by rw [Nat.pow_zero, Nat.mul_one]; congr 1; funext r; exact congrArg P (funext fun j => j.elim0))
  | n + 1, a + 1, k, h, P => by
    have shift : ∀ (e : E) (t : Fin n → E), (fun j : Fin k => (Fin.cons e t : Fin (n + 1) → E) ⟨a + 1 + j.val, by omega⟩) =
        fun j => t ⟨a + j.val, by omega⟩ := fun e t => funext fun j => by
      rw [show (⟨a + 1 + j.val, _⟩ : Fin (n + 1)) = Fin.succ ⟨a + j.val, by omega⟩ from Fin.ext (by simp; omega),
        Fin.cons_succ]
    rw [draws, hits.flatMap]
    refine Nat.le_trans (sum_le (g := fun _ => hits (draws elements k) P * elements.length ^ (n - k)) _
      fun e _ => ?_) (Nat.le_of_eq ?_)
    swap
    · rw [Verity.sum_const, show n + 1 - k = n - k + 1 by omega, pow_succ]; ring
    rw [hits_map]
    simp only [shift]
    exact hits_block elements n a k (by omega) P
  | n + 1, 0, 0, h, P => by
    have one : ∀ r : Fin (n + 1) → E, (fun j : Fin 0 => r ⟨0 + j.val, by omega⟩) = Fin.elim0 := fun r =>
      funext fun j => j.elim0
    simp only [one]
    by_cases p : P Fin.elim0
    · rw [hits.all _ fun _ _ => p, length_draws]; simp [draws, hits, p]
    · rw [hits.zero _ fun _ _ => p]; exact Nat.zero_le _
  | n + 1, 0, k + 1, h, P => by
    have head : ∀ (e : E) (t : Fin n → E), (fun j : Fin (k + 1) => (Fin.cons e t : Fin (n + 1) → E) ⟨0 + j.val, by omega⟩) =
        Fin.cons e fun j : Fin k => t ⟨0 + j.val, by omega⟩ := fun e t => funext fun j => by
      cases j using Fin.cases with
      | zero => rfl
      | succ j =>
        rw [Fin.cons_succ, show (⟨0 + (j.succ : Fin (k + 1)).val, _⟩ : Fin (n + 1)) = Fin.succ ⟨0 + j.val, by omega⟩ from
          Fin.ext (by simp), Fin.cons_succ]
    rw [draws, hits.flatMap, draws, hits.flatMap, ← List.sum_map_mul_right]
    refine sum_le _ fun e _ => ?_
    rw [hits_map, hits_map]
    simp only [head, show n + 1 - (k + 1) = n - k by omega]
    exact hits_block elements n 0 k (by omega) fun s => P (Fin.cons e s)

end Constructions.FlockTyped
