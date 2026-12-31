module

public import Proofs.Constructions.FlockTyped.MaskedPrefixRows
import security.Proofs.Transfer.Finite

/-! One comparison pool per cap of the two masked repetitions. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

private theorem sum_events {I C : Type} (cs : List C) (indices : List I)
    (event : I → C → Prop) (cost : I → ℝ)
    (each : ∀ i, (hits cs (event i) : ℝ) ≤ cost i * cs.length) :
    (hits cs (fun c => ∃ i ∈ indices, event i c) : ℝ) ≤ (indices.map cost).sum * cs.length := by
  refine (Nat.cast_le.mpr (hits.union cs indices event (fun i => hits cs (event i))
    (fun _ _ => le_rfl))).trans ?_
  induction indices with
  | nil => simp
  | cons i is ih =>
    simp only [List.map_cons, List.sum_cons, Nat.cast_add, add_mul]
    exact add_le_add (each i) ih

private theorem rate_bound {X Y : Type} (xs : List X) (ys : List Y) (nonempty : ys ≠ [])
    (a b : ℕ) (r : ℝ)
    (bound : (a : ℝ) * ys.length ≤ r * (Transfer.pairs xs ys).length + b) (many : xs ≠ []) :
    (a : ℝ) ≤ (r + b / (Transfer.pairs xs ys).length) * xs.length := by
  have hx : (0 : ℝ) < xs.length := by exact_mod_cast List.length_pos_iff.mpr many
  have hy : (0 : ℝ) < ys.length := by exact_mod_cast List.length_pos_iff.mpr nonempty
  apply (mul_le_mul_iff_left₀ hy).mp
  refine bound.trans_eq ?_
  rw [Transfer.pairs_length, Nat.cast_mul, mul_assoc, add_mul, div_mul_cancel₀ _ (by positivity)]

variable {F Digest : Type} [DecidableEq Digest] [OfNat F 0] {S : Constraints}
  (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : ℕ)

/-- The probability of finding a collision at one cap. The split is
chosen before the prover and must reproduce the actual session draws.
Reruns share exactly the challenges through the cap. -/
def IsRowCollisionRate (cs : List (MaskedSessionCoins F S))
    (entries : Strategy → MaskedSessionCoins F S → List (Entry Digest))
    (second : Bool) (l : ℕ) (rate : Strategy → ℕ → ℝ) : Prop :=
  let lv := (hiddenSchedule S.m).getD (l + 1) noLevel
  ∃ (P : Type) (Q : Type) (xs : List P) (ys : List Q) (join : P → Q → MaskedSessionCoins F S)
    (read : MaskedSessionCoins F S → P),
    Splits cs xs ys join ∧ (∀ x ∈ xs, ∀ y, read (join x y) = x) ∧
    (∀ a b, read a = read b ↔ sameSessionPrefix second l a b) ∧
    ∀ σ n, let trials := Transfer.pairs cs (seqs ys n)
    rate σ n = (hits trials (fun t =>
      let pool := t.2.flatMap fun y => entries σ (join (read t.1) y)
      (findRowCollision node leaf saltBits lv (2 ^ lv.lanes) (l + 1) pool (entries σ t.1)).isSome) : ℝ) /
      trials.length

/-- Each later word in both repetitions has a comparison pool fixed
by its prefix. The fraction of sessions with any disagreement is at
most the sum of the missing-position and collision rates. The rerun
counts may vary with the sizes of the words. -/
theorem masked_later_bound [Add F] [Mul F] [OfNat F 1]
    {Op : Nat → Type} {Blind : Type} {w : Nat}
    (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (D : CircuitDescription Op) (commit : Commitment Blind w)
    (constraints : DecidedStatement D commit → Constraints)
    (s : DecidedStatement D commit) (d : MaskedSessionResponse Digest F (constraints s))
    (shape : (maskedSessionPhase coin bits digest width (constraints s)).Shaped d)
    (low : F → ℕ) (elements : List F) (many : everyMaskedSession elements (constraints s) ≠ []) :
    let S := constraints s
    let cs := everyMaskedSession elements S
    let I := Bool × Fin (levelsAt S.m - 1)
    let caps := Transfer.pairs [false, true] (List.finRange (levelsAt S.m - 1))
    let level := fun i : I => (hiddenSchedule S.m).getD (i.2.val + 1) noLevel
    let run := maskedRunResponse coin bits digest width D commit constraints s
    let entries := fun (i : I) σ c => laterEntries low i.1 c (run σ c)
    ∃ rate : I → Strategy → ℕ → ℝ,
      (∀ i, IsRowCollisionRate node leaf saltBits cs (entries i) i.1 i.2.val (rate i)) ∧
      ∀ (σ : Strategy) (n : I → ℕ), (∀ i, 0 < n i) →
        ∃ pool : I → MaskedSessionCoins F S → List (Entry Digest),
          (∀ i a b, sameSessionPrefix i.1 i.2.val a b → pool i a = pool i b) ∧
          (hits cs (fun c => ∃ i : I, rowDisagrees node leaf saltBits (level i)
            (2 ^ (level i).lanes) (i.2.val + 1) (pool i c) (entries i σ c)) : ℝ) ≤
            (caps.map fun i => ((2 ^ (level i).d : ℕ) : ℝ) / (Real.exp 1 * n i) +
              rate i σ (n i)).sum * cs.length := by
  classical
  intro S cs I caps level run entries
  have each (i : I) :
      ∃ rate : Strategy → ℕ → ℝ,
        IsRowCollisionRate node leaf saltBits cs (entries i) i.1 i.2.val rate ∧
        ∀ (σ : Strategy) (n : ℕ), 0 < n →
          ∃ pool : MaskedSessionCoins F S → List (Entry Digest),
            (∀ a b, sameSessionPrefix i.1 i.2.val a b → pool a = pool b) ∧
            (hits cs (fun c => rowDisagrees node leaf saltBits (level i)
              (2 ^ (level i).lanes) (i.2.val + 1) (pool c) (entries i σ c)) : ℝ) ≤
              (((2 ^ (level i).d : ℕ) : ℝ) / (Real.exp 1 * n) + rate σ n) * cs.length := by
    obtain ⟨P, Q, xs, ys, join, read, split, back, same, bound⟩ := masked_rows_at_cap coin bits digest width
      D commit constraints s d shape low node leaf saltBits i.1 i.2.val i.2.isLt elements many
    let pool := fun σ x (zs : List Q) => zs.flatMap fun y => entries i σ (join x y)
    let rate := fun σ n =>
      let trials := Transfer.pairs cs (seqs ys n)
      (hits trials (fun t => (findRowCollision node leaf saltBits (level i) (2 ^ (level i).lanes)
        (i.2.val + 1) (pool σ (read t.1) t.2) (entries i σ t.1)).isSome) : ℝ) / trials.length
    refine ⟨rate, ⟨P, Q, xs, ys, join, read, split, back, same, fun _ _ => rfl⟩, ?_⟩
    intro σ n pos
    obtain ⟨pick, _, small⟩ := bound σ n pos
    refine ⟨fun c => pool σ (read c) (pick (read c)), ?_, ?_⟩
    · intro a b h
      exact congrArg (fun x => pool σ x (pick x)) ((same a b).mpr h)
    · have hy : ys ≠ [] := by
        intro eq
        have len := split.length_eq
        rw [List.length_map, Transfer.pairs_length, eq, List.length_nil, Nat.mul_zero] at len
        exact many (List.length_eq_zero_iff.mp len)
      have nonempty : seqs ys n ≠ [] := by
        apply List.ne_nil_of_length_pos
        rw [length_seqs]
        exact pow_pos (List.length_pos_iff.mpr hy) n
      exact rate_bound cs (seqs ys n) nonempty _ _ _ small many
  choose rate spec using each
  refine ⟨rate, fun i => (spec i).1, ?_⟩
  intro σ n pos
  choose pool hp using fun i => (spec i).2 σ (n i) (pos i)
  refine ⟨pool, fun i => (hp i).1, ?_⟩
  let event := fun (i : I) c => rowDisagrees node leaf saltBits (level i) (2 ^ (level i).lanes)
    (i.2.val + 1) (pool i c) (entries i σ c)
  refine le_trans ?_ (sum_events cs caps event _ (fun i => (hp i).2))
  apply Nat.cast_le.mpr
  refine hits.mono cs ?_
  rintro c ⟨i, hi⟩
  exact ⟨i, mem_pairs.mpr ⟨by cases i.1 <;> simp, by simp⟩, hi⟩

end Constructions.FlockTyped
