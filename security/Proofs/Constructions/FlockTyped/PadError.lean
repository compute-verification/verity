module

public import Proofs.Constructions.FlockTyped.Counts.Shares
public import Proofs.Constructions.FlockTyped.PassingPads
import security.Proofs.Transfer.Finite

/-! The inner argument costs at most one failure in 2^114 draws, apart
from missing openings and collisions. All divisions round down. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Common
open _root_.Flock (F128)

/-- The 168 column queries contribute at most one inverse field size. -/
theorem pad_queries_le (N : ℕ) :
    (9 * N / 16) ^ innerQueries * 2 ^ 128 ≤ N ^ innerQueries := by
  apply Nat.le_of_mul_le_mul_right _ (pow_pos (by decide : 0 < 16) innerQueries)
  calc
    _ = ((9 * N / 16) * 16) ^ innerQueries * 2 ^ 128 := by
      rw [mul_pow, Nat.mul_right_comm]
    _ ≤ (9 * N) ^ innerQueries * 2 ^ 128 :=
      Nat.mul_le_mul_right _ (Nat.pow_le_pow_left (Nat.div_mul_le_self _ _) _)
    _ = N ^ innerQueries * (9 ^ innerQueries * 2 ^ 128) := by
      rw [Nat.mul_comm 9 N, mul_pow, Nat.mul_assoc]
    _ ≤ _ := Nat.mul_le_mul_left _ (by decide)

private theorem pad_ratio (N q : ℕ) (pos : 0 < N) (field : q = 2 ^ 128) (size : N ≤ 2 ^ 13) :
    let k := innerQueries
    let pre := q * q ^ 10 * q
    let a := 9 * N / 16
    (((N + 3) * q ^ 11 * q ^ k * N ^ k + pre * (q * a) ^ k) / N ^ k) * 2 ^ 114 ≤
      pre * q ^ k := by
  intro k pre a
  have query : a ^ k * q ≤ N ^ k := field.symm ▸ pad_queries_le N
  have small : (N + 4) * 2 ^ 114 ≤ q := by omega
  have eq : pre = q ^ 11 * q := by rw [show pre = q * q ^ 10 * q from rfl, Nat.mul_comm q, ← pow_succ]
  apply Nat.le_of_mul_le_mul_right _ (pow_pos pos k)
  rw [Nat.mul_right_comm]
  refine (Nat.mul_le_mul_right _ (Nat.div_mul_le_self _ _)).trans ?_
  calc
    _ = ((N + 3) * N ^ k + a ^ k * q) * (q ^ 11 * q ^ k) * 2 ^ 114 := by
      rw [eq, mul_pow]
      ring
    _ ≤ ((N + 3) * N ^ k + N ^ k) * (q ^ 11 * q ^ k) * 2 ^ 114 :=
      Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (Nat.add_le_add_left query _))
    _ = (N + 4) * 2 ^ 114 * (q ^ 11 * q ^ k * N ^ k) := by ring
    _ ≤ q * (q ^ 11 * q ^ k * N ^ k) := Nat.mul_le_mul_right _ small
    _ = _ := by rw [eq]; ring

private theorem pad_cost_le (S : Constraints) (small : S.m ≤ 35)
    (xs : List F128) (field : xs.length = 2 ^ 128) :
    let N := 2 ^ innerDepth (padCount S)
    padCost S xs (9 * N / 16) * 2 ^ 114 ≤ (everyInner xs).length := by
  intro N
  simp only [padCost, everyInner_eq, List.length_map, Transfer.pairs_length, length_draws, length_seqs]
  exact pad_ratio N xs.length (Nat.two_pow_pos _) field (innerDepth_le S small)

theorem sessionPadCost_le (S : Constraints) (small : S.m ≤ 35) (count : ℕ) :
    sessionPadCost S count * 2 ^ 114 ≤ count := by
  exact scaled_count count (pad_cost_le S small coinList coinList_length)

end Constructions.FlockTyped.Deployed
