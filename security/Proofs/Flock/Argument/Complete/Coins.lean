import Proofs.Flock.Argument.Complete.Setting
import Proofs.Flock.Argument.Run.Record
import Proofs.Flock.Claims.Complete.Coins
import Proofs.Core.UnionBound

/-!
# The outer coins are rarely one

`outerBound`: over the uniform live coins, a zerocheck outer coin is one (`outerOne`) with probability at most
`2·(t.m − 13)/2^128`, the union bound over two repetitions of `t.m − 13` elements, each a uniform field element
(`pr_element`, through the record's wire `elements`).

It takes one hypothesis, `CoinRead`, a fact of bytes with no probability in it: the element the session reads
from a coin message (`coinOf`, 16 little-endian bytes an element) is the element the record's wire reads from the
same bits (`elements`), and a message with no such element is not read as one.
-/

set_option autoImplicit false

namespace FlockArgument

open Verity.Flock.Argument FlockDeploy FlockLevel3
open Rounds (Message)

local notation "𝔽" => FlockLevel3.GF128

/-- One element of a round's uniform coins is a given field element with probability at most `2^-128`. -/
theorem pr_element (n : ℕ) (i : Fin n) (a : 𝔽) :
    Claims.Pr (fun c : Fin (128 * n) → Bool => elements n c i = a) ≤ 1 / 2 ^ 128 := by
  refine le_of_eq_of_le (FlockComplete.Pr_equiv (elements n) fun f : Fin n → 𝔽 => f i = a) ?_
  refine Pouw.pr_le_of_update (Ω := fun _ : Fin n => 𝔽) i _ fun ξ => ?_
  simp only [Function.update_self]
  refine le_of_eq ?_
  rw [← Pouw.Pr_eq_pr, FlockComplete.Pr_eq_const, card_F]
  norm_num

/-- **An event of one round's coin message** has the probability it has over that round's bits, and none where
the round does not exist. -/
theorem pr_message (E : Option Message → Prop) {δ : ℝ} (hδ : 0 ≤ δ) (hnone : ¬ E none)
    (hE : ∀ n, Claims.Pr (fun c : Fin (128 * n) → Bool => E (some (List.ofFn c))) ≤ δ) :
    ∀ (L : List (Fin 2 × ℕ)) (j : ℕ), Claims.Pr (fun ω : RoundCoins L => E (RoundCoins.message L ω j)) ≤ δ
  | [], j => by
      show Claims.Pr (fun _ : RoundCoins [] => E none) ≤ δ
      rw [Claims.Pr_congr (q := fun _ => False) fun _ => iff_false_intro hnone, Claims.Pr_false]
      exact hδ
  | r :: L, 0 =>
      (Pouw.pr_split_fst_le (Equiv.refl ((Fin (128 * r.2) → Bool) × RoundCoins L))
        fun c => E (some (List.ofFn c))).trans (hE r.2)
  | r :: L, j + 1 =>
      (Pouw.pr_split_fst_le (Equiv.prodComm (Fin (128 * r.2) → Bool) (RoundCoins L))
        fun ω' => E (RoundCoins.message L ω' j)).trans (pr_message E hδ hnone hE L j)

/-- **Unproved: the session reads the element the record's wire reads.** If the session reads element `i` of
a coin message of `128 n` bits as one, `i < n` and the wire's element `i` of those bits is one; and it reads no
one where there is no message. -/
def CoinRead : Prop :=
  (∀ i, FlockComplete.coinOf (Claims.toMsg (bytesOf none)) i ≠ 1) ∧
    ∀ (n : ℕ) (c : Fin (128 * n) → Bool) (i : ℕ),
      FlockComplete.coinOf (Claims.toMsg (bytesOf (some (List.ofFn c)))) i = 1 →
        ∃ h : i < n, elements n c ⟨i, h⟩ = GF128.of 1

variable (s : Setting) (t : _root_.Flock.Stmt)

/-- **The outer coins are one with probability at most `2·(t.m − 13)/2^128`** over the live coins. -/
theorem outerBound (hread : CoinRead) : OuterBound s t := by
  unfold OuterBound
  have hone : ∀ (j i : ℕ), Claims.Pr (fun ω : Live s =>
      FlockComplete.coinOf (Claims.toMsg (bytesOf (RoundCoins.message (rounds s) ω.2 j))) i = 1) ≤ 1 / 2 ^ 128 := by
    intro j i
    refine (Pouw.pr_split_fst_le (Equiv.prodComm _ (RoundCoins (rounds s)))
      fun ω' => FlockComplete.coinOf (Claims.toMsg (bytesOf (RoundCoins.message (rounds s) ω' j))) i = 1).trans ?_
    refine pr_message (fun m => FlockComplete.coinOf (Claims.toMsg (bytesOf m)) i = 1) (by positivity)
      (hread.1 i) (fun n => ?_) (rounds s) j
    by_cases hi : i < n
    · refine (Claims.Pr_mono fun c hc => ?_).trans (pr_element n ⟨i, hi⟩ (GF128.of 1))
      obtain ⟨_, h⟩ := hread.2 n c i hc
      exact h
    · rw [Claims.Pr_congr (q := fun _ => False) fun c => iff_false_intro fun hc => hi (hread.2 n c i hc).1,
        Claims.Pr_false]
      positivity
  have hrep : ∀ q : ℕ, Claims.Pr (fun ω : Live s => ∃ i ∈ List.range (t.m - 13),
      FlockComplete.coinOf (Claims.toMsg (bytesOf
        (RoundCoins.message (rounds s) ω.2 (1 + q * s.schedule.plan.length)))) i = 1) ≤
      ((t.m - 13 : ℕ) : ℝ) / 2 ^ 128 := by
    intro q
    refine (FlockComplete.Pr_exists_le _ _).trans ?_
    refine (List.sum_le_length_nsmul _ (1 / 2 ^ 128) fun y hy => ?_).trans (le_of_eq ?_)
    · obtain ⟨i, -, rfl⟩ := List.mem_map.1 hy
      exact hone _ i
    · simp [div_eq_mul_inv]
  refine (Claims.Pr_mono (q := fun ω => (∃ i ∈ List.range (t.m - 13), FlockComplete.coinOf (Claims.toMsg (bytesOf
      (RoundCoins.message (rounds s) ω.2 (1 + 0 * s.schedule.plan.length)))) i = 1) ∨
    ∃ i ∈ List.range (t.m - 13), FlockComplete.coinOf (Claims.toMsg (bytesOf
      (RoundCoins.message (rounds s) ω.2 (1 + 1 * s.schedule.plan.length)))) i = 1) ?_).trans ?_
  · rintro ω ⟨q, hq, i, hi, h⟩
    interval_cases q
    · exact .inl ⟨i, List.mem_range.2 hi, h⟩
    · exact .inr ⟨i, List.mem_range.2 hi, h⟩
  · refine (FlockComplete.Pr_or_le _ _).trans ?_
    have := add_le_add (hrep 0) (hrep 1)
    linarith

end FlockArgument
