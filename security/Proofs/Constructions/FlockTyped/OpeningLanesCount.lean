module

public import Proofs.Constructions.FlockTyped.OpeningJoin
public import Proofs.Constructions.FlockTyped.OpeningRounds
public import Proofs.Constructions.FlockTyped.Counts.Rounds
public import Proofs.Constructions.FlockTyped.Counts.Vanishing

/-! The lane rounds' count for one table (`lanes_count`): over the draws of a level's lane coins, a claim off a front's
sum that the lane rounds put on the halved front's, each round's message read only from the coins before it, is put
there at no more than two values of some round's coin (`rounds_sound`, the rounds degree 2). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

variable {F : Type} [Field F] [CharP F 2] [Extension F] [IsDomain (Wide F)]

/-- The claim after the first i lane rounds from a₀, round j at the message `M j` and the j-th coin. -/
def lanesAfter (a₀ : Wide F) (M : ℕ → Said F) (coins : List (Wide F)) (i : ℕ) : Wide F :=
  (List.range i).foldl (fun cl j => lane (A := F) cl (M j) (coins.getD j 0)) a₀

omit [CharP F 2] [IsDomain (Wide F)] in
theorem lanesAfter_succ (a₀ : Wide F) (M : ℕ → Said F) (coins : List (Wide F)) (i : ℕ) :
    lanesAfter a₀ M coins (i + 1) = lane (A := F) (lanesAfter a₀ M coins i) (M i) (coins.getD i 0) := by
  simp only [lanesAfter, List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]

omit [CharP F 2] [IsDomain (Wide F)] in
/-- **The check's lane rounds as `lanesAfter`**: at n coins and at least n messages after the first, the claim they
    leave. -/
theorem lanes_eq_after (st : Wide F × Said F) (ms : List (Said F)) (coins : List (Wide F))
    (len : coins.length ≤ ms.length) :
    (lanes (A := F) st ms coins).1 =
      lanesAfter st.1 (fun j => if j = 0 then st.2 else ms.getD (j - 1) (0, 0)) coins coins.length := by
  induction coins generalizing st ms with
  | nil => cases ms <;> rfl
  | cons r rs ih =>
    obtain ⟨m, ms, rfl⟩ : ∃ m ms', ms = m :: ms' := List.exists_cons_of_ne_nil (by rintro rfl; simp at len)
    rw [lanes, ih _ _ (by simpa using len)]
    simp only [lanesAfter, List.length_cons, List.range_succ_eq_map, List.foldl_cons, List.foldl_map, ↓reduceIte,
      List.getD_cons_zero, List.getD_cons_succ, Nat.add_one_ne_zero]
    congr 1
    funext cl j
    cases j <;> simp

omit [CharP F 2] [IsDomain (Wide F)] in
/-- The claim after n lane rounds reads the messages of the first n rounds alone. -/
theorem lanesAfter_congr (a₀ : Wide F) (M M' : ℕ → Said F) (coins : List (Wide F)) (n : ℕ)
    (same : ∀ j < n, M j = M' j) : lanesAfter a₀ M coins n = lanesAfter a₀ M' coins n := by
  unfold lanesAfter
  exact List.foldl_ext _ _ _ fun cl j hj => by rw [same j (List.mem_range.mp hj)]

/-- The lane rounds' two claims meet at no more than two coins: q(r) is degree 2 with q(0) + q(1) the claim. -/
theorem lane_apart (elements : List (Wide F)) (nodup : elements.Nodup) (a a' : Wide F) (m m' : Said F) (ne : a ≠ a') :
    hits elements (fun e => lane (A := F) a m e = lane (A := F) a' m' e) ≤ 2 := by
  refine (hits.mono _ fun e h => ?_).trans (hits_quadratic elements nodup (m.2 - m'.2) (a - a' + (m.2 - m'.2))
    (m.1 - m'.1) (by rintro ⟨h2, h1, -⟩; rw [h2, add_zero] at h1; exact ne (sub_eq_zero.mp h1)))
  rw [lane_eq, lane_eq] at h
  linear_combination h

/-- **The lane rounds' count for one front**: over the draws of n lane coins from `elements`, a claim a₀ off the
    front's sum that n lane rounds put on the sum of the front halved at the coins, round k at the message `M r k`
    (round 0's fixed), which reads only the coins before round k, holds on at most n·2·|elements|^(n−1) draws. Checks on
    the parameters: the front halves n times; on the draws: `elements` has no repeats. No assumption on the messages
    but the order. -/
theorem lanes_count (elements : List (Wide F)) (nodup : elements.Nodup) (n : ℕ) (f : Front F) (hf : 2 ^ n ∣ f.size)
    (a₀ : Wide F) (M : (Fin n → Wide F) → ℕ → Said F)
    (causal : ∀ k r r', (∀ j : Fin n, j.val < k → r j = r' j) → M r k = M r' k) :
    hits (draws elements n) (fun r => a₀ ≠ f.inner ∧
      lanesAfter a₀ (M r) (List.ofFn r) n = (halveAll (List.ofFn r) f).inner) ≤ n * (2 * elements.length ^ (n - 1)) := by
  have cn : ∀ (r : Fin n → Wide F) (i : Fin n), (List.ofFn r).getD i.val 0 = r i := fun r i => by
    simp [List.getD_eq_getElem?_getD]
  have tk : ∀ (r : Fin n → Wide F) (i : Fin n), (List.ofFn r).take (i.val + 1) = (List.ofFn r).take i.val ++ [r i] :=
    fun r i => by
      rw [List.take_add_one, List.getElem?_ofFn]
      simp
  have sz : ∀ (r : Fin n → Wide F) (i : Fin n), 2 ∣ (halveAll ((List.ofFn r).take i.val) f).size := fun r i => by
    rw [halveAll_size, List.length_take, List.length_ofFn, Nat.min_eq_left i.isLt.le]
    obtain ⟨t, ht⟩ := hf
    obtain ⟨d, hd⟩ : ∃ d, n = i.val + 1 + d := ⟨n - i.val - 1, by omega⟩
    rw [hd, pow_add, pow_add, Nat.mul_assoc, Nat.mul_assoc] at ht
    rw [ht, Nat.mul_div_cancel_left _ (Nat.two_pow_pos _), pow_one]
    exact Dvd.intro _ rfl
  have count := rounds_sound elements 2 (fun r i => some (lanesAfter a₀ (M r) (List.ofFn r) i))
    (fun r i => (halveAll ((List.ofFn r).take i) f).inner) (fun r i => some (M r i))
    (fun r i => (halveAll ((List.ofFn r).take i) f).message) (fun _ a m e => lane (A := F) a m e)
    (fun r i => by rw [lanesAfter_succ, cn]; rfl)
    (fun r i => by
      rw [tk, halveAll, List.foldl_append, List.foldl_cons, List.foldl_nil, ← halveAll, lane_halve _ _ (sz r i)])
    (fun i r r' agree => by
      have tr : (List.ofFn r).take i.val = (List.ofFn r').take i.val := List.ext_getElem (by simp) fun j h₁ h₂ => by
        simp only [List.length_take, List.length_ofFn] at h₁
        simp only [List.getElem_take, List.getElem_ofFn]
        exact agree ⟨j, by omega⟩ (by simp only; omega)
      have hl : lanesAfter a₀ (M r) (List.ofFn r) i = lanesAfter a₀ (M r') (List.ofFn r') i := by
        unfold lanesAfter
        refine List.foldl_ext _ _ _ fun cl j hj => ?_
        have hj := List.mem_range.mp hj
        rw [causal j r r' fun k hk => agree k (by omega)]
        have : (List.ofFn r).getD j 0 = (List.ofFn r').getD j 0 := by
          have := congrArg (·[j]?) tr
          simp only [List.getElem?_take_of_lt hj] at this
          rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, this]
        rw [this]
      refine ⟨by rw [hl], by rw [causal i r r' agree], by rw [tr], by rw [tr]⟩)
    (fun i a a' m m' ne => lane_apart elements nodup a a' m m' ne)
  have cover : ∀ r : Fin n → Wide F, (a₀ ≠ f.inner ∧
      lanesAfter a₀ (M r) (List.ofFn r) n = (halveAll (List.ofFn r) f).inner) →
      some (lanesAfter a₀ (M r) (List.ofFn r) 0) ≠ some (halveAll ((List.ofFn r).take 0) f).inner ∧
        some (lanesAfter a₀ (M r) (List.ofFn r) n) = some (halveAll ((List.ofFn r).take n) f).inner := fun r h => by
    refine ⟨fun e => h.1 (Option.some.inj e), ?_⟩
    rw [List.take_of_length_le (by simp)]
    exact congrArg some h.2
  refine (hits.mono _ cover).trans (count.trans (Nat.le_of_eq ?_))
  rw [List.map_const', List.sum_replicate, List.length_finRange, smul_eq_mul]

omit [IsDomain (Wide F)] in
/-- **A front halved reads its word only below its size**: two fronts of one size and weight whose words agree below
    it, halved at the same coins, have the same sum. -/
theorem halveAll_inner_congr (rs : List (Wide F)) (f f' : Front F) (size : f.size = f'.size)
    (word : ∀ i < f.size, f.word i = f'.word i) (weight : f.weight = f'.weight) :
    (halveAll rs f).inner = (halveAll rs f').inner := by
  induction rs generalizing f f' with
  | nil =>
    show f.inner = f'.inner
    rw [inner_eq, inner_eq, ← size, weight]
    exact Finset.sum_congr rfl fun i hi => by rw [word i (Finset.mem_range.mp hi)]
  | cons r rs ih =>
    refine ih (f.halve r) (f'.halve r) (by simp [Front.halve, size]) (fun i hi => ?_) (by simp [Front.halve, weight])
    simp only [Front.halve] at hi ⊢
    simp only [halveLow, word (2 * i) (by omega), word (2 * i + 1) (by omega)]

end Constructions.FlockTyped
