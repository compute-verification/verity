import Proofs.Constructions.FlockTyped.MaskRanked
import Proofs.Constructions.FlockTyped.CompletenessAt
import Proofs.Constructions.FlockTyped.Counts.Spread
import Proofs.Constructions.FlockTyped.SoundSkeleton
import Mathlib.SetTheory.Cardinal.NatCard

/-! The rank test's count at the deployed field (`rankBound`): over the uniform coins, with an aligned slot of at least
2^13 bits inside the block and at least 1024 words, the rank test fails on at most 4·m in 2^128 of the draws. Ten of
the slot's word coordinates are free; at each of the points' other coordinates the test can fail only where its coin
takes one value, and at the ten the points are the old tree's `DeployedRankBound`'s, as the coins they read are
distinct uniform coins of the draws (`spread_coins`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security
open _root_.Flock (F128)
open FlockLevel3 FlockComplete.MaskRank

/-! ## The coins the claims' points read -/

/-- A repetition's coins the claims' points read: the zerocheck's outer coins and ρ, then the lincheck's round coins. -/
abbrev Idx (S : Constraints) := Fin 2 × ((Fin (S.m - 13) ⊕ Fin (S.m - 6)) ⊕ Fin (S.kLog - 6))

def repOf {S : Constraints} (c : MaskedSessionCoins F128 S) (r : Fin 2) : MaskedCoins F128 S :=
  if r.val = 0 then c.first else c.second

/-- The coins at the indices `Idx`. -/
def coins {S : Constraints} (c : MaskedSessionCoins F128 S) : Idx S → F128
  | (r, .inl (.inl j)) => (repOf c r).plain.zerocheck.outer j
  | (r, .inl (.inr j)) => (repOf c r).plain.zerocheck.ρ j
  | (r, .inr j) => (repOf c r).plain.lincheck.rounds j

/-- Which coin coordinate t of point i reads: none for the `c` claims' pinned coordinates. Points 0 and 2 are the
    repetitions' `ab` claims, 1 and 3 their `c` claims. -/
def source (S : Constraints) (i : Fin 4) (t : ℕ) : Option (Idx S) :=
  if i.val % 2 = 0 then
    if h : t + 1 < S.kLog - 6 then some (⟨i.val / 2, by omega⟩, .inr ⟨S.kLog - 6 - 1 - (t + 1), by omega⟩)
    else if h' : t + 1 < S.m - 6 then some (⟨i.val / 2, by omega⟩, .inl (.inr ⟨t + 1, h'⟩)) else none
  else if t + 1 < 7 then none
    else if h' : t + 1 - 7 < S.m - 13 then some (⟨i.val / 2, by omega⟩, .inl (.inl ⟨t + 1 - 7, h'⟩)) else none

theorem pointsArray_pair {S : Constraints} (a b : MaskedCoins F128 S) :
    pointsArray [a, b] = #[List.ofFn ((a.maskPoints pinned)[0]'(by simp [MaskedCoins.maskPoints])),
      List.ofFn ((a.maskPoints pinned)[1]'(by simp [MaskedCoins.maskPoints])),
      List.ofFn ((b.maskPoints pinned)[0]'(by simp [MaskedCoins.maskPoints])),
      List.ofFn ((b.maskPoints pinned)[1]'(by simp [MaskedCoins.maskPoints]))] := by
  simp [pointsArray, MaskedCoins.maskPoints]

/-- **Coordinate t of point i** is its source's coin, or a `c` claim's pinned coordinate. -/
theorem point_coordinate {S : Constraints} (c : MaskedSessionCoins F128 S) (i : Fin 4) {t : ℕ} (ht : t < S.m - 7) :
    ((pointsArray [c.first, c.second])[i.val]!)[t]! = ((source S i t).map (coins c)).getD (_root_.Flock.pinned[t + 1]!) := by
  rw [pointsArray_pair]
  have hm : S.m = S.blocksLog + S.kLog := rfl
  fin_cases i <;>
  · simp only [Fin.isValue, Fin.zero_eta, Fin.mk_one, Fin.reduceFinMk]
    simp [ht, source, lincheckPoint, outerPoint, MaskedCoins.maskPoints]
    split_ifs <;> first | omega | rfl

/-! ## The coins are uniform -/

/-- A repetition's coins the points read. -/
abbrev RepVec (S : Constraints) := ((Fin (S.m - 13) → F128) × (Fin (S.m - 6) → F128)) × (Fin (S.kLog - 6) → F128)

def repVec {S : Constraints} (c : RepetitionCoins F128 S) : RepVec S :=
  ((c.zerocheck.outer, c.zerocheck.ρ), c.lincheck.rounds)

def vecsOf {S : Constraints} (g : Idx S → F128) : RepVec S × RepVec S :=
  (((fun j => g (0, .inl (.inl j)), fun j => g (0, .inl (.inr j))), fun j => g (0, .inr j)),
    ((fun j => g (1, .inl (.inl j)), fun j => g (1, .inl (.inr j))), fun j => g (1, .inr j)))

theorem vecsOf_injective {S : Constraints} : Function.Injective (vecsOf (S := S)) := by
  intro g h e
  simp only [vecsOf, Prod.mk.injEq] at e
  obtain ⟨⟨⟨a₀, b₀⟩, c₀⟩, ⟨⟨a₁, b₁⟩, c₁⟩⟩ := e
  funext ⟨r, k⟩
  fin_cases r <;> rcases k with (j | j) | j
  · exact congrFun a₀ j
  · exact congrFun b₀ j
  · exact congrFun c₀ j
  · exact congrFun a₁ j
  · exact congrFun b₁ j
  · exact congrFun c₁ j

theorem vecsOf_coins {S : Constraints} (c : MaskedSessionCoins F128 S) :
    vecsOf (coins c) = (repVec c.first.plain, repVec c.second.plain) := rfl

section spread
variable (S : Constraints)

theorem nodup_everyNumber : everyNumber.Nodup := by
  unfold everyNumber
  exact Finset.nodup_toList _

theorem mem_toList_univ {α : Type} [Fintype α] (e : α) : e ∈ (Finset.univ : Finset α).toList :=
  Finset.mem_toList.2 (Finset.mem_univ e)

theorem mem_everyNumber (e : F128) : e ∈ everyNumber := mem_toList_univ e

theorem spread_everyRepetition (sch : List Level) : ∃ c, Spread (everyRepetition everyNumber sch S) repVec c := by
  have dr := spread_draws everyNumber nodup_everyNumber mem_everyNumber
  have zc : Spread (zerocheckDraws everyNumber S) (fun z => (z.outer, z.ρ)) (1 * (everyNumber.length * 1)) :=
    spread_flatMap _ _ _ id (fun z => z.ρ) 1 _ (fun o z mem => by
        simp only [List.mem_flatMap, List.mem_map] at mem
        obtain ⟨_, -, _, -, rfl⟩ := mem
        rfl) (fun _ => rfl) (dr _)
      fun o => spread_inner _ _ _ _ fun z => spread_map _ _ _ _ (dr _)
  have lc : Spread (lincheckDraws everyNumber S) (fun l => l.rounds)
      (everyNumber.length * (everyNumber.length * (everyNumber.length * 1))) :=
    spread_inner _ _ _ _ fun α => spread_inner _ _ _ _ fun β => spread_inner _ _ _ _ fun l =>
      spread_map _ _ _ _ (dr _)
  have la : Spread (laterDraws everyNumber sch S) (fun x => x.1.rounds) _ :=
    spread_outer _ _ _ _ _ _ (fun l x mem => by
        simp only [List.mem_flatMap, List.mem_map] at mem
        obtain ⟨_, -, _, -, rfl⟩ := mem
        rfl)
      (fun l => length_flatMap_const _ _ _ fun _ => List.length_map _) lc
  exact ⟨_, spread_flatMap _ _ _ (fun z => (z.outer, z.ρ)) (fun x => x.lincheck.rounds) _ _
    (fun z x mem => by
      simp only [List.mem_map] at mem
      obtain ⟨_, -, rfl⟩ := mem
      rfl) (fun _ => rfl) zc fun z => spread_map _ _ _ _ la⟩

theorem spread_maskedDraws : ∃ c, Spread (maskedDraws everyNumber S) (fun r => repVec r.plain) c := by
  obtain ⟨c, h⟩ := spread_everyRepetition S (hiddenSchedule S.m)
  exact ⟨_, spread_outer _ _ _ _ _ _ (fun p x mem => by
      simp only [List.mem_flatMap, List.mem_map] at mem
      obtain ⟨_, -, _, -, rfl⟩ := mem
      rfl) (fun p => length_flatMap_const _ _ _ fun _ => List.length_map _) h⟩

/-- **The uniform draws spread the coins the points read**: each value of them is taken equally often. -/
theorem spread_coins (tapes : List (MaskedTape F128 S)) :
    ∃ c, Spread (maskedUniformDraws everyNumber tapes) (fun d => coins d.2) c := by
  obtain ⟨c, h⟩ := spread_maskedDraws S
  suffices v : ∃ c', Spread (maskedUniformDraws everyNumber tapes)
      (fun d => (repVec d.2.first.plain, repVec d.2.second.plain)) c' by
    obtain ⟨c', v⟩ := v
    exact ⟨c', Spread.of_injective vecsOf vecsOf_injective v⟩
  exact ⟨_, spread_inner _ _ _ _ fun t => spread_map _ _ _ _ (spread_inner _ _ _ _ fun p =>
    spread_flatMap _ _ _ (fun r => repVec r.plain) (fun s => repVec s.second.plain) _ _
      (fun r x mem => by
        simp only [List.mem_map] at mem
        obtain ⟨_, -, rfl⟩ := mem
        rfl) (fun _ => rfl) h fun r => spread_map _ _ _ _ h)⟩

end spread

/-! ## The ten chosen coordinates -/

section count
variable {S : Constraints}

/-- The four points' chosen coordinates that `deployedFix` leaves free. -/
abbrev Free := {iu : Fin 4 × Fin 10 // deployedFix iu.1 iu.2 = none}

theorem deployedFix_none (i : Fin 4) (u : Fin 10) : deployedFix i u = none ↔ ¬ (i.val % 2 = 1 ∧ u.val < 6) := by
  unfold deployedFix
  split_ifs with h <;> simp [h]

theorem source_isSome (i : Fin 4) {t : ℕ} (ht : t < S.m - 7) (h : ¬ (i.val % 2 = 1 ∧ t < 6)) :
    (source S i t).isSome := by
  have := i.isLt
  have h' : i.val % 2 = 0 ∨ 6 ≤ t := by omega
  unfold source
  split_ifs <;> first | rfl | omega

theorem source_none (i : Fin 4) {t : ℕ} (h : i.val % 2 = 1 ∧ t < 6) : source S i t = none := by
  unfold source
  split_ifs <;> first | rfl | omega

theorem source_injective {i i' : Fin 4} {t t' : ℕ} {b : Idx S} (h : source S i t = some b)
    (h' : source S i' t' = some b) : i = i' ∧ t = t' := by
  have := i.isLt
  have := i'.isLt
  suffices i.val = i'.val ∧ t = t' from ⟨Fin.ext this.1, this.2⟩
  unfold source at h h'
  split_ifs at h h' <;> simp only [Option.some.injEq] at h h' <;> subst h <;>
    simp only [Prod.mk.injEq, Sum.inl.injEq, Sum.inr.injEq, reduceCtorEq, Fin.mk.injEq, and_false] at h' <;>
    omega

end count

section chosen
variable {S : Constraints} {s K : ℕ} (lt : ∀ u, pos s K u < S.m - 7) (six : ∀ u : Fin 10, pos s K u < 6 → u.val < 6)

/-- The coin a free chosen coordinate reads. -/
def chosen (x : Free) : Idx S :=
  (source S x.1.1 (pos s K x.1.2)).get
    (source_isSome _ (lt _) fun h => (deployedFix_none _ _).1 x.2 ⟨h.1, six _ h.2⟩)

theorem source_chosen (x : Free) : source S x.1.1 (pos s K x.1.2) = some (chosen lt six x) :=
  (Option.some_get _).symm

theorem chosen_injective (hsK : s ≤ K) : Function.Injective (chosen lt six) := by
  intro x y e
  obtain ⟨hi, ht⟩ := source_injective (source_chosen lt six x) (e ▸ source_chosen lt six y)
  exact Subtype.ext (Prod.ext hi (pos_injective hsK ht))

/-- A family of the chosen coordinates, zero at the fixed ones. -/
noncomputable def extend (f : Free → GF128) (i : Fin 4) (u : Fin 10) : GF128 :=
  if h : deployedFix i u = none then f ⟨(i, u), h⟩ else 0

/-- The ten chosen coordinates of the four points are rank-deficient. -/
def Deficient (R : Fin 4 → Fin 10 → GF128) : Prop := ¬ RankFull fun i u => (deployedFix i u).getD (R i u)

theorem deficient_extend (R : Fin 4 → Fin 10 → GF128) :
    Deficient R ↔ Deficient (extend fun x => R x.1.1 x.1.2) := by
  unfold Deficient
  refine not_congr (Eq.to_iff (congrArg RankFull (funext fun i => funext fun u => ?_)))
  cases h : deployedFix i u with
  | none => simp [extend, h]
  | some v => rfl

theorem chosen_points (h6 : 6 ≤ s) (c : MaskedSessionCoins F128 S) :
    (fun (i : Fin 4) u => GF128.of ((pointsArray [c.first, c.second])[i.val]!)[pos s K u]!) =
      fun i u => (deployedFix i u).getD (extend (fun x => read (coins c (chosen lt six x))) i u) := by
  funext i u
  rw [point_coordinate c i (lt u)]
  cases h : deployedFix i u with
  | none =>
    simp only [Option.getD_none, extend, h, dite_true]
    rw [source_chosen lt six ⟨(i, u), h⟩]
    rfl
  | some v =>
    unfold deployedFix at h
    split_ifs at h with hf
    cases h
    rw [source_none i (by rw [pos_small h6 u hf.2]; exact hf), pos_small h6 u hf.2]
    rfl

end chosen

open Classical in
/-- **A union of events** is counted by their sum. -/
theorem hits_exists {α β : Type} (L : List α) (A : β → α → Prop) (s : Finset β) :
    hits L (fun d => ∃ y ∈ s, A y d) ≤ ∑ y ∈ s, hits L (A y) := by
  induction s using Finset.induction_on with
  | empty => exact Nat.le_of_eq (hits.zero _ fun _ _ ⟨_, h, _⟩ => absurd h (Finset.notMem_empty _))
  | insert y s fresh ih =>
    rw [Finset.sum_insert fresh]
    refine le_trans (hits.mono_mem _ fun d _ h => ?_) (le_trans (hits_or L (A y) _) (Nat.add_le_add_left ih _))
    obtain ⟨z, hz, a⟩ := h
    rcases Finset.mem_insert.1 hz with rfl | hz
    · exact Or.inl a
    · exact Or.inr ⟨z, hz, a⟩

theorem card_numbers : Nat.card F128 = 2 ^ 128 := by
  rw [Nat.card_congr read.toEquiv, Nat.card_eq_fintype_card, card_F]

section counts
variable {S : Constraints} {L : List (MaskedTape F128 S × MaskedSessionCoins F128 S)} {c : ℕ}
  (spread : Spread L (fun d => coins d.2) c)
include spread

/-- **One coin at one value** holds on one in 2^128 of the draws. -/
theorem hits_coin_value (b : Idx S) (v : F128) : hits L (fun d => coins d.2 b = v) * 2 ^ 128 = L.length := by
  have : Nonempty (Idx S) := ⟨b⟩
  rw [spread.card (fun g => g b = v), spread.size, Nat.card_fun, ← card_numbers,
    Nat.card_congr (Equiv.subtypeEquivRight fun g : Idx S → F128 =>
      (⟨fun h => funext fun _ => h, fun h => congrFun h ()⟩ : g b = v ↔ (fun _ : Unit => g b) = fun _ => v)),
    card_fibre (A := Unit) (fun _ => b) (fun _ _ _ => rfl) (fun _ => v), Nat.card_unique (α := Unit), Nat.mul_assoc, ← pow_succ,
    Nat.sub_add_cancel (Nat.card_pos (α := Idx S))]

/-- **The chosen coordinates are rank-deficient** on at most one in 2^122 of the draws (`deployedRankBound`). -/
theorem hits_deficient {s K : ℕ} (lt : ∀ u, pos s K u < S.m - 7) (six : ∀ u : Fin 10, pos s K u < 6 → u.val < 6)
    (hsK : s ≤ K) :
    hits L (fun d => Deficient (extend fun x => read (coins d.2 (chosen lt six x)))) * 2 ^ 122 ≤ L.length := by
  set G := Nat.card GF128
  set N := Nat.card {f : Free → GF128 // Deficient (extend f)}
  have nF : Nat.card {f : Free → F128 // Deficient (extend fun x => read (f x))} = N :=
    Nat.card_congr (Equiv.subtypeEquiv (Equiv.arrowCongr (Equiv.refl _) read.toEquiv) fun f => Iff.rfl)
  have card40 : Nat.card (Fin 4 × Fin 10) = 4 * 10 := by simp
  have dep : G ^ (4 * 10 - Nat.card Free) * N * 2 ^ 122 ≤ G ^ (4 * 10) := by
    classical
    have d := deployedRankBound
    unfold DeployedRankBound FlockComplete.MaskRank.RankBound at d
    rw [← Fintype.card_subtype, ← Nat.card_eq_fintype_card, ← Nat.card_eq_fintype_card] at d
    have e1 : Nat.card {R : Fin 4 → Fin 10 → GF128 // ¬ RankFull fun i t => (deployedFix i t).getD (R i t)} =
        Nat.card {R : Fin 4 × Fin 10 → GF128 // Deficient (extend fun x => R x.1)} :=
      Nat.card_congr (Equiv.subtypeEquiv (Equiv.curry (Fin 4) (Fin 10) GF128).symm fun R => by
        show Deficient R ↔ Deficient (extend fun x => R x.1.1 x.1.2)
        exact deficient_extend R)
    rw [e1, card_restricted Subtype.val Subtype.val_injective (fun f => Deficient (extend f)), Nat.card_fun, Nat.card_fun,
      card40, Nat.card_eq_fintype_card (α := Fin 10), Nat.card_eq_fintype_card (α := Fin 4), Fintype.card_fin,
      Fintype.card_fin, ← pow_mul, Nat.mul_comm 10 4] at d
    exact d
  have free : Nat.card Free ≤ 4 * 10 := card40 ▸ Finite.card_subtype_le _
  have Gpos : 0 < G := Nat.card_pos
  have hN : N * 2 ^ 122 ≤ G ^ Nat.card Free := by
    have split : G ^ (4 * 10) = G ^ (4 * 10 - Nat.card Free) * G ^ Nat.card Free := by
      rw [← pow_add, Nat.sub_add_cancel free]
    have : G ^ (4 * 10 - Nat.card Free) * (N * 2 ^ 122) ≤ G ^ (4 * 10 - Nat.card Free) * G ^ Nat.card Free := by
      rw [← split, ← Nat.mul_assoc]
      exact dep
    exact Nat.le_of_mul_le_mul_left this (pow_pos Gpos _)
  have inj := chosen_injective lt six hsK
  have le := Nat.card_le_card_of_injective _ inj
  have same : Nat.card F128 = G := Nat.card_congr read.toEquiv
  rw [spread.card (fun g => Deficient (extend fun x => read (g (chosen lt six x)))),
    card_restricted (chosen lt six) inj (fun f => Deficient (extend fun x => read (f x))), nF, spread.size,
    Nat.card_fun, same]
  calc c * (G ^ (Nat.card (Idx S) - Nat.card Free) * N) * 2 ^ 122
      = c * G ^ (Nat.card (Idx S) - Nat.card Free) * (N * 2 ^ 122) := by ring
    _ ≤ c * G ^ (Nat.card (Idx S) - Nat.card Free) * G ^ Nat.card Free := Nat.mul_le_mul_left _ hN
    _ = c * G ^ Nat.card (Idx S) := by rw [Nat.mul_assoc, ← pow_add, Nat.sub_add_cancel le]

end counts

/-! ## The count -/

/-- **The rank test's count at the deployed field** (a check on the parameters: an aligned slot of at least 2^13 bits
    inside the block, and at least 1024 words): over the uniform coins, with any tapes, the rank test fails on at most
    4·m in 2^128 of the draws. -/
theorem rankFails_count (S : Constraints) (sl : MaskSlot) (tapes : List (MaskedTape F128 S))
    (aligned : 2 ^ sl.log ∣ sl.start) (inside : sl.start + 2 ^ sl.log ≤ 2 ^ S.kLog) (wide : 13 ≤ sl.log)
    (many : 1024 ≤ (sl.words S).length) :
    hits (maskedUniformDraws everyNumber tapes) (RankFails packing pinned sl) * everyNumber.length ≤
      4 * S.m * (maskedUniformDraws everyNumber tapes).length := by
  set L := maskedUniformDraws everyNumber tapes
  obtain ⟨c, spread⟩ := spread_coins S tapes
  obtain ⟨pos0, hpos0⟩ := aligned
  have hlog : sl.log ≤ S.kLog :=
    (Nat.pow_le_pow_iff_right (by norm_num)).1 (le_trans (Nat.le_add_left _ _) inside)
  set s := sl.log - 7 with hs
  set K := S.kLog - 7 with hKdef
  set nbl := S.blocksLog
  have e7 : sl.log = s + 7 := by omega
  have eK : S.kLog = K + 7 := by omega
  have h6 : 6 ≤ s := by omega
  have hsK : s ≤ K := by omega
  have hK6 : 6 ≤ K := by omega
  have a1 : 2 ^ sl.log / 128 = 2 ^ s := by
    rw [e7, pow_add]
    norm_num
  have a2 : sl.start / 128 = pos0 * 2 ^ s := by
    rw [hpos0, e7, pow_add, show (2 : ℕ) ^ 7 = 128 by norm_num, Nat.mul_assoc, Nat.mul_comm 128 pos0, ← Nat.mul_assoc,
      Nat.mul_div_cancel _ (by norm_num), Nat.mul_comm]
  have words_eq : sl.words S =
      (List.range (2 ^ nbl)).flatMap fun b => (List.range (2 ^ s)).map fun j => b * 2 ^ K + pos0 * 2 ^ s + j := by
    unfold MaskSlot.words
    rw [a1, a2]
  have hlen : (sl.words S).length = 2 ^ nbl * 2 ^ s := by
    rw [words_eq, length_flatMap_const _ _ (2 ^ s) fun _ => by simp, List.length_range]
  have hD : 10 ≤ s + nbl := by
    have : 2 ^ 10 ≤ 2 ^ (s + nbl) := by
      rw [pow_add, Nat.mul_comm, ← hlen]
      exact many
    exact (Nat.pow_le_pow_iff_right (by norm_num)).1 this
  have hK : pos0 * 2 ^ s + 2 ^ s ≤ 2 ^ K := by
    rw [hpos0, e7, eK, pow_add, pow_add] at inside
    have : (pos0 * 2 ^ s + 2 ^ s) * 2 ^ 7 ≤ 2 ^ K * 2 ^ 7 := by
      calc (pos0 * 2 ^ s + 2 ^ s) * 2 ^ 7 = 2 ^ s * 2 ^ 7 * pos0 + 2 ^ s * 2 ^ 7 := by ring
        _ ≤ _ := inside
    exact Nat.le_of_mul_le_mul_right this (by norm_num)
  have hm : S.m - 7 = K + nbl := by
    unfold Constraints.m
    omega
  have lt : ∀ u, pos s K u < S.m - 7 := fun u => hm ▸ pos_lt hsK hD u
  have six : ∀ u : Fin 10, pos s K u < 6 → u.val < 6 := fun u h => by
    by_contra h'
    have := pos_ge (s := s) hK6 u (by omega)
    omega
  set v : ℕ → F128 := fun t => if (word s K pos0 fun _ => false).testBit t then 0 else 1
  set cells := (Finset.univ : Finset (Fin 4)) ×ˢ others (s := s) (K := K) nbl
  have cases : ∀ d ∈ L, RankFails packing pinned sl d →
      (∃ x ∈ cells, ((pointsArray [d.2.first, d.2.second])[x.1.val]!)[x.2]! = v x.2) ∨
        Deficient (extend fun x => read (coins d.2 (chosen lt six x))) := by
    intro d _ fails
    by_contra h
    push Not at h
    obtain ⟨h1, h2⟩ := h
    unfold RankFails at fails
    suffices ok : maskRanked packing pinned S sl [d.2.first, d.2.second] = true by
      rw [ok] at fails
      cases fails
    rw [maskRanked_iff_maskRankOk]
    set P := pointsArray [d.2.first, d.2.second]
    have size4 : P.size = 4 := by simp [P, pointsArray_pair]
    have get : ∀ i : Fin P.size, P[i] = P[i.val]! := fun i => (getElem!_pos P i.val i.isLt).symm
    refine maskRankOk_of_chosen (nbl := nbl) hK hsK hD ?_ (fun y => words_eq ▸ word_mem hD y) ?_ ?_
    · intro i
      show (P[i.val]'i.isLt).length = K + nbl
      simp only [P, pointsArray, List.getElem_toArray, List.getElem_map, List.length_ofFn]
      exact hm
    · intro i
      unfold gammaOf
      rw [Finset.prod_ne_zero_iff]
      intro t ht
      apply factor_ne_zero
      rw [get]
      exact h1 (⟨i.val, size4 ▸ i.isLt⟩, t) (Finset.mem_product.2 ⟨Finset.mem_univ _, ht⟩)
    · have full : RankFull fun (i : Fin 4) u => GF128.of ((pointsArray [d.2.first, d.2.second])[i.val]!)[pos s K u]! := by
        rw [chosen_points lt six h6 d.2]
        unfold Deficient at h2
        exact not_not.1 h2
      have := rankFull_sub ⟨Fin.cast size4, Fin.cast_injective size4⟩ _ full
      convert this using 1
      funext i u
      rw [get]
      rfl
  have each : ∀ x ∈ cells, hits L (fun d => ((pointsArray [d.2.first, d.2.second])[x.1.val]!)[x.2]! = v x.2) * 2 ^ 128 =
      L.length := by
    intro x hx
    obtain ⟨tlt, apart⟩ := mem_others (Finset.mem_product.1 hx).2
    have free : ¬ (x.1.val % 2 = 1 ∧ x.2 < 6) := fun h => apart ⟨x.2, by omega⟩ (pos_small h6 _ h.2)
    obtain ⟨b, hb⟩ := Option.isSome_iff_exists.1 (source_isSome x.1 (hm ▸ tlt) free)
    rw [← hits_coin_value spread b (v x.2)]
    congr 1
    refine Constructions.Common.hits_congr _ fun d _ => ?_
    rw [point_coordinate d.2 x.1 (hm ▸ tlt), hb]
    rfl
  have b1 : hits L (fun d => ∃ x ∈ cells, ((pointsArray [d.2.first, d.2.second])[x.1.val]!)[x.2]! = v x.2) * 2 ^ 128 ≤
      4 * (K + nbl - 10) * L.length := by
    refine le_trans (Nat.mul_le_mul_right _ (hits_exists L _ cells)) (Nat.le_of_eq ?_)
    rw [Finset.sum_mul, Finset.sum_congr rfl each, Finset.sum_const, smul_eq_mul, Finset.card_product,
      Finset.card_univ, Fintype.card_fin, others_card hsK hD]
  have b2 := hits_deficient spread lt six hsK
  have room : 4 * (K + nbl - 10) + 64 ≤ 4 * S.m := by
    unfold Constraints.m
    omega
  rw [length_everyNumber]
  calc hits L (RankFails packing pinned sl) * 2 ^ 128
      ≤ (hits L (fun d => ∃ x ∈ cells, ((pointsArray [d.2.first, d.2.second])[x.1.val]!)[x.2]! = v x.2) +
          hits L (fun d => Deficient (extend fun x => read (coins d.2 (chosen lt six x))))) * 2 ^ 128 :=
        Nat.mul_le_mul_right _ (le_trans (hits.mono_mem _ cases) (hits_or _ _ _))
    _ = hits L (fun d => ∃ x ∈ cells, ((pointsArray [d.2.first, d.2.second])[x.1.val]!)[x.2]! = v x.2) * 2 ^ 128 +
          hits L (fun d => Deficient (extend fun x => read (coins d.2 (chosen lt six x)))) * 2 ^ 122 * 64 := by ring
    _ ≤ 4 * (K + nbl - 10) * L.length + L.length * 64 := Nat.add_le_add b1 (Nat.mul_le_mul_right _ b2)
    _ = (4 * (K + nbl - 10) + 64) * L.length := by ring
    _ ≤ 4 * S.m * L.length := Nat.mul_le_mul_right _ room

/-- **The rank test's count holds at the deployed field** (no assumption). -/
theorem rankBound : RankBound everyNumber packing pinned :=
  fun S sl tapes ⟨wide, aligned, inside⟩ many => rankFails_count S sl tapes aligned inside wide many

end Constructions.FlockTyped.Deployed
