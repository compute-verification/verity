import Proofs.Constructions.FlockTyped.FrontCover

/-! The front's events counted over its coins for any messages that read only the coins before them (`front_count`):
each event is one coin's few values or a round count, at the coins before it fixed. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

/-! ## Draws in pairs -/

theorem length_pairs {X Y : Type} (xs : List X) (ys : List Y) :
    (Transfer.pairs xs ys).length = xs.length * ys.length := by
  unfold Transfer.pairs
  rw [List.length_flatMap]
  simp [sum_const]

/-- An event of the first coordinate alone. -/
theorem hits_pairs_left {X Y : Type} (xs : List X) (ys : List Y) (P : X × Y → Prop) (Q : X → Prop)
    (h : ∀ x y, P (x, y) → Q x) : hits (Transfer.pairs xs ys) P ≤ hits xs Q * ys.length := by
  unfold Transfer.pairs
  rw [hits.rows]
  exact (sum_le xs fun x _ => hits.mono _ fun y hp => h x y hp).trans (le_of_eq (sum_hits_const xs ys Q))

/-- An event of the second coordinate, at most b at each first. -/
theorem hits_pairs_right {X Y : Type} (xs : List X) (ys : List Y) (P : X × Y → Prop) (b : ℕ)
    (h : ∀ x ∈ xs, hits ys (fun y => P (x, y)) ≤ b) : hits (Transfer.pairs xs ys) P ≤ xs.length * b := by
  unfold Transfer.pairs
  rw [hits.rows]
  exact (sum_le xs h).trans (le_of_eq (sum_const xs b))

variable {F : Type} [Field F] [CharP F 2]

/-! ## The front's coins and messages -/

/-- A draw of the front's coins in the order they are drawn: the outer coins, z, ρ, α and β, the lincheck's rounds,
    its last coin, the ring switch's points and its batch. -/
abbrev FrontDraw (F : Type) (S : Constraints) : Type :=
  (Fin (S.m - 13) → F) × F × (Fin (S.m - 6) → F) × (F × F) × (Fin (S.kLog - 6) → F) × F ×
    (Fin S.claims → Fin 7 → F) × (Fin S.claims → F)

/-- Every draw of the front's coins from `elements`. -/
def frontDraws (elements : List F) (S : Constraints) : List (FrontDraw F S) :=
  Transfer.pairs (draws elements (S.m - 13)) (Transfer.pairs elements (Transfer.pairs (draws elements (S.m - 6))
    (Transfer.pairs (Transfer.pairs elements elements) (Transfer.pairs (draws elements (S.kLog - 6))
      (Transfer.pairs elements (Transfer.pairs (draws (draws elements 7) S.claims) (draws elements S.claims)))))))

/-- **The front's messages as functions of the coins before them**: the rows of the outer coins; zerocheck round i of
    the outer coins, z and ρ (`Causal`: its coins before i); a and b; lincheck round i, the row; the ring switch's
    slices of claim k (`Causal`: its points before k). -/
structure FrontMoves (F : Type) (S : Constraints) where
  (rows : (Fin (S.m - 13) → F) → (Fin 64 → F) × (Fin 64 → F))
  (rounds : (Fin (S.m - 13) → F) → F → (Fin (S.m - 6) → F) → Fin (S.m - 6) → F × F)
  (ab : (Fin (S.m - 13) → F) → F → (Fin (S.m - 6) → F) → F × F)
  (lrounds : (Fin (S.m - 13) → F) → F → (Fin (S.m - 6) → F) → F × F → (Fin (S.kLog - 6) → F) →
    Fin (S.kLog - 6) → F × F)
  (row : (Fin (S.m - 13) → F) → F → (Fin (S.m - 6) → F) → F × F → (Fin (S.kLog - 6) → F) → Fin 64 → F)
  (slices : (Fin (S.m - 13) → F) → F → (Fin (S.m - 6) → F) → F × F → (Fin (S.kLog - 6) → F) → F →
    (Fin S.claims → Fin 7 → F) → Fin S.claims → Fin 128 → F)

/-- Each round's message reads only the round's coins before it. -/
def FrontMoves.Causal {S : Constraints} (f : FrontMoves F S) : Prop :=
  (∀ o z (r r' : Fin (S.m - 6) → F) (i : Fin (S.m - 6)), (∀ j : Fin (S.m - 6), j.val < i.val → r j = r' j) →
    f.rounds o z r i = f.rounds o z r' i) ∧
  (∀ o z ρ ab (r r' : Fin (S.kLog - 6) → F) (i : Fin (S.kLog - 6)),
    (∀ j : Fin (S.kLog - 6), j.val < i.val → r j = r' j) → f.lrounds o z ρ ab r i = f.lrounds o z ρ ab r' i) ∧
  (∀ o z ρ ab lr last (p p' : Fin S.claims → Fin 7 → F) (k : Fin S.claims),
    (∀ j : Fin S.claims, j.val < k.val → p j = p' j) → f.slices o z ρ ab lr last p k = f.slices o z ρ ab lr last p' k)

variable {Digest : Type}

/-- The front's messages at a draw, and an opening's. -/
def FrontMoves.response {S : Constraints} (f : FrontMoves F S) (op : OpeningResponse Digest F) (t : FrontDraw F S) :
    RepetitionResponse Digest F F S :=
  ⟨⟨(f.rows t.1).1, (f.rows t.1).2, f.rounds t.1 t.2.1 t.2.2.1, (f.ab t.1 t.2.1 t.2.2.1).1, (f.ab t.1 t.2.1 t.2.2.1).2⟩,
    ⟨f.lrounds t.1 t.2.1 t.2.2.1 t.2.2.2.1 t.2.2.2.2.1, f.row t.1 t.2.1 t.2.2.1 t.2.2.2.1 t.2.2.2.2.1⟩,
    ⟨f.slices t.1 t.2.1 t.2.2.1 t.2.2.2.1 t.2.2.2.2.1 t.2.2.2.2.2.1 t.2.2.2.2.2.2.1⟩, op⟩

/-- The coins of a draw, and an opening's. -/
def frontCoins {S : Constraints} (oc : OpeningCoins F) (t : FrontDraw F S) : RepetitionCoins F S :=
  ⟨⟨t.1, t.2.1, t.2.2.1⟩, ⟨t.2.2.2.1.1, t.2.2.2.1.2, t.2.2.2.2.2.1, t.2.2.2.2.1⟩,
    ⟨t.2.2.2.2.2.2.1, t.2.2.2.2.2.2.2⟩, oc⟩

/-- **The front's count**: the sum of each event's count, times the coins it does not read. -/
def frontBound (S : Constraints) (q : ℕ) : ℕ :=
  let Z := q; let R := q ^ (S.m - 6); let AB := q * q; let LR := q ^ (S.kLog - 6); let L := q
  let P := (q ^ 7) ^ S.claims; let B := q ^ S.claims; let O := q ^ (S.m - 13)
  2 * ((S.m - 13) * q ^ (S.m - 14) * (Z * (R * (AB * (LR * (L * (P * B))))))) +
  O * (127 * (R * (AB * (LR * (L * (P * B)))))) +
  O * (Z * ((S.m - 6) * (2 * q ^ (S.m - 6 - 1)) * (AB * (LR * (L * (P * B)))))) +
  O * (Z * (S.blocksLog * q ^ (S.blocksLog - 1) * q ^ (S.kLog - 6) * (AB * (LR * (L * (P * B)))))) +
  O * (Z * (R * (q * (LR * (L * (P * B)))))) +
  O * (Z * (R * (AB * ((S.kLog - 6) * (2 * q ^ (S.kLog - 6 - 1)) * (L * (P * B)))))) +
  O * (Z * (R * (AB * (LR * (63 * (P * B)))))) +
  O * (Z * (R * (AB * (LR * (L * (S.claims * (7 * q ^ 6 * (q ^ 7) ^ (S.claims - 1)) * B)))))) +
  O * (Z * (R * (AB * (LR * (L * (P * q ^ (S.claims - 1)))))))

section count
variable (elements : List F) (nodup : elements.Nodup) (lagrange : F → Fin 64 → F) (skip : SkipDomain F)
  (pinned : Fin 7 → F) (packing : Packing F) (S : Constraints) (z : Table S)
  (links : Fin (2 * S.regions.length) → Claim F F S) (f : FrontMoves F S)
include nodup

omit [CharP F 2] nodup in
theorem length_frontRest (n : ℕ) :
    (Transfer.pairs (draws elements (S.kLog - 6)) (Transfer.pairs elements
      (Transfer.pairs (draws (draws elements 7) S.claims) (draws elements S.claims)))).length =
      elements.length ^ (S.kLog - 6) * (elements.length * ((elements.length ^ 7) ^ S.claims *
        elements.length ^ S.claims)) := by
  simp only [length_pairs, length_draws]

/-- The zerocheck's events whose coins are the outer ones: an outer coordinate is 1, or every weighted sum agrees. -/
theorem count_outer (hm : 13 ≤ S.m) (none : ∀ i, pinned i ≠ 1) (indep : PinnedIndependent pinned)
    (fails : ∃ o i, (apply S.A (z o) i && apply S.B (z o) i) ≠ z o i) :
    hits (frontDraws elements S) (fun t => (∃ i, outerPoint pinned t.1 i = 1) ∨
      ∀ k : Fin 64, (sum (2 ^ (S.m - 6)) fun j => eqAt (outerPoint pinned t.1) j *
        (ones (bit (S := S) fun o => apply S.A (z o)) (k + 64 * j) * ones (bit (S := S) fun o => apply S.B (z o)) (k + 64 * j))) =
        sum (2 ^ (S.m - 6)) fun j => eqAt (outerPoint pinned t.1) j * ones (bit z) (k + 64 * j)) ≤
      2 * ((S.m - 13) * elements.length ^ (S.m - 14) * (elements.length * (elements.length ^ (S.m - 6) *
        (elements.length * elements.length * (elements.length ^ (S.kLog - 6) * (elements.length *
          ((elements.length ^ 7) ^ S.claims * elements.length ^ S.claims))))))) := by
  refine (hits_or _ _ _).trans ?_
  rw [two_mul]
  unfold frontDraws
  refine Nat.add_le_add ((hits_pairs_left _ _ _ (fun o => ∃ i, outerPoint pinned o i = 1) fun _ _ h => h).trans ?_)
    ((hits_pairs_left _ _ _ (fun o => ∀ k : Fin 64, (sum (2 ^ (S.m - 6)) fun j => eqAt (outerPoint pinned o) j *
        (ones (bit (S := S) fun o => apply S.A (z o)) (k + 64 * j) * ones (bit (S := S) fun o => apply S.B (z o)) (k + 64 * j))) =
        sum (2 ^ (S.m - 6)) fun j => eqAt (outerPoint pinned o) j * ones (bit z) (k + 64 * j)) fun _ _ h => h).trans ?_)
  · simp only [length_pairs, length_draws]
    exact Nat.mul_le_mul_right _ (outer_one elements nodup pinned none)
  · simp only [length_pairs, length_draws]
    refine Nat.mul_le_mul_right _ (outer_apart elements nodup hm pinned indep _ _ _ (fun a => ?_)
      (products_wrong S z fails))
    simp only [ones]
    refine ⟨?_, ?_, ?_⟩ <;> split <;> simp

end count

/-- The tables A·z, B·z and z, as numbers. -/
def tableA (S : Constraints) (z : Table S) : ℕ → F := ones (bit (S := S) fun o => apply S.A (z o))
def tableB (S : Constraints) (z : Table S) : ℕ → F := ones (bit (S := S) fun o => apply S.B (z o))
def tableC (S : Constraints) (z : Table S) : ℕ → F := ones (bit z)

/-- A table extended over the skip index at the weights of the coin z. -/
def hatAt (lagrange : F → Fin 64 → F) (zc : F) (t : ℕ → F) (j : ℕ) : F := dot (lagrange zc) fun s => t (s + 64 * j)

/-- What the zerocheck leaves at a draw: z, ρ, the outer point, a, b and c's claim. -/
def evOf (skip : SkipDomain F) (pinned : Fin 7 → F) {S : Constraints} (f : FrontMoves F S) (t : FrontDraw F S) :
    Evaluations F F S :=
  ⟨t.2.1, t.2.2.1, outerPoint pinned t.1, (f.ab t.1 t.2.1 t.2.2.1).1, (f.ab t.1 t.2.1 t.2.2.1).2,
    rowDot (skip.other t.2.1) (f.rows t.1).2⟩

/-- The claims into the ring switch at a draw. -/
def csOf (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) {S : Constraints}
    (links : Fin (2 * S.regions.length) → Claim F F S) (f : FrontMoves F S) (t : FrontDraw F S) :
    Fin S.claims → Claim F F S :=
  gather (checkLincheck lagrange S (evOf skip pinned f t)
      ⟨f.lrounds t.1 t.2.1 t.2.2.1 t.2.2.2.1 t.2.2.2.2.1, f.row t.1 t.2.1 t.2.2.1 t.2.2.2.1 t.2.2.2.2.1⟩
      ⟨t.2.2.2.1.1, t.2.2.2.1.2, t.2.2.2.2.2.1, t.2.2.2.2.1⟩).1
    ((evOf skip pinned f t).cClaim lagrange) fun i => (links i).lift

section counts
variable (elements : List F) (nodup : elements.Nodup) (lagrange : F → Fin 64 → F) (skip : SkipDomain F)
  (pinned : Fin 7 → F) (packing : Packing F) (S : Constraints) (z : Table S)
  (links : Fin (2 * S.regions.length) → Claim F F S) (f : FrontMoves F S)
include nodup
local notation "q" => elements.length

theorem count_skip (d : Fin 64 → F) (W O V : Fin 64 → Polynomial F) (P : SkipPolynomials lagrange skip d W O V) :
    hits (frontDraws elements S) (fun t =>
      (∃ k : Fin 64, (sum (2 ^ (S.m - 6)) fun j => eqAt (outerPoint pinned t.1) j *
          (tableA S z (k + 64 * j) * tableB S z (k + 64 * j))) ≠
        sum (2 ^ (S.m - 6)) fun j => eqAt (outerPoint pinned t.1) j * tableC S z (k + 64 * j)) ∧
      skipRound rowDot (skip.vanishing t.2.1) (skip.other t.2.1) (f.rows t.1).1 (f.rows t.1).2 =
        (sum (2 ^ (S.m - 6)) fun j => eqAt (outerPoint pinned t.1) j *
          (hatAt lagrange t.2.1 (tableA S z) j * hatAt lagrange t.2.1 (tableB S z) j)) ∧
      rowDot (skip.other t.2.1) (f.rows t.1).2 =
        sum (2 ^ (S.m - 6)) fun j => eqAt (outerPoint pinned t.1) j * hatAt lagrange t.2.1 (tableC S z) j) ≤
      q ^ (S.m - 13) * (127 * (q ^ (S.m - 6) * (q * q * (q ^ (S.kLog - 6) * (q * ((q ^ 7) ^ S.claims * q ^ S.claims)))))) := by
  unfold frontDraws
  refine (hits_pairs_right _ _ _ _ fun o _ => ?_).trans (le_of_eq (by rw [length_draws]))
  refine (hits_pairs_left _ _ _ (fun zc =>
      (∃ k : Fin 64, (sum (2 ^ (S.m - 6)) fun j => eqAt (outerPoint pinned o) j *
          (tableA S z (k + 64 * j) * tableB S z (k + 64 * j))) ≠
        sum (2 ^ (S.m - 6)) fun j => eqAt (outerPoint pinned o) j * tableC S z (k + 64 * j)) ∧
      skipRound rowDot (skip.vanishing zc) (skip.other zc) (f.rows o).1 (f.rows o).2 =
        (sum (2 ^ (S.m - 6)) fun j => eqAt (outerPoint pinned o) j *
          (hatAt lagrange zc (tableA S z) j * hatAt lagrange zc (tableB S z) j)) ∧
      rowDot (skip.other zc) (f.rows o).2 =
        sum (2 ^ (S.m - 6)) fun j => eqAt (outerPoint pinned o) j * hatAt lagrange zc (tableC S z) j)
    fun _ _ h => h).trans ?_
  simp only [length_pairs, length_draws]
  refine Nat.mul_le_mul_right _ ?_
  by_cases fa : ∃ k : Fin 64, (sum (2 ^ (S.m - 6)) fun j => eqAt (outerPoint pinned o) j *
      (tableA S z (k + 64 * j) * tableB S z (k + 64 * j))) ≠
    sum (2 ^ (S.m - 6)) fun j => eqAt (outerPoint pinned o) j * tableC S z (k + 64 * j)
  · exact (hits.mono _ fun e h => h.2).trans (skip_apart elements nodup lagrange skip d W O V P (outerPoint pinned o)
      (tableA S z) (tableB S z) (tableC S z) fa (f.rows o).1 (f.rows o).2)
  · exact (hits.zero _ fun e _ h => fa h.1).le.trans (Nat.zero_le _)

theorem count_zerocheckRounds (causal : f.Causal) :
    hits (frontDraws elements S) (fun t =>
      (∀ i, outerPoint pinned t.1 i ≠ 1) ∧
      skipRound rowDot (skip.vanishing t.2.1) (skip.other t.2.1) (f.rows t.1).1 (f.rows t.1).2 ≠
        (sum (2 ^ (S.m - 6)) fun j => eqAt (outerPoint pinned t.1) j *
          (hatAt lagrange t.2.1 (tableA S z) j * hatAt lagrange t.2.1 (tableB S z) j)) ∧
      zerocheckRounds (outerPoint pinned t.1)
          (skipRound rowDot (skip.vanishing t.2.1) (skip.other t.2.1) (f.rows t.1).1 (f.rows t.1).2)
          (f.rounds t.1 t.2.1 t.2.2.1) t.2.2.1 =
        foldLow (S.m - 6) t.2.2.1 (hatAt lagrange t.2.1 (tableA S z)) 0 *
          foldLow (S.m - 6) t.2.2.1 (hatAt lagrange t.2.1 (tableB S z)) 0) ≤
      q ^ (S.m - 13) * (q * ((S.m - 6) * (2 * q ^ (S.m - 6 - 1)) *
        (q * q * (q ^ (S.kLog - 6) * (q * ((q ^ 7) ^ S.claims * q ^ S.claims)))))) := by
  unfold frontDraws
  refine (hits_pairs_right _ _ _ _ fun o _ => ?_).trans (le_of_eq (by rw [length_draws]))
  refine (hits_pairs_right _ _ _ _ fun zc _ => ?_).trans le_rfl
  let start := skipRound rowDot (skip.vanishing zc) (skip.other zc) (f.rows o).1 (f.rows o).2
  let x := outerPoint pinned o
  refine (hits_pairs_left _ _ _ (fun ρ => (∀ i, x i ≠ 1) ∧
      start ≠ (sum (2 ^ (S.m - 6)) fun j => eqAt x j * (hatAt lagrange zc (tableA S z) j * hatAt lagrange zc (tableB S z) j)) ∧
      zerocheckRounds x start (f.rounds o zc ρ) ρ =
        foldLow (S.m - 6) ρ (hatAt lagrange zc (tableA S z)) 0 * foldLow (S.m - 6) ρ (hatAt lagrange zc (tableB S z)) 0)
    fun _ _ h => h).trans ?_
  simp only [length_pairs, length_draws]
  refine Nat.mul_le_mul_right _ ?_
  by_cases pre : (∀ i, x i ≠ 1) ∧
      start ≠ (sum (2 ^ (S.m - 6)) fun j => eqAt x j * (hatAt lagrange zc (tableA S z) j * hatAt lagrange zc (tableB S z) j))
  · exact (hits.mono _ fun e h => h.2.2).trans (zerocheck_rounds_sound elements nodup x pre.1 _ _ start (f.rounds o zc)
      (fun i r r' agree => causal.1 o zc r r' i agree) pre.2)
  · exact (hits.zero _ fun e _ h => pre ⟨h.1, h.2.1⟩).le.trans (Nat.zero_le _)

theorem count_pin :
    hits (frontDraws elements S) (fun t => (∃ o, z o S.pin = false) ∧ lincheckWitness S t.2.2.1 z S.pin = 1) ≤
      q ^ (S.m - 13) * (q * (S.blocksLog * q ^ (S.blocksLog - 1) * q ^ (S.kLog - 6) *
        (q * q * (q ^ (S.kLog - 6) * (q * ((q ^ 7) ^ S.claims * q ^ S.claims)))))) := by
  unfold frontDraws
  refine (hits_pairs_right _ _ _ _ fun o _ => ?_).trans (le_of_eq (by rw [length_draws]))
  refine (hits_pairs_right _ _ _ _ fun zc _ => ?_).trans le_rfl
  refine (hits_pairs_left _ _ _ (fun ρ => (∃ o, z o S.pin = false) ∧ lincheckWitness S ρ z S.pin = 1)
    fun _ _ h => h).trans ?_
  simp only [length_pairs, length_draws]
  refine Nat.mul_le_mul_right _ ?_
  by_cases fa : ∃ o, z o S.pin = false
  · exact (hits.mono _ fun e h => h.2).trans (pin_point elements nodup S z fa)
  · exact (hits.zero _ fun e _ h => fa h.1).le.trans (Nat.zero_le _)

end counts

end Constructions.FlockTyped
