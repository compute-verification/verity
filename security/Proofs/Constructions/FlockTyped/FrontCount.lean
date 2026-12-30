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

/-- Nine events cover E: E holds on at most the sum of their counts. -/
theorem hits_cover9 {X : Type} (l : List X) (E A₁ A₂ A₃ A₄ A₅ A₆ A₇ A₈ A₉ : X → Prop) {b₁ b₂ b₃ b₄ b₅ b₆ b₇ b₈ b₉ : ℕ}
    (h₁ : hits l A₁ ≤ b₁) (h₂ : hits l A₂ ≤ b₂) (h₃ : hits l A₃ ≤ b₃) (h₄ : hits l A₄ ≤ b₄) (h₅ : hits l A₅ ≤ b₅)
    (h₆ : hits l A₆ ≤ b₆) (h₇ : hits l A₇ ≤ b₇) (h₈ : hits l A₈ ≤ b₈) (h₉ : hits l A₉ ≤ b₉)
    (cover : ∀ x, E x → A₁ x ∨ A₂ x ∨ A₃ x ∨ A₄ x ∨ A₅ x ∨ A₆ x ∨ A₇ x ∨ A₈ x ∨ A₉ x) :
    hits l E ≤ b₁ + b₂ + b₃ + b₄ + b₅ + b₆ + b₇ + b₈ + b₉ := by
  refine (hits.mono _ cover).trans ?_
  have o₁ := hits_or l A₁ fun x => A₂ x ∨ A₃ x ∨ A₄ x ∨ A₅ x ∨ A₆ x ∨ A₇ x ∨ A₈ x ∨ A₉ x
  have o₂ := hits_or l A₂ fun x => A₃ x ∨ A₄ x ∨ A₅ x ∨ A₆ x ∨ A₇ x ∨ A₈ x ∨ A₉ x
  have o₃ := hits_or l A₃ fun x => A₄ x ∨ A₅ x ∨ A₆ x ∨ A₇ x ∨ A₈ x ∨ A₉ x
  have o₄ := hits_or l A₄ fun x => A₅ x ∨ A₆ x ∨ A₇ x ∨ A₈ x ∨ A₉ x
  have o₅ := hits_or l A₅ fun x => A₆ x ∨ A₇ x ∨ A₈ x ∨ A₉ x
  have o₆ := hits_or l A₆ fun x => A₇ x ∨ A₈ x ∨ A₉ x
  have o₇ := hits_or l A₇ fun x => A₈ x ∨ A₉ x
  have o₈ := hits_or l A₈ A₉
  omega

variable {F : Type} [Field F] [CharP F 2]

/-! ## The front's coins and messages -/

/-- A draw of the front's coins in the order they are drawn: the outer coins, z, ρ, α and β, the lincheck's rounds,
    its last coin, the ring switch's points and its batch. -/
abbrev FrontDraw (F : Type) (S : Constraints) : Type :=
  (Fin (S.m - 13) → F) × F × (Fin (S.m - 6) → F) × (F × F) × (Fin (S.kLog - 6) → F) × F ×
    (Fin S.claims → Fin 7 → F) × (Fin S.claims → F)

/-- Every draw of the front's coins from `elements`. -/
def frontCoinDraws (elements : List F) (S : Constraints) : List (FrontDraw F S) :=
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
    hits (frontCoinDraws elements S) (fun t => (∃ i, outerPoint pinned t.1 i = 1) ∨
      ∀ k : Fin 64, (sum (2 ^ (S.m - 6)) fun j => eqAt (outerPoint pinned t.1) j *
        (ones (bit (S := S) fun o => apply S.A (z o)) (k + 64 * j) * ones (bit (S := S) fun o => apply S.B (z o)) (k + 64 * j))) =
        sum (2 ^ (S.m - 6)) fun j => eqAt (outerPoint pinned t.1) j * ones (bit z) (k + 64 * j)) ≤
      2 * ((S.m - 13) * elements.length ^ (S.m - 14) * (elements.length * (elements.length ^ (S.m - 6) *
        (elements.length * elements.length * (elements.length ^ (S.kLog - 6) * (elements.length *
          ((elements.length ^ 7) ^ S.claims * elements.length ^ S.claims))))))) := by
  refine (hits_or _ _ _).trans ?_
  rw [two_mul]
  unfold frontCoinDraws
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
    hits (frontCoinDraws elements S) (fun t =>
      (∃ k : Fin 64, (sum (2 ^ (S.m - 6)) fun j => eqAt (outerPoint pinned t.1) j *
          (tableA S z (k + 64 * j) * tableB S z (k + 64 * j))) ≠
        sum (2 ^ (S.m - 6)) fun j => eqAt (outerPoint pinned t.1) j * tableC S z (k + 64 * j)) ∧
      skipRound rowDot (skip.vanishing t.2.1) (skip.other t.2.1) (f.rows t.1).1 (f.rows t.1).2 =
        (sum (2 ^ (S.m - 6)) fun j => eqAt (outerPoint pinned t.1) j *
          (hatAt lagrange t.2.1 (tableA S z) j * hatAt lagrange t.2.1 (tableB S z) j)) ∧
      rowDot (skip.other t.2.1) (f.rows t.1).2 =
        sum (2 ^ (S.m - 6)) fun j => eqAt (outerPoint pinned t.1) j * hatAt lagrange t.2.1 (tableC S z) j) ≤
      q ^ (S.m - 13) * (127 * (q ^ (S.m - 6) * (q * q * (q ^ (S.kLog - 6) * (q * ((q ^ 7) ^ S.claims * q ^ S.claims)))))) := by
  unfold frontCoinDraws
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
    hits (frontCoinDraws elements S) (fun t =>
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
  unfold frontCoinDraws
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
    hits (frontCoinDraws elements S) (fun t => (∃ o, z o S.pin = false) ∧ lincheckWitness S t.2.2.1 z S.pin = 1) ≤
      q ^ (S.m - 13) * (q * (S.blocksLog * q ^ (S.blocksLog - 1) * q ^ (S.kLog - 6) *
        (q * q * (q ^ (S.kLog - 6) * (q * ((q ^ 7) ^ S.claims * q ^ S.claims)))))) := by
  unfold frontCoinDraws
  refine (hits_pairs_right _ _ _ _ fun o _ => ?_).trans (le_of_eq (by rw [length_draws]))
  refine (hits_pairs_right _ _ _ _ fun zc _ => ?_).trans le_rfl
  refine (hits_pairs_left _ _ _ (fun ρ => (∃ o, z o S.pin = false) ∧ lincheckWitness S ρ z S.pin = 1)
    fun _ _ h => h).trans ?_
  simp only [length_pairs, length_draws]
  refine Nat.mul_le_mul_right _ ?_
  by_cases fa : ∃ o, z o S.pin = false
  · exact (hits.mono _ fun e h => h.2).trans (pin_point elements nodup S z fa)
  · exact (hits.zero _ fun e _ h => fa h.1).le.trans (Nat.zero_le _)

theorem count_batch :
    hits (frontCoinDraws elements S) (fun t => LincheckWrong lagrange S z (evOf skip pinned f t) ∧
      (evOf skip pinned f t).a * t.2.2.2.1.1 + (evOf skip pinned f t).b + t.2.2.2.1.2 =
        sum (64 * 2 ^ (S.kLog - 6)) fun i => lincheckCircuit lagrange S t.2.1 t.2.2.1 t.2.2.2.1.1 t.2.2.2.1.2 i *
          lincheckWitness S t.2.2.1 z i) ≤
      q ^ (S.m - 13) * (q * (q ^ (S.m - 6) * (q * (q ^ (S.kLog - 6) * (q * ((q ^ 7) ^ S.claims * q ^ S.claims)))))) := by
  unfold frontCoinDraws
  refine (hits_pairs_right _ _ _ _ fun o _ => ?_).trans (le_of_eq (by rw [length_draws]))
  refine (hits_pairs_right _ _ _ _ fun zc _ => ?_).trans le_rfl
  refine (hits_pairs_right _ _ _ _ fun ρ _ => ?_).trans (le_of_eq (by rw [length_draws]))
  let ev : Evaluations F F S := ⟨zc, ρ, outerPoint pinned o, (f.ab o zc ρ).1, (f.ab o zc ρ).2,
    rowDot (skip.other zc) (f.rows o).2⟩
  refine (hits_pairs_left _ _ _ (fun p => LincheckWrong lagrange S z ev ∧ ev.a * p.1 + ev.b + p.2 =
      sum (64 * 2 ^ (S.kLog - 6)) fun i => lincheckCircuit lagrange S ev.z ev.ρ p.1 p.2 i * lincheckWitness S ev.ρ z i)
    fun _ _ h => h).trans ?_
  simp only [length_pairs, length_draws]
  refine Nat.mul_le_mul_right _ ?_
  by_cases wr : LincheckWrong lagrange S z ev
  · exact (hits.mono _ fun e h => h.2).trans (batch_apart elements nodup lagrange S z ev wr)
  · exact (hits.zero _ fun e _ h => wr h.1).le.trans (Nat.zero_le _)

theorem count_lincheckRounds (causal : f.Causal) :
    hits (frontCoinDraws elements S) (fun t =>
      (evOf skip pinned f t).a * t.2.2.2.1.1 + (evOf skip pinned f t).b + t.2.2.2.1.2 ≠
        (sum (64 * 2 ^ (S.kLog - 6)) fun i => lincheckCircuit lagrange S t.2.1 t.2.2.1 t.2.2.2.1.1 t.2.2.2.1.2 i *
          lincheckWitness S t.2.2.1 z i) ∧
      claimAfter t.2.2.2.2.1 ((evOf skip pinned f t).a * t.2.2.2.1.1 + (evOf skip pinned f t).b + t.2.2.2.1.2)
          (f.lrounds t.1 t.2.1 t.2.2.1 t.2.2.2.1 t.2.2.2.2.1) =
        sum 64 fun s => fold 64 (S.kLog - 6) t.2.2.2.2.1 (lincheckCircuit lagrange S t.2.1 t.2.2.1 t.2.2.2.1.1 t.2.2.2.1.2) s *
          fold 64 (S.kLog - 6) t.2.2.2.2.1 (lincheckWitness S t.2.2.1 z) s) ≤
      q ^ (S.m - 13) * (q * (q ^ (S.m - 6) * (q * q * ((S.kLog - 6) * (2 * q ^ (S.kLog - 6 - 1)) *
        (q * ((q ^ 7) ^ S.claims * q ^ S.claims)))))) := by
  unfold frontCoinDraws
  refine (hits_pairs_right _ _ _ _ fun o _ => ?_).trans (le_of_eq (by rw [length_draws]))
  refine (hits_pairs_right _ _ _ _ fun zc _ => ?_).trans le_rfl
  refine (hits_pairs_right _ _ _ _ fun ρ _ => ?_).trans (le_of_eq (by rw [length_draws]))
  refine (hits_pairs_right _ _ _ _ fun ab _ => ?_).trans (le_of_eq (by rw [length_pairs]))
  let start := (f.ab o zc ρ).1 * ab.1 + (f.ab o zc ρ).2 + ab.2
  let circuit := lincheckCircuit lagrange S zc ρ ab.1 ab.2
  let witness := lincheckWitness S ρ z
  refine (hits_pairs_left _ _ _ (fun lr => start ≠ (sum (64 * 2 ^ (S.kLog - 6)) fun i => circuit i * witness i) ∧
      claimAfter lr start (f.lrounds o zc ρ ab lr) =
        sum 64 fun s => fold 64 (S.kLog - 6) lr circuit s * fold 64 (S.kLog - 6) lr witness s)
    fun _ _ h => h).trans ?_
  simp only [length_pairs, length_draws]
  refine Nat.mul_le_mul_right _ ?_
  by_cases wr : start ≠ (sum (64 * 2 ^ (S.kLog - 6)) fun i => circuit i * witness i)
  · exact (hits.mono _ fun e h => h.2).trans (lincheck_rounds_sound elements nodup circuit witness start
      (f.lrounds o zc ρ ab) (fun i r r' agree => causal.2.1 o zc ρ ab r r' i agree) wr)
  · exact (hits.zero _ fun e _ h => wr h.1).le.trans (Nat.zero_le _)

theorem count_last (d : Fin 64 → F) (W O V : Fin 64 → Polynomial F) (P : SkipPolynomials lagrange skip d W O V) :
    hits (frontCoinDraws elements S) (fun t =>
      f.row t.1 t.2.1 t.2.2.1 t.2.2.2.1 t.2.2.2.2.1 ≠
        (fun s : Fin 64 => fold 64 (S.kLog - 6) t.2.2.2.2.1 (lincheckWitness S t.2.2.1 z) s.val) ∧
      (⟨dot (f.row t.1 t.2.1 t.2.2.1 t.2.2.2.1 t.2.2.2.2.1) (skipWeights lagrange t.2.2.2.2.2.1),
        lagrange t.2.2.2.2.2.1, lincheckPoint S t.2.2.2.2.1 t.2.2.1⟩ : Claim F F S).Holds z) ≤
      q ^ (S.m - 13) * (q * (q ^ (S.m - 6) * (q * q * (q ^ (S.kLog - 6) * (63 * ((q ^ 7) ^ S.claims * q ^ S.claims)))))) := by
  unfold frontCoinDraws
  refine (hits_pairs_right _ _ _ _ fun o _ => ?_).trans (le_of_eq (by rw [length_draws]))
  refine (hits_pairs_right _ _ _ _ fun zc _ => ?_).trans le_rfl
  refine (hits_pairs_right _ _ _ _ fun ρ _ => ?_).trans (le_of_eq (by rw [length_draws]))
  refine (hits_pairs_right _ _ _ _ fun ab _ => ?_).trans (le_of_eq (by rw [length_pairs]))
  refine (hits_pairs_right _ _ _ _ fun lr _ => ?_).trans (le_of_eq (by rw [length_draws]))
  refine (hits_pairs_left _ _ _ (fun last => f.row o zc ρ ab lr ≠
        (fun s : Fin 64 => fold 64 (S.kLog - 6) lr (lincheckWitness S ρ z) s.val) ∧
      (⟨dot (f.row o zc ρ ab lr) (skipWeights lagrange last), lagrange last, lincheckPoint S lr ρ⟩ : Claim F F S).Holds z)
    fun _ _ h => h).trans ?_
  simp only [length_pairs, length_draws]
  refine Nat.mul_le_mul_right _ ?_
  by_cases ne : f.row o zc ρ ab lr ≠ (fun s : Fin 64 => fold 64 (S.kLog - 6) lr (lincheckWitness S ρ z) s.val)
  · exact (hits.mono _ fun e h => h.2).trans (last_apart elements nodup lagrange skip d W O V P S z ρ lr _ ne)
  · exact (hits.zero _ fun e _ h => ne h.1).le.trans (Nat.zero_le _)

theorem count_points (facts : PackingFacts packing) (causal : f.Causal) :
    hits (frontCoinDraws elements S) (fun t =>
      ∃ k, f.slices t.1 t.2.1 t.2.2.1 t.2.2.2.1 t.2.2.2.2.1 t.2.2.2.2.2.1 t.2.2.2.2.2.2.1 k ≠
          (ringSwitch packing S z (csOf lagrange skip pinned links f t) ⟨t.2.2.2.2.2.2.1, t.2.2.2.2.2.2.2⟩).2.slices k ∧
        beta packing (f.slices t.1 t.2.1 t.2.2.1 t.2.2.2.1 t.2.2.2.2.1 t.2.2.2.2.2.1 t.2.2.2.2.2.2.1 k)
            (t.2.2.2.2.2.2.1 k) =
          beta packing ((ringSwitch packing S z (csOf lagrange skip pinned links f t)
            ⟨t.2.2.2.2.2.2.1, t.2.2.2.2.2.2.2⟩).2.slices k) (t.2.2.2.2.2.2.1 k)) ≤
      q ^ (S.m - 13) * (q * (q ^ (S.m - 6) * (q * q * (q ^ (S.kLog - 6) * (q *
        (S.claims * (7 * q ^ 6 * (q ^ 7) ^ (S.claims - 1)) * q ^ S.claims)))))) := by
  unfold frontCoinDraws
  refine (hits_pairs_right _ _ _ _ fun o _ => ?_).trans (le_of_eq (by rw [length_draws]))
  refine (hits_pairs_right _ _ _ _ fun zc _ => ?_).trans le_rfl
  refine (hits_pairs_right _ _ _ _ fun ρ _ => ?_).trans (le_of_eq (by rw [length_draws]))
  refine (hits_pairs_right _ _ _ _ fun ab _ => ?_).trans (le_of_eq (by rw [length_pairs]))
  refine (hits_pairs_right _ _ _ _ fun lr _ => ?_).trans (le_of_eq (by rw [length_draws]))
  refine (hits_pairs_right _ _ _ _ fun last _ => ?_).trans le_rfl
  let cs := csOf lagrange skip pinned links f (o, zc, ρ, ab, lr, last, fun _ _ => 0, fun _ => 0)
  let h := (ringSwitch packing S z cs ⟨fun _ _ => 0, fun _ => 0⟩).2.slices
  let sl := f.slices o zc ρ ab lr last
  let Q := fun (k : Fin S.claims) (r : Fin S.claims → Fin 7 → F) (e : Fin 7 → F) =>
    sl r k ≠ h k ∧ beta packing (sl r k) e = beta packing (h k) e
  refine (hits_pairs_left _ _ _ (fun pts => ∃ k ∈ List.finRange S.claims, Q k pts (pts k))
    fun _ _ ⟨k, hk⟩ => ⟨k, List.mem_finRange k, hk⟩).trans ?_
  simp only [length_draws]
  refine Nat.mul_le_mul_right _ ((hits.union _ _ _ (fun _ => 7 * q ^ 6 * (draws elements 7).length ^ (S.claims - 1))
    fun k _ => hits_coin (draws elements 7) (7 * q ^ 6) S.claims k (Q k) (fun r r' agree => ?_) fun r => ?_).trans ?_)
  · simp only [Q, sl, causal.2.2 o zc ρ ab lr last r r' k agree]
  · by_cases ne : sl r k ≠ h k
    · exact (hits.mono _ fun e hq => hq.2).trans (point_apart packing facts elements nodup _ _ ne)
    · exact (hits.zero _ fun e _ hq => ne hq.1).le.trans (Nat.zero_le _)
  · rw [sum_const, List.length_finRange, length_draws]

theorem count_ringBatch :
    hits (frontCoinDraws elements S) (fun t =>
      (∃ k, beta packing (f.slices t.1 t.2.1 t.2.2.1 t.2.2.2.1 t.2.2.2.2.1 t.2.2.2.2.2.1 t.2.2.2.2.2.2.1 k)
            (t.2.2.2.2.2.2.1 k) ≠
          beta packing ((ringSwitch packing S z (csOf lagrange skip pinned links f t)
            ⟨t.2.2.2.2.2.2.1, t.2.2.2.2.2.2.2⟩).2.slices k) (t.2.2.2.2.2.2.1 k)) ∧
      ∑ k, (beta packing (f.slices t.1 t.2.1 t.2.2.1 t.2.2.2.1 t.2.2.2.2.1 t.2.2.2.2.2.1 t.2.2.2.2.2.2.1 k)
            (t.2.2.2.2.2.2.1 k) -
          beta packing ((ringSwitch packing S z (csOf lagrange skip pinned links f t)
            ⟨t.2.2.2.2.2.2.1, t.2.2.2.2.2.2.2⟩).2.slices k) (t.2.2.2.2.2.2.1 k)) * t.2.2.2.2.2.2.2 k = 0) ≤
      q ^ (S.m - 13) * (q * (q ^ (S.m - 6) * (q * q * (q ^ (S.kLog - 6) * (q *
        ((q ^ 7) ^ S.claims * q ^ (S.claims - 1))))))) := by
  unfold frontCoinDraws
  refine (hits_pairs_right _ _ _ _ fun o _ => ?_).trans (le_of_eq (by rw [length_draws]))
  refine (hits_pairs_right _ _ _ _ fun zc _ => ?_).trans le_rfl
  refine (hits_pairs_right _ _ _ _ fun ρ _ => ?_).trans (le_of_eq (by rw [length_draws]))
  refine (hits_pairs_right _ _ _ _ fun ab _ => ?_).trans (le_of_eq (by rw [length_pairs]))
  refine (hits_pairs_right _ _ _ _ fun lr _ => ?_).trans (le_of_eq (by rw [length_draws]))
  refine (hits_pairs_right _ _ _ _ fun last _ => ?_).trans le_rfl
  refine (hits_pairs_right _ _ _ _ fun pts _ => ?_).trans (le_of_eq (by rw [length_draws, length_draws]))
  let cs := csOf lagrange skip pinned links f (o, zc, ρ, ab, lr, last, pts, fun _ => 0)
  let h := (ringSwitch packing S z cs ⟨pts, fun _ => 0⟩).2.slices
  let a := fun k => beta packing (f.slices o zc ρ ab lr last pts k) (pts k) - beta packing (h k) (pts k)
  by_cases nz : ∃ k, a k ≠ 0
  · exact (hits.mono _ fun e hq => hq.2).trans (hits_linear elements nodup S.claims a nz 0)
  · refine (hits.zero _ fun e _ hq => nz ?_).le.trans (Nat.zero_le _)
    obtain ⟨k, hk⟩ := hq.1
    exact ⟨k, sub_ne_zero.mpr hk⟩

/-- **The front's count**: for messages that read only the coins before them, the draws of the front's coins on which
    one of the front's events happens at the table z number at most `frontBound`. -/
theorem front_count (hm : 13 ≤ S.m) (none : ∀ i, pinned i ≠ 1) (indep : PinnedIndependent pinned)
    (d : Fin 64 → F) (W O V : Fin 64 → Polynomial F) (P : SkipPolynomials lagrange skip d W O V)
    (facts : PackingFacts packing) (causal : f.Causal) {Digest : Type} (op : OpeningResponse Digest F)
    (oc : OpeningCoins F) :
    hits (frontCoinDraws elements S) (fun t =>
      FrontEvent lagrange skip pinned packing S z links (f.response op t) (frontCoins oc t)) ≤ frontBound S q := by
  let E1 := fun t : FrontDraw F S => (∃ o i, (apply S.A (z o) i && apply S.B (z o) i) ≠ z o i) ∧
    ((∃ i, outerPoint pinned t.1 i = 1) ∨
      ∀ k : Fin 64, (sum (2 ^ (S.m - 6)) fun j => eqAt (outerPoint pinned t.1) j *
        (ones (bit (S := S) fun o => apply S.A (z o)) (k + 64 * j) * ones (bit (S := S) fun o => apply S.B (z o)) (k + 64 * j))) =
        sum (2 ^ (S.m - 6)) fun j => eqAt (outerPoint pinned t.1) j * ones (bit z) (k + 64 * j))
  have c1 : hits (frontCoinDraws elements S) E1 ≤ 2 * ((S.m - 13) * q ^ (S.m - 14) * (q * (q ^ (S.m - 6) *
      (q * q * (q ^ (S.kLog - 6) * (q * ((q ^ 7) ^ S.claims * q ^ S.claims))))))) := by
    by_cases fa : ∃ o i, (apply S.A (z o) i && apply S.B (z o) i) ≠ z o i
    · exact (hits.mono _ fun t h => h.2).trans (count_outer elements nodup pinned S z hm none indep fa)
    · exact (hits.zero _ fun t _ h => fa h.1).le.trans (Nat.zero_le _)
  refine hits_cover9 _ _ _ _ _ _ _ _ _ _ _ c1 (count_skip elements nodup lagrange skip pinned S z f d W O V P)
    (count_zerocheckRounds elements nodup lagrange skip pinned S z f causal) (count_pin elements nodup S z)
    (count_batch elements nodup lagrange skip pinned S z f) (count_lincheckRounds elements nodup lagrange skip pinned S z f causal)
    (count_last elements nodup lagrange skip S z f d W O V P)
    (count_points elements nodup lagrange skip pinned packing S z links f facts causal)
    (count_ringBatch elements nodup lagrange skip pinned packing S z links f) (fun t h => ?_)
  unfold FrontEvent at h
  rcases h with ⟨fails, hz⟩ | hp | ⟨_, hl⟩ | ⟨_, hr⟩
  · unfold ZerocheckEnds at hz
    rcases hz with h1 | h2 | h3 | h4
    · exact .inl ⟨fails, .inl h1⟩
    · exact .inl ⟨fails, .inr h2⟩
    · exact .inr (.inl h3)
    · exact .inr (.inr (.inl h4))
  · exact .inr (.inr (.inr (.inl hp)))
  · unfold LincheckEnds at hl
    rcases hl with h1 | h2 | h3
    · exact .inr (.inr (.inr (.inr (.inl h1))))
    · exact .inr (.inr (.inr (.inr (.inr (.inl h2)))))
    · exact .inr (.inr (.inr (.inr (.inr (.inr (.inl h3))))))
  · unfold RingSwitchEvent at hr
    rcases hr with h1 | h2
    · exact .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl h1)))))))
    · exact .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr h2)))))))

end counts

end Constructions.FlockTyped
