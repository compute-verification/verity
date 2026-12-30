import Proofs.Constructions.FlockTyped.LincheckLaw
import constructions.FlockTyped.Session

/-! The lincheck phase's law, at a field of characteristic 2: the check of the phase's own response returns its claim,
its equation holds, and from a table that satisfies its constraints and zerocheck's true claims it gives a true claim. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

variable {F : Type} [Field F] [CharP F 2]

/-! ## Sums and products over ranges -/

theorem foldl_mul_eq {R : Type} [CommRing R] {α : Type} (g : α → R) : ∀ (l : List α) (acc : R),
    l.foldl (fun acc j => acc * g j) acc = acc * (l.map g).prod
  | [], acc => by simp
  | j :: l, acc => by simp [foldl_mul_eq g l, mul_assoc]

theorem eqAt_prod {R : Type} [CommRing R] {k : ℕ} (p : Fin k → R) (u : ℕ) :
    eqAt p u = ∏ j, (if u.testBit j.val then p j else 1 + p j) := by
  rw [eqAt, foldl_mul_eq, one_mul, Fin.prod_univ_def]

omit [CharP F 2] in
/-- The top coordinate of a point, below 2^k and from 2^k. -/
theorem eqAt_top {k : ℕ} (p : Fin (k + 1) → F) {u : ℕ} (hu : u < 2 ^ k) :
    eqAt p u = eqAt (fun j => p j.castSucc) u * (1 + p (Fin.last k)) ∧
      eqAt p (2 ^ k + u) = eqAt (fun j => p j.castSucc) u * p (Fin.last k) := by
  simp only [eqAt_prod, Fin.prod_univ_castSucc, Fin.val_castSucc, Fin.val_last, Nat.testBit_lt_two_pow hu,
    Nat.testBit_two_pow_add_eq, Bool.not_false, Nat.testBit_two_pow_add_gt (Fin.isLt _)]
  simp

/-- The equality weights sum to one over the cube. -/
theorem eqAt_sum : ∀ (k : ℕ) (p : Fin k → F), ∑ o ∈ range (2 ^ k), eqAt p o = 1
  | 0, p => by simp [eqAt_prod]
  | k + 1, p => by
    have two : (2 : F) = 0 := CharP.cast_eq_zero F 2
    rw [pow_succ, mul_two, Finset.sum_range_add]
    rw [Finset.sum_congr rfl fun o h => (eqAt_top p (Finset.mem_range.mp h)).1,
      Finset.sum_congr rfl fun o h => (eqAt_top p (Finset.mem_range.mp h)).2, ← Finset.sum_mul, ← Finset.sum_mul,
      eqAt_sum k]
    linear_combination (p (Fin.last k)) * two

omit [CharP F 2] in
/-- A point on a + b coordinates, at u + 2^a·o with u below 2^a, is its first a coordinates at u times the rest at o. -/
theorem eqAt_add {k a b : ℕ} (hk : k = a + b) (p : Fin k → F) {u : ℕ} (hu : u < 2 ^ a) (o : ℕ) :
    eqAt p (u + 2 ^ a * o) =
      eqAt (fun j : Fin a => p ⟨j.val, by omega⟩) u * eqAt (fun j : Fin b => p ⟨a + j.val, by omega⟩) o := by
  subst hk
  have low : ∀ j : Fin a, (u + 2 ^ a * o).testBit j.val = u.testBit j.val := fun j => by
    have h := Nat.testBit_mod_two_pow (u + 2 ^ a * o) a j.val
    rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hu] at h
    simp [j.isLt] at h
    exact h.symm
  have high : ∀ j : Fin b, (u + 2 ^ a * o).testBit (a + j.val) = o.testBit j.val := fun j => by
    rw [show a + j.val = j.val + a by omega, ← Nat.testBit_div_two_pow, Nat.add_mul_div_left _ _ (Nat.two_pow_pos a),
      Nat.div_eq_of_lt hu, Nat.zero_add]
  rw [eqAt_prod, Fin.prod_univ_add, eqAt_prod, eqAt_prod]
  simp only [Fin.val_castAdd, Fin.val_natAdd, low, high]
  rfl

omit [CharP F 2] in
theorem foldl_add_eq {α : Type} (g : α → F) : ∀ (l : List α) (acc : F),
    l.foldl (fun acc j => acc + g j) acc = acc + (l.map g).sum
  | [], acc => by simp
  | j :: l, acc => by simp [foldl_add_eq g l, add_assoc]

omit [CharP F 2] in
theorem list_sum_range (f : ℕ → F) : ∀ N, ((List.range N).map f).sum = ∑ i ∈ range N, f i
  | 0 => rfl
  | N + 1 => by rw [List.range_succ, List.map_append, List.sum_append, list_sum_range f N, Finset.sum_range_succ]; simp

omit [CharP F 2] in
theorem sum_range_mul (f : ℕ → F) (b : ℕ) : ∀ a, ∑ k ∈ range (a * b), f k = ∑ i ∈ range a, ∑ j ∈ range b, f (i * b + j)
  | 0 => by simp
  | a + 1 => by rw [Nat.succ_mul, Finset.sum_range_add, sum_range_mul f b a, Finset.sum_range_succ]

omit [CharP F 2] in
theorem swap3 {α β γ : Type} {s₁ : Finset α} {s₂ : Finset β} {s₃ : Finset γ} (f : α → β → γ → F) :
    ∑ c ∈ s₁, ∑ i ∈ s₂, ∑ o ∈ s₃, f c i o = ∑ o ∈ s₃, ∑ i ∈ s₂, ∑ c ∈ s₁, f c i o := by
  rw [Finset.sum_comm]
  exact (Finset.sum_congr rfl fun i _ => Finset.sum_comm).trans Finset.sum_comm

/-! ## The extension of a table, block by block -/

theorem Constraints.blocks (S : Constraints) : 2 ^ S.kLog = 2 ^ (S.kLog - 6) * 64 := by
  rw [show (64 : ℕ) = 2 ^ 6 from rfl, ← pow_add, Nat.sub_add_cancel S.six]

omit [CharP F 2] in
/-- A claim's extension, over the blocks o and their bits i. -/
theorem extension_blocks (S : Constraints) (w : Fin 64 → F) (p : Fin (S.m - 6) → F) (x : ℕ → Bool) :
    extension (m := S.m) w p x = ∑ o ∈ range (2 ^ S.blocksLog), ∑ i ∈ range (2 ^ S.kLog),
      if x (o * 2 ^ S.kLog + i) then
        w ⟨i % 64, Nat.mod_lt _ (by decide)⟩ * (eqAt (S.inner p) (i / 64) * eqAt (S.outer p) o) else 0 := by
  have step : ∀ (acc : F) (a : ℕ), (if x a then acc + w ⟨a % 64, Nat.mod_lt _ (by decide)⟩ * eqAt p (a / 64) else acc) =
      acc + if x a then w ⟨a % 64, Nat.mod_lt _ (by decide)⟩ * eqAt p (a / 64) else 0 := fun acc a => by
    split <;> simp
  simp only [extension, step]
  rw [foldl_add_eq, zero_add, list_sum_range, show 2 ^ S.m = 2 ^ S.blocksLog * 2 ^ S.kLog from pow_add .., sum_range_mul]
  refine Finset.sum_congr rfl fun o _ => Finset.sum_congr rfl fun i hi => ?_
  have hi := Finset.mem_range.mp hi
  rw [S.blocks] at hi
  have split : o * 2 ^ S.kLog + i = 64 * (o * 2 ^ (S.kLog - 6)) + i := by rw [S.blocks]; ring
  have mod : (o * 2 ^ S.kLog + i) % 64 = i % 64 := by rw [split, Nat.mul_add_mod]
  have div : (o * 2 ^ S.kLog + i) / 64 = i / 64 + 2 ^ (S.kLog - 6) * o := by
    rw [split, Nat.mul_add_div (by decide)]; ring
  have block : S.m - 6 = (S.kLog - 6) + S.blocksLog := by have := S.six; unfold Constraints.m; omega
  simp only [mod, div, eqAt_add block p (Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])) o]
  rfl

theorem bit_at (S : Constraints) (y : Table S) {o i : ℕ} (ho : o < 2 ^ S.blocksLog) (hi : i < 2 ^ S.kLog) :
    bit y (o * 2 ^ S.kLog + i) = y ⟨o, ho⟩ ⟨i, hi⟩ := by
  have div : (o * 2 ^ S.kLog + i) / 2 ^ S.kLog = o := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (Nat.two_pow_pos _), Nat.div_eq_of_lt hi, Nat.zero_add]
  have mod : (o * 2 ^ S.kLog + i) % 2 ^ S.kLog = i := by rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hi]
  simp [bit, div, mod, ho]

/-- Over a field of characteristic two, a bit of M·x is the sum of the bits M i j·x j. -/
theorem apply_eq {k : ℕ} (M : Fin (2 ^ k) → Fin (2 ^ k) → Bool) (x : Fin (2 ^ k) → Bool) (i : Fin (2 ^ k)) :
    (if apply M x i then (1 : F) else 0) =
      ∑ j, (if M i j then (1 : F) else 0) * if x j then 1 else 0 := by
  have two : (2 : F) = 0 := CharP.cast_eq_zero F 2
  have go : ∀ (l : List (Fin (2 ^ k))) (acc : Bool),
      (if l.foldl (fun acc j => acc ^^ (M i j && x j)) acc then (1 : F) else 0) =
        (if acc then 1 else 0) + (l.map fun j => (if M i j then (1 : F) else 0) * if x j then 1 else 0).sum := by
    intro l
    induction l with
    | nil => simp
    | cons j l ih =>
      intro acc
      rw [List.foldl_cons, ih, List.map_cons, List.sum_cons, ← add_assoc]
      congr 1
      cases acc <;> cases M i j <;> cases x j <;> simp
      linear_combination -two
  rw [apply, go, Fin.sum_univ_def]
  simp

omit [CharP F 2] in
/-- Folded at n coins, the top bit first, a table's entry s is its entries s + 64·u weighted at the coins reversed. -/
theorem fold_eq : ∀ (n : ℕ) (r : Fin n → F) (v : ℕ → F) (s : ℕ),
    fold 64 n r v s = ∑ u ∈ range (2 ^ n), eqAt (fun j => r j.rev) u * v (u * 64 + s)
  | 0, r, v, s => by simp [fold, eqAt_prod]
  | n + 1, r, v, s => by
    simp only [fold]
    rw [fold_eq n, pow_succ, mul_two, Finset.sum_range_add, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun u hu => ?_
    obtain ⟨lo, hi⟩ := eqAt_top (fun j : Fin (n + 1) => r j.rev) (Finset.mem_range.mp hu)
    rw [lo, hi]
    simp only [Fin.rev_castSucc, Fin.rev_last, halve]
    rw [show (2 ^ n + u) * 64 + s = u * 64 + s + 64 * 2 ^ n by ring]
    ring

theorem inner_point {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] (S : Constraints) (r : Fin (S.kLog - 6) → E)
    (ρ : Fin (S.m - 6) → E) :
    S.inner (lincheckPoint S r ρ) = fun j => r j.rev := by
  funext j
  simp only [Constraints.inner, lincheckPoint, j.isLt, ↓reduceDIte]
  congr 1
  ext
  simp only [Fin.val_rev]
  omega

theorem outer_point {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] (S : Constraints) (r : Fin (S.kLog - 6) → E)
    (ρ : Fin (S.m - 6) → E) :
    S.outer (lincheckPoint S r ρ) = S.outer ρ := by
  funext j
  simp [Constraints.outer, lincheckPoint]

omit [CharP F 2] in
theorem witness_at (S : Constraints) (ρ : Fin (S.m - 6) → F) (z : Table S) (c : Fin (2 ^ S.kLog)) :
    lincheckWitness S ρ z c = ∑ o : Fin (2 ^ S.blocksLog), (if z o c then (1 : F) else 0) * eqAt (S.outer ρ) o := by
  simp only [lincheckWitness, c.isLt, ↓reduceIte]
  rw [sum_eq, ← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun o _ => ?_
  rw [bit_at S z o.isLt c.isLt, boole_mul]

omit [CharP F 2] in
theorem circuit_at (lagrange : F → Fin 64 → F) (S : Constraints) (z : F) (ρ : Fin (S.m - 6) → F) (α β : F)
    (c : Fin (2 ^ S.kLog)) :
    lincheckCircuit lagrange S z ρ α β c = (∑ i : Fin (2 ^ S.kLog),
        lagrange z ⟨i.val % 64, Nat.mod_lt _ (by decide)⟩ * eqAt (S.inner ρ) (i.val / 64) *
          ((if S.A i c then (1 : F) else 0) * α + if S.B i c then 1 else 0)) + if c = S.pin then β else 0 := by
  simp only [lincheckCircuit, c.isLt, ↓reduceDIte]
  rw [sum_eq, ← Fin.sum_univ_eq_sum_range]
  congr 1
  · refine Finset.sum_congr rfl fun i _ => ?_
    simp only [i.isLt, ↓reduceDIte, boole_mul]
  · simp [Fin.ext_iff]

/-- **The batch.** On a table that satisfies its constraints, where zerocheck's claims on A·z and B·z are true,
    α·a + b + β is the circuit's table at zerocheck's point against the witness folded over the blocks. -/
theorem batch_eq (lagrange : F → Fin 64 → F) (S : Constraints) (z : Table S) (ev : Evaluations F F S) (α β : F)
    (hz : Satisfies S z) (he : ev.Holds lagrange z) :
    ev.a * α + ev.b + β = sum (64 * 2 ^ (S.kLog - 6))
      fun c => lincheckCircuit lagrange S ev.z ev.ρ α β c * lincheckWitness S ev.ρ z c := by
  have two : (2 : F) = 0 := CharP.cast_eq_zero F 2
  -- zerocheck's claims, block by block and column by column
  have claim : ∀ M : Fin (2 ^ S.kLog) → Fin (2 ^ S.kLog) → Bool,
      extension (m := S.m) (lagrange ev.z) ev.ρ (bit (S := S) fun o => apply M (z o)) =
        ∑ o : Fin (2 ^ S.blocksLog), ∑ i : Fin (2 ^ S.kLog), ∑ c : Fin (2 ^ S.kLog),
          lagrange ev.z ⟨i.val % 64, Nat.mod_lt _ (by decide)⟩ * eqAt (S.inner ev.ρ) (i.val / 64) *
            eqAt (S.outer ev.ρ) o * ((if z o c then (1 : F) else 0) * if M i c then 1 else 0) := by
    intro M
    rw [extension_blocks, ← Fin.sum_univ_eq_sum_range]
    refine Finset.sum_congr rfl fun o _ => ?_
    rw [← Fin.sum_univ_eq_sum_range]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [bit_at S _ o.isLt i.isLt, ← boole_mul, apply_eq, Finset.sum_mul]
    simp only [Fin.eta]
    refine Finset.sum_congr rfl fun c _ => ?_
    ring
  obtain ⟨ha, hb, -⟩ := he
  rw [← ha, ← hb, claim, claim, sum_eq, ← S.blocks.trans (Nat.mul_comm _ _), ← Fin.sum_univ_eq_sum_range]
  simp only [circuit_at, witness_at, add_mul, Finset.sum_add_distrib]
  have pin : (∑ c : Fin (2 ^ S.kLog), (if c = S.pin then β else 0) *
      ∑ o : Fin (2 ^ S.blocksLog), (if z o c then (1 : F) else 0) * eqAt (S.outer ev.ρ) o) = β := by
    simp only [ite_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ite_true, hz.2.1, one_mul]
    rw [Fin.sum_univ_eq_sum_range (fun o => eqAt (S.outer ev.ρ) o), eqAt_sum, mul_one]
  rw [pin]
  congr 1
  symm
  simp only [Finset.sum_mul, Finset.mul_sum]
  refine (swap3 _).trans ?_
  simp only [← Finset.sum_add_distrib]
  refine Finset.sum_comm.trans (Finset.sum_congr rfl fun o _ => Finset.sum_congr rfl fun i _ =>
    Finset.sum_congr rfl fun c _ => ?_)
  ring

omit [CharP F 2] in
/-- The claim the phase leaves is true of the table: the row's entries at the last coin's skip weights are the
    table's extension at the rounds' point. -/
theorem lincheck_holds (lagrange : F → Fin 64 → F) (S : Constraints) (z : Table S) (ev : Evaluations F F S)
    (c : LincheckCoins F S) : (lincheck lagrange S z ev c).1.Holds z := by
  have n64 : ∀ {u s : ℕ}, s < 64 → (u * 64 + s) % 64 = s ∧ (u * 64 + s) / 64 = u := fun h => by omega
  simp only [Claim.Holds, lincheck, lincheckTables]
  rw [extension_blocks, inner_point, outer_point, dot_eq, sum_eq,
    show range (2 ^ S.kLog) = range (2 ^ (S.kLog - 6) * 64) by rw [S.blocks]]
  simp only [fold_eq, Finset.mul_sum, sum_range_mul]
  have wit : ∀ s ∈ range 64, ∀ u ∈ range (2 ^ (S.kLog - 6)),
      skipWeights lagrange c.last s * (eqAt (fun j => c.rounds j.rev) u * lincheckWitness S ev.ρ z (u * 64 + s)) =
        ∑ o ∈ range (2 ^ S.blocksLog), if bit z (o * 2 ^ S.kLog + (u * 64 + s)) then
          lagrange c.last ⟨(u * 64 + s) % 64, Nat.mod_lt _ (by decide)⟩ *
            (eqAt (fun j => c.rounds j.rev) ((u * 64 + s) / 64) * eqAt (S.outer ev.ρ) o) else 0 := by
    intro s hs u hu
    have hs := Finset.mem_range.mp hs
    have hu := Finset.mem_range.mp hu
    have lt : u * 64 + s < 2 ^ S.kLog := by rw [S.blocks]; generalize 2 ^ (S.kLog - 6) = N at hu; omega
    have at64 : (⟨(u * 64 + s) % 64, Nat.mod_lt _ (by decide)⟩ : Fin 64) = ⟨s, hs⟩ := Fin.ext (n64 hs).1
    simp only [lincheckWitness, lt, ↓reduceIte, sum_eq, Finset.mul_sum, skipWeights, hs, ↓reduceDIte, at64,
      (n64 hs).2]
    refine Finset.sum_congr rfl fun o _ => ?_
    split <;> ring
  symm
  rw [Finset.sum_congr rfl fun s hs => Finset.sum_congr rfl fun u hu => wit s hs u hu, swap3]

/-- **The lincheck phase's law**: the check of the phase's own response returns its claim, its one equation holds, and
    the claim is true of a table that satisfies its constraints and zerocheck's claims. -/
theorem lincheck_phase_correct (lagrange : F → Fin 64 → F) : LincheckCorrect lagrange := by
  intro S z ev c hz he
  refine ⟨rfl, ?_, lincheck_holds lagrange S z ev c⟩
  have key := lincheck_correct c.rounds (lincheckCircuit lagrange S ev.z ev.ρ c.α c.β) (lincheckWitness S ev.ρ z)
  rw [← batch_eq lagrange S z ev c.α c.β hz he] at key
  intro e he
  simp only [checkLincheck, lincheck, List.mem_singleton] at he
  subst he
  exact (congrArg (fun p => p.2.1) key).trans (congrArg (fun p => p.2.2) key).symm

end Constructions.FlockTyped
