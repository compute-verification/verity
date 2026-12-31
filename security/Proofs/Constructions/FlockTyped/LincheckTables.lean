module

public import Proofs.Constructions.FlockTyped.Algebra.EqualityWeights
public import Proofs.Constructions.FlockTyped.LincheckLaw
public import constructions.FlockTyped.Session

/-! The lincheck phase's tables as sums, at a field: a claim's extension block by block (`extension_blocks`), a table
folded at its coins (`fold_eq`), the witness and the circuit entry by entry (`witness_at`, `circuit_at`), and the
verifier's row as the circuit's table folded (`foldedRow_eq`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

variable {F : Type} [Field F]

/-! ## The extension of a table, block by block -/

theorem Constraints.blocks (S : Constraints) : 2 ^ S.kLog = 2 ^ (S.kLog - 6) * 64 := by
  rw [show (64 : ℕ) = 2 ^ 6 from rfl, ← pow_add, Nat.sub_add_cancel S.six]

/-- A claim's extension, over the blocks o and their bits i. -/
theorem extension_blocks (S : Constraints) (w : Fin 64 → F) (p : Fin (S.m - 6) → F) (x : ℕ → Bool) :
    extension (m := S.m) w p x = ∑ o ∈ range (2 ^ S.blocksLog), ∑ i ∈ range (2 ^ S.kLog),
      if x (o * 2 ^ S.kLog + i) then
        w ⟨i % 64, Nat.mod_lt _ (by decide)⟩ * (eqAt (S.inner p) (i / 64) * eqAt (S.outer p) o) else 0 := by
  rw [extension_sum, show 2 ^ S.m = 2 ^ S.blocksLog * 2 ^ S.kLog from pow_add .., sum_range_mul]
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

/-- Folded at n coins, the top bit first, a table's entry s is its entries s + 64·u weighted at the coins reversed. -/
theorem fold_eq : ∀ (n : ℕ) (r : Fin n → F) (v : ℕ → F) (s : ℕ),
    lincheckFold n r v s = ∑ u ∈ range (2 ^ n), eqAt (fun j => r j.rev) u * v (u * 64 + s)
  | 0, r, v, s => by simp [lincheckFold, foldRounds, eqAt_prod]
  | n + 1, r, v, s => by
    change lincheckFold n _ (halveHigh (64 * 2 ^ n) (r 0) v) s = _
    rw [fold_eq n, pow_succ, mul_two, Finset.sum_range_add, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun u hu => ?_
    obtain ⟨lo, hi⟩ := eqAt_top (fun j : Fin (n + 1) => r j.rev) (Finset.mem_range.mp hu)
    rw [lo, hi]
    simp only [Fin.rev_castSucc, Fin.rev_last, halveHigh]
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

theorem witness_at (S : Constraints) (ρ : Fin (S.m - 6) → F) (z : Table S) (c : Fin (2 ^ S.kLog)) :
    lincheckWitness S ρ z c = ∑ o : Fin (2 ^ S.blocksLog), (if z o c then (1 : F) else 0) * eqAt (S.outer ρ) o := by
  simp only [foldedWitness, c.isLt, ↓reduceIte]
  rw [sum_eq, ← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun o _ => ?_
  rw [bit_at S z o.isLt c.isLt, boole_mul]

/-- Entry s of n after a list of updates, each adding x to one entry. -/
theorem set_foldl_of {α : Type} {n : ℕ} (place : α → ℕ) (lt : ∀ a, place a < n) (x : α → F) (s : ℕ) (hs : s < n) :
    ∀ (l : List α) (out : Vector F n),
      (l.foldl (fun out a => out.set (place a) (out[place a]'(lt a) + x a) (lt a)) out)[s] =
        out[s] + (l.map fun a => if place a = s then x a else 0).sum
  | [], out => by simp
  | a :: l, out => by
    rw [List.foldl_cons, set_foldl_of place lt x s hs l, List.map_cons, List.sum_cons, Vector.getElem_set, ← add_assoc]
    congr 1
    split
    · next h => subst h; rfl
    · simp

/-- Entry s after a list of updates, each adding x to one entry. -/
theorem set_foldl {α : Type} (place : α → ℕ) (lt : ∀ a, place a < 64) (x : α → F) (s : ℕ) (hs : s < 64) :
    ∀ (l : List α) (out : Vector F 64),
      (l.foldl (fun out a => out.set (place a) (out[place a]'(lt a) + x a) (lt a)) out)[s] =
        out[s] + (l.map fun a => if place a = s then x a else 0).sum := set_foldl_of place lt x s hs

/-- **The lincheck phase on its tables' entries**: `lincheckCircuit` and `lincheckWitness`, folded. -/
theorem lincheck_eq (lagrange : F → Fin 64 → F) (S : Constraints) (z : Table S) (ev : Evaluations F F S)
    (c : LincheckCoins F S) : lincheck lagrange S z ev c =
      let folded := lincheckFold (S.kLog - 6) c.rounds (lincheckWitness S ev.ρ z)
      let row := fun s : Fin 64 => folded s.val
      (⟨dot row (skipWeights lagrange c.last), lagrange c.last, lincheckPoint S c.rounds ev.ρ⟩,
        ⟨lincheckMessages (S.kLog - 6) c.rounds (lincheckCircuit lagrange S ev.z ev.ρ c.α c.β) (lincheckWitness S ev.ρ z), row⟩) := by
  simp only [lincheck, memo_fn, entryMod_eqTable, lincheckTables_eq]
  rfl

/-- **The folded row is the circuit's table folded** at the same coins. -/
theorem foldedRow_eq (lagrange : F → Fin 64 → F) (S : Constraints) (z : F) (ρ : Fin (S.m - 6) → F) (α β : F)
    (r : Fin (S.kLog - 6) → F) (s : ℕ) (hs : s < 64) :
    (foldedRow lagrange S z ρ α β r)[s] = lincheckFold (S.kLog - 6) r (lincheckCircuit lagrange S z ρ α β) s := by
  rw [fold_eq, foldedRow]
  simp only [Vector.getElem_ofFn, sum_eq, entryMod_eqTable]
  rfl

variable [CharP F 2]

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

/-! ## The circuit's table -/

/-- A column's bit in a row, over a field of characteristic two: one for each time the row lists it. -/
theorem rowBit_sum {n : ℕ} (row : List (Fin n)) (j : Fin n) :
    (if rowBit row j then (1 : F) else 0) = (row.map fun c => if c = j then (1 : F) else 0).sum := by
  have two : (2 : F) = 0 := CharP.cast_eq_zero F 2
  have cast : (row.map fun c => if c = j then (1 : F) else 0).sum = (row.count j : F) := by
    induction row with
    | nil => simp
    | cons c row ih => rw [List.map_cons, List.sum_cons, ih, List.count_cons]; split <;> simp_all [add_comm]
  rw [cast, rowBit, ← Nat.div_add_mod (row.count j) 2]
  push_cast
  rw [two, zero_mul, zero_add]
  rcases Nat.mod_two_eq_zero_or_one (row.count j) with h | h <;> simp [h]

/-- **The circuit's table, entry by entry**: the sum over the matrices' entries. -/
theorem circuit_at (lagrange : F → Fin 64 → F) (S : Constraints) (z : F) (ρ : Fin (S.m - 6) → F) (α β : F)
    (j : Fin (2 ^ S.kLog)) :
    lincheckCircuit lagrange S z ρ α β j = (∑ i : Fin (2 ^ S.kLog),
        lagrange z ⟨i.val % 64, Nat.mod_lt _ (by decide)⟩ * eqAt (S.inner ρ) (i.val / 64) *
          ((if S.A i j then (1 : F) else 0) * α + if S.B i j then 1 else 0)) + if j = S.pin then β else 0 := by
  let put := fun (x : F) (out : Vector F (2 ^ S.kLog)) (c : Fin (2 ^ S.kLog)) => out.set c.val (out[c.val] + x)
  have putRow : ∀ (x : F) (row : List (Fin (2 ^ S.kLog))) (out : Vector F (2 ^ S.kLog)),
      (row.foldl (put x) out)[j.val] = out[j.val] + x * if rowBit row j then 1 else 0 := fun x row out => by
    rw [set_foldl_of (fun c : Fin (2 ^ S.kLog) => c.val) (fun c => c.isLt) (fun _ => x) j.val j.isLt]
    congr 1
    rw [rowBit_sum]
    induction row with
    | nil => simp
    | cons c row ih =>
      rw [List.map_cons, List.sum_cons, ih, List.map_cons, List.sum_cons, mul_add]
      congr 1
      simp [Fin.ext_iff]
  let e : Fin (2 ^ S.kLog) → F := fun i => lagrange z ⟨i.val % 64, Nat.mod_lt _ (by decide)⟩ * eqAt (S.inner ρ) (i.val / 64)
  have steps : ∀ (l : List (Fin (2 ^ S.kLog))) (out : Vector F (2 ^ S.kLog)),
      (l.foldl (fun out i => (S.rowsB i).foldl (put (e i)) ((S.rowsA i).foldl (put (e i * α)) out)) out)[j.val] =
        out[j.val] + (l.map fun i => e i * ((if rowBit (S.rowsA i) j then (1 : F) else 0) * α +
          if rowBit (S.rowsB i) j then 1 else 0)).sum := by
    intro l
    induction l with
    | nil => simp
    | cons i l ih =>
      intro out
      rw [List.foldl_cons, ih, putRow, putRow, List.map_cons, List.sum_cons]
      ring
  have unfolded : circuitTable lagrange S z ρ α β = [S.pin].foldl (put β) ((List.finRange (2 ^ S.kLog)).foldl
      (fun out i => (S.rowsB i).foldl (put (e i)) ((S.rowsA i).foldl (put (e i * α)) out)) (Vector.replicate _ 0)) := by
    simp only [circuitTable, Fin.foldl_eq_finRange_foldl, List.foldl_cons, List.foldl_nil, Vector.getElem_ofFn,
      entryMod_eqTable, put, e]
  simp only [lincheckCircuit, j.isLt, ↓reduceDIte]
  rw [unfolded, putRow, steps, Vector.getElem_replicate, zero_add, ← Fin.sum_univ_def]
  refine congrArg₂ (· + ·) rfl ?_
  rw [rowBit_sum]
  by_cases h : S.pin = j
  · simp [h]
  · simp [h, Ne.symm h]

end Constructions.FlockTyped
