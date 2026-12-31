module

public import constructions.Flock.Plain.Rounds
public import evidence.Proofs.Flock.Plain.Wiring

@[expose] public section
set_option autoImplicit false
namespace Constructions.Flock.Plain.Linear
open Verity.Dataflow FlockTyped Layout Wiring

variable {E : Type} [Zero E] [Add E] [Mul E] {n : Nat}

omit [Add E] [Mul E] in
private theorem cell (v : Nat → E) (i : Nat) (h : i < 64 * 2 ^ n) :
    extend (restrict n v) i = v i := by simp [extend, restrict, h]

private theorem bounds (i : Nat) (h : i < 64 * 2 ^ n) :
    i < 64 * 2 ^ (n+1) ∧ i + 64 * 2 ^ n < 64 * 2 ^ (n+1) := by
  rw [Nat.pow_succ]
  omega

omit [Mul E] in
private theorem same_sum {f g : Nat → E} {m : Nat} (h : ∀ i, i < m → f i = g i) :
    sum m f = sum m g := by
  have aux (l : List Nat) (hl : ∀ i ∈ l, i < m) :
      l.foldr (fun i s => f i + s) 0 = l.foldr (fun i s => g i + s) 0 := by
    induction l with
    | nil => rfl
    | cons a l ih =>
      rw [List.foldr_cons, List.foldr_cons, h a (hl a (by simp)), ih (fun i hi => hl i (by simp [hi]))]
  exact aux _ (fun i hi => List.mem_range.mp hi)

theorem message_eq (c z : Nat → E) :
    message n (restrict (n+1) c, restrict (n+1) z) = lincheckMessage (64 * 2 ^ n) c z := by
  unfold message lincheckMessage
  apply Prod.ext <;> apply same_sum <;> intro i hi <;>
    simp only [cell _ _ (bounds i hi).1, cell _ _ (bounds i hi).2]

theorem halve_eq (v : Nat → E) (r : E) :
    halve n (restrict (n+1) v) r = restrict n (lincheckHalve n r v) := by
  unfold halve
  funext i
  simp only [restrict, lincheckHalve, halveHigh]
  rw [cell v _ (bounds i i.isLt).1, cell v _ (bounds i i.isLt).2]

variable [Layout E]

def join (n : Nat) (r : E) (v : Wires (Result E n) → Bool) :=
  run (collect (E := E) n) (Sum.elim (encode r) v)

omit [Zero E] [Add E] [Mul E] in
theorem join_eq (r : Fin (n+1) → E) (z : Row E) (a : E) :
    join n (r 0) (encode (z,(fun j : Fin n => r j.succ),a)) = encode (z,r,a) := by
  funext i
  rcases i with (i | ⟨i,b⟩ | i)
  · rfl
  · cases i using Fin.cases <;> rfl
  · rfl

omit [Zero E] [Add E] [Mul E] in
theorem split_eq (r : Fin (n+1) → E) :
    run (split (E := E) n) (encode r) = encode (r 0, fun i : Fin n => r i.succ) := by
  funext i
  cases i <;> rfl

theorem step (c z : Block E (n+1)) (a : E) (r : Fin (n+1) → E) :
    run (rounds (E := E) (n+1)) (encode (c,z,a,r)) =
    join n (r 0) (run (rounds (E := E) n) (encode (halve n c (r 0), halve n z (r 0),
      update a (message n (c,z)) (r 0), fun i : Fin n => r i.succ))) := by
  rw [rounds]
  simp only [name_eq, let_eq, ret_eq, place_eq, Function.id_comp]
  simp -index only [Sum.comp_elim, reassoc, Wiring.fst, Wiring.snd, pair, run_compute, split_eq]
  simp only [foldBoth, entry_ofFn]
  rfl

/-- The verifier's running claim uses precisely the optimized prover's
    polynomials. The row is the complete final prover message. -/
theorem rounds_eq (n : Nat) (c z : Nat → E) (a : E) (r : Fin n → E) :
    run (rounds (E := E) n) (encode (restrict n c, restrict n z, a, r)) =
      encode ((lincheckTables r c z).2, r, lincheckRounds r a (lincheckTables r c z).1) := by
  simp only [lincheckTables_eq]
  induction n generalizing c z a with
  | zero =>
    funext i
    rcases i with (i | i | i)
    · rfl
    · exact Fin.elim0 i.1
    · rfl
  | succ n ih =>
    rw [step, halve_eq, halve_eq, message_eq, ih, join_eq]
    unfold lincheckRounds
    rw [moveRounds_succ]
    rfl
end Constructions.Flock.Plain.Linear
