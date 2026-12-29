import security.Proofs.Finite
import security.Definitions.Correspondence

/-! A fresh ideal hash, at most one prover query per challenge.
Fix all other randomness. A query can depend on the challenge, never on the
fresh oracle. The prover may postprocess the answer, guess, or refuse. -/
set_option autoImplicit false
namespace Verity.IdealHash
variable {C A I G : Type} {n : Nat}

/-- Hash the entire target as one value. -/
def hash (H : C → A → Fin n) (target : C → A) (c : C) := H c (target c)

/-- Exactly the challenges on which the prover supplied the target to the oracle. -/
def supplied (target : C → A) (query : C → Option A) (c : C) :=
  query c = some (target c)

/-- Only two oracle entries can be read. The target digest is uniform.
A different query receives an independent uniform digest. The extra uniform
draw is ignored for an exact or absent query, keeping the denominator fixed. -/
noncomputable def trials (cs : List C) (target : C → A) (query : C → Option A)
    (reply : C → Option (Fin n) → Option (Fin n))
    (accept : (C → A → Fin n) → C → Option (Fin n) → Prop) : Nat := by
  classical
  exact (cs.map fun c => ((List.finRange n).map fun other =>
    hits (List.finRange n) fun expected =>
      let H := fun (_ : C) (v : A) => if v = target c then expected else other
      accept H c (reply c ((query c).map (H c)))).sum).sum

/-- Only the digest comparison below is used to define a win. -/
noncomputable def wins (cs : List C) (target : C → A) (query : C → Option A)
    (reply : C → Option (Fin n) → Option (Fin n)) : Nat :=
  trials cs target query reply fun H c r => r = some (hash H target c)

private theorem guess (v : Option (Fin n)) :
    hits (List.finRange n) (fun d => v = some d) ≤ 1 := by
  cases v with
  | none => simp [hits]
  | some a =>
    rw [hits.count _ (fun d => d == a) (by intro d; simp only [Option.some.injEq, beq_iff_eq]; exact eq_comm),
        ← List.count_eq_countP, (List.nodup_finRange n).count_of_mem (List.mem_finRange a)]
    exact Nat.le_refl _

private theorem sum_bound {B : Type} (l : List B) (f : B → Nat) (k : Nat)
    (h : ∀ b, f b ≤ k) : (l.map f).sum ≤ l.length * k := by
  induction l with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.add_mul, Nat.one_mul]
    have := h x
    omega

/-- The denominator is cs.length * n². If p is the exact-query fraction,
    the acceptance probability is bounded by p + (1 - p)/n. -/
theorem bound (hn : 0 < n) (cs : List C) (target : C → A) (query : C → Option A)
    (reply : C → Option (Fin n) → Option (Fin n)) :
    wins cs target query reply ≤
      n * (cs.length + hits cs (supplied target query) * (n - 1)) := by
  classical
  induction cs with
  | nil => simp [wins, trials, hits]
  | cons c cs ih =>
    unfold wins trials at *
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    have hcount : hits (c :: cs) (supplied target query) =
        hits cs (supplied target query) + if supplied target query c then 1 else 0 := by
      simp [hits,List.countP_cons]
    rw [hcount]
    by_cases h : supplied target query c
    · rw [ite_eq_left h, Nat.add_mul, Nat.one_mul]
      rw [show cs.length + 1 + (hits cs (supplied target query) * (n - 1) + (n - 1)) =
          n + (cs.length + hits cs (supplied target query) * (n - 1)) by omega, Nat.mul_add]
      apply Nat.add_le_add _ ih
      conv => rhs; lhs; rw [← @List.length_finRange n]
      apply sum_bound
      intro d
      exact Nat.le_trans List.countP_le_length (Nat.le_of_eq (@List.length_finRange n))
    · rw [ite_eq_right h, Nat.add_zero, Nat.add_right_comm, Nat.mul_add, Nat.mul_one, Nat.add_comm _ n]
      apply Nat.add_le_add _ ih
      conv => rhs; rw [← Nat.mul_one n]; lhs; rw [← @List.length_finRange n]
      apply sum_bound
      intro d
      unfold supplied at h
      cases he : query c with
      | none => simpa only [Option.map_none,hash,ite_true] using guess (reply c none)
      | some a =>
        have ne : a ≠ target c := fun e => h (he.trans (congrArg some e))
        simp only [Option.map_some,ite_eq_right ne,hash,ite_true]
        exact guess _

/-- The query uses the same ordered source wires in every run where it is made.
    Repeated sources are allowed. -/
def request (τ : C → G → Bool) (wire : I → G) (ask : C → Bool) (c : C) :=
  if ask c then some (τ c ∘ wire) else none

theorem correspondence (target : C → I → Bool) (τ : C → G → Bool)
    (wire : I → G) (ask : C → Bool) (selected : I → Prop) :
    Matches (supplied target (request τ wire ask)) τ target (fun _ => True) selected := by
  intro i _
  refine ⟨wire i, trivial, ?_⟩
  intro c ok
  unfold supplied request at ok
  split at ok
  · exact congrFun (Option.some.inj ok) i
  · contradiction

/-- Reuse any theorem about the raw target. The surviving family consists
    of challenges on which the target was actually queried. -/
theorem transfer (hn : 0 < n) (cs : List C) (target : C → I → Bool)
    (τ : C → G → Bool) (wire : I → G) (ask : C → Bool)
    (reply : C → Option (Fin n) → Option (Fin n)) (selected : I → Prop)
    (k : Nat) {P : (C → Prop) → Prop}
    (raw : ∀ E, Matches E τ target (fun _ => True) selected → hits cs E ≤ k ∨ P E) :
    wins cs target (request τ wire ask) reply ≤ n * (cs.length + k * (n - 1)) ∨
    ∃ E, k < hits cs E ∧ Matches E τ target (fun _ => True) selected ∧ P E := by
  have loc := correspondence target τ wire ask selected
  by_cases few : hits cs (supplied target (request τ wire ask)) ≤ k
  · exact .inl (Nat.le_trans (bound hn cs target _ reply)
      (Nat.mul_le_mul_left n (Nat.add_le_add_left (Nat.mul_le_mul_right _ few) _)))
  · exact .inr ⟨_, Nat.lt_of_not_le few, loc, (raw _ loc).resolve_left few⟩

end Verity.IdealHash
