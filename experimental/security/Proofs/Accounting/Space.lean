module

public import security.Proofs.Protocols.Memory
public import security.Proofs.Causality
public import security.Proofs.Accounting.Storage

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

namespace Verity.Storage
open Accounting PoUS

variable {X K : Type} {n q N : Nat}
private abbrev World (n q : Nat) (X : Type) := (Fin n → Fin q) × X

/-- Fix the machine, prior public information and randomness outside the
    list. Vary the store and the other target. Count worlds where at most
    e addresses fail and the other target can be recovered as well. -/
theorem space (worlds : List (World n q X)) (unique : worlds.Nodup)
    (seen : World n q X → K) (predict : K → Fin n → Fin q)
    (pass : World n q X → Fin n → Bool) (e : Nat)
    (sound : Reads Prod.fst (predict ∘ seen) pass)
    (limit : possibilities (fun w => high e (pass w) = true) seen N)
    (target : ∀ u v, high e (pass u) = true → high e (pass v) = true →
      seen u = seen v → u.1 = v.1 → u.2 = v.2) :
    worlds.countP (high e ∘ pass) ≤ N * (n*q+1)^e := by
  classical
  let good := fun w => high e (pass w) = true
  have cover (w) (h : good w) :=
    correction (e := e) (predict (seen w)) w.1 (pass w) (sound w) (of_decide_eq_true h)
  let code := fun w => if h : good w then (cover w h).choose
    else (⟨0,Nat.pow_pos (by omega)⟩ : Fin ((n*q+1)^e))
  have get (w) (h : good w) : recover (e := e) (predict (seen w)) (code w) = w.1 := by
    simp only [code,dite_eq_left h]
    exact (cover w h).choose_spec
  have cost : possibilities good code ((n*q+1)^e) :=
    ⟨List.finRange _,by simp,fun _ _ => List.mem_finRange _⟩
  rw [← hits.count worlds (high e ∘ pass) (event := good) (fun _ => Iff.rfl)]
  apply memory worlds unique limit cost (fun w => predict (seen w))
    (fun _ _ _ _ eq => congrArg predict eq) _ target
  intro u v a b same extra
  rw [← get u a,← get v b,same,extra]

/-- With one fresh uniform address, keep every outcome in the denominator.
    Pass may also require a deadline, a resource cap and a correct answer
    to an independent task. This profile pays for all help needed by
    predict across the possible addresses. -/
theorem fresh (worlds : List (World n q X)) (unique : worlds.Nodup)
    (seen : World n q X → K) (predict : K → Fin n → Fin q)
    (pass : World n q X → Fin n → Bool) (e : Nat)
    (sound : Reads Prod.fst (predict ∘ seen) pass)
    (limit : possibilities (fun w => high e (pass w) = true) seen N)
    (target : ∀ u v, high e (pass u) = true → high e (pass v) = true →
      seen u = seen v → u.1 = v.1 → u.2 = v.2) :
    (worlds.flatMap fun w => (List.finRange n).map (Prod.mk w)).countP
      (fun t => pass t.1 t.2) ≤
      (n-(e+1)) * worlds.length + (e+1) * (N * (n*q+1)^e) :=
  Nat.le_trans (one_read worlds pass e) (Nat.add_le_add_left
    (Nat.mul_le_mul_left _ (space worlds unique seen predict pass e sound limit target)) _)

end Verity.Storage
