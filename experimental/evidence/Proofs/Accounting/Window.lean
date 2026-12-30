module

public import security.Proofs.Protocols.Memory
public import evidence.Proofs.Accounting.Sketch
public import security.Proofs.Causality

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

namespace Verity.Store
open Accounting Security

variable {X K : Type} {N : Nat}

private def tailBytes (d : Data) (g : Fin 2) (j : Fin 3) := d (block g j.succ)

private theorem ambiguity (E : Data × X → Prop) :
    possibilities E (fun w => tailBytes w.1) (2^48) := by
  change possibilities E _ (((2^8)^3)^2)
  apply patterns
  intro g
  apply patterns
  intro j
  exact bits E (fun w => tailBytes w.1 g j)

def both (pass : Data × X → Bool → Bool) (w : Data × X) : Prop :=
  ∀ b, pass w b = true

/-- Fix a seed and compare worlds varying the eight-byte store and an
    independent target. Before the position bit, seen determines the table.
    The later opening can depend on the position. Even if recovering the
    target gets the store for free, the same cut must serve both tasks. -/
theorem receipt_bound (worlds : List (Data × X)) (unique : worlds.Nodup)
    (seed : Bits 8) (seen : Data × X → K) (passReceipts : Data × X → Bits 146)
    (pass : Data × X → Bool → Bool)
    (evidence : ∀ w b, pass w b = true → ∃ t v, checkPass
      (audit w.1) t seed (passReceipts w) (fun _ => b) v = true)
    (limit : possibilities (both pass) seen N)
    (early : ∀ u v, both pass u → both pass v → seen u = seen v → passReceipts u = passReceipts v)
    (target : ∀ u v, both pass u → both pass v → seen u = seen v → u.1 = v.1 → u.2 = v.2) :
    hits worlds (both pass) ≤ N * 2^48 := by
  have exactTable (w) (ok : both pass w) : passReceipts w = (receipts w.1 seed).get := by
    have replies (b : Bool) := evidence w b (ok b)
    let t := fun b => (replies b).choose
    let v := fun b => (replies b).choose_spec.choose
    exact receipts_fixed (audit w.1) seed (passReceipts w) t v
      (fun b => (replies b).choose_spec.choose_spec)
  apply memory worlds unique limit (ambiguity _) passReceipts early _ target
  intro u v a b same tail
  rw [exactTable u a,exactTable v b] at same
  exact sketch_identifies same (fun g j => congrFun (congrFun tail g) j)

theorem fresh_position (worlds : List (Data × X)) (pass : Data × X → Bool → Bool) :
    (worlds.flatMap fun w => [false,true].map (Prod.mk w)).countP
      (fun p => pass p.1 p.2) ≤ worlds.length + hits worlds (both pass) := by
  induction worlds with
  | nil => simp [hits]
  | cons w ws ih =>
    have iff' : both pass w ↔ pass w false = true ∧ pass w true = true := by
      simp [both,Bool.forall_bool]
    simp only [List.flatMap_cons,List.countP_append,List.length_cons,hits,List.countP_cons,
      decide_eq_true_eq,iff'] at ih ⊢
    simp only [List.map_cons,List.map_nil] at ih
    cases f : pass w false <;> cases t : pass w true <;>
      simp [f,t] <;> omega

/-- A deterministic consequence only when all 2^64 stores times all
    2^x targets succeed on both positions. Count all information that can
    reach the receipt, including data-dependent schedules and side inputs. -/
theorem necessary {x s b c : Nat}
    (worlds : List (Data × X)) (pass : Data × X → Bool → Bool)
    (population : worlds.length = 2^(64+x))
    (success : ∀ w ∈ worlds, both pass w)
    (bound : (worlds.flatMap fun w => [false,true].map (Prod.mk w)).countP
      (fun p => pass p.1 p.2) ≤ worlds.length + 2^(s+b+c+48)) :
    16+x ≤ s+b+c := by
  have count (ws : List (Data × X)) (all : ∀ w ∈ ws, both pass w) :
      (ws.flatMap fun w => [false,true].map (Prod.mk w)).countP
        (fun p => pass p.1 p.2) = ws.length + ws.length := by
    induction ws with
    | nil => rfl
    | cons w ws ih =>
      rw [List.forall_mem_cons] at all
      rw [List.flatMap_cons,List.countP_append,ih all.2]
      simp only [List.map_cons,List.map_nil,
        List.countP_cons,List.countP_nil,List.length_cons,all.1 false,all.1 true,
        ite_true]
      omega
  rw [count worlds success] at bound
  have h := Nat.le_of_add_le_add_left bound
  rw [population,Nat.pow_le_pow_iff_right (by decide : 1 < 2)] at h
  omega

end Verity.Store
