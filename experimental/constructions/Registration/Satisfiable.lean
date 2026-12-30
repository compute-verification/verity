module

public import constructions.Registration.Honest
public import constructions.Registration.Sound

/-! The hypotheses of `head_binds` and of `registeredAtSetup` hold together with no collision: a log of two
    values under a hash that is its text, so that the conclusion is that the logs are one. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.Registration
open Verity Rounds

/-- A digest that is the text hashed: the values registered so far, the last first. -/
def Listed.scheme : Scheme (List Nat × Nat) (List Nat) (Option (List Nat × Nat)) (List Nat) where
  hash
    | none => []
    | some (p, v) => (v + 1) :: p
  genesis := none
  text := some
  previous := (·.1)
  start := []
  admit s e := if e.2 ∈ s then none else some (e.2 :: s)
  complete s := !s.isEmpty
  cited _ _ := true
  read _ := none
  text_inj _ _ := Option.some.inj
  genesis_ne _ := nofun

/-- The toy hash is injective, so its finder never returns a break. -/
theorem Listed.no_break (log log' : List (List Nat × Nat)) : findBreak Listed.scheme log log' = none := by
  refine Option.not_isSome_iff_eq_none.mp fun found => ?_
  obtain ⟨c, hc⟩ := Option.isSome_iff_exists.mp found
  refine c.differ ?_
  have same := c.same
  match c.left, c.right, same with
  | none, none, _ => rfl
  | none, some _, same => cases same
  | some _, none, same => cases same
  | some (p, v), some (p', v'), same =>
    simp only [Listed.scheme, List.cons.injEq, Nat.add_right_cancel_iff] at same
    rw [same.1, same.2]

/-- **The hypotheses of `head_binds` hold together with the break absent**: a log of two entries folds to a
    head, and no log whatever collides with it, so the conclusion is that the log is the head's one log.
    The toy scheme's honest run is accepted. -/
theorem satisfiable : ∃ (log : List (List Nat × Nat)) (h : List Nat) (s : List Nat), 1 < log.length ∧
    fold Listed.scheme log = some (h, s) ∧ Listed.scheme.complete s = true ∧
    (∀ log', findBreak Listed.scheme log log' = none) ∧
    (∀ log' s', fold Listed.scheme log' = some (h, s') → log' = log) ∧
    Toy.verdict (Toy.spell (Toy.chained [5, 9])) (Common.word 4 9) = some [true] := by
  have folds : fold Listed.scheme [([], 5), ([6], 9)] = some ([10, 6], [9, 5]) := by decide
  exact ⟨_, _, _, by decide, folds, rfl, Listed.no_break _, fun log' s' ok =>
    (head_binds ok folds).resolve_right (by simp [Listed.no_break]), by decide +kernel⟩

/-- **The hypotheses of `registeredAtSetup` hold together** over two runs of different logs, each of whose one
    registered gate holds the last value registered. `reads` is a hypothesis still to be proved of a real run. -/
theorem setup_satisfiable :
    let log : Bool → List (List Nat × Nat) := fun w => [([], if w then 5 else 9)]
    let state : Bool → List Nat := fun w => [if w then 5 else 9]
    (∀ w, fold Listed.scheme (log w) = some ([(if w then 5 else 9) + 1], state w)) ∧
      (∀ u v : Bool, findBreak Listed.scheme (log u) (log v) = none) ∧
      (∀ w, Security.Registered (fun _ : Unit => (state w).headD 0) (fun _ : Unit => some ()) fun _ => (state w).headD 0) ∧
      log true ≠ log false :=
  ⟨by decide, fun _ _ => Listed.no_break _ _, fun _ _ _ _ => rfl, by decide⟩

end Constructions.Registration
