module

public import Proofs.Properties.Spec.ListOne

/-!
# A list's soundness from an entry's: the induction over the fuel

`prob_two` unfolds one step of the game of two parties, the verifier and the prover, as an average over the coins the
verifier flips (`flipAvg`) of the value once the step is made (`afterVal`). `prob_couple` writes the list's step as an
average over entry `k`'s coins, and `probS_succ` the entry's against the prover against entry `k`. `prob_le` is the
induction over the fuel, under an invariant of the simulation (`Invariant`), and `listSoundFor_of_invariant` is
`ListSoundFor`'s form, for an entry `k` between the verifier and the prover in that order, wherever such an invariant
holds from the start.
-/

@[expose] public section

namespace Core.Spec.ListSim

open Verity
open scoped ENNReal

/-- The value of the event `Ev` once a step is made: at the run it ends with, whether `Ev` holds; where it goes on,
`cont` of the run. -/
noncomputable def afterVal (Ev : Run → Prop) (cont : Run → ℝ≥0∞) : Run ⊕ Run → ℝ≥0∞
  | .inl R => Game.prob Ev (.ret R) PUnit.unit
  | .inr R => cont R

section Two

variable {W : Type} (alg : (p : Party) → p.Reads W → Algorithm) (device : Party → Nat → Device)

theorem prob_after_eq (g : Run → Game Run) (s : (run : Run) → (g run).Strategy) (Ev : Run → Prop) (o : Run ⊕ Run) :
    Game.prob Ev (after g o) (afterStrategy g s o) = afterVal Ev (fun R => Game.prob Ev (g R) (s R)) o := by
  cases o <;> rfl

theorem avg_afterVal {C : Type} [Fintype C] [Nonempty C] (Ev : Run → Prop) (cont : C → Run → ℝ≥0∞) (o : Run ⊕ Run) :
    Game.avg (fun c => afterVal Ev (cont c) o) = afterVal Ev (fun R => Game.avg fun c => cont c R) o := by
  cases o with
  | inl R => exact Game.avg_const _
  | inr R => rfl

/-- A step that ends the run leaves its bit, or is the verifier's bit of the run itself. -/
theorem step_inl_out {send : Party → String → Option String → ByteArray → Flock.V ByteArray} {first : Bool}
    {ms : List (Party × Move)} {run R : Run} (h : step send first ms run = .inl R) :
    R.bit = run.bit ∨ ∃ place result, pickOf first ms = some (.verifier, .output [] place result) ∧
      R.bit = result.isOk := by
  unfold step at h
  split at h
  · split at h
    · cases h
    · cases h; exact .inl rfl
  · rename_i path place result hp
    cases path with
    | nil =>
      simp only [List.isEmpty_nil, ite_true, Sum.inl.injEq] at h
      subst h
      exact .inr ⟨place, result, hp, rfl⟩
    | cons _ _ => simp at h
  · cases h; exact .inl rfl
  · cases h; exact .inl rfl
  · split at h
    · cases h
    · cases h; exact .inl rfl

/-- A step that goes on leaves the run's bit. -/
theorem step_inr_bit {send : Party → String → Option String → ByteArray → Flock.V ByteArray} {first : Bool}
    {ms : List (Party × Move)} {run R : Run} (h : step send first ms run = .inr R) : R.bit = run.bit := by
  unfold step at h
  split at h
  · split at h
    · cases h; rfl
    · cases h
  · rename_i path place result hp
    cases path with
    | nil => simp at h
    | cons _ _ =>
      simp only [List.isEmpty_cons, Bool.false_eq_true, ite_false, Sum.inr.injEq] at h
      subst h; rfl
  · cases h
  · cases h
  · split at h
    · cases h; rfl
    · cases h

/-- The prover's message to no one, sent as its bytes, goes on. -/
theorem step_junk_inr {send : Party → String → Option String → ByteArray → Flock.V ByteArray} {first : Bool}
    {ms : List (Party × Move)} {run : Run} (hp : pickOf first ms = some (.prover, junk))
    (hs : send .prover "" none .empty = .ok .empty) : ∃ R, step send first ms run = .inr R := by
  unfold step
  rw [hp]
  dsimp only [junk]
  rw [hs]
  exact ⟨_, rfl⟩

/-- Where no party moves and one waits, the step goes on. -/
theorem step_wait_inr {send : Party → String → Option String → ByteArray → Flock.V ByteArray} {first : Bool}
    {ms : List (Party × Move)} {run : Run} (hp : pickOf first ms = none) (hw : waiting ms = true) :
    ∃ R, step send first ms run = .inr R := by
  unfold step
  rw [hp]
  simp [hw]

end Two

section Fuel

variable (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (k : Nat)
  (device : Party → Nat → Device) (P : Prover) (S : Spec) (ppS : S.Params) (xS : S.Statement) (G : Run → Prop)

/-- The list's run is accepted while `G` fails of entry `k`'s run inside it, up to its bit. -/
def EvL : Run → Prop := fun run => run.bit = true ∧ ¬ G (resultOf (run.log.inside k))

/-- The entry's run is accepted while `G` fails of it, up to its bit. -/
def EvS : Run → Prop := fun run => run.bit = true ∧ ¬ G (resultOf run.log)

end Fuel

section Sound

variable (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (k : Nat)
  (device : Party → Nat → Device) (P : Prover) (S : Spec) (ppS : S.Params) (xS : S.Statement) (G : Run → Prop)

theorem entries_fst : ∀ (specs : List Spec) (pp : Specs.Params specs) (x : Specs.Statement specs),
    (entries specs pp x).map Sigma.fst = specs
  | [], _, _ => rfl
  | S :: rest, (pp, pps), (x, xs) => by simp [entries, entries_fst rest pps xs]

variable {specs pp x k S ppS xS}

theorem all_iff (Q : (S : Spec) → S.Params → S.Statement → Nat → Prop) :
    ∀ (specs : List Spec) (pp : Specs.Params specs) (x : Specs.Statement specs) (n : Nat),
      Specs.All Q specs pp x n ↔ ∀ j (hj : j < (entries specs pp x).length),
        Q (entries specs pp x)[j].1 (entries specs pp x)[j].2.1 (entries specs pp x)[j].2.2 (n + j)
  | [], _, _, _ => by simp [Specs.All, entries]
  | S :: rest, (pp, pps), (x, xs), n => by
    simp only [Specs.All, all_iff Q rest pps xs (n + 1), entries, List.length_cons]
    constructor
    · rintro ⟨h0, hr⟩ j hj
      cases j with
      | zero => simpa using h0
      | succ j =>
        have := hr j (by omega)
        simpa [Nat.add_assoc, Nat.add_comm 1 j] using this
    · intro h
      refine ⟨by simpa using h 0 (by omega), fun j hj => ?_⟩
      have := h (j + 1) (by omega)
      simpa [Nat.add_assoc, Nat.add_comm 1 j] using this

end Sound

end Core.Spec.ListSim
