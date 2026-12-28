import Proofs.Flock.Argument.Spot.Shape
import Proofs.Flock.Argument.Spot.Simulate
import evidence.Reference.Flock.Play

/-!
# ONE accepted run of a compiled graph, read turn by turn

`read_run`: for any source interaction, any prover of its compiled graph and any tape of the verifier's coins, a run
that returns the verdict one has a canonical padded transcript with one message for each turn; the message at a
challenge is the tape's coins at that challenge's index among the challenges, at their width; the message at a reply
is the prover's reply at that reply's index among the replies, on any tape that agrees with the run's at every
earlier challenge (`reply_same`: a prover reads no later coin). Nothing here names SPOT or Flock.
-/

set_option autoImplicit false

namespace FlockArgument.Spot

open Verity Rounds Rounds.Execution Verity.Flock.Argument

theorem sized_some' {c : Option Message} {w : Nat} {z : Message} (h : c.bind (Move.sized w) = some z) :
    c = some z ∧ z.length = w := by
  obtain ⟨m, rfl, sz⟩ := Option.bind_eq_some_iff.mp h
  unfold Move.sized at sz
  split at sz
  · cases sz; exact ⟨rfl, ‹_›⟩
  · cases sz

/-- **ONE accepted run of a compiled graph, turn by turn.** -/
theorem read_run {src : Interaction Ask "prover" "verifier" (Fin 1) Unit} {g : Graph Ask 1}
    (prepared : (normalize src).graph = .ok g) (τ : Strategy) (d : Message) (input : Nat → Provider Ask Id)
    (yes : ((play (τ.answers "prover" input g fun _ => some d) g fun _ => some d).run []).1 () = some [true]) :
    ∃ xs : List Message,
      Normalize.projected (normalize src)
          ((play (τ.answers "prover" input g fun _ => some d) g fun _ => some d).run []).2 =
        some (d, (normalize src).project (d :: xs)) ∧
      (normalize src).canonical (d :: xs) = true ∧
      (normalize src).decide (d :: xs) = true ∧
      xs.length = (kinds src).length ∧
      (∀ (k : Nat) (slot : Ask "verifier" Message × Nat), (kinds src)[k]? = some (some slot) →
        ∃ z, xs[k]? = some z ∧ input (((kinds src).take k).countP Option.isSome) slot.1 = some z ∧
          z.length = slot.2) ∧
      ∀ (k : Nat), (kinds src)[k]? = some none → ∀ input' : Nat → Provider Ask Id,
        (∀ (k' : Nat) (slot : Ask "verifier" Message × Nat), k' < k → (kinds src)[k']? = some (some slot) →
          input' (((kinds src).take k').countP Option.isSome) slot.1 =
            input (((kinds src).take k').countP Option.isSome) slot.1) →
        (τ.answers "prover" input' g fun _ => some d).reply (((kinds src).take k).countP Option.isNone) =
          xs[k]? := by
  obtain ⟨seg, vals, run, -, eq⟩ := graph_turns (p := "prover")
    (τ.answers "prover" input g fun _ => some d) rfl (by decide) (normalize src) prepared (fun _ => some d)
  have one : List.ofFn (fun _ : Fin 1 => some d) = [some d] := by simp
  rw [one] at run eq
  have log := congrArg Prod.snd eq
  have out := congrFun (congrArg Prod.fst eq) ()
  simp only at log out
  rw [out] at yes
  obtain ⟨full, given, verdict⟩ := Option.map_eq_some_iff.mp yes
  have all := mapM_id_some.mp given
  cases full with
  | nil => simp at all
  | cons d' xs =>
    simp only [List.singleton_append, List.map_cons, List.cons.injEq, Option.some.injEq] at all
    obtain ⟨rfl, rfl⟩ := all
    have decided : (normalize src).decide (d :: xs) = true := by simpa using verdict
    have canonical : (normalize src).canonical (d :: xs) = true := (normalize src).canonical_of_decide _ decided
    have ne : ("prover" : Party) ≠ "verifier" := by decide
    have run' : Turns (τ.answers "prover" input g fun _ => some d) "prover" "verifier" (kinds src) [some d] [] seg
        (xs.map some) := run
    refine ⟨xs, ?_, canonical, decided, ?_, ?_, ?_⟩
    · have last : ((play (τ.answers "prover" input g fun _ => some d) g fun _ => some d).run []).2.getLast? =
          some (.turn (nextTurn seg "verifier") "verifier" (some (d :: xs)) (some [true])) := by
        rw [log, given]; simp [decided]
      simp [Normalize.projected, last, guard, Normalized.canonical, (normalize src).canonical_of_decide _ decided]
    · have := run'.length
      simpa using this
    · intro k slot is_
      obtain ⟨z, vz, cz, -⟩ := run'.read_coins ne is_
      have h := sized_some' cz
      exact ⟨z, vz, h.1, h.2⟩
    · intro k is_ input' agree
      obtain ⟨L, hL⟩ : ∃ L, L =
          ((play (τ.answers "prover" input g fun _ => some d) g fun _ => some d).run []).2 := ⟨_, rfl⟩
      rw [← hL] at log
      obtain ⟨i, args, z, at_, vz, np⟩ := run'.read_reply ne is_
      have lt := (List.getElem?_eq_some_iff.mp at_).1
      have atL : L[k]? = some (.turn i "prover" (some args) (some z)) := by
        rw [log, List.getElem?_append_left lt]; exact at_
      have takeL : ∀ k', k' ≤ k → L.take k' = seg.take k' := fun k' le => by
        rw [log]; exact List.take_append_of_le_length (by omega)
      have rs := reply_same τ (p := "prover") (v := "verifier") (by decide) (normalize src) prepared input input'
        (fun _ => some d) (m := k) (i := i) (xs := args) (y := some z) (by rw [← hL]; exact atL)
        (by
          intro k' slot klt is_k
          obtain ⟨zk, vk, ck, nvk⟩ := run'.read_coins ne is_k
          rw [← hL, takeL k' (by omega), nvk]
          exact agree k' slot klt is_k)
      rw [← hL, takeL k (Nat.le_refl _), np] at rs
      rw [vz]
      exact rs

end FlockArgument.Spot
