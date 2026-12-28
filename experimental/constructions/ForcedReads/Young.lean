import constructions.ForcedReads.Runs

/-! `YoungWriter`, split by kind. Its first half, that whether a write is the writer's does not vary
    with the memory, holds of the run's writer (`RunWriter`), which restricts no device
    (`timed_of_run`). Its second half, that the writer's data at a young pair are K-bit words
    (`YoungData`), is a restriction on what earlier passes put out: without it the count fails
    (`Toy.wide_not_writer`, evaluated). It would hold of every device under a protocol whose write takes a
    K-bit block (the commitment and the codec at a write read K bits of its data); this one's write takes
    any data. ONE execution. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity
open Verity.PoUS

section
variable {N n R Z Q D k Load space b : Nat}

/-- Whether the write that drew key u is the writer's does not vary with the memory. -/
def Device.Timed (dev : Device (N*n) R Z Q D k Load space b) : Prop :=
  ∀ M M' u, (dev.prior M u).isSome = (dev.prior M' u).isSome

/-- **The young pairs' data are K-bit words**: at each pair of `opens` not credited, the writer's data
    of the write its key is of is below 2^K on every memory of the family. -/
def Device.YoungData (dev : Device (N*n) R Z Q D k Load space b) (events : List Event)
    (family : List (Fin (N*n) → Fin Q)) (credit : Fin (N*n) → Bool) (K : Nat) : Prop :=
  ∀ σ ∈ dev.opens, credit σ = false → ∀ M ∈ family, ∀ p,
    dev.prior M (origin events (σ.val % n)) = some p → p.1 < 2^K

/-- **`YoungWriter` is `Timed` and `YoungData`.** No other assumption. -/
theorem youngWriter_of (dev : Device (N*n) R Z Q D k Load space b) (events : List Event)
    {family : List (Fin (N*n) → Fin Q)} {credit : Fin (N*n) → Bool} {K : Nat}
    (timed : dev.Timed) (width : dev.YoungData events family credit K) :
    YoungWriter dev events family credit K := by
  intro σ o c
  by_cases some : ∃ M ∈ family, (dev.prior M (origin events (σ.val % n))).isSome
  · obtain ⟨M0,_,s0⟩ := some
    refine .inr fun M m => ?_
    have s := (timed M M0 (origin events (σ.val % n))).trans s0
    obtain ⟨p,hp⟩ := Option.isSome_iff_exists.mp s
    exact ⟨p,hp,width σ o c M m p hp⟩
  · refine .inl fun M m => ?_
    cases hp : dev.prior M (origin events (σ.val % n)) with
    | none => rfl
    | some _ => exact absurd ⟨M,m,by simp [hp]⟩ some

/-- **The run's writer is `Timed`.** ONE execution: a write is the writer's when it is of an earlier
    pass, which the events say. -/
theorem timed_of_runWriter (H0 : Fin Z × Fin Q → Fin D) (passes : List (List Event))
    (sts : List (Stage N n R Z Q D k Load space b)) (slots : 0 < N*n) (writer : RunWriter H0 passes sts slots)
    {p : Nat} {st : Stage N n R Z Q D k Load space b} (at_ : sts[p]? = some st) : st.dev.Timed := by
  intro M M' u
  rw [writer p st at_ M u,writer p st at_ M' u]
  split <;> rfl

/-- **Every pass's device of a run is `Timed`, for every history**, when in every execution each
    pass's writer is the run's. ONE execution; no other assumption. -/
theorem timed_of_run (events : List (List Event)) (dev : List (Pass R Z D) → Device (N*n) R Z Q D k Load space b)
    (H0 : Fin Z × Fin Q → Fin D) (reveal : List (Pass R Z D) → Oracles (N*n) Q R D → Nat → List Nat)
    (slots : 0 < N*n) (writer : ∀ ys, RunWriter H0 events (stagesOf dev reveal ys) slots) (zpos : 0 < Z)
    (dpos : 0 < D) (h : List (Pass R Z D)) : (dev h).Timed := by
  let y : Pass R Z D := (fun _ => ⟨0,zpos⟩,fun _ => ⟨0,dpos⟩,0)
  have at_ : (stagesOf dev reveal (h ++ [y]))[h.length]? = some ⟨dev h,y.1,y.2.1,y.2.2,reveal h⟩ := by
    simp [stagesOf]
  exact timed_of_runWriter H0 events _ slots (writer _) at_

/-- **The headline's `YoungWriter` from the run's writer and `YoungData`**: what is left of it is
    `YoungData` alone. ONE execution. -/
theorem youngWriter_of_run (events : List (List Event)) (dev : List (Pass R Z D) → Device (N*n) R Z Q D k Load space b)
    (H0 : Fin Z × Fin Q → Fin D) (reveal : List (Pass R Z D) → Oracles (N*n) Q R D → Nat → List Nat)
    (slots : 0 < N*n) (writer : ∀ ys, RunWriter H0 events (stagesOf dev reveal ys) slots) (zpos : 0 < Z)
    (dpos : 0 < D) (family : List (Fin (N*n) → Fin Q)) (credit : List (Pass R Z D) → Fin (N*n) → Bool) (K : Nat)
    (width : ∀ h, (dev h).YoungData (upTo events h.length) family (credit h) K) (h : List (Pass R Z D)) :
    YoungWriter (dev h) (upTo events h.length) family (credit h) K :=
  youngWriter_of _ _ (timed_of_run events dev H0 reveal slots writer zpos dpos h) (width h)

end

end Constructions.ForcedReads
