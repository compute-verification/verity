module

public import security.Proofs.Structured
public import constructions.FlockTyped.RingSwitchProgram
public import constructions.FlockTyped.ZerocheckSession

/-! Both projections exist for every public size. The equality table is built
recursively. Its entire computation stays with the prover. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Switch
open Verity.Circuit.Program

theorem exchange_projects (k d : Nat) : Projectable some (exchange k d) := by
  unfold exchange
  apply Projectable.let
  · apply Projectable.mapWith
    unfold oneClaim
    exact Projectable.let (Projectable.annotate _ rfl rfl)
      (Projectable.let (Projectable.annotate _ rfl rfl)
      (Projectable.let (Projectable.annotate _ rfl rfl) Projectable.ret))
  exact Projectable.let (Projectable.annotate _ rfl rfl) Projectable.ret

end Constructions.FlockTyped.Switch

namespace Constructions.FlockTyped.Linear
open Verity.Dataflow.Projection

theorem equality_local (n : Nat) :
    localTo prover ((equality n).graph.filterMapAnnotations some) = true := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [equality]
    exact congrArg (fun b => true && (b && true)) ih

end Constructions.FlockTyped.Linear

namespace Constructions.FlockTyped.Zerocheck
open Verity.Circuit.Program
open Verity.Dataflow.Projection
open Constructions.FlockTyped.Linear

private theorem quadratic_local (n : Nat) :
    localTo prover ((quadratic n).graph.filterMapAnnotations some) = true :=
  congrArg (fun b => b && true) (equality_local n)

private theorem rows_local (n : Nat) :
    localTo prover ((rows n).graph.filterMapAnnotations some) = true :=
  congrArg (fun b => b && true) (equality_local n)

private theorem rounds_project (n : Nat) : Projectable some (rounds n) := by
  induction n with
  | zero => exact Projectable.ret
  | succ n ih =>
    rw [rounds]
    iterate 3 apply Projectable.let Projectable.ret
    apply Projectable.let (Projectable.annotate _ rfl (quadratic_local n))
    iterate 3 apply Projectable.let (Projectable.annotate _ rfl rfl)
    apply Projectable.let ih
    exact Projectable.let Projectable.ret Projectable.ret

theorem session_projects (n : Nat) : Projectable some (session n) := by
  unfold session
  apply Projectable.let (Projectable.annotate _ rfl rfl)
  apply Projectable.let (Projectable.annotate _ rfl (rows_local n))
  iterate 5 apply Projectable.let (Projectable.annotate _ rfl rfl)
  apply Projectable.let (rounds_project n)
  iterate 3 apply Projectable.let (Projectable.annotate _ rfl rfl)
  exact Projectable.ret

end Constructions.FlockTyped.Zerocheck
