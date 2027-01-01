module
public import Proofs.Constructions.FlockTyped.OpeningQueryDraws

public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Common

variable {F : Type} {xs ys : List F}

theorem draws_perm (p : xs.Perm ys) (n : Nat) : (draws xs n).Perm (draws ys n) := by
  induction n with
  | zero => exact .refl _
  | succ n ih => exact p.flatMap fun _ _ => ih.map _

private theorem seqs_perm (p : xs.Perm ys) (n : Nat) : (seqs xs n).Perm (seqs ys n) := by
  rw [seqs_draws,seqs_draws]
  exact (draws_perm p n).map _

private theorem query_perm (p : xs.Perm ys) (lv : Level) :
    (everyQuery xs lv).Perm (everyQuery ys lv) :=
  (seqs_perm p _).flatMap fun _ _ => (seqs_perm p _).flatMap fun _ _ => p.map _

private theorem fold_perm (p : xs.Perm ys) (lv next : Level) :
    (everyFold xs lv next).Perm (everyFold ys lv next) := by
  have ws : (wides xs).Perm (wides ys) :=
    (p.flatMap fun _ _ => p.map _).map _
  have ss : ((seqs xs (next.cols + 4)).flatMap fun z => xs.map fun b => (z,b)).Perm
      ((seqs ys (next.cols + 4)).flatMap fun z => ys.map fun b => (z,b)) :=
    (seqs_perm p _).flatMap fun _ _ => p.map _
  exact (seqs_perm ws _).flatMap fun _ _ => (seqs_perm ss _).flatMap fun _ _ => (query_perm p _).map _

private theorem opening_perm (p : xs.Perm ys) (sch : List Level) (S : Constraints) :
    (everyOpening xs sch S).Perm (everyOpening ys sch S) := by
  have ws : (wides xs).Perm (wides ys) := (p.flatMap fun _ _ => p.map _).map _
  let rows := fun (es : List F) (is : List Nat) =>
    vectors (is.map fun i => everyFold es (sch.getD i noLevel) (sch.getD (i+1) noLevel))
  have folds (is : List Nat) : (rows xs is).Perm (rows ys is) := by
    induction is with
    | nil => exact .refl _
    | cons i is ih => exact (fold_perm p _ _).flatMap fun _ _ => ih.map _
  exact (seqs_perm p _).flatMap fun _ _ => p.flatMap fun _ _ =>
    (folds _).flatMap fun _ _ => (seqs_perm ws _).flatMap fun _ _ => (query_perm p _).map _

theorem everySession_perm (p : xs.Perm ys) (S : Constraints) :
    (everySession xs S).Perm (everySession ys S) := by
  have z : (zerocheckDraws xs S).Perm (zerocheckDraws ys S) :=
    (draws_perm p _).flatMap fun _ _ => p.flatMap fun _ _ => (draws_perm p _).map _
  have l : (lincheckDraws xs S).Perm (lincheckDraws ys S) :=
    p.flatMap fun _ _ => p.flatMap fun _ _ => p.flatMap fun _ _ => (draws_perm p _).map _
  have r : (ringSwitchDraws xs S).Perm (ringSwitchDraws ys S) :=
    (draws_perm (draws_perm p _) _).flatMap fun _ _ => (draws_perm p _).map _
  have rep : (everyRepetition xs (schedule S.m) S).Perm (everyRepetition ys (schedule S.m) S) :=
    z.flatMap fun _ _ => (l.flatMap fun _ _ => r.flatMap fun _ _ => (opening_perm p _ S).map _).map _
  exact (draws_perm (draws_perm p _) _).flatMap fun _ _ => rep.flatMap fun _ _ => rep.map _

end Constructions.FlockTyped
