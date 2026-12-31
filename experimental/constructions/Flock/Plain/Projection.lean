module

public import constructions.Flock.Plain.Protocol
public import constructions.Flock.Plain.Endpoints

/- Port orders for Core projection. Each recursive program needs one
   induction over its public shape. Layout supplies all the base cases. -/
@[expose] public section
set_option autoImplicit false
set_option synthInstance.maxSize 2048
namespace Constructions.Flock.Plain
open Verity.Dataflow FlockTyped Party
local infixr:25 " ⟶ " => Flow

def descendOrder {A B : Type} [Layout A] [Layout B]
    (T : Nat → Type) [∀ n, Layout (T n)]
    (step : ∀ n, (T (n+1) × A) ⟶ (T n × B))
    (order : ∀ n, (placed (step n)).Orders) : ∀ n, (placed (descend T step n)).Orders
  | 0 => ()
  | n+1 => ((),order n,descendOrder T step order n,(),())

def zeroOrder (S : Constraints) : (placed (zerocheck S)).Orders := by
  have h := descendOrder ZeroCheck.State ZeroCheck.step (by intro n; deriveOrders) (S.m-6)
  repeat' first | assumption | refine Prod.mk ?_ ?_
  all_goals deriveOrders

def switchOrder (S : Constraints) : (placed (ringSwitch S)).Orders := by
  have h := descendOrder (fun n => Vec n Switch.Slice) Switch.step (by intro n; deriveOrders) S.claims
  repeat' first | assumption | refine Prod.mk ?_ ?_
  all_goals deriveOrders

namespace PCS
def laneOrder (a : Level) (split : Bool) : (placed (lanes a split)).Orders :=
  descendOrder (fun n => State (a.cols+n)) (laneStep a.cols split) (by intro n; deriveOrders) a.lanes

def levelOrder : ∀ a ls, (placed (levels a ls)).Orders
  | a, [] => by
    have h := laneOrder a false
    repeat' first | assumption | refine Prod.mk ?_ ?_
    all_goals deriveOrders
  | a, b :: rest => by
    have h := laneOrder a true
    have ih := levelOrder b rest
    repeat' first | assumption | refine Prod.mk ?_ ?_
    all_goals deriveOrders

def openOrder (S : Constraints) : (placed (opening S)).Orders := by
  have h := levelOrder (top S) (rest S)
  repeat' first | assumption | refine Prod.mk ?_ ?_
  all_goals deriveOrders
end PCS

def repeatOrder (S : Constraints) : (placed (repeatProof S)).Orders := by
  have z := zeroOrder S
  have l := Linear.ports weights S (foldedRow weights S)
  have r := switchOrder S
  have o := PCS.openOrder S
  repeat' first | assumption | refine Prod.mk ?_ ?_
  all_goals deriveOrders

def flockPorts (S : Constraints) : (placed (flock S)).Orders := by
  have h := repeatOrder S
  repeat' first | assumption | refine Prod.mk ?_ ?_
  all_goals deriveOrders

def peers (S : Constraints) :=
  project? (owners (Witness := Table S) (Tape := PCS.Blinds S) (Points := LinkPoints E S)
    (Challenges := Challenges S)) verdict (placed (flock S)) (flockPorts S)
end Constructions.Flock.Plain
