module

public import constructions.FlockTyped.OpeningProver
public import constructions.FlockTyped.LincheckCircuitLaw
public import verity.circuits.Serialization

/-! The opening's lane scan and terminal inner product use the same three
arithmetic gates as the sumchecks, evaluated in the quadratic extension.
One wire carries a pair of base field elements. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity.Circuit

def Arithmetic.reload {I O : Shape} (p : Arithmetic.Circuit I O) : Option (Arithmetic.Circuit I O) :=
  Program.deserialize p.serialize

namespace Lanes
open Arithmetic Linear
open scoped Program

abbrev State := Scalar.sum Pair

/-- Lincheck reads q(1). The opening sends q(0), so supply claim + q(0).
Carry the next message forward unchanged. -/
def step : Circuit (State.sum State) (State.sum Scalar) :=
  program ((claim,a,b),r,next) do
    let atOne ← add (claim,a)
    let (value,issued) ← advance (claim,(atOne,b),r)
    return ((value,next),issued)

def accumulate : Circuit (Scalar.sum Pair) Pair :=
  program (s,x,y) do
    let t ← mul (x,y)
    let v ← add (s,t)
    return (v,v)

variable {E : Type} [Zero E] [Add E] [Mul E] [Extension E]

def fields (s : Wide E × Said E) : State.Pos → Wide E :=
  Sum.elim (scalar s.1) (pair s.2.1 s.2.2)

def read (x : State.Pos → Wide E) : Wide E × Said E :=
  (x (.inl 0), x (.inr (.inl 0)), x (.inr (.inr 0)))

def next (s t : Wide E × Said E) : Wide E × Said E :=
  (lane s.1 s.2 t.1,t.2)

theorem step_eq (s t : Wide E × Said E) :
    run step (Sum.elim (fields s) (fields t)) ∘ Sum.inl = fields (next s t) := by
  have h : run step (Sum.elim (fields s) (fields t)) =
      Sum.elim (fields (next s t)) (scalar t.1) := by
    unfold step run
    have plus : run add (pair s.1 s.2.1) = scalar (s.1+s.2.1) := funext (runAdd _)
    refine Program.run_call plus ?_
    refine Program.run_call (advance_eq s.1 (s.1+s.2.1) s.2.2 t.1) ?_
    rw [Program.run_ret]
    simp only [Program.inputs_pair, Program.inputs_left, Program.inputs_right,
      Program.inputs_id, Sum.elim_inl, Sum.elim_inr]
    rfl
  rw [h,Sum.elim_comp_inl]

/-- Zip deliberately stops at the shorter list, as the typed verifier does.
The independent shape check still sees the original lengths. -/
def move (p : Circuit (State.sum State) (State.sum Scalar))
    (s : Wide E × Said E) (ms : List (Said E)) (rs : List (Wide E)) : Wide E × Said E :=
  let xs := rs.zip ms
  let x := Sum.elim (fields s) fun (i,j) => fields (xs.get i) j
  read (run (Program.scan xs.length p) x ∘ Sum.inl)

theorem move_eq : move (E := E) step = fun s ms rs => lanes s ms rs := by
  funext s ms rs
  simp only [move]
  erw [Program.run_scan_foldl step fields fields next step_eq (rs.zip ms) s]
  change (rs.zip ms).foldl next s = lanes s ms rs
  induction rs generalizing s ms with
  | nil => cases ms <;> rfl
  | cons r rs ih =>
    cases ms with
    | nil => rfl
    | cons m ms => exact ih (next s (r,m)) ms

theorem accumulate_eq (s : Wide E) (xy : Wide E × Wide E) :
    run accumulate (Sum.elim (scalar s) (pair xy.1 xy.2)) ∘ Sum.inl =
      scalar (s + xy.1 * xy.2) := by
  funext i
  simp only [accumulate,run,Function.comp_apply,Program.run_let,Program.run_ret,Program.feed]
  simp -index [← run.eq_def,runMul,runAdd,pair,scalar]

def term (weight : Nat → Wide E) (word : List E) (i : Nat) : Wide E × Wide E :=
  (⟨word.getD (2*i) 0,word.getD (2*i+1) 0⟩,weight i)

def finish (p : Circuit (Scalar.sum Pair) Pair)
    (ext : Nat) (weight : Nat → Wide E) (word : List E) (claim : Wide E) : List (Equation E) :=
  let xy := term weight word
  let xs := List.range (2^ext)
  let x := Sum.elim (scalar (0 : Wide E)) fun (i,j) => pair (xy (xs.get i)).1 (xy (xs.get i)).2 j
  let lhs := run (Program.scan xs.length p) x (.inl 0)
  [(lhs.c0,claim.c0),(lhs.c1,claim.c1)]

theorem finish_eq : finish (E := E) accumulate = lastEquation (E := E) (A := E) := by
  funext ext weight word claim
  let xy := term weight word
  have h := Program.run_scan_foldl (eval := @eval (Wide E) _ _ _) (test := fun _ => false)
    accumulate scalar (fun i => pair (xy i).1 (xy i).2)
    (fun s i => s + (xy i).1 * (xy i).2) (fun s i => accumulate_eq s (xy i))
    (List.range (2^ext)) 0
  exact congrArg (fun g => [((g 0).c0,claim.c0),((g 0).c1,claim.c1)]) h

end Lanes
end Constructions.FlockTyped
