module

public import security.Proofs.Rendezvous

/-! Commit to an input, receive a challenge, retain the useful result and
    send the chosen response. The arithmetic determines what both results mean. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.Matmul
open Verity Verity.Dataflow

inductive Party | prover | verifier deriving DecidableEq
open Party

variable {X R D C Y T : Type}

/-- The two inputs, three messages and private result have independent types. -/
inductive Wire (X R D C Y T : Type) where
  | input (x : X)
  | coins (r : R)
  | commitment (d : D)
  | challenge (c : C)
  | useful (y : Y)
  | response (t : T)
  | invalid

abbrev Op (V I O : Type) := (I → V) → O → V

variable (commit : X → D) (issue : R → D → C) (f : C → X → Y × T)
local notation "W" => Wire X R D C Y T
local notation "Pair" => Unit ⊕ Unit

/-- The verifier must receive the commitment even if issue ignores it.
    Each party keeps its own input. Only the second result crosses back. -/
def exchange : Dataflow (Placed Party (Op W)) Pair Pair :=
  let declare : Dataflow (Op W) Unit Unit := .atom fun x _ =>
    match x () with
    | .input a => .commitment (commit a)
    | _ => .invalid
  let challenge : Dataflow (Op W) Pair Unit := .atom fun x _ =>
    match x (.inl ()), x (.inr ()) with
    | .coins r, .commitment d => .challenge (issue r d)
    | _, _ => .invalid
  let compute : Dataflow (Op W) Pair Pair := .atom fun x =>
    match x (.inl ()), x (.inr ()) with
    | .input a, .challenge c =>
      let z := f c a
      Sum.elim (fun _ => .useful z.1) (fun _ => .response z.2)
    | _, _ => fun _ => .invalid
  let request := (place prover declare).rewire (@Sum.inl Unit Unit)
  let reply := (place verifier challenge).rewire (Sum.elim (fun _ => .inl (.inr ())) Sum.inr)
  (request.withInput ≫ reply).withInput ≫
    (place prover compute).rewire (Sum.elim (fun _ => .inl (.inl ())) Sum.inr)

def owner : Pair → Party := Sum.elim (fun _ => prover) (fun _ => verifier)

def run (x : X) (r : R) : List (Party × W) × Option (Y × T) :=
  let (sent, result) := (exchange commit issue f).runPair prover verifier owner owner
    (fun g => g) (fun _ => false) (Sum.elim (fun _ => .input x) (fun _ => .coins r))
  (sent, result.bind fun (p,v) =>
    match p ⟨.inl (),rfl⟩, v ⟨.inr (),rfl⟩ with
    | .useful y, .response t => some (y,t)
    | _, _ => none)

set_option maxRecDepth 4096 in
set_option maxHeartbeats 1000000 in
/-- Exact transcript and local outputs for any arithmetic and response transform. -/
theorem run_eq (x : X) (r : R) :
    run commit issue f x r =
      let d := commit x
      let c := issue r d
      let z := f c x
      ([(prover,.commitment d), (verifier,.challenge c), (prover,.response z.2)], some z) := by
  unfold run
  rw [runPair_eq]
  · with_unfolding_all rfl
  · with_unfolding_all rfl
  · change ∀ e ∈ [(⟨prover,verifier,.commitment (commit x)⟩ : Endpoint.Delivery Party W),
        ⟨verifier,prover,.challenge (issue r (commit x))⟩,
        ⟨prover,verifier,.response (f (issue r (commit x)) x).2⟩], _
    simp

/-- Transport local arithmetic theorems through the projected run. -/
theorem result (x : X) (r : R) :
    (run commit issue f x r).2 = some (f (issue r (commit x)) x) :=
  congrArg Prod.snd (run_eq commit issue f x r)

end Constructions.Matmul
