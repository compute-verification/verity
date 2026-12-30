module

public import security.Proofs.Rendezvous
public import verity.protocols.Composition

/-! Commit to an input, receive a challenge, retain the useful result and
    send the chosen response. The arithmetic determines what both results mean. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.Common
open Verity Verity.Dataflow

open Rounds (Party LocalFn commitChallengeRespond)

variable {X R D C Y T : Type}

/-- The two inputs, three messages and private result have independent types. -/
inductive ExchangeWire (X R D C Y T : Type) where
  | input (x : X)
  | coins (r : R)
  | commitment (d : D)
  | challenge (c : C)
  | useful (y : Y)
  | response (t : T)
  | invalid

variable (commit : X → D) (issue : R → D → C) (f : C → X → Y × T)
local notation "W" => ExchangeWire X R D C Y T
local notation "Pair" => Unit ⊕ Unit

/-- The verifier must receive the commitment even if issue ignores it.
    Each party keeps its own input. Only the second result crosses back. -/
def runExchange (x : X) (r : R) : List (Party × W) × Option (Y × T) :=
  let declare : Program (LocalFn W) Party Unit Unit := .prim fun x _ =>
    match x () with
    | .input a => .commitment (commit a)
    | _ => .invalid
  let challenge : Program (LocalFn W) Party Pair Unit := .prim fun x _ =>
    match x (.inl ()), x (.inr ()) with
    | .coins r, .commitment d => .challenge (issue r d)
    | _, _ => .invalid
  let compute : Program (LocalFn W) Party Pair Pair := .prim fun x =>
    match x (.inl ()), x (.inr ()) with
    | .input a, .challenge c =>
      let z := f c a
      Sum.elim (fun _ => .useful z.1) (fun _ => .response z.2)
    | _, _ => fun _ => .invalid
  let graph := commitChallengeRespond "prover" "verifier" declare challenge compute
  let owner : Pair → Party := Sum.elim (fun _ => "prover") (fun _ => "verifier")
  let (sent, result) := runPair "prover" "verifier" owner owner
    (fun g => g) (fun _ => false) graph (Sum.elim (fun _ => .input x) (fun _ => .coins r))
  (sent, result.bind fun (p,v) =>
    match p ⟨.inl (),rfl⟩, v ⟨.inr (),rfl⟩ with
    | .useful y, .response t => some (y,t)
    | _, _ => none)

set_option maxRecDepth 4096 in
set_option maxHeartbeats 1000000 in
/-- Exact transcript and local outputs for any arithmetic and response transform. -/
theorem runExchange_eq (x : X) (r : R) :
    runExchange commit issue f x r =
      let d := commit x
      let c := issue r d
      let z := f c x
      ([("prover",.commitment d), ("verifier",.challenge c), ("prover",.response z.2)], some z) := by
  dsimp only [runExchange]
  erw [runPair_eq]
  · with_unfolding_all rfl
  · with_unfolding_all rfl
  · change ∀ e ∈ [(⟨"prover","verifier",.commitment (commit x)⟩ : Endpoint.Delivery Party W),
        ⟨"verifier","prover",.challenge (issue r (commit x))⟩,
        ⟨"prover","verifier",.response (f (issue r (commit x)) x).2⟩], _
    simp

/-- Transport local arithmetic theorems through the projected run. -/
theorem runExchange_result (x : X) (r : R) :
    (runExchange commit issue f x r).2 = some (f (issue r (commit x)) x) :=
  congrArg Prod.snd (runExchange_eq commit issue f x r)

end Constructions.Common
