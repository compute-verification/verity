module

public import verity.protocols.proof.Sampling
public import verity.protocols.Dataflow

@[expose] public section

set_option autoImplicit false
namespace Rounds
open Verity
open scoped Verity.Dataflow.Program
universe u
/-- One graph for both scheduled and variable-size arguments. The caller
    already fixed the stage-one commitments. Each challenge waits for
    the commitments it samples. -/
def spotStages {Op : Nat → Type u} (first : Op 1) (commit : Op 2) (second : Op 1) :
    Protocol Op (Fin 1) (Fin 4) :=
  .step first #v[0] <| .step commit #v[0,1] <| .step second #v[2] <| .ret id

variable {I : Inputs} {X A R B : Type}

/-- Prepare the exact requests for the base argument. Batching never
    changes the selection. Failure and a successful empty list differ. -/
def packStatements (batchWidth : Option Nat) (ms : List Message) : Option (List Message) :=
  match batchWidth with
  | none => some ms
  | some bits => (SPOT.batch bits ms).map (fun m => [m])

/-- The declaration and three messages determine the exact list of
    requests. Execution, replay and the base error premise use this function. -/
def spotRequests
    (design : Message → Option ((n : B → Nat) × SPOT.SamplingDesign A R n))
    (readFirst : Message → Option A) (readSecond : Message → Option R)
    (encode : Message → Message → A → B → Nat → Option Message)
    (batchWidth : Option Nat) (d first reply second : Message) : Option (List Message) := do
  let ⟨_,s⟩ ← design d
  let a ← readFirst first
  let r ← readSecond second
  let ms ← s.statements a r fun b k => encode d reply a b k.val
  packStatements batchWidth ms

/-- Apply the argument independently to every request and require all
    verdicts. Capacity bounds the number of invocations, including batches. -/
def checkStatements {Op : Nat → Type u} {k : Nat} (select : (Fin k → Message) → Option (List Message))
    (capacity : Nat) (argument : Fin capacity → Protocol Op (Fin 1) (Fin 1)) :
    Protocol Op (Fin k) Unit :=
  Protocol.mapActive capacity id select argument [true] ≫
    .prim (.compute (WireFn.single fun results =>
      [decide (0 < capacity) && (List.ofFn results).all (· == [true])]))

/-- A stage-two commitment depends on the declaration and first challenge. -/
def spotCommit (design : Message → Option ((n : B → Nat) × SPOT.SamplingDesign A R n))
    (readFirst : Message → Option A) (commit : X → A → List B → Option Message)
    (x : X) (d first : Message) : Option Message := do
  let ⟨_, s⟩ ← design d
  let a ← readFirst first
  commit x a (s.stageOne a)

/-- The two decoders interpret the public challenges. Only the declaration
    chooses the partition and sampling design. Encoding never changes the
    list of selected children. A batched argument gets the entire list. -/
def spot {p v : Party} (witness : I p X) (first second : I v Message × Nat)
    (width : Nat) (commit : X → A → List B → Option Message)
    (design : Message → Option ((n : B → Nat) × SPOT.SamplingDesign A R n))
    (readFirst : Message → Option A) (readSecond : Message → Option R)
    (encode : Message → Message → A → B → Nat → Option Message)
    (capacity : Nat) (argument : Fin capacity → Protocol (Send I p v) (Fin 1) (Fin 1))
    (batchWidth : Option Nat := none) :
    Protocol (Send I p v) (Fin 1) Unit :=
  let prepare := fun x (r : Fin 2 → Message) => spotCommit design readFirst commit x (r 0) (r 1)
  let stages : Protocol (Send I p v) (Fin 1) (Fin 4) :=
    spotStages (.verifier first) (.prover width witness prepare) (.verifier second)
  let select := fun xs : Fin 4 → Message =>
    spotRequests design readFirst readSecond encode batchWidth (xs 0) (xs 1) (xs 2) (xs 3)
  stages ≫ checkStatements select capacity argument

end Rounds
