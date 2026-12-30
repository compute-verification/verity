module

public import verity.protocols.proof.Sampling
public import verity.protocols.Dataflow

@[expose] public section

set_option autoImplicit false
namespace Rounds
open Verity
universe u
/-- One graph for both scheduled and variable-size arguments. The caller
    already fixed the stage-one commitments. Each challenge waits for
    the commitments it samples. -/
def spotStages {Op : Nat → Type u} (first : Op 1) (commit : Op 2) (second : Op 1) :
    Dataflow (Instruction Op WireFn) (Fin 1) (Fin 4) :=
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
def checkStatements {p v : Party} {k : Nat} (select : (Fin k → Message) → Option (List Message))
    (capacity : Nat) (argument : Fin capacity → Protocol I (Fin 1) (Fin 1) (.publicCoin p v)) :
    Protocol I (Fin k) Unit (.publicCoin p v) :=
  let batch := Protocol.mapActive capacity id select argument [true]
  Verity.Dataflow.comp (.atom (.action (.compute fun results =>
    [decide (0 < capacity) && (List.ofFn results).all (· == [true])]))) batch

/-- The two decoders interpret the public challenges. Only the declaration
    chooses the partition and sampling design. Encoding never changes the
    list of selected children. A batched argument gets the entire list. -/
def spot {p v : Party} (witness : I p X) (first second : I v Message × Nat)
    (width : Nat) (commit : X → A → List B → Option Message)
    (design : Message → Option ((n : B → Nat) × SPOT.SamplingDesign A R n))
    (readFirst : Message → Option A) (readSecond : Message → Option R)
    (encode : Message → Message → A → B → Nat → Option Message)
    (capacity : Nat) (argument : Fin capacity → Protocol I (Fin 1) (Fin 1) (.publicCoin p v))
    (batchWidth : Option Nat := none) :
    Protocol I (Fin 1) Unit (.publicCoin p v) :=
  let prepare := fun x (r : Fin 2 → Message) => do
    let ⟨_,s⟩ ← design (r 0)
    let a ← readFirst (r 1)
    commit x a (s.stageOne a)
  let stages : Protocol I (Fin 1) (Fin 4) (.publicCoin p v) :=
    spotStages (.challenge first) (.reply width witness prepare) (.challenge second)
  let select := fun xs : Fin 4 → Message =>
    spotRequests design readFirst readSecond encode batchWidth (xs 0) (xs 1) (xs 2) (xs 3)
  (checkStatements select capacity argument).comp stages

end Rounds
