import verity.protocols.proof.Sampling
import verity.protocols.Dataflow

set_option autoImplicit false
namespace Rounds
open Verity
universe u
/-- One graph for both scheduled and variable-size arguments. The caller
    already fixed the stage-one commitments. Each challenge waits for
    the commitments it samples. -/
def spotStages {Op : Nat → Type u} (first : Op 1) (commit : Op 2) (second : Op 1) :
    Dataflow Op (Fin 1) (Fin 4) :=
  .step first #v[0] <| .step commit #v[0,1] <| .step second #v[2] <| .ret id

variable {I : Inputs} {X A R B : Type}

/-- The three rounds before any base proofs in a fixed schedule.
    The declaration already occupies position zero. -/
def spotPrefix (p v : Party) (witness : I p X) (first second : I v Message × Nat)
    (commit : X → Message → Option Message) : Protocol I :=
  let stages := spotStages (Op := fun n => (Fin n → Nat) → Round I)
    (fun ids => challenge v (List.ofFn ids) first)
    (fun ids => reply p witness (ids 1) commit)
    (fun ids => challenge v (List.ofFn ids) second)
  (scheduleFlat stages (fun op => op) 1 id).get (by rfl) |>.1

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
def checkStatements {p v : Party} (select : (Fin 4 → Message) → Option (List Message))
    (capacity : Nat) (argument : Fin capacity → Interaction I p v (Fin 1) (Fin 1)) :
    Interaction I p v (Fin 4) Unit :=
  let count := fun xs => (select xs).map List.length
  let child := fun i : Fin capacity =>
    let statement : Interaction I p v (Fin 4) (Fin 1) :=
      .apply (.compute fun xs => ((select xs).bind (·[i.val]?)).getD []) id (.ret fun _ => .inr ())
    statement.plug ((argument i).rewire Sum.inr)
  let batch := Move.map capacity id count (fun _ => id) child [true]
  batch.plug <|
    .apply (.compute fun results => [decide (0 < capacity) && (List.ofFn results).all (· == [true])])
      (fun i : Fin capacity => .inr i) (.ret fun _ => .inr ())

/-- The two decoders interpret the public challenges. Only the declaration
    chooses the partition and sampling design. Encoding never changes the
    list of selected children. A batched argument gets the entire list. -/
def spot {p v : Party} (witness : I p X) (first second : I v Message × Nat)
    (width : Nat) (commit : X → A → List B → Option Message)
    (design : Message → Option ((n : B → Nat) × SPOT.SamplingDesign A R n))
    (readFirst : Message → Option A) (readSecond : Message → Option R)
    (encode : Message → Message → A → B → Nat → Option Message)
    (capacity : Nat) (argument : Fin capacity → Interaction I p v (Fin 1) (Fin 1))
    (batchWidth : Option Nat := none) :
    Interaction I p v (Fin 1) Unit :=
  let prepare := fun x (r : Fin 2 → Message) => do
    let ⟨_,s⟩ ← design (r 0)
    let a ← readFirst (r 1)
    commit x a (s.stageOne a)
  let stages : Interaction I p v (Fin 1) (Fin 4) :=
    spotStages (.challenge first) (.reply width witness prepare) (.challenge second)
  let select := fun xs : Fin 4 → Message =>
    spotRequests design readFirst readSecond encode batchWidth (xs 0) (xs 1) (xs 2) (xs 3)
  stages.plug ((checkStatements select capacity argument).rewire Sum.inr)

end Rounds
