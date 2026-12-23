import verity.protocols.Dataflow

set_option autoImplicit false
namespace Rounds
open Verity
universe u
/-- One graph for both scheduled and variable-size arguments. The caller
    already fixed the stage-one commitments. Each challenge waits for
    the commitments it samples. -/
def spotStages {Op : Nat → Type u} (first commit second : Op 1) :
    Dataflow Op (Fin 1) (Fin 4) :=
  .step first #v[0] <| .step commit #v[1] <| .step second #v[2] <| .ret id

variable {I : Inputs} {X : Type}

/-- The argument gets the next index, the prover's two samples and
    the verifier's four statement inputs. -/
def spot (p v : Party) (witness : I p X) (first second : I v Message × Nat)
    (commit : X → Message → Option Message)
    (base : Nat → List Nat → List Nat → Protocol I) : Protocol I :=
  let stages := spotStages (Op := fun n => (Fin n → Nat) → Round I)
    (fun ids => challenge v (List.ofFn ids) first)
    (fun ids => reply p witness (ids 0) commit)
    (fun ids => challenge v (List.ofFn ids) second)
  let (prefixRounds,_) := (scheduleFlat stages (fun op => op) 1 id).get (by rfl)
  prefixRounds ++ base 4 [1,3] [0,1,2,3]

/-- The selection is a deterministic function of the two commitments
    and two challenges. Each invocation gets exactly one statement.
    The checker rejects an absent, empty or oversized selection. -/
def spotMap {p v : Party} (witness : I p X) (first second : I v Message × Nat)
    (width : Nat) (commit : X → Message → Option Message)
    (capacity : Nat) (select : (Fin 4 → Message) → Option (List Message))
    (argument : Fin capacity → Interaction I p v (Fin 1) (Fin 1)) :
    Interaction I p v (Fin 1) Unit :=
  let stages : Interaction I p v (Fin 1) (Fin 4) := spotStages (.challenge first)
    (.reply width witness fun x r => commit x (r 0)) (.challenge second)
  let count := fun xs => (select xs).bind fun ss => if ss.isEmpty then none else some ss.length
  let child := fun i : Fin capacity =>
    let statement : Interaction I p v (Fin 4) (Fin 1) :=
      .apply (.compute fun xs => ((select xs).bind (·[i.val]?)).getD []) id (.ret fun _ => .inr ())
    statement.plug ((argument i).rewire Sum.inr)
  let batch := Move.map capacity id count (fun _ => id) child [true]
  stages.plug <| (batch.rewire Sum.inr).plug <|
    .apply (.compute fun results => [decide (0 < capacity) && (List.ofFn results).all (· == [true])])
      (fun i : Fin capacity => .inr i) (.ret fun _ => .inr ())

end Rounds
