import security.Properties.Interaction
import verity.protocols.accounting.compute.PoUW

/-! A deviating prover runs through Core's runtime unchanged. -/
namespace Rounds.Examples.Deviation

inductive Request : Party → Type → Type where
  | witness : Request "P" Bool
  | salt : Request "V" Message
  | sample : Request "V" Message

/-- Registered workload, salt, commitment, sample, opening, verdict. The
    verdict compares the opening with the commitment. -/
def audit : Protocol Request :=
  ⟨"V", [], .none, fun _ _ => some [true], false⟩ ::
    pouw "P" "V" .witness .salt .sample (fun x _ => some [x]) (fun x _ _ => some [x])
      fun xs => match xs with
        | [_, _, c, _, o] => c == o
        | _ => false

def answers : Answers Request := fun {_ _} r => match r with
  | .witness => some true
  | .salt => some [false]
  | .sample => some [true]

def verdict (A : Strategy) : Option (Option Message) :=
  ((audit.deviate "P" A).trial answers).map (·[5]?.join)

-- The prover sees the salt when it commits, and both challenges when it opens.
#guard audit.received "P" 2 == [1] && audit.received "P" 4 == [1,3]
-- Honest, a faithful deviation, and an opening that contradicts the commitment.
#guard (audit.trial answers).map (·[5]?.join) == some (some [true])
#guard verdict (fun _ _ => some [true]) == some (some [true])
#guard verdict (fun i _ => some [i == 2]) == some (some [false])
-- The verifier's view never holds the prover's witness, only its messages.
#guard (audit.trial answers).map (audit.view "V") ==
  some [some [true], some [false], some [true], some [true], some [true], some [true]]

end Rounds.Examples.Deviation
