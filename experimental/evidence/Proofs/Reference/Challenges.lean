module

public import security.Proofs.Protocols.Recursion
public import evidence.Reference.Recursion
public import verity.protocols.accounting.compute.PoUW

@[expose] public section
set_option autoImplicit false
namespace Rounds
variable {I : Inputs} {p v : Party} {X : Type}

/-- SPOT prepends two challenges to the entire base argument schedule.
    The witness and the choice of intermediate commitments do not enter it. -/
theorem spot_reference_schedule (separate : p ≠ v) (witness : I p X)
    (first second : I v Message × Nat) (commit : X → Message → Option Message)
    (base : RoundList I)
    {schedule : List (I v Message × Nat)}
    (rest : VerifierRounds base v schedule) :
    VerifierRounds (spotPrefix p v witness first second commit ++ base) v (first :: second :: schedule) := by
  change VerifierRounds ([challenge v [0] first, reply p witness 1 commit, challenge v [2] second] ++
    base) v (first :: second :: schedule)
  have ne : base ≠ [] := by
    intro empty
    obtain ⟨args,f,h⟩ := rest.2.2
    simp [empty] at h
  obtain ⟨len,agree,args,f,last⟩ := rest
  refine ⟨?_,?_,args,f,?_⟩
  · simp [List.dropLast_cons_of_ne_nil ne,challenge,reply,Protocol.Op.read,Protocol.Op.ofFn,Protocol.Op.wire,Protocol.Op.number,separate,len]
  · simp [List.dropLast_cons_of_ne_nil ne,challenge,reply,Protocol.Op.read,Protocol.Op.ofFn,Protocol.Op.wire,Protocol.Op.number,separate]
    exact agree
  · simp [List.getLast?_cons,last]

open Verity.Dataflow in
theorem pouw_reference_schedule (separate : p ≠ v) (witness : I p X)
    (salt sample : I v Message × Nat) (form : X → Message → Option Message)
    (opening : X → Message → Message → Option Message) (check : List Message → Bool)
    {g : RoundList I} (built : lower (pouw p v witness salt sample form opening check) = .ok g) :
    VerifierRounds g v [salt,sample] := by
  simp only [pouw, ticketAndOpening, Protocol.live, Protocol.Op.placed, Placed.withInput, expand, atom, withInput,
    Internal.splice, rewire, comp, mapActions, Protocol.Op.native] at built
  change (Except.ok [challenge v [0] salt, reply p witness 1 form,
    challenge v [2] sample, (Protocol.Op.read₂ p witness opening).wire (fun i => if i.val == 0 then 1 else 3),
    verdict v [0,1,2,3,4] check] : Except String _) = Except.ok g at built
  cases built
  refine ⟨?_,?_,_,check,rfl⟩ <;>
    simp [reply,Protocol.Op.read,Protocol.Op.read₂,Protocol.Op.ofFn,Protocol.Op.wire,Protocol.Op.number,challenge,separate,List.dropLast]

end Rounds
