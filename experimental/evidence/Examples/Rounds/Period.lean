module

public import evidence.Examples.Rounds.Disclosure
public import evidence.Examples.Rounds.Matrix
public import evidence.Examples.Rounds.Composition
public import verity.protocols.accounting.Attestation
public import verity.protocols.accounting.memory.PoUS
public import verity.protocols.accounting.memory.PoUB

@[expose] public section

namespace Rounds.Examples.Matrix
open Verity
open Verity.Matrix

def checkRead (i : Fin 2) (elapsed : Nat) (rows : Store.Data) (xs : List Message) :=
  (do
    let [q,r] := xs | none
    let clock : Store.Clocks := ⟨fun _ => elapsed,0,0,0⟩
    return Store.checkRead (Store.audit rows) clock i (← unpack 3 q) (← unpack 8 r) : Option Bool).getD false

def space : Protocol (Local Input) (Fin 1) Unit :=
  pous "P" "A" "V" 2 .witness (fun i => (.address i,3)) .read
    (fun x q => do return List.ofFn (x (Store.address (← unpack 3 q))))
    (fun i elapsed => onStatement readStore (checkRead i elapsed))

def checkPass (times : Nat × Nat × Nat) (rows : Store.Data) (xs : List Message) :=
  (do
    let (start,boundary,received) := times
    let clock : Store.Clocks := ⟨fun _ => 0,start,boundary,received⟩
    let [s,r,q,o] := xs | none
    return Store.checkPass (Store.audit rows) clock (← unpack 8 s) (← unpack 146 r)
      (← unpack 1 q) (← unpack 32 o) : Option Bool).getD false

def bandwidth : Protocol (Local Input) (Fin 1) Unit :=
  poub "P" "A" "V" .witness (.seed,8) .position .pass
    (fun x s => do return List.ofFn (Store.receipts x (← unpack 8 s)).get)
    (fun q _ _ => some (List.ofFn q))
    (fun x s q => do
      let i := Store.plan (← unpack 8 s) (Store.position (← unpack 1 q))
      return List.ofFn (Store.opening x i).get)
    (fun times => onStatement readStore (checkPass times))

/-- The attester supplies one public table before either challenge.
    Both checks use that table. Only the verifier compares it with the declaration. -/
def memory : Except String (Protocol (Local Input) (Fin 1) Unit) :=
  memoryAccounting "A" "V" .stored store space bandwidth
    (onStatement readCommitments fun d xs => xs == [storeRoots d])

def checkTraffic (d : Commitments) (msg : Message) :=
  (unpack (Link.slots.length * 13 + 1) msg).any (Link.check (k := 12) d)

def traffic : Protocol (Local Input) (Fin 1) Unit :=
  network "N" "V" .traffic (fun obs => List.ofFn (Link.report obs).get) readCommitments
    checkTraffic

-- These labels let the example's proofs locate each child under reordering.
-- Only the protocols participate in execution.
def audits : Except String (List (String × Protocol (Local Input) (Fin 1) Unit)) := do
  return [("registration",registration), ("compute",← compute), ("memory",← memory), ("network",traffic)]

def combinedGraph (argument := proofGraph) (publish := roots) := do
  period (I := Input) "V" (Protocol.source "P" .witness publish) permitted argument ((← audits).map Prod.snd)

def combined (argument := proofGraph) (publish := roots) :=
  (combinedGraph argument publish).bind lower

open Dataflow in
theorem workIssued (tiles : List (Fin 4)) :
    VerifierRounds ((lower (work tiles)).toOption.get (by
      simp only [work, pouw, ticketAndOpening, Protocol.live, expand, Send.placed, Placed.withInput, atom, withInput,
        Internal.splice, rewire, comp, mapActions, Send.native]
      rfl)) "V" [(.salt,8),(.tile,2)] := by
  simp only [work, pouw, ticketAndOpening, Protocol.live, expand, Send.placed, Placed.withInput, atom, withInput,
    Internal.splice, rewire, comp, mapActions, Send.native]
  exact ⟨rfl,rfl,_,_,rfl⟩

-- Forwarding a registration value cannot fill a challenge slot.
example : ¬VerifierRounds ((lower registration).toOption.get (by rfl)) "V" [(.stageOne,2)] := by
  intro ok
  let asksRegistration : Round Input → Bool
    | ⟨_,_,.ask .registration,_,_⟩ => true
    | _ => false
  have same := congrArg (fun rs => rs.head?.map asksRegistration) ok.2.1
  exact (by decide : some true ≠ some false) same

def wrapped : Except String (Protocol (Local Input) (Fin 1) Unit) := do
  let check := fun xs => [onStatement readCommitments checkFrames (List.ofFn xs)]
  let inner := Verity.Dataflow.comp (.atom (.compute (WireFn.single check))) proofBody
  inner |> recurse Input.blind (fun i m _ => (i == 0) :: m) (discloseGraph "P" "V")

end Rounds.Examples.Matrix
