import evidence.Examples.Rounds.Matrix
import evidence.Examples.Rounds.Composition
import verity.protocols.accounting.Attestation
import verity.protocols.accounting.memory.PoUS
import verity.protocols.accounting.memory.PoUB

namespace Rounds.Examples.Matrix
open Verity
open Verity.Matrix

def checkRead (i : Fin 2) (elapsed : Nat) (rows : Store.Data) (xs : List Message) :=
  (do
    let [q,r] := xs | none
    let clock : Store.Clocks := ⟨fun _ => elapsed,0,0,0⟩
    return Store.checkRead (Store.audit rows) clock i (← unpack 3 q) (← unpack 8 r) : Option Bool).getD false

def space : Protocol Input :=
  pous "P" "A" "V" 2 .witness .address .read
    (fun x q => do return List.ofFn (x (Store.address (← unpack 3 q))))
    (fun i elapsed => onStatement readStore (checkRead i elapsed))

def checkPass (times : Nat × Nat × Nat) (rows : Store.Data) (xs : List Message) :=
  (do
    let (start,boundary,received) := times
    let clock : Store.Clocks := ⟨fun _ => 0,start,boundary,received⟩
    let [s,r,q,o] := xs | none
    return Store.checkPass (Store.audit rows) clock (← unpack 8 s) (← unpack 146 r)
      (← unpack 1 q) (← unpack 32 o) : Option Bool).getD false

def bandwidth : Protocol Input :=
  poub "P" "A" "V" .witness .seed .position .pass
    (fun x s => do return List.ofFn (Store.receipts x (← unpack 8 s)).get)
    (fun q _ _ => some (List.ofFn q))
    (fun x s q => do
      let i := Store.plan (← unpack 8 s) (Store.position (← unpack 1 q))
      return List.ofFn (Store.opening x i).get)
    (fun times => onStatement readStore (checkPass times))

/-- The attester supplies one public table before either challenge.
    Both checks use that table. Only the verifier compares it with the declaration. -/
def memory : Except String (Protocol Input) := do
  let tests ← interleave [space,bandwidth] 1
  let probes ← (source "A" .stored store).connect 1 tests
  let same := verdict (I := Input) "V" [0,1] (onStatement readCommitments fun d xs => xs == [storeRoots d])
  (probes.under 1 ++ [same]).conjunction "V" 1

def checkTraffic (d : Commitments) (msg : Message) :=
  (unpack (Link.slots.length * 13 + 1) msg).any (Link.check (k := 12) d)

def traffic : Protocol Input :=
  network "N" "V" .traffic (fun obs => List.ofFn (Link.report obs).get) readCommitments
    checkTraffic

-- These labels let the example's proofs locate each child under reordering.
-- Only the protocols participate in execution.
def audits : Except String (List (String × Protocol Input)) := do
  return [("registration",registration), ("compute",← compute), ("memory",← memory), ("network",traffic)]

def combined (argument := proof) (publish := roots) := do
  period (I := Input) "V" (source "P" .witness publish) permitted argument ((← audits).map Prod.snd)

def coins (request : Input "V" Message) : Prop :=
  request = .stageOne ∨ request = .stageTwo

theorem issued : Challenges proof "V" coins := by
  simp [Challenges,proof,spot,frames,challenge,verdict,coins]

-- Forwarding registered rows is a distinct action from forwarding coins.
example : ¬Challenges registration "V" coins := by
  intro h
  simp [Challenges,registration,verdict] at h
  obtain ⟨k,hk,bad⟩ := h
  let isReg : Round Input → Bool
    | ⟨_,_,.ask .registration,_,_⟩ => true
    | _ => false
  have eq := congrArg isReg bad
  rcases hk with rfl | rfl <;> contradiction

def wrapped :=
  hide "P" "V" proof issued (fun i m => (i == 0) :: m) (disclose "P") 1

end Rounds.Examples.Matrix
