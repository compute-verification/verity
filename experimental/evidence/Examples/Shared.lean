import evidence.Examples.Integrated
import verity.protocols.proof.SPOT

/- One two-by-two product. Each stage-one block is a row, each stage-two
   block is a tile. PoUW nominates the first column. The memory attester
   already holds the registered store. Rows.encode discloses everything
   it encodes. This example checks composition only. -/
set_option autoImplicit false
namespace Exchange.Matrix.Shared
open Verity Verity.Matrix

private abbrev Roots (n : Nat) := Fin n → Bits 16
private def tile (row column : Bool) : Fin 4 :=
  ⟨(if row then 2 else 0) + (if column then 1 else 0), by split <;> split <;> decide⟩

private def operands (left right : Bits 64) : Roots 8 :=
  Fin.addCases (m := 4) (n := 4) (word left) (word right)

-- Four results and the two formed products that PoUW can request.
private def early (i : Fin 6) : Gate :=
  Fin.addCases result (fun j : Fin 2 => raw (tile (j == 1) false)) i

private def formed (roots : Bits 96) (row : Bool) : Bits 16 :=
  word (n := 6) roots (if row then 5 else 4)

private def openRows {n : Nat} (salt : Bits 8) (g : Fin n → Gate)
    (w : Witness) : Message (n*16) :=
  Rows.publish Rows.encode ((w.compute salt).get ∘ g)

private def opens {n : Nat} (roots : Roots n) (reply : Bits (n*16)) : Bool :=
  Rows.check Rows.encode roots id (fun i => Rows.decode (w := 8) (r := 8) (word reply i))

private def read {n : Nat} (reply : Bits (n*16)) (i : Fin n) : UInt8 :=
  byte (Rows.decode (w := 8) (r := 8) (word reply i)).value

-- Both protocols take the same four operands and the same formed product.
private def product (x : Roots 8) (t : Fin 4) (f : Bits 16) : Roots 5 :=
  Fin.addCases (m := 4) (n := 1) (x ∘ Pearl.inputs t) (fun _ => f)

-- Only the second column still needs a commitment after row selection.
private def proof (salt : Expr (Bits 8)) (inputs : Expr (Roots 8))
    (outputs : Expr (Bits 96)) : Script Input Unit := do
  let select := fun (x : Roots 8) (y : Bits 96) (a : Bits 1) (mid : Bits 16) (b : Bits 1) =>
    let t := tile (a 0) (b 0)
    let f := if b 0 then mid else formed y (a 0)
    let roots : Roots 6 := Fin.addCases (m := 5) (n := 1) (product x t f)
      (fun _ => word (n := 6) y (t.castAdd 2))
    some (t,roots)
  let request ← spot prover 1 1
    ((fun s a => openRows s (fun _ : Fin 1 => raw (tile (a 0) true))) <$> salt)
    (select <$> inputs <*> outputs)
  let reply ← message? prover [verifier] ((fun s q w =>
    q.map fun (t,_) => (openRows s (ports t) w).get) <$> salt <*> request)
  check ((fun s q v _ => q.any fun (t,roots) =>
    opens roots v && Pearl.checkTile s t (read v)) <$> salt <*> request <*> reply)

-- A separate challenge chooses either first-column product. The result
-- after peeling and SPOT's choices are absent from this opening.
private def work (salt : Expr (Bits 8)) (inputs : Expr (Roots 8))
    (firstColumn : Expr (Bool → Bits 16)) : Script Input Unit := do
  let row ← random 1
  let gates := fun r => fun j : Fin 5 => ports (tile r false) (j.castAdd 1)
  let verify := fun (s : Bits 8) (x : Roots 8) (f : Bool → Bits 16) (a : Bits 1)
      (reply : Bits 80) (_ : Registration) =>
    let t := tile (a 0) false
    opens (product x t (f (a 0))) reply &&
      (read (n := 5) reply 4 == (Pearl.tile s t (fun j => read (n := 5) reply (j.castAdd 1))).1)
  discard <| checkedMessage prover ((fun s a => openRows s (gates (a 0))) <$> salt <*> row)
    (verify <$> salt <*> inputs <*> firstColumn <*> row)

private def registration (reg : Registration) : Message 64 := pack (Vector.ofFn ∘ reg)

-- The attester compares its store's registration with the verifier's
-- original message. The seed-dependent receipt is a different message.
private def bandwidth (right : Expr (Bits 64)) : Script Input Unit :=
  poub prover memoryAttester (pure fun m => m.audit.seed)
    (fun s w => Store.receipts w.resident s)
    (fun _ _ m => m.audit.position)
    (fun s q w => Store.opening w.resident (Store.plan s (Store.position q)))
    ((fun b s receipts q opening (m : Monitor) =>
      List.ofFn b == List.ofFn (registration (register m.audit.registered)).get &&
      Store.checkPass m.audit m.clock s receipts q opening) <$> right)

def period : Script Input Unit := do
  let right ← message verifier [prover,memoryAttester] (pure registration)
  let compute : Script Input Unit := do
    let left ← publish (pure fun w => Rows.publish Rows.encode (fun i : Fin 4 =>
      (⟨w.resident (i.castAdd 4),fun _ => false⟩ : Rows.Row 8 8)))
    let inputs := operands <$> left <*> right
    let salt ← random 8
    let outputs ← publish ((fun s => openRows s early) <$> salt)
    parallel (proof salt inputs outputs) (work salt inputs (formed <$> outputs))
  parallel compute (bandwidth right)

open Verity.Matrix.Example

private def run (a b r p : Bool) (computeRows : Private := compute data)
    (registered : Store.Data := data) (clock := Store.onTime) :
    Option Bool := do
  let script := build period
  let bit := fun v => (⟨1,fun _ => v⟩ : Σ n, Bits n)
  let coins ← (script.tape [⟨8,bits 173⟩,bit a,bit r,bit b]).toOption
  let monitor : Monitor := ⟨{ Store.audit registered with position := fun _ => p },clock⟩
  let result ← (script.simulate parties
    (fun role _ => assign (⟨computeRows,data⟩ : Witness) (register data) monitor
      (fun _ => [] : Net) role) (fun _ => coins)).toOption
  result.verdict

#guard [false,true].all fun row => [false,true].all fun col =>
  [false,true].all fun workRow => [false,true].all fun position =>
    run row col workRow position == some true

-- Alter the same first-column product. Either sample can catch it.
-- Only SPOT samples the second column. An unsampled change can survive.
#guard [false,true].all fun row => [false,true].all fun col =>
  [false,true].all fun workRow =>
    let play := fun w => run row col workRow false w
    let alter := fun t => change (compute data) (raw t)
    play (alter 0) == some (workRow && (row || col)) &&
    play (alter 1) == some (row || !col)

-- The memory sample opens A. A different B at the attester would pass
-- this opening alone. Comparing with the verifier's B rules it out.
#guard
  let a := Store.audit (changed 4)
  Store.checkPass a Store.onTime a.seed (Store.receipts data a.seed).get (fun _ => true)
    (Store.opening data 0).get &&
  run false false false true (registered := changed 4) == some false &&
  run false false false true (compute (changed 4)) == some false &&
  run false false false true (clock := Store.lateReceipt) == some false

-- Using a prover-to-verifier message in the memory check is invalid.
#guard
  let invalid : Script Input Unit := do
    let b ← publish (pure fun _ => .pure fun _ : Fin 64 => false)
    bandwidth b
  match (build invalid).validate parties with
  | .error "unavailable dependency" => true
  | _ => false

end Exchange.Matrix.Shared
