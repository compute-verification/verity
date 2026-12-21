import verity.runtime.Runtime
import verity.protocols.accounting.network.Network
import verity.protocols.accounting.memory.PoUS
import verity.protocols.accounting.memory.PoUB
import verity.protocols.proof.Recursion
import evidence.Examples.Matrix.Run

/- Complete CPU example. Use the existing circuit, arithmetic, row commitments
   and device measurements. Both arguments here are transparent test systems. -/
namespace Exchange.Matrix
open Verity (Bits Message)
open Verity.Matrix
open Verity hiding Bits Message

structure Witness where
  compute : Private
  resident : Verity.Store.Data

structure Monitor where
  audit : Verity.Store.Audit
  clock : Verity.Store.Clocks

abbrev Input := roles Witness Registration Monitor Net

def memoryAccounting : Script Input Unit := do
  pous 2 (fun i => pure fun m => some (m.audit.addressChallenge i))
    (fun q w => .pure (w.resident (Store.address q)))
    (fun i => pure fun address response m => Store.checkRead m.audit m.clock i address response)
  poub (pure fun m => m.audit.seed)
    (fun s w => Store.receipts w.resident s)
    (fun _ _ m => m.audit.position)
    (fun s q w => Store.opening w.resident (Store.plan s (Store.position q)))
    (pure fun s receipts q opening m => Store.checkPass m.audit m.clock s receipts q opening)

def networkAccounting (roots : Expr Verity.Matrix.Payload) : Script Input Unit :=
  networkReport (pure Link.report)
    ((fun d r _ => Link.check (k := 16) d r)
      <$> roots)

private def plain {I : Inputs} (claim : Expr (I verifier → Request))
    (witness : Expr (I prover → Thunk Answer)) : Script I Unit := do
  let first ← publish witness
  let c ← random 1
  let reply ← publish ((fun w coin _ => Thunk.pure fun i => w i ^^ coin 0) <$> first <*> c :
    Expr (I prover → Thunk Answer))
  let test := fun (req : I verifier → Request) (w : Answer) (coin : Bits 1) (r : Answer) x =>
    (List.finRange 192).all (fun i => r i == (w i ^^ coin 0)) && relation (req x) w
  check (test <$> claim <*> first <*> c <*> reply)

private def Inner : Inputs
  | "prover" => Thunk Answer
  | "verifier" => Request
  | _ => Unit

private def commit (slot : Nat) {n : Nat} (w : Bits n) (_ : Unit) : Bits 193 :=
  fun j => if j.val == 0 then slot == 1 else if h : j.val - 1 < n then w ⟨_,h⟩ else false

abbrev Proof := Expr Request → Expr (Witness → Thunk Answer) → Script Input Unit

def direct : Proof := fun req w => plain ((fun s _ => s) <$> req) w

/-- Testing only. Disclose the sampled answer once and replay the inner
    protocol with the actual challenge to open both commitments. -/
def recursive : Except String Proof := do
  let inner := build (I := Inner) (plain (pure id) (pure id))
  let wrap ← Recursion.hide (J := Input) inner commit
  return fun req w => wrap w (fun _ _ => ()) fun goal => do
    let raw ← publish w
    check ((fun g s r _ => g s (.pure r) (fun _ => ())) <$> goal <*> req <*> raw)

def period (proof : Proof) : Script Input Unit := do
  let salt ← random 8
  let roots ← publish ((fun s w => declare s w.compute) <$> salt)
  let index ← random 2
  let req := (fun s d i => (⟨⟨s,d⟩,first i⟩ : Request)) <$> salt <*> roots <*> index
  check ((fun st reg => pinned reg st.declaration && valid st) <$> req)
  let witness := (fun st (w : Witness) => answer st (w.compute st.declaration.salt)) <$> req
  parallel (proof req witness) (parallel memoryAccounting (networkAccounting roots))

def inputs (setup : Store.Data) (w : Private) (resident : Store.Data)
    (clock : Store.Clocks) (net : Net) : ∀ p, Nat → Input p :=
  fun p _ => assign (⟨w,resident⟩ : Witness) (register setup)
    (⟨Store.audit setup,clock⟩ : Monitor) net p

def runWith (proof : Proof) (setup : Store.Data) (salt : Bits 8) (i : Fin 4) (coin : Bool)
    (w : Private) (resident : Store.Data) (clock : Store.Clocks) (net : Net) : Bool :=
  let s := build (period proof)
  (s.tape [⟨8,salt⟩,⟨2,sampleBits i⟩,⟨1,fun _ => coin⟩]).toOption.any fun fresh =>
    (s.simulate parties (inputs setup w resident clock net)
      (fun _ => fresh)).toOption.any fun r => r.verdict == some true

end Exchange.Matrix
