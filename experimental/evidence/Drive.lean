import Bytes

/- In-process driver for CPU evidence. Only the sender is called at a send.
   Parallel branches are evaluated in deterministic order with separate
   histories. This models neither concurrent transport nor a trusted clock. -/
namespace Verity.Schedule
open Party

def drive (publish : ∀ {n}, Party → List Party → Bits n → IO Unit)
    (fresh : ∀ n, IO (Bits n)) :
    (s : Schedule) → (∀ p, s.Sends Done p) → IO s.Messages
  | empty, _ => pure ()
  | send src dst _, f => do
    let msg := f src rfl ()
    publish src dst msg.get
    return msg
  | challenge n, _ => fresh n
  | par a b, f => do
    let left ← drive publish fresh a (fun p => (f p).1)
    let right ← drive publish fresh b (fun p => (f p).2)
    return (left,right)
  | seq a b, f => do
    let prior ← drive publish fresh a (fun p => (f p).1)
    let next ← drive publish fresh b (fun p => (f p).2 (a.visible p prior))
    return (prior,next)

def sameMessages : (s : Schedule) → s.Messages → s.Messages → Bool
  | empty, _, _ => true
  | send .., x, y => bytesOfBits x.get == bytesOfBits y.get
  | challenge _, x, y => bytesOfBits x == bytesOfBits y
  | par a b, x, y | seq a b, x, y =>
    a.sameMessages x.1 y.1 && b.sameMessages x.2 y.2

end Verity.Schedule

namespace Verity

/-- Compare the complete transcript, including private messages, inside
    the test harness. Only the verifier projection reaches the decision. -/
def Protocol.checkDriver {X Y : Inputs} (a : Protocol Done X Y) (x : ∀ p, X p)
    (t : a.order.Tape Done) (coins : List ByteArray) : IO Bool := do
  let remaining ← IO.mkRef coins
  let messages ← a.order.drive (fun _ _ _ => return ()) (fun n => do
    let b::rest ← remaining.get | throw (IO.userError "missing challenge")
    remaining.set rest
    if h : n = 8*b.size then return bitsOfBytes b ∘ Fin.cast h
    throw (IO.userError "challenge width")) (fun p => a.sends p (x p))
  unless (← remaining.get).isEmpty && a.order.sameMessages messages (a.play x t) do
    throw (IO.userError "driver transcript")
  let verdict := a.verify (x .verifier) (a.order.visible .verifier messages)
  unless verdict == a.run x t do throw (IO.userError "driver verdict")
  return verdict

end Verity
