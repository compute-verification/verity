module

public import verity.runtime.Runtime
public import Std.Sync.Channel

/-! Test transport. Run each projection on a separate task with two queues.
    No endpoint gets the router's environment or the other parties' queues. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Rounds.Examples
open Verity

private structure Link where
  input : Std.Channel.Sync (Option (Option Bool ⊕ Option (List Message)))
  output : Std.Channel.Sync (Option (Option Message))

private def Link.port (link : Link) : Channel IO where
  receive n := do
    let some (.inr xs) ← link.input.recv | throw (IO.userError "expected a turn")
    let some xs := xs | return none
    if h : xs.toArray.size = n then return some ⟨xs.toArray,h⟩
    throw (IO.userError "unexpected argument count")
  send x := link.output.send (some x)
  choose := do
    let some (.inl b) ← link.input.recv | throw (IO.userError "expected a decision")
    return b

def separate {I : Inputs} {X Y : Type} (g : Protocol (Local I) X Y)
    (provide : Provider I IO) (x : X → Option Message) : IO (Y → Option Message) := do
  let parties := participants (fun a => a) g.actions
  let peers ← parties.mapM fun p => do
    let link := Link.mk (← Std.Channel.Sync.new) (← Std.Channel.Sync.new)
    let task ← IO.asTask (prio := .dedicated) do
      try
        runParty g p provide link.port
      finally
        link.output.send none
    return (p, link, task)
  let lookup := fun (p : Party) => do
    let some (_,link,_) := peers.find? (·.1 == p) | throw (IO.userError "unknown party")
    return link
  try
    let turn := fun p xs => do
      let link ← lookup p
      link.input.send (some (.inr xs))
      if xs.isNone then return none
      let some msg ← link.output.recv | throw (IO.userError "party stopped before replying")
      return msg
    let choose := fun ps b => do
      for p in ps do (← lookup p).input.send (some (.inl b))
    -- A skip sends a marker and consumes no reply.
    interactFlow g (fun a => a) (fun a => turn a.party) choose x
  finally
    for (_,link,_) in peers do link.input.send none
    for (_,link,task) in peers do
      IO.ofExcept (← IO.wait task)
      unless (← link.input.tryRecv) == some none && (← link.output.tryRecv) == some none do
        throw (IO.userError "unconsumed party traffic")

end Rounds.Examples
