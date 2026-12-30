import constructions.ForcedReads.Complete

/-! Run one pass on the protocol graph and replay its events to show the prover's private state. -/
set_option autoImplicit false
open Constructions Common ForcedReads Rounds Rounds.Execution

private def identityCodec : Codec Nat Nat Nat :=
  ⟨fun _ => id, fun _ => id, fun _ _ => rfl, fun _ _ => rfl⟩

private def events : List Event := [.write 0, .read, .read, .rekey 0, .read]

private structure Options where
  block : Nat := 42
  sample : Nat := 0
  flip : Option Nat := none
  toy : Bool := false

private def scheme (o : Options) : Scheme :=
  if o.toy then ForcedReads.Toy.scheme else { ForcedReads.Toy.scheme with codec := identityCodec }

private def plan (o : Options) : Witness := ⟨fun _ => o.block, fun _ => 11, fun _ => 0⟩

-- Fixed verifier inputs make two runs comparable. The sample is the last coin.
private def challenges (o : Options) (i : Nat) := [5, 7, 11, 6, 13, o.sample].getD i 0

/-- Flip the low bit of just the chosen outgoing digest, before sampling. -/
private def prover (o : Options) : Strategy := fun history => do
  let msg ← honestPasses (scheme o) [events] (plan o) history
  let some i := o.flip | return msg
  let replies := (pattern [events]).filterMap Prod.fst
  let digests := replies.zipIdx.filterMap fun (r, k) =>
    match r with
    | .digest => some k
    | _ => none
  if digests[i]? == some (history.length - 1) then
    let bit :: rest := msg | none
    return (!bit) :: rest
  return msg

private def run (o : Options) : Option (List (List Nat) × Bool) := do
  let S := scheme o
  let graph := passGraph S [events] "prover" "verifier"
  let (result, log) := ((prover o).play "prover" (coins (challenges o)) graph (fun _ => some [])).run []
  let some [accepted] := result () | none
  let messages ← (said log).dropLast.mapM id
  return (decs (widthAt (widths S.widths events)) messages, accepted)

-- The reference steps and the graph agree on every message, including the opening.
#guard [false, true].all fun toy => (List.range 3).all fun sample =>
  let o : Options := {toy, sample}
  run o == some (honestScript (scheme o) (plan o) (challenges o) (closed [events]) {} 0, true)
#guard (List.range 3).all fun sample => (List.range 3).all fun i =>
  (run {sample, flip := some i}).map Prod.snd == some (sample != i)

private def showRun (o : Options) : IO UInt32 := do
  let S := scheme o
  let some (ms, accepted) := run o | throw (IO.userError "Protocol aborted")
  let some (v, [[coin], [B, salt, E]]) := view events ms {} | throw (IO.userError "Invalid pass")
  IO.println (if o.toy then "Toy codec, fixed challenges" else "Identity codec (E = B), fixed challenges")
  IO.println "P = prover    V = verifier    Local = private to the prover\n"
  let mut held : Held := {}
  for (e, k) in events.zipIdx do
    let (sent, next) := honestStep S (plan o) (challenges o) (some e) held k
    match e, sent with
    | .write j, [[c], [key]] =>
      let some (enc, _, _) := next.blocks.lookup j | throw (IO.userError "Missing write")
      IO.println s!"Write block {j}    Local  B = {o.block}, salt = {(plan o).salt 0}"
      IO.println s!"  P → V  commitment {c}"
      IO.println s!"  V → P  write key {key}"
      IO.println s!"  Local  store E = {enc}\n"
    | .rekey j, [[key]] =>
      let some (enc, _, _) := next.blocks.lookup j | throw (IO.userError "Missing block")
      IO.println s!"Rekey block {j}"
      IO.println s!"  V → P  new key {key}"
      IO.println s!"  Local  store E = {enc}, keep prior openings\n"
    | .read, [[j], [s], [d]] =>
      let i := held.reads.length
      let some r := v.reads[i]? | throw (IO.userError "Missing read")
      let some (value, _, enc) := next.reads[i]? | throw (IO.userError "Missing local result")
      IO.println s!"Read {i}"
      IO.println s!"  P → V  block index {j}"
      IO.println s!"  V → P  challenge {s}"
      IO.println s!"  Local  load E = {enc}, decode with key {r.key}, return {value} to application"
      let note := if r.digest == d then "" else s!"  (flipped one bit of {d})"
      IO.println s!"  P → V  digest {r.digest}{note}\n"
    | _, _ => throw (IO.userError "Unexpected event")
    held := next
  let [i] := S.sample coin v.reads.length | throw (IO.userError "Expected one sample")
  let some r := v.reads[i]? | throw (IO.userError "Invalid sample")
  IO.println "Audit after all digests"
  IO.println s!"  V → P  sample read {i}"
  IO.println s!"  P → V  open B = {B}, salt = {salt}, E = {E}"
  IO.println s!"  V      commitment {S.commit B salt}, expected {r.commitment}"
  IO.println s!"  V      decode under key {r.key} gives {S.codec.decode r.key E}, expected {B}"
  IO.println s!"  V      recomputed digest {S.hash r.challenge E}, received {r.digest}"
  IO.println (if accepted then "ACCEPT" else "REJECT")
  IO.println "Only the sampled read was checked. This run measures no physical memory traffic."
  return if accepted then 0 else 1

private def usage := "forced-reads [--block N] [--toy] [--sample 0|1|2] [--flip 0|1|2]\n" ++
  "Read one block twice, rekey it, then read it again. Default block 42, sample 0.\n" ++
  "N is an unsigned 48-bit integer. Exit 0 on acceptance, 1 on rejection, 2 on bad arguments.\n" ++
  "--toy uses the existing toy codec instead of identity. --flip changes one read's digest.\n" ++
  "Fixed test inputs and toy primitives. No security or memory traffic guarantee."

private def parse : List String → Options → Option Options
  | [], o => some o
  | "--toy" :: rest, o => parse rest {o with toy := true}
  | flag :: value :: rest, o => do
    let n ← value.toNat?
    match flag with
    | "--block" => guard (n < 2^48) *> parse rest {o with block := n}
    | "--sample" => guard (n < 3) *> parse rest {o with sample := n}
    | "--flip" => guard (n < 3) *> parse rest {o with flip := some n}
    | _ => none
  | _, _ => none

def main (args : List String) : IO UInt32 := do
  if args == ["--help"] then
    IO.println usage
    return 0
  let some options := parse args {} | do
    IO.eprintln usage
    return 2
  showRun options
