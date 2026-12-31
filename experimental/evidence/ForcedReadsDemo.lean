module

import constructions.ForcedReads.Honest
import constructions.ForcedReads.Synchronous
import verity.protocols.Encoding
meta import constructions.ForcedReads.Honest
meta import constructions.ForcedReads.Synchronous
meta import verity.protocols.Encoding

/-! Run the fixed forced-read example or a live synchronous bandwidth accounting schedule. -/
set_option autoImplicit false
open Constructions Common ForcedReads Rounds Rounds.Execution

private def identityCodec : Codec Nat Nat Nat :=
  ⟨fun _ => id, fun _ => id, fun _ _ => rfl, fun _ _ => rfl⟩

private def events : List Event := [.write 0, .read, .read, .rekey 0, .read]

private structure Options where
  block : Nat := 42
  sample : Option Nat := none
  period : Option Nat := none
  isLive : Bool := false
  flip : Option Nat := none
  toy : Bool := false

private def scheme (o : Options) : Scheme :=
  if o.toy then ForcedReads.Toy.scheme else { ForcedReads.Toy.scheme with codec := identityCodec }

private def plan (o : Options) : Witness := ⟨fun _ => o.block, fun _ => 11, fun _ => 0⟩

-- Fixed verifier inputs make two runs comparable. The sample is the last coin.
private def challenges (o : Options) (i : Nat) := [5, 7, 11, 6, 13, o.sample.getD 0].getD i 0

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
  return (decs (widthAt (passWidths S.widths [events])) messages, accepted)

-- The reference steps and the graph agree on every message, including the opening.
#guard [false, true].all fun toy => (List.range 3).all fun sample =>
  let o : Options := {toy, sample := some sample}
  (honestRun (scheme o) (plan o) (challenges o) (closed [events]) {} 0).any fun (sent,_) =>
    run o == some (sent,true)
#guard (List.range 3).all fun sample => (List.range 3).all fun i =>
  (run {sample := some sample, flip := some i}).map Prod.snd == some (sample != i)

private def showRun (o : Options) : IO UInt32 := do
  let S := scheme o
  let some (ms, accepted) := run o | throw (IO.userError "Protocol aborted")
  let some (v, [[coin], [B, salt, E]]) := view events ms {} | throw (IO.userError "Invalid pass")
  IO.println (if o.toy then "Toy codec, fixed challenges" else "Identity codec (E = B), fixed challenges")
  IO.println "P = prover    V = verifier    Local = private to the prover\n"
  let mut held : Held := {}
  for (e, k) in events.zipIdx do
    let some (sent, next) := honestStep S (plan o) (some e) held (challenges o k)
      | throw (IO.userError "Honest prover aborted")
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
  let (decoded, digest) := S.respond r.key E r.challenge
  IO.println "Audit after all digests"
  IO.println s!"  V → P  sample read {i}"
  IO.println s!"  P → V  open B = {B}, salt = {salt}, E = {E}"
  IO.println s!"  V      commitment {S.commit B salt}, expected {r.commitment}"
  IO.println s!"  V      decode under key {r.key} gives {decoded}, expected {B}"
  IO.println s!"  V      recomputed digest {digest}, received {r.digest}"
  IO.println (if accepted then "ACCEPT" else "REJECT")
  IO.println "Only the sampled read was checked. This run measures no physical memory traffic."
  return if accepted then 0 else 1

/-- The demo groups three repetitions of four reads into encoding cycles. -/
private def liveSchedule (period : Nat) : Synchronous.Schedule :=
  let reads := List.replicate 4 Event.read
  let work := [[.read, .read, .write 1, .read, .read], reads, reads]
  let starts := (List.range work.length).filter (· % period == 0)
  ⟨2, starts.map fun i => ((work.drop i).take period).flatten⟩

private def livePlan (block : Nat) : Witness where
  data i := [block,17,29].getD i 0
  salt i := 11+i
  index i := [0,1,1,0].getD (i % 4) 0

private def fresh (width : Nat) : IO Message := do
  let bytes ← IO.getRandomBytes ((width+7)/8).toUSize
  return (List.ofFn (Verity.Bits.ofBytes bytes)).take width

private def live (o : Options) (period : Nat) : IO UInt32 := do
  let d := liveSchedule period
  let S := scheme o
  let witness := livePlan o.block
  IO.println s!"Two blocks, twelve reads. Encoding cycles = {d.cycles.length}."
  IO.println "Block 1 is overwritten after two reads. It becomes eligible again in the next cycle."
  IO.println "Each key, read challenge and sample is drawn on its turn."
  -- The cursor labels verifier draws for display. It never supplies credit.
  let cursor ← IO.mkRef (closed d.events, 1, 0)
  let result ← Synchronous.run S d d.distinctSlotBits witness fun width => do
    let (e :: rest, p, i) ← cursor.get | throw (IO.userError "Unexpected challenge")
    let bits ← fresh width
    let n := unword bits
    match e with
    | some (.write j) => IO.println s!"  Write block {j}      key {n}"
    | some (.rekey j) => IO.println s!"  Re-encode block {j}  key {n}"
    | some .read => IO.println s!"  Read {i}  block {witness.index i}    challenge {n}"
    | none => IO.println s!"  Close cycle {p}      sampled reads {S.sample n i}\n"
    cursor.set (match e with
      | some .read => (rest,p,i+1)
      | none => (rest,p+1,0)
      | _ => (rest,p,i))
    return some bits
  let some (true :: credits) := result | do
    IO.println (if result.isNone then "ABORT" else "REJECT")
    return 1
  IO.println "ACCEPT"
  for i in List.range d.cycles.length do
    let mask := (credits.drop (i*d.blocks)).take d.blocks
    let ids := (List.range d.blocks).filter fun j => mask.getD j false
    IO.println s!"  Cycle {i+1}   credited blocks {ids}   count {ids.length}"
  IO.println "Each distinct eligible block counts once per cycle. The demo measures no physical traffic."
  return 0

private def usage := "forced-reads --live [--period P] [--block N] [--toy]\n" ++
  "Run three repetitions of four reads. An encoding cycle covers up to P repetitions, default 2.\n\n" ++
  "forced-reads [--block N] [--toy] [--sample 0|1|2] [--flip 0|1|2]\n" ++
  "Read one block twice, rekey it, then read it again. Default block 42, sample 0.\n" ++
  "N is an unsigned 48-bit integer. Exit 0 on acceptance, 1 on rejection, 2 on bad arguments.\n" ++
  "--toy uses the existing toy codec instead of identity. --flip changes one read's digest.\n" ++
  "The fixed example uses test inputs. Both modes use toy primitives. No security or memory traffic guarantee."

private def parse : List String → Options → Option Options
  | [], o => do
    guard (if o.isLive then o.sample.isNone && o.flip.isNone else o.period.isNone)
    return o
  | "--live" :: rest, o => parse rest {o with isLive := true}
  | "--toy" :: rest, o => parse rest {o with toy := true}
  | flag :: value :: rest, o => do
    let n ← value.toNat?
    match flag with
    | "--block" => guard (n < 2^48) *> parse rest {o with block := n}
    | "--period" => guard (n > 0) *> parse rest {o with period := some n}
    | "--sample" => guard (n < 3) *> parse rest {o with sample := some n}
    | "--flip" => guard (n < 3) *> parse rest {o with flip := some n}
    | _ => none
  | _, _ => none

public def main (args : List String) : IO UInt32 := do
  if args == ["--help"] then
    IO.println usage
    return 0
  let some options := parse args {} | do
    IO.eprintln usage
    return 2
  if options.isLive then live options (options.period.getD 2) else showRun options
