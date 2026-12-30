module

public import constructions.ForcedReads.Protocol

/-! Synchronous bandwidth accounting over the forced-read exchange. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.ForcedReads.Synchronous
open Verity Common Rounds

/-- Each cycle starts with a fresh encoding of every block. Writes name
    their slots here. Reads name theirs on the wire. -/
structure Schedule where
  blocks : Nat
  cycles : List (List Event)

def Schedule.admissible (d : Schedule) (S : Scheme) : Bool :=
  0 < d.blocks && d.blocks ≤ 2^S.widths.index &&
    d.cycles.all fun es => es.all fun
      | .write j => j < d.blocks
      | .read => true
      | .rekey _ => false

/-- All initial commitments precede the first cycle's keys. No workload
    event interleaves with the batch of per-block key draws. -/
def Schedule.events (d : Schedule) : List (List Event) :=
  let slots := List.range d.blocks
  d.cycles.mapIdx fun i es =>
    (if i = 0 then slots.map Event.write else []) ++ slots.map Event.rekey ++ es

/-- Preserve order and repetitions. A write excludes subsequent reads of
    its slot until the next encoding cycle. -/
def Schedule.eligible (d : Schedule) (indices : List Nat) : Option (List (List Nat)) := do
  let mut remaining := indices
  let mut result := []
  for es in d.cycles do
    let mut dirty := []
    let mut reads := []
    for e in es do
      match e with
      | .rekey _ => return ← none
      | .write j => dirty := dirty.insert j
      | .read =>
        let j :: rest := remaining | return ← none
        guard (j < d.blocks)
        remaining := rest
        unless dirty.contains j do reads := j :: reads
    result := reads.reverse :: result
  guard remaining.isEmpty
  return result.reverse

/-- Exact frames prevent short words from being zero-extended by the decoder.
    A cycle with reads requires at least one sampled opening. -/
def indices (S : Scheme) (events : List (List Event)) (ms : List Message) :
    Option (List Nat) := do
  let layout := pattern events
  guard (ms.length == layout.length)
  let mut names := []
  let mut pending := false
  for (kind, width) in layout, m in ms do
    let w := width S.widths
    guard (w > 0)
    match kind with
    | some .opening =>
      guard (m.length % w == 0 && (!pending || !m.isEmpty))
      pending := false
    | _ =>
      guard (m.length == w)
      if let some .index := kind then
        names := unword m :: names
        pending := true
  return names.reverse

/-- Validate the transcript, then return eligible read occurrences by cycle.
    Repeated slots remain in order, including reads outside the sample. -/
def eligibleReadsAfterCheck (S : Scheme) (d : Schedule) (ms : List Message) : Option (List (List Nat)) := do
  guard (d.admissible S)
  let events := d.events
  let names ← indices S events ms
  guard (test S events ([] :: ms))
  d.eligible names

/-- One possible rule. Emit one bit per slot in each cycle. -/
def Schedule.distinctSlotBits (d : Schedule) (reads : List (List Nat)) : Message :=
  reads.flatMap fun js => (List.range d.blocks).map js.contains

def verdict (S : Scheme) (d : Schedule) (credit : List (List Nat) → Message)
    (ms : List Message) : Message :=
  match eligibleReadsAfterCheck S d ms with
  | none => [false]
  | some reads => true :: credit reads

theorem verdict_spec {S : Scheme} {d : Schedule} {ms : List Message} {credit : List (List Nat) → Message}
    {bits : Message} (ok : verdict S d credit ms = true :: bits) :
    test S d.events ([] :: ms) = true ∧
    ∃ reads, eligibleReadsAfterCheck S d ms = some reads ∧ bits = credit reads := by
  unfold verdict at ok
  split at ok
  · cases ok
  · next reads got =>
    refine ⟨?_, reads, got, (List.cons.inj ok).2.symm⟩
    cases h : test S d.events ([] :: ms) with
    | true => rfl
    | false => simp [eligibleReadsAfterCheck,h,guard,failure] at got

open Verity.Dataflow.Program in
/-- Run the exchanges in order, then let the verifier apply the credit rule to eligible reads. -/
def graph (S : Scheme) (d : Schedule) (credit : List (List Nat) → Message)
    (p v : Party) : Protocol (Local Ask) (Fin 1) Unit :=
  if !d.admissible S then .prim (.action (.test v (fun _ => false))) else
  (messages S d.events p v).mapActions Send.native ≫
    .prim (.action (.atParty v .none fun _ xs => some (verdict S d credit xs.tail)))

/-- The prover supplies only its witness. Each verifier draw is requested
    when the graph reaches that turn, at the width specified by the scheme. -/
def run {m : Type → Type} [Monad m] (S : Scheme) (d : Schedule) (credit : List (List Nat) → Message)
    (plan : Witness) (draw : Nat → m (Option Message)) : m (Option Message) := do
  let provide : Provider Ask m := fun
    | .plan _ => pure (some plan)
    | .coin _ width => draw width
  let result ← runFlow (graph S d credit "prover" "verifier") provide (fun _ _ => pure ()) (fun _ => some [])
  return result ()

end Constructions.ForcedReads.Synchronous
