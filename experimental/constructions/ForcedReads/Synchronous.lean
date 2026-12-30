module

public import constructions.ForcedReads.Protocol

/-! Synchronous bandwidth accounting over the forced-read exchange. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.ForcedReads.Synchronous
open Verity Common Rounds

/-- Public workload. The period counts passes. Writes name a slot here,
    reads name theirs on the wire. Only the scheduler inserts rekeys. -/
structure Schedule where
  blocks : Nat
  period : Nat
  work : List (List Event)

def Schedule.admissible (d : Schedule) (S : Scheme) : Bool :=
  0 < d.blocks && d.blocks ≤ 2^S.widths.index && 0 < d.period &&
    d.work.all fun es => es.all fun
      | .write j => j < d.blocks
      | .read => true
      | .rekey _ => false

/-- Initialize every slot using ordinary writes. All these commitments
    precede even the first key of the first reseal. No workload event
    interleaves with the batch of per-block key draws. -/
def Schedule.passes (d : Schedule) : List (List Event) :=
  let slots := List.range d.blocks
  d.work.mapIdx fun i es =>
    (if i = 0 then slots.map Event.write else []) ++
    (if i % d.period = 0 then slots.map Event.rekey else []) ++ es

/-- Score the named blocks at read time. Dirty slots persist across passes.
    Each pass starts with an empty set of credited slots. -/
def score (passes : List (List Event)) (indices : List Nat) : Option (List (List Nat)) := do
  let mut remaining := indices
  let mut dirty : List Nat := []
  let mut result := []
  for es in passes do
    let mut earned : List Nat := []
    for e in es do
      match e with
      | .write j => dirty := dirty.insert j
      | .rekey j => dirty := dirty.erase j
      | .read =>
        let j :: rest := remaining | return ← none
        remaining := rest
        unless dirty.contains j do earned := earned.insert j
    result := earned :: result
  guard remaining.isEmpty
  return result.reverse

/-- Exact frames prevent short words from being zero-extended by the decoder.
    A nonempty pass of reads requires at least one sampled opening. -/
def indices (S : Scheme) (passes : List (List Event)) (ms : List Message) :
    Option (List Nat) := do
  let layout := pattern passes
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

/-- The verifier gets only the schedule and delivered messages, excluding
    the graph input. A failed pass withholds credit for the entire run. -/
def credits (S : Scheme) (d : Schedule) (ms : List Message) : Option (List (List Nat)) := do
  guard (d.admissible S)
  let names ← indices S d.passes ms
  guard (test S d.passes ([] :: ms))
  score d.passes names

/-- Crediting even an empty set requires the original forced-read check. -/
theorem checked {S : Scheme} {d : Schedule} {ms : List Message} {credit : List (List Nat)}
    (ok : credits S d ms = some credit) : test S d.passes ([] :: ms) = true := by
  cases h : test S d.passes ([] :: ms) with
  | true => rfl
  | false =>
    simp [credits,h,guard,failure] at ok

/-- A rejection is [false]. On acceptance the leading true is followed by
    one bit per slot per pass, in pass order then slot order. -/
def verdict (S : Scheme) (d : Schedule) (ms : List Message) : Message :=
  match credits S d ms with
  | none => [false]
  | some credit => true :: credit.flatMap fun js => (List.range d.blocks).map js.contains

/-- The original exchanges, including their honest replies and live coin
    requests, with a final accounting action at the verifier. -/
def graph (S : Scheme) (d : Schedule) (p v : Party) : Protocol (Local Ask) (Fin 1) Unit :=
  if !d.admissible S then .atom (.action (.test v (fun _ => false))) else
  let exchange := messages S d.passes p v
  Dataflow.comp (.atom (.action (.atParty v .none (fun _ xs => some (verdict S d xs.tail)))))
    (exchange.mapActions Port.native)

/-- The prover supplies only its witness. Each verifier draw is requested
    when the graph reaches that turn, at the width specified by the scheme. -/
def run {m : Type → Type} [Monad m] (S : Scheme) (d : Schedule) (plan : Witness)
    (draw : Nat → m (Option Message)) : m (Option Message) := do
  let provide : Provider Ask m := fun
    | .plan _ => pure (some plan)
    | .coin _ width => draw width
  let result ← runFlow (graph S d "prover" "verifier") provide (fun _ _ => pure ()) (fun _ => some [])
  return result ()

end Constructions.ForcedReads.Synchronous
