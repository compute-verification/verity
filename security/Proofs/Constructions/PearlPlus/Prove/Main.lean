module

public import Proofs.Constructions.PearlPlus.Prove.Play

/-!
# The two runs, evaluated

The deployed check evaluated on the prover's bytes, not a kernel proof. From `security/Proofs`:

    lake exe pearl-prove K DRAWS [graph] [record] [wrong] [challenge=HEX] [m=ROWS] [n=COLUMNS]

K is the call's depth: 1,024 or more, or 256, the one lesser depth the served scheme takes.
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.PearlPlus.Prove

open PouwCommit PouwVerifier.PearlPlus

def say (label : String) (a : RunAnswer) : IO Unit := do
  let work := match a.work with
    | some c => s!"credited {c.credited} of {c.macs} MACs, {c.creditedTiles} tiles, over their bound {c.overInertBoundDraws}"
    | none => "no work"
  IO.println s!"{label}: accept {a.accept}, {work}{(a.reason.map (", " ++ ·)).getD ""}"

/-- `x` evaluated, and how long it took. -/
def timed {α : Type} (label : String) (x : Unit → Except String α) : IO α := do
  let t ← IO.monoMsNow
  match x () with
  | .ok a => do
    let a ← pure a
    IO.println s!"{label}: {(← IO.monoMsNow) - t} ms"
    pure a
  | .error e => throw (IO.userError s!"{label}: {e}")

def main (args : List String) : IO Unit := do
  let k := (args[0]?.bind (·.toNat?)).getD 1024
  let challenge : ByteArray := match args.find? (·.startsWith "challenge=") with
    | some a =>
      let given := (a.splitOn "=")[1]?.getD ""
      match PouwCommit.pyFromHex given with
      | .ok b => if b.size == CHALLENGE_BYTES then b else FlockSoundness.Randomness.stream given.toUTF8 [] CHALLENGE_BYTES
      | .error _ => FlockSoundness.Randomness.stream given.toUTF8 [] CHALLENGE_BYTES
    | none => challenge
  let draws := (args[1]?.bind (·.toNat?)).getD 1
  let d : Declared := { draws }
  let size (name : String) (otherwise : Nat) : Nat :=
    ((args.find? (·.startsWith (name ++ "="))).bind fun a => (a.splitOn "=")[1]?.bind (·.toNat?)).getD otherwise
  let m := size "m" 16
  let n := size "n" 64
  let one ← timed "workload" fun _ => workload m k n
  let ticket ← timed "commit" fun _ => commit d one tapes challenge
  let evidence ← timed "open" fun _ => open_ d one tapes challenge (source 0)
  IO.println s!"ticket {ticket.size} bytes, openings {evidence.size} bytes"
  let honest ← timed "check" fun _ => verdict d challenge ticket (source 0) evidence
  say s!"honest, m = {m}, n = {n}" honest
  let overBound := (honest.verdicts.filterMap fun v => match v.outcome with
    | .overInertBound why => some s!"tile {v.tile}: {why}"
    | _ => none).eraseDups
  for line in overBound do IO.println s!"over its inert-work bound, {line}"
  if draws == 44 && honest.accept && (honest.work.map (·.overInertBoundDraws)) == some 0 then
    IO.println ("at 44 samples, none over its bound: with probability at least 99/100 - eta, at most 10% of the " ++
      "tickets are on tiles that are not good")
  IO.println s!"{(honest.plan.map fun pl => (pl.passes.map (·.tileCount)).sum).getD 0} tiles, {draws} samples, {
    (honest.plan.map (·.todo.length)).getD 0} tiles opened, epsilon {(honest.work.map (·.epsilon)).getD 0}"
  if args.contains "graph" then
    let out ← timed "graph" fun _ => .ok (played d ⟨one, tapes⟩ challenge (source 0))
    IO.println s!"graph's output: {out}"
  if args.contains "record" then
    let first ← timed "declaration" fun _ => declaration one tapes
    let run (first : Lean.Json) (ofRecord : Bool) := timed "check" fun _ =>
      recordedVerdict d first challenge ticket (source 0) evidence ofRecord
    let a ← run first false
    say s!"with its record, {(a.tie.map (·.tables)).getD 0} values tied, operands untied {(a.tie.bind (·.weights)).isSome}" a
    let single ← timed "one operand" fun _ => do
      let .arr manifests ← Core.canonicalJson ticket | throw "the ticket is a list"
      match load (← epoch challenge).1 manifests[0]! with
      | .ok p => pure (manifests.size == 1 && p.weightRoots.length == 1 && !p.records.isEmpty &&
          p.records.all fun u => some u.matmul.weight == p.weightRoots.head?.map (·.1))
      | .error r => throw r.reason
    IO.println s!"one pass committing one fixed operand, read by each of its calls: {single}"
    say "of record" (← run first true)
    if args.contains "graph" then
      let message := bitsOf ((Flock.canon first).toOption.getD "").toUTF8
      let out ← timed "graph" fun _ => .ok (played d ⟨one, tapes⟩ challenge (source 0) message)
      IO.println s!"graph's output, with its record declared: {out}"
    let other ← timed "declaration" fun _ => do
      declaration (← workload 16 k 64) { tapes with operands := tape "other".toUTF8 }
    say "another commitment to the operand declared" (← run other false)
    let calls ← timed "check" fun _ => do
      verdict d challenge (← commit d one tapes challenge) (source 0) evidence (some first)
    say "the declaration's part alone" calls
  if args.contains "wrong" then
    let two ← timed "workload" fun _ => workload 16 k 128
    for (label, edit) in [("honest, n = 128", id), ("one word of tile 1 wrong", flipped)] do
      let (c, passes) ← timed "retained" fun _ => do
        let c ← epoch challenge
        pure (c.1, ← retained edit d two tapes c)
      let ticket ← timed "ticket" fun _ => Prove.ticket passes
      for i in [0:4] do
        let evidence ← timed "openings" fun _ => openings d c passes (source i)
        let a ← timed "check" fun _ => verdict d challenge ticket (source i) evidence
        say s!"{label}, sample {i} on tiles {(a.plan.map (·.picks.map (·.2))).getD []}" a

end Verity.Constructions.PearlPlus.Prove

def main (args : List String) : IO Unit := Verity.Constructions.PearlPlus.Prove.main args
