module

public import CoreProtocol.Build

/-!
# What the verifier's loop establishes of a spec that imports others

The verdict (`Core.Spec.verdictAt`) replays the verifier's loop over a record at a clock's reading. Two specs import
others with no round of their own between their runs: a list runs each entry after the one before
(`Core.Spec.all`), and an adaptive spec runs its spec on the statement the prover says in the first message
(`Core.Spec.adaptive`). Each property says that the loop's accept of the spec over a record is the loop's accept of each
spec it imports, at the same reading, on the part of the record inside that spec's run (`Core.Log.inside`).

* `AllAccepts`: where the loop accepts a list, it accepts each entry at its parameters and its statement.
* `AdaptiveAccepts`: where the loop accepts `S.adaptive`, the record's first message reads to a statement, and the loop
  accepts `S` at it.
-/

@[expose] public section

namespace Properties.Spec

open Core

/-- **A list's verdict accepts each entry**: where the verifier's loop accepts `Spec.all specs` over `held` at the
reading `now`, it accepts each entry at its parameters and its statement over the part of `held` inside the entry's
run, at the same reading and fuel. -/
def AllAccepts : Prop :=
  ∀ (specs : List Core.Spec) (pp : (Core.Spec.all specs).Params) (x : (Core.Spec.all specs).Statement) (now : Nat)
    (held : Log) (fuel : Nat) (kept : String → Option ByteArray),
    (Core.Spec.all specs).verdictAt pp x now held fuel kept = .ok () →
      Specs.All (fun S pp x k => S.verdictAt pp x now (held.inside k) fuel kept = .ok ()) specs pp x 0

/-- **An adaptive spec's verdict accepts its spec on the statement said**: where the verifier's loop accepts
`S.adaptive id most read` over `held` at the reading `now`, the record's first message, the prover's, reads to a statement
`x`, and the loop accepts `S` at `x` over the part of `held` inside the run of `S`, at the same reading and fuel. That
run's place is after the first message, and after the verifier's relay where the spec has a party besides the prover and
the verifier. -/
def AdaptiveAccepts : Prop :=
  ∀ (S : Core.Spec) (id : String) (most : S.Params → Nat) (read : ByteArray → Flock.V S.Statement) (pp : S.Params)
    (now : Nat) (held : Log) (fuel : Nat) (kept : String → Option ByteArray),
    (S.adaptive id most read).verdictAt pp () now held fuel kept = .ok () →
      ∃ e ∈ held, e.run = [] ∧ e.place = 0 ∧ e.sender = .prover ∧ ∃ x, read e.bytes = .ok x ∧
        S.verdictAt pp x now
          (held.inside (if (S.parties ++ [Party.prover, .verifier]).eraseDups.length ≤ 2 then 1 else 2)) fuel kept
          = .ok ()

end Properties.Spec
