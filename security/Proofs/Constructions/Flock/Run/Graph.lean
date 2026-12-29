import Proofs.Constructions.Flock.Run.Session

/-!
# Flock's run at graph execution

`graphRunAtWith` is the session's graph executed by Core's interpreter against a handler, which is any behaviour of the
prover: at each reached action it may refuse, throw or send anything. `graphRunAtWith_eq`: this is the numbered run
`runAtWith` against the numbered reply the handler is.
-/

namespace FlockArgument

open Verity Verity.Flock.Argument
open Rounds (Message History Handler)

variable {s : Setting}

/-- The handler of one run: the verifier follows the graph on the coins `first` and `ω`, and every other action is the
prover's. -/
def liveG (s : Setting) (prover : Handler Ask (Except String)) (first : Message) (ω : Live s) :
    Handler Ask (Except String) :=
  fun i a xs => if a.party = "verifier" then a.respond (provide s first ω) xs else prover i a xs

theorem liveG_numbered (s : Setting) (prover : Handler Ask (Except String)) (first : Message) (ω : Live s) :
    Handler.numbered (liveG s prover first ω) = live s (Handler.numbered prover) first ω := rfl

/-- The run of a profile's graph at given coins: the verdict, and the record of every message. -/
def graphRunAtWith (o : Verity.Flock.Argument.Ops) (s : Setting) (first : Message)
    (prover : Handler Ask (Except String)) (ω : Live s) : Except String (Option Message × Rounds.Record) :=
  (graphWith o s).interact (liveG s prover first ω) Fin.elim0

/-- The run of Flock's graph at given coins. -/
def graphRunAt (s : Setting) (first : Message) (prover : Handler Ask (Except String)) (ω : Live s) :
    Except String (Option Message × Rounds.Record) :=
  graphRunAtWith Verity.Flock.Plain.ops s first prover ω

/-- The graph's run is the numbered run against the numbered reply the handler is, with the verdict read off the
history. -/
theorem graphRunAtWith_eq (o : Verity.Flock.Argument.Ops) (s : Setting) (first : Message)
    (prover : Handler Ask (Except String)) (ω : Live s) :
    graphRunAtWith o s first prover ω =
      (runAtWith o s first (Handler.numbered prover) ω).map fun h => (h[s.schedule.turns.length]?.join, h) := by
  unfold graphRunAtWith runAtWith
  rw [graphWith_interact, liveG_numbered]
  rfl

theorem runAtWith_of_graph (o : Verity.Flock.Argument.Ops) (s : Setting) (first : Message)
    (prover : Handler Ask (Except String)) (ω : Live s) :
    (graphRunAtWith o s first prover ω).map (·.2) = runAtWith o s first (Handler.numbered prover) ω := by
  rw [graphRunAtWith_eq]
  cases runAtWith o s first (Handler.numbered prover) ω <;> rfl

/-- The graph's run is accepted exactly when the numbered run is. -/
theorem accepted_graph (o : Verity.Flock.Argument.Ops) (s : Setting) (first : Message)
    (prover : Handler Ask (Except String)) (ω : Live s) :
    Rounds.Accepted (graphRunAtWith o s first prover ω) ↔
      Accepted s (runAtWith o s first (Handler.numbered prover) ω) := by
  rw [graphRunAtWith_eq]
  unfold Rounds.Accepted Accepted
  cases runAtWith o s first (Handler.numbered prover) ω with
  | error e => simp [Except.map]
  | ok h =>
    simp only [Except.map, Except.ok.injEq, Prod.mk.injEq]
    constructor
    · rintro ⟨_, one, rfl⟩
      exact ⟨_, rfl, one⟩
    · rintro ⟨_, rfl, one⟩
      exact ⟨_, one, rfl⟩

/-- The graph's run ends with the verdict one, as an event over the live coins. -/
abbrev acceptsG (o : Verity.Flock.Argument.Ops) (s : Setting) (prover : Handler Ask (Except String))
    (first : Message) (ω : Live s) : Prop :=
  Rounds.Accepted (graphRunAtWith o s first prover ω)

theorem acceptsG_eq (o : Verity.Flock.Argument.Ops) (s : Setting) (prover : Handler Ask (Except String))
    (first : Message) :
    acceptsG o s prover first = acceptsWith o s (Handler.numbered prover) first :=
  funext fun ω => propext (accepted_graph o s first prover ω)

end FlockArgument
