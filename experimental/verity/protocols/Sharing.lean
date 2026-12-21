import verity.protocols.Composition

/- Factor one duplicate prover message out of a fixed schedule.
   Lean checks equality of the functions at elaboration. The compiled
   parties never compare their outputs to decide whether to share. -/
set_option autoImplicit false
namespace Exchange
variable {I : Inputs} {v : Party}

private def ScheduledMessage.rename (m : ScheduledMessage I) (f : Nat → Nat) :
    ScheduledMessage I :=
  ⟨{m.toRoute with key := m.key.rename f}, match m.source with
    | .challenge => .challenge
    | .compute e => .compute (e.rename f)⟩

namespace Protocol

/-- Only simultaneous prover messages to the verifier are eligible.
    Matching metadata narrows the search. It never establishes equality. -/
private def candidates (p : Protocol I v) :=
  let sends := p.messages.toList.filter fun m =>
    m.sender == prover && m.recipients == [v] &&
      match m.source with | .compute _ => true | .challenge => false
  sends.flatMap fun a => sends.filterMap fun b =>
    if a.key.id < b.key.id && a.round == b.round && a.key.width == b.key.width &&
       a.source.needs == b.source.needs then some (a,b) else none

/-- Forget only the address of the send itself. Keep all its reads. -/
def withoutId (m : ScheduledMessage I) : ScheduledMessage I :=
  ⟨{m.toRoute with key := {m.key with id := 0}}, m.source⟩

/-- A proof for one pair, or leave all sends in place. -/
inductive Match : List (ScheduledMessage I × ScheduledMessage I) → Type where
  | found {a as} : withoutId a.1 = withoutId a.2 → Match (a :: as)
  | skip {a as} : Match as → Match (a :: as)
  | stop {as} : Match as

private def Match.pair {xs : List (ScheduledMessage I × ScheduledMessage I)} :
    Match xs → Option (Nat × Nat)
  | .found (a := a) _ => some (a.1.key.id,a.2.key.id)
  | .skip next => next.pair
  | .stop => none

def Match.address {xs : List (ScheduledMessage I × ScheduledMessage I)} (m : Match xs) (i : Nat) : Nat :=
  match m.pair with
  | none => i
  | some (keep,drop) => if i == drop then keep else if i < drop then i else i - 1

/-- Keep the schedule if Lean cannot prove equality. A successful match
    redirects every consumer, including checks at later checkpoints. -/
def share (p : Protocol I v) (choice : Match p.candidates := by
    repeat first
      | apply Exchange.Protocol.Match.found; dsimp only [Exchange.Protocol.withoutId] <;> with_reducible rfl
      | apply Exchange.Protocol.Match.skip
      | exact Exchange.Protocol.Match.stop) : Protocol I v :=
  match choice.pair with
  | none => p
  | some (_,j) =>
    let f := choice.address
    {p with messages := (p.messages.eraseIdxIfInBounds j).map (·.rename f)
            decisions := p.decisions.map fun d => {d with test := d.test.rename f}}

private def route (m : ScheduledMessage I) (f : Nat → Nat) :=
  let fresh := match m.source with | .challenge => true | .compute _ => false
  ({m.toRoute with key := m.key.rename f}, fresh, m.source.needs.map (·.rename f))

/-- All surviving sends retain their rounds, participants, challenge
    markers and reads, up to the same change of addresses. -/
theorem share_schedule (p : Protocol I v) (choice : Match p.candidates) :
    let remaining := match choice.pair with
      | none => p.messages
      | some (_,j) => p.messages.eraseIdxIfInBounds j
    (p.share choice).rounds = p.rounds ∧
      (p.share choice).messages.toList.map (route · id) =
        remaining.toList.map (route · choice.address) := by
  unfold share
  cases h : choice.pair with
  | none =>
    have same : choice.address = id := by funext i; unfold Match.address; rw [h]; rfl
    rw [same]; exact ⟨rfl,rfl⟩
  | some pair =>
    refine ⟨rfl,?_⟩
    simp only [Array.toList_map,List.map_map]
    apply List.map_congr_left
    intro m _
    cases m with
    | mk r src =>
      cases src <;> simp [route,ScheduledMessage.rename,Source.needs,Key.rename,Expr.rename]

/-- For every assignment of message contents, including missing words,
    evaluating the original checks with the duplicate restored gives the
    same tests at the same checkpoints. This concerns the tests alone. -/
theorem share_decisions (p : Protocol I v) (choice : Match p.candidates)
    (get : ∀ k : Key, Option (Payload k)) :
    (p.share choice).decisions.map (fun d => (d.before, d.test.eval fun k _ => get k)) =
    p.decisions.map (fun d => (d.before, d.test.eval fun k _ => get (k.rename choice.address))) := by
  unfold share
  cases h : choice.pair with
  | none =>
    have same : choice.address = id := by funext i; unfold Match.address; rw [h]; rfl
    rw [same]; rfl
  | some pair => simp only [List.map_map]; rfl

end Protocol
end Exchange
