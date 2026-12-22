import verity.protocols.Spec

/- Factor one duplicate computed message out of a fixed schedule.
   Lean checks equality of the functions at elaboration. The compiled
   parties never compare their outputs to decide whether to share. -/
set_option autoImplicit false
namespace Exchange
variable {I : Inputs} {v : Party}

def ScheduledMessage.rename (m : ScheduledMessage I) (f : Nat → Nat) :
    ScheduledMessage I :=
  ⟨{m.toRoute with key := m.key.rename f}, match m.source with
    | .challenge => .challenge
    | .compute e => .compute (e.rename f)⟩

namespace Protocol

/-- Only simultaneous computations on the same route are eligible.
    Matching metadata narrows the search. It never establishes equality. -/
def candidates (p : Protocol I v) :=
  let sends := p.messages.toList.filter fun m =>
    match m.source with | .compute _ => true | .challenge => false
  sends.flatMap fun a => sends.filterMap fun b =>
    if a.key.id < b.key.id && a.round == b.round && a.sender == b.sender &&
       a.recipients == b.recipients && a.key.width == b.key.width &&
       a.source.needs == b.source.needs then some (a,b) else none

/-- Forget only the address of the send itself. Keep all its reads. -/
def withoutId (m : ScheduledMessage I) : ScheduledMessage I :=
  ⟨{m.toRoute with key := {m.key with id := 0}}, m.source⟩

/-- A proof for one pair, or leave all sends in place. -/
inductive Match : List (ScheduledMessage I × ScheduledMessage I) → Type where
  | found {a as} : withoutId a.1 = withoutId a.2 → Match (a :: as)
  | skip {a as} : Match as → Match (a :: as)
  | stop {as} : Match as

def Match.pair {xs : List (ScheduledMessage I × ScheduledMessage I)} :
    Match xs → Option (Nat × Nat)
  | .found (a := a) _ => some (a.1.key.id,a.2.key.id)
  | .skip next => next.pair
  | .stop => none

def Match.address {xs : List (ScheduledMessage I × ScheduledMessage I)} (m : Match xs) (i : Nat) : Nat :=
  match m.pair with
  | none => i
  | some (keep,drop) => if i == drop then keep else if i < drop then i else i - 1

/-- The default search leaves user computations folded. A caller can
    also provide a proof for a particular pair. All reads follow the edit. -/
def share (p : Protocol I v) (choice : Match p.candidates := by
    repeat first
      | apply Exchange.Protocol.Match.found
        dsimp only [Exchange.Protocol.withoutId] <;> with_reducible rfl
      | apply Exchange.Protocol.Match.skip
      | exact Exchange.Protocol.Match.stop) : Protocol I v :=
  match choice.pair with
  | none => p
  | some (_,j) =>
    let f := choice.address
    -- List erasure reduces during elaboration of a subsequent match.
    {p with messages := ((p.messages.toList.eraseIdx j).map (·.rename f)).toArray
            decisions := p.decisions.map fun d => {d with test := d.test.rename f}}

end Protocol
end Exchange
