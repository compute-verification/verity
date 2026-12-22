import verity.commitments.Commitment
import verity.protocols.Composition
import verity.runtime.Local

namespace Exchange.Recursion
open Verity (Bits)

variable {I J : Inputs} {B : Type} {width : Nat}

def eligible (inner : Protocol I verifier) : Bool :=
  (inner.validate [prover,verifier]).toOption.isSome && inner.decisions.length == 1 &&
  inner.messages.all fun m => match m.source with
    | .challenge => m.sender == verifier && m.recipients == [prover]
    | .compute _ => m.sender == prover && m.recipients == [verifier]

/-- Replay only the closed rounds. In a simultaneous round the prover
    cannot see a challenge issued in that same round. -/
private def replay (p : Local X) (w : X) (challenges : History) (stop : Nat) : State := Id.run do
  let mut s : State := {}
  for t in [:stop] do
    let own := p.emit t w (fun _ => none) s
    s := p.receive t s own (challenges.filter (·.round == t))
  return s

/-- The witness provides reply bits by inner message address. -/
abbrev Replies := ∀ k : Key, Option (Payload k)

/-- Reconstruct the inner verifier's inputs using only issued challenges
    and the replies at the committed addresses. -/
def verify (commit : Verity.Commitment B width) (decision : Decision X)
    (challenges : History) (sent : Array (Route × Bits width))
    (x : X) (reply : Replies) (blind : Nat → B) : Bool :=
  let openings := (List.finRange sent.size).all fun i =>
    let (r,digest) := sent[i]
    (reply r.key).any fun v => Verity.Commitment.opens commit i v (blind i) digest
  let opened := sent.toList.map fun (r,_) => (⟨r,reply r.key⟩ : Packet)
  openings && (decision.test.run (challenges ++ opened)).any (· x)

theorem verify_iff (commit : Verity.Commitment B width) (decision : Decision X)
    (challenges : History) (sent : Array (Route × Bits width))
    (x : X) (reply : Replies) (blind : Nat → B) :
    verify commit decision challenges sent x reply blind = true ↔
    (∀ i : Fin sent.size, ∃ v, reply sent[i].1.key = some v ∧
      Verity.Commitment.opens commit i v (blind i) sent[i].2 = true) ∧
    (decision.test.run (challenges ++ sent.toList.map fun (r,_) =>
      (⟨r,reply r.key⟩ : Packet))).any (· x) = true := by
  simp [verify,List.all_eq_true,Option.any_eq_true]

/-- The witness cannot change a challenge or add an uncommitted reply. -/
theorem verify_depends (commit : Verity.Commitment B width) (decision : Decision X)
    (challenges : History) (sent : Array (Route × Bits width))
    (x : X) (a b : Replies) (blind : Nat → B)
    (same : ∀ m ∈ sent, a m.1.key = b m.1.key) :
    verify commit decision challenges sent x a blind =
      verify commit decision challenges sent x b blind := by
  have h : (sent.toList.map fun (r,_) => (⟨r,a r.key⟩ : Packet)) =
      (sent.toList.map fun (r,_) => (⟨r,b r.key⟩ : Packet)) := by
    apply List.map_congr_left
    intro m hm
    simp [same m (by simpa using hm)]
  apply Bool.eq_iff_iff.mpr
  rw [verify_iff,verify_iff,h]
  have he (i : Fin sent.size) := same sent[i] (Array.getElem_mem i.isLt)
  simp only [he]

/-- Replace each reply by its commitment. The outer argument receives
    the statement and a separate function for the reference prover's witness.
    A different prover can open any replies satisfying the same statement. -/
def hide (inner : Protocol I verifier) (commit : Verity.Commitment B width)
    : Except String (Expr (J prover → I prover) → (Nat → J prover → B) →
      (Expr (I verifier → Replies → (Nat → B) → Bool) →
       Expr (J prover → Replies) → Script J Unit) → Script J Unit) := do
  unless eligible inner do throw "expected a single two-party public-coin protocol"
  let [decision] := inner.decisions | throw "missing inner decision"
  let alg := inner.project prover
  return fun privateInput blind outer => do
    let mut challenges : Expr History := pure []
    let mut sent : Expr (Array (Route × Bits width)) := pure #[]
    let mut i := 0
    for t in [:inner.rounds] do
      let prior := challenges
      let mut batch : Script J _ := pure (challenges, sent)
      let sends := inner.messages.filter (·.round == t)
      if sends.isEmpty then modify fun s => {s with rounds := s.rounds + 1}
      for m in sends do
        if m.sender == verifier then
          let record := fun (h : History) x => (⟨m.toRoute,some x⟩ : Packet) :: h
          batch := parallelWith (fun (h,o) c => (record <$> h <*> c, o)) batch (random m.key.width)
        else
          let slot := i
          let hideReply := fun (getW : J prover → I prover) (h : History) (x : J prover) => do
            let w := getW x
            let outgoing := alg.emit t w (fun _ => none) (replay alg w h t)
            return commit slot (← lookup outgoing m.key) (blind slot x)
          let send := message? prover [verifier] (hideReply <$> privateInput <*> prior)
          let record := fun (a : Array (Route × Bits width)) d => a.push (m.toRoute,d)
          batch := parallelWith (fun (h,a) d => (h, record <$> a <*> d)) batch send
          i := i + 1
      (challenges, sent) ← batch
    let answers := fun (getW : J prover → I prover) h x =>
      let raw := replay alg (getW x) h inner.rounds
      lookup (raw.history.filter (·.sender == prover))
    outer (verify commit decision <$> challenges <*> sent) (answers <$> privateInput <*> challenges)

end Exchange.Recursion
