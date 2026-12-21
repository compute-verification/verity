import verity.commitments.Commitment
import verity.protocols.Composition
import verity.runtime.Local

namespace Exchange.Recursion
open Verity (Bits Message)

variable {I J : Inputs} {B : Type} {width : Nat}

def eligible (inner : Protocol I verifier) : Bool :=
  (inner.validate [prover,verifier]).toOption.isSome && inner.decisions.length == 1 &&
  inner.messages.all fun m => match m.source with
    | .challenge => m.sender == verifier && m.recipients == [prover]
    | .compute _ => m.sender == prover && m.recipients == [verifier]

/-- Replay only the closed rounds. In a simultaneous round the prover
    cannot see a challenge issued in that same round. -/
private def replay (p : Local X) (w : X) (coins : History) (stop : Nat) : State := Id.run do
  let mut s : State := {}
  for t in [:stop] do
    let own := p.emit t w (fun _ => none) s
    s := p.receive t s own (coins.filter (·.round == t))
  return s

/-- A transformed prover sends a commitment in place of each inner reply.
    The final argument has to open all of them against the issued challenges
    and satisfy the inner decision. Only this transform requires replay. -/
def hide (inner : Protocol I verifier)
    (commit : Verity.Commitment B width)
    : Except String (Expr (J prover → I prover) → (Nat → J prover → B) →
      (Expr (I verifier → I prover → (Nat → B) → Bool) → Script J Unit) → Script J Unit) := do
  unless eligible inner do throw "expected a single two-party public-coin protocol"
  let alg := inner.project prover
  let [decision] := inner.decisions | throw "missing inner decision"
  return fun privateInput blind outer => do
    let start := (← get).rounds
    let mut coins : Expr History := pure []
    let mut matchesAll : Expr (History → (Nat → B) → Bool) := pure fun _ _ => true
    let mut i := 0
    for t in [:inner.rounds] do
      let earlier := coins
      for m in inner.messages do
        if m.round != t then continue
        modify fun s => {s with rounds := start + t}
        if m.sender == verifier then
          let c ← random m.key.width
          coins := (fun h x => (⟨m.toRoute,some x⟩ : Packet) :: h) <$> coins <*> c
        else
          let slot := i
          let hideReply := fun (getW : J prover → I prover) (h : History) (x : J prover) => do
            let raw := replay alg (getW x) h (t+1)
            return commit slot (← lookup raw.history m.key) (blind slot x)
          let tag ← message? prover [verifier] (hideReply <$> privateInput <*> earlier)
          let agrees := fun (prior : History → (Nat → B) → Bool) (word : Bits width) raw blinds =>
            prior raw blinds && (lookup raw m.key).any fun value =>
              Verity.Commitment.opens commit slot value (blinds slot) word
          matchesAll := agrees <$> matchesAll <*> tag
          i := i + 1
    modify fun s => {s with rounds := start + inner.rounds}
    let goal := fun h (matchesTags : History → (Nat → B) → Bool) s w blinds =>
      let raw := replay alg w h inner.rounds
      raw.faults.isEmpty && matchesTags raw.history blinds &&
        (decision.test.run raw.history).any (· s)
    outer (goal <$> coins <*> matchesAll)

end Exchange.Recursion
