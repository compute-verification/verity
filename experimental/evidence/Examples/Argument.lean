import security.Properties.Argument

namespace Verity.Properties.Examples
open Exchange (prover verifier message build Script)

abbrev I := Two Bool Unit

/-- The prover keeps one message to itself and then publishes another. -/
def withPrivate : Exchange.Protocol I verifier := build do
  let _ ← message prover [] (pure fun _ => Thunk.pure fun _ => true : Exchange.Expr (I prover → Verity.Message 1))
  let _ ← message prover [verifier] (pure fun _ => Thunk.pure fun _ => false : Exchange.Expr (I prover → Verity.Message 1))

def honest (a : Exchange.Protocol I verifier) :=
  run a (a.project prover, true) (honestVerifier a fun _ => none) ()

-- The verifier's record holds the published message and never the private one.
#guard (honest withPrivate).any fun s => s.history.map (·.key.id) == [1]

/-- A schedule Core rejects, whose only decision would otherwise accept. -/
def rejected : Exchange.Protocol I verifier :=
  {decisions := [⟨0, pure fun _ => true⟩], buildError := some "rejected"}

#guard (honest rejected).isNone

end Verity.Properties.Examples
