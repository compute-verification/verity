import verity.protocols.proof.Recursion

namespace Exchange.Recursion

/-- Transparent outer proof for tests. Publish the replies in the inner
    schedule and check them with unit blinds. This provides no privacy. -/
def disclose {I J : Inputs} {v w : Party} (p : Party) (inner : Protocol I v)
    (statement : Expr (J w → I v))
    (verify : Expr (I v → Replies → (Nat → Unit) → Bool))
    (answers : Expr (J p → Replies)) : Build J w Unit := do
  let mut opened : Expr History := pure []
  for m in inner.messages do
    if m.sender == v then continue
    let reply ← message? p [w] ((fun f x => f x m.key) <$> answers)
    opened := (fun h x => (⟨m.toRoute,some x⟩ : Packet) :: h) <$> opened <*> reply
  check ((fun test getS h s => test (getS s) (lookup h) (fun _ => ()))
    <$> verify <*> statement <*> opened)

end Exchange.Recursion
