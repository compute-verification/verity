import verity.protocols.proof.SPOT

namespace Exchange
open Verity (Bits Message)

/-- What PoUW adds to SPOT. The salt is the stage-one challenge, the
    committed trace is its commitment and work-weighted tickets are the
    stage-two challenge. `sample` names the units the tickets select, and
    `verify` checks each opened unit's checked values and useful output. -/
structure PoUWScheme (I : Inputs) where
  saltBits : Nat
  rootBits : Nat
  ticketBits : Nat
  openingBits : Nat
  commit : Expr (Bits saltBits → I prover → Message rootBits)
  sample : Bits ticketBits → List Nat
  opening : Expr (Bits saltBits → Bits ticketBits → I prover → Message openingBits)
  verify : Expr (Bits saltBits → Bits rootBits → List Nat → Bits openingBits → I verifier → Bool)

/-- One PoUW audit: salt, trace commitment, tickets, openings, check. -/
def pouwSpot {I : Inputs} (s : PoUWScheme I) : Script I Unit :=
  spotWith s.saltBits s.ticketBits s.commit (pure fun _ root tickets => some (root, s.sample tickets))
    fun request salt tickets => do
      let opening ← publish (s.opening <*> salt <*> tickets)
      check ((fun v r a o x => r.any fun (root, units) => v a root units o x)
        <$> s.verify <*> request <*> salt <*> opening)

end Exchange

-- Salt, root, tickets and opening, one final decision, a valid schedule.
#guard
  let s : Exchange.PoUWScheme (fun _ => Unit) :=
    ⟨1, 1, 1, 1, pure fun _ _ => Thunk.pure fun _ => true, fun _ => [0],
     pure fun _ _ _ => Thunk.pure fun _ => true, pure fun _ _ _ _ _ => true⟩
  let p := Exchange.build (Exchange.pouwSpot s)
  (p.validate [Exchange.prover, Exchange.verifier]).toOption.isSome &&
    p.messages.size == 4 && p.decisions.length == 1
