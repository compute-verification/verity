import evidence.legacy.Laws
import evidence.legacy.SPOT
import evidence.legacy.Runtime
open Verity (Bits Packed)


namespace Exchange.Legacy
open Exchange

/-- The proof request uses the stage-one challenge, the intervening
    commitment and the stage-two challenge from one transcript. -/
def SPOT {I : Exchange.Inputs} {S : Type} {a n b : Nat} {v : Party} (sender : Party)
    (commit : Expr (Bits a → I sender → Packed n))
    (derive : Expr (Bits a → Bits n → Bits b → Option S))
    (prior : Exchange.Builder I v) : Prop :=
  let (request,p) := (spot sender a b commit derive).run prior
  p.rounds = prior.rounds + 3 ∧
  p.messages.size = prior.messages.size + 3 ∧
  request.needs = derive.needs ++
    [⟨prior.messages.size,a⟩, ⟨prior.messages.size+1,n⟩, ⟨prior.messages.size+2,b⟩] ∧
  ∀ h, request.run h = do
    let f ← derive.run h
    let stageOneChallenge ← lookup h ⟨prior.messages.size,a⟩
    let commitment ← lookup h ⟨prior.messages.size+1,n⟩
    let stageTwoChallenge ← lookup h ⟨prior.messages.size+2,b⟩
    return f stageOneChallenge commitment stageTwoChallenge

end Exchange.Legacy

namespace Exchange.Legacy
open Exchange

theorem spot_order {I : Exchange.Inputs} {S : Type} {a n b : Nat} {v : Party} (sender : Party)
    (commit : Expr (Bits a → I sender → Packed n))
    (derive : Expr (Bits a → Bits n → Bits b → Option S))
    (prior : Exchange.Builder I v) : SPOT sender commit derive prior := by
  change _ ∧ _ ∧ ((derive.needs ++ [_]) ++ [_]) ++ [_] = _ ∧ _
  refine ⟨rfl, by simp, by simp [List.append_assoc], ?_⟩
  intro h
  change (((derive <*> _) <*> _) <*> _).run h = _
  simp only [Expr.run_apply, Option.bind_assoc]
  let read (w i : Nat) : Option (Bits w) := lookup h ⟨i,w⟩
  change (do
    let f ← derive.run h
    let stageOneChallenge ← lookup h ⟨prior.messages.size,a⟩
    let commitment ← read n (prior.messages.push _).size
    let stageTwoChallenge ← read b ((prior.messages.push _).push _).size
    return f stageOneChallenge commitment stageTwoChallenge) = _
  simp only [Array.size_push]
  rfl

end Exchange.Legacy
