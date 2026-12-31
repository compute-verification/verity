import Proofs.Constructions.FlockTyped.DrawsBack

/-! The response read back from its messages: `readSession` reads back `sessionMessages` of every response whose
openings have the schedule's shape (`readSession_back`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

variable {E Digest : Type} (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  [Add E] [Mul E] [OfNat E 0]
  (long : ∀ e, (coin.encode e).length = numberBits) (back : ∀ e, coin.decode (coin.encode e) = some e)
  (longDigest : ∀ d, (digest.encode d).length = digestBits) (backDigest : ∀ d, digest.decode (digest.encode d) = some d)

local notation "num" => Format.number coin numberBits
local notation "dig" => Format.fixed digest digestBits

include long back

include longDigest backDigest in
omit [Add E] [Mul E] [OfNat E 0] in
theorem replied_repetition (S : Constraints) (r : RepetitionResponse Digest E E S) (shape : r.opening.Shaped S.m) :
    Replied (readRepetition coin numberBits digest digestBits S) (repetitionMessages coin numberBits digest digestBits S r)
      r := by
  intro rest
  have fr := replied_front coin numberBits long back S r.zerocheck r.lincheck r.ringSwitch
  have op := replied_opening coin numberBits digest digestBits long back longDigest backDigest S.m r.opening shape
  simp only [Replied, Reads] at fr op
  simp only [readRepetition, repetitionMessages, List.append_assoc, StateT.run_bind, fr]
  simp only [Option.bind_eq_bind, Option.bind_some, op]
  rfl

include longDigest backDigest in
omit [Add E] [Mul E] [OfNat E 0] in
/-- **The response read back from its messages**, where both openings have the schedule's shape. -/
theorem readSession_back (S : Constraints) (r : SessionResponse Digest E E S) (s₁ : r.first.opening.Shaped S.m)
    (s₂ : r.second.opening.Shaped S.m) :
    (readSession coin numberBits digest digestBits S).all (sessionMessages coin numberBits digest digestBits S r) =
      some r := by
  refine Replied.all fun rest => ?_
  have rd : ∀ d, Reads (Draws.next dig) ((dig).write d) d := reads_number digest digestBits longDigest backDigest
  have rq := reads_queried digest digestBits rd
  have root := replied_next (reads_list _ rd r.root)
  have f₁ := replied_repetition coin numberBits digest digestBits long back longDigest backDigest S r.first s₁
  have f₂ := replied_repetition coin numberBits digest digestBits long back longDigest backDigest S r.second s₂
  have o₁ := replied_next (reads_list _ rq r.openings.1)
  have o₂ := replied_next (reads_list _ rq r.openings.2)
  simp only [Replied, Reads] at root f₁ f₂ o₁ o₂
  simp only [readSession, sessionMessages, List.append_assoc, List.cons_append, List.nil_append, StateT.run_bind]
  rw [show ∀ x ms, x :: ms = [x] ++ ms from fun _ _ => rfl, root]
  simp only [Option.bind_eq_bind, Option.bind_some, f₁, f₂]
  rw [show ∀ x ms, x :: ms = [x] ++ ms from fun _ _ => rfl, o₁]
  simp only [Option.bind_some]
  rw [show ∀ x ms, x :: ms = [x] ++ ms from fun _ _ => rfl, o₂]
  rfl

end Constructions.FlockTyped
