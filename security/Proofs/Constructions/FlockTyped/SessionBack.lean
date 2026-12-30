import Proofs.Constructions.FlockTyped.MessagesBack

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
theorem replied_fold (m l : Nat) (f : Fold Digest E) (hr : lanesAt m l - 1 ≤ f.rounds.length)
    (hs : f.samples.length = 2) :
    Replied (readFold coin numberBits digest digestBits m l) (foldMessages coin numberBits digest digestBits m l f) f := by
  obtain ⟨rounds, cap, samples, batch⟩ := f
  match samples, hs with
  | [s₀, s₁], _ =>
  intro rest
  have rs := reads_said coin numberBits long back
  have rd : ∀ d, Reads (Draws.next dig) ((dig).write d) d := reads_number digest digestBits longDigest backDigest
  have head := replied_listM _ _ (fun x => replied_next (rs x)) (rounds.take (lanesAt m l - 1))
  rw [List.length_take, Nat.min_eq_left hr] at head
  have close := replied_next (reads_pair (reads_list _ rs (rounds.drop (lanesAt m l - 1))) (reads_list _ rd cap))
  have sample := fun (s : E × Said E) => replied_next (reads_pair (reads_number coin numberBits long back s.1) (rs s.2))
  have bt := replied_next (rs batch)
  simp only [Replied, Reads] at head close sample bt
  simp only [readFold, foldMessages, List.map_cons, List.map_nil, List.append_assoc, List.cons_append,
    List.nil_append, StateT.run_bind]
  rw [head]
  simp only [Option.bind_eq_bind, Option.bind_some]
  rw [show ∀ x ms, x :: ms = [x] ++ ms from fun _ _ => rfl, close]
  simp only [Option.bind_some]
  rw [show ∀ x ms, x :: ms = [x] ++ ms from fun _ _ => rfl, sample s₀]
  simp only [Option.bind_some]
  rw [show ∀ x ms, x :: ms = [x] ++ ms from fun _ _ => rfl, sample s₁]
  simp only [Option.bind_some]
  rw [show (num).said.write batch :: rest = [(num).said.write batch] ++ rest from rfl, bt]
  simp [List.take_append_drop]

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
  have rq : ∀ q : Queried Digest, Reads (Draws.next (Format.queried dig)) ((Format.queried dig).write q) q := fun q =>
    reads_map (f := (Format.list (Format.list Format.word)).pair
        ((Format.list (Format.list Format.bit)).pair (Format.list (Format.list dig))))
      (fun p => (⟨p.1, p.2.1, p.2.2⟩ : Queried Digest)) (fun q => (q.rows, q.salts, q.paths)) rfl
      (reads_pair (reads_list _ (reads_list _ reads_word) _)
        (reads_pair (reads_list _ (reads_list _ reads_bit) _) (reads_list _ (reads_list _ rd) _)))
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
