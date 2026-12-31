import Proofs.Constructions.FlockTyped.OpeningPhaseLaw

/-! The coins read back from what is drawn: each reader of `Conversation.lean` reads the values its writer writes, in
front of anything (`Reads`), so `readSessionCoins` reads every coin of the schedule's lengths back from its draws
(`readSessionCoins_back`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

section reads
variable {X : Type}

theorem Reads.all {r : Draws X} {m : Message} {x : X} (a : Reads r m x) : r.all m = some x := by
  have h := a []
  rw [List.append_nil] at h
  unfold Draws.all
  rw [show r m = some (x, []) from h]

/-- A level's answers read back. -/
theorem reads_queried {Digest : Type} (digest : Codec Digest) (digestBits : Nat)
    (rd : ∀ d, Reads (Draws.next (Format.fixed digest digestBits)) ((Format.fixed digest digestBits).write d) d)
    (q : Queried Digest) : Reads (Draws.next (Format.queried (.fixed digest digestBits)))
      ((Format.queried (.fixed digest digestBits)).write q) q :=
  reads_map (f := (Format.list (Format.list Format.word)).pair
      ((Format.list (Format.list Format.bit)).pair (Format.list (Format.list (.fixed digest digestBits)))))
    (fun p => (⟨p.1, p.2.1, p.2.2⟩ : Queried Digest)) (fun q => (q.rows, q.salts, q.paths)) rfl
    (reads_pair (reads_list _ (reads_list _ reads_word) _)
      (reads_pair (reads_list _ (reads_list _ reads_bit) _) (reads_list _ (reads_list _ rd) _)))

end reads

section formats
variable {E : Type} (coin : Codec E) (numberBits : Nat)
  (long : ∀ e, (coin.encode e).length = numberBits) (back : ∀ e, coin.decode (coin.encode e) = some e)
include long back

theorem reads_repetition (S : Constraints) (c : RepetitionCoins E S) (fit : c.opening.Fit S) :
    Reads (readRepetitionCoins coin numberBits S) (repetitionDraws coin numberBits c).flatten c := fun rest => by
  have fr := reads_front coin numberBits long back S c
  have op := reads_opening coin numberBits long back S c.opening fit
  simp only [Reads] at fr op
  simp only [readRepetitionCoins, repetitionDraws, List.flatten_append, List.append_assoc, StateT.run_bind, fr, op,
    Option.bind_eq_bind, Option.bind_some, StateT.run_pure]
  rfl

/-- **The coins read back from their draws.** -/
theorem readSessionCoins_back (S : Constraints) (c : SessionCoins E S) (fit : c.Fit) :
    (readSessionCoins coin numberBits S).all (sessionDraws coin numberBits c).flatten = some c := by
  have points := reads_next_vector _ (reads_next_vector _ (reads_number coin numberBits long back) (24 + S.blocksLog))
    2 c.points
  have r₁ := reads_repetition coin numberBits long back S c.first fit.1
  have r₂ := reads_repetition coin numberBits long back S c.second fit.2
  simp only [Reads] at points r₁ r₂
  refine Reads.all fun rest => ?_
  simp only [readSessionCoins, sessionDraws, List.flatten_append, List.flatten_cons, List.flatten_nil, List.append_nil,
    List.append_assoc, StateT.run_bind, points, r₁, r₂, Option.bind_eq_bind, Option.bind_some, StateT.run_pure]
  rfl

end formats

/-! ## As many draws as the moves draw -/

theorem drawsIn_length (ts : List Move) : drawsIn ts ts.length = drawCount ts := by
  simp only [drawsIn, drawCount, List.take_length]

variable {E : Type} (coin : Codec E) (numberBits : Nat)

theorem drawCount_repetition (S : Constraints) (r : RepetitionCoins E S) (fit : r.opening.Fit S) :
    drawCount (repetitionTurns S numberBits) = (repetitionDraws coin numberBits r).length := by
  simp only [repetitionTurns, drawCount_append, repetitionDraws, List.length_append,
    length_frontDraws coin numberBits S r numberBits, length_openingDraws coin numberBits S r.opening fit]

theorem draws_back (S : Constraints) (c : SessionCoins E S) (fit : c.Fit) :
    drawsIn (sessionTurns S numberBits) (sessionTurns S numberBits).length = (sessionDraws coin numberBits c).length := by
  rw [drawsIn_length]
  have e₁ := drawCount_repetition coin numberBits S _ fit.1
  have e₂ := drawCount_repetition coin numberBits S _ fit.2
  simp only [sessionTurns, drawCount_append, sessionDraws, List.length_append, ← e₁, ← e₂]
  simp [drawCount, Move.isDraw, List.countP_cons]

/-- The draws among a prefix of the moves are its own. -/
theorem drawsIn_prefix (a b : List Move) : drawsIn (a ++ b) a.length = drawCount a := by
  simp [drawsIn, drawCount, List.take_left']

end Constructions.FlockTyped
