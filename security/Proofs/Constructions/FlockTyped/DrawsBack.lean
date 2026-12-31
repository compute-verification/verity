module

public import Proofs.Constructions.FlockTyped.OpeningPhaseLaw

/-! **The session's laws**, `Phase`'s at `sessionPhase`: the coins it reads back are those of the schedule's lengths
(`sessionPhase_fits`), the responses those of its shape (`sessionPhase_shaped`); so the response reads back from its
messages (`readSession_back`) and the coins from their draws (`readSessionCoins_back`), as many as the moves draw
(`draws_back`). -/

@[expose] public section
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
    (q : Queried Digest) : Reads (Draws.next (Format.queried (.paths digest digestBits)))
      ((Format.queried (.paths digest digestBits)).write q) q := by
  unfold Format.queried
  rw [Format.rows_eq, Format.words_eq, Format.salts_eq, Format.paths_eq]
  exact reads_map (f := (Format.list (Format.list Format.word)).pair
      ((Format.list Format.bits).pair (Format.list (.fixedList digest digestBits))))
    (fun p => (⟨p.1, p.2.1, p.2.2⟩ : Queried Digest)) (fun q => (q.rows, q.salts, q.paths)) rfl
    (reads_pair (reads_list _ (reads_list _ reads_word) _)
      (reads_pair (reads_list _ reads_bits _) (reads_list _ (reads_fixedList rd) _)))

theorem reads_queries {Digest : Type} (digest : Codec Digest) (w : Nat)
    (rd : ∀ d, Reads (Draws.next (Format.fixed digest w)) ((Format.fixed digest w).write d) d)
    (qs : List (Queried Digest)) : Reads (Draws.next (Format.queries digest w))
      ((Format.queries digest w).write qs) qs := by
  rw [Format.queries_eq]
  exact reads_list _ (reads_queried digest w rd) qs

end reads

/-! ## The session's laws -/

section session
variable {E Digest : Type} (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
local notation "num" => Format.number coin numberBits
local notation "dig" => Format.fixed digest digestBits

/-- A session's turns: the cap and the link points, then the repetition's twice, then the two openings. -/
theorem twicePhase_turns {R C O : Type} (S : Constraints) (p : Phase R C) (owed : Format O) :
    (twicePhase coin numberBits digest digestBits S p owed).turns =
      ([.send, .draw (2 * (24 + S.blocksLog) * numberBits)] ++ p.turns) ++ (p.turns ++ [.send, .send]) := by
  simp only [twicePhase, Phase.turns_append, Phase.turns_send, Phase.turns_draw, List.cons_append, List.nil_append]

theorem sessionTurns_eq (S : Constraints) (bits : Nat) : sessionTurns S bits =
    ([.send, .draw (2 * (24 + S.blocksLog) * bits)] ++ repetitionTurns S bits) ++
      (repetitionTurns S bits ++ [.send, .send]) :=
  twicePhase_turns ..

theorem repetitionTurns_eq (S : Constraints) (bits : Nat) : repetitionTurns S bits = frontTurns S bits ++ openingTurns S.m bits :=
  Phase.turns_append _ _

theorem sessionDraws_eq {S : Constraints} (c : SessionCoins E S) : sessionDraws coin numberBits c =
    (Format.vector (Format.vector num (24 + S.blocksLog)) 2).write c.points ::
      (repetitionDraws coin numberBits c.first ++ repetitionDraws coin numberBits c.second) := by
  simp only [sessionDraws, sessionPhase, twicePhase, Phase.draws, List.nil_append, List.cons_append, List.append_nil]
  rfl

theorem repetitionPhase_fits (S : Constraints) (c : RepetitionCoins E S) :
    (repetitionPhase coin numberBits digest digestBits S).Fits c ↔ c.opening.Fit S := by
  simp only [repetitionPhase, Phase.Fits, front_fits, openingPhase_fits, true_and, and_true]

theorem repetitionPhase_shaped (S : Constraints) (r : RepetitionResponse Digest E E S) :
    (repetitionPhase coin numberBits digest digestBits S).Shaped r ↔ r.opening.Shaped S.m := by
  simp only [repetitionPhase, Phase.Shaped, front_shaped, openingPhase_shaped, true_and, and_true]

/-- **The coins the session reads back** are those whose openings' have the schedule's lengths. -/
theorem sessionPhase_fits (S : Constraints) (c : SessionCoins E S) :
    (sessionPhase coin numberBits digest digestBits S).Fits c ↔ c.Fit := by
  simp only [sessionPhase, twicePhase, Phase.Fits, repetitionPhase_fits, true_and, and_true, SessionCoins.Fit]

/-- **The responses the session reads back** are those whose openings have the schedule's shape. -/
theorem sessionPhase_shaped (S : Constraints) (r : SessionResponse Digest E E S) :
    (sessionPhase coin numberBits digest digestBits S).Shaped r ↔
      r.first.opening.Shaped S.m ∧ r.second.opening.Shaped S.m := by
  simp only [sessionPhase, twicePhase, Phase.Shaped, repetitionPhase_shaped, true_and, and_true]

section back
variable (long : ∀ e, (coin.encode e).length = numberBits) (back : ∀ e, coin.decode (coin.encode e) = some e)
include long back

/-- A session's formats read back what they write, where its repetition's do and what each owes does. -/
theorem twicePhase_backs {R C O : Type} {sends : Prop} (dback : sends → ∀ d, Reads (Draws.next dig) ((dig).write d) d)
    (S : Constraints) (p : Phase R C) (b : p.Backs sends) (owed : Format O)
    (o : sends → ∀ x, Reads (Draws.next owed) (owed.write x) x) :
    (twicePhase coin numberBits digest digestBits S p owed).Backs sends :=
  ⟨fun h => reads_fixedList (dback h), fun v => ⟨reads_next_vector _ (reads_next_vector _ (reads_number coin numberBits long back) _) 2 v,
    (length_writeVector _ _ (length_vector coin numberBits long _) 2 v).trans (Nat.mul_assoc ..).symm⟩, b, b, o, o⟩

/-- **The session's formats read back what they write.** -/
theorem sessionPhase_backs (sends : Prop) (dback : sends → ∀ d, Reads (Draws.next dig) ((dig).write d) d) (S : Constraints) :
    (sessionPhase coin numberBits digest digestBits S).Backs sends :=
  twicePhase_backs coin numberBits digest digestBits long back dback S (repetitionPhase coin numberBits digest digestBits S)
    ⟨front_backs coin numberBits long back sends S, openingPhase_backs coin numberBits digest digestBits long back sends dback S.m⟩
    _ fun h => reads_queries digest digestBits (dback h)

/-- **The response read back from its messages**, where both openings have the schedule's shape. -/
theorem readSession_back (longDigest : ∀ d, (digest.encode d).length = digestBits)
    (backDigest : ∀ d, digest.decode (digest.encode d) = some d) (S : Constraints) (r : SessionResponse Digest E E S)
    (s₁ : r.first.opening.Shaped S.m) (s₂ : r.second.opening.Shaped S.m) :
    (readSession coin numberBits digest digestBits S).all (sessionMessages coin numberBits digest digestBits S r) = some r :=
  (Phase.replied _ (sessionPhase_backs coin numberBits digest digestBits long back True
    (fun _ => reads_number digest digestBits longDigest backDigest) S) _ ((sessionPhase_shaped ..).mpr ⟨s₁, s₂⟩)).all

/-- **The coins read back from their draws.** -/
theorem readSessionCoins_back (S : Constraints) (c : SessionCoins E S) (fit : c.Fit) :
    (readSessionCoins coin numberBits S).all (sessionDraws coin numberBits c).flatten = some c :=
  Reads.all (Phase.drawn _ (sessionPhase_backs coin numberBits .nothing 0 long back False nofun S) _
    ((sessionPhase_fits ..).mpr fit))

/-- **Every draw has its move's width**, for coins of the schedule's lengths. -/
theorem sessionDraws_widths (S : Constraints) (c : SessionCoins E S) (fit : c.Fit) :
    (sessionDraws coin numberBits c).map List.length = drawWidths (sessionTurns S numberBits) :=
  Phase.widths _ (sessionPhase_backs coin numberBits .nothing 0 long back False nofun S) _
    ((sessionPhase_fits ..).mpr fit)

end back

/-- **The coins mix**: for coins of the schedule's lengths, the draws of one up to any draw and the other's from it
are the draws of coins of the schedule's lengths. -/
theorem mixes_session (S : Constraints) : Mixes (sessionDraws coin numberBits) (SessionCoins.Fit (E := E) (S := S)) := by
  have h := (sessionPhase coin numberBits .nothing 0 S).mixes
  rwa [show Phase.Fits _ = SessionCoins.Fit (E := E) (S := S) from funext fun c => propext (sessionPhase_fits ..)] at h

end session

/-! ## As many draws as the moves draw -/

theorem drawsIn_length (ts : List Move) : drawsIn ts ts.length = drawCount ts := by
  simp only [drawsIn, drawCount, List.take_length]

variable {E : Type} (coin : Codec E) (numberBits : Nat)

theorem drawCount_repetition (S : Constraints) (r : RepetitionCoins E S) (fit : r.opening.Fit S) :
    drawCount (repetitionTurns S numberBits) = (repetitionDraws coin numberBits r).length :=
  (Phase.length_draws (repetitionPhase coin numberBits .nothing 0 S) r ((repetitionPhase_fits ..).mpr fit)).symm

theorem draws_back (S : Constraints) (c : SessionCoins E S) (fit : c.Fit) :
    drawsIn (sessionTurns S numberBits) (sessionTurns S numberBits).length = (sessionDraws coin numberBits c).length :=
  (drawsIn_length _).trans (Phase.length_draws (sessionPhase coin numberBits .nothing 0 S) c
    ((sessionPhase_fits ..).mpr fit)).symm

/-- The draws among a prefix of the moves are its own. -/
theorem drawsIn_prefix (a b : List Move) : drawsIn (a ++ b) a.length = drawCount a := by
  simp [drawsIn, drawCount, List.take_left']

end Constructions.FlockTyped
