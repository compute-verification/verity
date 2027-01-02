module

public import Proofs.Constructions.FlockTyped.Turns
public import Proofs.Constructions.FlockTyped.DrawsBack

/-! Challenge order for Flock against an arbitrary prover. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

variable {E Digest : Type} (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints)

/-- **The order on a prefix of the moves**: two draw lists that agree on the prefix's draws give the same messages
over it. -/
theorem prefix_order (a b : List Move) (σ : Strategy) (d d' : List Message) (same : d.take (drawCount a) = d'.take (drawCount a)) :
    (recordTurns (a ++ b) σ d).take a.length = (recordTurns (a ++ b) σ d').take a.length := by
  exact recordTurns_prefix _ _ _ _ _ (by rw [drawsIn_prefix]; exact same)

/-- **The move after X**, where it is the prover's: it is the prover's message after X's, its draws X's. -/
theorem send_after (X Y : List Move) :
    (X ++ .send :: Y)[X.length]? = some .send ∧ sendsIn (X ++ .send :: Y) X.length = sendsIn X X.length ∧
      drawsIn (X ++ .send :: Y) (X.length + 1) = drawCount X := by
  refine ⟨by simp, ?_, ?_⟩
  · simp [sendsIn, List.take_append_of_le_length (Nat.le_refl _)]
  · rw [drawsIn, List.take_length_add_append, List.countP_append]; simp [drawCount, Move.isDraw]

/-- **What a response that reads was read from**: the prover's messages, one a move of theirs; where move T is the
    prover's, its message is the one the response was read from at T's place among them. For any prover. -/
theorem response_reads (s : DecidedStatement D commit) (σ : Strategy) (c : SessionCoins E (constraints s))
    (m : SessionResponse Digest E E (constraints s))
    (h : response coin numberBits digest digestBits D commit constraints s σ c = some m) :
    let ts := sessionTurns (constraints s) numberBits
    ∃ sends, (readSession coin numberBits digest digestBits (constraints s)).all sends = some m ∧
      sends.length = sendsIn ts ts.length ∧ ∀ T, ts[T]? = some .send →
        ((recordTurns ts σ (sessionDraws coin numberBits c))[T]?).join = sends[sendsIn ts T]? := by
  intro ts
  unfold response at h
  cases e : (recordTurns ts σ (sessionDraws coin numberBits c)).mapM id with
  | none => rw [e] at h; simp at h
  | some ms =>
    rw [e, Option.bind_some] at h
    have sent := eq_map_some e
    have len : ms.length = ts.length := by
      have := length_recordTurns ts σ (sessionDraws coin numberBits c)
      rwa [sent, List.length_map] at this
    refine ⟨(split ts ms).1, h, length_split _ ms len, fun T hT => ?_⟩
    rw [split_sendsIn ts ms T len hT, sent, List.getElem?_map]
    cases ms[T]? <;> rfl

/-- In a pair of repetitions, the initial commitment is unconditional.
The first repetition needs enough draws to fix its own prefix. -/
theorem twicePhase_order {R C O : Type} (S : Constraints) (p : Phase R C) (owed : Format O) (σ : Strategy) (v v' : LinkPoints E S)
    (x x' y y' : C) :
    let q := twicePhase coin numberBits digest digestBits S p owed
    (recordTurns q.turns σ (q.draws ((), v, x, y, (), ()))).take 1 =
      (recordTurns q.turns σ (q.draws ((), v', x', y', (), ()))).take 1 ∧
    (v = v' → x = x' → p.Fits x → (recordTurns q.turns σ (q.draws ((), v, x, y, (), ()))).take (2 + p.turns.length) =
      (recordTurns q.turns σ (q.draws ((), v', x', y', (), ()))).take (2 + p.turns.length)) := by
  intro q
  have turns : q.turns = _ := twicePhase_turns ..
  rw [turns]
  refine ⟨recordTurns_prefix _ σ _ _ 1 (by simp [drawsIn, Move.isDraw]), ?_⟩
  rintro rfl rfl fit
  rw [show 2 + p.turns.length = ([Move.send, .draw (2 * (24 + S.blocksLog) * numberBits)] ++ p.turns).length by simp; omega]
  refine prefix_order _ _ σ _ _ ?_
  have draws : ∀ y, q.draws ((), v, x, y, (), ()) =
      ((Format.vector (Format.vector (Format.number coin numberBits) (24 + S.blocksLog)) 2).write v :: p.draws x) ++ p.draws y :=
    fun y => by simp [q, twicePhase, Phase.draws]
  have n : drawCount ([Move.send, .draw (2 * (24 + S.blocksLog) * numberBits)] ++ p.turns) =
      ((Format.vector (Format.vector (Format.number coin numberBits) (24 + S.blocksLog)) 2).write v :: p.draws x).length := by
    rw [drawCount_append, List.length_cons, p.length_draws x fit, Nat.add_comm]; rfl
  rw [n, draws, draws, List.take_left, List.take_left]

/-- The initial commitment precedes every challenge. Once the link points
and first repetition are fixed, the rest of the challenges cannot affect
that prefix. Only the first repetition needs its prescribed lengths. -/
theorem session_order (S : Constraints) (σ : Strategy) (c c' : SessionCoins E S) :
    let log := fun x : SessionCoins E S =>
      recordTurns (sessionTurns S numberBits) σ (sessionDraws coin numberBits x)
    let n := 2 + (repetitionTurns S numberBits).length
    (log c).take 1 = (log c').take 1 ∧
      (c.points = c'.points → c.first = c'.first → c.first.opening.Fit S → (log c).take n = (log c').take n) := by
  intro log n
  have order := twicePhase_order coin numberBits .nothing 0 S (repetitionPhase coin numberBits .nothing 0 S)
    (.queries .nothing 0) σ c.points c'.points c.first c'.first c.second c'.second
  exact ⟨order.1,fun points first fit => order.2 points first ((repetitionPhase_fits ..).mpr fit)⟩

/-- **The messages before move t are fixed by the coins before it**, for any prover. -/
theorem messages_of_coinsBefore (S : Constraints) (σ : Strategy) (c c' : SessionCoins E S) (t : Nat)
    (same : coinsBefore coin numberBits c t = coinsBefore coin numberBits c' t) :
    (recordTurns (sessionTurns S numberBits) σ (sessionDraws coin numberBits c)).take t =
      (recordTurns (sessionTurns S numberBits) σ (sessionDraws coin numberBits c')).take t := by
  exact recordTurns_prefix _ _ _ _ _ same

/-- **Any reading of the messages before move t is fixed by the coins before it**, for any prover. -/
theorem part_of_coinsBefore {X : Type} (S : Constraints) (σ : Strategy) (readPart : List (Option Message) → Option X)
    (c c' : SessionCoins E S) (t : Nat) (same : coinsBefore coin numberBits c t = coinsBefore coin numberBits c' t) :
    readPart ((recordTurns (sessionTurns S numberBits) σ (sessionDraws coin numberBits c)).take t) =
      readPart ((recordTurns (sessionTurns S numberBits) σ (sessionDraws coin numberBits c')).take t) := by
  rw [messages_of_coinsBefore coin numberBits S σ c c' t same]

end Constructions.FlockTyped
