import Proofs.Constructions.FlockTyped.TurnsLaw
import Proofs.Constructions.FlockTyped.DrawsBack

/-! Flock's conversation, the laws of its run against any prover: the run is accepted exactly where its response
reads and `flock` accepts it (`run_law`), its response read from its prover's messages at their moves
(`response_reads`), and its messages come in the order of the draws (`session_order`, from `order_law`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

variable {E Digest : Type} (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints)
  [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] [DecidableEq Digest]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (ω : Nat → E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : Nat)
  (low : E → Nat)

/-- **A verdict that reads the coins and the response**: against draws as many as the moves draw that read back as the
coins c, the run is accepted exactly where its response reads and `accept` takes it at c. -/
theorem accepted_iff {C R : Type} (ts : List Move) (readC : Draws C) (readR : Replies R) (accept : R → C → Bool)
    (σ : Strategy) (c : C) (draws : List Message) (count : drawsIn ts ts.length = draws.length)
    (back : readC.all draws.flatten = some c) :
    verdictRun ts (decideBy readC readR accept) σ draws = some [true] ↔
      (((chainMessages ts σ draws).mapM id).bind fun ms => readR.all (split ts ms).1).any fun r => accept r c := by
  have drawn : ∀ ms, chainMessages ts σ draws = ms.map some → (split ts ms).2 = draws := by
    intro ms sent
    have := (split_draws σ draws ts 0 0 [] [] ms rfl (by simpa [chainMessages] using sent)).1
    rw [this, count, List.drop_zero, List.take_length]
  rw [verdict_true]
  constructor
  · rintro ⟨ms, sent, ok⟩
    rw [sent, mapM_map_some, Option.bind_some]
    unfold decideBy at ok
    rw [drawn ms sent, back] at ok
    revert ok
    cases readR.all (split ts ms).1 with
    | none => simp
    | some r => simp
  · intro ok
    cases all : (chainMessages ts σ draws).mapM id with
    | none => simp [all] at ok
    | some ms =>
      have sent := eq_map_some all
      refine ⟨ms, sent, ?_⟩
      rw [all, Option.bind_some] at ok
      unfold decideBy
      rw [drawn ms sent, back]
      revert ok
      cases readR.all (split ts ms).1 with
      | none => simp
      | some r => simp

/-- **The order on a prefix of the moves**: two draw lists that agree on the prefix's draws give the same messages
over it. -/
theorem prefix_order (a b : List Move) (σ : Strategy) (d d' : List Message) (same : d.take (drawCount a) = d'.take (drawCount a)) :
    (chainMessages (a ++ b) σ d).take a.length = (chainMessages (a ++ b) σ d').take a.length := by
  cases a with
  | nil => simp
  | cons t a =>
    have := order_law (t :: a ++ b) σ d d' a.length (by
      rw [show a.length + 1 = (t :: a).length from rfl, drawsIn_prefix]; exact same)
    simpa using this

/-- **The move after X**, where it is the prover's: it is the prover's message after X's, its draws X's. -/
theorem send_after (X Y : List Move) :
    (X ++ .send :: Y)[X.length]? = some .send ∧ sendsIn (X ++ .send :: Y) X.length = sendsIn X X.length ∧
      drawsIn (X ++ .send :: Y) (X.length + 1) = drawCount X := by
  refine ⟨by simp, ?_, ?_⟩
  · simp [sendsIn, List.take_append_of_le_length (Nat.le_refl _)]
  · rw [drawsIn, List.take_length_add_append, List.countP_append]; simp [drawCount, Move.isDraw]

/-- **Any prover's run** (`RunLaw`). -/
theorem run_law : RunLaw coin numberBits digest digestBits D commit constraints lagrange skip pinned packing ω node leaf
    saltBits low := by
  intro s σ c codecs fit
  exact accepted_iff _ _ _ _ σ c _ (draws_back coin numberBits (constraints s) numberBits c fit)
    (readSessionCoins_back coin numberBits codecs.long codecs.back (constraints s) c fit)

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] [DecidableEq Digest] in
/-- **What a response that reads was read from**: the prover's messages, one a move of theirs; where move T is the
    prover's, its message is the one the response was read from at T's place among them. For any prover. -/
theorem response_reads (s : DecidedStatement D commit) (σ : Strategy) (c : SessionCoins E (constraints s))
    (m : SessionResponse Digest E E (constraints s))
    (h : response coin numberBits digest digestBits D commit constraints s σ c = some m) :
    let ts := sessionTurns (constraints s) numberBits
    ∃ sends, (readSession coin numberBits digest digestBits (constraints s)).all sends = some m ∧
      sends.length = sendsIn ts ts.length ∧ ∀ T, ts[T]? = some .send →
        ((chainMessages ts σ (sessionDraws coin numberBits c))[T]?).join = sends[sendsIn ts T]? := by
  intro ts
  unfold response at h
  cases e : (chainMessages ts σ (sessionDraws coin numberBits c)).mapM id with
  | none => rw [e] at h; simp at h
  | some ms =>
    rw [e, Option.bind_some] at h
    have sent := eq_map_some e
    have len : ms.length = ts.length := by
      have := length_chainMessages ts σ (sessionDraws coin numberBits c)
      rwa [sent, List.length_map] at this
    refine ⟨(split ts ms).1, h, length_split _ ms len, fun T hT => ?_⟩
    have := split_slotAt ts ms T len
    rw [slotAt_send _ T hT] at this
    simp only at this
    rw [this, sent, List.getElem?_map]
    cases ms[T]? <;> rfl

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] in
/-- **The session's order** (`SessionOrder`). -/
theorem session_order : SessionOrder (E := E) coin numberBits := by
  intro S σ c c' fc fc'
  constructor
  · refine order_law _ σ _ _ 0 ?_
    have : drawsIn (sessionTurns S numberBits) 1 = 0 := by simp [sessionTurns, drawsIn, Move.isDraw]
    rw [this]; rfl
  · intro hp hf
    have shape : sessionTurns S numberBits =
        ([Move.send, .draw (2 * (24 + S.blocksLog) * numberBits)] ++ repetitionTurns S numberBits) ++
          (repetitionTurns S numberBits ++ [.send, .send]) := by simp [sessionTurns]
    have len : 2 + (repetitionTurns S numberBits).length =
        ([Move.send, .draw (2 * (24 + S.blocksLog) * numberBits)] ++ repetitionTurns S numberBits).length := by
      simp; omega
    rw [len, shape]
    refine prefix_order _ _ σ _ _ ?_
    rw [drawCount_append, drawCount_repetition coin numberBits S numberBits c.first fc.1]
    simp only [drawCount, Move.isDraw, List.countP_cons, List.countP_nil, sessionDraws, ← hp, ← hf]
    rw [Nat.add_comm]
    simp [List.take_succ_cons]

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] in
/-- **The messages before move t are fixed by the coins before it**, for any prover. -/
theorem messages_of_coinsBefore (S : Constraints) (σ : Strategy) (c c' : SessionCoins E S) (t : Nat)
    (same : coinsBefore coin numberBits c t = coinsBefore coin numberBits c' t) :
    (chainMessages (sessionTurns S numberBits) σ (sessionDraws coin numberBits c)).take t =
      (chainMessages (sessionTurns S numberBits) σ (sessionDraws coin numberBits c')).take t := by
  cases t with
  | zero => simp
  | succ t => exact order_law _ σ _ _ t same

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] in
/-- **Any reading of the messages before move t is fixed by the coins before it**, for any prover. -/
theorem part_of_coinsBefore {X : Type} (S : Constraints) (σ : Strategy) (readPart : List (Option Message) → Option X)
    (c c' : SessionCoins E S) (t : Nat) (same : coinsBefore coin numberBits c t = coinsBefore coin numberBits c' t) :
    readPart ((chainMessages (sessionTurns S numberBits) σ (sessionDraws coin numberBits c)).take t) =
      readPart ((chainMessages (sessionTurns S numberBits) σ (sessionDraws coin numberBits c')).take t) := by
  rw [messages_of_coinsBefore coin numberBits S σ c c' t same]

end Constructions.FlockTyped
