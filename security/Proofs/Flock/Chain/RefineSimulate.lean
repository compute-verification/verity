import Proofs.Flock.Chain.RefineFollow
import Proofs.Flock.Chain.RefineTableShape
import Proofs.Flock.Chain.RefineSound

/-!
# The code's runs are plays of the table game

Toward `Simulates` (`RefineKnowledge.lean`) at the lane's session: the table game's strategy that follows the
prover round by round (`RefineFollow.lean`), with the live coins as its coins.

* **`roundScript`**: one repetition's script. After a round's coins it holds the prover's next reply, decoded;
  the coin as the tape has it is the round's coins read through the wire.
* **`roundScript_coin`**: the tape's coin is the game's coin wherever the game reads it the standard way.
* **`roundScript_tape`**: the script's tape is the deployed tape (`tapeFrom`) of the rounds the prover plays.
* **`splitCoins`**, **`tailCoins`**: the live coins of the rounds as each repetition's coins, and
  **`roundsOut_rep`**, **`roundsOut_tail`**: the live play's rounds are each repetition's rounds at its coins.
-/

set_option autoImplicit false

namespace FlockChain

open Verity Verity.Game Verity.Flock.Argument FlockSoundness FlockSoundness.Refine
open FlockSoundness.Game (Msg Step PlaysT AllInh)
open Rounds (Message)

local notation "𝔽" => FlockLevel3.GF128

/-! ## One repetition's script -/

/-- Where the prover is in a repetition: the position of its next reply, the messages before it, the round's
index in the repetition, and the coins drawn so far, as messages. -/
structure RoundState where
  p : ℕ
  earlier : Option (List Message)
  j : ℕ
  seen : List Message

section Script

variable (dg : ByteArray → ByteArray) {mPts : ℕ} (w : Wire mPts) (prover : Rounds.Reply Ask)
  (dec : ℕ → ByteArray → List Msg) (N : ℕ)

/-- The messages before the next coin: the prover's next reply, decoded, while the repetition has rounds left. -/
def roundSeg (st : RoundState) : List Msg :=
  if st.j < N then dec st.j (bytesOf (replyTo prover st.p st.earlier)) else []

/-- The state after a round's coins. -/
def roundNext (st : RoundState) (n : ℕ) (bits : Fin (128 * n) → Bool) : RoundState :=
  ⟨st.p + 2, afterRound prover st.p st.earlier (List.ofFn bits), st.j + 1, st.seen ++ [List.ofFn bits]⟩

/-- **One repetition's script**: after a round's coins, the next state, the prover's next reply decoded, and the
coin as the tape has it (the round's coins, read through the wire). -/
def roundScript : Script RoundState where
  after st n bits := (roundNext prover st n bits, roundSeg prover dec N (roundNext prover st n bits),
    coinMsg true (roundOf dg (bytesOf (replyTo prover st.p st.earlier)) n (w.coins n bits)))

/-- The state after the coins of `L`. -/
def repEnd : (L : List ℕ) → RoundState → Bits L → RoundState
  | [], st, _ => st
  | n :: L, st, b => repEnd L (roundNext prover st n b.1) b.2

/-- The rounds the prover plays over the coins of `L`. -/
def repRds : (L : List ℕ) → RoundState → Bits L → List Flock.Round
  | [], _, _ => []
  | n :: L, st, b =>
    roundOf dg (bytesOf (replyTo prover st.p st.earlier)) n (w.coins n b.1) :: repRds L (roundNext prover st n b.1) b.2

/-- The coins of `L` as messages. -/
def Bits.list : (L : List ℕ) → Bits L → List Message
  | [], _ => []
  | _ :: L, b => List.ofFn b.1 :: Bits.list L b.2

theorem roundScript_final : ∀ (L : List ℕ) (st : RoundState) (b : Bits L),
    (roundScript dg w prover dec N).final L st b = repEnd prover L st b
  | [], _, _ => rfl
  | n :: L, st, b => roundScript_final L (roundNext prover st n b.1) b.2

theorem repEnd_j : ∀ (L : List ℕ) (st : RoundState) (b : Bits L), (repEnd prover L st b).j = st.j + L.length
  | [], _, _ => rfl
  | n :: L, st, b => by
    rw [repEnd, repEnd_j L]
    simp [roundNext]
    omega

theorem repEnd_p : ∀ (L : List ℕ) (st : RoundState) (b : Bits L), (repEnd prover L st b).p = st.p + 2 * L.length
  | [], _, _ => rfl
  | n :: L, st, b => by
    rw [repEnd, repEnd_p L]
    simp [roundNext]
    omega

theorem repEnd_seen : ∀ (L : List ℕ) (st : RoundState) (b : Bits L),
    (repEnd prover L st b).seen = st.seen ++ Bits.list L b
  | [], _, _ => by simp [repEnd, Bits.list]
  | n :: L, st, b => by
    rw [repEnd, repEnd_seen L]
    simp [roundNext, Bits.list]

/-- **The tape's coin is the game's coin** wherever the game reads its coin the standard way through the wire. -/
theorem roundScript_coin (st : RoundState) (n : ℕ) (bits : Fin (128 * n) → Bool) (C : Type)
    (e : (Fin (128 * n) → Bool) ≃ C) (h : Coding.Std w.coins n C e) (y : C)
    (hy : ((roundScript dg w prover dec N).after st n bits).2.2 = ⟨C, y⟩) : y = e bits := by
  have hy' : coinMsg true (roundOf dg (bytesOf (replyTo prover st.p st.earlier)) n (w.coins n bits)) = ⟨C, y⟩ := hy
  rcases h with ⟨hn, hC, rfl⟩ | ⟨hC, rfl⟩
  · subst hn hC
    rw [coinMsg_one] at hy'
    obtain rfl := eq_of_heq (Sigma.mk.inj hy').2
    rfl
  · subst hC
    by_cases h1 : n = 1
    · subst h1
      rw [coinMsg_one] at hy'
      obtain ⟨hF, hheq⟩ := Sigma.mk.inj hy'
      show y = (Coding.at w.coins 1) bits
      unfold Coding.at
      rw [dite_eq_left ⟨rfl, hF⟩]
      exact eq_of_heq (hheq.symm.trans (cast_heq hF _).symm)
    · rw [coinMsg_vec dg _ n _ true (by simp [h1])] at hy'
      obtain rfl := eq_of_heq (Sigma.mk.inj hy').2
      show _ = (Coding.at w.coins n) bits
      unfold Coding.at
      rw [dite_eq_right fun h => h1 h.1]

/-- **The script's tape is the deployed tape of the rounds the prover plays**, for a repetition with as many
rounds left as `L` has coins. -/
theorem roundScript_tape : ∀ (L : List ℕ) (st : RoundState) (b : Bits L), st.j + L.length = N →
    (roundScript dg w prover dec N).tape L st (roundSeg prover dec N st) b =
      tapeFrom dec (fun _ => true) st.j (repRds dg w prover L st b)
  | [], st, b, h => by
    have : ¬ st.j < N := by simp at h; omega
    simp [Script.tape, roundSeg, repRds, tapeFrom, this]
  | n :: L, st, b, h => by
    have hj : st.j < N := by simp at h; omega
    have ih := roundScript_tape L (roundNext prover st n b.1) b.2 (by simp [roundNext] at h ⊢; omega)
    show (roundSeg prover dec N st).map Sum.inl ++
      Sum.inr (coinMsg true (roundOf dg (bytesOf (replyTo prover st.p st.earlier)) n (w.coins n b.1))) ::
        (roundScript dg w prover dec N).tape L (roundNext prover st n b.1)
          (roundSeg prover dec N (roundNext prover st n b.1)) b.2 = _
    rw [ih]
    simp [roundSeg, hj, repRds, tapeFrom, roundOf, roundNext]

end Script

/-! ## The live coins as each repetition's coins -/

/-- The coins of the rounds of repetition `r` over `A`, then of `M`: `A`'s coins and `M`'s. -/
def splitCoins (r : Fin 2) : (A : List ℕ) → (M : List (Fin 2 × ℕ)) → RoundCoins (A.map (r, ·) ++ M) ≃ Bits A × RoundCoins M
  | [], _ => (Equiv.punitProd _).symm
  | _ :: A, M => (Equiv.prodCongr (Equiv.refl _) (splitCoins r A M)).trans (Equiv.prodAssoc _ _ _).symm

/-- The coins of the rounds of repetition `r` over `B`, as `B`'s coins. -/
def tailCoins (r : Fin 2) : (B : List ℕ) → RoundCoins (B.map (r, ·)) ≃ Bits B
  | [] => Equiv.refl Unit
  | _ :: B => Equiv.prodCongr (Equiv.refl _) (tailCoins r B)

/-- The rounds' coins as messages. -/
def RoundCoins.list : (L : List (Fin 2 × ℕ)) → RoundCoins L → List Message
  | [], _ => []
  | _ :: L, ω => List.ofFn ω.1 :: RoundCoins.list L ω.2

theorem RoundCoins.list_injective : ∀ (L : List (Fin 2 × ℕ)) (ω ω' : RoundCoins L),
    RoundCoins.list L ω = RoundCoins.list L ω' → ω = ω'
  | [], _, _, _ => rfl
  | _ :: L, ω, ω', h => by
    simp only [RoundCoins.list, List.cons.injEq] at h
    exact Prod.ext (List.ofFn_injective h.1) (RoundCoins.list_injective L _ _ h.2)

theorem list_splitCoins (r : Fin 2) : ∀ (A : List ℕ) (M : List (Fin 2 × ℕ)) (ω : RoundCoins (A.map (r, ·) ++ M)),
    RoundCoins.list (A.map (r, ·) ++ M) ω =
      Bits.list A (splitCoins r A M ω).1 ++ RoundCoins.list M (splitCoins r A M ω).2
  | [], _, _ => rfl
  | n :: A, M, ω => by
    show List.ofFn ω.1 :: RoundCoins.list (A.map (r, ·) ++ M) ω.2 = _
    rw [list_splitCoins r A M ω.2]
    rfl

theorem list_tailCoins (r : Fin 2) : ∀ (B : List ℕ) (ω : RoundCoins (B.map (r, ·))),
    RoundCoins.list (B.map (r, ·)) ω = Bits.list B (tailCoins r B ω)
  | [], _ => rfl
  | n :: B, ω => by
    show List.ofFn ω.1 :: RoundCoins.list (B.map (r, ·)) ω.2 = _
    rw [list_tailCoins r B ω.2]
    rfl

section LiveRounds

variable (dg : ByteArray → ByteArray) {mPts : ℕ} (w : Wire mPts) (prover : Rounds.Reply Ask)
  (last : ℕ → Option (List Message) → Array ByteArray)

/-- Repetition `r`'s rounds `rs` after the rounds `acc` has. -/
def addRounds (acc : List Flock.Round × List Flock.Round) (r : Fin 2) (rs : List Flock.Round) :
    List Flock.Round × List Flock.Round :=
  if r = 0 then (acc.1 ++ rs, acc.2) else (acc.1, acc.2 ++ rs)

theorem addRounds_cons (acc : List Flock.Round × List Flock.Round) (r : Fin 2) (rd : Flock.Round)
    (rs : List Flock.Round) : addRounds (addRound acc r rd) r rs = addRounds acc r (rd :: rs) := by
  by_cases h : r = 0 <;> simp [addRounds, addRound, h]

theorem addRounds_nil (acc : List Flock.Round × List Flock.Round) (r : Fin 2) : addRounds acc r [] = acc := by
  by_cases h : r = 0 <;> simp [addRounds, h]

/-- **The live play's rounds over a repetition are the repetition's rounds at its coins.** -/
theorem roundsOut_rep (r : Fin 2) : ∀ (A : List ℕ) (M : List (Fin 2 × ℕ)) (st : RoundState)
    (acc : List Flock.Round × List Flock.Round) (ω : RoundCoins (A.map (r, ·) ++ M)),
    roundsOut dg w prover last (A.map (r, ·) ++ M) st.p st.earlier acc ω =
      roundsOut dg w prover last M (repEnd prover A st (splitCoins r A M ω).1).p
        (repEnd prover A st (splitCoins r A M ω).1).earlier
        (addRounds acc r (repRds dg w prover A st (splitCoins r A M ω).1)) (splitCoins r A M ω).2
  | [], M, st, acc, ω => by
    show roundsOut dg w prover last M st.p st.earlier acc ω =
      roundsOut dg w prover last M st.p st.earlier (addRounds acc r []) ω
    rw [addRounds_nil]
  | n :: A, M, st, acc, ω => by
    have ih := roundsOut_rep r A M (roundNext prover st n ω.1)
      (addRound acc r (roundOf dg (bytesOf (replyTo prover st.p st.earlier)) n (w.coins n ω.1))) ω.2
    rw [addRounds_cons] at ih
    show roundsOut dg w prover last (A.map (r, ·) ++ M) (st.p + 2)
      (afterRound prover st.p st.earlier (List.ofFn ((w.coins n).symm (w.coins n ω.1)))) _ ω.2 = _
    rw [Equiv.symm_apply_apply]
    exact ih

/-- **The live play's last repetition**: its rounds at its coins, and the proof files after them. -/
theorem roundsOut_tail (r : Fin 2) : ∀ (B : List ℕ) (st : RoundState) (acc : List Flock.Round × List Flock.Round)
    (ω : RoundCoins (B.map (r, ·))),
    roundsOut dg w prover last (B.map (r, ·)) st.p st.earlier acc ω =
      (addRounds acc r (repRds dg w prover B st (tailCoins r B ω)),
        last (repEnd prover B st (tailCoins r B ω)).p (repEnd prover B st (tailCoins r B ω)).earlier)
  | [], st, acc, ω => by
    show (acc, last st.p st.earlier) = (addRounds acc r [], last st.p st.earlier)
    rw [addRounds_nil]
  | n :: B, st, acc, ω => by
    have ih := roundsOut_tail r B (roundNext prover st n ω.1)
      (addRound acc r (roundOf dg (bytesOf (replyTo prover st.p st.earlier)) n (w.coins n ω.1))) ω.2
    rw [addRounds_cons] at ih
    show roundsOut dg w prover last (B.map (r, ·)) (st.p + 2)
      (afterRound prover st.p st.earlier (List.ofFn ((w.coins n).symm (w.coins n ω.1)))) _ ω.2 = _
    rw [Equiv.symm_apply_apply]
    exact ih

end LiveRounds

end FlockChain
