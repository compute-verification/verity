import Proofs.Flock.Argument.Run.Follow
import Proofs.Flock.Argument.Run.TableCoins
import Proofs.Flock.Argument.Run.Sound

/-!
# The code's runs are plays of the table game

`simulates`: `Simulates` (`Run/Knowledge.lean`) at Core's session, so knowledge soundness at Core's run
(`Run/AtSetting.lean`) has no simulation left to assume. The table game's strategy follows the prover
round by round (`Run/Follow.lean`), with the live coins as its coins.

* **`roundScript`**: one repetition's script. After a round's coins it holds the prover's next reply, decoded;
  the coin as the tape has it is the round's coins read through the wire.
* **`roundScript_coin`**: the tape's coin is the game's coin wherever the game reads it the standard way.
* **`roundScript_tape`**: the script's tape is the deployed tape (`tapeFrom`) of the rounds the prover plays.
* **`splitCoins`**, **`tailCoins`**: the live coins of the rounds as each repetition's coins, and
  **`roundsOut_rep`**, **`roundsOut_tail`**: the live play's rounds are each repetition's rounds at its coins.
* **`Reps`**: a table game of two repetitions on the run's rounds (the cap, the link points, the two repetitions
  concurrently, the openings), and **`Reps.play`**, its play at any profile's protocol (`runAtWith o`). It sends the cap
  the prover's root reads as, runs repetition 0 to its end and then repetition 1, and sends the openings the proof
  files hold only after a play that fitted throughout on a complete run; otherwise `none` (`Reps.lastOpens`).
* **`Reps.view`**, **`Reps.play_read`**: what the extractor reads of the play is one function of the run.
* **`Reps.play_accepted`**: an accepted run is an accepted play, wherever the decoder is right (`Refine.Decodes`).
* **`Reps.simulates`**: the two together, `Simulates`. `Play.sendCongr` and `Simulates.sendCongr` carry it to a game
  equal to the table game after its first message.
* The plain table is one (`Scope.reps`): **`tablePlay`** and **`simulates`**, from `decodes` (`Run/Sound.lean`).
  The masked table is another (`Masked/Simulate.lean`).
-/

set_option autoImplicit false

universe u

namespace FlockArgument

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
private def repEnd : (L : List ℕ) → RoundState → CoinBits L → RoundState
  | [], st, _ => st
  | n :: L, st, b => repEnd L (roundNext prover st n b.1) b.2

/-- The rounds the prover plays over the coins of `L`. -/
def repRds : (L : List ℕ) → RoundState → CoinBits L → List Flock.Round
  | [], _, _ => []
  | n :: L, st, b =>
    roundOf dg (bytesOf (replyTo prover st.p st.earlier)) n (w.coins n b.1) :: repRds L (roundNext prover st n b.1) b.2

/-- The coins of `L` as messages. -/
def CoinBits.list : (L : List ℕ) → CoinBits L → List Message
  | [], _ => []
  | _ :: L, b => List.ofFn b.1 :: CoinBits.list L b.2

theorem roundScript_final : ∀ (L : List ℕ) (st : RoundState) (b : CoinBits L),
    (roundScript dg w prover dec N).final L st b = repEnd prover L st b
  | [], _, _ => rfl
  | n :: L, st, b => roundScript_final L (roundNext prover st n b.1) b.2

theorem repEnd_j : ∀ (L : List ℕ) (st : RoundState) (b : CoinBits L), (repEnd prover L st b).j = st.j + L.length
  | [], _, _ => rfl
  | n :: L, st, b => by
    rw [repEnd, repEnd_j L]
    simp [roundNext]
    omega

theorem repEnd_p : ∀ (L : List ℕ) (st : RoundState) (b : CoinBits L), (repEnd prover L st b).p = st.p + 2 * L.length
  | [], _, _ => rfl
  | n :: L, st, b => by
    rw [repEnd, repEnd_p L]
    simp [roundNext]
    omega

theorem repEnd_seen : ∀ (L : List ℕ) (st : RoundState) (b : CoinBits L),
    (repEnd prover L st b).seen = st.seen ++ CoinBits.list L b
  | [], _, _ => by simp [repEnd, CoinBits.list]
  | n :: L, st, b => by
    rw [repEnd, repEnd_seen L]
    simp [roundNext, CoinBits.list]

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

/-- **Each tape coin is read the standard way through the wire**: a coin of one element as that element, any other
as its vector. -/
theorem roundScript_std (st : RoundState) (n : ℕ) (bits : Fin (128 * n) → Bool) :
    ∃ (C : Type) (e : (Fin (128 * n) → Bool) ≃ C), Coding.Std w.coins n C e ∧
      ∃ y : C, ((roundScript dg w prover dec N).after st n bits).2.2 = ⟨C, y⟩ := by
  by_cases h1 : n = 1
  · subst h1
    exact ⟨𝔽, Coding.one w.coins, Coding.std_one w.coins, _, coinMsg_one dg _ _⟩
  · exact ⟨Fin n → 𝔽, Coding.at w.coins n, Coding.std_at w.coins n, _, coinMsg_vec dg _ n _ true (by simp [h1])⟩

/-- **The script's tape is the deployed tape of the rounds the prover plays**, for a repetition with as many
rounds left as `L` has coins. -/
theorem roundScript_tape : ∀ (L : List ℕ) (st : RoundState) (b : CoinBits L), st.j + L.length = N →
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
def splitCoins (r : Fin 2) : (A : List ℕ) → (M : List (Fin 2 × ℕ)) → RoundCoins (A.map (r, ·) ++ M) ≃ CoinBits A ×
    RoundCoins M
  | [], _ => (Equiv.punitProd _).symm
  | _ :: A, M => (Equiv.prodCongr (Equiv.refl _) (splitCoins r A M)).trans (Equiv.prodAssoc _ _ _).symm

/-- The coins of the rounds of repetition `r` over `B`, as `B`'s coins. -/
def tailCoins (r : Fin 2) : (B : List ℕ) → RoundCoins (B.map (r, ·)) ≃ CoinBits B
  | [] => Equiv.refl Unit
  | _ :: B => Equiv.prodCongr (Equiv.refl _) (tailCoins r B)

theorem CoinBits.list_injective : ∀ (L : List ℕ) (ω ω' : CoinBits L), CoinBits.list L ω = CoinBits.list L ω' → ω = ω'
  | [], _, _, _ => rfl
  | _ :: L, ω, ω', h => by
    simp only [CoinBits.list, List.cons.injEq] at h
    exact Prod.ext (List.ofFn_injective h.1) (CoinBits.list_injective L _ _ h.2)

theorem list_splitCoins (r : Fin 2) : ∀ (A : List ℕ) (M : List (Fin 2 × ℕ)) (ω : RoundCoins (A.map (r, ·) ++ M)),
    CoinBits.list ((A.map (r, ·) ++ M).map (·.2)) ω =
      CoinBits.list A (splitCoins r A M ω).1 ++ CoinBits.list (M.map (·.2)) (splitCoins r A M ω).2
  | [], _, _ => rfl
  | n :: A, M, ω => by
    show List.ofFn ω.1 :: CoinBits.list ((A.map (r, ·) ++ M).map (·.2)) ω.2 = _
    rw [list_splitCoins r A M ω.2]
    rfl

theorem list_tailCoins (r : Fin 2) : ∀ (B : List ℕ) (ω : RoundCoins (B.map (r, ·))),
    CoinBits.list ((B.map (r, ·)).map (·.2)) ω = CoinBits.list B (tailCoins r B ω)
  | [], _ => rfl
  | n :: B, ω => by
    show List.ofFn ω.1 :: CoinBits.list ((B.map (r, ·)).map (·.2)) ω.2 = _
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

/-! ## A table game of two repetitions, played on the run -/

section Reps

open Rounds (History)

variable {s : Setting}

/-- **A table game of two repetitions on the run's rounds**: the prover's cap (`Cp`, read from the root by `capOf`), the
link points, the two repetitions concurrently (`rep`), each drawing the plan's coins the standard way through the wire
(`shape`), then the openings (`Op`, read from the proof files by `opens`; `none` opens nothing) and the output (`out`).
The plain table and the masked table are two of them. -/
structure Reps (s : Setting) (w : Wire s.spec.mPts) where
  P : Type
  Cp : Type
  Op : Type
  Out : Type
  rep : (Fin 2 → Fin s.spec.mPts → 𝔽) → Fin 2 → Game P
  shape : ∀ pts r, Shape (Coding.Std w.coins) s.schedule.plan (rep pts r)
  inh : ∀ pts r, AllInh (rep pts r)
  ne_ret : ∀ pts b, rep pts 1 ≠ .ret b
  out : Cp → P × P → Op → Out
  capOf : ByteArray → Cp
  opens : Array ByteArray → Op
  none : Op

instance Reps.instNonemptyOp {w : Wire s.spec.mPts} (G : Reps s w) : Nonempty G.Op := ⟨G.none⟩

/-- Core's run ended and holds a message at every position. -/
def AllArrived (s : Setting) (T : Except String History) : Prop :=
  ∃ h, T = .ok h ∧ ∀ i, i < s.schedule.turns.length → ∃ x, h[i]?.join = some x

/-- The live coins as messages: the link coin, then each round's. -/
def liveList (ω : Live s) : List Message := List.ofFn ω.1 :: CoinBits.list ((rounds s).map (·.2)) ω.2

theorem liveList_injective {ω ω' : Live s} (h : liveList ω = liveList ω') : ω = ω' := by
  simp only [liveList, List.cons.injEq] at h
  exact Prod.ext (List.ofFn_injective h.1) (CoinBits.list_injective _ _ _ h.2)

variable (o : Verity.Flock.Argument.Ops) (dg : ByteArray → ByteArray) (w : Wire s.spec.mPts)
  (dec : ℕ → ByteArray → List Msg) (prover : Rounds.Reply Ask) (first : Message)

/-- The repetitions' script: `roundScript` with the plan's number of rounds. -/
abbrev planScript : Script RoundState := roundScript dg w prover dec s.schedule.plan.length

/-- The state before repetition 0, the link points drawn. -/
def firstState (pts : Fin 2 → Fin s.spec.mPts → 𝔽) : RoundState :=
  ⟨5, linked prover first (List.ofFn (w.point.symm pts)), 0, [List.ofFn (w.point.symm pts)]⟩

/-- The state before the next repetition: the same position and messages, its rounds counted from zero. -/
def RoundState.restart (st : RoundState) : RoundState := ⟨st.p, st.earlier, 0, st.seen⟩

/-- The rounds' live coins as the two repetitions' coins. -/
def planCoins (s : Setting) : RoundCoins (rounds s) ≃ CoinBits s.schedule.plan × (CoinBits s.schedule.plan × Unit) :=
  (splitCoins 0 s.schedule.plan (s.schedule.plan.map ((1 : Fin 2), ·))).trans
    (Equiv.prodCongr (Equiv.refl _) ((tailCoins 1 s.schedule.plan).trans (Equiv.prodPUnit _).symm))

namespace Reps

variable {w} (G : Reps s w)

/-- The end of the table game: the openings, then the output. -/
def tEnd (cap : G.Cp) (pend : G.P × G.P) : Game G.Out := .send G.Op fun os => .ret (G.out cap pend os)

/-- **The table game**: the cap, the link points, the two repetitions concurrently, the openings. -/
def game : Game G.Out :=
  .send G.Cp fun cap => .coin (Fin 2 → Fin s.spec.mPts → 𝔽) fun pts =>
    (Game.interleave (G.rep pts 0) (G.rep pts 1)).bind (G.tEnd cap)

open Classical in
/-- **The openings the strategy sends**: the ones the prover's proof files hold, if every message and coin fitted
and the run of `o`'s protocol whose coins it has seen is complete; else `none`. -/
noncomputable def lastOpens (st : RoundState) (ok : Bool) : G.Op :=
  if ok = true ∧ ∃ ω' : Live s, liveList ω' = st.seen ∧ AllArrived s (runAtWith o s first prover ω') then
    G.opens (lastProofs prover s st.p st.earlier)
  else G.none

/-- The play after both repetitions: the openings. -/
noncomputable def endPlay (cap : G.Cp) (pend₀ pend₁ : G.P) (st : RoundState) (ok : Bool) :
    Play (G.tEnd cap (pend₀, pend₁)) Unit :=
  Play.send (k := fun os => .ret (G.out cap (pend₀, pend₁) os)) (G.lastOpens o prover first st ok) (Play.ret _ Unit)

/-- The play of repetition 1 after repetition 0 ended with `pend₀`, then the openings. -/
noncomputable def rep1Play (cap : G.Cp) (pts : Fin 2 → Fin s.spec.mPts → 𝔽) (pend₀ : G.P) (st : RoundState)
    (ok₀ : Bool) :
    Play (((G.rep pts 1).map fun b => (pend₀, b)).bind (G.tEnd cap)) (CoinBits s.schedule.plan × Unit) :=
  (follow (planScript dg w dec prover) (f := fun b => G.tEnd cap (pend₀, b)) (G.rep pts 1) (G.shape pts 1)
    (G.inh pts 1) st.restart (roundSeg prover dec s.schedule.plan.length st.restart) ok₀
    fun pend₁ st' ok₁ => G.endPlay o prover first cap pend₀ pend₁ st' ok₁).cast
      (map_bind (fun b => (pend₀, b)) (G.tEnd cap) (G.rep pts 1)).symm

/-- The play of the two repetitions, the first to its end and then the second, then the openings. -/
noncomputable def repsPlay (cap : G.Cp) (pts : Fin 2 → Fin s.spec.mPts → 𝔽) :
    Play ((Game.interleave (G.rep pts 0) (G.rep pts 1)).bind (G.tEnd cap))
      (CoinBits s.schedule.plan × (CoinBits s.schedule.plan × Unit)) :=
  Play.seqL (G.tEnd cap) (G.rep pts 0) (G.rep pts 1) (G.ne_ret pts)
    (follow (planScript dg w dec prover) (G.rep pts 0) (G.shape pts 0) (G.inh pts 0) (firstState w prover first pts)
      (roundSeg prover dec s.schedule.plan.length (firstState w prover first pts)) true
      fun pend₀ st ok₀ => G.rep1Play o dg dec prover first cap pts pend₀ st ok₀)

/-- **The table game's play the code's prover gives**, on the live coins: the cap its root reads as, the link
points, then each repetition following the prover round by round, and the openings (`lastOpens`). -/
noncomputable def play : Play G.game (Live s) :=
  Play.send (k := fun cap => .coin (Fin 2 → Fin s.spec.mPts → 𝔽) fun pts =>
      (Game.interleave (G.rep pts 0) (G.rep pts 1)).bind (G.tEnd cap))
    (G.capOf (bytesOf (replyTo prover 2 (opening prover first))))
    (Play.coin (k := fun pts => (Game.interleave (G.rep pts 0) (G.rep pts 1)).bind (G.tEnd _))
      (Equiv.prodCongr w.point (planCoins s))
      fun pts => G.repsPlay o dg dec prover first _ pts)

/-- Where the play leaves repetition 0 at the link points `pts` and its coins. -/
noncomputable def walk0 (pts : Fin 2 → Fin s.spec.mPts → 𝔽) (c : CoinBits s.schedule.plan) : G.P × RoundState × Bool :=
  walk (planScript dg w dec prover) (G.rep pts 0) (G.shape pts 0) (G.inh pts 0) (firstState w prover first pts)
    (roundSeg prover dec s.schedule.plan.length (firstState w prover first pts)) true c

/-- Where the play leaves repetition 1, started after repetition 0 left the script at `st`. -/
noncomputable def walk1 (pts : Fin 2 → Fin s.spec.mPts → 𝔽) (st : RoundState) (ok₀ : Bool)
    (c : CoinBits s.schedule.plan) : G.P × RoundState × Bool :=
  walk (planScript dg w dec prover) (G.rep pts 1) (G.shape pts 1) (G.inh pts 1) st.restart
    (roundSeg prover dec s.schedule.plan.length st.restart) ok₀ c

/-- **The play's output at the live coins**: the cap, where the play leaves each repetition, and the openings. -/
theorem play_out (ω : Live s) :
    (G.play o dg dec prover first).out ω =
      G.out (G.capOf (bytesOf (replyTo prover 2 (opening prover first))))
        ((G.walk0 dg dec prover first (w.point ω.1) (planCoins s ω.2).1).1,
          (G.walk1 dg dec prover (w.point ω.1) (G.walk0 dg dec prover first (w.point ω.1) (planCoins s ω.2).1).2.1
            (G.walk0 dg dec prover first (w.point ω.1) (planCoins s ω.2).1).2.2 (planCoins s ω.2).2.1).1)
        (G.lastOpens o prover first
          (G.walk1 dg dec prover (w.point ω.1) (G.walk0 dg dec prover first (w.point ω.1) (planCoins s ω.2).1).2.1
            (G.walk0 dg dec prover first (w.point ω.1) (planCoins s ω.2).1).2.2 (planCoins s ω.2).2.1).2.1
          (G.walk1 dg dec prover (w.point ω.1) (G.walk0 dg dec prover first (w.point ω.1) (planCoins s ω.2).1).2.1
            (G.walk0 dg dec prover first (w.point ω.1) (planCoins s ω.2).1).2.2 (planCoins s ω.2).2.1).2.2) := by
  show (G.repsPlay o dg dec prover first _ (w.point ω.1)).out ((planCoins s ω.2).1, (planCoins s ω.2).2) = _
  unfold repsPlay
  rw [Play.out_seqL]
  refine (out_follow _ _ _ _ _ _ _ _ _ _).trans ?_
  unfold rep1Play
  rw [Play.out_cast]
  refine (out_follow _ _ _ _ _ _ _ _ (planCoins s ω.2).2.1 (planCoins s ω.2).2.2).trans ?_
  rfl

end Reps

/-! ## The play against the live outcome -/

theorem repRds_congr (st st' : RoundState) (hp : st.p = st'.p) (he : st.earlier = st'.earlier) :
    ∀ (L : List ℕ) (b : CoinBits L), repRds dg w prover L st b = repRds dg w prover L st' b ∧
      (repEnd prover L st b).p = (repEnd prover L st' b).p ∧
      (repEnd prover L st b).earlier = (repEnd prover L st' b).earlier
  | [], _ => ⟨rfl, hp, he⟩
  | n :: L, b => by
    obtain ⟨h1, h2, h3⟩ := repRds_congr (roundNext prover st n b.1) (roundNext prover st' n b.1)
      (by simp [roundNext, hp]) (by simp [roundNext, hp, he]) L b.2
    exact ⟨by simp only [repRds, hp, he, h1], h2, h3⟩

/-- **The live play's outcome at the live coins**: the root, the link points, each repetition's rounds at its
coins, and the proof files after them. -/
theorem liveOut_eq (ω : Live s) :
    Draws.out _ _ (draws dg prover s w first) ω =
      ⟨bytesOf (replyTo prover 2 (opening prover first)), w.point ω.1,
        repRds dg w prover s.schedule.plan (firstState w prover first (w.point ω.1)) (planCoins s ω.2).1,
        repRds dg w prover s.schedule.plan
          (repEnd prover s.schedule.plan (firstState w prover first (w.point ω.1)) (planCoins s ω.2).1)
          (planCoins s ω.2).2.1,
        lastProofs prover s
          (repEnd prover s.schedule.plan
            (repEnd prover s.schedule.plan (firstState w prover first (w.point ω.1)) (planCoins s ω.2).1)
            (planCoins s ω.2).2.1).p
          (repEnd prover s.schedule.plan
            (repEnd prover s.schedule.plan (firstState w prover first (w.point ω.1)) (planCoins s ω.2).1)
            (planCoins s ω.2).2.1).earlier⟩ := by
  have ho : Draws.out _ _ (draws dg prover s w first) ω = _ :=
    roundsDraws_out dg w prover (lastProofs prover s) (bytesOf (replyTo prover 2 (opening prover first))) (w.point ω.1)
      (rounds s) 5 (linked prover first (List.ofFn (w.point.symm (w.point ω.1)))) ([], []) ω.2
  have h1 := roundsOut_rep dg w prover (lastProofs prover s) 0 s.schedule.plan
    (s.schedule.plan.map ((1 : Fin 2), ·)) (firstState w prover first (w.point ω.1)) ([], []) ω.2
  have h2 := roundsOut_tail dg w prover (lastProofs prover s) 1 s.schedule.plan
    (repEnd prover s.schedule.plan (firstState w prover first (w.point ω.1)) (planCoins s ω.2).1)
    (addRounds ([], []) 0 (repRds dg w prover s.schedule.plan (firstState w prover first (w.point ω.1))
      (planCoins s ω.2).1))
    (splitCoins 0 s.schedule.plan (s.schedule.plan.map ((1 : Fin 2), ·)) ω.2).2
  have e : roundsOut dg w prover (lastProofs prover s) (rounds s) 5
      (linked prover first (List.ofFn (w.point.symm (w.point ω.1)))) ([], []) ω.2 = _ := h1.trans h2
  rw [ho, e]
  simp only [addRounds, Fin.isValue, ↓reduceIte, List.nil_append, one_ne_zero]
  rfl

theorem planScript_tape (st : RoundState) (hj : st.j = 0) (c : CoinBits s.schedule.plan) :
    (planScript dg w dec prover).tape s.schedule.plan st (roundSeg prover dec s.schedule.plan.length st) c =
      tapeFrom dec (fun _ => true) 0 (repRds dg w prover s.schedule.plan st c) := by
  rw [roundScript_tape dg w prover dec s.schedule.plan.length s.schedule.plan st c (by omega), hj]

/-- The coins seen after both repetitions are the live coins. -/
theorem seen_eq (ω : Live s) :
    (repEnd prover s.schedule.plan
      (repEnd prover s.schedule.plan (firstState w prover first (w.point ω.1)) (planCoins s ω.2).1).restart
      (planCoins s ω.2).2.1).seen = liveList ω := by
  rw [repEnd_seen]
  show (repEnd prover s.schedule.plan (firstState w prover first (w.point ω.1)) (planCoins s ω.2).1).seen ++ _ = _
  rw [repEnd_seen]
  show [List.ofFn (w.point.symm (w.point ω.1))] ++ _ ++ _ = _
  rw [Equiv.symm_apply_apply]
  have h1 := list_splitCoins 0 s.schedule.plan (s.schedule.plan.map ((1 : Fin 2), ·)) ω.2
  have h2 := list_tailCoins 1 s.schedule.plan
    (splitCoins 0 s.schedule.plan (s.schedule.plan.map ((1 : Fin 2), ·)) ω.2).2
  show _ = List.ofFn ω.1 :: CoinBits.list ((rounds s).map (·.2)) ω.2
  rw [show CoinBits.list ((rounds s).map (·.2)) ω.2 = _ from h1, h2]
  rfl

/-- An accepted run of a profile's protocol is complete. -/
theorem accepted_complete {ω : Live s}
    (hacc : Accepted s (runAtWith o s first prover ω)) : AllArrived s (runAtWith o s first prover ω) := by
  obtain ⟨h, ran, one⟩ := hacc
  have ran' := ran
  unfold runAtWith protocolWith argument at ran'
  have len : (interaction s.schedule.turns).length = s.schedule.turns.length := by
    simp [interaction, interactionFrom]
  rw [← len] at one
  obtain ⟨messages, arrived, -⟩ := (Rounds.verdict_one_of (live_follows s prover first ω) ran').mp one
  refine ⟨h, ran, fun i hi => ?_⟩
  obtain ⟨x, hx, -⟩ := Rounds.mapM_get arrived i (by simpa using hi)
  exact ⟨x, by simpa using hx⟩

namespace Reps

variable {w} (G : Reps s w)

/-- A run of repetition 0 on the prover's rounds is where the play leaves it, fitting throughout. -/
theorem walk0_of_playsT (pts : Fin 2 → Fin s.spec.mPts → 𝔽) (c : CoinBits s.schedule.plan) (a : G.P)
    (h : PlaysT (G.rep pts 0) (tapeFrom dec (fun _ => true) 0
      (repRds dg w prover s.schedule.plan (firstState w prover first pts) c)) a) :
    G.walk0 dg dec prover first pts c = (a, repEnd prover s.schedule.plan (firstState w prover first pts) c, true) := by
  rw [← planScript_tape dg w dec prover _ rfl] at h
  rw [← roundScript_final dg w prover dec s.schedule.plan.length]
  exact playsT_walk _ (roundScript_coin dg w prover dec _) (roundScript_std dg w prover dec _) _ _ _ _ _ _ _ _ h

theorem walk1_of_playsT (pts : Fin 2 → Fin s.spec.mPts → 𝔽) (st : RoundState) (ok : Bool)
    (c : CoinBits s.schedule.plan) (a : G.P)
    (h : PlaysT (G.rep pts 1) (tapeFrom dec (fun _ => true) 0 (repRds dg w prover s.schedule.plan st c)) a) :
    G.walk1 dg dec prover pts st ok c = (a, repEnd prover s.schedule.plan st.restart c, ok) := by
  rw [(repRds_congr dg w prover st st.restart rfl rfl s.schedule.plan c).1,
    ← planScript_tape dg w dec prover _ rfl] at h
  rw [← roundScript_final dg w prover dec s.schedule.plan.length]
  exact playsT_walk _ (roundScript_coin dg w prover dec _) (roundScript_std dg w prover dec _) _ _ _ _ _ _ _ _ h

/-- A play that fitted through repetition 0 ran it on the prover's rounds. -/
theorem playsT_of_walk0 (pts : Fin 2 → Fin s.spec.mPts → 𝔽) (c : CoinBits s.schedule.plan)
    (h : (G.walk0 dg dec prover first pts c).2.2 = true) :
    PlaysT (G.rep pts 0) (tapeFrom dec (fun _ => true) 0
      (repRds dg w prover s.schedule.plan (firstState w prover first pts) c))
      (G.walk0 dg dec prover first pts c).1 := by
  rw [← planScript_tape dg w dec prover _ rfl]
  exact (walk_playsT _ _ _ _ _ _ _ _ h).2

theorem playsT_of_walk1 (pts : Fin 2 → Fin s.spec.mPts → 𝔽) (st : RoundState) (ok : Bool)
    (c : CoinBits s.schedule.plan) (h : (G.walk1 dg dec prover pts st ok c).2.2 = true) :
    ok = true ∧ PlaysT (G.rep pts 1) (tapeFrom dec (fun _ => true) 0 (repRds dg w prover s.schedule.plan st c))
      (G.walk1 dg dec prover pts st ok c).1 := by
  rw [(repRds_congr dg w prover st st.restart rfl rfl s.schedule.plan c).1,
    ← planScript_tape dg w dec prover _ rfl]
  exact walk_playsT _ _ _ _ _ _ _ _ h

/-- **Where both repetitions run on the prover's rounds, the play's output** is theirs, with the openings
`lastOpens` sends after a play that fitted. -/
theorem play_out_of_playsT (ω : Live s) (p0 p1 : G.P)
    (h0 : PlaysT (G.rep (w.point ω.1) 0) (tapeFrom dec (fun _ => true) 0 (repRds dg w prover s.schedule.plan
        (firstState w prover first (w.point ω.1)) (planCoins s ω.2).1)) p0)
    (h1 : PlaysT (G.rep (w.point ω.1) 1) (tapeFrom dec (fun _ => true) 0 (repRds dg w prover s.schedule.plan (repEnd
        prover s.schedule.plan (firstState w prover first (w.point ω.1)) (planCoins s ω.2).1) (planCoins s ω.2).2.1))
        p1) :
    (G.play o dg dec prover first).out ω =
      G.out (G.capOf (bytesOf (replyTo prover 2 (opening prover first)))) (p0, p1)
        (G.lastOpens o prover first (repEnd prover s.schedule.plan (repEnd prover s.schedule.plan (firstState w prover
            first (w.point ω.1)) (planCoins s ω.2).1).restart (planCoins s ω.2).2.1) true) := by
  rw [play_out, G.walk0_of_playsT dg dec prover first _ _ _ h0]
  dsimp only
  rw [G.walk1_of_playsT dg dec prover _ _ true _ _ h1]

/-- After a complete run the strategy sends the openings the proof files hold. -/
theorem lastOpens_complete (ω : Live s) (hc : AllArrived s (runAtWith o s first prover ω)) :
    G.lastOpens o prover first (repEnd prover s.schedule.plan (repEnd prover s.schedule.plan (firstState w prover
        first (w.point ω.1)) (planCoins s ω.2).1).restart (planCoins s ω.2).2.1) true =
      G.opens (lastProofs prover s (repEnd prover s.schedule.plan (repEnd prover s.schedule.plan (firstState w
          prover first (w.point ω.1)) (planCoins s ω.2).1) (planCoins s ω.2).2.1).p (repEnd prover s.schedule.plan
          (repEnd prover s.schedule.plan (firstState w prover first (w.point ω.1)) (planCoins s ω.2).1) (planCoins s
          ω.2).2.1).earlier) := by
  obtain ⟨-, hp, he⟩ := repRds_congr (fun b => b) w prover (repEnd prover s.schedule.plan (firstState w prover first
      (w.point ω.1)) (planCoins s ω.2).1) (repEnd prover s.schedule.plan (firstState w prover first (w.point ω.1))
      (planCoins s ω.2).1).restart rfl rfl s.schedule.plan (planCoins s ω.2).2.1
  unfold lastOpens
  rw [ite_eq_left ⟨rfl, ω, (seen_eq w prover first ω).symm, hc⟩, ← hp, ← he]

/-- Unless the run is complete, the strategy sends `none`. -/
theorem lastOpens_incomplete (ω : Live s) (hn : ¬ AllArrived s (runAtWith o s first prover ω)) :
    G.lastOpens o prover first (G.walk1 dg dec prover (w.point ω.1) (G.walk0 dg dec prover first (w.point ω.1)
        (planCoins s ω.2).1).2.1 (G.walk0 dg dec prover first (w.point ω.1) (planCoins s ω.2).1).2.2
        (planCoins s ω.2).2.1).2.1 (G.walk1 dg dec prover (w.point ω.1) (G.walk0 dg dec prover first (w.point ω.1)
        (planCoins s ω.2).1).2.1 (G.walk0 dg dec prover first (w.point ω.1) (planCoins s ω.2).1).2.2
        (planCoins s ω.2).2.1).2.2 = G.none := by
  unfold lastOpens
  rw [ite_eq_right]
  rintro ⟨hY, ω', hl, hc'⟩
  obtain ⟨hok0, hp1⟩ := G.playsT_of_walk1 dg dec prover _ _ _ _ hY
  have hp0 := G.playsT_of_walk0 dg dec prover first _ _ hok0
  have hX := G.walk0_of_playsT dg dec prover first _ _ _ hp0
  have hst : (G.walk0 dg dec prover first (w.point ω.1) (planCoins s ω.2).1).2.1 = repEnd prover
      s.schedule.plan (firstState w prover first (w.point ω.1)) (planCoins s ω.2).1 := congrArg (fun r => r.2.1) hX
  rw [hst] at hp1 hl
  rw [G.walk1_of_playsT dg dec prover _ _ _ _ _ hp1] at hl
  rw [show ∀ (a : G.P) (st : RoundState) (ok : Bool), (a, st, ok).2.1 = st from fun _ _ _ => rfl,
    seen_eq w prover first ω] at hl
  obtain rfl := liveList_injective hl
  exact hn hc'

variable {β : Type} (rd : G.Cp → G.Out → β) (nothing : β)

open Classical in
/-- **What the extractor reads of a run**: `nothing` unless the run ended with a message at every position and both
repetitions run on its rounds; then `rd` of the output at the cap its root reads as and the openings its proof files
hold. It is one function of the run, whoever the prover. -/
noncomputable def view (T : Except String History) : β :=
  match T with
  | .error _ => nothing
  | .ok h =>
    if ∀ i, i < s.schedule.turns.length → ∃ x, h[i]?.join = some x then
      match runOn (G.rep (sessionOut dg s w fun i => h[i]?.join).pts 0) (tapeFrom dec (fun _ => true) 0 (sessionOut
          dg s w fun i => h[i]?.join).rep0),
        runOn (G.rep (sessionOut dg s w fun i => h[i]?.join).pts 1) (tapeFrom dec (fun _ => true) 0 (sessionOut dg s
            w fun i => h[i]?.join).rep1) with
      | some p0, some p1 =>
        rd (G.capOf (sessionOut dg s w fun i => h[i]?.join).rootB)
          (G.out (G.capOf (sessionOut dg s w fun i => h[i]?.join).rootB) (p0, p1) (G.opens
              (sessionOut dg s w fun i => h[i]?.join).proofs))
      | _, _ => nothing
    else nothing

variable (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts)
  (hnone : ∀ cap cap' pend, rd cap' (G.out cap pend G.none) = nothing)

include hp hw hnone in
open Classical in
/-- **What the extractor reads of the play is what it reads of the run**, at every prover and all coins. -/
theorem play_read (ω : Live s) :
    rd (G.capOf (bytesOf (replyTo prover 2 (opening prover first)))) ((G.play o dg dec prover first).out ω) =
      G.view dg dec rd nothing (runAtWith o s first prover ω) := by
  by_cases hc : AllArrived s (runAtWith o s first prover ω)
  · obtain ⟨h, hrun, hall⟩ := hc
    have hs : (sessionOut dg s w fun i => h[i]?.join) = _ :=
      (ran_out dg w hp hw (show Rounds.Protocol.interact (argument s.schedule.turns
          fun ms => (decisionWith o s ms).isOk) (live s prover first ω) = .ok h from hrun) hall).symm.trans
        (liveOut_eq dg w prover first ω)
    rw [hrun]
    show _ = if _ then _ else _
    rw [ite_eq_left hall, hs]
    dsimp only
    by_cases hY : (G.walk1 dg dec prover (w.point ω.1) (G.walk0 dg dec prover first (w.point ω.1)
        (planCoins s ω.2).1).2.1 (G.walk0 dg dec prover first (w.point ω.1) (planCoins s ω.2).1).2.2
        (planCoins s ω.2).2.1).2.2 = true
    · obtain ⟨hok0, hp1⟩ := G.playsT_of_walk1 dg dec prover _ _ _ _ hY
      have hp0 := G.playsT_of_walk0 dg dec prover first _ _ hok0
      have hX := G.walk0_of_playsT dg dec prover first _ _ _ hp0
      have hst : (G.walk0 dg dec prover first (w.point ω.1) (planCoins s ω.2).1).2.1 = repEnd prover
          s.schedule.plan (firstState w prover first (w.point ω.1)) (planCoins s ω.2).1 := congrArg (fun r => r.2.1)
          hX
      rw [hst] at hp1
      rw [runOn_eq hp0, runOn_eq hp1, G.play_out_of_playsT o dg dec prover first ω _ _ hp0 hp1,
        G.lastOpens_complete o prover first ω ⟨h, hrun, hall⟩]
    · rw [play_out]
      unfold lastOpens
      rw [ite_eq_right fun h' => hY h'.1, hnone]
      cases hr0 : runOn (G.rep (w.point ω.1) 0) (tapeFrom dec (fun _ => true) 0 (repRds dg w prover s.schedule.plan
          (firstState w prover first (w.point ω.1)) (planCoins s ω.2).1)) with
      | none => rfl
      | some p0 =>
        cases hr1 : runOn (G.rep (w.point ω.1) 1) (tapeFrom dec (fun _ => true) 0 (repRds dg w prover
            s.schedule.plan (repEnd prover s.schedule.plan (firstState w prover first (w.point ω.1)) (planCoins s
            ω.2).1) (planCoins s ω.2).2.1)) with
        | none => rfl
        | some p1 =>
          exfalso
          apply hY
          rw [G.walk0_of_playsT dg dec prover first _ _ _ (runOn_some hr0)]
          dsimp only
          rw [G.walk1_of_playsT dg dec prover _ _ true _ _ (runOn_some hr1)]
  · rw [play_out, G.lastOpens_incomplete o dg dec prover first ω hc, hnone]
    cases hT : runAtWith o s first prover ω with
    | error e => rfl
    | ok h =>
      show _ = if _ then _ else _
      rw [ite_eq_right fun hall => hc ⟨h, hT, hall⟩]

variable {V : LiveOut s.spec.mPts → Prop} {acc : G.Out → Prop}
  (hV : ∀ (P : Rounds.Reply Ask) (ω : Live s), Accepted s (runAtWith o s first P ω) →
    V (Draws.out _ _ (draws dg P s w first) ω))
  (hdec : Decodes G.out V acc G.opens dec (fun _ => true) (fun _ _ => []) G.capOf G.rep)

include hV hdec in
/-- **An accepted run is an accepted play**, where the decoder is right on the outcomes `V` holds of and an accepted
run's outcome is one. -/
theorem play_accepted (ω : Live s) (hacc : Accepted s (runAtWith o s first prover ω)) :
    acc ((G.play o dg dec prover first).out ω) := by
  obtain ⟨pend, hp0, hp1, hok⟩ := hdec _ (hV prover ω hacc)
  rw [liveOut_eq dg w prover first ω] at hp0 hp1 hok
  have hp0' : PlaysT (G.rep (w.point ω.1) 0) (tapeFrom dec (fun _ => true) 0 (repRds dg w prover s.schedule.plan
      (firstState w prover first (w.point ω.1)) (planCoins s ω.2).1)) pend.1 := by
    simpa [repTape, pick] using hp0
  have hp1' : PlaysT (G.rep (w.point ω.1) 1) (tapeFrom dec (fun _ => true) 0 (repRds dg w prover s.schedule.plan
      (repEnd prover s.schedule.plan (firstState w prover first (w.point ω.1)) (planCoins s ω.2).1) (planCoins s
      ω.2).2.1)) pend.2 := by
    simpa [repTape, pick] using hp1
  rw [G.play_out_of_playsT o dg dec prover first ω _ _ hp0' hp1',
    G.lastOpens_complete o prover first ω (accepted_complete o prover first hacc)]
  exact hok

include hV hdec in
/-- **An accepted run's play fits throughout, so it takes no skip** (`Shape.skip`): both repetitions run on the
prover's rounds, and the walk through them ends with every message and coin fitted. A walk that takes a skip ends
unfitted (`walk_skip`, `walk_false`), so the accepted runs are plays of the repetitions along their unskipped paths. -/
theorem accepted_fits (ω : Live s) (hacc : Accepted s (runAtWith o s first prover ω)) :
    (G.walk1 dg dec prover (w.point ω.1) (G.walk0 dg dec prover first (w.point ω.1) (planCoins s ω.2).1).2.1
      (G.walk0 dg dec prover first (w.point ω.1) (planCoins s ω.2).1).2.2 (planCoins s ω.2).2.1).2.2 = true := by
  obtain ⟨pend, hp0, hp1, -⟩ := hdec _ (hV prover ω hacc)
  rw [liveOut_eq dg w prover first ω] at hp0 hp1
  have hp0' : PlaysT (G.rep (w.point ω.1) 0) (tapeFrom dec (fun _ => true) 0 (repRds dg w prover s.schedule.plan
      (firstState w prover first (w.point ω.1)) (planCoins s ω.2).1)) pend.1 := by
    simpa [repTape, pick] using hp0
  have hp1' : PlaysT (G.rep (w.point ω.1) 1) (tapeFrom dec (fun _ => true) 0 (repRds dg w prover s.schedule.plan
      (repEnd prover s.schedule.plan (firstState w prover first (w.point ω.1)) (planCoins s ω.2).1) (planCoins s
      ω.2).2.1)) pend.2 := by
    simpa [repTape, pick] using hp1
  rw [G.walk0_of_playsT dg dec prover first _ _ _ hp0']
  dsimp only
  rw [G.walk1_of_playsT dg dec prover _ _ true _ _ hp1']

include hp hw hnone hV hdec in
/-- **Core's runs of `o`'s protocol are the plays of the table game** (`Simulates`), as far as `rd` of the output at
the strategy's cap reads them: the strategy follows the prover round by round, the live coins are its play's coins, an
accepted run is an accepted play, and what `rd` reads of the play is `view` of the run. -/
noncomputable def simulates :
    Simulates (runAtWith o s first) (Accepted s) G.game acc (fun σ out => rd σ.1 out) where
  strategy P := (G.play o dg dec P first).strategy
  draws P := (G.play o dg dec P first).draws
  view := G.view dg dec rd nothing
  read_eq P ω := G.play_read o dg dec P first rd nothing hp hw hnone ω
  accepted_of P ω hacc := G.play_accepted o dg dec P first hV hdec ω hacc

end Reps

/-- A play of a game is a play of a game with the same first message and equal continuations; it sends the same first
message. -/
def Play.sendCongr {α M Ω : Type} {k k' : M → Game α} (h : ∀ m, k m = k' m) (P : Play (.send M k) Ω) :
    Play (.send M k') Ω :=
  Play.send P.strategy.1 ((⟨P.strategy.2, P.draws⟩ : Play (k P.strategy.1) Ω).cast (h _))

@[simp] theorem Play.out_sendCongr {α M Ω : Type} {k k' : M → Game α} (h : ∀ m, k m = k' m) (P : Play (.send M k) Ω)
    (ω : Ω) : (Play.sendCongr h P).out ω = P.out ω :=
  Play.out_cast (h _) _ ω

/-- **A simulation into a game is one into a game equal to it after its first message**, reading the same of the
output at the first message. -/
noncomputable def Simulates.sendCongr {α Ω T β M : Type} {Prover : Type u} {run : Prover → Ω → T}
    {accepts : T → Prop} {k k' : M → Game α} (h : ∀ m, k m = k' m) {accepted : α → Prop} {rd : M → α → β}
    (sim : Simulates run accepts (.send M k) accepted fun σ a => rd σ.1 a) :
    Simulates run accepts (.send M k') accepted fun σ a => rd σ.1 a where
  strategy P := (Play.sendCongr h ⟨sim.strategy P, sim.draws P⟩).strategy
  draws P := (Play.sendCongr h ⟨sim.strategy P, sim.draws P⟩).draws
  view := sim.view
  read_eq P ω := (congrArg (rd (sim.strategy P).1) (Play.out_sendCongr h ⟨sim.strategy P, sim.draws P⟩ ω)).trans
    (sim.read_eq P ω)
  accepted_of P ω hacc := by
    have e := Play.out_sendCongr h ⟨sim.strategy P, sim.draws P⟩ ω
    unfold Play.out at e
    rw [e]
    exact sim.accepted_of P ω hacc

end Reps

/-! ## The plain table -/

section Table

open FlockSoundness.Model
open _root_.Flock (PT_LOCAL)
open FlockSoundness.Discharge.Exec (capOfRoot op₀L opOfL opens₀L slotOpensL VerifiedL)

variable {s : Setting} {t : _root_.Flock.Stmt} {sch : _root_.Flock.Schedule} {m k0 : ℕ} {l₀ l₁ : Accounting.Level}
  {rest : List Accounting.Level} {ext : ℕ}

/-- The openings' message: the opened rows with their paths, and the rows' salts. -/
abbrev Ops : Type := Opens 𝔽 Dig × Salts (List UInt8)

/-- Openings that open nothing: every row is empty. -/
def noOpens : Ops := (fun _ _ _ => ([], []), fun _ _ _ => [])

theorem rep_ne_ret (sc : Scope s t sch m k0 l₀ l₁ rest ext) (pts : Fin 2 → Fin s.spec.mPts → 𝔽) (r : Fin 2)
    (b : PendL 𝔽 Dig) : sc.rep pts r ≠ .ret b := by
  intro h
  unfold Scope.rep repC zerocheck at h
  cases h

variable (dg : ByteArray → ByteArray) (w : Wire s.spec.mPts) (sc : Scope s t sch m k0 l₀ l₁ rest ext)
  (dec : ℕ → ByteArray → List Msg) (prover : Rounds.Reply Ask) (first : Message)
  (hplan : repCoins sc.table.S.m sc.table.S.kLog sc.table.sch (2 * sc.table.S.regions.length + 2) = s.schedule.plan)

/-- **Each repetition draws a prefix of the plan's coins**, each read the standard way through the wire. -/
noncomputable def Scope.repShape (pts : Fin 2 → Fin s.spec.mPts → 𝔽) (r : Fin 2) :
    Shape (Coding.Std w.coins) s.schedule.plan (sc.rep pts r) :=
  Shape.cast (by rw [extraClaims_length]; exact hplan)
    (shapeRepC w.coins execArith r.val sc.table.S sc.table.sch sc.table.hm
      (extraClaims sc.table.S PT_LOCAL s.spec.mPts pts))

/-- **The plain repetitions take no skip.** -/
theorem Scope.repShape_noSkip (pts : Fin 2 → Fin s.spec.mPts → 𝔽) (r : Fin 2) :
    Shape.NoSkip _ (sc.repShape w hplan pts r) :=
  Shape.cast_noSkip _ _ (shapeRepC_noSkip _ _ _ _ _ _ _)

/-- **The setting's table as a table game of two repetitions** on the run: the compiled repetitions, the cap the
root concatenates and the openings the proof files hold. -/
noncomputable def Scope.reps : Reps s w where
  P := PendL 𝔽 Dig
  Cp := Cap Dig
  Op := Ops
  Out := OutCL 𝔽 Dig (List UInt8)
  rep := sc.rep
  shape := sc.repShape w hplan
  inh _ _ := allInh_repC execArith _ sc.table.S _ sc.table.hm _
  ne_ret pts := rep_ne_ret sc pts 1
  out := tableOut H512 enc512 leaf512
  capOf := capOfRoot
  opens := sc.opens
  none := noOpens

/-- **The table game's play the code's prover gives**, on the live coins: the cap its root concatenates, the
link points, then each repetition following the prover round by round, and the openings (`Reps.lastOpens`). -/
noncomputable def tablePlay : Play (sc.table.game H512 enc512 leaf512) (Live s) :=
  (sc.reps w hplan).play Verity.Flock.Plain.ops dg dec prover first

open Classical in
/-- Openings that open nothing verify nowhere. -/
theorem op₀L_noOpens (cap cap' : Cap Dig) (pend : PendL 𝔽 Dig × PendL 𝔽 Dig) :
    op₀L H512 enc512 leaf512 sc.table.sch cap' (tableOut H512 enc512 leaf512 cap pend noOpens) = fun _ => none := by
  funext p
  unfold op₀L opOfL
  have hnil : ∀ x ∈ opens₀L sc.table.sch (tableOut H512 enc512 leaf512 cap pend noOpens), x.2.1 = [] := by
    intro x hx
    unfold opens₀L at hx
    rcases List.mem_append.1 hx with hx | hx <;>
    · unfold slotOpensL at hx
      split at hx
      · simp at hx
      · obtain ⟨pj, -, rfl⟩ := List.mem_map.1 hx
        rfl
  rw [List.filter_eq_nil_iff.2 fun x hx => by
    have := hnil x hx
    intro hd
    have h' := (of_decide_eq_true hd).2
    unfold VerifiedL at h'
    have hlen := h'.1
    rw [this] at hlen
    exact absurd hlen (Nat.two_pow_pos _).ne]
  rfl

variable (hread : RecordReads dg s w) (hleaf : Hm96 t)
  (htape : TapesDecode sc dec (fun _ => true) (fun _ _ => []))

/-- **Core's runs are the plays of the setting's table game** (`Simulates`), as far as the extractor reads them:
`Reps.simulates` at the plain table and the plain profile. It needs that the plan's coins are the game's (`hplan`),
`RecordReads`, `hm96` leaves and `TapesDecode`. -/
noncomputable def simulates :
    Simulates (runAt s first) (Accepted s) (sc.table.game H512 enc512 leaf512) (·.accepted = true)
      (sc.table.openings H512 enc512 leaf512) :=
  (sc.reps w hplan).simulates Verity.Flock.Plain.ops dg dec first (op₀L H512 enc512 leaf512 sc.table.sch)
    (fun _ => none) sc.points sc.width (fun cap cap' pend => op₀L_noOpens sc cap cap' pend)
    (fun _ _ hacc => accepts_verified dg w sc hread hacc) (decodes sc hleaf htape)

end Table

end FlockArgument
