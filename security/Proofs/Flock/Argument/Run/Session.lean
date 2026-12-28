import Proofs.Flock.Argument.Run.GameCoins
import Proofs.Flock.Soundness.Refine.LiveSim
import evidence.Reference.Flock.Session
import evidence.Proofs.Reference.Interact

/-!
# Core's run of the Flock rounds is a play of the live table

The executable's run is `Rounds.Protocol.interact` on `protocol s`
(`experimental/evidence/Constructions/Flock/Session.lean`): an arbitrary prover `reply`, and a verifier
that follows, its coins supplied by Core's provider. The deployed refinement compares the challenger's
session as a game, `liveTable` (`Proofs/Flock/Soundness/Refine/Live.lean`), with the table game. This
module reads the first as a play of the second.

* **The coins.** `first` is the verifier's message at position 1 (the coin tree's root and key). It is
  released before the prover commits and no check of `Flock.verify` reads it as a challenge, so it is a
  parameter of the run and not one of its draws. `Live s` holds every later coin: the link points, and
  the coins after each round of both repetitions, as the bits Core's rounds carry.
* **`Wire`**: how those bits are field elements, a bijection per coin.
  Knowledge soundness is not restated over the game's `Coins s.schedule` with `first` among them: the table
  game's cap is sent after `first`, so the strategy the extractor reruns depends on `first`, and `first` is the
  statement of `Security.KnowledgeSound` here.
* **`runAt`**, **`Accepted`**, **`accepts s prover first ω`**: Core's run at those coins, that a run ends with
  the verdict one, and the two together as an event over `ω`.
* **`strategy`** and **`draws`**: the prover as a strategy of `liveTable`, and `Live s` as that play's coins.
  The strategy asks the prover for each reply with every earlier message of the interaction, replies and
  coins, as Core's rounds do: the prover remembers all it has observed here and nothing else. A prover that
  flips its own coins is a mixture of such provers, and a bound that holds for each holds for the mixture.
* **`accepts_out`**: on an accepted run, the play's outcome is the session read off the messages Core's
  history holds (`sessionOut`), and `decision` accepted those messages.
-/

set_option autoImplicit false

namespace FlockArgument

open Verity Verity.Game Verity.Flock.Argument FlockSoundness.Refine
open Rounds (Message History Protocol interact_entry mapM_get)

local notation "𝔽" => FlockLevel3.GF128

/-! ## The coins and the prover -/

/-- **How the coins travel**: the bits of the link-point coin and of a round's `n` coins as field elements. -/
structure Wire (mPts : ℕ) where
  point : (Fin (128 * (2 * mPts)) → Bool) ≃ (Fin 2 → Fin mPts → 𝔽)
  coins : (n : ℕ) → (Fin (128 * n) → Bool) ≃ (Fin n → 𝔽)

/-- The coins after each of the listed rounds (a repetition and a coin count each), as bits. -/
abbrev RoundCoins (L : List (Fin 2 × ℕ)) : Type := CoinBits (L.map (·.2))

/-- The bits after round `j`, as the message Core's provider hands the verifier. -/
def RoundCoins.message : (L : List (Fin 2 × ℕ)) → RoundCoins L → ℕ → Option Message
  | [], _, _ => none
  | _ :: _, ω, 0 => some (List.ofFn ω.1)
  | _ :: L, ω, j + 1 => RoundCoins.message L ω.2 j

/-- The rounds after the link values: repetition 0's, then repetition 1's, each with its coin count. -/
def rounds (s : Setting) : List (Fin 2 × ℕ) := s.schedule.plan.map (0, ·) ++ s.schedule.plan.map (1, ·)

/-- **The live coins of one run** after the verifier's first message: the link points' bits, and the bits after
every round. -/
abbrev Live (s : Setting) : Type := (Fin (128 * (2 * s.spec.mPts)) → Bool) × RoundCoins (rounds s)

/-- The verifier's coins by position: `first` at 1, the link points at 3, round `j`'s at `6 + 2j`. -/
def coinAt (s : Setting) (first : Message) (ω : Live s) (i : ℕ) : Option Message :=
  if i = 1 then some first else if i = 3 then some (List.ofFn ω.1)
  else if 6 ≤ i ∧ i % 2 = 0 then RoundCoins.message (rounds s) ω.2 ((i - 6) / 2) else none

/-- Core's provider for the verifier: its coins at each position, and nothing for the prover. -/
def provide (s : Setting) (first : Message) (ω : Live s) : Rounds.Provider Ask (Except String)
  | _, _, .reply _ => .ok none
  | _, _, .coins i => .ok (coinAt s first ω i)

/-- **The replies of one run**: the verifier follows the protocol on the coins `first` and `ω`, and every other
round is the prover's. -/
def live (s : Setting) (prover : Rounds.Reply Ask) (first : Message) (ω : Live s) : Rounds.Reply Ask :=
  fun i r xs => if r.party = "verifier" then r.respond (provide s first ω) xs else prover i r xs

theorem live_follows (s : Setting) (prover : Rounds.Reply Ask) (first : Message) (ω : Live s) :
    Rounds.Follows "verifier" (live s prover first ω) := fun _ _ hr =>
  ⟨provide s first ω, funext fun _ => ite_eq_left hr⟩

/-- **Core's run of one prover at given coins**, as the extractor reads it: the history, or the error. -/
def runAt (s : Setting) (first : Message) (prover : Rounds.Reply Ask) (ω : Live s) : Except String History :=
  Protocol.interact (protocol s) (live s prover first ω)

/-- **Core's run of a profile's protocol** (`protocolWith o s`) at given coins. The coins and the replies are
the profile's own only through the decision: `live` is the same for every profile. -/
def runAtWith (o : Verity.Flock.Argument.Ops) (s : Setting) (first : Message) (prover : Rounds.Reply Ask) (ω : Live s) :
    Except String History :=
  Protocol.interact (protocolWith o s) (live s prover first ω)

theorem runAt_eq : runAt = runAtWith Verity.Flock.Plain.ops := rfl


/-- Core's run ended with the verdict one. -/
def Accepted (s : Setting) (run : Except String History) : Prop :=
  ∃ h, run = .ok h ∧ h[s.schedule.turns.length]?.join = some [true]

/-- **The code accepts**: `Accepted s (runAt s first prover ω)`, as an event over the live coins. By
`protocol_accepted` this is `Flock.verify … = .ok ()` on the record written from the run's messages. -/
abbrev accepts (s : Setting) (prover : Rounds.Reply Ask) (first : Message) (ω : Live s) : Prop :=
  Accepted s (runAt s first prover ω)

/-- The run of `protocolWith o s` ends with the verdict one, as an event over the live coins. -/
abbrev acceptsWith (o : Verity.Flock.Argument.Ops) (s : Setting) (prover : Rounds.Reply Ask) (first : Message)
    (ω : Live s) : Prop :=
  Accepted s (runAtWith o s first prover ω)

/-- The plain event is `acceptsWith` at the plain protocol. -/
theorem accepts_eq_with (s : Setting) (prover : Rounds.Reply Ask) (first : Message) (ω : Live s) :
    accepts s prover first ω = acceptsWith Verity.Flock.Plain.ops s prover first ω := rfl

/-- The prover's reply at a position to the messages it reads; `none` when it sends nothing or stops. -/
private def say (prover : Rounds.Reply Ask) (i : ℕ) (xs : List Message) : Option Message :=
  match prover i (Turn.reply.round [] 0 i) xs with
  | .ok (some m) => some m
  | _ => none

/-- The prover's reply at position `p` to all the earlier messages, absent when one of them is. -/
def replyTo (prover : Rounds.Reply Ask) (p : ℕ) (earlier : Option (List Message)) : Option Message :=
  earlier.bind (say prover p)

/-- The earlier messages and one more, absent when any is. -/
def andThen (earlier : Option (List Message)) (m : Option Message) : Option (List Message) :=
  earlier.bind fun l => m.map fun x => l ++ [x]

/-- The messages before position `k` among those `get` holds, absent when any is. -/
private def before' (get : ℕ → Option Message) (k : ℕ) : Option (List Message) := (List.range k).mapM get

theorem before'_succ (get : ℕ → Option Message) (k : ℕ) :
    before' get (k + 1) = andThen (before' get k) (get k) := by
  unfold before' andThen
  rw [List.range_succ, List.mapM_append]
  cases (List.range k).mapM get with
  | none => rfl
  | some l => cases hk : get k <;> simp [hk]

/-- A message's bytes, empty when it is absent or not whole bytes. -/
def bytesOf (m : Option Message) : ByteArray := (m.bind toBytes).getD .empty

/-- A message's first `n` bits, padded with zeros. -/
def bitsOf {n : ℕ} (m : Option Message) : Fin n → Bool := fun i => (m.getD []).getD i.val false

theorem bitsOf_ofFn {n : ℕ} (c : Fin n → Bool) : bitsOf (some (List.ofFn c)) = c := by
  funext i
  simp [bitsOf]

/-- The proof files the two frames decode to, none when a frame has the wrong length or does not decode. -/
def proofsOf (s : Setting) (a b : ByteArray) : Array ByteArray :=
  if h : 8 * a.size = 8 * s.schedule.bound ∧ 8 * b.size = 8 * s.schedule.bound then
    match Verity.Flock.Plain.decode s.profile (bitsOfBytes a ∘ Fin.cast h.1.symm, bitsOfBytes b ∘ Fin.cast h.2.symm) with
    | .ok ps => ps
    | .error _ => #[]
  else #[]

/-! ## The prover as a strategy of the live table -/

section Play

variable (dg : ByteArray → ByteArray) {mPts : ℕ} (w : Wire mPts) (prover : Rounds.Reply Ask)
  (last : ℕ → Option (List Message) → Array ByteArray) (rootB : ByteArray) (pts : Fin 2 → Fin mPts → 𝔽)

/-- The earlier messages after a round at position `p`: the prover's reply to them, then the round's bits. -/
def afterRound (p : ℕ) (earlier : Option (List Message)) (bits : Message) : Option (List Message) :=
  andThen (andThen earlier (replyTo prover p earlier)) (some bits)

/-- The prover's rounds from position `p` on, `earlier` the messages before it: at each round its reply's bytes
with the round's coin count, then, after the round's coins, the rest; at the end the proof files `last` reads. -/
def roundsStrategy : (L : List (Fin 2 × ℕ)) → (p : ℕ) → (earlier : Option (List Message)) →
    (acc : List Flock.Round × List Flock.Round) → Strategy ((liveRounds dg L.length acc).bind (KL rootB pts))
  | [], p, earlier, _ => ⟨last p earlier, PUnit.unit⟩
  | r :: L, p, earlier, acc =>
    ⟨some ⟨r.1, bytesOf (replyTo prover p earlier), r.2⟩, fun c =>
      roundsStrategy L (p + 2) (afterRound prover p earlier (List.ofFn ((w.coins r.2).symm c)))
        (addRound acc r.1 (roundOf dg (bytesOf (replyTo prover p earlier)) r.2 c))⟩

/-- The rounds' coins as the coins of the prover's play of them. -/
def roundsDraws : (L : List (Fin 2 × ℕ)) → (p : ℕ) → (earlier : Option (List Message)) →
    (acc : List Flock.Round × List Flock.Round) →
    Draws ((liveRounds dg L.length acc).bind (KL rootB pts))
      (roundsStrategy dg w prover last rootB pts L p earlier acc) (RoundCoins L)
  | [], _, _, _ => PUnit.unit
  | r :: L, p, earlier, acc =>
    ⟨RoundCoins L, inferInstance, Equiv.prodCongr (w.coins r.2) (Equiv.refl _), fun c =>
      roundsDraws L (p + 2) (afterRound prover p earlier (List.ofFn ((w.coins r.2).symm c)))
        (addRound acc r.1 (roundOf dg (bytesOf (replyTo prover p earlier)) r.2 c))⟩

/-- The two streams and the proof files the prover's rounds end with at given coins. -/
def roundsOut : (L : List (Fin 2 × ℕ)) → (p : ℕ) → (earlier : Option (List Message)) →
    (acc : List Flock.Round × List Flock.Round) → RoundCoins L → (List Flock.Round × List Flock.Round) × Array ByteArray
  | [], p, earlier, acc, _ => (acc, last p earlier)
  | r :: L, p, earlier, acc, ω =>
    roundsOut L (p + 2) (afterRound prover p earlier (List.ofFn ((w.coins r.2).symm (w.coins r.2 ω.1))))
      (addRound acc r.1 (roundOf dg (bytesOf (replyTo prover p earlier)) r.2 (w.coins r.2 ω.1))) ω.2

theorem roundsDraws_out : ∀ (L : List (Fin 2 × ℕ)) (p : ℕ) (earlier : Option (List Message))
    (acc : List Flock.Round × List Flock.Round) (ω : RoundCoins L),
    Draws.out _ _ (roundsDraws dg w prover last rootB pts L p earlier acc) ω =
      ⟨rootB, pts, (roundsOut dg w prover last L p earlier acc ω).1.1, (roundsOut dg w prover last L p earlier acc ω).1.2,
        (roundsOut dg w prover last L p earlier acc ω).2⟩
  | [], _, _, _, _ => rfl
  | r :: L, p, earlier, acc, ω =>
    roundsDraws_out L (p + 2) (afterRound prover p earlier (List.ofFn ((w.coins r.2).symm (w.coins r.2 ω.1))))
      (addRound acc r.1 (roundOf dg (bytesOf (replyTo prover p earlier)) r.2 (w.coins r.2 ω.1))) ω.2

end Play

/-! ## The run's messages -/

section Run

theorem pairs_getElem? {α β : Type} (a : β) (f : α → β) : ∀ (L : List α) (j : ℕ),
    (L.flatMap fun r => [a, f r])[2 * j]? = L[j]?.map (fun _ => a) ∧
      (L.flatMap fun r => [a, f r])[2 * j + 1]? = L[j]?.map f
  | [], _ => by simp
  | r :: L, 0 => by simp
  | r :: L, j + 1 => by
      have ih := pairs_getElem? a f L j
      rw [List.flatMap_cons, show 2 * (j + 1) = 2 * j + 2 by omega]
      exact ⟨by simpa using ih.1, by simpa using ih.2⟩

variable {s : Setting}

/-- The turns: five before the rounds, a reply and its coins per round, and the two proof frames. -/
theorem turns_eq (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts) :
    s.schedule.turns = [.reply, .coins (8 * 320 - 1), .reply, .coins (128 * (2 * s.spec.mPts)), .reply] ++
      ((rounds s).flatMap fun r => [Turn.reply, .coins (128 * r.2)]) ++ [.reply, .reply] := by
  simp [Schedule.turns, rounds, hp, hw, List.flatMap_append, List.flatMap_map]

theorem turns_len : s.schedule.turns.length = 7 + 4 * s.schedule.plan.length := by
  simp [Schedule.turns, List.length_flatMap]
  omega

theorem turns_length : s.schedule.turns.length = 7 + 2 * (rounds s).length := by
  rw [turns_len]
  simp [rounds]
  omega

theorem turns_round (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts) {j : ℕ}
    (hj : j < (rounds s).length) :
    s.schedule.turns[5 + 2 * j]? = some .reply ∧
      s.schedule.turns[6 + 2 * j]? = some (.coins (128 * ((rounds s)[j]).2)) := by
  have hlen : ((rounds s).flatMap fun r => [Turn.reply, .coins (128 * r.2)]).length = 2 * (rounds s).length := by
    simp [List.length_flatMap, Nat.mul_comm]
  obtain ⟨h0, h1⟩ := pairs_getElem? Turn.reply (fun r : Fin 2 × ℕ => Turn.coins (128 * r.2)) (rounds s) j
  rw [List.getElem?_eq_getElem hj] at h0 h1
  rw [turns_eq hp hw]
  constructor
  · rw [List.getElem?_append_left (by simp [hlen]; omega), List.getElem?_append_right (by simp)]
    simpa using h0
  · rw [List.getElem?_append_left (by simp [hlen]; omega), List.getElem?_append_right (by simp; omega)]
    rw [show 6 + 2 * j - [Turn.reply, .coins (8 * 320 - 1), .reply, .coins (128 * (2 * s.spec.mPts)), .reply].length =
      2 * j + 1 by simp; omega]
    simpa using h1

theorem turns_frames (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts) :
    s.schedule.turns[5 + 2 * (rounds s).length]? = some .reply ∧
      s.schedule.turns[6 + 2 * (rounds s).length]? = some .reply := by
  have hlen : ((rounds s).flatMap fun r => [Turn.reply, .coins (128 * r.2)]).length = 2 * (rounds s).length := by
    simp [List.length_flatMap, Nat.mul_comm]
  rw [turns_eq hp hw]
  constructor
  · rw [List.getElem?_append_right (by simp [hlen]; omega), show 5 + 2 * (rounds s).length - ([Turn.reply,
      .coins (8 * 320 - 1), .reply, .coins (128 * (2 * s.spec.mPts)), .reply] ++ (rounds s).flatMap fun r => [Turn.reply,
      .coins (128 * r.2)]).length = 0 by simp [hlen]; omega]
    rfl
  · rw [List.getElem?_append_right (by simp [hlen]; omega), show 6 + 2 * (rounds s).length - ([Turn.reply,
      .coins (8 * 320 - 1), .reply, .coins (128 * (2 * s.spec.mPts)), .reply] ++ (rounds s).flatMap fun r => [Turn.reply,
      .coins (128 * r.2)]).length = 1 by simp [hlen]; omega]
    rfl

/-- Each turn's round of a protocol on the setting's turns, whatever its decision. -/
theorem argument_getElem? {dec : List Message → Bool} {i : ℕ} {t : Turn} (ht : s.schedule.turns[i]? = some t) :
    (argument s.schedule.turns dec)[i]? = some (t.round [] 0 i) := by
  obtain ⟨hi, rfl⟩ := List.getElem?_eq_some_iff.1 ht
  unfold argument
  rw [List.getElem?_append_left (by simpa [interaction, interactionFrom] using hi)]
  simp [interaction, interactionFrom, List.getElem?_eq_getElem hi]

theorem protocol_getElem? {i : ℕ} {t : Turn} (ht : s.schedule.turns[i]? = some t) :
    (protocol s)[i]? = some (t.round [] 0 i) :=
  argument_getElem? ht

variable {prover : Rounds.Reply Ask} {first : Message} {ω : Live s} {h : History} {dec : List Message → Bool}

/-- A reply that arrived is the prover's answer to all the messages before it. -/
theorem entry_reply (ran : Protocol.interact (argument s.schedule.turns dec) (live s prover first ω) = .ok h) {k : ℕ}
    (ht : s.schedule.turns[k]? = some .reply) {x : Message} (hx : h[k]?.join = some x) :
    h[k]?.join = replyTo prover k (before' (fun i => h[i]?.join) k) := by
  obtain ⟨y, sent, at_⟩ := interact_entry ran (argument_getElem? ht)
  rw [at_, Option.join_some] at hx
  subst hx
  rw [at_, Option.join_some]
  have hd : (Turn.reply.round [] 0 k : Rounds.Round Ask).dependencies = List.range k := by
    simp [Turn.round, List.range_eq_range']
  have hread : (List.range k).mapM (fun i => if i < k then h[i]?.join else none) =
      before' (fun i => h[i]?.join) k := by
    have := (Turn.reply.round [] 0 k : Rounds.Round Ask).read_eq (f := fun i => if i < k then h[i]?.join else none)
      (g := fun i => h[i]?.join) (fun i hi => by rw [hd] at hi; exact ite_eq_left (List.mem_range.1 hi))
    rw [hd] at this
    exact this
  unfold Rounds.Round.dispatch at sent
  rw [hd, hread] at sent
  cases hb : before' (fun i => h[i]?.join) k with
  | none =>
    rw [hb] at sent
    cases sent
  | some xs =>
    rw [hb] at sent
    have hl : live s prover first ω k (Turn.reply.round [] 0 k) = prover k (Turn.reply.round [] 0 k) :=
      funext fun xs => ite_eq_right (by show ¬ ("prover" = "verifier"); decide)
    have hs : prover k (Turn.reply.round [] 0 k) xs = .ok (some x) := by rw [← hl]; exact sent
    simp [replyTo, say, hs]

/-- Coins that arrived are the provider's at that position. -/
theorem entry_coins (ran : Protocol.interact (argument s.schedule.turns dec) (live s prover first ω) = .ok h) {i b : ℕ}
    (ht : s.schedule.turns[i]? = some (.coins b)) {x : Message} (hx : h[i]?.join = some x) :
    coinAt s first ω i = some x := by
  obtain ⟨y, sent, at_⟩ := interact_entry ran (argument_getElem? ht)
  rw [at_, Option.join_some] at hx
  subst hx
  unfold Rounds.Round.dispatch at sent
  cases hd : ((Turn.coins b).round [] 0 i : Rounds.Round Ask).dependencies.mapM
      (fun j => if j < i then h[j]?.join else none) with
  | none =>
    rw [hd] at sent
    cases sent
  | some xs =>
    rw [hd] at sent
    have hl : live s prover first ω i ((Turn.coins b).round [] 0 i) xs =
        .ok ((coinAt s first ω (0 + i)).bind fun c => if c.length = b then some c else none) := rfl
    have hs := (hl.symm.trans sent)
    rw [Nat.zero_add] at hs
    cases hc : coinAt s first ω i with
    | none => rw [hc] at hs; cases hs
    | some c =>
      rw [hc] at hs
      have : (if c.length = b then some c else none) = some x := Except.ok.inj hs
      split at this
      · exact this
      · cases this

end Run

/-! ## The session read off the run's messages -/

section Session

variable (dg : ByteArray → ByteArray) {mPts : ℕ} (w : Wire mPts) (prover : Rounds.Reply Ask)

/-- The two streams read off the messages `get` holds by position: each round's bytes at its reply's position and
its coins at the next. -/
def readRounds (get : ℕ → Option Message) : (L : List (Fin 2 × ℕ)) → (p : ℕ) →
    (acc : List Flock.Round × List Flock.Round) → List Flock.Round × List Flock.Round
  | [], _, acc => acc
  | r :: L, p, acc =>
    readRounds get L (p + 2) (addRound acc r.1 (roundOf dg (bytesOf (get p)) r.2 (w.coins r.2 (bitsOf (get (p + 1))))))

/-- If the messages from position `p + 1` on are the prover's answers and the coins `ω`, the prover's rounds end
with the streams read off those messages. -/
theorem roundsOut_eq (last : ℕ → Option (List Message) → Array ByteArray) (get : ℕ → Option Message) :
    ∀ (L : List (Fin 2 × ℕ)) (p : ℕ) (acc : List Flock.Round × List Flock.Round) (ω : RoundCoins L),
      (∀ j, j < L.length → get (p + 2 * j + 1) = replyTo prover (p + 2 * j + 1) (before' get (p + 2 * j + 1)) ∧
        get (p + 2 * j + 2) = RoundCoins.message L ω j) →
      roundsOut dg w prover last L (p + 1) (before' get (p + 1)) acc ω =
        (readRounds dg w get L (p + 1) acc, last (p + 2 * L.length + 1) (before' get (p + 2 * L.length + 1)))
  | [], _, _, _, _ => rfl
  | r :: L, p, acc, ω, hget => by
      obtain ⟨h1, h2⟩ := hget 0 (by simp)
      have h2' : get (p + 2) = some (List.ofFn ω.1) := h2
      have h1' : get (p + 1) = replyTo prover (p + 1) (before' get (p + 1)) := by simpa using h1
      have ih := roundsOut_eq last get L (p + 2)
        (addRound acc r.1 (roundOf dg (bytesOf (get (p + 1))) r.2 (w.coins r.2 ω.1))) ω.2 fun j hj => by
          have := hget (j + 1) (by simpa using hj)
          rw [show p + 2 * (j + 1) = p + 2 + 2 * j by omega] at this
          exact this
      rw [show p + 2 + 2 * L.length = p + 2 * (r :: L).length by simp; omega] at ih
      have hb : bitsOf (get (p + 1 + 1)) = ω.1 := by rw [show p + 1 + 1 = p + 2 by omega, h2', bitsOf_ofFn]
      have hnext : afterRound prover (p + 1) (before' get (p + 1))
          (List.ofFn ((w.coins r.2).symm (w.coins r.2 ω.1))) = before' get (p + 2 + 1) := by
        rw [Equiv.symm_apply_apply, afterRound, ← h1', ← before'_succ, ← h2', show p + 1 + 1 = p + 2 by omega,
          ← before'_succ]
      show roundsOut dg w prover last L (p + 1 + 2) _ _ ω.2 = (readRounds dg w get L (p + 1 + 2) _, _)
      rw [hnext, ← h1', hb]
      exact ih

variable (s : Setting) (w : Wire s.spec.mPts)

/-- The proof files the prover's last two replies decode to, the first at position `p` after `earlier`. -/
def lastProofs (p : ℕ) (earlier : Option (List Message)) : Array ByteArray :=
  proofsOf s (bytesOf (replyTo prover p earlier))
    (bytesOf (replyTo prover (p + 1) (andThen earlier (replyTo prover p earlier))))

/-- The messages before position 2: the prover's first, and the verifier's `first`. -/
def opening (first : Message) : Option (List Message) := andThen (andThen (some []) (say prover 0 [])) (some first)

/-- The messages before position 5, the link points' bits given: the opening, the root, those bits, and the
prover's reply to them. -/
def linked (first : Message) (bits : Message) : Option (List Message) :=
  let upTo4 := andThen (andThen (opening prover first) (replyTo prover 2 (opening prover first))) (some bits)
  andThen upTo4 (replyTo prover 4 upTo4)

/-- **The prover as a strategy of the live table**, after the verifier's first message `first`: the root is its
reply at position 2, each round is its reply to every earlier message, and the proof files are its last two
replies. The prover reads the whole earlier history of the interaction, replies and coins, and nothing else. -/
def strategy (first : Message) : Strategy (liveTable dg s.spec.mPts (rounds s).length) :=
  ⟨bytesOf (replyTo prover 2 (opening prover first)), fun pts =>
    roundsStrategy dg w prover (lastProofs prover s) _ pts (rounds s) 5
      (linked prover first (List.ofFn (w.point.symm pts))) ([], [])⟩

/-- **The live coins as the coins of that play.** -/
def draws (first : Message) : Draws (liveTable dg s.spec.mPts (rounds s).length) (strategy dg prover s w first) (Live s) :=
  ⟨RoundCoins (rounds s), inferInstance, Equiv.prodCongr w.point (Equiv.refl _), fun pts =>
    roundsDraws dg w prover (lastProofs prover s) _ pts (rounds s) 5
      (linked prover first (List.ofFn (w.point.symm pts))) ([], [])⟩

/-- **The session the messages `get` hold**: the root at position 2, the link points at 3, the rounds from 5 on,
and the proof files the two frames after the rounds decode to. -/
def sessionOut (get : ℕ → Option Message) : LiveOut s.spec.mPts :=
  ⟨bytesOf (get 2), w.point (bitsOf (get 3)), (readRounds dg w get (rounds s) 5 ([], [])).1,
    (readRounds dg w get (rounds s) 5 ([], [])).2,
    proofsOf s (bytesOf (get (5 + 2 * (rounds s).length))) (bytesOf (get (6 + 2 * (rounds s).length)))⟩

end Session

/-! ## An accepted run -/

section Accepted

variable (dg : ByteArray → ByteArray) {s : Setting} (w : Wire s.spec.mPts) {prover : Rounds.Reply Ask} {first : Message}
  {ω : Live s} {dec : List Message → Bool}

/-- **A run whose every message arrived is the play.** If Core's run ended and holds a message at every position,
the outcome of the prover's play of the live table at the run's coins is the session those messages hold. -/
theorem ran_out (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts) {h : History}
    (ran : Protocol.interact (argument s.schedule.turns dec) (live s prover first ω) = .ok h)
    (some_ : ∀ i, i < s.schedule.turns.length → ∃ x, h[i]?.join = some x) :
    Draws.out _ _ (draws dg prover s w first) ω = sessionOut dg s w (fun i => h[i]?.join) := by
  have hlen := turns_length (s := s)
  have t0 : s.schedule.turns[0]? = some .reply := by rw [turns_eq hp hw]; rfl
  have t1 : s.schedule.turns[1]? = some (.coins (8 * 320 - 1)) := by rw [turns_eq hp hw]; rfl
  have t2 : s.schedule.turns[2]? = some .reply := by rw [turns_eq hp hw]; rfl
  have t3 : s.schedule.turns[3]? = some (.coins (128 * (2 * s.spec.mPts))) := by rw [turns_eq hp hw]; rfl
  have t4 : s.schedule.turns[4]? = some .reply := by rw [turns_eq hp hw]; rfl
  obtain ⟨x0, e0⟩ := some_ 0 (by omega)
  obtain ⟨x1, e1⟩ := some_ 1 (by omega)
  obtain ⟨x2, e2⟩ := some_ 2 (by omega)
  obtain ⟨x3, e3⟩ := some_ 3 (by omega)
  obtain ⟨x4, e4⟩ := some_ 4 (by omega)
  let get : ℕ → Option Message := fun i => h[i]?.join
  have g0 : get 0 = say prover 0 [] := entry_reply ran t0 e0
  have g1 : get 1 = some first := by
    have c := entry_coins ran t1 e1
    show h[1]?.join = _
    rw [e1, ← c]; simp [coinAt]
  have b2 : before' get 2 = opening prover first := by
    rw [before'_succ, before'_succ, g0, g1]; rfl
  have g2 : get 2 = replyTo prover 2 (opening prover first) := by rw [← b2]; exact entry_reply ran t2 e2
  have g3 : get 3 = some (List.ofFn ω.1) := by
    have c := entry_coins ran t3 e3
    show h[3]?.join = _
    rw [e3, ← c]; simp [coinAt]
  have g4 : get 4 = replyTo prover 4 (before' get 4) := entry_reply ran t4 e4
  have b5 : before' get 5 = linked prover first (List.ofFn ω.1) := by
    have b4 : before' get 4 =
        andThen (andThen (opening prover first) (replyTo prover 2 (opening prover first))) (some (List.ofFn ω.1)) := by
      rw [before'_succ, before'_succ, b2, g2, g3]
    rw [before'_succ, g4, b4]
    rfl
  have hrounds : ∀ j, j < (rounds s).length →
      get (4 + 2 * j + 1) = replyTo prover (4 + 2 * j + 1) (before' get (4 + 2 * j + 1)) ∧
        get (4 + 2 * j + 2) = RoundCoins.message (rounds s) ω.2 j := by
    intro j hj
    obtain ⟨tr, tc⟩ := turns_round hp hw hj
    obtain ⟨x, ex⟩ := some_ (5 + 2 * j) (by omega)
    obtain ⟨y, ey⟩ := some_ (6 + 2 * j) (by omega)
    rw [show 5 + 2 * j = 4 + 2 * j + 1 by omega] at tr ex
    rw [show 6 + 2 * j = 4 + 2 * j + 2 by omega] at tc ey
    refine ⟨entry_reply ran tr ex, ?_⟩
    have c := entry_coins ran tc ey
    show h[4 + 2 * j + 2]?.join = _
    rw [ey, ← c]
    have h6 : 6 ≤ 4 + 2 * j + 2 ∧ (4 + 2 * j + 2) % 2 = 0 := by omega
    simp only [coinAt, show ¬ (4 + 2 * j + 2 = 1) by omega, show ¬ (4 + 2 * j + 2 = 3) by omega, ↓reduceIte, h6, and_self,
      show (4 + 2 * j + 2 - 6) / 2 = j by omega]
  obtain ⟨ta, tb⟩ := turns_frames hp hw
  obtain ⟨xa, ea⟩ := some_ (5 + 2 * (rounds s).length) (by omega)
  obtain ⟨xb, eb⟩ := some_ (6 + 2 * (rounds s).length) (by omega)
  have fa : get (5 + 2 * (rounds s).length) =
      replyTo prover (5 + 2 * (rounds s).length) (before' get (5 + 2 * (rounds s).length)) := entry_reply ran ta ea
  have fb : get (6 + 2 * (rounds s).length) =
      replyTo prover (6 + 2 * (rounds s).length) (before' get (6 + 2 * (rounds s).length)) := entry_reply ran tb eb
  have ho : Draws.out _ _ (draws dg prover s w first) ω = _ :=
    roundsDraws_out dg w prover (lastProofs prover s) (bytesOf (replyTo prover 2 (opening prover first))) (w.point ω.1)
      (rounds s) 5 (linked prover first (List.ofFn (w.point.symm (w.point ω.1)))) ([], []) ω.2
  have e : roundsOut dg w prover (lastProofs prover s) (rounds s) 5 (before' get 5) ([], []) ω.2 = _ :=
    roundsOut_eq dg w prover (lastProofs prover s) get (rounds s) 4 ([], []) ω.2 hrounds
  rw [ho, Equiv.symm_apply_apply, ← b5, e]
  simp only [sessionOut, lastProofs]
  rw [← g2, show 4 + 2 * (rounds s).length + 1 = 5 + 2 * (rounds s).length by omega, ← fa,
    show andThen (before' get (5 + 2 * (rounds s).length)) (get (5 + 2 * (rounds s).length)) =
      before' get (6 + 2 * (rounds s).length) by
        rw [show 6 + 2 * (rounds s).length = 5 + 2 * (rounds s).length + 1 by omega, before'_succ],
    show 5 + 2 * (rounds s).length + 1 = 6 + 2 * (rounds s).length by omega, ← fb]
  show _ = LiveOut.mk (bytesOf (get 2)) (w.point (bitsOf (get 3))) _ _ _
  rw [g3, bitsOf_ofFn]

/-- **An accepted run is the play**, at every profile. If Core's run of `protocolWith o s` is accepted, every message
arrived, the profile's decision accepted them, and the outcome of the prover's play of the live table at the run's
coins is the session those messages hold. -/
theorem acceptsWith_out (o : Verity.Flock.Argument.Ops) (hp : s.schedule.points = 2)
    (hw : s.schedule.mPts = s.spec.mPts) (hacc : Accepted s (runAtWith o s first prover ω)) :
    ∃ (h : History) (messages : List Message),
      (List.range s.schedule.turns.length).mapM (fun i => h[i]?.join) = some messages ∧
      (decisionWith o s messages).isOk = true ∧
      Draws.out _ _ (draws dg prover s w first) ω = sessionOut dg s w (fun i => h[i]?.join) := by
  obtain ⟨h, ran, one⟩ := hacc
  have ran' := ran
  unfold runAtWith protocolWith argument at ran'
  have len : (interaction s.schedule.turns).length = s.schedule.turns.length := by
    simp [interaction, interactionFrom]
  rw [← len] at one
  obtain ⟨messages, arrived, ok⟩ := (Rounds.verdict_one_of (live_follows s prover first ω) ran').mp one
  refine ⟨h, messages, arrived, ok, ran_out dg w hp hw ran fun i hi => ?_⟩
  obtain ⟨x, hx, -⟩ := mapM_get arrived i (by simpa using hi)
  exact ⟨x, by simpa using hx⟩

/-- **An accepted run is the play.** If Core's run is accepted, every message arrived, `decision` accepted them, and
the outcome of the prover's play of the live table at the run's coins is the session those messages hold. -/
theorem accepts_out (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts)
    (hacc : accepts s prover first ω) :
    ∃ (h : History) (messages : List Message),
      (List.range s.schedule.turns.length).mapM (fun i => h[i]?.join) = some messages ∧
      (decision s messages).isOk = true ∧
      Draws.out _ _ (draws dg prover s w first) ω = sessionOut dg s w (fun i => h[i]?.join) :=
  acceptsWith_out dg w Verity.Flock.Plain.ops hp hw hacc

end Accepted

end FlockArgument
