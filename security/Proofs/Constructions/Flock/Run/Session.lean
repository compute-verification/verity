module

public import Proofs.Constructions.Flock.Run.GameCoins
public import Proofs.Flock.Soundness.Refine.LiveSim
public import evidence.Reference.Flock.Session
public import evidence.Proofs.Reference.Interact

/-!
# Core's run of the Flock rounds is a play of the live table

`Live s` holds the coins of one run after the verifier's first message, which is a parameter. `livePlay` is any prover's
play of the deployed game `liveTable` on them, `strategy` its strategy. `liveOut_eq` reads its outcome off the prover's
rounds, `ran_out` off the messages of a run, and `acceptsWith_out` says that an accepted run is that play.
-/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

namespace FlockArgument

open Verity Verity.Game Verity.Flock.Argument FlockSoundness.Refine
open Rounds (Message History RoundList interact_entry mapM_get)

local notation "𝔽" => FlockLevel3.GF128

/-- `mapM` of a function that succeeds on every element is `map`. -/
theorem mapM_some {α β : Type} {f : α → Option β} (g : α → β) : ∀ {l : List α}, (∀ a ∈ l, f a = some (g a)) →
    l.mapM f = some (l.map g)
  | [], _ => rfl
  | a :: l, h => by
    rw [List.mapM_cons, h a (List.mem_cons_self ..), mapM_some g fun b hb => h b (List.mem_cons_of_mem _ hb)]
    rfl

/-- How the bits of the link-point coin and of a round's `n` coins are field elements. -/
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
def rounds (s : Setting) : List (Fin 2 × ℕ) := [0, 1].flatMap fun r => s.schedule.plan.map (r, ·)

/-- The live coins of one run after the verifier's first message: the link points' bits, and the bits after every
round. -/
abbrev Live (s : Setting) : Type := (Fin (128 * (2 * s.spec.mPts)) → Bool) × RoundCoins (rounds s)

/-- The verifier's coins by position: `first` at 1, the link points at 3, round `j`'s at `6 + 2j`. -/
def coinAt (s : Setting) (first : Message) (ω : Live s) (i : ℕ) : Option Message :=
  if i = 1 then some first else if i = 3 then some (List.ofFn ω.1)
  else if 6 ≤ i ∧ i % 2 = 0 then RoundCoins.message (rounds s) ω.2 ((i - 6) / 2) else none

/-- Core's provider for the verifier: its coins at each position, and nothing for the prover. -/
def provide (s : Setting) (first : Message) (ω : Live s) : Rounds.Provider Ask (Except String)
  | _, _, .reply _ => .ok none
  | _, _, .coins i => .ok (coinAt s first ω i)

/-- The replies of one run: the verifier follows the protocol on the coins `first` and `ω`, and every other round is the
prover's. -/
def live (s : Setting) (prover : Rounds.Reply Ask) (first : Message) (ω : Live s) : Rounds.Reply Ask :=
  fun i r xs => if r.party = "verifier" then r.respond (provide s first ω) xs else prover i r xs

theorem live_follows (s : Setting) (prover : Rounds.Reply Ask) (first : Message) (ω : Live s) :
    Rounds.Follows "verifier" (live s prover first ω) := fun _ _ hr =>
  ⟨provide s first ω, funext fun _ => ite_eq_left hr⟩

/-- Core's run of one prover at given coins: the history, or the error. -/
def runAt (s : Setting) (first : Message) (prover : Rounds.Reply Ask) (ω : Live s) : Except String History :=
  RoundList.interact (protocol s) (live s prover first ω)

/-- Core's run of a profile's protocol at given coins. -/
def runAtWith (o : Verity.Flock.Argument.Ops) (s : Setting) (first : Message) (prover : Rounds.Reply Ask) (ω : Live s) :
    Except String History :=
  RoundList.interact (protocolWith o s) (live s prover first ω)

theorem runAt_eq : runAt = runAtWith Verity.Flock.Plain.ops := rfl

/-- Core's run ended with the verdict one. -/
def Accepted (s : Setting) (run : Except String History) : Prop :=
  ∃ h, run = .ok h ∧ h[s.schedule.turns.length]?.join = some [true]

/-- Core's run is accepted, as an event over the live coins. -/
abbrev accepts (s : Setting) (prover : Rounds.Reply Ask) (first : Message) (ω : Live s) : Prop :=
  Accepted s (runAt s first prover ω)

/-- The run of `protocolWith o s` is accepted, as an event over the live coins. -/
abbrev acceptsWith (o : Verity.Flock.Argument.Ops) (s : Setting) (prover : Rounds.Reply Ask) (first : Message)
    (ω : Live s) : Prop :=
  Accepted s (runAtWith o s first prover ω)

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
    match Verity.Flock.Plain.decode s.profile (Bits.ofBytes a ∘ Fin.cast h.1.symm, Bits.ofBytes b ∘ Fin.cast h.2.symm) with
    | .ok ps => ps
    | .error _ => #[]
  else #[]

/-- The coins of `L` as messages. -/
def CoinBits.list : (L : List ℕ) → CoinBits L → List Message
  | [], _ => []
  | _ :: L, b => List.ofFn b.1 :: CoinBits.list L b.2

/-- The coins of the rounds of repetition `r` over `A`, then of `M`, as `A`'s coins and `M`'s. -/
def splitCoins (r : Fin 2) : (A : List ℕ) → (M : List (Fin 2 × ℕ)) → RoundCoins (A.map (r, ·) ++ M) ≃ CoinBits A ×
    RoundCoins M
  | [], _ => (Equiv.punitProd _).symm
  | _ :: A, M => (Equiv.prodCongr (Equiv.refl _) (splitCoins r A M)).trans (Equiv.prodAssoc _ _ _).symm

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

section Play

variable (dg : ByteArray → ByteArray) {mPts : ℕ} (w : Wire mPts) (prover : Rounds.Reply Ask)
  (last : ℕ → Option (List Message) → Array ByteArray) (rootB : ByteArray) (pts : Fin 2 → Fin mPts → 𝔽)

/-- The earlier messages after a round at position `p`: the prover's reply to them, then the round's bits. -/
def afterRound (p : ℕ) (earlier : Option (List Message)) (bits : Message) : Option (List Message) :=
  andThen (andThen earlier (replyTo prover p earlier)) (some bits)

/-- The prover's rounds from position `p` on, `earlier` the messages before it, played on the rounds' coins: at each round
its reply's bytes, and at the end the proof files `last` reads. -/
def roundsPlay : (L : List (Fin 2 × ℕ)) → (p : ℕ) → (earlier : Option (List Message)) →
    (acc : List Flock.Round × List Flock.Round) → Play ((liveRounds dg L.length acc).bind (KL rootB pts)) (RoundCoins L)
  | [], p, earlier, _ => .send (last p earlier) (.ret _ _)
  | r :: L, p, earlier, acc =>
    .send (M := Option Submit) (some ⟨r.1, bytesOf (replyTo prover p earlier), r.2⟩)
      (.coin (Equiv.prodCongr (w.coins r.2) (Equiv.refl _)) fun c =>
        roundsPlay L (p + 2) (afterRound prover p earlier (List.ofFn ((w.coins r.2).symm c)))
          (addRound acc r.1 (roundOf dg (bytesOf (replyTo prover p earlier)) r.2 c)))

/-- Where the prover is in a repetition: the position of its next reply, the messages before it, the round's index in
the repetition, and the coins drawn so far, as messages. -/
structure RoundState where
  p : ℕ
  earlier : Option (List Message)
  j : ℕ
  seen : List Message

/-- The state after a round's coins. -/
def roundNext (st : RoundState) (n : ℕ) (bits : Fin (128 * n) → Bool) : RoundState :=
  ⟨st.p + 2, afterRound prover st.p st.earlier (List.ofFn bits), st.j + 1, st.seen ++ [List.ofFn bits]⟩

/-- The state after the coins of `L`. -/
def repEnd : (L : List ℕ) → RoundState → CoinBits L → RoundState
  | [], st, _ => st
  | n :: L, st, b => repEnd L (roundNext prover st n b.1) b.2

/-- The rounds the prover plays over the coins of `L`. -/
def repRds : (L : List ℕ) → RoundState → CoinBits L → List Flock.Round
  | [], _, _ => []
  | n :: L, st, b =>
    roundOf dg (bytesOf (replyTo prover st.p st.earlier)) n (w.coins n b.1) :: repRds L (roundNext prover st n b.1) b.2

theorem repEnd_seen : ∀ (L : List ℕ) (st : RoundState) (b : CoinBits L),
    (repEnd prover L st b).seen = st.seen ++ CoinBits.list L b
  | [], _, _ => by simp [repEnd, CoinBits.list]
  | n :: L, st, b => by
    rw [repEnd, repEnd_seen L]
    simp [roundNext, CoinBits.list]

/-- Repetition `r`'s rounds `rs` after the rounds `acc` has. -/
def addRounds (acc : List Flock.Round × List Flock.Round) (r : Fin 2) (rs : List Flock.Round) :
    List Flock.Round × List Flock.Round :=
  if r = 0 then (acc.1 ++ rs, acc.2) else (acc.1, acc.2 ++ rs)

theorem addRounds_cons (acc : List Flock.Round × List Flock.Round) (r : Fin 2) (rd : Flock.Round)
    (rs : List Flock.Round) : addRounds (addRound acc r rd) r rs = addRounds acc r (rd :: rs) := by
  by_cases h : r = 0 <;> simp [addRounds, addRound, h]

theorem addRounds_nil (acc : List Flock.Round × List Flock.Round) (r : Fin 2) : addRounds acc r [] = acc := by
  by_cases h : r = 0 <;> simp [addRounds, h]

/-- The play's rounds over a repetition are the repetition's rounds at its coins. -/
theorem roundsPlay_rep (r : Fin 2) : ∀ (A : List ℕ) (M : List (Fin 2 × ℕ)) (st : RoundState)
    (acc : List Flock.Round × List Flock.Round) (ω : RoundCoins (A.map (r, ·) ++ M)),
    (roundsPlay dg w prover last rootB pts (A.map (r, ·) ++ M) st.p st.earlier acc).out ω =
      (roundsPlay dg w prover last rootB pts M (repEnd prover A st (splitCoins r A M ω).1).p
        (repEnd prover A st (splitCoins r A M ω).1).earlier
        (addRounds acc r (repRds dg w prover A st (splitCoins r A M ω).1))).out (splitCoins r A M ω).2
  | [], M, st, acc, ω => by
    show (roundsPlay dg w prover last rootB pts M st.p st.earlier acc).out ω =
      (roundsPlay dg w prover last rootB pts M st.p st.earlier (addRounds acc r [])).out ω
    rw [addRounds_nil]
  | n :: A, M, st, acc, ω => by
    have ih := roundsPlay_rep r A M (roundNext prover st n ω.1)
      (addRound acc r (roundOf dg (bytesOf (replyTo prover st.p st.earlier)) n (w.coins n ω.1))) ω.2
    rw [addRounds_cons] at ih
    show (roundsPlay dg w prover last rootB pts (A.map (r, ·) ++ M) (st.p + 2)
      (afterRound prover st.p st.earlier (List.ofFn ((w.coins n).symm (w.coins n ω.1)))) _).out ω.2 = _
    rw [Equiv.symm_apply_apply]
    exact ih

end Play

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

/-- The turns from position 5 on: a reply and its coins per round, and the two proof frames. -/
theorem turns_from (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts) (i : ℕ) :
    s.schedule.turns[5 + i]? =
      (((rounds s).flatMap fun r => [Turn.reply, .coins (128 * r.2)]) ++ [.reply, .reply])[i]? := by
  rw [turns_eq hp hw, List.append_assoc, Nat.add_comm]
  rfl

theorem length_pairs {α β : Type} (a : β) (f : α → β) (L : List α) :
    (L.flatMap fun r => [a, f r]).length = 2 * L.length := by
  simp [List.length_flatMap, Nat.mul_comm]

theorem turns_round (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts) {j : ℕ}
    (hj : j < (rounds s).length) :
    s.schedule.turns[5 + 2 * j]? = some .reply ∧
      s.schedule.turns[6 + 2 * j]? = some (.coins (128 * ((rounds s)[j]).2)) := by
  obtain ⟨h0, h1⟩ := pairs_getElem? Turn.reply (fun r : Fin 2 × ℕ => Turn.coins (128 * r.2)) (rounds s) j
  rw [List.getElem?_eq_getElem hj] at h0 h1
  rw [show 6 + 2 * j = 5 + (2 * j + 1) by omega, turns_from hp hw, turns_from hp hw,
    List.getElem?_append_left (by rw [length_pairs]; omega), List.getElem?_append_left (by rw [length_pairs]; omega)]
  exact ⟨h0, h1⟩

theorem turns_frames (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts) :
    s.schedule.turns[5 + 2 * (rounds s).length]? = some .reply ∧
      s.schedule.turns[6 + 2 * (rounds s).length]? = some .reply := by
  rw [show 6 + 2 * (rounds s).length = 5 + (2 * (rounds s).length + 1) by omega, turns_from hp hw, turns_from hp hw,
    List.getElem?_append_right (by rw [length_pairs]), List.getElem?_append_right (by rw [length_pairs]; omega),
    length_pairs]
  simp

/-- Each turn's round of a protocol on the setting's turns, whatever its decision. -/
theorem argument_getElem? {dec : List Message → Bool} {i : ℕ} {t : Turn} (ht : s.schedule.turns[i]? = some t) :
    (argument s.schedule.turns dec)[i]? = some (t.round [] 0 i) := by
  obtain ⟨hi, rfl⟩ := List.getElem?_eq_some_iff.1 ht
  unfold argument
  rw [List.getElem?_append_left (by simpa [interaction, interactionFrom] using hi)]
  simp [interaction, interactionFrom, List.getElem?_eq_getElem hi]

variable {prover : Rounds.Reply Ask} {first : Message} {ω : Live s} {h : History} {dec : List Message → Bool}

/-- A message that arrived is what its turn's round gives on the messages it reads. -/
theorem entry_dispatch (ran : RoundList.interact (argument s.schedule.turns dec) (live s prover first ω) = .ok h) {k : ℕ}
    {t : Turn} (ht : s.schedule.turns[k]? = some t) {x : Message} (hx : h[k]?.join = some x) :
    ∃ xs, (t.round [] 0 k : Rounds.Round Ask).dependencies.mapM (fun i => if i < k then h[i]?.join else none) = some xs ∧
      live s prover first ω k (t.round [] 0 k) xs = .ok (some x) := by
  obtain ⟨y, sent, at_⟩ := interact_entry ran (argument_getElem? ht)
  rw [at_, Option.join_some] at hx
  subst hx
  unfold Rounds.Round.dispatch at sent
  split at sent
  · exact ⟨_, ‹_›, sent⟩
  · cases sent

/-- A reply that arrived is the prover's answer to all the messages before it. -/
theorem entry_reply (ran : RoundList.interact (argument s.schedule.turns dec) (live s prover first ω) = .ok h) {k : ℕ}
    (ht : s.schedule.turns[k]? = some .reply) {x : Message} (hx : h[k]?.join = some x) :
    h[k]?.join = replyTo prover k (before' (fun i => h[i]?.join) k) := by
  obtain ⟨xs, read, sent⟩ := entry_dispatch ran ht hx
  have hd : (Turn.reply.round [] 0 k : Rounds.Round Ask).dependencies = List.range k := by
    simp [Turn.round, List.range_eq_range']
  have hread : before' (fun i => h[i]?.join) k = some xs := by
    rw [← read, before', ← hd]
    exact Rounds.Round.read_eq _ fun i hi => (ite_eq_left (List.mem_range.1 (hd ▸ hi))).symm
  have hs : prover k (Turn.reply.round [] 0 k) xs = .ok (some x) := by
    rw [← sent]
    exact (ite_eq_right (by show ¬ ("prover" = "verifier"); decide)).symm
  simp [hx, hread, replyTo, say, hs]

/-- Coins that arrived are the provider's at that position. -/
theorem entry_coins (ran : RoundList.interact (argument s.schedule.turns dec) (live s prover first ω) = .ok h) {i b : ℕ}
    (ht : s.schedule.turns[i]? = some (.coins b)) {x : Message} (hx : h[i]?.join = some x) :
    coinAt s first ω i = some x := by
  obtain ⟨xs, -, sent⟩ := entry_dispatch ran ht hx
  have hs : (coinAt s first ω (0 + i)).bind (fun c => if c.length = b then some c else none) = some x := Except.ok.inj sent
  rw [Nat.zero_add] at hs
  obtain ⟨c, hc, hs⟩ := Option.bind_eq_some_iff.1 hs
  split at hs
  · exact hc.trans hs
  · cases hs

end Run

section Session

variable (dg : ByteArray → ByteArray) {mPts : ℕ} (w : Wire mPts) (prover : Rounds.Reply Ask)

/-- The rounds of one repetition read off the messages `get` holds from position `p` on: each round's bytes at its
reply's position and its coins at the next. -/
def repRounds (get : ℕ → Option Message) : List ℕ → ℕ → List Flock.Round
  | [], _ => []
  | n :: L, p => roundOf dg (bytesOf (get p)) n (w.coins n (bitsOf (get (p + 1)))) :: repRounds get L (p + 2)

/-- Where the messages from position `p` on are the prover's answers and the coins `b`, the prover's rounds are those
read off the messages, and its next reply reads all of them. -/
theorem repRds_read (get : ℕ → Option Message) : ∀ (L : List ℕ) (p : ℕ) (st : RoundState) (b : CoinBits L), st.p = p →
    st.earlier = before' get p →
    (∀ j, j < L.length → get (p + 2 * j) = replyTo prover (p + 2 * j) (before' get (p + 2 * j)) ∧
      get (p + 2 * j + 1) = (CoinBits.list L b)[j]?) →
    repRds dg w prover L st b = repRounds dg w get L p ∧ (repEnd prover L st b).p = p + 2 * L.length ∧
      (repEnd prover L st b).earlier = before' get (p + 2 * L.length)
  | [], _, _, _, rfl, he, _ => ⟨rfl, rfl, he⟩
  | n :: L, _, st, b, rfl, he, hget => by
    have h1 : get st.p = replyTo prover st.p (before' get st.p) := (hget 0 (by simp)).1
    have h2 : get (st.p + 1) = some (List.ofFn b.1) := (hget 0 (by simp)).2
    rw [show st.p + 2 * (n :: L).length = st.p + 2 + 2 * L.length by simp; omega]
    obtain ⟨r, next⟩ := repRds_read get L (st.p + 2) (roundNext prover st n b.1) b.2 rfl
      (by rw [before'_succ, before'_succ, h2, h1, ← he]; rfl) fun j hj => by
        rw [show st.p + 2 + 2 * j = st.p + 2 * (j + 1) by omega]
        exact hget (j + 1) (by simpa using hj)
    refine ⟨?_, next⟩
    rw [repRds, r, repRounds, h2, bitsOf_ofFn, h1, ← he]

variable (s : Setting) (w : Wire s.spec.mPts)

/-- The proof files the prover's last two replies decode to, the first at position `p` after `earlier`. -/
def lastProofs (p : ℕ) (earlier : Option (List Message)) : Array ByteArray :=
  proofsOf s (bytesOf (replyTo prover p earlier))
    (bytesOf (replyTo prover (p + 1) (andThen earlier (replyTo prover p earlier))))

/-- The messages before position 2: the prover's first, and the verifier's `first`. -/
def opening (first : Message) : Option (List Message) := andThen (andThen (some []) (say prover 0 [])) (some first)

/-- The messages before position 5: the opening, the root, the link points' bits and the prover's reply to them. -/
def linked (first : Message) (bits : Message) : Option (List Message) :=
  let upTo4 := andThen (andThen (opening prover first) (replyTo prover 2 (opening prover first))) (some bits)
  andThen upTo4 (replyTo prover 4 upTo4)

/-- The prover's play of the live table on the live coins, after the verifier's first message. Each reply reads every
earlier message of the interaction, replies and coins, and nothing else. -/
def livePlay (first : Message) : Play (liveTable dg s.spec.mPts (rounds s).length) (Live s) :=
  .send (bytesOf (replyTo prover 2 (opening prover first))) (.coin (Equiv.prodCongr w.point (Equiv.refl _)) fun pts =>
    roundsPlay dg w prover (lastProofs prover s) _ pts (rounds s) 5
      (linked prover first (List.ofFn (w.point.symm pts))) ([], []))

/-- The prover as a strategy of the live table. -/
def strategy (first : Message) : Strategy (liveTable dg s.spec.mPts (rounds s).length) :=
  (livePlay dg prover s w first).strategy

/-- The live coins as the coins of that play. -/
def draws (first : Message) : Draws (liveTable dg s.spec.mPts (rounds s).length) (strategy dg prover s w first) (Live s) :=
  (livePlay dg prover s w first).draws

/-- The session the messages `get` hold: the root at position 2, the link points at 3, the rounds from 5 on, and the
proof files the two frames after the rounds decode to. -/
def sessionOut (get : ℕ → Option Message) : LiveOut s.spec.mPts :=
  ⟨bytesOf (get 2), w.point (bitsOf (get 3)), repRounds dg w get s.schedule.plan 5,
    repRounds dg w get s.schedule.plan (5 + 2 * s.schedule.plan.length),
    proofsOf s (bytesOf (get (5 + 2 * (rounds s).length))) (bytesOf (get (6 + 2 * (rounds s).length)))⟩

end Session

section Live

variable {s : Setting} (dg : ByteArray → ByteArray) (w : Wire s.spec.mPts) (prover : Rounds.Reply Ask) (first : Message)

/-- The state before repetition 0, the link points drawn. -/
def firstState (pts : Fin 2 → Fin s.spec.mPts → 𝔽) : RoundState :=
  ⟨5, linked prover first (List.ofFn (w.point.symm pts)), 0, [List.ofFn (w.point.symm pts)]⟩

/-- The state before the next repetition: the same position and messages, its rounds counted from zero. -/
def RoundState.restart (st : RoundState) : RoundState := ⟨st.p, st.earlier, 0, st.seen⟩

/-- The rounds' live coins as the two repetitions' coins. -/
def planCoins (s : Setting) : RoundCoins (rounds s) ≃ CoinBits s.schedule.plan × (CoinBits s.schedule.plan × Unit) :=
  (splitCoins 0 s.schedule.plan (s.schedule.plan.map ((1 : Fin 2), ·) ++ [])).trans
    (Equiv.prodCongr (Equiv.refl _) (splitCoins 1 s.schedule.plan []))

/-- The state before repetition 1 at the live coins. -/
def midState (ω : Live s) : RoundState :=
  (repEnd prover s.schedule.plan (firstState w prover first (w.point ω.1)) (planCoins s ω.2).1).restart

/-- The state after both repetitions at the live coins. -/
def endState (ω : Live s) : RoundState :=
  repEnd prover s.schedule.plan (midState w prover first ω) (planCoins s ω.2).2.1

/-- The live play's outcome at the live coins: the root, the link points, each repetition's rounds at its coins, and the
proof files after them. -/
theorem liveOut_eq (ω : Live s) :
    Draws.out _ _ (draws dg prover s w first) ω =
      ⟨bytesOf (replyTo prover 2 (opening prover first)), w.point ω.1,
        repRds dg w prover s.schedule.plan (firstState w prover first (w.point ω.1)) (planCoins s ω.2).1,
        repRds dg w prover s.schedule.plan (midState w prover first ω) (planCoins s ω.2).2.1,
        lastProofs prover s (endState w prover first ω).p (endState w prover first ω).earlier⟩ := by
  refine (roundsPlay_rep dg w prover (lastProofs prover s) _ _ 0 s.schedule.plan _
    (firstState w prover first (w.point ω.1)) ([], []) ω.2).trans
    ((roundsPlay_rep dg w prover (lastProofs prover s) _ _ 1 s.schedule.plan [] (midState w prover first ω) _ _).trans ?_)
  simp only [addRounds, List.nil_append]
  rfl

/-- The live coins as messages: the link coin, then each round's. -/
def liveList (ω : Live s) : List Message := List.ofFn ω.1 :: CoinBits.list ((rounds s).map (·.2)) ω.2

theorem liveList_injective : Function.Injective (liveList (s := s)) := fun ω ω' h => by
  simp only [liveList, List.cons.injEq] at h
  exact Prod.ext (List.ofFn_injective h.1) (CoinBits.list_injective _ _ _ h.2)

/-- The rounds' live coins as messages are the two repetitions'. -/
theorem list_planCoins (ω : Live s) : CoinBits.list ((rounds s).map (·.2)) ω.2 =
    CoinBits.list s.schedule.plan (planCoins s ω.2).1 ++ CoinBits.list s.schedule.plan (planCoins s ω.2).2.1 := by
  refine (list_splitCoins 0 s.schedule.plan (s.schedule.plan.map ((1 : Fin 2), ·) ++ []) ω.2).trans
    (congrArg _ ((list_splitCoins 1 s.schedule.plan [] _).trans (List.append_nil _)))

/-- The coins seen after both repetitions are the live coins. -/
theorem seen_eq (ω : Live s) : (endState w prover first ω).seen = liveList ω := by
  rw [endState, repEnd_seen, midState, RoundState.restart, repEnd_seen, firstState, liveList, list_planCoins,
    Equiv.symm_apply_apply]
  simp

/-- The bits after round `j` are its entry of the live coins' messages. -/
theorem RoundCoins.message_eq : ∀ (L : List (Fin 2 × ℕ)) (ω : RoundCoins L) (j : ℕ),
    RoundCoins.message L ω j = (CoinBits.list (L.map (·.2)) ω)[j]?
  | [], _, _ => rfl
  | _ :: _, _, 0 => rfl
  | _ :: L, ω, j + 1 => RoundCoins.message_eq L ω.2 j

theorem CoinBits.length_list : ∀ (L : List ℕ) (b : CoinBits L), (CoinBits.list L b).length = L.length
  | [], _ => rfl
  | _ :: L, b => congrArg (· + 1) (CoinBits.length_list L b.2)

/-- The bits after round `j` of repetition `r`. -/
theorem message_planCoins (ω : Live s) {j : ℕ} (hj : j < s.schedule.plan.length) :
    RoundCoins.message (rounds s) ω.2 j = (CoinBits.list s.schedule.plan (planCoins s ω.2).1)[j]? ∧
      RoundCoins.message (rounds s) ω.2 (s.schedule.plan.length + j) =
        (CoinBits.list s.schedule.plan (planCoins s ω.2).2.1)[j]? := by
  rw [RoundCoins.message_eq, RoundCoins.message_eq, list_planCoins, List.getElem?_append_left (by rwa [CoinBits.length_list]),
    List.getElem?_append_right (by rw [CoinBits.length_list]; omega), CoinBits.length_list, Nat.add_sub_cancel_left]
  exact ⟨rfl, rfl⟩

end Live

section Accepted

variable (dg : ByteArray → ByteArray) {s : Setting} (w : Wire s.spec.mPts) {prover : Rounds.Reply Ask} {first : Message}
  {ω : Live s} {dec : List Message → Bool}

/-- If Core's run ended and holds a message at every position, the outcome of the prover's play at the run's coins is
the session those messages hold. -/
theorem ran_out (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts) {h : History}
    (ran : RoundList.interact (argument s.schedule.turns dec) (live s prover first ω) = .ok h)
    (some_ : ∀ i, i < s.schedule.turns.length → ∃ x, h[i]?.join = some x) :
    Draws.out _ _ (draws dg prover s w first) ω = sessionOut dg s w (fun i => h[i]?.join) := by
  let get : ℕ → Option Message := fun i => h[i]?.join
  have lt {k : ℕ} {t : Turn} (ht : s.schedule.turns[k]? = some t) := (List.getElem?_eq_some_iff.1 ht).1
  have reply {k : ℕ} (ht : s.schedule.turns[k]? = some .reply) : get k = replyTo prover k (before' get k) :=
    have ⟨_, e⟩ := some_ k (lt ht)
    entry_reply ran ht e
  have coins {k b : ℕ} (ht : s.schedule.turns[k]? = some (.coins b)) : get k = coinAt s first ω k :=
    have ⟨_, e⟩ := some_ k (lt ht)
    e.trans (entry_coins ran ht e).symm
  have b2 : before' get 2 = opening prover first := by
    rw [before'_succ, before'_succ, reply (k := 0) (by rw [turns_eq hp hw]; rfl),
      coins (k := 1) (by rw [turns_eq hp hw]; rfl)]
    rfl
  have g2 : get 2 = replyTo prover 2 (opening prover first) := b2 ▸ reply (by rw [turns_eq hp hw]; rfl)
  have g3 : get 3 = some (List.ofFn ω.1) := coins (by rw [turns_eq hp hw]; rfl)
  have b5 : before' get 5 = linked prover first (List.ofFn ω.1) := by
    rw [before'_succ, reply (k := 4) (by rw [turns_eq hp hw]; rfl), before'_succ, before'_succ, b2, g2, g3]
    rfl
  have hlen : (rounds s).length = 2 * s.schedule.plan.length := by simp [rounds]; omega
  have coin {j : ℕ} (hj : j < (rounds s).length) : get (6 + 2 * j) = RoundCoins.message (rounds s) ω.2 j := by
    rw [coins (turns_round hp hw hj).2]
    simp [coinAt, show ¬ (6 + 2 * j = 1) by omega, show ¬ (6 + 2 * j = 3) by omega]
  obtain ⟨r0, p0, e0⟩ := repRds_read dg w prover get s.schedule.plan 5 (firstState w prover first (w.point ω.1))
    (planCoins s ω.2).1 rfl (by rw [b5, firstState, Equiv.symm_apply_apply]) fun j hj =>
      ⟨reply (turns_round hp hw (by omega)).1, by
        rw [Nat.add_right_comm]; exact (coin (by omega)).trans (message_planCoins ω hj).1⟩
  obtain ⟨r1, p1, e1⟩ := repRds_read dg w prover get s.schedule.plan _ (midState w prover first ω)
    (planCoins s ω.2).2.1 p0 e0 fun j hj => by
      rw [show 5 + 2 * s.schedule.plan.length + 2 * j = 5 + 2 * (s.schedule.plan.length + j) by omega]
      exact ⟨reply (turns_round hp hw (by omega)).1, by
        rw [Nat.add_right_comm]; exact (coin (by omega)).trans (message_planCoins ω hj).2⟩
  obtain ⟨ta, tb⟩ := turns_frames hp hw
  have at_ : 5 + 2 * s.schedule.plan.length + 2 * s.schedule.plan.length = 5 + 2 * (rounds s).length := by omega
  have files : lastProofs prover s (5 + 2 * (rounds s).length) (before' get (5 + 2 * (rounds s).length)) =
      proofsOf s (bytesOf (get (5 + 2 * (rounds s).length))) (bytesOf (get (6 + 2 * (rounds s).length))) := by
    rw [reply tb, show 6 + 2 * (rounds s).length = 5 + 2 * (rounds s).length + 1 by omega, before'_succ, reply ta]
    rfl
  rw [liveOut_eq, r0, r1, endState, p1, e1, at_, files, ← g2]
  show _ = LiveOut.mk (bytesOf (get 2)) (w.point (bitsOf (get 3))) _ _ _
  rw [g3, bitsOf_ofFn]

/-- If Core's run of `protocolWith o s` is accepted, every message arrived, the profile's decision accepted them, and
the outcome of the prover's play at the run's coins is the session they hold. -/
theorem acceptsWith_out (o : Verity.Flock.Argument.Ops) (hp : s.schedule.points = 2)
    (hw : s.schedule.mPts = s.spec.mPts) (hacc : Accepted s (runAtWith o s first prover ω)) :
    ∃ (h : History) (messages : List Message), runAtWith o s first prover ω = .ok h ∧
      (List.range s.schedule.turns.length).mapM (fun i => h[i]?.join) = some messages ∧
      (∀ i, i < s.schedule.turns.length → ∃ x, h[i]?.join = some x) ∧ (decisionWith o s messages).isOk = true ∧
      Draws.out _ _ (draws dg prover s w first) ω = sessionOut dg s w (fun i => h[i]?.join) := by
  obtain ⟨h, ran, one⟩ := hacc
  have len : (interaction s.schedule.turns).length = s.schedule.turns.length := by
    simp [interaction, interactionFrom]
  rw [← len] at one
  obtain ⟨messages, arrived, ok⟩ := (Rounds.verdict_one_of (live_follows s prover first ω) ran).mp one
  have all : ∀ i, i < s.schedule.turns.length → ∃ x, h[i]?.join = some x := fun i hi => by
    obtain ⟨x, hx, -⟩ := mapM_get arrived i (by simpa using hi)
    exact ⟨x, by simpa using hx⟩
  exact ⟨h, messages, ran, arrived, all, ok, ran_out dg w hp hw ran all⟩

end Accepted

end FlockArgument
