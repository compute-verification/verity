import Proofs.Flock.Chain.RefineDraws
import Proofs.Flock.Soundness.Refine.LiveSim
import evidence.Constructions.Flock.Session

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
* **`accepts s prover first ω`**: Core's run at those coins ends with the verdict one.
* **`strategy`** and **`draws`**: the prover as a strategy of `liveTable`, and `Live s` as that play's coins.
  The strategy asks the prover for each reply with the message just before it, as Core's rounds do.
* **`accepts_out`**: on an accepted run, the play's outcome is the session read off the messages Core's
  history holds (`sessionOut`), and `decision` accepted those messages.
-/

set_option autoImplicit false

namespace FlockChain

open Verity Verity.Game Verity.Flock.Argument FlockSoundness.Refine
open Rounds (Message History Protocol)

local notation "𝔽" => FlockLevel3.GF128

/-! ## Every entry of a completed run -/

section Entries

variable {I : Rounds.Inputs} {reply : Reply I}

/-- Each entry of a completed fold is its round's dispatch on the entries before it. -/
theorem fold_entry : ∀ (g : Protocol I) (h m : History), g.foldlM (Protocol.step reply) h = .ok m →
    ∀ (k : ℕ) (hk : k < g.length), ∃ x,
      g[k].dispatch (reply (h.size + k) g[k]) (fun i => if i < h.size + k then m[i]?.join else none) = .ok x ∧
        m[h.size + k]? = some x
  | [], _, _, _, k, hk => absurd hk (Nat.not_lt_zero k)
  | r :: g, h, m, ran, k, hk => by
      rw [List.foldlM_cons] at ran
      cases first : Protocol.step reply h r with
      | error e => rw [first] at ran; cases ran
      | ok next =>
        rw [first] at ran
        change g.foldlM (Protocol.step reply) next = .ok m at ran
        cases out : r.dispatch (reply h.size r) (fun i => h[i]?.join) with
        | error e => simp only [Protocol.step, out, Bind.bind, Except.bind] at first; cases first
        | ok x =>
          have hnext : next = h.push x := by
            have : Protocol.step reply h r = .ok (h.push x) := by unfold Protocol.step; rw [out]; rfl
            exact Except.ok.inj (first.symm.trans this)
          subst hnext
          obtain ⟨-, keep⟩ := steps_extend ran
          cases k with
          | zero =>
            refine ⟨x, ?_, ?_⟩
            · have same : (fun i => if i < h.size + 0 then m[i]?.join else none) = fun i => h[i]?.join := by
                funext i
                by_cases hi : i < h.size
                · rw [Nat.add_zero, ite_eq_left hi, keep i (by rw [Array.size_push]; omega), Array.getElem?_push_lt hi,
                    Array.getElem?_eq_getElem hi]
                · rw [Nat.add_zero, ite_eq_right hi, Array.getElem?_eq_none (by omega)]; rfl
              simp only [List.getElem_cons_zero, Nat.add_zero] at same ⊢
              rw [same]; exact out
            · rw [Nat.add_zero, keep h.size (by rw [Array.size_push]; omega), Array.getElem?_push_size]
          | succ k =>
            obtain ⟨y, sent, at_⟩ := fold_entry g (h.push x) m ran k (by simpa using hk)
            rw [Array.size_push] at sent at_
            refine ⟨y, ?_, ?_⟩
            · simp only [List.getElem_cons_succ]
              rw [show h.size + (k + 1) = h.size + 1 + k by omega]; exact sent
            · rw [show h.size + (k + 1) = h.size + 1 + k by omega]; exact at_

/-- Each entry of a completed run is its round's dispatch on the entries before it. -/
theorem interact_entry {g : Protocol I} {m : History} (ran : Protocol.interact g reply = .ok m) {k : ℕ}
    {r : Rounds.Round I} (hr : g[k]? = some r) : ∃ x,
      r.dispatch (reply k r) (fun i => if i < k then m[i]?.join else none) = .ok x ∧ m[k]? = some x := by
  unfold Protocol.interact at ran
  split at ran
  case isFalse => cases ran
  obtain ⟨hk, rfl⟩ := List.getElem?_eq_some_iff.1 hr
  simpa using fold_entry g #[] m ran k hk

end Entries

/-! ## The coins and the prover -/

/-- **How the coins travel**: the bits of the link-point coin and of a round's `n` coins as field elements. -/
structure Wire (mPts : ℕ) where
  point : (Fin (128 * (2 * mPts)) → Bool) ≃ (Fin 2 → Fin mPts → 𝔽)
  coins : (n : ℕ) → (Fin (128 * n) → Bool) ≃ (Fin n → 𝔽)

/-- The coins after each of the listed rounds (a repetition and a coin count each), as bits. -/
def RoundCoins : List (Fin 2 × ℕ) → Type
  | [] => Unit
  | r :: L => (Fin (128 * r.2) → Bool) × RoundCoins L

instance RoundCoins.instFintype : (L : List (Fin 2 × ℕ)) → Fintype (RoundCoins L)
  | [] => inferInstanceAs (Fintype Unit)
  | r :: L => haveI := RoundCoins.instFintype L; inferInstanceAs (Fintype ((Fin (128 * r.2) → Bool) × RoundCoins L))

instance RoundCoins.instNonempty : (L : List (Fin 2 × ℕ)) → Nonempty (RoundCoins L)
  | [] => ⟨()⟩
  | _ :: L => let ⟨x⟩ := RoundCoins.instNonempty L; ⟨(fun _ => false, x)⟩

/-- The bits after round `j`, as the message Core's provider hands the verifier. -/
def RoundCoins.message : (L : List (Fin 2 × ℕ)) → RoundCoins L → ℕ → Option Message
  | [], _, _ => none
  | _ :: _, ω, 0 => some (List.ofFn ω.1)
  | _ :: L, ω, j + 1 => RoundCoins.message L ω.2 j

/-- The rounds after the link values: repetition 0's, then repetition 1's, each with its coin count. -/
def rounds (s : Setting) : List (Fin 2 × ℕ) := s.plan.map (0, ·) ++ s.plan.map (1, ·)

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
def live (s : Setting) (prover : Reply Ask) (first : Message) (ω : Live s) : Reply Ask :=
  fun i r xs => if r.party = "verifier" then r.respond (provide s first ω) xs else prover i r xs

theorem live_follows (s : Setting) (prover : Reply Ask) (first : Message) (ω : Live s) :
    Follows "verifier" (live s prover first ω) := fun _ _ hr =>
  ⟨provide s first ω, funext fun _ => ite_eq_left hr⟩

/-- **The code accepts**: Core's run of the protocol, against the prover at these coins, ends with the verdict
one. By `protocol_accepted` this is `Flock.verify … = .ok ()` on the record written from the run's messages. -/
def accepts (s : Setting) (prover : Reply Ask) (first : Message) (ω : Live s) : Prop :=
  ∃ h, Protocol.interact (protocol s) (live s prover first ω) = .ok h ∧ h[s.turns.length]?.join = some [true]

/-- The prover's reply at a position to the messages it reads; `none` when it sends nothing or stops. -/
def say (prover : Reply Ask) (i : ℕ) (xs : List Message) : Option Message :=
  match prover i (Turn.reply.round i) xs with
  | .ok (some m) => some m
  | _ => none

/-- The prover's reply at position `p` to the message before it, absent when that message is. -/
def replyTo (prover : Reply Ask) (p : ℕ) (prev : Option Message) : Option Message :=
  prev.bind fun x => say prover p [x]

/-- A message's bytes, empty when it is absent or not whole bytes. -/
def bytesOf (m : Option Message) : ByteArray := (m.bind toBytes).getD .empty

/-- A message's first `n` bits, padded with zeros. -/
def bitsOf {n : ℕ} (m : Option Message) : Fin n → Bool := fun i => (m.getD []).getD i.val false

theorem bitsOf_ofFn {n : ℕ} (c : Fin n → Bool) : bitsOf (some (List.ofFn c)) = c := by
  funext i
  simp [bitsOf]

/-- The proof files the two frames decode to, none when a frame has the wrong length or does not decode. -/
def proofsOf (s : Setting) (a b : ByteArray) : Array ByteArray :=
  if h : 8 * a.size = 8 * s.bound ∧ 8 * b.size = 8 * s.bound then
    match Verity.Flock.Plain.decode s.profile (bitsOfBytes a ∘ Fin.cast h.1.symm, bitsOfBytes b ∘ Fin.cast h.2.symm) with
    | .ok ps => ps
    | .error _ => #[]
  else #[]

/-! ## The prover as a strategy of the live table -/

section Play

variable (dg : ByteArray → ByteArray) {mPts : ℕ} (w : Wire mPts) (prover : Reply Ask)
  (last : ℕ → Option Message → Array ByteArray) (rootB : ByteArray) (pts : Fin 2 → Fin mPts → 𝔽)

/-- The prover's rounds from position `p` on, `prev` the message before it: at each round its reply's bytes with
the round's coin count, then, after the round's coins, the rest; at the end the proof files `last` reads. -/
def roundsStrategy : (L : List (Fin 2 × ℕ)) → (p : ℕ) → (prev : Option Message) →
    (acc : List Flock.Round × List Flock.Round) → Strategy ((liveRounds dg L.length acc).bind (KL rootB pts))
  | [], p, prev, _ => ⟨last p prev, PUnit.unit⟩
  | r :: L, p, prev, acc =>
    ⟨some ⟨r.1, bytesOf (replyTo prover p prev), r.2⟩, fun c =>
      roundsStrategy L (p + 2) (some (List.ofFn ((w.coins r.2).symm c)))
        (addRound acc r.1 (roundOf dg (bytesOf (replyTo prover p prev)) r.2 c))⟩

/-- The rounds' coins as the coins of the prover's play of them. -/
def roundsDraws : (L : List (Fin 2 × ℕ)) → (p : ℕ) → (prev : Option Message) →
    (acc : List Flock.Round × List Flock.Round) →
    Draws ((liveRounds dg L.length acc).bind (KL rootB pts)) (roundsStrategy dg w prover last rootB pts L p prev acc)
      (RoundCoins L)
  | [], _, _, _ => PUnit.unit
  | r :: L, p, prev, acc =>
    ⟨RoundCoins L, inferInstance, Equiv.prodCongr (w.coins r.2) (Equiv.refl _), fun c =>
      roundsDraws L (p + 2) (some (List.ofFn ((w.coins r.2).symm c)))
        (addRound acc r.1 (roundOf dg (bytesOf (replyTo prover p prev)) r.2 c))⟩

/-- The two streams and the proof files the prover's rounds end with at given coins. -/
def roundsOut : (L : List (Fin 2 × ℕ)) → (p : ℕ) → (prev : Option Message) →
    (acc : List Flock.Round × List Flock.Round) → RoundCoins L → (List Flock.Round × List Flock.Round) × Array ByteArray
  | [], p, prev, acc, _ => (acc, last p prev)
  | r :: L, p, prev, acc, ω =>
    roundsOut L (p + 2) (some (List.ofFn ((w.coins r.2).symm (w.coins r.2 ω.1))))
      (addRound acc r.1 (roundOf dg (bytesOf (replyTo prover p prev)) r.2 (w.coins r.2 ω.1))) ω.2

theorem roundsDraws_out : ∀ (L : List (Fin 2 × ℕ)) (p : ℕ) (prev : Option Message)
    (acc : List Flock.Round × List Flock.Round) (ω : RoundCoins L),
    Draws.out _ _ (roundsDraws dg w prover last rootB pts L p prev acc) ω =
      ⟨rootB, pts, (roundsOut dg w prover last L p prev acc ω).1.1, (roundsOut dg w prover last L p prev acc ω).1.2,
        (roundsOut dg w prover last L p prev acc ω).2⟩
  | [], _, _, _, _ => rfl
  | r :: L, p, prev, acc, ω =>
    roundsDraws_out L (p + 2) (some (List.ofFn ((w.coins r.2).symm (w.coins r.2 ω.1))))
      (addRound acc r.1 (roundOf dg (bytesOf (replyTo prover p prev)) r.2 (w.coins r.2 ω.1))) ω.2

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
theorem turns_eq (hp : s.spec.points = 2) :
    s.turns = [.reply, .coins (8 * 320), .reply, .coins (128 * (2 * s.spec.mPts)), .reply] ++
      ((rounds s).flatMap fun r => [Turn.reply, .coins (128 * r.2)]) ++ [.reply, .reply] := by
  simp [Setting.turns, Setting.schedule, Schedule.turns, rounds, hp, List.flatMap_append, List.flatMap_map]

theorem turns_length (hp : s.spec.points = 2) : s.turns.length = 7 + 2 * (rounds s).length := by
  rw [turns_eq hp]
  simp [List.length_flatMap]
  omega

theorem turns_round (hp : s.spec.points = 2) {j : ℕ} (hj : j < (rounds s).length) :
    s.turns[5 + 2 * j]? = some .reply ∧ s.turns[6 + 2 * j]? = some (.coins (128 * ((rounds s)[j]).2)) := by
  have hlen : ((rounds s).flatMap fun r => [Turn.reply, .coins (128 * r.2)]).length = 2 * (rounds s).length := by
    simp [List.length_flatMap, Nat.mul_comm]
  obtain ⟨h0, h1⟩ := pairs_getElem? Turn.reply (fun r : Fin 2 × ℕ => Turn.coins (128 * r.2)) (rounds s) j
  rw [List.getElem?_eq_getElem hj] at h0 h1
  rw [turns_eq hp]
  constructor
  · rw [List.getElem?_append_left (by simp [hlen]; omega), List.getElem?_append_right (by simp)]
    simpa using h0
  · rw [List.getElem?_append_left (by simp [hlen]; omega), List.getElem?_append_right (by simp; omega)]
    rw [show 6 + 2 * j - [Turn.reply, .coins (8 * 320), .reply, .coins (128 * (2 * s.spec.mPts)), .reply].length =
      2 * j + 1 by simp; omega]
    simpa using h1

theorem turns_frames (hp : s.spec.points = 2) :
    s.turns[5 + 2 * (rounds s).length]? = some .reply ∧ s.turns[6 + 2 * (rounds s).length]? = some .reply := by
  have hlen : ((rounds s).flatMap fun r => [Turn.reply, .coins (128 * r.2)]).length = 2 * (rounds s).length := by
    simp [List.length_flatMap, Nat.mul_comm]
  rw [turns_eq hp]
  constructor
  · rw [List.getElem?_append_right (by simp [hlen]; omega), show 5 + 2 * (rounds s).length - ([Turn.reply,
      .coins (8 * 320), .reply, .coins (128 * (2 * s.spec.mPts)), .reply] ++ (rounds s).flatMap fun r => [Turn.reply,
      .coins (128 * r.2)]).length = 0 by simp [hlen]; omega]
    rfl
  · rw [List.getElem?_append_right (by simp [hlen]; omega), show 6 + 2 * (rounds s).length - ([Turn.reply,
      .coins (8 * 320), .reply, .coins (128 * (2 * s.spec.mPts)), .reply] ++ (rounds s).flatMap fun r => [Turn.reply,
      .coins (128 * r.2)]).length = 1 by simp [hlen]; omega]
    rfl

theorem protocol_getElem? {i : ℕ} {t : Turn} (ht : s.turns[i]? = some t) : (protocol s)[i]? = some (t.round i) := by
  obtain ⟨hi, rfl⟩ := List.getElem?_eq_some_iff.1 ht
  unfold protocol argument
  rw [List.getElem?_append_left (by simpa [interaction, interactionFrom] using hi)]
  simp [interaction, interactionFrom, List.getElem?_eq_getElem hi]

variable {prover : Reply Ask} {first : Message} {ω : Live s} {h : History}

/-- A reply that arrived is the prover's answer to the message before it. -/
theorem entry_reply (ran : Protocol.interact (protocol s) (live s prover first ω) = .ok h) {k : ℕ}
    (ht : s.turns[k + 1]? = some .reply) {x : Message} (hx : h[k + 1]?.join = some x) :
    h[k + 1]?.join = replyTo prover (k + 1) h[k]?.join := by
  obtain ⟨y, sent, at_⟩ := interact_entry ran (protocol_getElem? ht)
  rw [at_, Option.join_some] at hx
  subst hx
  rw [at_, Option.join_some]
  have hd : (Turn.reply.round (k + 1) : Rounds.Round Ask).dependencies = [k] := rfl
  unfold Rounds.Round.dispatch at sent
  rw [hd] at sent
  cases hk : h[k]?.join with
  | none =>
    simp [hk] at sent
    cases sent
  | some a =>
    have hl : live s prover first ω (k + 1) (Turn.reply.round (k + 1)) = prover (k + 1) (Turn.reply.round (k + 1)) :=
      funext fun xs => ite_eq_right (by show ¬ ("prover" = "verifier"); decide)
    simp only [List.mapM_cons, List.mapM_nil, Nat.lt_succ_self, ↓reduceIte, hk, hl] at sent
    have hs : prover (k + 1) (Turn.reply.round (k + 1)) [a] = .ok (some x) := sent
    simp [replyTo, say, hs]

/-- Coins that arrived are the provider's at that position. -/
theorem entry_coins (ran : Protocol.interact (protocol s) (live s prover first ω) = .ok h) {i b : ℕ}
    (ht : s.turns[i]? = some (.coins b)) {x : Message} (hx : h[i]?.join = some x) :
    coinAt s first ω i = some x := by
  obtain ⟨y, sent, at_⟩ := interact_entry ran (protocol_getElem? ht)
  rw [at_, Option.join_some] at hx
  subst hx
  unfold Rounds.Round.dispatch at sent
  cases hd : ((Turn.coins b).round i : Rounds.Round Ask).dependencies.mapM
      (fun j => if j < i then h[j]?.join else none) with
  | none =>
    rw [hd] at sent
    cases sent
  | some xs =>
    rw [hd] at sent
    have hl : live s prover first ω i ((Turn.coins b).round i) xs =
        .ok ((coinAt s first ω i).bind fun c => if c.length = b then some c else none) := rfl
    have hs := (hl.symm.trans sent)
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

variable (dg : ByteArray → ByteArray) {mPts : ℕ} (w : Wire mPts) (prover : Reply Ask)

/-- The two streams read off the messages `get` holds by position: each round's bytes at its reply's position and
its coins at the next. -/
def readRounds (get : ℕ → Option Message) : (L : List (Fin 2 × ℕ)) → (p : ℕ) →
    (acc : List Flock.Round × List Flock.Round) → List Flock.Round × List Flock.Round
  | [], _, acc => acc
  | r :: L, p, acc =>
    readRounds get L (p + 2) (addRound acc r.1 (roundOf dg (bytesOf (get p)) r.2 (w.coins r.2 (bitsOf (get (p + 1))))))

/-- If the messages after position `p` are the prover's answers and the coins `ω`, the prover's rounds end with the
streams read off those messages. -/
theorem roundsOut_eq (last : ℕ → Option Message → Array ByteArray) (get : ℕ → Option Message) :
    ∀ (L : List (Fin 2 × ℕ)) (p : ℕ) (acc : List Flock.Round × List Flock.Round) (ω : RoundCoins L),
      (∀ j, j < L.length → get (p + 2 * j + 1) = replyTo prover (p + 2 * j + 1) (get (p + 2 * j)) ∧
        get (p + 2 * j + 2) = RoundCoins.message L ω j) →
      roundsOut dg w prover last L (p + 1) (get p) acc ω =
        (readRounds dg w get L (p + 1) acc, last (p + 2 * L.length + 1) (get (p + 2 * L.length)))
  | [], _, _, _, _ => rfl
  | r :: L, p, acc, ω, hget => by
      obtain ⟨h1, h2⟩ := hget 0 (by simp)
      have h2' : get (p + 2) = some (List.ofFn ω.1) := h2
      have ih := roundsOut_eq last get L (p + 2)
        (addRound acc r.1 (roundOf dg (bytesOf (get (p + 1))) r.2 (w.coins r.2 ω.1))) ω.2 fun j hj => by
          have := hget (j + 1) (by simpa using hj)
          rw [show p + 2 * (j + 1) = p + 2 + 2 * j by omega] at this
          exact this
      rw [show p + 2 + 2 * L.length = p + 2 * (r :: L).length by simp; omega] at ih
      show roundsOut dg w prover last L (p + 1 + 2) _ _ ω.2 = (readRounds dg w get L (p + 1 + 2) _, _)
      have h1' : get (p + 1) = replyTo prover (p + 1) (get p) := by simpa using h1
      have hb : bitsOf (get (p + 1 + 1)) = ω.1 := by rw [show p + 1 + 1 = p + 2 by omega, h2', bitsOf_ofFn]
      rw [Equiv.symm_apply_apply, ← h2', ← h1', hb]
      exact ih

variable (s : Setting) (w : Wire s.spec.mPts)

/-- The proof files the prover's last two replies decode to, the first at position `p` after `prev`. -/
def lastProofs (p : ℕ) (prev : Option Message) : Array ByteArray :=
  proofsOf s (bytesOf (replyTo prover p prev)) (bytesOf (replyTo prover (p + 1) (replyTo prover p prev)))

/-- **The prover as a strategy of the live table**, after the verifier's first message `first`: the root is its
reply to `first`, each round is its reply to the message before it, and the proof files are its last two replies. -/
def strategy (first : Message) : Strategy (liveTable dg s.spec.mPts (rounds s).length) :=
  ⟨bytesOf (say prover 2 [first]), fun pts =>
    roundsStrategy dg w prover (lastProofs prover s) _ pts (rounds s) 5
      (replyTo prover 4 (some (List.ofFn (w.point.symm pts)))) ([], [])⟩

/-- **The live coins as the coins of that play.** -/
def draws (first : Message) : Draws (liveTable dg s.spec.mPts (rounds s).length) (strategy dg prover s w first) (Live s) :=
  ⟨RoundCoins (rounds s), inferInstance, Equiv.prodCongr w.point (Equiv.refl _), fun pts =>
    roundsDraws dg w prover (lastProofs prover s) _ pts (rounds s) 5
      (replyTo prover 4 (some (List.ofFn (w.point.symm pts)))) ([], [])⟩

/-- **The session the messages `get` hold**: the root at position 2, the link points at 3, the rounds from 5 on,
and the proof files the two frames after the rounds decode to. -/
def sessionOut (get : ℕ → Option Message) : LiveOut s.spec.mPts :=
  ⟨bytesOf (get 2), w.point (bitsOf (get 3)), (readRounds dg w get (rounds s) 5 ([], [])).1,
    (readRounds dg w get (rounds s) 5 ([], [])).2,
    proofsOf s (bytesOf (get (5 + 2 * (rounds s).length))) (bytesOf (get (6 + 2 * (rounds s).length)))⟩

end Session

/-! ## An accepted run -/

section Accepted

/-- Each entry of a list read by a partial function that succeeds on all of it. -/
theorem mapM_get {α β : Type} {f : α → Option β} : ∀ {l : List α} {ys : List β}, l.mapM f = some ys →
    ∀ (i : ℕ) (hi : i < l.length), ∃ y, f l[i] = some y ∧ ys[i]? = some y
  | [], _, _, i, hi => absurd hi (Nat.not_lt_zero i)
  | a :: l, ys, h, i, hi => by
      rw [List.mapM_cons] at h
      cases ha : f a with
      | none => simp [ha] at h
      | some y =>
        cases hl : l.mapM f with
        | none => simp [ha, hl] at h
        | some zs =>
          have : ys = y :: zs := by simpa [ha, hl] using h.symm
          subst this
          cases i with
          | zero => exact ⟨y, ha, rfl⟩
          | succ i => simpa using mapM_get hl i (by simpa using hi)

variable (dg : ByteArray → ByteArray) {s : Setting} (w : Wire s.spec.mPts) {prover : Reply Ask} {first : Message}
  {ω : Live s}

/-- **An accepted run is the play.** If Core's run is accepted, every message arrived, `decision` accepted them, and
the outcome of the prover's play of the live table at the run's coins is the session those messages hold. -/
theorem accepts_out (hp : s.spec.points = 2) (hacc : accepts s prover first ω) :
    ∃ (h : History) (messages : List Message),
      (List.range s.turns.length).mapM (fun i => h[i]?.join) = some messages ∧
      (decision s messages).isOk = true ∧
      Draws.out _ _ (draws dg prover s w first) ω = sessionOut dg s w (fun i => h[i]?.join) := by
  obtain ⟨h, ran, one⟩ := hacc
  have ran' := ran
  unfold protocol argument at ran'
  have len : (interaction s.turns).length = s.turns.length := by simp [interaction, interactionFrom]
  rw [← len] at one
  obtain ⟨messages, arrived, ok⟩ := (verdict_one_of (live_follows s prover first ω) ran').mp one
  refine ⟨h, messages, arrived, ok, ?_⟩
  have some_ : ∀ i, i < s.turns.length → ∃ x, h[i]?.join = some x := fun i hi => by
    obtain ⟨x, hx, -⟩ := mapM_get arrived i (by simpa using hi)
    exact ⟨x, by simpa using hx⟩
  have hlen := turns_length hp
  have t1 : s.turns[1]? = some (.coins (8 * 320)) := by rw [turns_eq hp]; rfl
  have t2 : s.turns[2]? = some .reply := by rw [turns_eq hp]; rfl
  have t3 : s.turns[3]? = some (.coins (128 * (2 * s.spec.mPts))) := by rw [turns_eq hp]; rfl
  have t4 : s.turns[4]? = some .reply := by rw [turns_eq hp]; rfl
  obtain ⟨x1, e1⟩ := some_ 1 (by omega)
  obtain ⟨x2, e2⟩ := some_ 2 (by omega)
  obtain ⟨x3, e3⟩ := some_ 3 (by omega)
  obtain ⟨x4, e4⟩ := some_ 4 (by omega)
  have g1 : h[1]?.join = some first := by
    have c := entry_coins ran t1 e1
    rw [e1, ← c]; simp [coinAt]
  have g2 : h[2]?.join = say prover 2 [first] := by rw [entry_reply ran t2 e2, g1]; rfl
  have g3 : h[3]?.join = some (List.ofFn ω.1) := by
    have c := entry_coins ran t3 e3
    rw [e3, ← c]; simp [coinAt]
  have g4 : h[4]?.join = replyTo prover 4 h[3]?.join := entry_reply ran t4 e4
  have hrounds : ∀ j, j < (rounds s).length →
      h[4 + 2 * j + 1]?.join = replyTo prover (4 + 2 * j + 1) h[4 + 2 * j]?.join ∧
        h[4 + 2 * j + 2]?.join = RoundCoins.message (rounds s) ω.2 j := by
    intro j hj
    obtain ⟨tr, tc⟩ := turns_round hp hj
    obtain ⟨x, ex⟩ := some_ (5 + 2 * j) (by omega)
    obtain ⟨y, ey⟩ := some_ (6 + 2 * j) (by omega)
    rw [show 5 + 2 * j = 4 + 2 * j + 1 by omega] at tr ex
    rw [show 6 + 2 * j = 4 + 2 * j + 2 by omega] at tc ey
    refine ⟨entry_reply ran tr ex, ?_⟩
    have c := entry_coins ran tc ey
    rw [ey, ← c]
    have h6 : 6 ≤ 4 + 2 * j + 2 ∧ (4 + 2 * j + 2) % 2 = 0 := by omega
    simp only [coinAt, show ¬ (4 + 2 * j + 2 = 1) by omega, show ¬ (4 + 2 * j + 2 = 3) by omega, ↓reduceIte, h6, and_self,
      show (4 + 2 * j + 2 - 6) / 2 = j by omega]
  obtain ⟨ta, tb⟩ := turns_frames hp
  obtain ⟨xa, ea⟩ := some_ (5 + 2 * (rounds s).length) (by omega)
  obtain ⟨xb, eb⟩ := some_ (6 + 2 * (rounds s).length) (by omega)
  have fa : h[5 + 2 * (rounds s).length]?.join = replyTo prover (5 + 2 * (rounds s).length) h[4 + 2 * (rounds s).length]?.join := by
    rw [show 5 + 2 * (rounds s).length = 4 + 2 * (rounds s).length + 1 by omega] at ta ea ⊢
    exact entry_reply ran ta ea
  have fb : h[6 + 2 * (rounds s).length]?.join = replyTo prover (6 + 2 * (rounds s).length) h[5 + 2 * (rounds s).length]?.join := by
    rw [show 6 + 2 * (rounds s).length = 5 + 2 * (rounds s).length + 1 by omega] at tb eb ⊢
    exact entry_reply ran tb eb
  have ho : Draws.out _ _ (draws dg prover s w first) ω = _ :=
    roundsDraws_out dg w prover (lastProofs prover s) (bytesOf (say prover 2 [first])) (w.point ω.1) (rounds s) 5
      (replyTo prover 4 (some (List.ofFn (w.point.symm (w.point ω.1))))) ([], []) ω.2
  have e : roundsOut dg w prover (lastProofs prover s) (rounds s) 5 h[4]?.join ([], []) ω.2 = _ :=
    roundsOut_eq dg w prover (lastProofs prover s) (fun i => h[i]?.join) (rounds s) 4 ([], []) ω.2 hrounds
  rw [ho, Equiv.symm_apply_apply, ← g3, ← g4, e]
  simp only [sessionOut, lastProofs]
  rw [g2, show 4 + 2 * (rounds s).length + 1 = 5 + 2 * (rounds s).length by omega, ← fa,
    show 5 + 2 * (rounds s).length + 1 = 6 + 2 * (rounds s).length by omega, ← fb, g3, bitsOf_ofFn]

end Accepted

end FlockChain
