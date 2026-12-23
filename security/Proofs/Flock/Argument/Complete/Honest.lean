import Proofs.Flock.Argument.Complete.Outer
import Proofs.Flock.Argument.Complete.Frames
import Proofs.Flock.Argument.Run.Session
import Proofs.Flock.Argument.Run.Interact

/-!
# Core's run against the honest replies

`honestReply` keeps no state: at each position it reruns the pure session `FlockComplete.sessionS` on the coins
the earlier messages hold. This module reads Core's run against it as one run of that session at the run's coins.

* `PI.sim_congr`, `PI.sim_getElem?`, `sessionS_congr`, `sessionS_getElem?`: **the session is causal in its
  answers.** Its `n`-th send reads only the answers before it, and its whole run only the answers to its sends.
* `liveAnswers`: the answers the live coins give the session: the link points' bytes, then each round's.
* `Delivered`, `Ran`: what the plumbing needs of the session's run at those answers: it returns, it sent the link
  message and one body per round of `rounds s`, and the link message holds a root (`Delivered`); and both proof files
  fit their frames.
* `honestAt`: the message at each position of the honest run.
* `run_honest`: Core's run against the honest replies ends, and holds `honestAt` at every position.
* `accepts_honest_iff`: that run is accepted exactly when `decision` accepts those messages.
-/

set_option autoImplicit false

namespace FlockComplete

open Flock FlockDeploy

/-- **A program's run reads only the answers to its sends.** -/
theorem PI.sim_congr {α : Type} (H : Hash.Msg → Hash.Msg) : ∀ (x : PI α) (i : ℕ) (resp resp' : ℕ → Hash.Msg),
    (∀ k, i ≤ k → k < i + (x.sim H resp i).1.length → resp k = resp' k) → x.sim H resp i = x.sim H resp' i := by
  intro x
  induction x with
  | ret a => intros; rfl
  | query q k ih => intro i resp resp' h; exact ih (H q) i resp resp' h
  | ask m k ih =>
    intro i resp resp' h
    have h0 : resp i = resp' i := h i (Nat.le_refl i) (by simp [PI.sim])
    have e := ih (resp i) (i + 1) resp resp' fun k hk hk' =>
      h k (by omega) (by simp only [PI.sim, List.length_cons]; omega)
    simp only [PI.sim]
    rw [← h0, e]

/-- **A program's `n`-th send reads only the `n` answers before it.** -/
theorem PI.sim_getElem? {α : Type} (H : Hash.Msg → Hash.Msg) : ∀ (x : PI α) (i n : ℕ) (resp resp' : ℕ → Hash.Msg),
    (∀ k, i ≤ k → k < i + n → resp k = resp' k) → (x.sim H resp i).1[n]? = (x.sim H resp' i).1[n]? := by
  intro x
  induction x with
  | ret a => intros; rfl
  | query q k ih => intro i n resp resp' h; exact ih (H q) i n resp resp' h
  | ask m k ih =>
    intro i n resp resp' h
    cases n with
    | zero => simp [PI.sim]
    | succ n =>
      have h0 : resp i = resp' i := h i (Nat.le_refl i) (by omega)
      simp only [PI.sim, List.getElem?_cons_succ]
      rw [← h0]
      exact ih (resp i) (i + 1) n resp resp' fun k hk hk' => h k (by omega) (by omega)

/-- The pure session is the run of the honest program: its sends, each of tag `0`, and its result. -/
theorem sessionS_sim (H : Hash.Msg → Hash.Msg) (resp : ℕ → Hash.Msg) (spec : SessionSpec) (sts : Array Flock.Stmt)
    (w : Claims.Flock.Wit) (ω : Tape) :
    (sessionP asks Hashes.pi spec (tabsOf sts) (tracesOf sts w) ω).run.sim H resp 0 =
      ((sessionS H resp spec sts w ω).2.toList.map (List.cons 0), (sessionS H resp spec sts w ω).1) := by
  obtain ⟨bs, h1, h2⟩ := sessionP_sim H resp spec (tabsOf sts) (tracesOf sts w) ω #[]
  unfold sessionS
  rw [h2]
  simpa using h1

/-- **The pure session reads only the answers to its sends.** -/
theorem sessionS_congr (H : Hash.Msg → Hash.Msg) {A A' : ℕ → Hash.Msg} (spec : SessionSpec) (sts : Array Flock.Stmt)
    (w : Claims.Flock.Wit) (ω : Tape) (h : ∀ k, k < (sessionS H A spec sts w ω).2.size → A k = A' k) :
    sessionS H A spec sts w ω = sessionS H A' spec sts w ω := by
  have e := PI.sim_congr H (sessionP asks Hashes.pi spec (tabsOf sts) (tracesOf sts w) ω).run 0 A A' fun k _ hk =>
    h k (by rw [sessionS_sim] at hk; simpa using hk)
  rw [sessionS_sim, sessionS_sim] at e
  obtain ⟨e1, e2⟩ := Prod.mk.inj e
  have e3 := List.map_injective_iff.2 (List.cons_injective (a := (0 : UInt8))) e1
  exact Prod.ext e2 (Array.ext' e3)

/-- **The pure session's `n`-th send reads only the `n` answers before it.** -/
theorem sessionS_getElem? (H : Hash.Msg → Hash.Msg) {A A' : ℕ → Hash.Msg} (spec : SessionSpec) (sts : Array Flock.Stmt)
    (w : Claims.Flock.Wit) (ω : Tape) (n : ℕ) (h : ∀ k, k < n → A k = A' k) :
    (sessionS H A spec sts w ω).2[n]? = (sessionS H A' spec sts w ω).2[n]? := by
  have e := PI.sim_getElem? H (sessionP asks Hashes.pi spec (tabsOf sts) (tracesOf sts w) ω).run 0 n A A' fun k _ hk =>
    h k (by omega)
  rw [sessionS_sim, sessionS_sim] at e
  simp only [List.getElem?_map, Array.getElem?_toList] at e
  exact Option.map_injective (List.cons_injective (a := (0 : UInt8))) e

end FlockComplete

namespace FlockArgument

open Verity Verity.Flock.Argument FlockDeploy
open Rounds (Message History Protocol interact_entry)

/-! ## The honest run's messages -/

/-- **The answers the live coins give the session**: the link points' bytes, then the bytes of the coins after
each round of `rounds s`; empty past the last round. -/
def liveAnswers (s : Setting) (ω : Live s) : ℕ → Hash.Msg
  | 0 => Claims.toMsg (bytesOf (some (List.ofFn ω.1)))
  | j + 1 => Claims.toMsg (bytesOf (RoundCoins.message (rounds s) ω.2 j))

/-- The session's result and sends. -/
abbrev Session := Except String (String × Array ByteArray) × Array Hash.Msg

/-- The proof files a session returned, none where it failed. -/
def Session.proofs (run : Session) : Array ByteArray :=
  match run.1 with
  | .ok (_, proofs) => proofs
  | .error _ => #[]

/-- The root the session's link message holds. -/
def Session.root (run : Session) : Option ByteArray :=
  (run.2[0]?.bind fun body => linkOf (0 :: body)).bind fun link => link.1[0]?

/-- Repetition `r`'s proof file in its frame. -/
def Session.frame (s : Setting) (run : Session) (r : ℕ) : Option Message :=
  (Verity.Flock.encodeProof s.schedule.bound s.profile.files.tags.table r (run.proofs.getD r .empty)).map List.ofFn

/-- **What the honest session delivers**: it returns its record and proof files, it sent the link message and one
body per round of `rounds s`, and the link message holds a root. -/
structure Delivered (s : Setting) (run : Session) : Prop where
  ok : ∃ record proofs, run.1 = .ok (record, proofs)
  sends : run.2.size = 1 + (rounds s).length
  root : run.root.isSome = true

/-- **What the run's plumbing needs of the honest session**: what it delivers, and each proof file fits its frame,
which is a property of the setting's frame length and not of the session. -/
structure Ran (s : Setting) (run : Session) : Prop extends Delivered s run where
  frames : ∀ r, r < 2 → (run.frame s r).isSome = true

/-- **The message at each position of the honest run**, for the nonce and the session's run: the nonce, `first`,
the root, the link points, the link values (zeros), each round's body and coins, and the two proof frames. -/
def honestAt (s : Setting) (first : Message) (ω : Live s) (nonce : ByteArray) (run : Session) (i : ℕ) :
    Option Message :=
  if i % 2 = 0 then
    if i = 0 then some (ofBytes nonce)
    else if i = 2 then run.root.map ofBytes
    else if i = 4 then some (ofBytes ⟨Array.replicate (16 * s.spec.points) 0⟩)
    else if i = 6 + 2 * (rounds s).length then run.frame s 1
    else coinAt s first ω i
  else
    if i < 5 then coinAt s first ω i
    else if i = 5 + 2 * (rounds s).length then run.frame s 0
    else run.2[1 + (i - 5) / 2]?.map fun body => ofBytes (Claims.ofMsg body)

variable {s : Setting}

theorem rounds_length : (rounds s).length = 2 * s.schedule.plan.length := by
  simp [rounds]
  omega

theorem coinAt_round (first : Message) (ω : Live s) (j : ℕ) :
    coinAt s first ω (6 + 2 * j) = RoundCoins.message (rounds s) ω.2 j := by
  simp only [coinAt, show ¬ (6 + 2 * j = 1) by omega, show ¬ (6 + 2 * j = 3) by omega, ↓reduceIte,
    show 6 ≤ 6 + 2 * j ∧ (6 + 2 * j) % 2 = 0 by omega, and_self, show (6 + 2 * j - 6) / 2 = j by omega]

/-- The coins after a round of the list are that round's bits. -/
theorem message_ofFn : ∀ (L : List (Fin 2 × ℕ)) (ω : RoundCoins L) (j : ℕ) (hj : j < L.length),
    ∃ c : Fin (128 * L[j].2) → Bool, RoundCoins.message L ω j = some (List.ofFn c)
  | _ :: _, ω, 0, _ => ⟨ω.1, rfl⟩
  | _ :: L, ω, j + 1, hj => message_ofFn L ω.2 j (by simpa using hj)

theorem message_none : ∀ (L : List (Fin 2 × ℕ)) (ω : RoundCoins L) (j : ℕ), L.length ≤ j →
    RoundCoins.message L ω j = none
  | [], _, _, _ => rfl
  | _ :: _, _, 0, h => by simp at h
  | _ :: L, ω, j + 1, h => message_none L ω.2 j (by simpa using h)

/-- **Where the schedule has a reply.** -/
theorem reply_position (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts) {p : ℕ}
    (ht : s.schedule.turns[p]? = some .reply) :
    p = 0 ∨ p = 2 ∨ p = 4 ∨ (∃ j, j < (rounds s).length ∧ p = 5 + 2 * j) ∨ p = 5 + 2 * (rounds s).length ∨
      p = 6 + 2 * (rounds s).length := by
  have hlt : p < s.schedule.turns.length := (List.getElem?_eq_some_iff.1 ht).1
  rw [turns_length] at hlt
  by_cases h5 : p < 5
  · have e := turns_eq hp hw
    interval_cases p
    · exact .inl rfl
    · rw [e] at ht; cases ht
    · exact .inr (.inl rfl)
    · rw [e] at ht; cases ht
    · exact .inr (.inr (.inl rfl))
  · by_cases hN : p < 5 + 2 * (rounds s).length
    · by_cases hodd : p % 2 = 1
      · exact .inr (.inr (.inr (.inl ⟨(p - 5) / 2, by omega, by omega⟩)))
      · have hj : (p - 6) / 2 < (rounds s).length := by omega
        have := (turns_round hp hw hj).2
        rw [show 6 + 2 * ((p - 6) / 2) = p by omega, ht] at this
        cases this
    · omega

/-- **Where the schedule draws coins, and how many bits.** -/
theorem coins_position (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts) {p b : ℕ}
    (ht : s.schedule.turns[p]? = some (.coins b)) :
    (p = 1 ∧ b = 8 * 320 - 1) ∨ (p = 3 ∧ b = 128 * (2 * s.spec.mPts)) ∨
      ∃ j, ∃ hj : j < (rounds s).length, p = 6 + 2 * j ∧ b = 128 * ((rounds s)[j]).2 := by
  have hlt : p < s.schedule.turns.length := (List.getElem?_eq_some_iff.1 ht).1
  rw [turns_length] at hlt
  by_cases h5 : p < 5
  · have e := turns_eq hp hw
    interval_cases p
    · rw [e] at ht; cases ht
    · rw [e] at ht
      exact .inl ⟨rfl, by simpa using (Option.some.inj ht).symm⟩
    · rw [e] at ht; cases ht
    · rw [e] at ht
      refine .inr (.inl ⟨rfl, ?_⟩)
      have := Option.some.inj ht
      simp only [Turn.coins.injEq] at this
      exact this.symm
    · rw [e] at ht; cases ht
  · by_cases hN : p < 5 + 2 * (rounds s).length
    · by_cases hodd : p % 2 = 1
      · have hj : (p - 5) / 2 < (rounds s).length := by omega
        have := (turns_round hp hw hj).1
        rw [show 5 + 2 * ((p - 5) / 2) = p by omega, ht] at this
        cases this
      · have hj : (p - 6) / 2 < (rounds s).length := by omega
        have := (turns_round hp hw hj).2
        rw [show 6 + 2 * ((p - 6) / 2) = p by omega, ht] at this
        exact .inr (.inr ⟨(p - 6) / 2, hj, by omega, by simpa using Option.some.inj this⟩)
    · obtain ⟨ta, tb⟩ := turns_frames hp hw
      have : p = 5 + 2 * (rounds s).length ∨ p = 6 + 2 * (rounds s).length := by omega
      rcases this with rfl | rfl
      · rw [ta] at ht; cases ht
      · rw [tb] at ht; cases ht

section Run

variable {n : ByteArray} {run : Session} {first : Message} {ω : Live s}

/-- **Every position of the honest run holds a message**, where the session ran and `first` has its length. -/
theorem honestMsg_isSome (hran : Ran s run) {i : ℕ} (hi : i < s.schedule.turns.length) :
    ∃ x, honestAt s first ω n run i = some x := by
  rw [turns_length] at hi
  have hroot := hran.root
  have hf0 := hran.frames 0 (by omega)
  have hf1 := hran.frames 1 (by omega)
  unfold honestAt
  by_cases hev : i % 2 = 0
  · rw [ite_eq_left hev]
    by_cases h0 : i = 0
    · exact ⟨_, ite_eq_left h0⟩
    rw [ite_eq_right h0]
    by_cases h2 : i = 2
    · rw [ite_eq_left h2]
      exact Option.isSome_iff_exists.1 (by simpa using hroot)
    rw [ite_eq_right h2]
    by_cases h4 : i = 4
    · exact ⟨_, ite_eq_left h4⟩
    rw [ite_eq_right h4]
    by_cases hN : i = 6 + 2 * (rounds s).length
    · rw [ite_eq_left hN]
      exact Option.isSome_iff_exists.1 hf1
    rw [ite_eq_right hN, show i = 6 + 2 * ((i - 6) / 2) by omega, coinAt_round]
    obtain ⟨c, hc⟩ := message_ofFn (rounds s) ω.2 ((i - 6) / 2) (by omega)
    exact ⟨_, hc⟩
  · rw [ite_eq_right hev]
    by_cases h5 : i < 5
    · rw [ite_eq_left h5]
      have : i = 1 ∨ i = 3 := by omega
      rcases this with rfl | rfl
      · exact ⟨first, by simp [coinAt]⟩
      · exact ⟨List.ofFn ω.1, by simp [coinAt]⟩
    rw [ite_eq_right h5]
    by_cases hN : i = 5 + 2 * (rounds s).length
    · rw [ite_eq_left hN]
      exact Option.isSome_iff_exists.1 hf0
    rw [ite_eq_right hN]
    have hlt : 1 + (i - 5) / 2 < run.2.size := by rw [hran.sends]; omega
    exact ⟨_, by rw [Array.getElem?_eq_getElem hlt]; rfl⟩

/-- **A session program reads an answer only after its send**: its whole run reads only the answers to its sends, and
its `k`-th send only the `k` answers before it. -/
structure Causal (sess : (ℕ → Hash.Msg) → Session) : Prop where
  whole : ∀ A A', (∀ k, k < (sess A).2.size → A k = A' k) → sess A = sess A'
  sends : ∀ A A' (k : ℕ), (∀ j, j < k → A j = A' j) → (sess A).2[k]? = (sess A').2[k]?

variable {sess : (ℕ → Hash.Msg) → Session} {nonce : ByteArray}

/-- **The earlier messages hold the answers the session has had**: the answers `honestReply` reads off the
messages before position `p` are the live coins' answers, at every answer whose position is before `p`. -/
theorem answers_eq {xs : List Message} {p : ℕ}
    (hxs : ∀ j, j < p → xs[j]? = honestAt s first ω (FlockComplete.fitBytes 32 nonce) (sess (liveAnswers s ω)) j) (hp : p ≤ 6 + 2 * (rounds s).length) :
    ∀ k, (k = 0 → 3 < p) → (∀ j, k = j + 1 → 6 + 2 * j < p) → answers xs k = liveAnswers s ω k
  | 0, h0, _ => by
      show Claims.toMsg (bytesOf xs[3]?) = _
      rw [hxs 3 (h0 rfl)]
      simp [honestAt, coinAt, liveAnswers]
  | j + 1, _, h1 => by
      have hj := h1 j rfl
      show Claims.toMsg (bytesOf xs[6 + 2 * j]?) = _
      rw [hxs _ hj]
      unfold honestAt
      rw [ite_eq_left (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), coinAt_round]
      rfl

/-- **The honest reply at a reply's position is the honest run's message there**, to the honest run's earlier
messages. -/
theorem honestReplyWith_at (hcausal : Causal sess) (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts)
    (hran : Ran s (sess (liveAnswers s ω))) {xs : List Message} {p : ℕ} (r : Rounds.Round Ask)
    (ht : s.schedule.turns[p]? = some .reply) (hlen : xs.length = p)
    (hxs : ∀ j, j < p → xs[j]? = honestAt s first ω (FlockComplete.fitBytes 32 nonce) (sess (liveAnswers s ω)) j) :
    honestReplyWith sess s nonce p r xs = .ok (honestAt s first ω (FlockComplete.fitBytes 32 nonce) (sess (liveAnswers s ω)) p) := by
  have hN := rounds_length (s := s)
  have hans := answers_eq (first := first) hxs
  unfold honestReplyWith
  dsimp only
  congr 1
  rcases reply_position hp hw ht with rfl | rfl | rfl | ⟨j, hj, rfl⟩ | rfl | rfl
  · simp [honestAt]
  · have e := hcausal.sends (answers xs) (liveAnswers s ω) 0
      (fun k hk => absurd hk (Nat.not_lt_zero k))
    simp only [show ¬ (2 = 0) by omega, ↓reduceIte, e]
    simp [honestAt, Session.root]
  · simp [honestAt]
  · have e := hcausal.sends (answers xs) (liveAnswers s ω) (1 + j)
      (fun k hk => hans (by omega) k (fun _ => by omega) (fun j' hj' => by omega))
    rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega),
      show (5 + 2 * j - 5) / 2 = j by omega, e]
    unfold honestAt
    rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), show (5 + 2 * j - 5) / 2 = j by omega]
  · have e := hcausal.whole (liveAnswers s ω) (answers xs)
      (fun k hk => by
        have hk' : k < 1 + (rounds s).length := by
          have := hran.sends
          omega
        exact (hans (by omega) k (fun _ => by omega) (fun j' hj' => by omega)).symm)
    rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ← e,
      show 5 + 2 * (rounds s).length - (5 + 2 * (2 * s.schedule.plan.length)) = 0 by omega]
    unfold honestAt
    rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left rfl]
    obtain ⟨record, proofs, hok⟩ := hran.ok
    simp only [Session.frame, Session.proofs, hok]
  · have e := hcausal.whole (liveAnswers s ω) (answers xs)
      (fun k hk => by
        have hk' : k < 1 + (rounds s).length := by
          have := hran.sends
          omega
        exact (hans (by omega) k (fun _ => by omega) (fun j' hj' => by omega)).symm)
    rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ← e,
      show 6 + 2 * (rounds s).length - (5 + 2 * (2 * s.schedule.plan.length)) = 1 by omega]
    unfold honestAt
    rw [ite_eq_left (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left rfl]
    obtain ⟨record, proofs, hok⟩ := hran.ok
    simp only [Session.frame, Session.proofs, hok]

/-! ## The run -/

theorem respond_ok (first : Message) (ω : Live s) (r : Rounds.Round Ask) (xs : List Message) :
    ∃ o, r.respond (provide s first ω) xs = .ok o := by
  obtain ⟨party, deps, input, f, out⟩ := r
  cases input with
  | none => exact ⟨_, rfl⟩
  | ask request => cases request <;> exact ⟨_, rfl⟩
  | whenActive request active =>
      unfold Rounds.Round.respond
      cases request <;> by_cases h : active xs <;> simp [h, provide] <;> exact ⟨_, rfl⟩

theorem fold_ok {reply : Rounds.Reply Ask} (hr : ∀ i r xs, ∃ o, reply i r xs = .ok o) :
    ∀ (g : Protocol Ask) (h : History), ∃ m, g.foldlM (Protocol.step reply) h = .ok m
  | [], h => ⟨h, rfl⟩
  | r :: g, h => by
      rw [List.foldlM_cons]
      have : ∃ x, Protocol.step reply h r = .ok x := by
        unfold Protocol.step Rounds.Round.dispatch
        cases r.dependencies.mapM (fun i => h[i]?.join) with
        | none => exact ⟨_, rfl⟩
        | some xs =>
          obtain ⟨o, ho⟩ := hr h.size r xs
          exact ⟨h.push o, by simp [ho]⟩
      obtain ⟨x, hx⟩ := this
      rw [hx]
      exact fold_ok hr g x

/-- **Core's run against a prover that never throws ends.** -/
theorem runAtWith_ok (o : Ops) (prover : Rounds.Reply Ask) (hprover : ∀ i r xs, ∃ o, prover i r xs = .ok o) (first : Message)
    (ω : Live s) : ∃ h, runAtWith o s first prover ω = .ok h := by
  have hv : (protocolWith o s).valid = true := argument_valid
  have hr : ∀ i r xs, ∃ o, live s prover first ω i r xs = .ok o := fun i r xs => by
    unfold live
    split
    · exact respond_ok first ω r xs
    · exact hprover i r xs
  obtain ⟨m, hm⟩ := fold_ok hr (protocolWith o s) #[]
  refine ⟨m, ?_⟩
  unfold runAtWith Protocol.interact
  simp only [hv, ↓reduceIte, hm]

/-- The honest run's earlier messages, as the list a reply reads. -/
def msgsBefore (sess : (ℕ → Hash.Msg) → Session) (s : Setting) (nonce : ByteArray) (first : Message)
    (ω : Live s) (k : ℕ) : List Message :=
  (List.range k).map fun i => (honestAt s first ω (FlockComplete.fitBytes 32 nonce) (sess (liveAnswers s ω)) i).getD []

/-- **A prover sends the messages of a session's run**: it never throws, and at a reply's position, on the run's own
earlier messages, it answers the run's message there. What it does on any other history is not asked. -/
structure Sends (s : Setting) (first : Message) (ω : Live s) (n : ByteArray) (run : Session)
    (prover : Rounds.Reply Ask) : Prop where
  total : ∀ i r xs, ∃ o, prover i r xs = .ok o
  at_ : ∀ {p : ℕ} {xs : List Message} (r : Rounds.Round Ask), s.schedule.turns[p]? = some .reply → xs.length = p →
    (∀ j, j < p → xs[j]? = honestAt s first ω n run j) → prover p r xs = .ok (honestAt s first ω n run p)

/-- A causal session's replies send its run's messages. -/
theorem sends_honest (hcausal : Causal sess) (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts)
    (hran : Ran s (sess (liveAnswers s ω))) :
    Sends s first ω (FlockComplete.fitBytes 32 nonce) (sess (liveAnswers s ω)) (honestReplyWith sess s nonce) where
  total _ _ _ := ⟨_, rfl⟩
  at_ r ht hlen hxs := honestReplyWith_at hcausal hp hw hran r ht hlen hxs

variable {prover : Rounds.Reply Ask}

/-- **Core's run against a prover that sends the honest messages holds the honest messages**, where the session ran and `first` has
the length of its turn. -/
theorem run_entries (o : Ops) (hP : Sends s first ω (FlockComplete.fitBytes 32 nonce) (sess (liveAnswers s ω)) prover) (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts)
    (hfirst : first.length = 8 * 320 - 1) (hran : Ran s (sess (liveAnswers s ω))) {h : History}
    (ran : runAtWith o s first prover ω = .ok h) :
    ∀ k, k ≤ s.schedule.turns.length → ∀ i, i < k → h[i]?.join = honestAt s first ω (FlockComplete.fitBytes 32 nonce) (sess (liveAnswers s ω)) i := by
  intro k
  induction k with
  | zero => intro _ i hi; omega
  | succ k ih =>
    intro hk i hi
    have ih' := ih (by omega)
    by_cases hik : i < k
    · exact ih' i hik
    obtain rfl : i = k := by omega
    have hsome : ∀ j, j < i → honestAt s first ω (FlockComplete.fitBytes 32 nonce) (sess (liveAnswers s ω)) j = some ((honestAt s first ω (FlockComplete.fitBytes 32 nonce) (sess (liveAnswers s ω)) j).getD []) :=
      fun j hj => by
        obtain ⟨x, hx⟩ := honestMsg_isSome (first := first) hran (show j < s.schedule.turns.length by omega)
        rw [hx]
        rfl
    have hbefore : ∀ j, j < i → (msgsBefore sess s nonce first ω i)[j]? = honestAt s first ω (FlockComplete.fitBytes 32 nonce) (sess (liveAnswers s ω)) j :=
      fun j hj => by
        unfold msgsBefore
        rw [List.getElem?_map, List.getElem?_range hj, Option.map_some, ← hsome j hj]
    obtain ⟨turn, hturn⟩ : ∃ turn, s.schedule.turns[i]? = some turn :=
      ⟨_, List.getElem?_eq_getElem (show i < s.schedule.turns.length by omega)⟩
    obtain ⟨x, sent, at_⟩ := interact_entry ran (argument_getElem? hturn)
    rw [at_, Option.join_some]
    unfold Rounds.Round.dispatch at sent
    cases turn with
    | reply =>
      have hd : (Turn.reply.round [] 0 i : Rounds.Round Ask).dependencies = List.range i := by
        simp [Turn.round, List.range_eq_range']
      have hread : (Turn.reply.round [] 0 i : Rounds.Round Ask).dependencies.mapM
          (fun j => if j < i then h[j]?.join else none) = some (msgsBefore sess s nonce first ω i) := by
        rw [hd]
        exact mapM_some _ fun j hj => by
          have hj' := List.mem_range.1 hj
          rw [ite_eq_left hj', ih' j hj', ← hsome j hj']
      rw [hread] at sent
      have hl : live s prover first ω i (Turn.reply.round [] 0 i) (msgsBefore sess s nonce first ω i) =
          prover i (Turn.reply.round [] 0 i) (msgsBefore sess s nonce first ω i) :=
        ite_eq_right (by show ¬ ("prover" = "verifier"); decide)
      have := hP.at_ (Turn.reply.round [] 0 i) hturn
        (by simp [msgsBefore]) hbefore
      exact (Except.ok.inj ((hl.symm.trans sent).symm.trans this))
    | coins b =>
      have hpos : 0 < i := by
        rcases coins_position hp hw hturn with ⟨rfl, -⟩ | ⟨rfl, -⟩ | ⟨j, -, rfl, -⟩ <;> omega
      have hread : ((Turn.coins b).round [] 0 i : Rounds.Round Ask).dependencies.mapM
          (fun j => if j < i then h[j]?.join else none) = some [(honestAt s first ω (FlockComplete.fitBytes 32 nonce) (sess (liveAnswers s ω)) (i - 1)).getD []] := by
        have hd : ((Turn.coins b).round [] 0 i : Rounds.Round Ask).dependencies = [i - 1] := by
          obtain ⟨i', rfl⟩ : ∃ i', i = i' + 1 := ⟨i - 1, by omega⟩
          simp [Turn.round, before]
        rw [hd]
        simp only [List.mapM_cons, List.mapM_nil, ite_eq_left (show i - 1 < i by omega), ih' (i - 1) (by omega)]
        rw [hsome (i - 1) (by omega)]
        rfl
      rw [hread] at sent
      have hl : live s prover first ω i ((Turn.coins b).round [] 0 i)
          [(honestAt s first ω (FlockComplete.fitBytes 32 nonce) (sess (liveAnswers s ω)) (i - 1)).getD []] =
          .ok ((coinAt s first ω (0 + i)).bind fun c => if c.length = b then some c else none) := rfl
      have hx := Except.ok.inj (hl.symm.trans sent)
      rw [Nat.zero_add] at hx
      rw [← hx]
      rcases coins_position hp hw hturn with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨j, hj, rfl, rfl⟩
      · simp [honestAt, coinAt, hfirst]
      · simp [honestAt, coinAt]
      · obtain ⟨c, hc⟩ := message_ofFn (rounds s) ω.2 j hj
        unfold honestAt
        rw [ite_eq_left (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
          coinAt_round, hc]
        simp

/-- **The honest run's messages**, in order. -/
def msgsOf (sess : (ℕ → Hash.Msg) → Session) (s : Setting) (nonce : ByteArray) (first : Message)
    (ω : Live s) : List Message :=
  msgsBefore sess s nonce first ω s.schedule.turns.length

/-- **Core's run against a prover that sends a session's messages is accepted exactly when the profile's decision accepts its
messages**,
where the session ran and `first` has the length of its turn. -/
theorem acceptsWith_sends_iff (o : Ops) (hP : Sends s first ω (FlockComplete.fitBytes 32 nonce) (sess (liveAnswers s ω)) prover) (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts)
    (hfirst : first.length = 8 * 320 - 1) (hran : Ran s (sess (liveAnswers s ω))) :
    acceptsWith o s prover first ω ↔ (decisionWith o s (msgsOf sess s nonce first ω)).isOk = true := by
  obtain ⟨h, ran⟩ := runAtWith_ok o prover hP.total first ω
  have hent := run_entries o hP hp hw hfirst hran ran s.schedule.turns.length (Nat.le_refl _)
  have harr : (List.range s.schedule.turns.length).mapM (fun i => h[i]?.join) =
      some (msgsOf sess s nonce first ω) :=
    mapM_some _ fun j hj => by
      have hj' := List.mem_range.1 hj
      obtain ⟨x, hx⟩ := honestMsg_isSome (first := first) hran hj'
      rw [hent j hj', hx]
      rfl
  have ran' := ran
  unfold runAtWith protocolWith argument at ran'
  have len : (interaction s.schedule.turns).length = s.schedule.turns.length := by
    simp [interaction, interactionFrom]
  have hone := Rounds.verdict_one_of (live_follows s prover first ω) ran'
  rw [len, harr] at hone
  constructor
  · rintro ⟨h', ran'', one⟩
    obtain rfl : h' = h := Except.ok.inj (ran''.symm.trans ran)
    obtain ⟨ms, hms, hok⟩ := hone.1 one
    obtain rfl := Option.some.inj hms
    exact hok
  · intro hok
    exact ⟨h, ran, hone.2 ⟨_, rfl, hok⟩⟩

/-- **Core's run against a causal session's replies is accepted exactly when the profile's decision accepts its
messages** (`acceptsWith_sends_iff`). -/
theorem acceptsWith_honest_iff (o : Ops) (hcausal : Causal sess) (hp : s.schedule.points = 2)
    (hw : s.schedule.mPts = s.spec.mPts) (hfirst : first.length = 8 * 320 - 1)
    (hran : Ran s (sess (liveAnswers s ω))) :
    acceptsWith o s (honestReplyWith sess s nonce) first ω ↔
      (decisionWith o s (msgsOf sess s nonce first ω)).isOk = true :=
  acceptsWith_sends_iff o (sends_honest hcausal hp hw hran) hp hw hfirst hran

end Run

/-! ## The plain session's run -/

section Plain

variable {H : Hash.Msg → Hash.Msg} {t : _root_.Flock.Stmt} {w : Claims.Flock.Wit} {ρ : ByteArray × FlockComplete.Tape}
  {first : Message} {ω : Live s}

/-- **The honest session at the run's coins.** -/
def honestSession (H : Hash.Msg → Hash.Msg) (s : Setting) (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit)
    (ρ : ByteArray × FlockComplete.Tape) (ω : Live s) : Session :=
  FlockComplete.sessionS H (liveAnswers s ω) s.spec #[t] w ρ.2

/-- The honest run's message at a position. -/
abbrev honestMsg (H : Hash.Msg → Hash.Msg) (s : Setting) (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit)
    (ρ : ByteArray × FlockComplete.Tape) (first : Message) (ω : Live s) (i : ℕ) : Option Message :=
  honestAt s first ω (FlockComplete.fitBytes 32 ρ.1) (honestSession H s t w ρ ω) i

/-- **A session that is a program's run is causal**: its sends are the program's, each of tag `0`, and its result the
program's. -/
theorem causal_of_sim {α : Type} {x : FlockComplete.PI α} (H : Hash.Msg → Hash.Msg)
    {sess : (ℕ → Hash.Msg) → Except String (String × Array ByteArray) × Array Hash.Msg}
    {g : α → Except String (String × Array ByteArray)}
    (h : ∀ A, ((sess A).2.toList.map (List.cons (0 : UInt8)), (sess A).1) =
      ((x.sim H A 0).1, g (x.sim H A 0).2)) : Causal sess where
  whole A A' hA := by
    have h1 := h A
    have h2 := h A'
    have e := FlockComplete.PI.sim_congr H x 0 A A' fun k _ hk => hA k (by
      have := congrArg (fun p => p.1.length) h1
      simp only [List.length_map, Array.length_toList] at this
      omega)
    rw [e] at h1
    obtain ⟨e1, e2⟩ := Prod.mk.inj (h1.trans h2.symm)
    exact Prod.ext e2 (Array.ext' (List.map_injective_iff.2 (List.cons_injective (a := (0 : UInt8))) e1))
  sends A A' k hA := by
    have e := FlockComplete.PI.sim_getElem? H x 0 k A A' fun j _ hj => hA j (by omega)
    rw [← congrArg Prod.fst (h A), ← congrArg Prod.fst (h A')] at e
    simp only [List.getElem?_map, Array.getElem?_toList] at e
    exact Option.map_injective (List.cons_injective (a := (0 : UInt8))) e

/-- The plain session is causal. -/
theorem causal_plain (H : Hash.Msg → Hash.Msg) (s : Setting) (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit)
    (ω : FlockComplete.Tape) : Causal fun A => FlockComplete.sessionS H A s.spec #[t] w ω where
  whole _ _ h := FlockComplete.sessionS_congr H s.spec #[t] w ω h
  sends _ _ k h := FlockComplete.sessionS_getElem? H s.spec #[t] w ω k h

/-- **The honest run's messages**, in order. -/
def honestMessages (H : Hash.Msg → Hash.Msg) (s : Setting) (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit)
    (ρ : ByteArray × FlockComplete.Tape) (first : Message) (ω : Live s) : List Message :=
  msgsOf (fun A => FlockComplete.sessionS H A s.spec #[t] w ρ.2) s ρ.1 first ω

/-- **Core's run against the honest replies is accepted exactly when `decision` accepts the honest messages**,
where the session ran and `first` has the length of its turn. -/
theorem accepts_honest_iff (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts)
    (hfirst : first.length = 8 * 320 - 1) (hran : Ran s (honestSession H s t w ρ ω)) :
    accepts s (honestReply H s t w ρ) first ω ↔ (decision s (honestMessages H s t w ρ first ω)).isOk = true := by
  have h := acceptsWith_honest_iff (first := first) (ω := ω) (nonce := ρ.1) Verity.Flock.Plain.ops
    (causal_plain H s t w ρ.2) hp hw hfirst hran
  rw [accepts_eq_with, honestReply_eq_with, Verity.Flock.Argument.decision_eq]
  exact h

end Plain

end FlockArgument
