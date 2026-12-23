import Proofs.Flock.Argument.Complete.Honest

/-!
# The verdict on the honest run

`decision` on the honest run's messages is `Plain.verify` on the record written from their bytes and the two proof
files the session returned: every honest message is whole bytes, and each frame decodes to the file it was built
from (`decodeProof_frame`).

* `honestByte`, `honestBytes`: the bytes of the honest run's messages, by position; position 1 is `first` with
  the key's last bit, zero.
* `Session.files`: the two proof files the session returned.
* `decision_honest`: `decision` on the honest messages is `record` then `Plain.verify`, on those.
* `accepts_honest_verify`: Core's run against the honest replies is accepted exactly when the record is written
  and `Plain.verify` accepts it.
-/

set_option autoImplicit false

namespace FlockArgument

open Verity Verity.Flock Verity.Flock.Argument
open Rounds (Message)

/-! ## Messages that are whole bytes -/

theorem toBytes_ofFn {n : ℕ} (c : Fin n → Bool) (h : n % 8 = 0) : toBytes (List.ofFn c) = some (bytesOfBits c) := by
  have hsz : (List.ofFn c).toArray.size = n := by simp
  unfold toBytes
  dsimp only
  rw [ite_eq_left (by rw [hsz]; exact h)]
  congr 1
  have e : (fun i : Fin (List.ofFn c).toArray.size => (List.ofFn c).toArray[i]) = fun i => c (Fin.cast hsz i) := by
    funext i
    simp only [Fin.getElem_fin, List.getElem_toArray, List.getElem_ofFn]
    rfl
  rw [e]
  exact bytesOfBits_cast hsz c

theorem toBytes_ofBytes (b : ByteArray) : toBytes (ofBytes b) = some b := by
  unfold ofBytes
  rw [toBytes_ofFn _ (by omega), bytesOfBits_bitsOfBytes]

theorem toBytes_some {m : Message} (h : m.length % 8 = 0) : ∃ B, toBytes m = some B := by
  unfold toBytes
  simp [h]

theorem bytesOf_some {m : Message} {B : ByteArray} (h : toBytes m = some B) : bytesOf (some m) = B := by
  simp [bytesOf, h]

theorem ofBytes_length (b : ByteArray) : (ofBytes b).length = 8 * b.size := by simp [ofBytes]

/-- A list read whole, entry by entry. -/
theorem mapM_of_getElem? {α β : Type} (f : α → Option β) : ∀ (l : List α) (r : List β), l.length = r.length →
    (∀ (i : ℕ) (a : α), l[i]? = some a → ∃ b, r[i]? = some b ∧ f a = some b) → l.mapM f = some r
  | [], [], _, _ => rfl
  | [], _ :: _, h, _ => by simp at h
  | _ :: _, [], h, _ => by simp at h
  | a :: l, b :: r, hlen, h => by
      obtain ⟨b', hb', hfa⟩ := h 0 a rfl
      obtain rfl : b = b' := by simpa using hb'
      have ih := mapM_of_getElem? f l r (by simpa using hlen) fun i x hx => by simpa using h (i + 1) x (by simpa using hx)
      rw [List.mapM_cons, hfa, ih]
      rfl

variable {s : Setting} {n : ByteArray} {run : Session} {first : Message} {ω : Live s}

/-- **Every honest message but `first` is whole bytes.** -/
theorem honestMsg_whole {i : ℕ} (hi : i < s.schedule.turns.length) (h1 : i ≠ 1) {x : Message}
    (hx : honestAt s first ω n run i = some x) : x.length % 8 = 0 := by
  rw [turns_length] at hi
  have hframe : ∀ r, Session.frame s run r = some x → x.length % 8 = 0 := fun r hr => by
    obtain ⟨f, -, rfl⟩ := Option.map_eq_some_iff.1 hr
    rw [List.length_ofFn]
    omega
  unfold honestAt at hx
  by_cases hev : i % 2 = 0
  · rw [ite_eq_left hev] at hx
    by_cases h0 : i = 0
    · rw [ite_eq_left h0] at hx
      obtain rfl := Option.some.inj hx
      rw [ofBytes_length]; omega
    rw [ite_eq_right h0] at hx
    by_cases h2 : i = 2
    · rw [ite_eq_left h2] at hx
      obtain ⟨b, -, rfl⟩ := Option.map_eq_some_iff.1 hx
      rw [ofBytes_length]; omega
    rw [ite_eq_right h2] at hx
    by_cases h4 : i = 4
    · rw [ite_eq_left h4] at hx
      obtain rfl := Option.some.inj hx
      rw [ofBytes_length]; omega
    rw [ite_eq_right h4] at hx
    by_cases hN : i = 6 + 2 * (rounds s).length
    · rw [ite_eq_left hN] at hx
      exact hframe 1 hx
    rw [ite_eq_right hN, show i = 6 + 2 * ((i - 6) / 2) by omega, coinAt_round] at hx
    obtain ⟨c, hc⟩ := message_ofFn (rounds s) ω.2 ((i - 6) / 2) (by omega)
    rw [hc] at hx
    obtain rfl := Option.some.inj hx
    rw [List.length_ofFn]; omega
  · rw [ite_eq_right hev] at hx
    by_cases h5 : i < 5
    · rw [ite_eq_left h5] at hx
      obtain rfl : i = 3 := by omega
      have : coinAt s first ω 3 = some (List.ofFn ω.1) := by simp [coinAt]
      rw [this] at hx
      obtain rfl := Option.some.inj hx
      rw [List.length_ofFn]; omega
    rw [ite_eq_right h5] at hx
    by_cases hN : i = 5 + 2 * (rounds s).length
    · rw [ite_eq_left hN] at hx
      exact hframe 0 hx
    rw [ite_eq_right hN] at hx
    obtain ⟨b, -, rfl⟩ := Option.map_eq_some_iff.1 hx
    rw [ofBytes_length]; omega

/-! ## The bytes of the honest run -/

/-- **The bytes of the message at a position** of the run of a session `run`, at the nonce `n`; position 1 is `first`
with the key's last bit. -/
def runByte (s : Setting) (first : Message) (ω : Live s) (n : ByteArray) (run : Session) (i : ℕ) : ByteArray :=
  bytesOf (if i = 1 then some (first ++ [false]) else honestAt s first ω n run i)

/-- **The bytes of the run's messages**, in order. -/
def runBytes (s : Setting) (first : Message) (ω : Live s) (n : ByteArray) (run : Session) : Array ByteArray :=
  ((List.range s.schedule.turns.length).map (runByte s first ω n run)).toArray

/-- The run's messages, in order. -/
def runMsgs (s : Setting) (first : Message) (ω : Live s) (n : ByteArray) (run : Session) : List Message :=
  (List.range s.schedule.turns.length).map fun i => (honestAt s first ω n run i).getD []

theorem runBytes_getD {i : ℕ} (hi : i < s.schedule.turns.length) :
    (runBytes s first ω n run).getD i .empty = runByte s first ω n run i := by
  simp [runBytes, Array.getD, hi]

/-- The two proof files the session returned. -/
def Session.files (run : Session) : Array ByteArray := #[run.proofs.getD 0 .empty, run.proofs.getD 1 .empty]

/-- **The honest messages are whole bytes**: `bytes` reads them as `honestBytes`. -/
theorem bytes_run (hfirst : first.length = 8 * 320 - 1) (hran : Ran s run) :
    bytes (runMsgs s first ω n run) = some (runBytes s first ω n run).toList := by
  unfold bytes runBytes
  refine mapM_of_getElem? _ _ _ (by simp [runMsgs]) fun i a ha => ?_
  rw [List.getElem?_modify] at ha
  have hi : i < s.schedule.turns.length := by
    by_contra hge
    have : (runMsgs s first ω n run)[i]? = none :=
      List.getElem?_eq_none (by simp [runMsgs]; omega)
    rw [this] at ha
    simp at ha
  obtain ⟨x, hx⟩ := honestMsg_isSome (first := first) hran hi
  have hL : (runMsgs s first ω n run)[i]? = some x := by
    unfold runMsgs
    rw [List.getElem?_map, List.getElem?_range hi, Option.map_some, hx]
    rfl
  rw [hL] at ha
  refine ⟨runByte s first ω n run i, by simp [hi], ?_⟩
  unfold runByte
  by_cases h1 : i = 1
  · subst h1
    rw [ite_eq_left rfl]
    obtain rfl : x ++ [false] = a := by simpa using ha
    have hx1 : x = first := by
      have : honestAt s first ω n run 1 = some first := by simp [honestAt, coinAt]
      exact (Option.some.inj (hx.symm.trans this))
    subst hx1
    obtain ⟨B, hB⟩ := toBytes_some (m := x ++ [false]) (by rw [List.length_append, hfirst]; rfl)
    rw [hB, bytesOf_some hB]
  · rw [ite_eq_right h1, hx]
    obtain rfl : x = a := by simpa [show ¬ (1 = i) from fun h => h1 h.symm] using ha
    obtain ⟨B, hB⟩ := toBytes_some (honestMsg_whole hi h1 hx)
    rw [hB, bytesOf_some hB]

/-! ## The decision -/

theorem decodeProof_congr (bound : ℕ) (table : String) (rep : ℕ) (m m' : Bits (8 * bound))
    (h : bytesOfBits m = bytesOfBits m') : decodeProof bound table rep m = decodeProof bound table rep m' := by
  unfold decodeProof
  rw [h]

/-- **`decision` after its frames decode**: `record`, then the profile's verifier, on the decoded files. -/
theorem decisionWith_eq (o : Ops) {messages : List Message} {m : List ByteArray} (hm : bytes messages = some m)
    {proofs : Array ByteArray}
    (hsz : 8 * (m.toArray.getD (s.schedule.place 2 0) .empty).size = 8 * s.schedule.bound ∧
      8 * (m.toArray.getD (s.schedule.place 2 0 + 1) .empty).size = 8 * s.schedule.bound)
    (hdec : Plain.decode s.profile (bitsOfBytes (m.toArray.getD (s.schedule.place 2 0) .empty) ∘ Fin.cast hsz.1.symm,
      bitsOfBytes (m.toArray.getD (s.schedule.place 2 0 + 1) .empty) ∘ Fin.cast hsz.2.symm) = .ok proofs) :
    decisionWith o s messages =
      (record s m.toArray proofs >>= fun text => o.verify s.profile s.sample text proofs) := by
  unfold decisionWith
  simp only [hm]
  rw [dite_eq_left hsz, hdec]
  rfl

/-- A frame's bytes: the session's file in its frame, of the schedule's length, which decodes to the file. -/
theorem frame_decodes (hran : Ran s run) {r : ℕ} (hr : r < 2)
    (h : 8 * (bytesOf (Session.frame s run r)).size = 8 * s.schedule.bound) :
    decodeProof s.schedule.bound s.profile.files.tags.table r
      (bitsOfBytes (bytesOf (Session.frame s run r)) ∘ Fin.cast h.symm) =
        .ok (run.proofs.getD r .empty) := by
  obtain ⟨f, hf⟩ := Option.isSome_iff_exists.1 (hran.frames r hr)
  obtain ⟨g, hg, rfl⟩ := Option.map_eq_some_iff.1 hf
  have hb : bytesOf (Session.frame s run r) = bytesOfBits g := by
    rw [hf]
    exact bytesOf_some (toBytes_ofFn g (by omega))
  rw [decodeProof_congr _ _ _ _ g ?_]
  · exact decodeProof_frame _ _ _ _ g hg
  · show bytesOfBits (fun i => bitsOfBytes (bytesOf (Session.frame s run r))
      (Fin.cast h.symm i)) = _
    rw [bytesOfBits_cast, bytesOfBits_bitsOfBytes, hb]

theorem frame_size (hran : Ran s run) {r : ℕ} (hr : r < 2) :
    8 * (bytesOf (Session.frame s run r)).size = 8 * s.schedule.bound := by
  obtain ⟨f, hf⟩ := Option.isSome_iff_exists.1 (hran.frames r hr)
  obtain ⟨g, -, rfl⟩ := Option.map_eq_some_iff.1 hf
  rw [hf, bytesOf_some (toBytes_ofFn g (by omega)), bytesOfBits_size]
  omega

theorem place_frames : s.schedule.place 2 0 = 5 + 2 * (rounds s).length := by
  rw [rounds_length]
  simp [Schedule.place]

/-- **`decision` on the honest messages** is the record written from their bytes, then the profile's verifier, on the two
proof files the session returned. -/
theorem decisionWith_run (o : Ops) (hfirst : first.length = 8 * 320 - 1) (hran : Ran s run) :
    decisionWith o s (runMsgs s first ω n run) =
      (record s (runBytes s first ω n run) run.files >>= fun text =>
        o.verify s.profile s.sample text run.files) := by
  have hlen := turns_length (s := s)
  have ha : (runBytes s first ω n run).getD (s.schedule.place 2 0) .empty =
      bytesOf (Session.frame s run 0) := by
    rw [runBytes_getD (by rw [place_frames]; omega), place_frames]
    unfold runByte honestAt
    rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left rfl]
  have hb : (runBytes s first ω n run).getD (s.schedule.place 2 0 + 1) .empty =
      bytesOf (Session.frame s run 1) := by
    rw [runBytes_getD (by rw [place_frames]; omega), place_frames]
    unfold runByte honestAt
    rw [ite_eq_right (by omega), ite_eq_left (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_left (by omega)]
  have hsz : 8 * ((runBytes s first ω n run).toList.toArray.getD (s.schedule.place 2 0) .empty).size =
        8 * s.schedule.bound ∧
      8 * ((runBytes s first ω n run).toList.toArray.getD (s.schedule.place 2 0 + 1) .empty).size =
        8 * s.schedule.bound := by
    rw [Array.toArray_toList, ha, hb]
    exact ⟨frame_size hran (by omega), frame_size hran (by omega)⟩
  have h := decisionWith_eq o (bytes_run hfirst hran) hsz (proofs := run.files) (by
    have key : ∀ (a b : ByteArray) (ea : a = bytesOf (Session.frame s run 0))
        (eb : b = bytesOf (Session.frame s run 1))
        (hs : 8 * a.size = 8 * s.schedule.bound ∧ 8 * b.size = 8 * s.schedule.bound),
        Plain.decode s.profile (bitsOfBytes a ∘ Fin.cast hs.1.symm, bitsOfBytes b ∘ Fin.cast hs.2.symm) =
          .ok run.files := by
      rintro a b rfl rfl hs
      unfold Plain.decode
      simp only [frame_decodes hran (show 0 < 2 by omega) hs.1, frame_decodes hran (show 1 < 2 by omega) hs.2]
      rfl
    exact key _ _ (by rw [Array.toArray_toList, ha]) (by rw [Array.toArray_toList, hb]) hsz)
  rw [h, Array.toArray_toList]

/-- **Core's run against a prover that sends a session's messages is accepted exactly when the record is written and the profile's verifier
accepts it**, on the run's bytes and the session's two proof files: where the session ran (`Ran`), and
`first` has the length of its turn. -/
theorem acceptsWith_sends_verify (o : Ops) {sess : (ℕ → Hash.Msg) → Session} {nonce : ByteArray}
    {prover : Rounds.Reply Ask} (hP : Sends s first ω (FlockComplete.fitBytes 32 nonce) (sess (liveAnswers s ω)) prover)
    (hp : s.schedule.points = 2)
    (hw : s.schedule.mPts = s.spec.mPts) (hfirst : first.length = 8 * 320 - 1) (hran : Ran s (sess (liveAnswers s ω))) :
    acceptsWith o s prover first ω ↔
      ∃ text, record s (runBytes s first ω (FlockComplete.fitBytes 32 nonce) (sess (liveAnswers s ω)))
          (sess (liveAnswers s ω)).files = .ok text ∧
        o.verify s.profile s.sample text (sess (liveAnswers s ω)).files = .ok () := by
  have hd := decisionWith_run (first := first) (ω := ω) (n := FlockComplete.fitBytes 32 nonce) o hfirst hran
  rw [acceptsWith_sends_iff o hP hp hw hfirst hran]
  change (decisionWith o s (runMsgs s first ω _ _)).isOk = true ↔ _
  rw [hd]
  generalize sess (liveAnswers s ω) = run
  cases hrec : record s (runBytes s first ω (FlockComplete.fitBytes 32 nonce) run) run.files with
  | error e => simp [bind, Except.bind, Except.isOk, Except.toBool]
  | ok text =>
    show (o.verify s.profile s.sample text run.files).isOk = true ↔ _
    cases hv : o.verify s.profile s.sample text run.files with
    | error e => simp [Except.isOk, Except.toBool, hv]
    | ok u => simp [Except.isOk, Except.toBool, hv]

/-- **Core's run against a causal session's replies**, `acceptsWith_sends_verify` at them. -/
theorem acceptsWith_honest_verify (o : Ops) {sess : (ℕ → Hash.Msg) → Session} {nonce : ByteArray}
    (hcausal : Causal sess) (hp : s.schedule.points = 2)
    (hw : s.schedule.mPts = s.spec.mPts) (hfirst : first.length = 8 * 320 - 1) (hran : Ran s (sess (liveAnswers s ω))) :
    acceptsWith o s (honestReplyWith sess s nonce) first ω ↔
      ∃ text, record s (runBytes s first ω (FlockComplete.fitBytes 32 nonce) (sess (liveAnswers s ω)))
          (sess (liveAnswers s ω)).files = .ok text ∧
        o.verify s.profile s.sample text (sess (liveAnswers s ω)).files = .ok () :=
  acceptsWith_sends_verify o (sends_honest hcausal hp hw hran) hp hw hfirst hran

/-! ## The plain session's run -/

section Plain

variable {H : Hash.Msg → Hash.Msg} {t : _root_.Flock.Stmt} {w : Claims.Flock.Wit} {ρ : ByteArray × FlockComplete.Tape}

/-- **The bytes of the honest run's messages**, in order. -/
abbrev honestBytes (H : Hash.Msg → Hash.Msg) (s : Setting) (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit)
    (ρ : ByteArray × FlockComplete.Tape) (first : Message) (ω : Live s) : Array ByteArray :=
  runBytes s first ω (FlockComplete.fitBytes 32 ρ.1) (honestSession H s t w ρ ω)

/-- **Core's run against the honest replies is accepted exactly when the record is written and `Plain.verify`
accepts it**, on the honest run's bytes and the session's two proof files: where the session ran (`Ran`) and
`first` has the length of its turn. -/
theorem accepts_honest_verify (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts)
    (hfirst : first.length = 8 * 320 - 1) (hran : Ran s (honestSession H s t w ρ ω)) :
    accepts s (honestReply H s t w ρ) first ω ↔
      ∃ text, record s (honestBytes H s t w ρ first ω) (honestSession H s t w ρ ω).files = .ok text ∧
        Plain.verify s.profile s.sample text (honestSession H s t w ρ ω).files = .ok () := by
  rw [accepts_eq_with, honestReply_eq_with]
  exact acceptsWith_honest_verify Verity.Flock.Plain.ops (causal_plain H s t w ρ.2) hp hw hfirst hran

end Plain

end FlockArgument
