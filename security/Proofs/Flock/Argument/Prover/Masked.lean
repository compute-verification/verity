import Proofs.Flock.Argument.Prover.Session
import Proofs.Flock.Argument.Prover.Rank
import Proofs.Flock.Argument.Masked.Stops
import Proofs.Flock.Argument.Masked.Sources.Inner

/-!
# The deployed masked prover at Core's positions

`honestReplyFw`: the deployed prover (`sessionFw`) as a reply function of Core's rounds, on the tape the modelled honest
prover reads. At each position it runs on the coins answered before that position, and it sends nothing once it has
stopped at an outer coin `1`, as the frame does when it takes that coin (`Flock.ZkServer.Frame.Masker.answer`).

`runAt_honestReplyFw`: for a fitted masked setting and a witness that satisfies its statement, Core's run against it is
Core's run against `honestReplyZkR`, at every first message, every coin vector and every tape: the same history, message
by message, and the same verdict.

One hypothesis is about the deployment: `HostIs`, that the values the host passes are the honest ones. What this does not
say: the text a stop sends (here no message), the session's own frames (`Hello`, the coin openings, `Finish`), and the
stream's domain frame, which the first round of each rep carries here and the deployed frame leaves out.
-/

set_option autoImplicit false

namespace FlockArgument.Prover

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockArgument.Masked FlockDeploy
open Rounds (Message History)

variable {s : Setting} {t : _root_.Flock.Stmt}

/-- The answers read before position `p`: a later answer reads as no bytes, whose coins are zero. -/
def beforeP (A : ℕ → Hash.Msg) (p : ℕ) : ℕ → Hash.Msg := fun j =>
  if ansPos j < p then A j else Claims.toMsg ByteArray.empty

/-- **The frame's rank stop** after the claim points `prior`, at a rep's rounds `R`: `Frame.maskRank` over the mask slot
`ms` is short of the points' `128` columns each (`Masker.label` at the opening's label). -/
def frameStop (ms : _root_.Flock.ZkServer.Frame.MaskSlot) (m kLog : ℕ) (prior : Array (List _root_.Flock.F128))
    (R : Array _root_.Flock.Round) : Bool :=
  let all := (prior ++ FlockComplete.MaskRank.roundPoints m kLog R).map List.toArray
  _root_.Flock.ZkServer.Frame.maskRank all ms kLog != 128 * all.size

/-- **The frame's rank stop is the session's rank check, negated.** -/
theorem frameStop_eq (ms : _root_.Flock.ZkServer.Frame.MaskSlot) (m kLog : ℕ) (prior : Array (List _root_.Flock.F128))
    (R : Array _root_.Flock.Round) :
    frameStop ms m kLog prior R = !FlockComplete.MaskRank.maskRankOk (prior ++ FlockComplete.MaskRank.roundPoints m kLog R)
      ((List.range (ms.blocks * ms.n)).map (ms.word kLog)) := by
  unfold frameStop
  dsimp only
  have h := maskRank_iff ((prior ++ FlockComplete.MaskRank.roundPoints m kLog R).map List.toArray) ms kLog
  rw [Array.map_map, show Array.toList ∘ List.toArray = (id : List _root_.Flock.F128 → _) from rfl, Array.map_id] at h
  cases hb : FlockComplete.MaskRank.maskRankOk (prior ++ FlockComplete.MaskRank.roundPoints m kLog R)
      ((List.range (ms.blocks * ms.n)).map (ms.word kLog))
  · rw [hb] at h
    simpa using h
  · rw [hb] at h
    simpa using h

/-- The trace of the witness with its mask slot set from the tape. -/
def traceW (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit) (ω : FlockComplete.TapeZk) : FlockComplete.Trace :=
  FlockComplete.traceOf t (FlockComplete.ZkTables.maskW #[t] w ω.mask).hid.toArray 0

/-- **The host is honest**: at every list of answers, the values it passes for a rep are the plain prover's at that rep's
coins, on the witness with its mask slot set from the tape. -/
def HostIs (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit) (ω : FlockComplete.TapeZk)
    (host : (ℕ → Hash.Msg) → ℕ → ℕ → ℕ → Array _root_.Flock.F128) : Prop :=
  ∀ v, _root_.Flock.Zk.schedule t.wideLeaf t.m = .ok v → ∀ A r L,
    HostHonest (fun k => FlockComplete.coinOf (A k)) (_root_.Flock.Setup.ofCircuit t)
      (_root_.Flock.Zk.PadLayout.new (_root_.Flock.Setup.ofCircuit t).m (_root_.Flock.Setup.ofCircuit t).kLog v.1.k0)
      (traceW t w ω) L (host A 0 r L)

open Classical in
/-- **The deployed masked prover's message at position `p`**, on the answers `A`. -/
noncomputable def msgFw (host : (ℕ → Hash.Msg) → ℕ → ℕ → ℕ → Array _root_.Flock.F128)
    (ms : _root_.Flock.ZkServer.Frame.MaskSlot) (s : Setting) (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit)
    (ρ : ByteArray × FlockComplete.TapeZk) (A : ℕ → Hash.Msg) (p : ℕ) : Option Message :=
  if StopsAt s t A p then none
  else msgsOfRun s ρ.1 ((sessionFw (host (beforeP A p)) (fun _ => frameStop ms t.m t.c.kLog) (beforeP A p) s.spec
    #[_root_.Flock.Setup.ofCircuit t] #[FlockComplete.packed (traceW t w ρ.2) (_root_.Flock.Setup.ofCircuit t).m]
      ρ.2).go #[]) p

/-- **The deployed masked prover as Core's reply function**: `host` the values the host passes, `ms` the statement's mask
slot, and the tape `ρ` the modelled honest prover's (the nonce, and every value the session samples). -/
noncomputable def honestReplyFw (host : (ℕ → Hash.Msg) → ℕ → ℕ → ℕ → Array _root_.Flock.F128)
    (ms : _root_.Flock.ZkServer.Frame.MaskSlot) (s : Setting) (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit)
    (ρ : ByteArray × FlockComplete.TapeZk) : Rounds.Reply Ask := fun p _ xs =>
  .ok (msgFw host ms s t w ρ (answers xs) p)

/-! ## The modelled prover's message, by the answers before it -/

open Classical in
/-- The refusing honest masked prover's message at position `p`, on the answers `A`. -/
noncomputable def msgZkR (s : Setting) (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit)
    (ρ : ByteArray × FlockComplete.TapeZk) (A : ℕ → Hash.Msg) (p : ℕ) : Option Message :=
  if StopsAt s t A p then none
  else msgsOfRun s ρ.1 (FlockComplete.sessionSZk sha512 A s.spec #[t]
    (FlockComplete.ZkTables.maskW #[t] w ρ.2.mask) ρ.2) p

theorem honestReplyZkR_msg (w : Claims.Flock.Wit) (ρ : ByteArray × FlockComplete.TapeZk) (p : ℕ)
    (r : Rounds.Round Ask) (xs : List Message) :
    honestReplyZkR sha512 s t w ρ p r xs = .ok (msgZkR s t w ρ (answers xs) p) := by
  unfold honestReplyZkR msgZkR
  split <;> rfl

/-- **The modelled prover's message at a reply position reads only the answers before it** (`honestMsgA_congr`, at any
tape). -/
theorem msgZkR_congr (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts) (hfit : SendsFitZk s t)
    (w : Claims.Flock.Wit) (ρ : ByteArray × FlockComplete.TapeZk) {k : ℕ}
    (hk : s.schedule.turns[k]? = some .reply) {A A' : ℕ → Hash.Msg} (h : ∀ j, ansPos j < k → A j = A' j) :
    msgZkR s t w ρ A k = msgZkR s t w ρ A' k := by
  have hN := rounds_length (s := s)
  have hC := causal_masked sha512 s t (FlockComplete.ZkTables.maskW #[t] w ρ.2.mask) ρ.2
  unfold msgZkR
  have hS := stopsAt_congr (s := s) (t := t) h
  by_cases hs : StopsAt s t A k
  · rw [ite_eq_left hs, ite_eq_left (hS.1 hs)]
  rw [ite_eq_right hs, ite_eq_right fun h' => hs (hS.2 h')]
  unfold msgsOfRun
  rcases reply_position hp hw hk with rfl | rfl | rfl | ⟨j, hj, rfl⟩ | rfl | rfl
  · simp only [↓reduceIte]
  · simp only [show ¬ ((2 : ℕ) = 0) by decide, ↓reduceIte]
    rw [hC.sends _ _ 0 fun k hk => absurd hk (Nat.not_lt_zero k)]
  · simp only [show ¬ ((4 : ℕ) = 0) by decide, show ¬ ((4 : ℕ) = 2) by decide, ↓reduceIte]
  · rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega),
      ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega),
      hC.sends _ _ (1 + (5 + 2 * j - 5) / 2) fun i hi => h i (by
        cases i with
        | zero => simp only [ansPos]; omega
        | succ i => simp only [ansPos]; omega)]
  all_goals
    rw [hC.whole _ _ fun i hi => h i (by
      have := hfit A (FlockComplete.ZkTables.maskW #[t] w ρ.2.mask) ρ.2
      cases i with
      | zero => simp only [ansPos]; omega
      | succ i => simp only [ansPos]; omega)]

/-! ## The two runs -/

/-- `Same` sessions send one message at every position. -/
theorem msgsOfRun_same (nonce : ByteArray) {x y : Session} (h : Same x y) (p : ℕ) :
    msgsOfRun s nonce x p = msgsOfRun s nonce y p := by
  obtain ⟨h1, h2⟩ := h
  unfold msgsOfRun
  rw [h1]
  rcases h2 with ⟨a, hx, hy⟩ | ⟨e, e', hx, hy⟩
  · rw [hx, hy]
  · rw [hx, hy]

/-- **The honest trace of a masked witness is a table's of the deployed completeness.** -/
theorem tableM_traceW (hc : CtxZ s t) {w : Claims.Flock.Wit} (hw : Traced t w) (ω : FlockComplete.TapeZk) :
    FlockComplete.ZkTables.TableM t (traceW t w ω) := by
  obtain ⟨p, sample, h, hT, hcnt, hs⟩ := hc
  obtain ⟨-, -, y, hy, hM, -⟩ := maskedTable_of_setup (n := 0) hT hcnt hs
  obtain ⟨hst, -, hzk⟩ := masked_setupHidden hT hcnt hs
  obtain ⟨z, -⟩ := tableIdZ_of_sample y hy hzk hM.1 (FlockSoundness.Discharge.Composed.setupHidden_whole hst) ⟨w, hw⟩
  exact tableM_of_ctx ⟨p, sample, h, hT, hcnt, hs⟩ z (traced_maskW hT hcnt hs hw ω.mask)

/-- **The deployed prover sends the modelled honest prover's message** at a prover's position, on answers that are Core's
before it. -/
theorem msgFw_eq (hc : CtxZ s t) (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts)
    {ms : _root_.Flock.ZkServer.Frame.MaskSlot} (hms : _root_.Flock.ZkServer.Drive.maskSlot t = .ok ms)
    {w : Claims.Flock.Wit} (hT : Traced t w) (ρ : ByteArray × FlockComplete.TapeZk)
    {host : (ℕ → Hash.Msg) → ℕ → ℕ → ℕ → Array _root_.Flock.F128} (hh : HostIs t w ρ.2 host) {k : ℕ}
    (hk : s.schedule.turns[k]? = some .reply) {ω : Live s} {A : ℕ → Hash.Msg}
    (hA : ∀ j, ansPos j < k → A j = liveAnswers s ω j) :
    msgFw host ms s t w ρ A k = msgZkR s t w ρ A k := by
  obtain ⟨htb, -, -, -, -, -, -, hfit⟩ := ctx_facts hc
  have hbef : ∀ j, ansPos j < k → A j = beforeP A k j := fun j hj => by unfold beforeP; rw [ite_eq_left hj]
  by_cases hs : StopsAt s t A k
  · unfold msgFw msgZkR
    rw [ite_eq_left hs, ite_eq_left hs]
  rw [msgZkR_congr hp hw hfit w ρ hk hbef]
  have hs' : ¬ StopsAt s t (beforeP A k) k := fun h => hs ((stopsAt_congr hbef).2 h)
  unfold msgFw msgZkR
  rw [ite_eq_right hs, ite_eq_right hs']
  refine msgsOfRun_same ρ.1 ?_ k
  have hspec : s.spec.mPts = t.mPts ∧ ∃ tb, s.spec.tables = #[tb] := by
    obtain ⟨p, sample, h, hT', hcnt, hset⟩ := hc
    obtain ⟨-, hspec, -⟩ := masked_setupHidden hT' hcnt hset
    rw [hspec]
    exact ⟨rfl, _, rfl⟩
  obtain ⟨hmp, tb, htab⟩ := hspec
  unfold FlockComplete.sessionSZk
  rw [hOf_sha512, show tabsOf #[t] = #[_root_.Flock.Setup.ofCircuit t] by simp [tabsOf],
    show FlockComplete.tracesOf #[t] (FlockComplete.ZkTables.maskW #[t] w ρ.2.mask) = #[traceW t w ρ.2] by
      unfold FlockComplete.tracesOf
      rw [show Array.range (#[t] : Array _root_.Flock.Stmt).size = #[0] from rfl]
      simp [traceW]]
  refine sessionFw_same (beforeP A k) htab (tableM_traceW hc hT ρ.2) hmp _ ρ.2 (fun q hq i hi h1 => ?_)
    (fun prior R => ?_) fun v hv r L => hh v hv _ r L
  · rw [repStart_eq hc hq] at h1
    by_cases hj : ansPos (repAt s q + 1) < k
    · rw [← hbef _ hj, hA _ hj] at h1
      by_cases hci : i < countAt s (repAt s q + 1)
      · refine hs ⟨q, hq, ?_, i, hi, hci, by rw [hA _ hj]; exact h1⟩
        simp only [ansPos, outerPos] at hj ⊢
        omega
      · have h0 : liveCoin s ω (repAt s q + 1) i = 0 := liveCoin_past (by omega)
        rw [show FlockComplete.coinOf (liveAnswers s ω (repAt s q + 1)) i = 0 from h0] at h1
        exact absurd h1 (by decide)
    · unfold beforeP at h1
      rw [ite_eq_right hj, coinOf_past (by simp)] at h1
      exact absurd h1 (by decide)
  · rw [masksOf_one, frameStop_eq, Claims.ZKServer.Rank.words_maskSlot hms]

/-- **Core's run against the deployed masked prover is its run against the modelled honest one**, history and verdict. -/
theorem runAt_honestReplyFw (hc : CtxZ s t) {ms : _root_.Flock.ZkServer.Frame.MaskSlot}
    (hms : _root_.Flock.ZkServer.Drive.maskSlot t = .ok ms) {w : Claims.Flock.Wit} (hT : Traced t w)
    (ρ : ByteArray × FlockComplete.TapeZk) {host : (ℕ → Hash.Msg) → ℕ → ℕ → ℕ → Array _root_.Flock.F128}
    (hh : HostIs t w ρ.2 host) (first : Message) (ω : Live s) :
    runAtWith Verity.Flock.Masked.ops s first (honestReplyFw host ms s t w ρ) ω =
      runAtWith Verity.Flock.Masked.ops s first (honestReplyZkR sha512 s t w ρ) ω := by
  obtain ⟨hp, hw⟩ : s.schedule.points = 2 ∧ s.schedule.mPts = s.spec.mPts := by
    obtain ⟨p, sample, h, hT', hcnt, hset⟩ := hc
    exact points_of_fitted h hT' hcnt hset
  have hP : ∀ i r xs, ∃ o, honestReplyZkR sha512 s t w ρ i r xs = .ok o := fun _ _ _ => ⟨_, honestReplyZkR_msg ..⟩
  have e := fold_congr (live s (honestReplyFw host ms s t w ρ) first ω)
    (live s (honestReplyZkR sha512 s t w ρ) first ω) (protocolWith Verity.Flock.Masked.ops s) #[] fun k hk h' hf => ?_
  · unfold runAtWith Rounds.Protocol.interact
    rw [e]
  unfold Rounds.Protocol.step Rounds.Round.dispatch
  cases hd : (protocolWith Verity.Flock.Masked.ops s)[k].dependencies.mapM (fun i => h'[i]?.join) with
  | none => rfl
  | some xs =>
    simp only
    unfold live
    split
    · rfl
    · next hv =>
      obtain ⟨htk, -, hsz, hA⟩ := reached_reply hp hw hP hk hf hd hv
      rw [hsz, honestReplyZkR_msg]
      unfold honestReplyFw
      rw [msgFw_eq hc hp hw hms hT ρ hh htk hA]

end FlockArgument.Prover
