import Proofs.Flock.Argument.Masked.Complete

/-!
# The honest masked prover, refusing an outer coin `1`

`honestReplyZkR` is the pure session's replies, stopping after an outer coin `1` as the deployed prover does.
`runAt_honestReplyZkR`: where no outer coin is `1`, Core's run against it is its run against the pure session.
-/

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open Rounds (Message History)

variable {s : Setting} {t : _root_.Flock.Stmt}

/-- Repetition `q`'s zerocheck outer coins hold a `1` in the answers `A`. -/
def OuterIn (s : Setting) (t : _root_.Flock.Stmt) (A : ℕ → Hash.Msg) (q : ℕ) : Prop :=
  ∃ i < t.m - 13, i < countAt s (repAt s q + 1) ∧ FlockComplete.coinOf (A (repAt s q + 1)) i = 1

/-- The position of repetition `q`'s second round's answer in Core's run. -/
def outerPos (s : Setting) (q : ℕ) : ℕ := 4 + 2 * (repAt s q + 1)

/-- The prover has stopped by position `p`: a repetition's outer coins, answered before `p`, hold a `1`. -/
def StopsAt (s : Setting) (t : _root_.Flock.Stmt) (A : ℕ → Hash.Msg) (p : ℕ) : Prop :=
  ∃ q < 2, outerPos s q < p ∧ OuterIn s t A q

/-- `OuterOneZk` is `OuterIn` at Core's answers, at a repetition. -/
theorem outerOneZk_iff (s : Setting) (t : _root_.Flock.Stmt) (ω : Live s) :
    OuterOneZk s t ω ↔ ∃ q < 2, OuterIn s t (liveAnswers s ω) q := Iff.rfl

/-- Outside `OuterOneZk` the prover stops at no position on Core's answers. -/
theorem not_stopsAt_live {ω : Live s} (h : ¬ OuterOneZk s t ω) (p : ℕ) : ¬ StopsAt s t (liveAnswers s ω) p :=
  fun ⟨q, hq, _, hi⟩ => h ((outerOneZk_iff s t ω).2 ⟨q, hq, hi⟩)

open Classical in
/-- The honest masked prover sends nothing once a repetition's outer coins hold a `1`. Zero knowledge needs this: at
such a coin the pure session's next message, or its stop, depends on the witness. -/
noncomputable def honestReplyZkR (H : Hash.Msg → Hash.Msg) (s : Setting) (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit)
    (ρ : ByteArray × FlockComplete.TapeZk) : Rounds.Reply Ask := fun p a xs =>
  if StopsAt s t (answers xs) p then .ok none else honestReplyZk H s t w ρ p a xs

/-- Two reply functions whose steps agree on every history the second's run reaches give one fold. -/
theorem fold_congr (P Q : Rounds.Reply Ask) : ∀ (g : Rounds.Protocol Ask) (h : History),
    (∀ k (hk : k < g.length) (h' : History), (g.take k).foldlM (Rounds.Protocol.step Q) h = .ok h' →
      Rounds.Protocol.step P h' g[k] = Rounds.Protocol.step Q h' g[k]) →
    g.foldlM (Rounds.Protocol.step P) h = g.foldlM (Rounds.Protocol.step Q) h
  | [], _, _ => rfl
  | r :: g, h, hyp => by
    have h0 : Rounds.Protocol.step P h r = Rounds.Protocol.step Q h r := hyp 0 (by simp) h rfl
    rw [List.foldlM_cons, List.foldlM_cons, h0]
    cases hq : Rounds.Protocol.step Q h r with
    | error e => rfl
    | ok h1 =>
      refine fold_congr P Q g h1 fun k hk h' hf => ?_
      have := hyp (k + 1) (by simp; omega) h' (by
        rw [List.take_succ_cons, List.foldlM_cons, hq]
        exact hf)
      simpa using this

/-- The position of Core's answer `j`: the link points at `3`, round `j`'s coins at `6 + 2j`. -/
def ansPos : ℕ → ℕ
  | 0 => 3
  | j + 1 => 6 + 2 * j

/-- On a history Core's run reaches before a prover's round, against a prover that never throws, the round is a reply
turn at its position, the history has that many entries, and every answer before it is Core's. -/
theorem reached_reply (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts) {P : Rounds.Reply Ask}
    (hP : ∀ i r xs, ∃ o, P i r xs = .ok o) {first : Message} {ω : Live s} {k : ℕ}
    (hk : k < (protocolWith Verity.Flock.Masked.ops s).length) {h' : History}
    (hf : ((protocolWith Verity.Flock.Masked.ops s).take k).foldlM (Rounds.Protocol.step (live s P first ω)) #[] =
      .ok h')
    {xs : List Message}
    (hd : (protocolWith Verity.Flock.Masked.ops s)[k].dependencies.mapM (fun i => h'[i]?.join) = some xs)
    (hv : (protocolWith Verity.Flock.Masked.ops s)[k].party ≠ "verifier") :
    s.schedule.turns[k]? = some .reply ∧ (protocolWith Verity.Flock.Masked.ops s)[k] = Turn.reply.round [] 0 k ∧
      h'.size = k ∧ ∀ j, ansPos j < k → answers xs j = liveAnswers s ω j := by
  set G := protocolWith Verity.Flock.Masked.ops s with hG'
  have hG : G = argument s.schedule.turns fun ms => (Verity.Flock.Masked.decision s ms).isOk := rfl
  have hlenG : G.length = s.schedule.turns.length + 1 := by
    rw [hG]; simp [argument, interaction, interactionFrom]
  have hkt : k < s.schedule.turns.length := by
    by_contra hkt
    have hk' : k = s.schedule.turns.length := by omega
    apply hv
    subst hk'
    rw [show G[s.schedule.turns.length] = (argument s.schedule.turns fun ms =>
      (Verity.Flock.Masked.decision s ms).isOk)[s.schedule.turns.length]'(by rw [← hG]; exact hk) from by
        simp only [hG]]
    simp only [argument]
    rw [List.getElem_append_right (by simp [interaction, interactionFrom])]
    simp [interaction, interactionFrom, Rounds.verdict]
  obtain ⟨tk, htk⟩ : ∃ tk, s.schedule.turns[k]? = some tk := ⟨_, List.getElem?_eq_getElem hkt⟩
  have hGk : G[k] = tk.round [] 0 k := by
    have := argument_getElem? (dec := fun ms => (Verity.Flock.Masked.decision s ms).isOk) htk
    rw [← hG, List.getElem?_eq_getElem hk] at this
    exact Option.some.inj this
  cases tk with
  | coins b => exact absurd (by rw [hGk]; rfl) hv
  | reply =>
  have hsize : h'.size = k := by
    have := (Rounds.steps_extend hf).1
    simp only [List.length_take, hlenG, Array.size_empty, Nat.zero_add] at this
    rw [this]
    omega
  have hr : ∀ i r xs, ∃ o, live s P first ω i r xs = .ok o := fun i r xs => by
    unfold live
    split
    · exact respond_ok first ω r xs
    · exact hP i r xs
  obtain ⟨m, hm⟩ := fold_ok hr G #[]
  have hran : Rounds.Protocol.interact (argument s.schedule.turns fun ms => (Verity.Flock.Masked.decision s ms).isOk)
      (live s P first ω) = .ok m := by
    unfold Rounds.Protocol.interact
    simp only [argument_valid, ↓reduceIte]
    exact hm
  have hpre : ∀ i, i < k → m[i]? = h'[i]? := by
    have e : G = G.take k ++ G.drop k := (List.take_append_drop k G).symm
    rw [e, List.foldlM_append, hf] at hm
    intro i hi
    exact (Rounds.steps_extend hm).2 i (by omega)
  have hdeps : G[k].dependencies = List.range k := by
    rw [hGk]; simp [Turn.round, List.range_eq_range']
  rw [hdeps] at hd
  have hxs : ∀ i, i < k → ∃ y, m[i]?.join = some y ∧ xs[i]? = some y := fun i hi => by
    obtain ⟨y, hy, hx⟩ := Rounds.mapM_get hd i (by simpa using hi)
    refine ⟨y, ?_, hx⟩
    rw [hpre i hi]
    simpa using hy
  refine ⟨htk, hGk, hsize, fun j hj => ?_⟩
  cases j with
  | zero =>
    obtain ⟨y, hy, hx⟩ := hxs 3 hj
    have h3 : s.schedule.turns[3]? = some (.coins (128 * (2 * s.spec.mPts))) := by
      rw [turns_eq hp hw]; rfl
    have hc := entry_coins hran h3 hy
    simp only [coinAt, show ¬ ((3 : ℕ) = 1) by decide, ↓reduceIte] at hc
    show Claims.toMsg (bytesAt xs 3) = Claims.toMsg (bytesOf (some (List.ofFn ω.1)))
    unfold bytesAt bytesOf
    rw [hx, ← hc]
  | succ j =>
    have hj' : j < (rounds s).length := by
      have := turns_length (s := s)
      change 6 + 2 * j < k at hj
      omega
    obtain ⟨y, hy, hx⟩ := hxs (6 + 2 * j) hj
    have hc := entry_coins hran (turns_round hp hw hj').2 hy
    rw [coinAt_round] at hc
    show Claims.toMsg (bytesAt xs (6 + 2 * j)) = Claims.toMsg (bytesOf (RoundCoins.message (rounds s) ω.2 j))
    unfold bytesAt bytesOf
    rw [hx, hc]

/-- `StopsAt` reads only the answers before its position. -/
theorem stopsAt_congr {A A' : ℕ → Hash.Msg} {k : ℕ} (h : ∀ j, ansPos j < k → A j = A' j) :
    StopsAt s t A k ↔ StopsAt s t A' k := by
  have e : ∀ q, outerPos s q < k → A (repAt s q + 1) = A' (repAt s q + 1) := fun q hq =>
    h _ (by simp only [ansPos, outerPos] at hq ⊢; omega)
  constructor
  · rintro ⟨q, hq, hpos, i, hi, hc, h1⟩
    exact ⟨q, hq, hpos, i, hi, hc, by rw [← e q hpos]; exact h1⟩
  · rintro ⟨q, hq, hpos, i, hi, hc, h1⟩
    exact ⟨q, hq, hpos, i, hi, hc, by rw [e q hpos]; exact h1⟩

/-- The refusal is a function of the public coins: on a reached history, `StopsAt` at the answers it holds is `StopsAt`
at Core's answers. -/
theorem stopsAt_reached (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts) {P : Rounds.Reply Ask}
    (hP : ∀ i r xs, ∃ o, P i r xs = .ok o) {first : Message} {ω : Live s} {k : ℕ}
    (hk : k < (protocolWith Verity.Flock.Masked.ops s).length) {h' : History}
    (hf : ((protocolWith Verity.Flock.Masked.ops s).take k).foldlM (Rounds.Protocol.step (live s P first ω)) #[] =
      .ok h')
    {xs : List Message}
    (hd : (protocolWith Verity.Flock.Masked.ops s)[k].dependencies.mapM (fun i => h'[i]?.join) = some xs)
    (hv : (protocolWith Verity.Flock.Masked.ops s)[k].party ≠ "verifier") :
    StopsAt s t (answers xs) k ↔ StopsAt s t (liveAnswers s ω) k :=
  stopsAt_congr (reached_reply hp hw hP hk hf hd hv).2.2.2

/-- Where no repetition's outer coins hold a `1`, Core's run against the honest masked prover is its run against the
pure session, history and verdict. -/
theorem runAt_honestReplyZkR (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts)
    (H : Hash.Msg → Hash.Msg) (w : Claims.Flock.Wit) (ρ : ByteArray × FlockComplete.TapeZk) (first : Message)
    {ω : Live s} (hω : ¬ OuterOneZk s t ω) :
    runAtWith Verity.Flock.Masked.ops s first (honestReplyZkR H s t w ρ) ω =
      runAtWith Verity.Flock.Masked.ops s first (honestReplyZk H s t w ρ) ω := by
  have hP : ∀ i r xs, ∃ o, honestReplyZk H s t w ρ i r xs = .ok o := fun _ _ _ => ⟨_, rfl⟩
  have e := fold_congr (live s (honestReplyZkR H s t w ρ) first ω) (live s (honestReplyZk H s t w ρ) first ω)
    (protocolWith Verity.Flock.Masked.ops s) #[] fun k hk h' hf => ?_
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
      have hs := (stopsAt_reached (t := t) hp hw hP hk hf hd hv).not.2 (not_stopsAt_live hω k)
      have hsz := (reached_reply hp hw hP hk hf hd hv).2.2.1
      unfold honestReplyZkR
      rw [hsz, ite_eq_right hs]

/-- A fitted masked setting has two link points and the spec's `mPts`. -/
theorem points_of_fitted {p : Plain.Profile} {sample : Lean.Json} {s : Setting}
    (h : Verity.Flock.Masked.fitted p sample = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (hs : Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t)) :
    s.schedule.points = 2 ∧ s.schedule.mPts = s.spec.mPts := by
  obtain ⟨b, hset, -⟩ := settingWith_of_fitted Verity.Flock.Masked.ops h
  obtain ⟨-, -, -, -, -, -, -, hpts, hmw, -⟩ := settingWith_ok Verity.Flock.Masked.ops hset
  have hspec := (masked_setupHidden hT hc hs).2.1
  refine ⟨?_, hmw⟩
  rw [hpts, hspec]
  rfl

end FlockArgument.Masked
