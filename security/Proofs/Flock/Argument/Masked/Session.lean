import Proofs.Flock.Argument.Masked.Coins
import Proofs.Flock.Argument.Masked.Counts
import Proofs.Flock.Argument.Masked.Rep

/-!
# The honest masked session is its two repetitions

* `session_run`: the pure masked session returns, with the link message and its two repetitions' sends, and its files
  are their proofs encoded, wherever each repetition returns (the second's rank check at the first's claim points).
* `Honest`: what the honest masked session is at Core's live coins; `honest_live`: outside `RefusedZk` it is that.
-/

set_option autoImplicit false

namespace FlockArgument.Masked

open _root_.Flock Transcript FlockComplete FlockDeploy FlockComplete.ZkTables FlockComplete.JsonRT FlockComplete.Replay
open FlockSoundness.Discharge.Composed (maskWordsOf)
open FlockSoundness.Discharge (ZkView.encZk)

/-- **The masked session runs where its two repetitions do**: its files are their encoded proofs. -/
theorem session_run (H : Hash.Msg → Hash.Msg) {spec : SessionSpec} {tb : String} (ht : spec.tables = #[tb])
    {ct : CoinTree.Spec} (hct : spec.coinTree = some ct) {own : Lean.Json}
    (hown : JsonParse.parse spec.hello = .ok own) {hz : String} (hc : canon (helloJ own) = .ok hz)
    {st : _root_.Flock.Stmt} {w : Claims.Flock.Wit} {tape : TapeZk} {k : ℕ} {r : Fin k → Coin} {v : Schedule × ℕ}
    {cm : Commit} {e : Array Claim} {ic : ℕ → InnerCommit}
    (hin : ∀ q, RepIn H st (traceOf st w.hid.toArray 0) tape 0 v cm
      (ptsOf spec (coinOf (Claims.coinSeq r 0).bytes)) e q (ic q))
    {p₀ p₁ : Zk.ZkProof} {t₀ t₁ : Transcript} {l₁ l₂ : Array Hash.Msg}
    (h₀ : (repT H r st (traceOf st w.hid.toArray 0) tape 0 (spec.domain spec.tables[0]! 0).toUTF8 v cm e 0 (ic 0) #[]
      (maskWordsOf st)).go #[linkBody [flat cm.cap] [ByteArray.empty]] = (.ok (p₀, t₀), l₁))
    (h₁ : (repT H r st (traceOf st w.hid.toArray 0) tape 0 (spec.domain spec.tables[0]! 1).toUTF8 v cm e 1 (ic 1)
      (MaskRank.roundPoints st.m st.c.kLog t₀.rounds) (maskWordsOf st)).go l₁ = (.ok (p₁, t₁), l₂)) :
    ∃ rec, sessionSZk H (fun j => (Claims.coinSeq r j).bytes) spec #[st] w tape =
      (.ok (rec, #[ZkView.encZk (shapeZk (Setup.ofCircuit st) v.1 e.size) p₀,
        ZkView.encZk (shapeZk (Setup.ofCircuit st) v.1 e.size) p₁]), l₂) := by
  have htr : (tracesOf #[st] w)[0]! = traceOf st w.hid.toArray 0 := by simp [tracesOf]
  suffices h : Runs (sessionPZk (asksS fun j => (Claims.coinSeq r j).bytes) (Hashes.ofSha512 (Claims.hOf H)) spec
      #[Setup.ofCircuit st] (MaskRank.masksOf #[st]) (tracesOf #[st] w) tape) #[] fun x l =>
        x.2 = #[ZkView.encZk (shapeZk (Setup.ofCircuit st) v.1 e.size) p₀,
          ZkView.encZk (shapeZk (Setup.ofCircuit st) v.1 e.size) p₁] ∧ l = l₂ by
    obtain ⟨⟨record, proofs⟩, bodies, e', h1, h2⟩ := h
    dsimp only at h1
    subst h1 h2
    refine ⟨record, ?_⟩
    unfold sessionSZk
    rw [show tabsOf #[st] = #[Setup.ofCircuit st] by simp [tabsOf]]
    exact e'
  unfold sessionPZk
  refine Runs.bind (Q := fun schs l => schs = #[v] ∧ l = #[]) (Runs.mapM_singleton _ _ ?_) fun schs l hq => ?_
  · refine ⟨v, #[], ?_, rfl, rfl⟩
    rw [monadLift_go, (hin 0).schedule]
  obtain ⟨rfl, rfl⟩ := hq
  dsimp only
  refine Runs.bind (Q := fun cms l => cms = #[cm] ∧ l = #[]) ?_ fun cms l hq => ?_
  · rw [show Array.range (#[Setup.ofCircuit st] : Array Setup).size = #[0] from rfl]
    refine Runs.mapM_singleton _ _ ⟨cm, #[], ?_, rfl, rfl⟩
    rw [commitPZk_pureS]
    have := (hin 0).commit
    rw [← htr] at this
    simpa using this
  obtain ⟨rfl, rfl⟩ := hq
  refine Runs.bind (Q := fun c1 l => c1 = coinOf (Claims.coinSeq r 0).bytes ∧
    l = #[linkBody [flat cm.cap] [ByteArray.empty]]) (Runs.of_go (link_go _ _ _ _) ⟨rfl, by simp⟩) fun c1 l₀ hq => ?_
  obtain ⟨rfl, rfl⟩ := hq
  have h4 : (Array.map (fun i => packed (tracesOf #[st] w)[i]! (#[Setup.ofCircuit st] : Array Setup)[i]!.m)
      (Array.range (#[Setup.ofCircuit st] : Array Setup).size))[0]! =
      packed (traceOf st w.hid.toArray 0) (Setup.ofCircuit st).m := by rw [← htr]; simp
  have hwd : (MaskRank.masksOf #[st])[0]! = maskWordsOf st := by simp [MaskRank.masksOf]
  -- one repetition of the loop
  have step : ∀ (q : ℕ) (ss : Array (Array Round)) (ps : Array ByteArray) (l l' : Array Hash.Msg) (p : Zk.ZkProof)
      (t' : Transcript),
      (repT H r st (traceOf st w.hid.toArray 0) tape 0 (spec.domain spec.tables[0]! q).toUTF8 v cm e q (ic q)
        (priorOf (Setup.ofCircuit st) ss q) (maskWordsOf st)).go l = (.ok (p, t'), l') →
      ∀ (P : ForInStep (Array (Array Round) × Array ByteArray) → Array Hash.Msg → Prop),
        P (.yield (ss.push t'.rounds, ps.push (ZkView.encZk (shapeZk (Setup.ofCircuit st) v.1 e.size) p))) l' →
        Runs (do
          let extras ← (monadLift ((Setup.ofCircuit st).extra (ptsOf spec (coinOf (Claims.coinSeq r 0).bytes))) : PS _)
          let ic' ← innerCommitP (Hashes.ofSha512 (Claims.hOf H))
            (padsOf tape 0 q (Zk.PadLayout.new (Setup.ofCircuit st).m (Setup.ofCircuit st).kLog v.1.k0))
            (tape.innerSalt 0 q)
          let (p, t) ← (repPZk (asksS fun j => (Claims.coinSeq r j).bytes) (Hashes.ofSha512 (Claims.hOf H))
            (Setup.ofCircuit st) v.1 v.2 q (spec.domain spec.tables[0]! q).toUTF8 (traceOf st w.hid.toArray 0)
            (packed (traceOf st w.hid.toArray 0) (Setup.ofCircuit st).m) cm extras
            (padsOf tape 0 q (Zk.PadLayout.new (Setup.ofCircuit st).m (Setup.ofCircuit st).kLog v.1.k0)) ic'
            (tape.extra 0) (tape.lanePad 0) (tape.salt 0 q) (tape.nonce 0 q) (priorOf (Setup.ofCircuit st) ss q)
            (maskWordsOf st)).run (Transcript.init #[] (spec.domain spec.tables[0]! q).toUTF8)
          pure (.yield (ss.push t.rounds,
            ps.push (ZkView.encZk (shapeZk (Setup.ofCircuit st) v.1 extras.size) p)))) l P := by
    intro q ss ps l l' p t' hgo P hP
    refine Runs.bind (Q := fun ex l'' => ex = e ∧ l'' = l) ⟨e, l, ?_, rfl, rfl⟩ fun ex l'' hq => ?_
    · rw [monadLift_go, (hin q).extra]
    obtain ⟨rfl, rfl⟩ := hq
    refine Runs.bind (Q := fun ic' l₃ => ic' = ic q ∧ l₃ = l'') ⟨ic q, l'', ?_, rfl, rfl⟩ fun ic' l₃ hq => ?_
    · have := innerCommitP_pureS (Claims.hOf H)
        (padsOf tape 0 q (Zk.PadLayout.new (Setup.ofCircuit st).m (Setup.ofCircuit st).kLog v.1.k0))
        (tape.innerSalt 0 q) l''
      rw [(hin q).innerCommit] at this
      simpa using this
    obtain ⟨rfl, rfl⟩ := hq
    refine Runs.bind (Q := fun pt l₄ => pt = (p, t') ∧ l₄ = l') ⟨_, l', hgo, rfl, rfl⟩ fun pt l₄ hq => ?_
    obtain ⟨rfl, rfl⟩ := hq
    exact Runs.pure hP
  rw [repStreams_one ht, ← Array.forIn_toList]
  refine Runs.bind (Q := fun b l => b.2 = #[ZkView.encZk (shapeZk (Setup.ofCircuit st) v.1 e.size) p₀,
    ZkView.encZk (shapeZk (Setup.ofCircuit st) v.1 e.size) p₁] ∧ l = l₂) ?_ fun b l hq => ?_
  · simp only [List.forIn_cons, List.forIn_nil]
    refine Runs.bind (Q := fun x l => x = .yield (#[t₀.rounds],
      #[ZkView.encZk (shapeZk (Setup.ofCircuit st) v.1 e.size) p₀]) ∧ l = l₁) ?_ fun x l hq => ?_
    · have := step 0 #[] #[] _ l₁ p₀ t₀ (by simpa [priorOf] using h₀) (fun x l => x = .yield (#[t₀.rounds],
        #[ZkView.encZk (shapeZk (Setup.ofCircuit st) v.1 e.size) p₀]) ∧ l = l₁) ⟨rfl, rfl⟩
      rw [h4, hwd, htr]
      exact this
    obtain ⟨rfl, rfl⟩ := hq
    dsimp only
    refine Runs.bind (Q := fun x l' => x = .yield (#[t₀.rounds, t₁.rounds],
      #[ZkView.encZk (shapeZk (Setup.ofCircuit st) v.1 e.size) p₀,
        ZkView.encZk (shapeZk (Setup.ofCircuit st) v.1 e.size) p₁]) ∧ l' = l₂) ?_ fun x l' hq => ?_
    · have := step 1 #[t₀.rounds] #[ZkView.encZk (shapeZk (Setup.ofCircuit st) v.1 e.size) p₀] l l₂ p₁ t₁
        (by simpa [priorOf, Setup.ofCircuit] using h₁) (fun x l' => x = .yield (#[t₀.rounds, t₁.rounds],
          #[ZkView.encZk (shapeZk (Setup.ofCircuit st) v.1 e.size) p₀,
            ZkView.encZk (shapeZk (Setup.ofCircuit st) v.1 e.size) p₁]) ∧ l' = l₂) ⟨rfl, rfl⟩
      rw [h4, hwd, htr]
      exact this
    obtain ⟨rfl, rfl⟩ := hq
    exact Runs.pure ⟨rfl, rfl⟩
  obtain ⟨ss, ps⟩ := b
  dsimp only at hq ⊢
  rw [recordJson_eqZk _ hct hown hc]
  simp only [pure_bind]
  exact Runs.pure hq

end FlockArgument.Masked
