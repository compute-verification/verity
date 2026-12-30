module

import all Init.Data.Array.Basic
public import Proofs.Constructions.Flock.Masked.LiveCoins
public import Proofs.Constructions.Flock.Masked.Counts
public import Proofs.Constructions.Flock.Masked.Rep

/-!
# The honest masked session is its two repetitions

`session_run`: the pure masked session returns wherever each of its repetitions does.
-/

@[expose] public section

namespace FlockArgument.Masked

open _root_.Flock Transcript FlockComplete FlockDeploy FlockComplete.ZkTables FlockComplete.JsonRT FlockComplete.Replay
open FlockSoundness.Discharge.Composed (maskWordsOf)
open FlockSoundness.Discharge (ZkView.encZk)

/-- The masked session sends the link message and its two repetitions' sends, and its files are their encoded proofs,
wherever both repetitions return: repetition `q` returns `P q` and takes the sends `L q` to `L (q + 1)`. -/
theorem session_run (H : Hash.Msg → Hash.Msg) {spec : SessionSpec} {tb : String} (ht : spec.tables = #[tb])
    {ct : CoinTree.Spec} (hct : spec.coinTree = some ct) {own : Lean.Json}
    (hown : JsonParse.parse spec.hello = .ok own) {hz : String} (hc : canon (helloJ own) = .ok hz)
    {st : _root_.Flock.Stmt} {w : Claims.Flock.Wit} {tape : TapeZk} {k : ℕ} {r : Fin k → Coin} {v : Schedule × ℕ}
    {cm : Commit} {e : Array Claim} {ic : ℕ → InnerCommit}
    (hin : ∀ q, RepIn H st (traceOf st w.hid.toArray 0) tape 0 v cm
      (ptsOf spec (coinOf (Claims.coinSeq r 0).bytes)) e q (ic q))
    {P : ℕ → Zk.ZkProof × Transcript} {L : ℕ → Array Hash.Msg}
    (h0 : L 0 = #[linkBody [flat cm.cap] [ByteArray.empty]])
    (h : ∀ q < 2, (repT H r st (traceOf st w.hid.toArray 0) tape 0 (spec.domain spec.tables[0]! q).toUTF8 v cm e q
      (ic q) (if q = 1 then MaskRank.roundPoints st.m st.c.kLog (P 0).2.rounds else #[]) (maskWordsOf st)).go (L q) =
        (.ok (P q), L (q + 1))) :
    ∃ rec, sessionSZk H (fun j => (Claims.coinSeq r j).bytes) spec #[st] w tape =
      (.ok (rec, #[ZkView.encZk (shapeZk (Setup.ofCircuit st) v.1 e.size) (P 0).1,
        ZkView.encZk (shapeZk (Setup.ofCircuit st) v.1 e.size) (P 1).1]), L 2) := by
  have htr : (tracesOf #[st] w)[0]! = traceOf st w.hid.toArray 0 := by simp [tracesOf]
  suffices h : Runs (sessionPZk (asksS fun j => (Claims.coinSeq r j).bytes) (Hashes.ofSha512 (Claims.hOf H)) spec
      #[Setup.ofCircuit st] (MaskRank.masksOf #[st]) (tracesOf #[st] w) tape) #[] fun x l =>
        x.2 = #[ZkView.encZk (shapeZk (Setup.ofCircuit st) v.1 e.size) (P 0).1,
          ZkView.encZk (shapeZk (Setup.ofCircuit st) v.1 e.size) (P 1).1] ∧ l = L 2 by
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
  refine Runs.bind (Q := fun c1 l => c1 = coinOf (Claims.coinSeq r 0).bytes ∧ l = L 0)
    (Runs.of_go (link_go _ _ _ _) ⟨rfl, by simp [h0]⟩) fun c1 l₀ hq => ?_
  obtain ⟨rfl, rfl⟩ := hq
  have h4 : (Array.map (fun i => packed (tracesOf #[st] w)[i]! (#[Setup.ofCircuit st] : Array Setup)[i]!.m)
      (Array.range (#[Setup.ofCircuit st] : Array Setup).size))[0]! =
      packed (traceOf st w.hid.toArray 0) (Setup.ofCircuit st).m := by rw [← htr]; simp
  have hwd : (MaskRank.masksOf #[st])[0]! = maskWordsOf st := by simp [MaskRank.masksOf]
  rw [repStreams_one ht, ← Array.forIn_toList]
  refine Runs.bind (Runs.forIn_idx _ (fun k b l => b = ((Array.range k).map (fun q => (P q).2.rounds),
    (Array.range k).map fun q => ZkView.encZk (shapeZk (Setup.ofCircuit st) v.1 e.size) (P q).1) ∧ l = L k) _ 0 ?_ _ _
      ⟨by simp, rfl⟩) ?_
  · rintro q a ha _ _ ⟨rfl, rfl⟩
    have hq : q < 2 := (List.getElem?_eq_some_iff.1 ha).1
    have hrep := h q hq
    have ha : a.1 = 0 ∧ a.2.1 = q := by interval_cases q <;> cases ha <;> exact ⟨rfl, rfl⟩
    obtain ⟨a₁, a₂, a₃⟩ := a
    obtain ⟨rfl, rfl⟩ := ha
    simp only [Nat.zero_add]
    refine Runs.bind (Q := fun ex l => ex = e ∧ l = L a₂)
      ⟨e, _, (monadLift_go _ _).trans (congrArg (·, L a₂) (hin a₂).extra), rfl, rfl⟩ fun ex l hq => ?_
    obtain ⟨rfl, rfl⟩ := hq
    refine Runs.bind (Q := fun c l => c = ic a₂ ∧ l = L a₂) ⟨_, _, ?_, rfl, rfl⟩ fun c l hq => ?_
    · have := innerCommitP_pureS (Claims.hOf H)
        (padsOf tape 0 a₂ (Zk.PadLayout.new (Setup.ofCircuit st).m (Setup.ofCircuit st).kLog v.1.k0))
        (tape.innerSalt 0 a₂) (L a₂)
      rw [(hin a₂).innerCommit] at this
      simpa using this
    obtain ⟨rfl, rfl⟩ := hq
    have hpr : priorOf (#[Setup.ofCircuit st] : Array Setup)[0]! ((Array.range a₂).map fun q => (P q).2.rounds) a₂ =
        if a₂ = 1 then MaskRank.roundPoints st.m st.c.kLog (P 0).2.rounds else #[] := by
      interval_cases a₂
      · rfl
      · simp [Array.range_succ (n := 0), show Array.range 0 = #[] by simp, priorOf, Setup.ofCircuit]
    refine Runs.bind (Q := fun pt l => pt = P a₂ ∧ l = L (a₂ + 1)) ⟨_, _, ?_, rfl, rfl⟩ fun pt l hq => ?_
    · rw [h4, hwd, htr, hpr]
      exact hrep
    obtain ⟨rfl, rfl⟩ := hq
    exact Runs.pure ⟨_, rfl, by simp [Array.range_succ], rfl⟩
  · rintro _ _ ⟨rfl, rfl⟩
    dsimp only
    rw [recordJson_eqZk _ hct hown hc]
    simp only [pure_bind]
    exact Runs.pure ⟨by simp [show Array.range 2 = #[0, 1] from rfl], rfl⟩

end FlockArgument.Masked
