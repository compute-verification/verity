import Proofs.Flock.Argument.Prover.Repetition
import evidence.Constructions.Flock.Prover.SessionGraph

/-!
# A session is the deployed prover model's

`wholeSession` (`evidence/Constructions/Flock/Prover/Session.lean`) at `plainParty` is plain Flock's honest session
(`FlockComplete.sessionP`), and at `maskedParty` masked Flock's (`sessionPZk`), up to what is printed of it: the proof
files and the record (`printed`). Both refuse where a table has no schedule.
-/

set_option autoImplicit false

namespace FlockArgument.Prover

open Flock Transcript
open Verity.Flock.Argument.Prover
open Verity.Flock.Argument.Verifier (lvl)
open Verity.Local (steps forIn_places_follow mapM_range)

variable {C : Type} (ch : Channel C)

/-- **What a session prints**: each proof's file, `encode` its table, how many claims the statement adds and the proof, and
the record. -/
def printed {P : Type} (hs : Hashes (StateT C V)) (spec : SessionSpec) (encode : Nat → Nat → P → ByteArray) (p : Played P) :
    StateT C V (String × Array ByteArray) := do
  let files := p.proofs.map fun s => encode s.1 s.2.1 s.2.2
  let record ← FlockComplete.recordJson hs spec p.roots p.points p.streams files
  return (record, files)

/-- Items that may refuse, then what follows of the values they leave. -/
theorem mapM_bind_congr {α S β : Type} [Inhabited α] [Inhabited S] (f : α → V S) (xs : Array α)
    (K K' : Array S → StateT C V β)
    (same : ∀ ys : Array S, (∀ i < xs.size, f xs[i]! = .ok ys[i]!) → K ys = K' ys) :
    (xs.mapM (fun a => (liftM (f a) : StateT C V S)) >>= K) = xs.mapM (fun a => (liftM (f a) : StateT C V S)) >>= K' := by
  have each : ∀ (l : List α) (c : C), (∃ e, (l.mapM fun a => (liftM (f a) : StateT C V S)).run c = .error e) ∨
      ∃ ys : List S, (l.mapM fun a => (liftM (f a) : StateT C V S)).run c = .ok (ys, c) ∧
        ∀ i < l.length, f l[i]! = .ok ys[i]! := by
    intro l
    induction l with
    | nil => exact fun c => .inr ⟨[], rfl, fun _ h => absurd h (Nat.not_lt_zero _)⟩
    | cons a l ih =>
      intro c
      rw [List.mapM_cons]
      cases ha : f a with
      | error e => exact .inl ⟨e, rfl⟩
      | ok y =>
        have first : ∀ (K : S → StateT C V (List S)), ((liftM (Except.ok y : V S) >>= K).run c) = (K y).run c := fun _ => rfl
        rcases ih c with ⟨e, h⟩ | ⟨ys, h, get⟩
        · exact .inl ⟨e, by rw [first, StateT.run_bind, h]; rfl⟩
        · refine .inr ⟨y :: ys, by rw [first, StateT.run_bind, h]; rfl, fun i hi => ?_⟩
          cases i with
          | zero => simpa using ha
          | succ i => simpa using get i (by simpa using hi)
  refine StateT.ext fun c => ?_
  rw [Array.mapM_eq_mapM_toList]
  simp only [map_eq_pure_bind, bind_assoc, pure_bind, StateT.run_bind]
  rcases each xs.toList c with ⟨e, h⟩ | ⟨ys, h, get⟩
  · rw [h]; rfl
  · rw [h]
    refine congrArg (fun k => k.run c) (same ys.toArray fun i hi => ?_)
    have := get i (by simpa using hi)
    simpa [getElem!_def] using this

/-- Every schedule has a level below its first. -/
theorem fast100_deep {m : Nat} {sch : Schedule} (h : fast100 m = some sch) : 2 ≤ sch.levels.size := by
  have key : ∀ m : Fin 36, ∀ s ∈ fast100 m.val, decide (2 ≤ s.levels.size) = true := by decide +kernel
  by_cases small : m < 36
  · exact of_decide_eq_true (key ⟨m, small⟩ sch h)
  · have none_ : fast100 m = none := by simp [fast100, show m > 35 by omega]
    rw [none_] at h
    cases h

theorem fast100At_deep {wide : Bool} {m : Nat} {sch : Schedule} (h : fast100At wide m = some sch) :
    2 ≤ sch.levels.size := by
  unfold fast100At fast100Wide at h
  split at h
  · split at h
    · exact fast100_deep h
    · split at h
      · cases e : fast100 31 with
        | none => rw [e] at h; cases h
        | some s => rw [e] at h; cases h; simpa using fast100_deep e
      · cases h
  · exact fast100_deep h

theorem schedule_deep {st : Setup} {s : Schedule × Nat} (h : maskedSchedule st = .ok s) : 2 ≤ s.1.levels.size := by
  unfold maskedSchedule Zk.schedule at h
  cases q : Zk.queries0 st.wideLeaf st.m with
  | error => rw [q] at h; cases h
  | ok q0 =>
    rw [q] at h
    cases e : fast100At st.wideLeaf st.m with
    | none => rw [e] at h; cases h
    | some sch => rw [e] at h; cases h; simpa using fast100At_deep e

theorem stream_table (spec : SessionSpec) {k : Nat} (hk : k < spec.repStreams.size) :
    (spec.repStreams[k]!).1 < spec.tables.size := by
  have mem : spec.repStreams[k]! ∈ spec.repStreams := by
    rw [getElem!_pos spec.repStreams k hk]; exact Array.getElem_mem hk
  generalize spec.repStreams[k]! = x at mem
  simp only [SessionSpec.repStreams, Array.mem_flatMap, Array.mem_range, Array.mem_map] at mem
  obtain ⟨i, hi, r, _, rfl⟩ := mem
  exact hi

variable (spec : SessionSpec) (tabs : Array Setup) (trs : Array Trace)

/-- **Plain Flock's session is the program at `plainParty`, printed.** -/
theorem sessionP_eq {hs : Hashes (StateT C V)} (hashed : ∀ i < tabs.size, Hashed hs tabs[i]!.merkle)
    (whole : spec.tables.size = tabs.size) (tape : FlockComplete.Tape) :
    FlockComplete.sessionP ch hs spec tabs trs tape =
      wholeSession ch spec tabs tape.salt plainSchedule (plainParty ch tabs tape.salt) trs >>= fun r =>
        printed hs spec (fun i n => FlockVBridge.Family.encodeProof (FlockComplete.shapeOf tabs[i]! r.1[i]! n)) r.2 := by
  unfold FlockComplete.sessionP wholeSession
  simp only [bind_assoc, pure_bind]
  refine Eq.trans (congrArg (· >>= _) (congrArg (Array.mapM · tabs) (funext fun st => ?_)))
    (mapM_bind_congr plainSchedule tabs _ _ fun schs ok => ?_)
  · unfold plainSchedule
    cases fast100 st.m <;> rfl
  have deep : ∀ i < tabs.size, 2 ≤ schs[i]!.levels.size := fun i hi => fast100_deep (by
    have := ok i hi
    unfold plainSchedule at this
    cases h : fast100 tabs[i]!.m with
    | none => rw [h] at this; cases this
    | some s => rw [h] at this; cases this; rfl)
  refine (congrArg (· >>= _) (mapM_range _ _
    (fun i => tableCommit tabs (plainParty ch tabs tape.salt schs) tape.salt i (packs tabs trs)[i]!)
    fun i hi => commitP_eq _ hs _ _ _ (hashed i hi).leaf (hashed i hi).node)).trans ?_
  simp only [pure_bind, session, linked, bind_assoc]
  refine bind_congr fun coin => ?_
  refine (forIn_places_follow (fun s : Kept _root_.Flock.Proof => (s.1, s.2.map fun s =>
      FlockVBridge.Family.encodeProof (FlockComplete.shapeOf tabs[s.1]! schs[s.1]! s.2.1) s.2.2)) spec.repStreams (#[], #[])
    (turn ch spec tabs (plainParty ch tabs tape.salt schs) trs (packs tabs trs) (commits tabs
      (plainParty ch tabs tape.salt schs) tape.salt (packs tabs trs)) (pointsOf spec coin)) (by simp) fun k s hk => ?_).trans ?_
  · have hi := whole ▸ stream_table spec hk
    unfold turn
    generalize spec.repStreams[k]! = x at hi ⊢
    obtain ⟨i, r, name⟩ := x
    simp only [map_eq_pure_bind, bind_assoc, pure_bind]
    refine bind_congr fun extras => ?_
    rw [repP_eq ch tabs[i]! schs[i]! (hashed i hi) (deep i hi) _ _ _ _ (priorPoints tabs[i]! s.1 r)]
    refine bind_congr fun d => ?_
    simp only [Array.map_push]
  · rfl

/-- **Plain Flock's deployed session is its graph's evaluation, then printing**: the schedules are computed or refused, the
graph they fix is evaluated on the traces, and what it leaves is printed. -/
theorem sessionP_graph {hs : Hashes (StateT C V)} (hashed : ∀ i < tabs.size, Hashed hs tabs[i]!.merkle)
    (whole : spec.tables.size = tabs.size) {links : Nat → Nat} (counted : Counted spec tabs links) (tape : FlockComplete.Tape) :
    FlockComplete.sessionP ch hs spec tabs trs tape =
      graphSession plainProofs tabs plainSchedule (fun schs => plainSession ch spec tabs links schs tape.salt) trs >>= fun r =>
        printed hs spec (fun i n => FlockVBridge.Family.encodeProof (FlockComplete.shapeOf tabs[i]! r.1[i]! n)) r.2 := by
  rw [sessionP_eq ch spec tabs trs hashed whole, graphSession_eq plainProofs tabs plainSchedule ch spec tape.salt _
    (plainParty ch tabs tape.salt) trs fun schs c => plainSession_eval ch spec tabs links schs tape.salt trs c counted _ rfl rfl]

/-- **Masked Flock's session is the same program at `maskedParty`, printed.** -/
theorem sessionPZk_eq (named : ∀ i < tabs.size, tabs[i]!.merkle.Named) (whole : spec.tables.size = tabs.size)
    (words : Array (List Nat)) (tape : TapeZk) :
    FlockComplete.sessionPZk ch (Hashes.ofSha512 Sha512.hash) spec tabs words trs tape =
      wholeSession ch spec tabs tape.salt maskedSchedule (maskedParty ch spec tabs tape fun i points =>
          FlockComplete.MaskRank.maskRankOk points words[i]!) trs >>= fun r =>
        printed (Hashes.ofSha512 Sha512.hash) spec (fun i n =>
          FlockSoundness.Discharge.ZkView.encZk (FlockComplete.shapeZk tabs[i]! r.1[i]!.1 n)) r.2 := by
  unfold FlockComplete.sessionPZk wholeSession
  simp only [bind_assoc, pure_bind]
  refine mapM_bind_congr maskedSchedule tabs _ _ fun schs ok => ?_
  have deep : ∀ i < tabs.size, 2 ≤ schs[i]!.1.levels.size := fun i hi => schedule_deep (ok i hi)
  generalize hp : maskedParty ch spec tabs tape (fun i points => FlockComplete.MaskRank.maskRankOk points words[i]!) schs = party
  refine (congrArg (· >>= _) (mapM_range _ _ (fun i => tableCommit tabs party tape.salt i (packs tabs trs)[i]!) fun i hi => by
    subst hp
    exact commitRowsP_eq _ _ _ _ _ (hashed_named _ (named i hi)).leaf (hashed_named _ (named i hi)).node)).trans ?_
  simp only [pure_bind, session, linked, bind_assoc]
  refine bind_congr fun coin => ?_
  refine (forIn_places_follow (fun s : Kept Zk.ZkProof => (s.1, s.2.map fun s =>
      FlockSoundness.Discharge.ZkView.encZk (FlockComplete.shapeZk tabs[s.1]! schs[s.1]!.1 s.2.1) s.2.2)) spec.repStreams
    (#[], #[]) (turn ch spec tabs party trs (packs tabs trs) (commits tabs party tape.salt (packs tabs trs))
      (pointsOf spec coin)) (by simp) fun k s hk => ?_).trans ?_
  · have hi := whole ▸ stream_table spec hk
    unfold turn
    generalize spec.repStreams[k]! = x at hi ⊢
    obtain ⟨i, r, name⟩ := x
    simp only [map_eq_pure_bind, bind_assoc, pure_bind, innerCommitP_eq]
    refine bind_congr fun extras => ?_
    subst hp
    have rep := repPZk_eq ch tabs[i]! schs[i]!.1 (named i hi) (deep i hi) (maskingAt tabs tape schs i r) (domainOf spec i r)
      trs[i]! (packs tabs trs)[i]! (commits tabs (maskedParty ch spec tabs tape (fun i points =>
        FlockComplete.MaskRank.maskRankOk points words[i]!) schs) tape.salt (packs tabs trs))[i]! extras
      (padsAt tabs tape schs i r) (padsCommitted (padsAt tabs tape schs i r) (tape.innerSalt i r)) rfl rfl
      (tape.salt i r) (tape.nonce i r) (priorPoints tabs[i]! s.1 r) words[i]!
    refine (congrArg (fun p : PM C Zk.ZkProof => p.run (Transcript.init #[] (domainOf spec i r)) >>= _) rep).trans ?_
    refine bind_congr fun d => ?_
    simp only [Array.map_push]
  · rfl

/-- **Masked Flock's deployed session is its graph's evaluation, then printing.** -/
theorem sessionPZk_graph (named : ∀ i < tabs.size, tabs[i]!.merkle.Named) (whole : spec.tables.size = tabs.size)
    {links : Nat → Nat} (counted : Counted spec tabs links) (words : Array (List Nat)) (tape : TapeZk) :
    FlockComplete.sessionPZk ch (Hashes.ofSha512 Sha512.hash) spec tabs words trs tape =
      graphSession maskedProofs tabs maskedSchedule (maskedSession ch spec tabs links tape fun i points =>
          FlockComplete.MaskRank.maskRankOk points words[i]!) trs >>= fun r =>
        printed (Hashes.ofSha512 Sha512.hash) spec (fun i n =>
          FlockSoundness.Discharge.ZkView.encZk (FlockComplete.shapeZk tabs[i]! r.1[i]!.1 n)) r.2 := by
  rw [sessionPZk_eq ch spec tabs trs named whole, graphSession_eq maskedProofs tabs maskedSchedule ch spec tape.salt _
    (maskedParty ch spec tabs tape _) trs fun schs c => maskedSession_eval ch spec tabs links tape _ schs trs c counted _ rfl rfl]

end FlockArgument.Prover
