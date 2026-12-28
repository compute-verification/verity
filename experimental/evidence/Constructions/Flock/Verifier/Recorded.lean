import evidence.Constructions.Flock.Verifier.QueriesGraph

/-! How much the opening records before its final check. Each out-of-domain
    sample and each level's queries leave one entry in the state, and the
    schedule alone fixes how many there are, so the final check's loops
    have static counts. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open _root_.Flock.Transcript
open _root_.Flock.Zk (Level0)
open Verity.Local

/-- The state s' has `oods` samples more than s, and `rows` more levels, each
    given by the number of its queries. -/
def More (oods : Nat) (rows : List Nat) (s s' : LState) : Prop :=
  s'.oods.size = s.oods.size + oods ∧
    s'.conss.toList.map (·.pos.size) = s.conss.toList.map (·.pos.size) ++ rows

theorem More.trans {a b : Nat} {k l : List Nat} {s t u : LState} (h : More a k s t) (g : More b l t u) :
    More (a+b) (k++l) s u :=
  ⟨by rw [g.1,h.1,Nat.add_assoc],by rw [g.2,h.2,List.append_assoc]⟩

theorem More.none (s s' : LState) (h : s'.oods = s.oods) (g : s'.conss = s.conss) : More 0 [] s s' :=
  ⟨by rw [h]; rfl,by rw [g,List.append_nil]⟩

/-- What a part of the opening records when it is accepted from s. -/
def Records {α : Type} (s : LState × Transcript) (x : LM α) (oods : Nat) (rows : List Nat) : Prop :=
  ∀ r, go x s = .ok r → More oods rows s.1 r.1.2

section Laws
variable {α β : Type} {s : LState × Transcript} {b : Nat} {l : List Nat}

theorem records_bind {x : LM α} {f : α → LM β} {a : Nat} {k : List Nat} (h : Records s x a k)
    (g : ∀ m, go x s = .ok m → Records (after_ m) (f m.1.1) b l) : Records s (x >>= f) (a+b) (k++l) := by
  intro r e
  rw [go_bind] at e
  obtain ⟨m,first,e⟩ := bind_ok e
  exact (h m first).trans (g m first r e)

/-- A part that records nothing, then one that does. -/
theorem quiet {x : LM α} {f : α → LM β} (h : Records s x 0 []) (g : ∀ m, go x s = .ok m → Records (after_ m) (f m.1.1) b l) :
    Records s (x >>= f) b l := by
  have := records_bind h g
  rwa [Nat.zero_add,List.nil_append] at this

/-- One that does, then a part that records nothing. -/
theorem then_quiet {x : LM α} {f : α → LM β} (h : Records s x b l) (g : ∀ m, go x s = .ok m → Records (after_ m) (f m.1.1) 0 []) :
    Records s (x >>= f) b l := by
  have := records_bind h g
  rwa [Nat.add_zero,List.append_nil] at this

theorem records_pure (a : α) : Records s (pure a) 0 [] := by
  intro r e
  cases e
  exact .none _ _ rfl rfl

theorem records_throw (e : String) : Records s (throw e : LM α) b l := by
  intro r h
  cases h

theorem records_refused (e : String) (f : α → LM β) : Records s (throw e >>= f) b l := records_throw e

theorem records_lift (x : TM α) : Records s (lift x) 0 [] := by
  intro r e
  simp only [go,lift,StateT.run_lift,StateT.run_bind,StateT.run_pure] at e
  obtain ⟨m,_,e⟩ := bind_ok e
  cases e
  exact .none _ _ rfl rfl

theorem records_demand (x : V α) : Records s (demand x) 0 [] := by
  cases x
  · exact records_throw _
  · exact records_pure _

theorem records_modify {f : LState → LState} (h : More b l s.1 (f s.1)) : Records s (modify f) b l := by
  intro r e
  cases e
  exact h

theorem records_set {t : LState} (h : More b l s.1 t) : Records s (set t : LM Unit) b l := by
  intro r e
  cases e
  exact h

/-- A part that reads the state. -/
theorem records_get {f : LState → LM α} (h : Records s (f s.1) b l) : Records s (get >>= f) b l := h

theorem records_nonce {xs : Array UInt64} {i : Nat} {what : String} {f : UInt64 → LM α} (h : ∀ n, Records s (f n) b l) :
    Records s (nonceFrom xs i what >>= f) b l := by
  unfold nonceFrom
  cases xs[i]? with
  | none => exact records_throw _
  | some n => exact h n

theorem records_steps {σ : Type} (step : Nat → σ → LM σ) (a : Nat → Nat) (k : Nat → List Nat) (n : Nat)
    (each : ∀ i c s, i < n → Records s (step i c) (a i) (k i)) (c : σ) :
    Records s (steps step n c) ((List.range' 0 n).map a).sum ((List.range' 0 n).flatMap k) := by
  have below : ∀ i ∈ List.range' 0 n, i < n := fun i h => by simpa using h
  unfold steps
  generalize List.range' 0 n = is at below ⊢
  induction is generalizing s c with
  | nil => exact records_pure c
  | cons i is ih =>
    simp only [List.foldlM_cons,List.map_cons,List.sum_cons,List.flatMap_cons]
    exact records_bind (each i c s (below i (by simp))) fun m _ => ih m.1.1 fun i h => below i (by simp [h])

/-- A loop whose steps record nothing. -/
theorem records_quiet {σ : Type} (step : Nat → σ → LM σ) (each : ∀ i c s, Records s (step i c) 0 []) (n : Nat) (c : σ) :
    Records s (steps step n c) 0 [] := by
  unfold steps
  induction List.range' 0 n generalizing s c with
  | nil => exact records_pure c
  | cons i is ih =>
    simp only [List.foldlM_cons]
    exact quiet (each i c s) fun m _ => ih m.1.1
end Laws

variable (p : LigeritoProof) (s : LState × Transcript)

theorem records_message : Records s (nextMsg p) 0 [] := by
  refine records_get ?_
  split
  · exact records_throw _
  · exact quiet (records_set (.none _ _ rfl rfl)) fun _ _ => quiet (records_lift _) fun _ _ => quiet (records_lift _) fun _ _ =>
      records_pure _

theorem records_value : Records s (nextOod p) 0 [] := by
  refine records_get ?_
  split
  · exact records_throw _
  · exact quiet (records_set (.none _ _ rfl rfl)) fun _ _ => records_pure _

theorem records_claim : Records s (claimPow p) 0 [] :=
  records_get <| records_nonce fun _ => quiet (records_set (.none _ _ rfl rfl)) fun _ _ => records_lift _

theorem more_sample (s : LState) (o : OodCtx) (c : F256) : More 1 [] s { s with s := c, oods := s.oods.push o } :=
  ⟨Array.size_push _,(List.append_nil _).symm⟩

theorem records_first (n : Nat) : Records s (firstSample p n) 1 [] :=
  quiet (records_lift _) fun _ _ => quiet (records_value p _) fun _ _ => quiet (records_lift _) fun _ _ =>
    quiet (records_claim p _) fun _ _ => quiet (records_lift _) fun _ _ =>
    then_quiet (records_modify ⟨Array.size_push _,(List.append_nil _).symm⟩) fun _ _ =>
    quiet (records_message p _) fun _ _ => records_modify (.none _ _ rfl rfl)

theorem records_sample (dim level : Nat) : Records s (oodIntro p dim level) 1 [] :=
  quiet (records_lift _) fun _ _ => quiet (records_value p _) fun _ _ => quiet (records_lift _) fun _ _ =>
    quiet (records_message p _) fun _ _ => quiet (records_claim p _) fun _ _ => quiet (records_lift _) fun _ _ =>
    records_modify ⟨Array.size_push _,(List.append_nil _).symm⟩

theorem records_next (cap : Array ByteArray) (dim level : Nat) : Records s (nextLevel p cap dim level) 2 [] :=
  quiet (records_lift _) fun _ _ =>
    records_bind (a := 1) (b := 1) (k := []) (l := []) (records_sample p _ _ _) fun _ _ => records_sample p _ _ _

theorem records_blind (zl : Level0) : Records s (blind zl) 0 [] := by
  refine quiet (records_lift _) fun _ _ => quiet (records_lift _) fun _ _ => quiet (records_lift _) fun _ _ =>
    quiet (records_lift _) fun _ _ => ?_
  split
  · exact quiet (records_throw _) fun _ _ => quiet (records_lift _) fun _ _ => quiet (records_lift _) fun _ _ =>
      quiet (records_lift _) fun _ _ => quiet (records_modify (.none _ _ rfl rfl)) fun _ _ => records_pure _
  · exact quiet (records_lift _) fun _ _ => quiet (records_lift _) fun _ _ =>
      quiet (records_lift _) fun _ _ => quiet (records_modify (.none _ _ rfl rfl)) fun _ _ => records_pure _

theorem records_lane (hide : Option Level0) (last : Bool) (now : Lanes) : Records s (laneRound hide p last now) 0 [] := by
  unfold laneRound
  refine quiet (records_lift _) fun _ _ => quiet (records_modify (.none _ _ rfl rfl)) fun _ _ => ?_
  have rest : ∀ s (rho : F256 × F256) (r : F256), Records s (do
      let m ← nextMsg p
      modify fun st => { st with q := Poly.ofMsg m st.s }
      return (now.1.push r,rho)) 0 [] := fun _ _ _ =>
    quiet (records_message p _) fun _ _ => quiet (records_modify (.none _ _ rfl rfl)) fun _ _ => records_pure _
  dsimp only
  split
  · exact quiet (records_blind _ _) fun _ _ => rest _ _ _
  · exact quiet (records_pure _) fun _ _ => rest _ _ _

theorem records_queries (ms : MerkleScheme) (lv : Level) (cap : Array ByteArray) (opened : LevelProof)
    (lanes : Nat) (width : Array F128 → Nat) (fold : Array F256) :
    Records s (queries ms p lv cap opened lanes width fold) 0 [] := by
  refine quiet (quiet ?_ fun _ _ => records_pure _) fun _ _ => quiet (records_demand _) fun _ _ => records_pure _
  exact records_get <| records_nonce fun _ => records_nonce fun _ => quiet (records_set (.none _ _ rfl rfl)) fun _ _ =>
    quiet (records_lift _) fun _ _ => quiet (records_lift _) fun _ _ => quiet (records_lift _) fun _ _ =>
    quiet (records_lift _) fun _ _ => records_pure _

theorem records_batch (e : F256) (cols level : Nat) (q : Queries) : Records s (batch p e cols level q) 0 [q.1.size] :=
  quiet (records_message p _) fun _ _ => quiet (records_claim p _) fun _ _ => quiet (records_lift _) fun _ _ =>
    records_modify ⟨rfl,by simp⟩

theorem records_batchLast (e : F256) (cols level : Nat) (q : Queries) : Records s (batchLast p e cols level q) 0 [q.1.size] :=
  quiet (records_claim p _) fun _ _ => quiet (records_lift _) fun _ _ => records_modify ⟨rfl,by simp⟩

/-- A level's queries are as many as its strata say. -/
theorem queries_count (ms : MerkleScheme) (lv : Level) (cap : Array ByteArray) (opened : LevelProof) (lanes : Nat)
    (width : Array F128 → Nat) (fold : Array F256) (r : ((Queries × F256) × LState) × Transcript)
    (h : go (queries ms p lv cap opened lanes width fold) s = .ok r) : r.1.1.1.1.size = queryCount lv := by
  rw [queries,go_bind] at h
  obtain ⟨d,drawn,h⟩ := bind_ok h
  rw [go_bind] at h
  obtain ⟨u,_,h⟩ := bind_ok h
  cases h
  rw [drawQueries,go_bind] at drawn
  obtain ⟨c,_,drawn⟩ := bind_ok drawn
  cases drawn
  exact positions_size lv _

theorem records_word (ext : Nat) : Records s (finalWord p ext) 0 [] := by
  unfold finalWord
  refine records_get ?_
  have word : ∀ s, Records s (forIn (m := LM) p.finalProof.yr PUnit.unit fun w _ => do
      lift (absorbF w)
      pure (ForInStep.yield PUnit.unit)) 0 [] := fun s => by
    rw [forIn_places (m := LM) _ _ _ (fun w _ => lift (absorbF w)) fun _ _ => (map_eq_pure_bind ..).symm]
    exact records_quiet _ (fun _ _ _ => records_lift _) _ _
  dsimp only
  split
  · exact records_refused _ _
  · split
    · exact records_refused _ _
    · exact quiet (word _) fun _ _ => records_pure _

/-- The samples a level above 0 records: two of its own, unless it is the last. -/
def sampleCount (sch : _root_.Flock.Schedule) (i : Nat) : Nat := if i + 1 < sch.levels.size - 1 then 2 else 0

theorem records_level (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (i : Nat) (below : i < sch.levels.size - 1)
    (levels : Array (Array F256)) :
    Records s (levelRound ms sch p i levels) (sampleCount sch i) [queryCount (lvl sch (i+1))] := by
  refine quiet (records_demand _) fun _ _ => quiet (records_quiet _ (fun _ _ _ => records_lane p _ _ _ _) _ _) fun _ _ => ?_
  unfold sampleCount
  dsimp only
  split
  · refine records_bind (a := 2) (b := 0) (k := []) (records_next p _ _ _ _) fun _ _ =>
      quiet (records_queries p _ _ _ _ _ _ _ _) fun r done => ?_
    rw [← queries_count p _ _ _ _ _ _ _ _ _ done]
    exact then_quiet (records_batch p _ _ _ _ _) fun _ _ => quiet (records_demand _) fun _ _ => records_pure _
  · have last : i + 1 = sch.levels.size - 1 := by omega
    refine quiet (records_word p _ _) fun _ _ => quiet (records_queries p _ _ _ _ _ _ _ _) fun r done => ?_
    rw [last,← queries_count p _ _ _ _ _ _ _ _ _ done]
    exact then_quiet (records_batchLast p _ _ _ _ _) fun _ _ => records_pure _

/-- The out-of-domain samples of an opening, and its levels. -/
def oodCount (sch : _root_.Flock.Schedule) : Nat := 3 + 2*(sch.levels.size - 1 - 1)
def rowCount (sch : _root_.Flock.Schedule) : Nat := sch.levels.size - 1 + 1

/-- What the state holds at the final check. -/
structure Recorded (sch : _root_.Flock.Schedule) (st : LState) : Prop where
  oods : st.oods.size = oodCount sch
  rows : st.conss.size = rowCount sch
  queries : ∀ c, c < rowCount sch → (st.conss[c]!).pos.size = queryCount (lvl sch c)

theorem sample_sum (R n : Nat) (h : n ≤ R) :
    ((List.range' 0 n).map fun i => if i + 1 < R then 2 else 0).sum = 2*(min n (R-1)) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range'_1_concat,List.map_append,List.sum_append,ih (by omega)]
    simp only [List.map_cons,List.map_nil,List.sum_cons,List.sum_nil,Nat.zero_add]
    split <;> omega

/-- Level 0 and the levels above leave what the schedule says. -/
theorem recorded (sch : _root_.Flock.Schedule) (T : F128) (st : LState)
    (h : More (3 + ((List.range' 0 (sch.levels.size - 1)).map (sampleCount sch)).sum)
      (queryCount (lvl sch 0) :: (List.range' 0 (sch.levels.size - 1)).flatMap fun i => [queryCount (lvl sch (i+1))])
      (openingInit T) st) : Recorded sch st := by
  obtain ⟨a,b⟩ := h
  have rows : st.conss.toList.map (·.pos.size) = (List.range (rowCount sch)).map fun c => queryCount (lvl sch c) := by
    rw [b,rowCount,List.range_succ_eq_map,List.map_cons,List.map_map,← List.range_eq_range',
      List.map_eq_flatMap (l := List.range (sch.levels.size - 1))]
    rfl
  have size : st.conss.size = rowCount sch := by simpa using congrArg List.length rows
  refine ⟨?_,size,fun c below => ?_⟩
  · rw [a]
    unfold sampleCount
    rw [sample_sum _ _ (Nat.le_refl _)]
    simp only [openingInit,oodCount,Array.size_empty]
    omega
  · have := congrArg (·[c]?) rows
    simp [below,size] at this
    simpa [getElem!_def,below,size] using this

end Verity.Flock.Argument.Verifier
