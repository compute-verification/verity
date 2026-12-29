import Proofs.Flock.Argument.Prover.Open
import Proofs.Flock.Argument.Prover.Reduce
import Flock.With.Eq

/-!
# The plain opening is the deployed prover model's

The deployed model's Ligerito prover (`FlockComplete.ligeritoP`) keeps the tables and the proof's lists in one state
(`LigState`) over its transcript; `opening` (`evidence/Constructions/Flock/Prover/OpenSteps.lean`) passes the tables on as
a `Front` and holds the lists with the transcript (`Sent`). The two states are the same, so a model program from a front
is an opening's program (`within`), and the model's text rewrites into `opening`.
-/

set_option autoImplicit false

namespace FlockArgument.Prover

open Flock Transcript
open FlockComplete (LP LigState)
open Verity.Flock.Argument.Prover hiding tableOf
open Verity.Flock.Argument.Verifier (lvl remaining positions_size)
open Verity.Local (steps steps_map)

variable {C : Type} (ch : Channel C)

section Within
variable {α β σ : Type}

/-- The model's state at a front and what was sent. -/
def stateOf (f : Front) (s : Sent) : LigState :=
  ⟨f.word, f.weight, s.messages, s.oods, s.queryNonces, s.consistencyNonces, s.claimNonces⟩

/-- **The model's program from the front `f`**, as the opening's: it returns its result and the front it leaves. -/
def within (y : LP (StateT C V) β) (f : Front) : OM C (β × Front) := fun s => do
  let r ← (y.run (stateOf f s)).run s.transcript
  return ((r.1.1, ⟨r.1.2.tab, r.1.2.w⟩), ⟨r.1.2.msgs, r.1.2.oods, r.1.2.qn, r.1.2.cn, r.1.2.cbn, r.2⟩)

theorem within_run (y : LP (StateT C V) β) (f : Front) (s : Sent) : (within y f).run s =
    (y.run (stateOf f s)).run s.transcript >>= fun r =>
      pure ((r.1.1, ⟨r.1.2.tab, r.1.2.w⟩), ⟨r.1.2.msgs, r.1.2.oods, r.1.2.qn, r.1.2.cn, r.1.2.cbn, r.2⟩) := rfl

theorem act_run (x : PM C α) (s : Sent) :
    (act x).run s = x.run s.transcript >>= fun r => pure (r.1, { s with transcript := r.2 }) := rfl

theorem within_bind (y : LP (StateT C V) α) (k : α → LP (StateT C V) β) (f : Front) :
    within (y >>= k) f = within y f >>= fun r => within (k r.1) r.2 := by
  refine StateT.ext fun s => ?_
  simp only [within_run, StateT.run_bind, bind_assoc, pure_bind]
  rfl

theorem within_pure (b : β) (f : Front) : within (pure b : LP (StateT C V) β) f = pure (b, f) := rfl

theorem within_lift (y : PM C β) (f : Front) : within (FlockComplete.liftT y) f = act y >>= fun b => pure (b, f) := by
  refine StateT.ext fun s => ?_
  simp only [within_run, act_run, FlockComplete.liftT, StateT.run_lift, StateT.run_bind, StateT.run_pure, bind_assoc,
    pure_bind]
  rfl

theorem within_get (f : Front) : within (get : LP (StateT C V) LigState) f = get >>= fun s => pure (stateOf f s, f) := rfl

/-- A state read of nothing. Not by `rfl` alone: `simp` would leave the kernel to unfold the whole program. -/
theorem get_unread (x : OM C β) : (get >>= fun _ => x) = x := StateT.ext fun _ => rfl

theorem within_batch (v : Array F256) (b : F128) (f : Front) :
    within (modify fun st : LigState => { st with w := batched st.w v b } : LP (StateT C V) PUnit) f =
      pure (⟨⟩, ⟨f.word, batched f.weight v b⟩) := rfl

theorem within_fold (r : F256) (f : Front) :
    within (modify fun st : LigState => { st with tab := fold r st.tab, w := fold r st.w } : LP (StateT C V) PUnit) f =
      pure (⟨⟩, ⟨fold r f.word, fold r f.weight⟩) := rfl

theorem within_split (f : Front) :
    within (modify fun st : LigState => { st with tab := embedded (halves st.tab), w := lifted st.w } :
      LP (StateT C V) PUnit) f = pure (⟨⟩, ⟨embedded (halves f.word), lifted f.weight⟩) := rfl

theorem within_oods (y : F128) (f : Front) :
    within (modify fun st : LigState => { st with oods := st.oods.push y } : LP (StateT C V) PUnit) f =
      (modify fun s => { s with oods := s.oods.push y }) >>= fun u => pure (u, f) := rfl

theorem within_message (m : F256 × F256) (f : Front) :
    within (FlockComplete.sendMsg m : LP (StateT C V) Unit) f = sendMessage m >>= fun u => pure (u, f) := by
  simp only [FlockComplete.sendMsg, within_bind, within_lift, sendMessage, put, bind_assoc, pure_bind]
  rfl

variable (nonce : Nat → Nat → UInt64)

theorem within_queryNonce (f : Front) :
    within (FlockComplete.powP nonce 0 : LP (StateT C V) Unit) f = queryNonce >>= fun u => pure (u, f) := by
  simp only [FlockComplete.powP, within_bind, within_lift, queryNonce, put, bind_assoc]; rfl
theorem within_consistencyNonce (f : Front) :
    within (FlockComplete.powP nonce 1 : LP (StateT C V) Unit) f = consistencyNonce >>= fun u => pure (u, f) := by
  simp only [FlockComplete.powP, within_bind, within_lift, consistencyNonce, put, bind_assoc]; rfl
theorem within_claimNonce (f : Front) :
    within (FlockComplete.powP nonce 2 : LP (StateT C V) Unit) f = claimNonce >>= fun u => pure (u, f) := by
  simp only [FlockComplete.powP, within_bind, within_lift, claimNonce, put, bind_assoc]; rfl

theorem act_bind (x : PM C α) (k : α → PM C β) : act (x >>= k) = act x >>= fun a => act (k a) := by
  refine StateT.ext fun s => ?_
  simp only [act_run, StateT.run_bind, bind_assoc, pure_bind]

theorem act_pure (a : α) : act (pure a : PM C α) = pure a := rfl

/-- Nothing to put. -/
theorem put_pure : put (C := C) (pure ()) = pure () := rfl

theorem act_sample : act (FlockComplete.sampleP (asksOf ch)) = draw ch 1 1 >>= fun c => pure (c.getD 0 0) := by
  simp only [FlockComplete.sampleP, act_bind, act_pure]; rfl
theorem act_sampleVec (n : Nat) : act (FlockComplete.sampleVecP (asksOf ch) n) = draw ch 2 n := rfl
theorem act_sampleK : act (FlockComplete.sampleKP (asksOf ch)) = draw ch 2 2 >>= fun c => pure (coinOf c) := by
  simp only [FlockComplete.sampleKP, act_bind, act_pure]; rfl
theorem act_put (x : TM Unit) : act (liftTM x : PM C Unit) = put x := rfl

/-- **A loop** through the states `φ i s` and the fronts `ψ s`, up to a last part of its own. -/
theorem within_loop (body : Nat → β → LP (StateT C V) (ForInStep β)) (φ : Nat → σ → β) (ψ : σ → Front)
    (step : Nat → σ → OM C σ) (tail : List Nat) {n : Nat} {a : β} {f : Front} {s : σ} (start : a = φ 0 s) (front : f = ψ s)
    (each : ∀ i s, i < n → within (body i (φ i s)) (ψ s) = step i s >>= fun s => pure (.yield (φ (i + 1) s), ψ s)) :
    within (forIn (List.range' 0 n ++ tail) a body) f =
      steps step n s >>= fun s => within (forIn tail (φ n s) body) (ψ s) := by
  subst start front
  unfold steps
  suffices h : ∀ k i s, i + k = n → within (forIn (List.range' i k ++ tail) (φ i s) body) (ψ s) =
      (List.range' i k).foldlM (fun s i => step i s) s >>= fun s => within (forIn tail (φ n s) body) (ψ s) from
    h n 0 s (by omega)
  intro k
  induction k with
  | zero => rintro i s rfl; simp
  | succ k ih =>
    intro i s h
    simp only [List.range'_succ, List.cons_append, List.forIn_cons, List.foldlM_cons, within_bind, each i s (by omega),
      bind_assoc, pure_bind]
    exact bind_congr fun s => ih (i + 1) s (by omega)

/-- The loop, then what follows it. -/
theorem loop_bind {γ : Type} {body : Nat → β → LP (StateT C V) (ForInStep β)} (φ : Nat → σ → β) (ψ : σ → Front)
    (step : Nat → σ → OM C σ) {tail : List Nat} {n : Nat} {a : β} {f : Front} {s : σ} {K : β × Front → OM C γ} {x : OM C γ}
    (start : a = φ 0 s) (front : f = ψ s)
    (each : ∀ i s, i < n → within (body i (φ i s)) (ψ s) = step i s >>= fun s => pure (.yield (φ (i + 1) s), ψ s))
    (rest : (steps step n s >>= fun s => within (forIn tail (φ n s) body) (ψ s) >>= K) = x) :
    within (forIn (List.range' 0 n ++ tail) a body) f >>= K = x := by
  rw [within_loop body φ ψ step tail start front each, bind_assoc, rest]

theorem range_forIn (n : Nat) (a : β) (body : Nat → β → LP (StateT C V) (ForInStep β)) :
    forIn [0:n] a body = forIn (List.range' 0 n ++ []) a body := by
  rw [Std.Legacy.Range.forIn_eq_forIn_range']; simp

/-- A loop whose last round is its own. -/
theorem range_forIn_last (n : Nat) (a : β) (body : Nat → β → LP (StateT C V) (ForInStep β)) :
    forIn [0:n + 1] a body = forIn (List.range' 0 n ++ [n]) a body := by
  rw [Std.Legacy.Range.forIn_eq_forIn_range']; simp [List.range'_concat]

theorem within_one (body : Nat → β → LP (StateT C V) (ForInStep β)) (i : Nat) (a : β) (f : Front) :
    within (forIn [i] a body) f = within (body i a) f >>= fun r => pure (r.1.value, r.2) := by
  simp only [List.forIn_cons, List.forIn_nil, within_bind]
  exact bind_congr fun r => by rcases r with ⟨_ | _, _⟩ <;> rfl

theorem steps_succ {m : Type → Type} [Monad m] [LawfulMonad m] (step : Nat → σ → m σ) (n : Nat) (s : σ) :
    steps step (n + 1) s = steps step n s >>= step n := by
  simp only [steps, List.range'_concat, List.foldlM_append, List.foldlM_cons, List.foldlM_nil, bind_pure, Nat.zero_add,
    Nat.one_mul]

theorem steps_two {m : Type → Type} [Monad m] [LawfulMonad m] (step : Nat → σ → m σ) (s : σ) :
    steps step 2 s = step 0 s >>= step 1 := by
  rw [steps_succ, steps_succ]; exact congrArg (· >>= _) (pure_bind ..)

theorem put_bind (x : TM α) (k : α → TM Unit) :
    put (C := C) (x >>= k) = act (liftTM x) >>= fun a => put (k a) := by
  unfold put
  rw [← act_bind]
  congr 1
  refine StateT.ext fun t => ?_
  rw [StateT.run_bind]
  change (monadLift ((x >>= k) t) : StateT C V _) = monadLift (x t) >>= fun r => monadLift (k r.1 r.2)
  rw [show (x >>= k) t = x t >>= fun r => k r.1 r.2 from rfl]
  cases x t <;> rfl

/-- Elements absorbed one by one. -/
theorem within_absorbAll (xs : Array F128) (f : Front) :
    within (C := C) (forIn xs PUnit.unit fun x (_ : PUnit) => do
        FlockComplete.liftT (liftTM (absorbF x))
        pure (ForInStep.yield PUnit.unit)) f = put (xs.forM absorbF) >>= fun u => pure (u, f) := by
  rw [← Array.forIn_toList, Array.forM, ← Array.foldlM_toList]
  induction xs.toList with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.forIn_cons, List.foldlM_cons, within_bind, within_lift, bind_assoc, pure_bind, ih, put_bind, act_put]

end Within

section Tables
theorem mleF_eq : FlockComplete.mleF = valueAt := rfl
theorem roundPoly_eq : FlockComplete.roundPoly = roundMessage := rfl
theorem embedF_eq : FlockComplete.embedF = embedded := rfl
theorem addScaled_eq : FlockComplete.addScaled = batched := rfl
theorem foldK_eq : FlockComplete.foldK = fold := rfl
theorem splitK_eq : FlockComplete.splitK = halves := rfl
theorem liftU_eq : FlockComplete.liftU = lifted := rfl
theorem consW_eq : FlockComplete.consW = rowWeight := rfl

theorem tableOf_eq (w : Array F256) : w.map F256.c0 = Verity.Flock.Argument.Prover.tableOf w := rfl
theorem halves_eq (w : Array F256) : w.foldl (fun acc v => (acc.push v.c0).push v.c1) #[] = halves w := rfl
theorem cap_eq (cm : Committed) : cm.model.cap = cm.cap := rfl
theorem flat_eq (cap : Array ByteArray) : put (C := C) (absorbBytes (FlockComplete.flat cap)) = sendCap cap := rfl

theorem tableOf_embedded (g : Array F128) : Verity.Flock.Argument.Prover.tableOf (embedded g) = g := by
  apply Array.ext <;> simp [Verity.Flock.Argument.Prover.tableOf, embedded, F256.ofF]
end Tables

/-- Rewrite a text of the model into the opening's actions. -/
macro "translate" "[" ls:Lean.Parser.Tactic.simpLemma,* "]" : tactic => `(tactic|
  simp only [mleF_eq, roundPoly_eq, embedF_eq, addScaled_eq, foldK_eq, splitK_eq, liftU_eq, consW_eq,
    tableOf_eq, halves_eq, cap_eq, flat_eq, stateOf, sendValue, foldLane,
    within_bind, within_pure, within_lift, within_get, within_batch, within_fold, within_split, within_oods,
    within_message, within_queryNonce, within_consistencyNonce, within_claimNonce, act_sample, act_sampleVec, act_sampleK,
    act_put, act_pure, get_unread, bind_assoc, pure_bind, $ls,*])

section Parts
variable (nonce : Nat → Nat → UInt64) (ms : MerkleScheme)

/-- **A challenge** is a lane round. -/
theorem challengeP_lane (last : Bool) (f : Front) :
    within (FlockComplete.challengeP (asksOf ch) last) f = draw ch 2 2 >>= fun c =>
      sendMessage (roundMessage (foldWord last c f.word) (foldWeight last c f.weight)) >>= fun _ =>
      pure (coinOf c, ⟨foldWord last c f.word, foldWeight last c f.weight⟩) := by
  cases last <;> (translate [FlockComplete.challengeP]; rfl)

/-- A level's four lane rounds, the last of its own. -/
theorem lanes_four (last : Nat → Bool) (early : ∀ j < 3, last j = false) (f : Front) :
    lanes ch 4 last f = steps (fun _ => lane ch false) 3 f >>= lane ch (last 3) := by
  simp [lanes, steps, List.range'_succ, early]

/-- **An out-of-domain intro** is a sample batched into the claim. -/
theorem oodIntroP_sampled (g : Array F128) (dim : Nat) (f : Front) :
    within (FlockComplete.oodIntroP (asksOf ch) nonce g dim) f = sampled ch g dim f >>= fun f => pure (⟨⟩, f) := by
  translate [FlockComplete.oodIntroP, sampled, join]

/-- **A level's queries**, their openings and the weight of the sum they enforce. -/
theorem queryP_asked (lv : Level) (cm : Committed) (f : Front) :
    within (FlockComplete.queryP (asksOf ch) nonce ms lv cm.model) f = asked ch ms lv cm >>= fun q => pure (q, f) := by
  translate [FlockComplete.queryP, asked, ← openings_eq, positions_size]

/-- The scheme's own leaf and node, computed through `hs`. -/
structure Hashed (hs : Hashes (StateT C V)) (ms : MerkleScheme) : Prop where
  leaf : ∀ r s, (ms.opsWith hs).leaf r s = pure (ms.leaf r s)
  node : ∀ l r, (ms.opsWith hs).node l r = pure (ms.node l r)

/-- The levels' leaf salts, each fitted to the scheme's salt. -/
def fitted (sch : Schedule) (salt : Nat → Nat → ByteArray) : Array (Array ByteArray) :=
  (Array.range sch.levels.size).map fun l =>
    (Array.range (2 ^ (lvl sch l).d)).map fun q => FlockComplete.fitBytes ms.saltBytes (salt l q)

/-- **A commitment** sends nothing. -/
theorem commitP_commitTo {hs : Hashes (StateT C V)} (hashed : Hashed hs ms) (sch : Schedule) (salt : Nat → Nat → ByteArray)
    (a : Nat) (ha : a < sch.levels.size) (g : Array F128) :
    (StateT.lift (FlockComplete.commitP hs ms (sch.levels.getD a default) g (salt a)) : PM C _) =
      pure (commitTo ms (lvl sch a) (fitted ms sch salt)[a]! g).model := by
  rw [commitP_eq ms hs _ g _ hashed.leaf hashed.node]
  simp only [commitTo, fitted, getElem!_pos, Array.size_map, Array.size_range, ha, Array.getElem_map, Array.getElem_range]
  rfl

end Parts

section Whole
variable {α β : Type}

/-- An opening's program, of its transcript alone: it starts with nothing sent. -/
def bare (x : OM C α) : PM C α := fun t => (fun r => (r.1, r.2.transcript)) <$> x.run { transcript := t }

theorem bare_run (x : OM C α) (t : Transcript) :
    (bare x).run t = (fun r => (r.1, r.2.transcript)) <$> x.run { transcript := t } := rfl

theorem bare_put (a : TM Unit) (x : Unit → OM C α) : bare (put a >>= x) = liftTM a >>= fun u => bare (x u) := by
  refine StateT.ext fun t => ?_
  simp only [bare_run, put, act_run, StateT.run_bind, map_eq_pure_bind, bind_assoc, pure_bind]

/-- The model's program run from two tables, then the rest. -/
theorem run_bare (y : LP (StateT C V) β) (w v : Array F256) (K : β × LigState → PM C α) :
    (y.run { tab := w, w := v } >>= K) =
      bare (within y ⟨w, v⟩ >>= fun r => get >>= fun s => act (K (r.1, stateOf r.2 s))) := by
  refine StateT.ext fun t => ?_
  simp only [bare_run, within_run, act_run, StateT.run_bind, StateT.run_get, map_eq_pure_bind, bind_assoc, pure_bind]
  exact bind_congr fun r => (bind_pure _).symm

variable (nonce : Nat → Nat → UInt64) (ms : MerkleScheme) (sch : Schedule)

/-- A standing with one more opening ahead of the others. -/
def withFirst (o : LevelProof) (s : Standing) : Standing := { s with proofs := #[o] ++ s.proofs }

theorem proofOf_first (cap : Array ByteArray) (caps : Array (Array ByteArray)) (o : LevelProof) (ps : Array LevelProof)
    (last : FinalProof) (s : Sent) : proofOf cap caps (#[o] ++ ps) last s =
      ⟨cap, o, caps, ps, last, s.messages, s.queryNonces, s.oods, s.claimNonces, s.consistencyNonces⟩ := by
  have : (#[o] ++ ps).extract 1 (#[o] ++ ps).size = ps := by apply Array.ext' <;> simp
  have first : (#[o] ++ ps)[0]! = o := by rw [getElem!_pos _ 0 (by simp; omega), Array.getElem_append_left (by simp)]; rfl
  simp only [proofOf, this, first]

/-- The levels read none of the openings before theirs. -/
theorem levels_first (salts : Array (Array ByteArray)) (n : Nat) (f : Front) (held : Committed)
    (caps : Array (Array ByteArray)) (o : LevelProof) :
    steps (level ch ms sch salts) n ⟨f, held, caps, #[].push o⟩ =
      withFirst o <$> steps (level ch ms sch salts) n ⟨f, held, caps, #[]⟩ :=
  steps_map (withFirst o) n ⟨f, held, caps, #[]⟩ _ _ fun i s => by
    simp only [level, rise, withFirst, map_eq_pure_bind, bind_assoc, pure_bind, Array.append_push]

set_option hygiene false in
/-- What follows level 0's lane rounds is one text in `ligeritoP` and `ligeritoPZk`: it is `openFrom`. -/
macro "opening_rest" : tactic => `(tactic| (
    simp only [openFrom, rise, join, bind_assoc, pure_bind, steps_two]
    refine bind_congr fun _ => bind_congr fun f => bind_congr fun f => bind_congr fun q => bind_congr fun _ =>
      bind_congr fun _ => bind_congr fun b => ?_
    obtain ⟨n, hn⟩ : ∃ n, sch.levels.size = n + 2 := ⟨_, (Nat.sub_add_cancel levels).symm⟩
    simp only [hn, show n + 2 - 1 = n + 1 from rfl, Nat.add_sub_cancel]
    rw [range_forIn_last]
    refine loop_bind (σ := Standing) (fun i s => (remaining sch i, s.held.model, s.caps, s.proofs, (default : FinalProof)))
      (·.front) (level ch ms sch (fitted ms sch salt)) (s := ⟨_, commitTo ms (lvl sch 1) (fitted ms sch salt)[1]! _, _, #[]⟩)
      rfl rfl (fun i s hi => ?_) ?_
    · have more : (i + 1 == n + 1) = false := by simp; omega
      rw [within_bind, range_forIn_last 3]
      refine loop_bind (fun _ _ => #[]) id (fun _ => lane ch false) rfl rfl (fun j s hj => ?_) ?_
      · rw [show (j + 1 == 4) = false by simp; omega]
        translate [challengeP_lane, lane, id, Bool.false_eq_true, ↓reduceIte]
      · translate [level, lanes_four ch (fun j => j + 1 == 4) (by decide), within_one, ForInStep.value, more, id, lane, foldWord,
          foldWeight, tableOf_embedded, rise, join, steps_two, oodIntroP_sampled, queryP_asked,
          commitP_commitTo ms hashed sch salt (i + 2) (by omega), Bool.false_eq_true, ↓reduceIte, Nat.reduceAdd,
          Nat.reduceBEq, Bool.not_false]
        rfl
    · simp only [levels_first, map_eq_pure_bind, bind_assoc, pure_bind]
      refine bind_congr fun s => ?_
      rw [within_one, within_bind, range_forIn_last 3]
      simp only [bind_assoc]
      refine loop_bind (fun _ _ => #[]) id (fun _ => lane ch false) rfl rfl (fun j s hj => ?_) ?_
      · rw [show (j + 1 == 4) = false by simp; omega]
        translate [challengeP_lane, lane, id, Bool.false_eq_true, ↓reduceIte]
      · translate [lastLevel, lanes_four ch (fun _ => false) (by decide), within_one, ForInStep.value, id, lane, foldWord,
          foldWeight, withFirst, queryP_asked, within_absorbAll, beq_self_eq_true, Bool.false_eq_true, ↓reduceIte,
          Nat.reduceAdd, Bool.not_true, proofOf_first]
        rfl))

/-- **The plain opening is the deployed prover model's**: from any transcript, the modelled Ligerito prover over the
channel's answers runs `opening` with nothing sent, and returns its proof and its transcript. -/
theorem ligeritoP_opening {hs : Hashes (StateT C V)} (hashed : Hashed hs ms) (levels : 2 ≤ sch.levels.size) (T : F128)
    (cm : Committed) (g basis : Array F128) (salt : Nat → Nat → ByteArray) :
    FlockComplete.ligeritoP (asksOf ch) hs ms sch T cm.model g basis salt nonce =
      bare (opening ch ms sch (fitted ms sch salt) T cm g basis) := by
  unfold FlockComplete.ligeritoP
  simp only [opening, begin_, put_pure, bind_assoc, pure_bind, ← flat_eq, bare_put, run_bare]
  refine bind_congr fun _ => bind_congr fun _ => bind_congr fun _ => congrArg bare ?_
  translate [oodIntroP_sampled, queryP_asked, commitP_commitTo ms hashed sch salt 1 (by omega)]
  refine bind_congr fun z => bind_congr fun _ => bind_congr fun _ => bind_congr fun _ => bind_congr fun b => ?_
  refine bind_congr fun _ => ?_
  rw [range_forIn]
  refine loop_bind (fun _ _ => PUnit.unit) id (fun j => lane ch (j + 1 == sch.k0)) rfl rfl (fun i s _ => ?_) ?_
  · translate [challengeP_lane, lane, id]
  translate [List.forIn_nil, id]
  refine bind_congr fun f => ?_
  opening_rest
end Whole

/-- **Every registered scheme is hashed through SHA-512.** -/
theorem hashed_named (ms : MerkleScheme) (named : ms.Named) :
    Hashed (C := C) (Hashes.ofSha512 Sha512.hash) ms := by
  have same : ms.opsWith (Hashes.ofSha512 Sha512.hash : Hashes (StateT C V)) = MerkleOps.ofScheme ms := by
    unfold MerkleScheme.opsWith
    rw [With.oracleIds_lookup]
    cases found : MerkleScheme.find? ms.id with
    | none => rfl
    | some s =>
      obtain rfl := named s found
      have listed := List.mem_of_find?_eq_some found
      simp only [MerkleScheme.all, List.mem_cons, List.not_mem_nil, or_false] at listed
      rcases listed with rfl | rfl | rfl | rfl <;> rfl
  exact ⟨fun _ _ => by rw [same]; rfl, fun _ _ => by rw [same]; rfl⟩
end FlockArgument.Prover
