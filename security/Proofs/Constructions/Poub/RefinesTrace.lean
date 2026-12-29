import Proofs.Constructions.Poub.RefinesDriver

/-!
# PoUB: what the deployed interaction leaves in its log and its session

ONE execution each, any prover. `drive_trace`: the log is the requests its places made, and the session their replay. So
the log's closing coins are the attester's (`drive_released`), each window's openings line is the prover's reply at its
place (`drive_presented`), a window's roots are final at its last root's place (`roots_kept`), and its challenge is the
attester's (`drive_challenge`).
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub.Library

open _root_.Poub _root_.Poub.P2 _root_.Poub.Session Properties.Poub
open _root_.Constructions
open Flock (V)

variable {held : P2Session.Held} {n : ℕ} {P : Prover} {κ : Coins}

/-- The request a place logs. -/
def Belongs (κ : Coins) : P2RunSpec.Kind → P2Protocol.Op → Prop
  | .run 0 0, op => ∃ now, op = .event (.start now) (some (κ.challenge 0))
  | .root t i, op => ∃ now l, op = .root t i now l
  | .boundary t, op => ∃ now, op = .event (.boundary now)
      (if t + 1 < P2Session.SESSION.windows then some (κ.challenge (t + 1)) else none)
  | .opening t, op => ∃ now, op = .event (.close t now) (some (κ.close t))
  | .openings t, op => ∃ l, op = .openings t l
  | _, _ => False

/-- What one place does: nothing to the log and the session, or one request of its own, which the session took. -/
def Moved (held : P2Session.Held) (κ : Coins) (k : P2RunSpec.Kind) (x y : At) : Prop :=
  (y.log = x.log ∧ y.state = x.state ∧ (x.state.failed = none → ∀ op, ¬ Belongs κ k op)) ∨
    ∃ op, x.state.failed = none ∧ Belongs κ k op ∧ y.log = x.log ++ [op] ∧ P2RunSpec.advance held x.state op = .ok y.state

theorem take_cases {x y : At} {op : P2Protocol.Op} (h : x.take held op = .ok y) :
    (y = x ∧ x.state.failed ≠ none) ∨ (x.state.failed = none ∧ y.log = x.log ++ [op] ∧
      P2RunSpec.advance held x.state op = .ok y.state) := by
  unfold At.take at h
  split at h
  · rename_i hf; cases h; exact .inl ⟨rfl, fun h => by rw [h] at hf; cases hf⟩
  · rename_i hf
    split at h
    · cases h; exact .inr ⟨by simpa using hf, rfl, by assumption⟩
    · cases h

theorem place_moved {x y : At} {k : P2RunSpec.Kind} (h : place held P κ x k = .ok y) : Moved held κ k x y := by
  have one : ∀ {z : At} {op : P2Protocol.Op}, x.take held op = .ok z → Belongs κ k op → y.log = z.log → y.state = z.state →
      Moved held κ k x y := by
    intro z op hz hb hl hs
    rcases take_cases hz with ⟨rfl, hf⟩ | ⟨hf, h1, h2⟩
    · exact .inl ⟨hl, hs, fun h => absurd h hf⟩
    · exact .inr ⟨op, hf, hb, hl.trans h1, hs ▸ h2⟩
  have still : y.log = x.log → y.state = x.state → (∀ op, ¬ Belongs κ k op) → Moved held κ k x y :=
    fun h1 h2 h3 => .inl ⟨h1, h2, fun _ => h3⟩
  cases k with
  | run t i =>
    rcases t with _ | t
    · rcases i with _ | i
      · simp only [place] at h
        split at h
        · rename_i z hz; cases h; exact one hz ⟨_, rfl⟩ rfl rfl
        · cases h
      · cases h; exact still rfl rfl fun _ h => h
    · cases h; exact still rfl rfl fun _ h => h
  | root t i => exact one h ⟨_, _, rfl⟩ rfl rfl
  | boundary t => exact one h ⟨_, rfl⟩ rfl rfl
  | opening t =>
    simp only [place] at h
    split at h
    · rename_i z hz; cases h; exact one hz ⟨_, rfl⟩ rfl rfl
    · cases h
  | openings t => exact one h ⟨_, rfl⟩ rfl rfl
  | _ => cases h; exact still rfl rfl fun _ h => h

theorem ne_refused_of_ok {α : Type} {w : String} {s : State} {x : V α} (h : (throw s!"{P2RunSpec.REFUSED}: {w}" : V State) = .ok s) :
    x = x ∧ False := by cases h

/-- A request the attester's session takes is one the replay takes, to the same session. -/
theorem step_of_advance {s s' : State} {k : P2RunSpec.Kind} {op : P2Protocol.Op} (hb : Belongs κ k op)
    (h : P2RunSpec.advance held s op = .ok s') : P2Protocol.step held s op = .ok s' := by
  have line : ∀ q : Session.Result × State, (match q with
      | (.refused why, _) => throw s!"{P2RunSpec.REFUSED}: {why}"
      | (_, s) => pure s : V State) = .ok s' → q.2 = s' := by
    rintro ⟨r, s₂⟩ hq
    cases r <;> cases hq <;> rfl
  have ev : ∀ q : V (Session.Result × State), (do match ← q with
      | (.refused why, _) => throw s!"{P2RunSpec.REFUSED}: {why}"
      | (_, s) => pure s : V State) = .ok s' → (do let (_, s) ← q; pure s : V State) = .ok s' := by
    rintro (w | q) hq
    · cases hq
    · exact congrArg Except.ok (line q hq)
  cases k with
  | run t i =>
    rcases t with _ | t <;> rcases i with _ | i <;> first | exact hb.elim | skip
    obtain ⟨now, rfl⟩ := hb
    exact ev _ h
  | root t i => obtain ⟨now, l, rfl⟩ := hb; exact congrArg Except.ok (line _ h)
  | boundary t => obtain ⟨now, rfl⟩ := hb; exact ev _ h
  | opening t => obtain ⟨now, rfl⟩ := hb; exact ev _ h
  | openings t => obtain ⟨l, rfl⟩ := hb; exact congrArg Except.ok (line _ h)
  | _ => exact hb.elim

/-- **The log is what the places logged, and the session is its replay.** -/
theorem fold_trace : ∀ (ks : List P2RunSpec.Kind) (x y : At), ks.foldlM (place held P κ) x = .ok y →
    ∃ l, y.log = x.log ++ l ∧ l.foldlM (P2Protocol.step held) x.state = .ok y.state ∧
      (∀ op ∈ l, ∃ k ∈ ks, Belongs κ k op) ∧ (y.state.failed = none → x.state.failed = none)
  | [], x, y, h => by cases h; exact ⟨[], by simp, rfl, by simp, id⟩
  | k :: ks, x, y, h => by
    rw [List.foldlM_cons] at h
    cases h₁ : place held P κ x k with
    | error w => rw [h₁] at h; cases h
    | ok z =>
      rw [h₁] at h
      obtain ⟨l, hl, hs, hb, hf⟩ := fold_trace ks z y h
      rcases place_moved h₁ with ⟨e1, e2, -⟩ | ⟨op, hn, hop, e1, e2⟩
      · refine ⟨l, by rw [hl, e1], by rw [← e2]; exact hs, fun op m => ?_, fun h => e2 ▸ hf h⟩
        obtain ⟨k', m', b⟩ := hb op m
        exact ⟨k', by simp [m'], b⟩
      · refine ⟨op :: l, by rw [hl, e1]; simp, ?_, fun op' m => ?_, fun _ => hn⟩
        · rw [List.foldlM_cons, step_of_advance hop e2]; exact hs
        · rcases List.mem_cons.1 m with rfl | m
          · exact ⟨k, by simp, hop⟩
          · obtain ⟨k', m', b⟩ := hb op' m
            exact ⟨k', by simp [m'], b⟩

/-- An interaction's prefix, and the rest from there. -/
theorem drive_split {ks ks' : List P2RunSpec.Kind} {y : At} (h : drive held n P κ (ks ++ ks') = .ok y) :
    ∃ z, drive held n P κ ks = .ok z ∧ ks'.foldlM (place held P κ) z = .ok y := by
  unfold drive at h ⊢
  rw [List.foldlM_append] at h
  cases h₁ : ks.foldlM (place held P κ) (At.init held n) with
  | error w => rw [h₁] at h; cases h
  | ok z => rw [h₁] at h; exact ⟨z, rfl, h⟩

/-! ## The parts of the order -/

/-- What follows window `t`'s last root, and what follows its openings. -/
def afterRoots (t : ℕ) : List P2RunSpec.Kind := order.dropWhile (· ≠ .boundary t)
def afterOpenings (t : ℕ) : List P2RunSpec.Kind := (order.dropWhile (· ≠ .openings t)).tail

theorem split_roots (t : ℕ) : toRoots t ++ afterRoots t = order := List.takeWhile_append_dropWhile

theorem split_openings : ∀ t < 6, toOpenings t ++ afterOpenings t = order := by decide +kernel

theorem split_mid : ∀ t < 6, toRoots t ++ (toOpenings t).drop (toRoots t).length = toOpenings t := by decide +kernel

/-! ## A window's roots -/

/-- `s'` has every window's roots of `s`, but perhaps window `t`'s. -/
def RootsBut (t : ℕ) (s s' : State) : Prop := ∀ u : ℕ, u ≠ t → s'.windows[u]!.roots = s.windows[u]!.roots

theorem roots_modify (ws : Array Win) (u v : ℕ) (f : Win → Win) (hf : ∀ w, (f w).roots = w.roots) :
    (ws.modify u f)[v]!.roots = ws[v]!.roots := by
  rw [get!_modify]
  split
  · exact hf _
  · rfl

theorem roots_push (ws : Array Win) (w : Win) (hw : w.roots = #[]) (v : ℕ) : (ws.push w)[v]!.roots = ws[v]!.roots := by
  rcases Nat.lt_trichotomy v ws.size with h | rfl | h
  · rw [getElem!_pos (ws.push w) v (by simp; omega), getElem!_pos ws v h, Array.getElem_push_lt h]
  · rw [getElem!_neg ws ws.size (by omega), getElem!_pos (ws.push w) ws.size (by simp), Array.getElem_push_eq, hw]
    rfl
  · rw [getElem!_neg ws v (by omega), getElem!_neg (ws.push w) v (by simp; omega)]

theorem roots_fail (s : State) (t : ℕ) (f : Failure) (a : Option (ℕ × ℕ)) (u : ℕ) :
    (s.fail t f a).2.windows[u]!.roots = s.windows[u]!.roots := by
  unfold State.fail
  dsimp only
  split
  · exact roots_modify _ _ _ _ fun _ => rfl
  · rfl

theorem roots_of_fail {s s' : State} {t : ℕ} {f : Failure} {a : Option (ℕ × ℕ)} {r : Session.Result}
    (h : s.fail t f a = (r, s')) (u : ℕ) : s'.windows[u]!.roots = s.windows[u]!.roots := by
  have := roots_fail s t f a u
  rwa [h] at this

theorem roots_p2fail (s : State) (u : ℕ) : (P2Session.fail s).2.windows[u]!.roots = s.windows[u]!.roots := by
  unfold P2Session.fail
  split
  · exact roots_fail _ _ _ _ _
  · rfl

theorem roots_start {s s' : State} {now : ℕ} {r : Session.Result} (he : start s now = (r, s')) (u : ℕ) :
    s'.windows[u]!.roots = s.windows[u]!.roots := by
  unfold start State.releaseCoin at he
  repeat' split at he
  all_goals cases he
  all_goals first
    | rfl
    | exact roots_push _ _ rfl _

theorem roots_boundary {s s' : State} {now : ℕ} {r : Session.Result} (he : boundary s now = (r, s')) (u : ℕ) :
    s'.windows[u]!.roots = s.windows[u]!.roots := by
  unfold boundary State.releaseCoin at he
  simp only [Id.run] at he
  repeat' split at he
  all_goals cases he
  all_goals first
    | rfl
    | exact roots_modify _ _ _ _ fun _ => rfl
    | exact (roots_push _ _ rfl u).trans (roots_modify _ _ _ _ fun _ => rfl)

theorem roots_receive {s s' : State} {t : ℕ} {i : ℤ} {root : ByteArray} {runs : Option (Array (ℤ × ℤ))} {st : Option ℤ}
    {now : ℕ} {r : Session.Result} (he : receive s t i root runs none st now = (r, s')) : RootsBut t s s' := by
  intro u hu
  unfold receive at he
  split at he
  · cases he; rfl
  split at he
  · cases he; rfl
  split at he
  · cases he; exact roots_fail _ _ _ _ _
  change (have s := s; _) = _ at he
  extract_lets s₀ jp s₁ at he
  have key : ∀ s₂ : State, s₂.windows[u]!.roots = s.windows[u]!.roots → s₂.filling = t → jp () s₂ = (r, s') →
      s'.windows[u]!.roots = s.windows[u]!.roots := by
    intro s₂ k₂ e₂ hj
    dsimp only [jp] at hj
    repeat' split at hj
    all_goals first
      | (with_reducible have k₃ := roots_of_fail hj u
         exact k₃.trans k₂)
      | cases hj
    all_goals
      dsimp only
      rw [get!_modify, ite_eq_right (fun h => hu (h.1.symm.trans e₂))]
      exact k₂
  split at he
  · exact key s₁ (roots_modify _ _ _ _ fun _ => rfl) (Int.toNat_natCast t) he
  · split at he
    · cases he; exact roots_fail _ _ _ _ _
    · rename_i hno
      refine key s₀ rfl ?_ he
      simp only [Bool.or_eq_true, not_or, bne_iff_ne, ne_eq, not_not] at hno
      exact_mod_cast hno.1.1.1.symm

/-- **A request leaves every window's roots alone, but a root's own window.** -/
theorem roots_step {s s' : State} {k : P2RunSpec.Kind} {op : P2Protocol.Op} (hb : Belongs κ k op)
    (h : P2Protocol.step held s op = .ok s') {t : ℕ} (hk : ∀ i, k ≠ .root t i) :
    s'.windows[t]!.roots = s.windows[t]!.roots := by
  have event : ∀ {ev : Session.Event} {co : Option ByteArray}, (∀ s₁ r s₂, Session.step s₁ ev = .ok (r, s₂) →
      s₂.windows[t]!.roots = s₁.windows[t]!.roots) → (∀ c s₁, Verifier.withCoin 1 s ev c = .ok s₁ → s₁.windows = s.windows) →
      (do let (_, s) ← Verifier.eventOn 2 1 s ev co; pure s : V State) = .ok s' →
      s'.windows[t]!.roots = s.windows[t]!.roots := by
    intro ev co hs hw hk
    cases h₁ : Verifier.eventOn 2 1 s ev co with
    | error w => rw [h₁] at hk; cases hk
    | ok q =>
      rw [h₁] at hk; cases hk
      obtain ⟨s₁, s₂, a, b, -, d⟩ := eventOn_ok h₁
      have e1 : s₁.windows = s.windows := by
        cases co with
        | none => cases a; rfl
        | some c => exact hw c s₁ a
      have : q.2.windows = s₂.windows := by rw [d]; unfold Verifier.kept; split <;> rfl
      rw [this, hs _ _ _ b, e1]
  cases k with
  | run t' i =>
    rcases t' with _ | t' <;> rcases i with _ | i <;> first | exact hb.elim | skip
    obtain ⟨now, rfl⟩ := hb
    exact event (fun s₁ r s₂ h => by injection h with h; exact roots_start h t)
      (fun c s₁ h => by obtain ⟨i, -, rfl⟩ := withCoin_ok h; rfl) h
  | boundary t' =>
    obtain ⟨now, rfl⟩ := hb
    exact event (fun s₁ r s₂ h => by injection h with h; exact roots_boundary h t)
      (fun c s₁ h => by obtain ⟨i, -, rfl⟩ := withCoin_ok h; rfl) h
  | opening t' =>
    obtain ⟨now, rfl⟩ := hb
    exact event (fun s₁ r s₂ h => by
        have := (InGraph.keeps_close h).2 t
        simp only [InGraph.fields, Prod.mk.injEq] at this
        exact this.2.1)
      (fun c s₁ h => by obtain ⟨-, -, rfl⟩ := withCoin_ok h; rfl) h
  | openings t' =>
    obtain ⟨l, rfl⟩ := hb
    have := (InGraph.keeps_openingsStep h).2 t
    simp only [InGraph.fields, Prod.mk.injEq] at this
    exact this.2.1
  | root t' i =>
    obtain ⟨now, l, rfl⟩ := hb
    cases h
    unfold P2Session.receive
    split
    · exact roots_p2fail s t
    · dsimp only
      generalize hr : Session.receive s t' i _ _ _ _ now = q
      obtain ⟨r, s'⟩ := q
      exact roots_receive hr t fun e => hk i (by rw [e])
  | _ => exact hb.elim

theorem roots_fold {t : ℕ} : ∀ (ks : List P2RunSpec.Kind) (x y : At), (∀ k ∈ ks, ∀ i, k ≠ .root t i) →
    ks.foldlM (place held P κ) x = .ok y → y.state.windows[t]!.roots = x.state.windows[t]!.roots
  | [], x, y, _, h => by cases h; rfl
  | k :: ks, x, y, hk, h => by
    rw [List.foldlM_cons] at h
    cases h₁ : place held P κ x k with
    | error w => rw [h₁] at h; cases h
    | ok z =>
      rw [h₁] at h
      refine (roots_fold ks z y (fun k' m => hk k' (by simp [m])) h).trans ?_
      rcases place_moved h₁ with ⟨-, e2, -⟩ | ⟨op, -, hop, -, e2⟩
      · rw [e2]
      · exact roots_step hop (step_of_advance hop e2) (hk k (by simp))

/-- **A window's roots are final at its last root's place**, in the whole interaction. -/
theorem roots_kept {t : ℕ} (lt : t < 6) {x : At} (h : drive held n P κ order = .ok x) :
    ∃ y, drive held n P κ (toRoots t) = .ok y ∧ x.state.windows[t]!.roots = y.state.windows[t]!.roots := by
  rw [← split_roots t] at h
  obtain ⟨y, hy, hx⟩ := drive_split h
  have : ∀ t < 6, ∀ k ∈ afterRoots t, ∀ i, k ≠ .root t i := by
    have : ∀ t < 6, ∀ k ∈ afterRoots t, (match k with | .root u _ => u ≠ t | _ => True : Prop) := by
      intro t lt
      have : ∀ t < 6, (afterRoots t).all fun k => match k with | .root u _ => u != t | _ => true := by decide +kernel
      intro k m
      have := List.all_eq_true.1 (this t lt) k m
      cases k <;> simp_all
    intro t lt k m i e
    subst e
    exact this t lt _ m rfl
  exact ⟨y, hy, roots_fold _ _ _ (this t lt) hx⟩

/-- The same, through the window's openings. -/
theorem roots_kept' {t : ℕ} (lt : t < 6) {x : At} (h : drive held n P κ (toOpenings t) = .ok x) :
    ∃ y, drive held n P κ (toRoots t) = .ok y ∧ x.state.windows[t]!.roots = y.state.windows[t]!.roots := by
  rw [← split_mid t lt] at h
  obtain ⟨y, hy, hx⟩ := drive_split h
  have : ∀ t < 6, ((toOpenings t).drop (toRoots t).length).all fun k =>
      match k with | .root u _ => u != t | _ => true := by decide +kernel
  refine ⟨y, hy, roots_fold _ _ _ (fun k m i e => ?_) hx⟩
  subst e
  simpa using List.all_eq_true.1 (this t lt) _ m

/-! ## The log's closing coins and openings -/

theorem init_log : (At.init held n).log = [] := rfl

/-- **Every closing coin in the log is the attester's.** -/
theorem drive_released {ks : List P2RunSpec.Kind} {x : At} (h : drive held n P κ ks = .ok x) {t now : ℕ}
    {coin : ByteArray} (m : P2Protocol.Op.event (.close t now) (some coin) ∈ x.log) : coin = κ.close t := by
  obtain ⟨l, hl, -, hb, -⟩ := fold_trace _ _ _ h
  rw [hl, init_log, List.nil_append] at m
  obtain ⟨k, -, b⟩ := hb _ m
  cases k with
  | run t' i =>
    rcases t' with _ | t' <;> rcases i with _ | i <;> first | exact b.elim | (obtain ⟨_, e⟩ := b; cases e)
  | opening t' =>
    obtain ⟨_, e⟩ := b
    injection e with e1 e2
    injection e1 with e1
    injection e2 with e2
    rw [e2, Int.ofNat.inj e1]
  | root => obtain ⟨_, _, e⟩ := b; cases e
  | boundary => obtain ⟨_, e⟩ := b; cases e
  | openings => obtain ⟨_, e⟩ := b; cases e
  | _ => exact b.elim

/-- The line the prover's last logged openings are. -/
def lastLine (x : At) : ByteArray :=
  match x.log.getLast? with
  | some (.openings _ l) => l
  | _ => .empty

theorem openings_of_belongs {k : P2RunSpec.Kind} {t : ℕ} {l : ByteArray} (b : Belongs κ k (.openings t l)) :
    k = .openings t := by
  cases k with
  | run t' i =>
    rcases t' with _ | t' <;> rcases i with _ | i <;> first | exact b.elim | (obtain ⟨_, e⟩ := b; cases e)
  | openings t' => obtain ⟨_, e⟩ := b; injection e with e; rw [Int.ofNat.inj e]
  | opening => obtain ⟨_, e⟩ := b; cases e
  | root => obtain ⟨_, _, e⟩ := b; cases e
  | boundary => obtain ⟨_, e⟩ := b; cases e
  | _ => exact b.elim

/-- An accepting openings request. -/
theorem accepted_of_openings {s s' : State} {t : ℕ} {l : ByteArray}
    (h : P2RunSpec.advance held s (.openings t l) = .ok s') (hf : s'.failed = none) :
    s'.windows[t]!.verdict = some .accept := by
  have line : ∃ r, P2Session.verify P2Protocol.CHUNK held s t l = (r, s') ∧ ∀ w, r ≠ .refused w := by
    change (match P2Session.verify P2Protocol.CHUNK held s t l with
      | (.refused why, _) => throw s!"{P2RunSpec.REFUSED}: {why}"
      | (_, s) => pure s : V State) = .ok s' at h
    generalize P2Session.verify P2Protocol.CHUNK held s t l = q at h
    obtain ⟨r, s₂⟩ := q
    cases r <;> cases h <;> exact ⟨_, rfl, by simp⟩
  obtain ⟨r, hr, hne⟩ := line
  have failed : ∀ (s : State) (t : ℕ) f a, (s.fail t f a).2.failed ≠ none := by
    intro s t f a; unfold State.fail; simp
  unfold P2Session.verify at hr
  split at hr
  · unfold P2Session.fail at hr
    split at hr
    · have := congrArg (·.2.failed) hr; dsimp only at this; exact absurd (this.trans hf) (failed _ _ _ _)
    · cases hr; exact absurd rfl (hne _)
  · dsimp only at hr
    generalize (fun sampled => _ : Array (ℕ × ℕ) → Verdict) = check at hr
    unfold verifyBy at hr
    simp only [Id.run] at hr
    split at hr
    · rename_i hl
      cases hr
      have hl' : s.failed.map _ = some _ := hl
      rw [hf] at hl'
      cases hl'
    split at hr
    · cases hr; exact absurd rfl (hne _)
    rename_i ht
    simp only [ge_iff_le, Bool.or_eq_true, decide_eq_true_eq, not_or, Int.not_lt, Int.not_le] at ht
    simp only [Int.toNat_natCast] at hr
    split at hr
    rotate_left
    · cases hr; exact absurd rfl (hne _)
    split at hr
    · cases hr; exact absurd rfl (hne _)
    split at hr
    · have := congrArg (·.2.failed) hr; dsimp only at this; exact absurd (this.trans hf) (failed _ _ _ _)
    split at hr
    · cases hr
      dsimp only
      rw [get!_modify, ite_eq_left ⟨rfl, by omega⟩]
    · have := congrArg (·.2.failed) hr; dsimp only at this; exact absurd (this.trans hf) (failed _ _ _ _)

/-- **Where the whole interaction's session has not failed, each window was accepted at its openings' place**, and the
only openings line the log holds for it is the prover's reply there. -/
theorem drive_presented {t : ℕ} (lt : t < 6) {x : At} (h : drive held n P κ order = .ok x)
    (hf : x.state.failed = none) :
    ∃ y, drive held n P κ (toOpenings t) = .ok y ∧ y.state.windows[t]!.verdict = some .accept ∧
      ∀ l, P2Protocol.Op.openings t l ∈ x.log → l = lastLine y := by
  rw [← split_openings t lt] at h
  obtain ⟨y, hy, hx⟩ := drive_split h
  obtain ⟨l₂, hl₂, -, hb₂, hf₂⟩ := fold_trace _ _ _ hx
  have hy' := hy
  unfold toOpenings at hy
  obtain ⟨z, hz, hzy⟩ := drive_split hy
  obtain ⟨l₁, hl₁, -, hb₁, -⟩ := fold_trace _ _ _ hz
  have hyz : place held P κ z (.openings t) = .ok y := by
    rw [List.foldlM_cons] at hzy
    cases h₁ : place held P κ z (.openings t) with
    | error w => rw [h₁] at hzy; cases hzy
    | ok y' => rw [h₁] at hzy; cases hzy; rfl
  have fy := hf₂ hf
  rcases place_moved hyz with ⟨-, e2, no⟩ | ⟨op, -, hop, e1, e2⟩
  · exact absurd (show Belongs κ (.openings t) (.openings t .empty) from ⟨_, rfl⟩) (no (e2 ▸ fy) _)
  obtain ⟨l₀, rfl⟩ := hop
  refine ⟨y, hy', accepted_of_openings e2 fy, fun l m => ?_⟩
  have last : lastLine y = l₀ := by unfold lastLine; rw [e1]; simp
  rw [last]
  rw [hl₂, e1, hl₁, init_log, List.nil_append] at m
  have a1 : ∀ t < 6, (order.takeWhile (· ≠ .openings t)).all (fun k => decide (k ≠ .openings t)) = true := by
    decide +kernel
  have a2 : ∀ t < 6, (afterOpenings t).all (fun k => decide (k ≠ .openings t)) = true := by decide +kernel
  simp only [List.mem_append, List.mem_singleton] at m
  rcases m with (m | m) | m
  · obtain ⟨k, mk, b⟩ := hb₁ _ m
    rw [openings_of_belongs b] at mk
    exact absurd rfl (of_decide_eq_true (List.all_eq_true.1 (a1 t lt) _ mk))
  · injection m
  · obtain ⟨k, mk, b⟩ := hb₂ _ m
    rw [openings_of_belongs b] at mk
    exact absurd rfl (of_decide_eq_true (List.all_eq_true.1 (a2 t lt) _ mk))

/-! ## The challenges -/

/-- A challenge as the session reads it: its first 32 bytes. -/
def chop (b : ByteArray) : ByteArray := b.extract 0 Codec.COIN_BYTES

/-- The session holds `m` windows, each under the attester's challenge, all but the last past their boundaries. -/
def Challenged (κ : Coins) (m : ℕ) (s : State) : Prop :=
  s.failed = none → s.params.windows = 6 ∧ s.windows.size = m ∧ (∀ u < m, s.windows[u]!.challenge = chop (κ.challenge u)) ∧
    ∀ u, u + 1 < m → s.windows[u]!.boundaryNs.isSome

/-- The windows after a place, from the windows before it, where the place fits. -/
def windowsAfter (m : ℕ) : P2RunSpec.Kind → Option ℕ
  | .run 0 0 => if m = 0 then some 1 else none
  | .boundary t => if m = t + 1 ∧ t < 6 then some (min (t + 2) 6) else none
  | _ => some m

/-- What a request leaves of each window but its roots: the challenge and whether its boundary has passed. -/
def edge (w : Win) : ByteArray × Option ℕ := (w.challenge, w.boundaryNs)

theorem edge_modify (ws : Array Win) (u v : ℕ) (f : Win → Win) (hf : ∀ w, edge (f w) = edge w) :
    edge (ws.modify u f)[v]! = edge ws[v]! := by
  rw [get!_modify]
  split
  · exact hf _
  · rfl

/-- `s'` has `s`'s windows' edges, and has failed where `s` has. -/
def EdgeKept (s s' : State) : Prop :=
  s'.windows.size = s.windows.size ∧ s'.params = s.params ∧ (s'.failed = none → s.failed = none) ∧
    ∀ u : ℕ, edge s'.windows[u]! = edge s.windows[u]!

theorem EdgeKept.refl (s : State) : EdgeKept s s := ⟨rfl, rfl, id, fun _ => rfl⟩

theorem EdgeKept.trans {a b c : State} (h : EdgeKept a b) (k : EdgeKept b c) : EdgeKept a c :=
  ⟨k.1.trans h.1, k.2.1.trans h.2.1, h.2.2.1 ∘ k.2.2.1, fun u => (k.2.2.2 u).trans (h.2.2.2 u)⟩

theorem EdgeKept.challenged {s s' : State} {m : ℕ} (k : EdgeKept s s') (h : Challenged κ m s) : Challenged κ m s' := by
  intro hf
  obtain ⟨hp, h1, h2, h3⟩ := h (k.2.2.1 hf)
  refine ⟨k.2.1 ▸ hp, k.1.trans h1, fun u lt => ?_, fun u lt => ?_⟩
  · rw [← h2 u lt]; exact congrArg Prod.fst (k.2.2.2 u)
  · rw [show s'.windows[u]!.boundaryNs = s.windows[u]!.boundaryNs from congrArg Prod.snd (k.2.2.2 u)]; exact h3 u lt

theorem edge_fail (s : State) (t : ℕ) (f : Failure) (a : Option (ℕ × ℕ)) : EdgeKept s (s.fail t f a).2 := by
  refine ⟨?_, rfl, fun h => ?_, fun u => ?_⟩
  · unfold State.fail; dsimp only; split <;> simp
  · unfold State.fail at h; simp at h
  · unfold State.fail; dsimp only; split
    · exact edge_modify _ _ _ _ fun _ => rfl
    · rfl

theorem edge_of_fail {s s' : State} {t : ℕ} {f : Failure} {a : Option (ℕ × ℕ)} {r : Session.Result}
    (h : s.fail t f a = (r, s')) : EdgeKept s s' := by
  have := edge_fail s t f a
  rwa [h] at this

theorem edge_p2fail (s : State) : EdgeKept s (P2Session.fail s).2 := by
  unfold P2Session.fail
  split
  · exact edge_fail _ _ _ _
  · exact .refl s

theorem edge_receive {s s' : State} {t i : ℤ} {root : ByteArray} {runs : Option (Array (ℤ × ℤ))} {st : Option ℤ}
    {now : ℕ} {r : Session.Result} (he : receive s t i root runs none st now = (r, s')) : EdgeKept s s' := by
  unfold receive at he
  split at he
  · cases he; exact .refl _
  split at he
  · cases he; exact .refl _
  split at he
  · cases he; exact edge_fail _ _ _ _
  change (have s := s; _) = _ at he
  extract_lets s₀ jp s₁ at he
  have key : ∀ s₂ : State, EdgeKept s s₂ → jp () s₂ = (r, s') → EdgeKept s s' := by
    intro s₂ k₂ hj
    dsimp only [jp] at hj
    repeat' split at hj
    all_goals first
      | (with_reducible have k₃ := edge_of_fail hj
         exact k₂.trans k₃)
      | cases hj
    all_goals exact k₂.trans ⟨by simp, rfl, id, fun u => edge_modify _ _ _ _ fun _ => rfl⟩
  split at he
  · exact key s₁ ⟨by simp only [s₁, Array.size_modify]; rfl, rfl, id, fun u => edge_modify _ _ _ _ fun _ => rfl⟩ he
  · split at he
    · cases he; exact edge_fail _ _ _ _
    · exact key s₀ (.refl _) he

theorem edge_close {s s' : State} {t : ℤ} {now : ℕ} {r : Session.Result} (he : Session.close s t now = .ok (r, s')) :
    EdgeKept s s' := by
  have hf : EdgeKept s (finalAt s t.toNat) :=
    ⟨by simp [finalAt], rfl, id, fun u => edge_modify _ _ _ _ fun _ => rfl⟩
  rcases close_cases he with ⟨w, -, rfl⟩ | ⟨f, -, rfl⟩ | ⟨ds, -, -, -, -, -, -, rfl⟩
  · exact .refl _
  · exact hf.trans (edge_fail _ _ _ _)
  · exact hf.trans ⟨by simp [sampleAt], rfl, id, fun u => edge_modify _ _ _ _ fun _ => rfl⟩

theorem edge_verify (size : ℕ) (s : State) (t : ℤ) (line : ByteArray) :
    EdgeKept s (P2Session.verify size held s t line).2 := by
  unfold P2Session.verify
  split
  · exact edge_p2fail s
  · dsimp only
    generalize hs : verifyBy s t _ = q
    obtain ⟨r, s'⟩ := q
    unfold verifyBy at hs
    simp only [Id.run] at hs
    repeat' split at hs
    all_goals first
      | (with_reducible exact edge_of_fail hs)
      | cases hs
    all_goals first
      | exact .refl _
      | exact ⟨by simp, rfl, id, fun u => edge_modify _ _ _ _ fun _ => rfl⟩

theorem challenged_push {s : State} {m : ℕ} (hp : s.params.windows = 6) (h1 : s.windows.size = m)
    (h2 : ∀ u < m, s.windows[u]!.challenge = chop (κ.challenge u)) (h3 : ∀ u < m, s.windows[u]!.boundaryNs.isSome)
    {now : ℕ} (hc : s.coins[m]! = chop (κ.challenge m)) : Challenged κ (m + 1) (s.releaseCoin m now) := by
  intro _
  have old : ∀ u < m, (s.releaseCoin m now).windows[u]! = s.windows[u]! := by
    intro u lt
    unfold State.releaseCoin
    dsimp only
    rw [getElem!_pos (s.windows.push _) u (by simp; omega), getElem!_pos s.windows u (by omega),
      Array.getElem_push_lt (by omega)]
  refine ⟨hp, by simp [State.releaseCoin, h1], fun u lt => ?_, fun u lt => ?_⟩
  · rcases Nat.lt_succ_iff_lt_or_eq.1 lt with lt | rfl
    · rw [old u lt]; exact h2 u lt
    · unfold State.releaseCoin
      dsimp only
      rw [getElem!_pos (s.windows.push _) u (by simp; omega)]
      simp only [← h1, Array.getElem_push_eq]
      rw [h1]; exact hc
  · rw [old u (by omega)]; exact h3 u (by omega)

theorem set_get {c : Array ByteArray} {i : ℕ} {x : ByteArray} (h : i < c.size) : (c.set! i x)[i]! = x := by
  rw [getElem!_pos _ _ (by simpa using h)]; simp [Array.set!]

/-- A challenge's coin is set where the next window reads it. -/
theorem withCoin_next {s s₁ : State} {ev : Session.Event} {c : ByteArray} (hev : (∃ now, ev = .start now) ∨ ∃ now, ev = .boundary now)
    (h : Verifier.withCoin 1 s ev c = .ok s₁) :
    s₁ = { s with coins := s.coins.set! s.windows.size c } ∧ s.windows.size < s.coins.size := by
  unfold Verifier.withCoin at h
  simp only [bind, Except.bind, throw, throwThe, MonadExceptOf.throw, pure, Except.pure, Nat.div_one] at h
  rcases hev with ⟨now, rfl⟩ | ⟨now, rfl⟩ <;> dsimp only at h
  all_goals
    repeat' split at h
    all_goals cases h
    exact ⟨rfl, (Array.getElem?_eq_some_iff.1 (by assumption)).1⟩

theorem start_cases {s s' : State} {now : ℕ} {r : Session.Result} (he : start s now = (r, s')) :
    (∃ w, r = .refused w) ∨ (r = .released (some 0) ∧ s' = s.releaseCoin 0 now) := by
  unfold start at he
  split at he
  · cases he; exact .inl ⟨_, rfl⟩
  split at he
  · cases he; exact .inl ⟨_, rfl⟩
  cases he; exact .inr ⟨rfl, rfl⟩

theorem boundary_cases {s s' : State} {now : ℕ} {r : Session.Result} (hn : s.failed = none)
    (he : boundary s now = (r, s')) :
    (∃ w, r = .refused w) ∨ ∃ t, (Array.range s.windows.size).find? (s.windows[·]!.boundaryNs.isNone) = some t ∧
      ((t + 1 < s.params.windows ∧ s' = State.releaseCoin
          { s with windows := s.windows.modify t ({· with boundaryNs := some now}) } (t + 1) now) ∨
        (¬ t + 1 < s.params.windows ∧ s' = { s with windows := s.windows.modify t ({· with boundaryNs := some now}) })) := by
  unfold boundary at he
  simp only [Id.run] at he
  split at he
  · rename_i r' hl
    have hl' : s.failed.map _ = some r' := hl
    rw [hn] at hl'
    cases hl'
  split at he
  rotate_left
  · cases he; exact .inl ⟨_, rfl⟩
  rename_i t ht
  split at he
  · cases he; exact .inl ⟨_, rfl⟩
  split at he
  · cases he; exact .inr ⟨t, ht, .inl ⟨by assumption, rfl⟩⟩
  · cases he; exact .inr ⟨t, ht, .inr ⟨by assumption, rfl⟩⟩

/-- **A place keeps the count of windows and their challenges.** -/
theorem challenged_step {s s' : State} {k : P2RunSpec.Kind} {op : P2Protocol.Op} {m m' : ℕ} (hb : Belongs κ k op)
    (hm : windowsAfter m k = some m') (hc : Challenged κ m s) (hn : s.failed = none)
    (h : P2RunSpec.advance held s op = .ok s') : Challenged κ m' s' := by
  have event : ∀ {ev : Session.Event} {co : Option ByteArray}, (do match ← Verifier.eventOn 2 1 s ev co with
      | (.refused why, _) => throw s!"{P2RunSpec.REFUSED}: {why}"
      | (_, s) => pure s : V State) = .ok s' → ∃ r s₁,
      (match co with | some c => Verifier.withCoin 1 s ev c | none => pure s) = .ok s₁ ∧
        Session.step s₁ ev = .ok (r, s') ∧ ∀ w, r ≠ .refused w := by
    intro ev co hk
    cases h₁ : Verifier.eventOn 2 1 s ev co with
    | error w => rw [h₁] at hk; cases hk
    | ok q =>
      obtain ⟨r, s₃⟩ := q
      rw [h₁] at hk
      obtain ⟨s₁, s₂, a, b, -, d⟩ := eventOn_ok h₁
      cases r <;> cases hk <;> cases d <;> exact ⟨_, s₁, a, b, by simp⟩
  obtain ⟨hp, h1, h2, h3⟩ := hc hn
  cases k with
  | run t i =>
    rcases t with _ | t <;> rcases i with _ | i <;> first | exact hb.elim | skip
    obtain ⟨now, rfl⟩ := hb
    obtain ⟨r, s₁, a, b, hr⟩ := event h
    obtain ⟨rfl, lt⟩ := withCoin_next (.inl ⟨_, rfl⟩) a
    simp only [windowsAfter] at hm
    split at hm
    rotate_left
    · cases hm
    rename_i h0
    cases hm
    subst h0
    injection b with b
    rcases start_cases b with ⟨w, rfl⟩ | ⟨-, rfl⟩
    · exact absurd rfl (hr _)
    refine challenged_push (m := 0) ?_ ?_ (fun u lt => by omega) (fun u lt => by omega) ?_
    · exact hp
    · exact h1
    · dsimp only
      rw [h1, set_get (by omega)]
      rfl
  | boundary t =>
    obtain ⟨now, rfl⟩ := hb
    simp only [windowsAfter] at hm
    split at hm
    rotate_left
    · cases hm
    rename_i h0
    obtain ⟨rfl, lt6⟩ := h0
    cases hm
    obtain ⟨r, s₁, a, b, hr⟩ := event h
    have hs₁ : ∃ cs, s₁ = { s with coins := cs } ∧ (t + 1 < 6 → cs[t + 1]! = chop (κ.challenge (t + 1))) := by
      by_cases lt : t + 1 < P2Session.SESSION.windows
      · rw [ite_eq_left lt] at a
        obtain ⟨rfl, lt'⟩ := withCoin_next (.inr ⟨_, rfl⟩) a
        exact ⟨_, rfl, fun _ => by rw [h1, set_get (by omega)]; rfl⟩
      · rw [ite_eq_right lt] at a
        cases a
        exact ⟨s.coins, rfl, fun h => absurd h lt⟩
    obtain ⟨cs, rfl, hcs⟩ := hs₁
    injection b with b
    rcases boundary_cases (s := { s with coins := cs }) hn b with ⟨w, rfl⟩ | ⟨t', hfind, rest⟩
    · exact absurd rfl (hr _)
    have ht' : t' = t := by
      have hm := Array.mem_of_find?_eq_some hfind
      have hp := Array.find?_some hfind
      simp only [Array.mem_range, h1] at hm
      by_contra hne
      have := h3 t' (by omega)
      simp only [Option.isNone_iff_eq_none] at hp
      rw [hp] at this
      cases this
    subst ht'
    let s₂ : State := { s with coins := cs, windows := s.windows.modify t' ({· with boundaryNs := some now}) }
    have base : ∀ u < t' + 1, edge s₂.windows[u]! =
        (chop (κ.challenge u), if u = t' then some now else s.windows[u]!.boundaryNs) := by
      intro u lt
      show edge (s.windows.modify t' _)[u]! = _
      rw [get!_modify]
      by_cases e : t' = u
      · subst e; rw [ite_eq_left ⟨rfl, by omega⟩, ite_eq_left rfl]; exact congrArg (·, _) (h2 _ lt)
      · rw [ite_eq_right (fun h => e h.1), ite_eq_right (fun h => e h.symm)]; exact congrArg (·, _) (h2 _ lt)
    have b1 : ∀ u < t' + 1, s₂.windows[u]!.challenge = chop (κ.challenge u) :=
      fun u lt => congrArg Prod.fst (base u lt)
    have b2 : ∀ u < t' + 1, s₂.windows[u]!.boundaryNs.isSome := by
      intro u lt
      have := congrArg Prod.snd (base u lt)
      simp only [edge] at this
      rw [this]
      split
      · rfl
      · exact h3 u (by omega)
    have hp2 : s₂.params.windows = 6 := hp
    have h12 : s₂.windows.size = t' + 1 := by simp only [s₂, Array.size_modify]; exact h1
    rcases rest with ⟨lt, rfl⟩ | ⟨lt, rfl⟩
    · have lt : t' + 1 < 6 := by rw [← hp]; exact lt
      rw [show min (t' + 2) 6 = t' + 1 + 1 by omega]
      exact challenged_push (s := s₂) (m := t' + 1) hp2 h12 b1 b2 (hcs lt)
    · have lt : ¬ t' + 1 < 6 := by rw [← hp]; exact lt
      rw [show min (t' + 2) 6 = t' + 1 by omega]
      exact fun _ => ⟨hp2, h12, b1, fun u lt => b2 u (by omega)⟩
  | opening t =>
    obtain ⟨now, rfl⟩ := hb
    cases hm
    obtain ⟨r, s₁, a, b, hr⟩ := event h
    obtain ⟨-, -, rfl⟩ := withCoin_ok a
    exact EdgeKept.challenged (edge_close b) hc
  | openings t =>
    obtain ⟨l, rfl⟩ := hb
    cases hm
    have := step_of_advance (κ := κ) (k := .openings t) ⟨_, rfl⟩ h
    cases this
    exact (edge_verify _ _ _ _).challenged hc
  | root t i =>
    obtain ⟨now, l, rfl⟩ := hb
    cases hm
    have := step_of_advance (κ := κ) (k := .root t i) ⟨_, _, rfl⟩ h
    cases this
    refine EdgeKept.challenged ?_ hc
    unfold P2Session.receive
    split
    · exact edge_p2fail s
    · dsimp only
      generalize he : Session.receive s t i _ _ _ _ now = q
      obtain ⟨r, s'⟩ := q
      exact edge_receive he
  | _ => exact hb.elim

theorem challenged_fold : ∀ (ks : List P2RunSpec.Kind) (x y : At) (m m' : ℕ), ks.foldlM windowsAfter m = some m' →
    Challenged κ m x.state → ks.foldlM (place held P κ) x = .ok y → Challenged κ m' y.state
  | [], x, y, m, m', hm, hc, h => by cases h; cases hm; exact hc
  | k :: ks, x, y, m, m', hm, hc, h => by
    rw [List.foldlM_cons] at h hm
    obtain ⟨m₁, h₁, hm⟩ := Option.bind_eq_some_iff.1 hm
    cases h₂ : place held P κ x k with
    | error w => rw [h₂] at h; cases h
    | ok z =>
      rw [h₂] at h
      refine challenged_fold ks z y m₁ m' hm ?_ h
      rcases place_moved h₂ with ⟨-, e2, no⟩ | ⟨op, hn, hop, -, e2⟩
      · rw [e2]
        by_cases hf : x.state.failed = none
        · have : m₁ = m := by
            have no := no hf
            cases k with
            | run t i =>
              rcases t with _ | t <;> rcases i with _ | i <;> first | exact (Option.some.inj h₁).symm | skip
              exact absurd ⟨0, rfl⟩ (no (.event (.start 0) (some (κ.challenge 0))))
            | boundary t => exact absurd ⟨0, rfl⟩ (no (.event (.boundary 0) _))
            | _ => exact (Option.some.inj h₁).symm
          rw [this]; exact hc
        · exact fun h => absurd h hf
      · exact challenged_step hop h₁ hc hn e2

/-- **Each window's challenge is the attester's**, as the session reads it. -/
theorem drive_challenge {x : At} (h : drive held n P κ order = .ok x) (hf : x.state.failed = none) {t : ℕ} (lt : t < 6) :
    x.state.windows[t]!.challenge = chop (κ.challenge t) := by
  have count : order.foldlM windowsAfter 0 = some 6 := by decide +kernel
  exact (challenged_fold order _ x 0 6 count (fun _ => ⟨rfl, rfl, fun u lt => by omega, fun u lt => by omega⟩) h hf).2.2.1 t lt

end Verity.Constructions.Poub.Library
