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

variable {held : P2Session.Held} {n : ℕ} {P : LineProver} {κ : Coins}

/-- The request a place logs. -/
inductive Belongs (κ : Coins) : P2RunSpec.Kind → P2Protocol.Op → Prop
  | start (now) : Belongs κ (.run 0 0) (.event (.start now) (some (κ.challenge 0)))
  | root (t i now l) : Belongs κ (.root t i) (.root t i now l)
  | boundary (t now) : Belongs κ (.boundary t) (.event (.boundary now)
      (if t + 1 < P2Session.SESSION.windows then some (κ.challenge (t + 1)) else none))
  | close (t now) : Belongs κ (.opening t) (.event (.close t now) (some (κ.close t)))
  | openings (t l) : Belongs κ (.openings t) (.openings t l)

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
    rcases t with _ | t <;> rcases i with _ | i
    rotate_left
    · cases h; exact still rfl rfl nofun
    · cases h; exact still rfl rfl nofun
    · cases h; exact still rfl rfl nofun
    simp only [place] at h
    split at h
    · rename_i z hz; cases h; exact one hz (.start _) rfl rfl
    · cases h
  | root t i => exact one h (.root ..) rfl rfl
  | boundary t => exact one h (.boundary ..) rfl rfl
  | opening t =>
    simp only [place] at h
    split at h
    · rename_i z hz; cases h; exact one hz (.close ..) rfl rfl
    · cases h
  | openings t => exact one h (.openings ..) rfl rfl
  | _ => cases h; exact still rfl rfl nofun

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
  cases hb with
  | start | boundary | close => exact ev _ h
  | root | openings => exact congrArg Except.ok (line _ h)

/-- **The log is what the places logged, and the session is its replay.** -/
theorem fold_trace : ∀ (ks : List P2RunSpec.Kind) (x y : At), ks.foldlM (place held P κ) x = .ok y →
    ∃ l, y.log = x.log ++ l ∧ l.foldlM (P2Protocol.step held) x.state = .ok y.state ∧
      (∀ op ∈ l, ∃ k ∈ ks, Belongs κ k op) ∧ (y.state.failed = none → x.state.failed = none)
  | [], x, y, h => by cases h; exact ⟨[], by simp, rfl, by simp, id⟩
  | k :: ks, x, y, h => by
    obtain ⟨z, h₁, h⟩ := foldlM_cons_ok.1 h
    obtain ⟨l, hl, hs, hb, hf⟩ := fold_trace ks z y h
    have hb' : ∀ op ∈ l, ∃ k' ∈ k :: ks, Belongs κ k' op := fun op m => (hb op m).imp fun _ b => ⟨by simp [b.1], b.2⟩
    rcases place_moved h₁ with ⟨e1, e2, -⟩ | ⟨op, hn, hop, e1, e2⟩
    · exact ⟨l, by rw [hl, e1], by rw [← e2]; exact hs, hb', fun h => e2 ▸ hf h⟩
    · exact ⟨op :: l, by rw [hl, e1]; simp, foldlM_cons_ok.2 ⟨_, step_of_advance hop e2, hs⟩,
        List.forall_mem_cons.2 ⟨⟨k, by simp, hop⟩, hb'⟩, fun _ => hn⟩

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

/-- **A request leaves every window's roots alone, but a root's own window.** -/
theorem roots_step {s s' : State} {k : P2RunSpec.Kind} {op : P2Protocol.Op} (hb : Belongs κ k op)
    (h : P2Protocol.step held s op = .ok s') {t : ℕ} (hk : ∀ i, k ≠ .root t i) :
    s'.windows[t]!.roots = s.windows[t]!.roots := by
  rcases (step_passes h).2 t with e | ⟨⟨i, now, l, rfl⟩, -⟩
  · exact congrArg Prod.fst e
  · generalize hop : P2Protocol.Op.root _ i now l = op at hb
    cases hb <;> simp at hop
    exact absurd (by rw [hop.1]) (hk _)

theorem roots_fold {t : ℕ} {ks : List P2RunSpec.Kind} {x y : At} (hk : ∀ k ∈ ks, ∀ i, k ≠ .root t i)
    (h : ks.foldlM (place held P κ) x = .ok y) : y.state.windows[t]!.roots = x.state.windows[t]!.roots := by
  refine (foldlM_keeps (fun z : At => z.state.windows[t]!.roots = x.state.windows[t]!.roots) (fun _ => True)
    (fun k m z z' e h => ⟨Eq.trans ?_ e, trivial⟩) rfl h).1
  rcases place_moved h with ⟨-, e2, -⟩ | ⟨op, -, hop, -, e2⟩
  · rw [e2]
  · exact roots_step hop (step_of_advance hop e2) (hk k m)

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
  exact ⟨y, hy, roots_fold (this t lt) hx⟩

/-- The same, through the window's openings. -/
theorem roots_kept' {t : ℕ} (lt : t < 6) {x : At} (h : drive held n P κ (toOpenings t) = .ok x) :
    ∃ y, drive held n P κ (toRoots t) = .ok y ∧ x.state.windows[t]!.roots = y.state.windows[t]!.roots := by
  rw [← split_mid t lt] at h
  obtain ⟨y, hy, hx⟩ := drive_split h
  have : ∀ t < 6, ((toOpenings t).drop (toRoots t).length).all fun k =>
      match k with | .root u _ => u != t | _ => true := by decide +kernel
  refine ⟨y, hy, roots_fold (fun k m i e => ?_) hx⟩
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
  generalize hop : P2Protocol.Op.event _ _ = op at b
  cases b <;> simp at hop
  rw [hop.2, hop.1.1]

/-- The line the prover's last logged openings are. -/
def lastLine (x : At) : ByteArray :=
  match x.log.getLast? with
  | some (.openings _ l) => l
  | _ => .empty

theorem openings_of_belongs {k : P2RunSpec.Kind} {t : ℕ} {l : ByteArray} (b : Belongs κ k (.openings t l)) :
    k = .openings t := by
  generalize hop : P2Protocol.Op.openings _ _ = op at b
  cases b <;> simp at hop
  rw [hop.1]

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
  have failed : ∀ (s : State) (t : ℕ) f a, (s.fail t f a).2 ≠ s' := fun s t f a e => by
    rw [← e] at hf; cases hf
  unfold P2Session.verify at hr
  split at hr
  · have hr' : (P2Session.fail s).2 = s' := congrArg Prod.snd hr
    unfold P2Session.fail at hr hr'
    split at hr
    · rw [ite_eq_left ‹_›] at hr'; exact absurd hr' (failed _ _ _ _)
    · cases hr; exact absurd rfl (hne _)
  · rcases verifyBy_cases hr with ⟨-, w, rfl⟩ | ⟨u, f, a, rfl⟩ | ⟨u, ds, e, -, lt, -, -, -, -, rfl⟩
    · exact absurd rfl (hne w)
    · exact absurd rfl (failed _ _ _ _)
    · obtain rfl := Int.ofNat.inj e
      dsimp only
      rw [get!_modify, ite_eq_left ⟨rfl, lt⟩]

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
  obtain ⟨_, hyz, hzy⟩ := foldlM_cons_ok.1 hzy
  cases hzy
  have fy := hf₂ hf
  rcases place_moved hyz with ⟨-, e2, no⟩ | ⟨op, -, hop, e1, e2⟩
  · exact absurd (.openings t .empty) (no (e2 ▸ fy) _)
  cases hop
  rename_i l₀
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

/-- A window's challenge and whether its boundary has passed: what a request leaves of it but a boundary. -/
def edge (w : Win) : ByteArray × Option ℕ := (w.challenge, w.boundaryNs)

theorem Challenged.edges {s s' : State} {m : ℕ} (h : Challenged κ m s) (hp : s'.params = s.params)
    (hf : s'.failed = none → s.failed = none) (hs : s'.windows.size = s.windows.size)
    (he : ∀ u : ℕ, edge s'.windows[u]! = edge s.windows[u]!) : Challenged κ m s' := by
  intro hn
  obtain ⟨p, h1, h2, h3⟩ := h (hf hn)
  refine ⟨hp ▸ p, hs.trans h1, fun u lt => ?_, fun u lt => ?_⟩
  · rw [← h2 u lt]; exact congrArg Prod.fst (he u)
  · rw [show s'.windows[u]!.boundaryNs = s.windows[u]!.boundaryNs from congrArg Prod.snd (he u)]; exact h3 u lt

theorem Challenged.kept {s s' : State} {m : ℕ} (h : Challenged κ m s) (k : Kept s s') : Challenged κ m s' :=
  h.edges k.2.1 k.2.2.1 k.2.2.2.1 (k.read edge fun _ => rfl)

theorem challenged_push {s : State} {m : ℕ} (hp : s.params.windows = 6) (h1 : s.windows.size = m)
    (h2 : ∀ u < m, s.windows[u]!.challenge = chop (κ.challenge u)) (h3 : ∀ u < m, s.windows[u]!.boundaryNs.isSome)
    {now : ℕ} (hc : s.coins[m]! = chop (κ.challenge m)) : Challenged κ (m + 1) (s.releaseCoin m now) := by
  intro _
  have old : ∀ u < m, (s.releaseCoin m now).windows[u]! = s.windows[u]! := fun u lt =>
    (get!_push _ _ _).trans (ite_eq_right (by omega))
  refine ⟨hp, by simp [State.releaseCoin, h1], fun u lt => ?_, fun u lt => ?_⟩
  · rcases Nat.lt_succ_iff_lt_or_eq.1 lt with lt | rfl
    · rw [old u lt]; exact h2 u lt
    · exact (congrArg Win.challenge ((get!_push _ _ _).trans (ite_eq_left h1.symm))).trans hc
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
  cases hb with
  | start now =>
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
    rcases start_cases b with ⟨-, w, rfl⟩ | rfl
    · exact absurd rfl (hr _)
    refine challenged_push (m := 0) ?_ ?_ (fun u lt => by omega) (fun u lt => by omega) ?_
    · exact hp
    · exact h1
    · dsimp only
      rw [h1, set_get (by omega)]
      rfl
  | boundary t now =>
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
    rcases boundary_cases b with ⟨-, w, rfl⟩ | ⟨t', hfind, rest⟩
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
  | close t now => cases hm; exact hc.kept (step_kept (op := .event (.close t now) _) trivial (step_of_advance (.close t now) h))
  | openings t l => cases hm; exact hc.kept (step_kept (op := .openings t l) trivial (step_of_advance (κ := κ) (.openings t l) h))
  | root t i now l =>
    cases hm
    cases step_of_advance (κ := κ) (.root t i now l) h
    unfold P2Session.receive
    split
    · exact hc.kept (kept_p2fail s)
    dsimp only
    generalize he : receive s t i _ _ _ _ now = q
    obtain ⟨r, s'⟩ := q
    obtain ⟨s₂, k, -, -, rfl | ⟨u, _, f, _, _, _, -, -, -, hf, rfl⟩⟩ := receive_cases he
    · exact hc.kept k
    · refine (hc.kept k).edges rfl id Array.size_modify fun v => read_modify edge _ _ _ _ fun w => ?_
      exact Prod.ext (hf w).2.2.1 (hf w).2.2.2.1

theorem challenged_fold : ∀ (ks : List P2RunSpec.Kind) (x y : At) (m m' : ℕ), ks.foldlM windowsAfter m = some m' →
    Challenged κ m x.state → ks.foldlM (place held P κ) x = .ok y → Challenged κ m' y.state
  | [], x, y, m, m', hm, hc, h => by cases h; cases hm; exact hc
  | k :: ks, x, y, m, m', hm, hc, h => by
    rw [List.foldlM_cons] at hm
    obtain ⟨m₁, h₁, hm⟩ := Option.bind_eq_some_iff.1 hm
    obtain ⟨z, h₂, h⟩ := foldlM_cons_ok.1 h
    refine challenged_fold ks z y m₁ m' hm ?_ h
    rcases place_moved h₂ with ⟨-, e2, no⟩ | ⟨op, hn, hop, -, e2⟩
    · rw [e2]
      intro hf
      have : m₁ = m := by
        have no := no hf
        cases k with
        | run t i =>
          rcases t with _ | t <;> rcases i with _ | i <;> first | exact (Option.some.inj h₁).symm | skip
          exact absurd (.start 0) (no _)
        | boundary t => exact absurd (.boundary t 0) (no _)
        | _ => exact (Option.some.inj h₁).symm
      exact this ▸ hc hf
    · exact challenged_step hop h₁ hc hn e2

/-- **Each window's challenge is the attester's**, as the session reads it. -/
theorem drive_challenge {x : At} (h : drive held n P κ order = .ok x) (hf : x.state.failed = none) {t : ℕ} (lt : t < 6) :
    x.state.windows[t]!.challenge = chop (κ.challenge t) := by
  have count : order.foldlM windowsAfter 0 = some 6 := by decide +kernel
  exact (challenged_fold order _ x 0 6 count (fun _ => ⟨rfl, rfl, fun u lt => by omega, fun u lt => by omega⟩) h hf).2.2.1 t lt

end Verity.Constructions.Poub.Library
