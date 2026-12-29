module

public import Proofs.Constructions.PoUB.Relation
public import Proofs.Properties.Poub.Remote.Run
public import Proofs.Properties.Poub.Remote.Window
public import Batteries.Tactic.OpenPrivate

/-!
# PoUB (P2): what each request does to the session

`start_cases`, `boundary_cases`, `receive_cases`, `close_cases`, `verifyBy_cases`: the session a request leaves, written
out. The two relations they are read through: `Kept`, a window's challenge, passes and boundary stay; `Quiet`, no window
is newly sampled or accepted. `step_kept`, `step_passes`: the same of a request as the log holds it.
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.PoUB

open _root_.Poub _root_.Poub.Session Properties.Poub
open Flock (V)

/-! ## The windows as an array -/

theorem get!_modify (ws : Array Win) (u t : Nat) (f : Win → Win) :
    (ws.modify u f)[t]! = if u = t ∧ t < ws.size then f ws[t]! else ws[t]! := by
  by_cases ht : t < ws.size
  · rw [getElem!_pos (ws.modify u f) t (by simpa using ht), getElem!_pos ws t ht, Array.getElem_modify]
    by_cases hu : u = t <;> simp [hu, ht]
  · rw [getElem!_neg (ws.modify u f) t (by simpa using ht), getElem!_neg ws t ht]
    simp [ht]

theorem get!_push (ws : Array Win) (w : Win) (t : Nat) : (ws.push w)[t]! = if t = ws.size then w else ws[t]! := by
  by_cases h : t = ws.size <;> simp [getElem!_def, Array.getElem?_push, h]

section

variable {α : Type} (g : Win → α)

/-- What `g` reads of the windows stays where the window changed keeps it. -/
theorem read_modify (ws : Array Win) (u v : Nat) (f : Win → Win) (hf : ∀ w, g (f w) = g w) :
    g (ws.modify u f)[v]! = g ws[v]! := by
  rw [get!_modify]
  split
  · exact hf _
  · rfl

/-- What `g` reads of the windows stays where the window added reads as no window does. -/
theorem read_push (ws : Array Win) (w : Win) (hw : g w = g default) (v : Nat) : g (ws.push w)[v]! = g ws[v]! := by
  rw [get!_push]
  split
  · rename_i h; rw [hw, getElem!_neg ws v (by omega)]
  · rfl

end

/-! ## The two relations -/

/-- A window before its audit: its challenge, its passes and its times. -/
def unaudited (w : Win) : Win := { w with final := false, drawn := none, openedNs := none, verdict := none }

/-- `s'` has the windows of `s` but for their audit, on the same session, and has failed where `s` has. -/
def Kept (s s' : State) : Prop :=
  s'.digest = s.digest ∧ s'.params = s.params ∧ (s'.failed = none → s.failed = none) ∧
    s'.windows.size = s.windows.size ∧ ∀ u : Nat, unaudited s'.windows[u]! = unaudited s.windows[u]!

theorem Kept.refl (s : State) : Kept s s := ⟨rfl, rfl, id, rfl, fun _ => rfl⟩

theorem Kept.trans {a b c : State} (h : Kept a b) (k : Kept b c) : Kept a c :=
  ⟨k.1.trans h.1, k.2.1.trans h.2.1, h.2.2.1 ∘ k.2.2.1, k.2.2.2.1.trans h.2.2.2.1,
    fun u => (k.2.2.2.2 u).trans (h.2.2.2.2 u)⟩

theorem Kept.modify (s : State) (u : Nat) (f : Win → Win) (hf : ∀ w, unaudited (f w) = unaudited w) :
    Kept s { s with windows := s.windows.modify u f } :=
  ⟨rfl, rfl, id, Array.size_modify, fun _ => read_modify _ _ _ _ _ hf⟩

/-- What `g` reads of a window before its audit stays. -/
theorem Kept.read {α : Type} {s s' : State} (h : Kept s s') (g : Win → α) (hg : ∀ w, g (unaudited w) = g w) (u : Nat) :
    g s'.windows[u]! = g s.windows[u]! := by
  rw [← hg, h.2.2.2.2, hg]

/-- A window's record reads its challenge, its passes and the root before them. -/
theorem record_congr {s s' : State} {t : Nat} (h0 : s'.digest = s.digest) (h1 : s'.windows[t]!.challenge = s.windows[t]!.challenge)
    (h2 : s'.windows[t]!.roots = s.windows[t]!.roots) (h3 : s'.windows[t]!.plans = s.windows[t]!.plans)
    (h4 : s'.windows[t]!.heads = s.windows[t]!.heads) (h5 : 0 < t → s'.windows[t - 1]!.roots = s.windows[t - 1]!.roots) :
    s'.record t = s.record t := by
  unfold State.record
  dsimp only
  rw [h0, h1, h2, h3, h4]
  congr 1
  split
  · rw [h5 ‹_›]
  · rfl

/-- What a window's record holds of its pass `i`. -/
theorem record_pass {s : State} {t i : Nat} (hi : i < s.windows[t]!.roots.size) : (s.record t).passes[i]! =
    ⟨s.windows[t]!.roots[i]!, s.windows[t]!.plans[i]!, s.windows[t]!.heads[i]!⟩ := by
  unfold State.record
  dsimp only
  rw [getElem!_pos _ i (by simpa using hi)]
  simp only [Array.getElem_map, Array.getElem_range]

/-- A window's record and lengths are read before its audit. -/
theorem Kept.window {s s' : State} (h : Kept s s') (t : Nat) :
    s'.record t = s.record t ∧ lengths s' t = lengths s t :=
  ⟨record_congr h.1 (h.read Win.challenge (fun _ => rfl) t) (h.read Win.roots (fun _ => rfl) t)
      (h.read Win.plans (fun _ => rfl) t) (h.read Win.heads (fun _ => rfl) t) fun _ => h.read Win.roots (fun _ => rfl) _,
    congrArg (·.map (·.length)) (h.read Win.plans (fun _ => rfl) t)⟩

theorem Kept.fail (s : State) (t : Nat) (f : Failure) (a : Option (Nat × Nat)) : Kept s (s.fail t f a).2 := by
  unfold State.fail
  dsimp only
  split
  · exact ⟨rfl, rfl, (fun h => by cases h), Array.size_modify, fun _ => read_modify _ _ _ _ _ fun _ => rfl⟩
  · exact ⟨rfl, rfl, (fun h => by cases h), rfl, fun _ => rfl⟩

/-- What a later session keeps of a window: whether it was sampled, and of a sampled one all its record reads. -/
def Same (w w' : Win) : Prop :=
  w.drawn.isSome → w'.drawn = w.drawn ∧ (w.final = true → w'.final = true) ∧ w'.challenge = w.challenge ∧
    w'.roots = w.roots ∧ w'.plans = w.plans ∧ w'.heads = w.heads

theorem same_refl (w : Win) : Same w w := fun _ => ⟨rfl, id, rfl, rfl, rfl, rfl⟩

/-- Windows none of which is newly sampled or accepted, each sampled one as it was. -/
def Calm (ws ws' : Array Win) : Prop := ∀ u : Nat, Same ws[u]! ws'[u]! ∧ ws'[u]!.drawn = ws[u]!.drawn ∧
  (ws'[u]!.verdict = some .accept → ws[u]!.verdict = some .accept)

/-- A later session with `Calm` windows. -/
def Quiet (s s' : State) : Prop :=
  Calm s.windows s'.windows ∧ s'.digest = s.digest ∧ (s'.failed = none → s.failed = none)

theorem calm_refl (ws : Array Win) : Calm ws ws := fun _ => ⟨same_refl _, rfl, id⟩

theorem calm_trans {a b c : Array Win} (h : Calm a b) (k : Calm b c) : Calm a c := fun u => by
  obtain ⟨r, d, v⟩ := h u
  obtain ⟨r', d', v'⟩ := k u
  refine ⟨fun hu => ?_, d'.trans d, v ∘ v'⟩
  obtain ⟨-, f, a1, a2, a3, a4⟩ := r hu
  obtain ⟨-, f', b1, b2, b3, b4⟩ := r' (d ▸ hu)
  exact ⟨d'.trans d, f' ∘ f, b1.trans a1, b2.trans a2, b3.trans a3, b4.trans a4⟩


theorem calm_modify (ws : Array Win) (u : Nat) (f : Win → Win) (hs : Same ws[u]! (f ws[u]!))
    (hd : ∀ w, (f w).drawn = w.drawn) (hv : ∀ w, (f w).verdict = some .accept → w.verdict = some .accept) :
    Calm ws (ws.modify u f) := fun t => by
  rw [get!_modify]
  split
  · rename_i h; obtain ⟨rfl, -⟩ := h; exact ⟨hs, hd _, hv _⟩
  · exact calm_refl ws t

theorem calm_final (ws : Array Win) (u : Nat) : Calm ws (ws.modify u ({· with final := true})) :=
  calm_modify _ _ _ (fun _ => ⟨rfl, fun _ => rfl, rfl, rfl, rfl, rfl⟩) (fun _ => rfl) fun _ => id

theorem calm_push (ws : Array Win) (w : Win) (hd : w.drawn = none) (hv : w.verdict = none) : Calm ws (ws.push w) := by
  intro t
  rw [get!_push]
  split
  · rename_i h
    rw [getElem!_neg ws t (by omega)]
    exact ⟨(fun h => by cases h), hd, fun h => by rw [hv] at h; cases h⟩
  · exact calm_refl ws t

theorem calm_fail (s : State) (t : Nat) (f : Failure) (a : Option (Nat × Nat)) :
    Calm s.windows (s.fail t f a).2.windows := by
  unfold State.fail
  dsimp only
  split
  · exact calm_modify _ _ _ (fun _ => ⟨rfl, id, rfl, rfl, rfl, rfl⟩) (fun _ => rfl) fun _ h => by cases h
  · exact calm_refl _

theorem Quiet.trans {a b c : State} (h : Quiet a b) (k : Quiet b c) : Quiet a c :=
  ⟨calm_trans h.1 k.1, k.2.1.trans h.2.1, h.2.2 ∘ k.2.2⟩

theorem quiet_fail (s : State) (t : Nat) (f : Failure) (a : Option (Nat × Nat)) : Quiet s (s.fail t f a).2 :=
  ⟨calm_fail s t f a, rfl, fun h => by cases h⟩

/-- A P2 session's failure, or none where it had failed. -/
theorem p2fail_cases (s : State) : (P2Session.fail s).2 = s ∨ ∃ t f a, (P2Session.fail s).2 = (s.fail t f a).2 := by
  unfold P2Session.fail
  split
  · exact .inr ⟨_, _, _, rfl⟩
  · exact .inl rfl

/-! ## Each request of a session, by cases -/

/-- `s` with window `u` final. -/
def finalAt (s : State) (u : Nat) : State := { s with windows := s.windows.modify u ({· with final := true}) }

/-- `s` with window `u` sampled as `ds`. -/
def sampleAt (s : State) (u : Nat) (ds : Array (Nat × Nat)) (now : Nat) : State :=
  { s with windows := s.windows.modify u ({· with drawn := some ds, openedNs := some now}) }

variable {held : P2Session.Held} {s s' : State} {r : Session.Result} {now : Nat}

open private live from Poub.Session

theorem live_refused (h : live s = some r) : ∃ w, r = .refused w :=
  let ⟨_, _, e⟩ := Option.map_eq_some_iff.1 h
  ⟨_, e.symm⟩

theorem live_none (h : ∀ r, live s ≠ some r) : s.failed = none :=
  Option.map_eq_none_iff.1 (Option.eq_none_iff_forall_ne_some.2 h)

theorem start_cases (he : start s now = (r, s')) :
    (s' = s ∧ ∃ w, r = .refused w) ∨ s' = s.releaseCoin 0 now := by
  unfold start at he
  repeat' split at he
  all_goals cases he
  all_goals first
    | exact .inl ⟨rfl, _, rfl⟩
    | exact .inr rfl

/-- `s` with window `t`'s boundary passed. -/
def endAt (s : State) (t now : Nat) : State := { s with windows := s.windows.modify t ({· with boundaryNs := some now}) }

theorem boundary_cases (he : boundary s now = (r, s')) :
    (s' = s ∧ ∃ w, r = .refused w) ∨
      ∃ t, (Array.range s.windows.size).find? (s.windows[·]!.boundaryNs.isNone) = some t ∧
        ((t + 1 < s.params.windows ∧ s' = (endAt s t now).releaseCoin (t + 1) now) ∨
          (¬ t + 1 < s.params.windows ∧ s' = endAt s t now)) := by
  unfold boundary at he
  simp only [Id.run] at he
  repeat' split at he
  all_goals cases he
  all_goals first
    | exact .inl ⟨rfl, _, rfl⟩
    | exact .inl ⟨rfl, live_refused ‹_›⟩
    | exact .inr ⟨_, ‹_›, .inl ⟨‹_›, rfl⟩⟩
    | exact .inr ⟨_, ‹_›, .inr ⟨‹_›, rfl⟩⟩

theorem quiet_start (he : start s now = (r, s')) : Quiet s s' ∧ s'.coins = s.coins := by
  rcases start_cases he with ⟨rfl, -⟩ | rfl
  exacts [⟨⟨calm_refl _, rfl, id⟩, rfl⟩, ⟨⟨calm_push _ _ rfl rfl, rfl, id⟩, rfl⟩]

theorem quiet_boundary (he : boundary s now = (r, s')) : Quiet s s' ∧ s'.coins = s.coins := by
  have hb := fun t => calm_modify s.windows t ({· with boundaryNs := some now})
    (fun _ => ⟨rfl, id, rfl, rfl, rfl, rfl⟩) (fun _ => rfl) fun _ => id
  rcases boundary_cases he with ⟨rfl, -⟩ | ⟨t, -, ⟨-, rfl⟩ | ⟨-, rfl⟩⟩
  exacts [⟨⟨calm_refl _, rfl, id⟩, rfl⟩, ⟨⟨calm_trans (hb t) (calm_push _ _ rfl rfl), rfl, id⟩, rfl⟩,
    ⟨⟨hb t, rfl, id⟩, rfl⟩]

/-- What `receive` does to the window it adds a pass to: `root` and `pl` last, and nothing an audit wrote changed. -/
def Takes (root : ByteArray) (pl : Plan) (f : Win → Win) : Prop :=
  ∀ w, (f w).roots = w.roots.push root ∧ (f w).plans = w.plans.push pl ∧ (f w).challenge = w.challenge ∧
    (f w).boundaryNs = w.boundaryNs ∧ (f w).final = w.final ∧ (f w).drawn = w.drawn ∧ (f w).verdict = w.verdict

/-- `s'` is `s`, its window filling at most ended or failed, and then perhaps a pass of `root` added to window `t`, which is
the one filling and not final, or the next. -/
def Received (s s' : State) (t : Int) (root : ByteArray) (runs : Option (Array (Int × Int)))
    (change : Option (Array (Int × Int) × Array (Int × Int))) : Prop :=
  ∃ s₂, Kept s s₂ ∧ Quiet s s₂ ∧ s₂.coins = s.coins ∧ (s' = s₂ ∨ ∃ (u : Nat) (pl : Plan) (f : Win → Win) (j : _) (n : _) (q : _),
    t = u ∧ (u = s.filling ∧ s.windows[u]!.final = false ∨ u = s.filling + 1 ∧ u < s.windows.size) ∧
    (∀ rs, change = none → runs = some rs → Plan.make? rs s.extent = some pl) ∧ Takes root pl f ∧
    s' = { s₂ with windows := s₂.windows.modify u f, plan := pl, joined := j, step := n, planned := q })

theorem receive_cases {t i : Int} {root : ByteArray} {runs : Option (Array (Int × Int))}
    {change : Option (Array (Int × Int) × Array (Int × Int))} {st : Option Int}
    (he : receive s t i root runs change st now = (r, s')) : Received s s' t root runs change := by
  have failed : ∀ {s₂ : State} {u f a}, s₂.fail u f a = (r, s') → Kept s s₂ → Quiet s s₂ → s₂.coins = s.coins →
      Received s s' t root runs change := fun h k q c => by
    obtain rfl := (congrArg Prod.snd h).symm
    exact ⟨_, k.trans (.fail _ _ _ _), q.trans (quiet_fail _ _ _ _), c, .inl rfl⟩
  have k₀ : Kept s s ∧ Quiet s s ∧ s.coins = s.coins := ⟨.refl s, ⟨calm_refl _, rfl, id⟩, rfl⟩
  -- `split` simplifies the whole rest of the body at each step; these only take the case apart.
  have opt : ∀ {o : Option Result} {f : Result → Id (Result × State)} {k : Id (Result × State)},
      (match o with | some q => f q | _ => k) = (r, s') → (∃ q, f q = (r, s')) ∨ k = (r, s') := by
    intro o f k e; cases o; exacts [.inr e, .inl ⟨_, e⟩]
  have cond : ∀ {c : Prop} [Decidable c] {a k : Id (Result × State)}, (if c then a else k) = (r, s') →
      a = (r, s') ∨ k = (r, s') := by intro c _ a k e; split at e; exacts [.inl e, .inr e]
  unfold receive at he
  replace he := opt he
  rcases he with ⟨_, he⟩ | he
  · cases he; exact ⟨_, k₀.1, k₀.2.1, rfl, .inl rfl⟩
  replace he := cond he
  rcases he with he | he
  · cases he; exact ⟨_, k₀.1, k₀.2.1, rfl, .inl rfl⟩
  replace he := cond he
  rcases he with he | he
  · exact failed he k₀.1 k₀.2.1 rfl
  extract_lets s₀ jp s₁ at he
  have key : ∀ s₂ : State, Kept s s₂ → Quiet s s₂ → s₂.coins = s.coins → s₂.extent = s.extent → t = s₂.filling →
      (s₂.filling = s.filling ∧ s.windows[s₂.filling]!.final = false ∨
        s₂.filling = s.filling + 1 ∧ s₂.filling < s.windows.size) → jp () s₂ = (r, s') → Received s s' t root runs change := by
    intro s₂ k q c x ht hw hj
    dsimp only [jp] at hj
    repeat' first | (replace hj := cond hj; rcases hj with hj | hj) | split at hj
    all_goals first
      | (with_reducible have h := failed hj
         exact h k q c)
      | (cases hj
         refine ⟨s₂, k, q, c, .inr ⟨s₂.filling, _, _, _, _, _, ht, hw, ?_, ?_, rfl⟩⟩
         · rintro rs rfl rfl
           rwa [← x]
         · exact fun _ => ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩)
  split at he
  · rename_i hc
    simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hc
    obtain ⟨⟨h1, -⟩, h3⟩ := hc
    change t < (s.windows.size : Int) at h3
    change t = (s.filling : Int) + 1 at h1
    refine key s₁ ?_ ?_ rfl rfl ?_ ?_ he
    · exact .modify _ _ _ fun _ => rfl
    · exact ⟨calm_final _ _, rfl, id⟩
    · show t = (t.toNat : Int); omega
    · show t.toNat = _ ∧ _ ∨ t.toNat = _ ∧ t.toNat < _; omega
  · split at he
    · exact failed he k₀.1 k₀.2.1 rfl
    · rename_i hno
      simp only [Bool.or_eq_true, not_or, bne_iff_ne, ne_eq, not_not] at hno
      exact key s₀ k₀.1 k₀.2.1 rfl rfl hno.1.1.1 (.inl ⟨rfl, by simpa using hno.1.2⟩) he

/-- What `verifyBy` does: nothing, a failure, or an accept of a sampled window whose sample passes `check`. -/
theorem verifyBy_cases {t : Int} {check : Array (Nat × Nat) → Verdict} (he : verifyBy s t check = (r, s')) :
    (s' = s ∧ ∃ w, r = .refused w) ∨ (∃ u f a, s' = (s.fail u f a).2) ∨
      ∃ (u : Nat) (ds : _), t = u ∧ s.failed = none ∧ u < s.windows.size ∧ s.windows[u]!.drawn = some ds ∧
        s.windows[u]!.verdict = none ∧ ds.size ≠ 0 ∧ check ds = .accept ∧
        s' = { s with windows := s.windows.modify u ({· with verdict := some .accept}) } := by
  unfold verifyBy at he
  simp only [Id.run] at he
  split at he
  · cases he; exact .inl ⟨rfl, live_refused ‹_›⟩
  rename_i hl
  split at he
  · cases he; exact .inl ⟨rfl, _, rfl⟩
  rename_i ht
  simp only [ge_iff_le, Bool.or_eq_true, decide_eq_true_eq, not_or, Int.not_lt, Int.not_le] at ht
  obtain ⟨u, rfl⟩ := Int.eq_ofNat_of_zero_le ht.1
  simp only [Int.toNat_natCast] at he
  split at he
  rotate_left
  · cases he; exact .inl ⟨rfl, _, rfl⟩
  split at he
  · cases he; exact .inl ⟨rfl, _, rfl⟩
  rename_i hv
  split at he
  · cases he; exact .inr (.inl ⟨_, _, _, rfl⟩)
  rename_i h0
  split at he
  · cases he
    exact .inr (.inr ⟨u, _, rfl, live_none hl, by omega, ‹_›, by simpa using hv, by simpa using h0, ‹_›, rfl⟩)
  · cases he; exact .inr (.inl ⟨_, _, _, rfl⟩)

/-- What a close does: refuses and changes nothing, rejects, or samples its window, unsampled until then, when every
window before it is sampled. -/
theorem close_cases {t : Int} {now : Nat} {r : Session.Result}
    (he : Session.close s t now = .ok (r, s')) :
    (∃ w, r = .refused w ∧ s' = s) ∨
    (∃ f, r = .rejected t.toNat f none ∧
      s' = (State.fail (finalAt s t.toNat) t.toNat f).2) ∨
    ∃ ds, r = .sampled ds ∧ s.failed = none ∧ t.toNat < s.windows.size ∧ s.windows[t.toNat]!.drawn = none ∧
      (∀ v < t.toNat, s.windows[v]!.drawn.isSome) ∧
      receiptSample s.params.samples s.coins[s.params.windows + t.toNat]! (lengths s t.toNat) = some ds ∧
      s' = sampleAt (finalAt s t.toNat) t.toNat ds now := by
  unfold Session.close at he
  dsimp only at he
  split at he
  · cases he; exact .inl ((live_refused ‹_›).imp fun _ h => ⟨h, rfl⟩)
  rename_i hlive
  split at he
  · cases he; exact Or.inl ⟨_, rfl, rfl⟩
  rename_i ht
  split at he
  · cases he; exact Or.inl ⟨_, rfl, rfl⟩
  rename_i hd
  split at he
  · cases he; exact Or.inl ⟨_, rfl, rfl⟩
  rename_i hb
  simp only [ge_iff_le, Bool.or_eq_true, decide_eq_true_eq, not_or, Int.not_lt, Int.not_le] at ht
  have hd : s.windows[t.toNat]!.drawn = none := by simpa using hd
  have hb : ∀ v < t.toNat, s.windows[v]!.drawn.isSome := by
    intro v hv
    have hvs : v < s.windows.size := by omega
    cases hn : s.windows[v]!.drawn with
    | some d => rfl
    | none =>
      refine (hb ?_).elim
      rw [Array.any_eq_true]
      refine ⟨v, by rw [Array.size_extract]; omega, ?_⟩
      rw [getElem!_pos s.windows v hvs] at hn
      simp [Array.getElem_extract, hn]
  repeat' split at he
  all_goals cases he
  all_goals first
    | exact Or.inl ⟨_, rfl, rfl⟩
    | exact Or.inr (Or.inl ⟨_, rfl, rfl⟩)
    | exact Or.inr (Or.inr ⟨_, rfl, live_none hlive, by omega, hd, hb, by assumption, rfl⟩)

/-! ## The requests of a log -/

/-- An event with its coin: the coin set, the session's step, no coin read unset, a refused event's coins dropped. -/
theorem eventOn_ok {ev : Event} {coin : Option ByteArray} {r : Session.Result}
    (h : Verifier.eventOn 2 1 s ev coin = .ok (r, s')) :
    ∃ s₁ s₂, (match coin with | some c => Verifier.withCoin 1 s ev c | none => pure s) = .ok s₁ ∧
      Session.step s₁ ev = .ok (r, s₂) ∧ Verifier.unset 1 s₂ ev (some r) = none ∧ s' = Verifier.kept s r s₂ := by
  have key : ∀ w : V State, (do
      let s₁ ← w
      let (res, s₂) ← Session.step s₁ ev
      if let some why := Verifier.unset 1 s₂ ev (some res) then throw why
      pure (res, Verifier.kept s res s₂)) = Except.ok (r, s') → ∃ s₁ s₂, w = .ok s₁ ∧
        Session.step s₁ ev = .ok (r, s₂) ∧ Verifier.unset 1 s₂ ev (some r) = none ∧ s' = Verifier.kept s r s₂ := by
    intro w hw
    obtain ⟨s₁, h₁, hw⟩ := bind_eq_ok_iff.1 hw
    obtain ⟨⟨r', s₂⟩, h₂, hw⟩ := bind_eq_ok_iff.1 hw
    dsimp only at hw
    split at hw <;> cases hw
    exact ⟨s₁, s₂, h₁, h₂, Option.eq_none_iff_forall_ne_some.2 ‹_›, rfl⟩
  cases coin <;> exact key _ h

theorem get!_set! (c : Array ByteArray) (i j : Nat) (x : ByteArray) (h : j ≠ i) : (c.set! i x)[j]! = c[j]! := by
  simp [Array.set!, getElem!_def, Array.getElem?_setIfInBounds_ne (fun h' => h h'.symm)]

/-- Setting an event's coin changes only that coin: the next window's challenge, or the closed window's sample's. -/
theorem withCoin_ok {s₁ : State} {ev : Event} {c : ByteArray} (h : Verifier.withCoin 1 s ev c = .ok s₁) :
    match ev with
    | .start _ | .boundary _ => s.windows.size < s.params.windows ∧ s.windows.size < s.coins.size ∧
        s₁ = { s with coins := s.coins.set! s.windows.size c }
    | .close t _ => 0 ≤ t ∧ s.params.windows + t.toNat < s.coins.size ∧
        s₁ = { s with coins := s.coins.set! (s.params.windows + t.toNat) c }
    | _ => True := by
  unfold Verifier.withCoin at h
  simp only [bind, Except.bind, throw, throwThe, MonadExceptOf.throw, pure, Except.pure, Nat.div_one] at h
  cases ev with
  | start | boundary =>
    dsimp only at h ⊢
    repeat' split at h
    all_goals cases h
    exact ⟨by assumption, (Array.getElem?_eq_some_iff.1 (by assumption)).1, rfl⟩
  | close t now =>
    dsimp only at h ⊢
    split at h
    · cases h
    split at h
    · cases h
    rename_i ht
    repeat' split at h
    all_goals cases h
    refine ⟨?_, (Array.getElem?_eq_some_iff.1 (by assumption)).1, rfl⟩
    simp only [Bool.not_eq_true', Bool.not_eq_false, Bool.and_eq_true, decide_eq_true_eq] at ht
    exact ht.1
  | _ => trivial
/-- An event of the log, taken: its coin set, the session's step, no coin read unset, a refused event's coins dropped. -/
theorem step_event {ev : Event} {co : Option ByteArray} (h : P2Protocol.step held s (.event ev co) = .ok s') :
    ∃ r s₁ s₂, (match co.map (match ev with | .close .. => id | _ => (·.extract 0 Codec.COIN_BYTES)) with
        | some c => Verifier.withCoin 1 s ev c | none => pure s) = .ok s₁ ∧
      Session.step s₁ ev = .ok (r, s₂) ∧ Verifier.unset 1 s₂ ev (some r) = none ∧ s' = Verifier.kept s r s₂ := by
  have key : ∀ co, (do let (_, s) ← Verifier.eventOn 2 1 s ev co; pure s : V State) = .ok s' →
      ∃ r s₁ s₂, (match co with | some c => Verifier.withCoin 1 s ev c | none => pure s) = .ok s₁ ∧
        Session.step s₁ ev = .ok (r, s₂) ∧ Verifier.unset 1 s₂ ev (some r) = none ∧ s' = Verifier.kept s r s₂ := by
    intro co hk
    obtain ⟨q, h₁, hk⟩ := bind_eq_ok_iff.1 hk
    cases hk
    exact ⟨q.1, eventOn_ok h₁⟩
  unfold P2Protocol.step at h
  cases ev with
  | start | boundary | close => exact key _ h
  | _ => cases h

/-- An event of the log is the session's step, but for the coins. -/
theorem event_coins {ev : Event} {co : Option ByteArray} (h : P2Protocol.step held s (.event ev co) = .ok s') :
    ∃ r c c' s₂, Session.step { s with coins := c } ev = .ok (r, s₂) ∧ s' = { s₂ with coins := c' } := by
  obtain ⟨r, s₁, s₂, h₁, h₂, -, rfl⟩ := step_event h
  have : ∃ c, s₁ = { s with coins := c } := by
    generalize co.map _ = co' at h₁
    cases co' with
    | none => cases h₁; exact ⟨s.coins, rfl⟩
    | some c =>
      have := withCoin_ok h₁
      cases ev with
      | start | boundary | close => exact ⟨_, this.2.2⟩
      | _ => cases h
  obtain ⟨c, rfl⟩ := this
  refine ⟨r, c, ?_⟩
  unfold Verifier.kept
  split
  · exact ⟨s.coins, s₂, h₂, rfl⟩
  · exact ⟨s₂.coins, s₂, h₂, rfl⟩

/-- A request that closes a window or opens its receipts. -/
def Audit : P2Protocol.Op → Prop
  | .event (.close ..) _ => True
  | .openings .. => True
  | _ => False

theorem kept_p2fail (s : State) : Kept s (P2Session.fail s).2 := by
  obtain e | ⟨t, f, a, e⟩ := p2fail_cases s <;> rw [e]
  exacts [.refl _, .fail _ _ _ _]

theorem kept_close {t : Int} (he : Session.close s t now = .ok (r, s')) : Kept s s' := by
  have hf : Kept s (finalAt s t.toNat) := .modify _ _ _ fun _ => rfl
  rcases close_cases he with ⟨-, -, rfl⟩ | ⟨_, -, rfl⟩ | ⟨_, -, -, -, -, -, -, rfl⟩
  exacts [.refl _, hf.trans (.fail _ _ _ _), hf.trans (.modify _ _ _ fun _ => rfl)]

/-- **An audit leaves all of a window but its audit.** -/
theorem step_kept {op : P2Protocol.Op} (ha : Audit op) (h : P2Protocol.step held s op = .ok s') : Kept s s' := by
  match op, ha with
  | .event (.close t now) co, _ =>
    obtain ⟨r, c, c', s₂, h₂, rfl⟩ := event_coins h
    exact (kept_close h₂ :)
  | .openings t line, _ =>
    cases h
    unfold P2Session.verify
    split
    · exact kept_p2fail s
    · dsimp only
      generalize he : verifyBy s t _ = q
      obtain ⟨r, s'⟩ := q
      rcases verifyBy_cases he with ⟨rfl, -⟩ | ⟨_, _, _, rfl⟩ | ⟨_, _, -, -, -, -, -, -, -, rfl⟩
      exacts [.refl _, .fail _ _ _ _, .modify _ _ _ fun _ => rfl]

/-- A window's roots and plans. -/
def passes (w : Win) : Array ByteArray × Array Plan := (w.roots, w.plans)

/-- The held plan's runs as a root's line hands them to the session. -/
def runsOf (pl : Plan) : Array (Int × Int) := pl.runs.map fun (f, c) => ((f : Int), (c : Int))

/-- **A request leaves every window's roots and plans alone, but a root's own window**, whose plans it adds the held runs'
to. -/
theorem step_passes {op : P2Protocol.Op} (h : P2Protocol.step held s op = .ok s') :
    s'.digest = s.digest ∧ ∀ u : Nat, passes s'.windows[u]! = passes s.windows[u]! ∨
      (∃ i now line, op = .root u i now line) ∧
        ∀ x ∈ s'.windows[u]!.plans, x ∈ s.windows[u]!.plans ∨ Plan.make? (runsOf held.plan) s.extent = some x := by
  have kept : ∀ {s'} {Q : Nat → Prop}, Kept s s' →
      s'.digest = s.digest ∧ ∀ u : Nat, passes s'.windows[u]! = passes s.windows[u]! ∨ Q u :=
    fun k => ⟨k.1, fun u => .inl (k.read passes (fun _ => rfl) u)⟩
  cases op with
  | fail => cases h; exact kept (kept_p2fail s)
  | openings t line => exact kept (step_kept (op := .openings t line) trivial h)
  | event ev co =>
    cases ev with
    | close t now => exact kept (step_kept (op := .event (.close t now) co) trivial h)
    | start now =>
      obtain ⟨r, c, c', s₂, h₂, rfl⟩ := event_coins h
      injection h₂ with h₂
      rcases start_cases h₂ with ⟨rfl, -⟩ | rfl
      · exact ⟨rfl, fun _ => .inl rfl⟩
      · exact ⟨rfl, fun u => .inl (read_push passes _ _ (by rfl) u)⟩
    | boundary now =>
      obtain ⟨r, c, c', s₂, h₂, rfl⟩ := event_coins h
      injection h₂ with h₂
      have e := fun t u => read_modify passes s.windows t u ({· with boundaryNs := some now}) fun _ => rfl
      rcases boundary_cases h₂ with ⟨rfl, -⟩ | ⟨t, -, ⟨-, rfl⟩ | ⟨-, rfl⟩⟩
      · exact ⟨rfl, fun _ => .inl rfl⟩
      · exact ⟨rfl, fun u => .inl ((read_push passes _ _ (by rfl) u).trans (e t u))⟩
      · exact ⟨rfl, fun u => .inl (e t u)⟩
    | _ => cases h
  | root t i now line =>
    cases h
    unfold P2Session.receive
    split
    · exact kept (kept_p2fail s)
    dsimp only
    generalize he : receive s t i _ _ _ _ now = q
    obtain ⟨r, s'⟩ := q
    obtain ⟨s₂, k, -, -, rfl | ⟨u, pl, f, _, _, _, rfl, -, hm, hf, rfl⟩⟩ := receive_cases he
    · exact kept k
    have k₂ := k.read passes fun _ => rfl
    refine ⟨k.1, fun v => ?_⟩
    dsimp only
    rw [get!_modify]
    split
    · rename_i hv
      obtain ⟨rfl, -⟩ := hv
      refine .inr ⟨⟨_, _, _, rfl⟩, fun x hx => ?_⟩
      rw [(hf _).2.1, show s₂.windows[u]!.plans = _ from congrArg Prod.snd (k₂ u)] at hx
      exact (Array.mem_push.1 hx).imp id (by rintro rfl; exact hm _ rfl rfl)
    · exact .inl (k₂ v)

/-! ## The replay as a fold -/

theorem foldlM_cons_ok {α σ : Type} {f : σ → α → V σ} {a : α} {l : List α} {s s' : σ} :
    (a :: l).foldlM f s = .ok s' ↔ ∃ s₁, f s a = .ok s₁ ∧ l.foldlM f s₁ = .ok s' := by
  rw [List.foldlM_cons, bind_eq_ok_iff]

/-- A fold keeps what each step keeps, and each step it took shows `Q` of its element. -/
theorem foldlM_keeps {α σ : Type} (I : σ → Prop) (Q : α → Prop) {f : σ → α → V σ} : ∀ {l : List α} {s s' : σ},
    (∀ a ∈ l, ∀ s s', I s → f s a = .ok s' → I s' ∧ Q a) → I s → l.foldlM f s = .ok s' → I s' ∧ ∀ a ∈ l, Q a
  | [], _, _, _, hs, h => by cases h; exact ⟨hs, by simp⟩
  | a :: l, s, s', each, hs, h => by
    obtain ⟨s₁, h₁, h⟩ := foldlM_cons_ok.1 h
    obtain ⟨i, q⟩ := each a List.mem_cons_self s s₁ hs h₁
    obtain ⟨i, qs⟩ := foldlM_keeps I Q (fun b m => each b (List.mem_cons_of_mem _ m)) i h
    exact ⟨i, List.forall_mem_cons.2 ⟨q, qs⟩⟩

theorem requestOf_ok {held : P2Session.Held} {a : P2Session.Auditor} {r : Lean.Json} {x : Session.Params}
    (h : P2Session.requestOf held a r = .ok x) : x = a.params := by
  unfold P2Session.requestOf P2Session.heldTo at h
  cases ha : P2Session.askedOf held r with
  | error w => rw [ha] at h; cases h
  | ok b =>
    rw [ha] at h
    simp only [bind, Except.bind, throw, throwThe, MonadExceptOf.throw, pure, Except.pure] at h
    split at h <;> cases h
    rfl

/-- The session of the auditor's own parameters before its first event. -/
def before (held : P2Session.Held) (notBefore : Nat) : State :=
  P2Session.init held P2Session.SESSION.params
    (Array.replicate (2 * P2Session.SESSION.params.windows) ByteArray.empty) notBefore

/-- **The replay of a log is its requests, folded** from the session's first state, on a request that restates the auditor's
parameters. -/
theorem replay_iff {p : P2Protocol.Params} {c : P2Protocol.Commitment} {e : P2Protocol.Evidence} {s : State} :
    P2Protocol.replay p c e = .ok s ↔
      P2Session.requestOf c.held P2Session.SESSION p.request = .ok P2Session.SESSION.params ∧
        (e.log.toList.map (·.op)).foldlM (P2Protocol.step c.held) (before c.held p.notBeforeNs) = .ok s := by
  have key : ∀ (f : Nat → State → V (ForInStep State)),
      (∀ k x, (∃ w, f k x = .error w ∧ ∃ w, P2Protocol.step c.held x e.log[k]!.op = .error w) ∨
        ∃ s', f k x = .ok (.yield s') ∧ P2Protocol.step c.held x e.log[k]!.op = .ok s') →
      ∀ (ops : List P2Protocol.Op) (i : Nat) (x : State), (∀ k (hk : k < ops.length), e.log[i + k]!.op = ops[k]) →
        (forIn (List.range' i ops.length) x f = .ok s ↔ ops.foldlM (P2Protocol.step c.held) x = .ok s) := by
    intro f hf ops
    induction ops with
    | nil => intro i x _; rfl
    | cons op ops ih =>
      intro i x ho
      have h0 : e.log[i]!.op = op := ho 0 (by simp)
      rw [foldlM_cons_ok, List.length_cons, List.range'_succ, List.forIn_cons]
      rcases hf i x with ⟨w, h₁, w', h₂⟩ | ⟨s', h₁, h₂⟩ <;> rw [h0] at h₂ <;> simp only [h₁, h₂, bind, Except.bind]
      · simp
      · simpa using ih (i + 1) s' fun k hk => by
          rw [show i + 1 + k = i + (k + 1) by omega]; exact ho (k + 1) (by simpa using hk)
  unfold P2Protocol.replay
  cases hr : P2Session.requestOf c.held P2Session.SESSION p.request with
  | error w => simp [bind, Except.bind, throw, throwThe, MonadExceptOf.throw]
  | ok x =>
    obtain rfl := requestOf_ok hr
    simp only [pure_bind, bind_pure, Std.Legacy.Range.forIn_eq_forIn_range', Std.Legacy.Range.size, Nat.sub_zero,
      Nat.add_sub_cancel, Nat.div_one, true_and]
    rw [show e.log.size = (e.log.toList.map (·.op)).length by simp]
    refine key _ (fun k x => ?_) _ 0 _ fun k hk => ?_
    · cases h : P2Protocol.step c.held x e.log[k]!.op with
      | error w => exact .inl ⟨_, rfl, _, rfl⟩
      | ok s' => exact .inr ⟨s', rfl, rfl⟩
    · have hk : k < e.log.size := by simpa using hk
      simp [getElem!_pos e.log k hk]

end Verity.Constructions.PoUB
