import Proofs.Constructions.Poub.Relation
import Proofs.Properties.Poub.Remote.Run
import Proofs.Properties.Poub.Remote.Window

/-!
# PoUB (P2): what the replay of a log keeps

`Good` is the invariant of the replay (`Good.step`, `replay_good`): a window is sampled once, from the coins its close came
with and after every window before it, and an accepted verdict means its presented openings all open. `Later` is the fact
under it: a request changes nothing that the record of a window already sampled reads.
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub

open _root_.Poub _root_.Poub.Session Properties.Poub

/-! ## An accepted window's openings -/

/-- A check's loop that returns at its first failure, and goes on to `rest` when none fails: where it gives `v`, and no
failure is `v`, every step was good and `rest` gave `v`. -/
theorem forIn_ok {α β σ : Type} (Inv : σ → Prop) (Good : α → Prop) {v : β}
    {f : α → Option β × σ → Id (ForInStep (Option β × σ))} {rest : Option β × σ → Id β} {l : List α} {m : σ}
    (h : (forIn l (none, m) f >>= rest) = v) (early : ∀ b s, rest (some b, s) = b) (hm : Inv m)
    (hf : ∀ a m, Inv m → (∃ m', Inv m' ∧ Good a ∧ f a (none, m) = pure (.yield (none, m'))) ∨
      ∃ b m', b ≠ v ∧ f a (none, m) = pure (.done (some b, m'))) :
    (∀ a ∈ l, Good a) ∧ ∃ s, rest (none, s) = v := by
  replace h : rest ((forIn l (none, m) f).run.1, (forIn l (none, m) f).run.2) = v := h
  rcases forIn_good Inv Good (· ≠ v) f hf l m hm with ⟨h1, h2⟩ | ⟨b, h1, h2⟩ <;> rw [h1] at h
  · exact ⟨h2, _, h⟩
  · exact absurd ((early _ _).symm.trans h) h2

/-- Where `P2.checkOpeningWith` finds nothing wrong, the receipt `Opens`. -/
theorem opens_of_check {reg : P2.Registration} {seed : ByteArray} {pass : PassRecord} {i p : Nat} {o : P2.Opening}
    (h : P2.checkOpeningWith (P2.unitSigns seed reg.rows) reg seed pass.plan pass.root i p o = none) :
    Opens reg seed pass i p o := by
  unfold P2.checkOpeningWith at h
  simp only [Id.run] at h
  split at h
  · cases h
  rename_i hf
  simp only [Bool.or_eq_true, decide_eq_true_eq, not_or, ne_eq, Decidable.not_not] at hf
  split at h
  rotate_left
  · cases h
  rename_i y hy
  split at h
  · cases h
  rename_i hl
  rw [Std.Legacy.Range.forIn_eq_forIn_range'] at h
  obtain ⟨paths, _, h⟩ := forIn_ok (fun _ => True)
    (fun b => reg.checkPath (P2.UNIT_BLOCKS * pass.plan.block p + b) o.blocks[b]! o.paths[b]! = true) h (fun _ _ => rfl) trivial (by
      intro b m _
      by_cases hb : reg.checkPath (P2.UNIT_BLOCKS * pass.plan.block p + b) o.blocks[b]! o.paths[b]! = true
      · left; exact ⟨(), trivial, hb, by simp [hb]⟩
      · right; exact ⟨some Failure.payloadPath, (), by simp, by simp [hb]⟩)
  have hr : receiptOf reg seed (pass.plan.block p) (unitOf o) = y := Decidable.byContradiction fun hne => by
    have hb : (receiptOf reg seed (pass.plan.block p) (unitOf o) != y) = true := by simpa using hne
    simp only [receiptOf, unitOf] at hb
    simp [hb] at h
  refine ⟨hf.1.1.1.1.1.1, hf.1.1.1.1.1.2, fun b hb => paths b ?_, hf.1.2, by simpa using hl, hy.trans (congrArg some hr.symm)⟩
  simp only [Std.Legacy.Range.size, List.mem_range'_1]; omega

/-- A window's openings are accepted only if they all open. -/
theorem allOpen_of_check {reg : P2.Registration} {w : WindowRecord} {ds : Array (Nat × Nat)}
    {os : Array P2.Opening} (h : P2Session.checkOpenings reg w ds os = .accept) : AllOpen reg w ds os := by
  unfold P2Session.checkOpenings at h
  simp only [Id.run] at h
  split at h
  · exact absurd h (reject_ne_accept _ _)
  rename_i hsize
  refine ⟨by simpa using hsize, ?_⟩
  rw [Std.Legacy.Range.forIn_eq_forIn_range'] at h
  obtain ⟨all, -⟩ := forIn_ok
    (fun m : Std.HashMap Nat (ByteArray × Array ByteArray) => ∀ i x, m.get? i = some x →
      x = (w.seedOf i, P2.unitSigns (w.seedOf i) reg.rows))
    (fun k => ∀ hk : k < ds.size, Opens reg (w.seedOf ds[k].1) w.passes[ds[k].1]! ds[k].1 ds[k].2 os[k]!)
    h (fun _ _ => rfl) (by intro i r hr; simp at hr) (by
      intro k m hm
      have hg : m.get? ds[k]!.1 = none ∨
          m.get? ds[k]!.1 = some (w.seedOf ds[k]!.1, P2.unitSigns (w.seedOf ds[k]!.1) reg.rows) := by
        cases hg : m.get? ds[k]!.1 with
        | none => exact Or.inl rfl
        | some r => exact Or.inr (by rw [hm _ _ hg])
      rcases hg with hg | hg <;> simp only [hg] <;>
      cases hc : P2.checkOpeningWith (P2.unitSigns (w.seedOf ds[k]!.1) reg.rows) reg (w.seedOf ds[k]!.1)
        w.passes[ds[k]!.1]!.plan w.passes[ds[k]!.1]!.root ds[k]!.1 ds[k]!.2 os[k]! <;>
      first
        | (right; exact ⟨_, _, by simp, rfl⟩)
        | (left
           refine ⟨_, ?_, fun hk => by rw [← getElem!_pos ds k hk]; exact opens_of_check hc, rfl⟩
           intro i r hi
           rw [Std.HashMap.get?_insert] at hi
           split at hi
           · rename_i heq
             simp only [beq_iff_eq] at heq
             subst heq; simpa using hi.symm
           · exact hm i r hi))
  exact fun k hk => all k (by simp [Std.Legacy.Range.size, List.mem_range'_1]; omega) hk

/-- The chunked check, whose chunks run on threads, accepts only what opens throughout. -/
theorem allOpen_of_chunked {size : Nat} {reg : P2.Registration} {w : WindowRecord} {ds : Array (Nat × Nat)}
    {os : Array P2.Opening} (h : P2Session.checkOpeningsChunked size reg w ds os = .accept) :
    AllOpen reg w ds os := by
  unfold P2Session.checkOpeningsChunked at h
  simp only [Id.run] at h
  split at h
  · exact absurd h (reject_ne_accept _ _)
  rename_i hsize
  have hsize : os.size = ds.size := by simpa using hsize
  generalize hs : max 1 size = s at h
  have hs0 : 0 < s := by omega
  obtain ⟨all, -⟩ := forIn_ok (fun _ => True) (fun t : Task Verdict => t.get = Verdict.accept) h (fun _ _ => rfl) trivial (by
    intro t m _
    by_cases ht : t.get = Verdict.accept
    · left; exact ⟨(), trivial, ht, by simp [ht]⟩
    · right; exact ⟨_, (), ht, by simp [ht]⟩)
  refine ⟨hsize, fun k hk => ?_⟩
  have hc := le_ceil_mul ds.size s hs0
  have hd := Nat.div_add_mod k s
  have hm := Nat.mod_lt k hs0
  have hkc : k / s < (ds.size + s - 1) / s := (Nat.div_lt_iff_lt_mul hs0).2 (by omega)
  have h3 := allOpen_of_check (all _ (List.mem_map.2 ⟨k / s, List.mem_range.2 hkc, rfl⟩))
  have e : k / s * s = s * (k / s) := Nat.mul_comm _ _
  have hk' : k % s < (ds.extract (k / s * s) ((k / s + 1) * s)).size := by
    rw [Array.size_extract, Nat.add_mul]; omega
  have h4 := h3.2 (k % s) hk'
  have i1 : k / s * s + k % s = k := by omega
  have e1 : (ds.extract (k / s * s) ((k / s + 1) * s))[k % s] = ds[k] := by
    rw [Array.getElem_extract]; simp only [i1]
  have e2 : (os.extract (k / s * s) ((k / s + 1) * s))[k % s]! = os[k]! := by
    rw [getElem!_pos _ _ (by rw [Array.size_extract, Nat.add_mul]; omega), getElem!_pos _ _ (by omega),
      Array.getElem_extract]
    simp only [i1]
  rwa [e1, e2] at h4

/-! ## The invariant -/

/-- What a later session keeps of a window: whether it was sampled, and of a sampled one all its record reads. -/
def Same (w w' : Win) : Prop :=
  w.drawn.isSome → w'.drawn = w.drawn ∧ (w.final = true → w'.final = true) ∧ w'.challenge = w.challenge ∧
    w'.roots = w.roots ∧ w'.plans = w.plans ∧ w'.heads = w.heads

/-- **`s'` comes after `s`**: on the same registration, every window sampled in `s` is as it was. -/
def Later (s s' : State) : Prop :=
  s'.digest = s.digest ∧ (s'.failed = none → s.failed = none) ∧ ∀ u : Nat, Same s.windows[u]! s'.windows[u]!

/-- What the replay of the log `e` keeps, for a session at `P` on `reg`. -/
structure Good (e : P2Protocol.Evidence) (P : Session.Params) (reg : P2.Registration) (s : State) : Prop where
  inv : Inv s
  params : s.params = P
  still : s.reg = P2Session.standIn reg ∧ s.appendCoins = #[]
  fresh : s.failed = none → ∀ u : Nat, s.windows[u]!.drawn = none → s.coins[P.windows + u]! = ByteArray.empty
  sampled : ∀ (u : Nat) d, s.windows[u]!.drawn = some d → s.windows[u]!.final = true ∧
    (∀ v < u, s.windows[v]!.drawn.isSome) ∧
    ∃ coin, Released e u coin ∧ receiptSample P.samples coin (lengths s u) = some d
  accepted : ∀ u : Nat, s.windows[u]!.verdict = some .accept →
    ∃ ds os, s.windows[u]!.drawn = some ds ∧ ds.size ≠ 0 ∧ Presented e u os ∧ AllOpen reg (s.record u) ds os

variable {e : P2Protocol.Evidence} {P : Session.Params} {held : P2Session.Held} {s s' : State}

/-- **A sampled window's record never changes.** -/
theorem Good.record_eq (h : Good e P held.reg s) (hl : Later s s') {u : Nat} {d : Array (Nat × Nat)}
    (hd : s.windows[u]!.drawn = some d) : s'.record u = s.record u := by
  obtain ⟨-, -, a1, a2, a3, a4⟩ := hl.2.2 u (by rw [hd]; rfl)
  unfold State.record
  dsimp only
  rw [a1, a2, a3, a4, hl.1]
  rcases Nat.eq_zero_or_pos u with rfl | h0
  · rfl
  · rw [(hl.2.2 (u - 1) ((h.sampled u d hd).2.1 (u - 1) (by omega))).2.2.2.1]

/-- **The invariant's step.** A later session is `Good` if each window it newly samples is the draw from released coins
after every window before it, and each it newly accepts has its presented openings open. -/
theorem Good.next (h : Good e P held.reg s) (hi : Inv s') (hp : Frame s s') (hl : Later s s')
    (hc : s'.failed = none → ∀ u : Nat, s'.windows[u]!.drawn = none →
      s'.coins[P.windows + u]! = s.coins[P.windows + u]!)
    (hdraw : ∀ (u : Nat) d, s.windows[u]!.drawn = none → s'.windows[u]!.drawn = some d →
      s'.windows[u]!.final = true ∧ (∀ v < u, s.windows[v]!.drawn.isSome) ∧
        ∃ coin, Released e u coin ∧ receiptSample P.samples coin (lengths s' u) = some d)
    (hacc : ∀ u : Nat, s'.windows[u]!.verdict = some .accept → s.windows[u]!.verdict = some .accept ∨
      ∃ ds os, s.windows[u]!.drawn = some ds ∧ ds.size ≠ 0 ∧ Presented e u os ∧ AllOpen held.reg (s.record u) ds os) :
    Good e P held.reg s' := by
  have mono : ∀ v : Nat, s.windows[v]!.drawn.isSome → s'.windows[v]!.drawn.isSome := fun v hv => by
    rw [(hl.2.2 v hv).1]; exact hv
  refine ⟨hi, hp.1.trans h.params, ⟨hp.2.1.trans h.still.1, hp.2.2.trans h.still.2⟩, fun hn u hd => ?_, fun u d hd => ?_, fun u hv => ?_⟩
  · rw [hc hn u hd]
    refine h.fresh (hl.2.1 hn) u ?_
    cases hs : s.windows[u]!.drawn with
    | none => rfl
    | some d => have := mono u (by rw [hs]; rfl); rw [hd] at this; cases this
  · cases hs : s.windows[u]!.drawn with
    | none =>
      obtain ⟨h1, h2, h3⟩ := hdraw u d hs hd
      exact ⟨h1, fun v hv => mono v (h2 v hv), h3⟩
    | some d' =>
      obtain ⟨e1, e2, -, -, e5, -⟩ := hl.2.2 u (by rw [hs]; rfl)
      cases hs.symm.trans (e1.symm.trans hd)
      obtain ⟨h1, h2, h3⟩ := h.sampled u _ hs
      exact ⟨e2 h1, fun v hv => mono v (h2 v hv), by simpa only [lengths, e5] using h3⟩
  · obtain ⟨ds, os, hd, h0, hp, ho⟩ := (hacc u hv).elim (h.accepted u) id
    exact ⟨ds, os, (hl.2.2 u (by rw [hd]; rfl)).1.trans hd, h0, hp, (h.record_eq hl hd).symm ▸ ho⟩

theorem same_refl (w : Win) : Same w w := fun _ => ⟨rfl, id, rfl, rfl, rfl, rfl⟩

/-- `Good.next` where the step changes window `u` alone, and no coin but `u`'s sample's. -/
theorem Good.at (h : Good e P held.reg s) (hi : Inv s') (hp : Frame s s') (u : Nat) (hg : s'.digest = s.digest)
    (hf : s'.failed = none → s.failed = none) (hw : ∀ v : Nat, v ≠ u → s'.windows[v]! = s.windows[v]!)
    (hs : Same s.windows[u]! s'.windows[u]!)
    (hc : ∀ v : Nat, s'.windows[v]!.drawn = none → s'.coins[P.windows + v]! = s.coins[P.windows + v]!)
    (hdraw : ∀ d, s.windows[u]!.drawn = none → s'.windows[u]!.drawn = some d →
      s'.windows[u]!.final = true ∧ (∀ v < u, s.windows[v]!.drawn.isSome) ∧
        ∃ coin, Released e u coin ∧ receiptSample P.samples coin (lengths s' u) = some d)
    (hacc : s'.windows[u]!.verdict = some .accept → s.windows[u]!.verdict = some .accept ∨
      ∃ ds os, s.windows[u]!.drawn = some ds ∧ ds.size ≠ 0 ∧ Presented e u os ∧ AllOpen held.reg (s.record u) ds os) :
    Good e P held.reg s' := by
  refine h.next hi hp ⟨hg, hf, fun v => ?_⟩ (fun _ => hc) (fun v d hn hd => ?_) fun v hv => ?_ <;>
    by_cases e : v = u <;> first | subst e | rw [hw v e] at *
  · exact hs
  · exact same_refl _
  · exact hdraw d hn hd
  · rw [hn] at hd; cases hd
  · exact hacc hv
  · exact .inl hv

/-- A P2 session takes no append, so its store is the registration's units. -/
theorem Good.extent (h : Good e P held.reg s) : s.extent = held.reg.units := by
  have hi : InvOn _ _ _ _ _ _ _ _ _ _ := h.inv
  have h0 : s.appends = #[] := by
    have := hi.sampledN
    rw [h.still.2] at this
    exact Array.size_eq_zero_iff.1 (Nat.le_zero.1 this.2)
  rw [hi.extentSum, h0, h.still.1]; simp [P2Session.standIn]

/-! ## The requests that sample and accept nothing -/

/-- Windows none of which is newly sampled or accepted, each sampled one as it was. -/
def Calm (ws ws' : Array Win) : Prop := ∀ u : Nat, Same ws[u]! ws'[u]! ∧ ws'[u]!.drawn = ws[u]!.drawn ∧
  (ws'[u]!.verdict = some .accept → ws[u]!.verdict = some .accept)

/-- A later session with `Calm` windows and the coins `c`. -/
def Quiet (s : State) (c : Array ByteArray) (s' : State) : Prop :=
  Calm s.windows s'.windows ∧ s'.digest = s.digest ∧ (s'.failed = none → s.failed = none) ∧ s'.coins = c

theorem Good.quiet {c : Array ByteArray} (h : Good e P held.reg s) (hi : Inv s') (hp : Frame s s')
    (hq : Quiet s c s') (hc : ∀ u : Nat, c[P.windows + u]! = s.coins[P.windows + u]!) : Good e P held.reg s' :=
  h.next hi hp ⟨hq.2.1, hq.2.2.1, fun u => (hq.1 u).1⟩ (fun _ u _ => by rw [hq.2.2.2]; exact hc u)
    (fun u d hs hd => by rw [(hq.1 u).2.1, hs] at hd; cases hd) fun u hv => Or.inl ((hq.1 u).2.2 hv)

theorem calm_refl (ws : Array Win) : Calm ws ws := fun _ => ⟨same_refl _, rfl, id⟩

theorem calm_trans {a b c : Array Win} (h : Calm a b) (k : Calm b c) : Calm a c := fun u => by
  obtain ⟨r, d, v⟩ := h u
  obtain ⟨r', d', v'⟩ := k u
  refine ⟨fun hu => ?_, d'.trans d, v ∘ v'⟩
  obtain ⟨-, f, a1, a2, a3, a4⟩ := r hu
  obtain ⟨-, f', b1, b2, b3, b4⟩ := r' (d ▸ hu)
  exact ⟨d'.trans d, f' ∘ f, b1.trans a1, b2.trans a2, b3.trans a3, b4.trans a4⟩

theorem get!_modify (ws : Array Win) (u t : Nat) (f : Win → Win) :
    (ws.modify u f)[t]! = if u = t ∧ t < ws.size then f ws[t]! else ws[t]! := by
  by_cases ht : t < ws.size
  · rw [getElem!_pos (ws.modify u f) t (by simpa using ht), getElem!_pos ws t ht, Array.getElem_modify]
    by_cases hu : u = t <;> simp [hu, ht]
  · rw [getElem!_neg (ws.modify u f) t (by simpa using ht), getElem!_neg ws t ht]
    simp [ht]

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
  rcases Nat.lt_trichotomy t ws.size with ht | rfl | ht
  · rw [getElem!_pos (ws.push w) t (by simp; omega), getElem!_pos ws t ht, Array.getElem_push_lt ht]
    exact ⟨same_refl _, rfl, id⟩
  · rw [getElem!_neg ws ws.size (by omega), getElem!_pos (ws.push w) ws.size (by simp), Array.getElem_push_eq]
    exact ⟨(fun h => by cases h), hd, fun h => by rw [hv] at h; cases h⟩
  · rw [getElem!_neg ws t (by omega), getElem!_neg (ws.push w) t (by simp; omega)]
    exact ⟨same_refl _, rfl, id⟩

theorem calm_fail (s : State) (t : Nat) (f : Failure) (a : Option (Nat × Nat)) :
    Calm s.windows (s.fail t f a).2.windows := by
  unfold State.fail
  dsimp only
  split
  · exact calm_modify _ _ _ (fun _ => ⟨rfl, id, rfl, rfl, rfl, rfl⟩) (fun _ => rfl) fun _ h => by cases h
  · exact calm_refl _

theorem quiet_start {now : Nat} {r : Session.Result} (he : start s now = (r, s')) : Quiet s s.coins s' := by
  unfold start State.releaseCoin at he
  repeat' split at he
  all_goals cases he
  all_goals first
    | exact ⟨calm_refl _, rfl, id, rfl⟩
    | exact ⟨calm_push _ _ rfl rfl, rfl, id, rfl⟩

theorem quiet_boundary {now : Nat} {r : Session.Result} (he : boundary s now = (r, s')) : Quiet s s.coins s' := by
  have hb : ∀ u, Calm s.windows (s.windows.modify u ({· with boundaryNs := some now})) := fun u =>
    calm_modify _ _ _ (fun _ => ⟨rfl, id, rfl, rfl, rfl, rfl⟩) (fun _ => rfl) fun _ => id
  unfold boundary State.releaseCoin at he
  simp only [Id.run] at he
  repeat' split at he
  all_goals cases he
  all_goals first
    | exact ⟨calm_refl _, rfl, id, rfl⟩
    | exact ⟨hb _, rfl, id, rfl⟩
    | exact ⟨calm_trans (hb _) (calm_push _ _ rfl rfl), rfl, id, rfl⟩

/-- A root goes only into a window not yet sampled: one before `filling` is refused, `filling` is refused once final,
and the next one holds no root, so it isn't sampled (`minPasses ≥ 1`). -/
theorem quiet_receive {t i : Int} {root : ByteArray} {runs : Option (Array (Int × Int))}
    {change : Option (Array (Int × Int) × Array (Int × Int))} {st : Option Int} {now : Nat} {r : Session.Result}
    (h : Inv s) (hf : ∀ u : Nat, s.windows[u]!.drawn.isSome → s.windows[u]!.final = true)
    (hm : 1 ≤ s.params.minPasses) (he : receive s t i root runs change st now = (r, s')) : Quiet s s.coins s' := by
  unfold receive at he
  split at he
  · cases he; exact ⟨calm_refl _, rfl, id, rfl⟩
  split at he
  · cases he; exact ⟨calm_refl _, rfl, id, rfl⟩
  split at he
  · cases he; exact ⟨calm_fail _ _ _ _, rfl, (by intro h; cases h), rfl⟩
  change (have s := s; _) = _ at he
  extract_lets s₀ jp s₁ at he
  have key : ∀ s₂ : State, Calm s.windows s₂.windows → s₂.digest = s.digest → s₂.failed = s.failed →
      s₂.coins = s.coins → ¬ s₂.windows[s₂.filling]!.drawn.isSome → jp () s₂ = (r, s') → Quiet s s.coins s' := by
    intro s₂ k₂ d₂ f₂ c₂ hu hj
    dsimp only [jp] at hj
    repeat' split at hj
    all_goals cases hj
    all_goals refine ⟨calm_trans k₂ ?_, d₂, (by first | exact fun h => f₂ ▸ h | exact fun h => (by cases h)), c₂⟩
    all_goals first
      | (split
         · exact calm_modify _ _ _ (fun _ => ⟨rfl, id, rfl, rfl, rfl, rfl⟩) (fun _ => rfl) fun _ h => by cases h
         · exact calm_refl _)
      | (refine calm_modify _ _ _ (fun h => absurd h hu) ?_ ?_ <;> intro _ <;> first | rfl | exact id)
  split at he
  · rename_i hc
    refine key s₁ (calm_final _ _) rfl rfl rfl ?_ he
    simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hc
    obtain ⟨⟨h1, -⟩, h3⟩ := hc
    change t < (s.windows.size : Int) at h3
    change t = (s.filling : Int) + 1 at h1
    have ht : t.toNat < s.windows.size := by omega
    have h' : InvOn _ _ _ _ _ _ _ _ _ _ := h
    show ¬ (s.windows.modify s.filling _)[t.toNat]!.drawn.isSome
    rw [((calm_final s.windows s.filling) t.toNat).2.1, getElem!_pos s.windows t.toNat ht]
    intro hd
    have := h'.few t.toNat ht hd
    have := h'.beyond t.toNat ht (by omega)
    omega
  · split at he
    · cases he; exact ⟨calm_fail _ _ _ _, rfl, (by intro h; cases h), rfl⟩
    · refine key s₀ (calm_refl _) rfl rfl rfl (fun hd => ?_) he
      apply ‹¬_›
      simp only [Bool.or_eq_true]
      exact Or.inl (Or.inr (hf _ hd))

theorem Good.failed (h : Good e P held.reg s) (t : Nat) (f : Failure) (a : Option (Nat × Nat)) :
    Good e P held.reg (s.fail t f a).2 :=
  h.quiet (inv_fail h.inv t f a) ⟨rfl, rfl, rfl⟩ ⟨calm_fail s t f a, rfl, (fun h => by cases h), rfl⟩ fun _ => rfl

theorem Good.fail (h : Good e P held.reg s) : Good e P held.reg (P2Session.fail s).2 := by
  unfold P2Session.fail
  split
  · exact h.failed _ _ _
  · exact h

theorem Good.receive (h : Good e P held.reg s) (hm : 1 ≤ P.minPasses) (t i : Int) (line : ByteArray) (now : Nat) :
    Good e P held.reg (P2Session.receive held s t i line now).2 := by
  unfold P2Session.receive
  split
  · exact h.fail
  · dsimp only
    generalize he : Session.receive s t i _ _ _ _ now = q
    obtain ⟨r, s'⟩ := q
    obtain ⟨hi, hp⟩ := inv_receive h.inv he
    refine h.quiet hi hp (quiet_receive h.inv (fun u hu => ?_) (by rw [h.params]; exact hm) he) fun _ => rfl
    obtain ⟨d, hd⟩ := Option.isSome_iff_exists.1 hu
    exact (h.sampled u d hd).1

/-- A window's accepted verdict is its presented openings all opening. -/
theorem Good.verify (h : Good e P held.reg s) (size : Nat) (t : Int) (line : ByteArray)
    (hlog : Logged e (.openings t line)) : Good e P held.reg (P2Session.verify size held s t line).2 := by
  unfold P2Session.verify
  split
  · exact h.fail
  rename_i j hj
  dsimp only
  generalize hs : Session.verifyBy s t _ = q
  obtain ⟨r, s'⟩ := q
  unfold verifyBy at hs
  simp only [Id.run] at hs
  split at hs
  · cases hs; exact h
  rename_i hlive
  split at hs
  · cases hs; exact h
  rename_i ht
  simp only [ge_iff_le, Bool.or_eq_true, decide_eq_true_eq, not_or, Int.not_lt, Int.not_le] at ht
  obtain ⟨u, rfl⟩ := Int.eq_ofNat_of_zero_le ht.1
  simp only [Int.toNat_natCast] at hs
  split at hs
  rotate_left
  · cases hs; exact h
  rename_i ds hd
  split at hs
  · cases hs; exact h
  rename_i hver
  split at hs
  · cases hs; exact h.failed _ _ _
  rename_i hne
  have hlf : s.failed = none := Option.map_eq_none_iff.1 (Option.eq_none_iff_forall_ne_some.2 hlive)
  have haw : s.awaiting (u : Int) = some (s.record u, ds) := by
    have h2 : ¬ ((u : Int) < 0) := by omega
    have h3 : ¬ s.windows.size ≤ u := by omega
    simp [State.awaiting, hlf, h2, h3, hd, hver]
  simp only [haw] at hs
  split at hs
  rotate_left
  · cases hs; exact h.failed _ _ _
  rename_i hacc
  cases hs
  have hu : u < s.windows.size := by omega
  have hin : ∀ hu : u < s.windows.size, s.windows[u].drawn.isSome := sampled_of_get! _ _ _ hd
  have hwu : (s.windows.modify u ({· with verdict := some .accept}))[u]! =
      { s.windows[u]! with verdict := some .accept } := by rw [get!_modify, ite_eq_left ⟨rfl, hu⟩]
  refine h.at (inv_accept h.inv u hin) ⟨rfl, rfl, rfl⟩ u rfl id (fun v hv => ?_) ?_ (fun _ _ => rfl) (fun d hn => ?_) fun _ => ?_
  · exact (get!_modify _ _ _ _).trans (ite_eq_right fun h => hv h.1.symm)
  · show Same _ (s.windows.modify u _)[u]!
    rw [hwu]; exact same_refl _
  · rw [hd] at hn; cases hn
  · exact .inr ⟨ds, _, hd, by simpa using hne, ⟨line, j, hlog, hj, rfl⟩, allOpen_of_chunked hacc⟩

/-- `s` with window `u` final. -/
def finalAt (s : State) (u : Nat) : State := { s with windows := s.windows.modify u ({· with final := true}) }

/-- `s` with window `u` sampled as `ds`. -/
def sampleAt (s : State) (u : Nat) (ds : Array (Nat × Nat)) (now : Nat) : State :=
  { s with windows := s.windows.modify u ({· with drawn := some ds, openedNs := some now}) }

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
  · cases he
    rename_i hl
    have hl' : s.failed.map _ = some r := hl
    obtain hf | ⟨f, hf⟩ : s.failed = none ∨ ∃ f, s.failed = some f := by cases s.failed <;> simp
    · rw [hf] at hl'; cases hl'
    · rw [hf] at hl'; cases hl'; exact Or.inl ⟨_, rfl, rfl⟩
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
  have hlf : s.failed = none := Option.map_eq_none_iff.1 (Option.eq_none_iff_forall_ne_some.2 hlive)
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
    | exact Or.inr (Or.inr ⟨_, rfl, hlf, by omega, hd, hb, by assumption, rfl⟩)

/-- A close samples its window from the coins it came with, once the windows before it are sampled. -/
theorem Good.close {c : Array ByteArray} (h : Good e P held.reg s) {t : Int} {now : Nat} {r : Session.Result}
    (he : Session.close { s with coins := c } t now = .ok (r, s'))
    (hc : ∀ u : Nat, u ≠ t.toNat → c[P.windows + u]! = s.coins[P.windows + u]!)
    (hr : s.failed = none → s.windows[t.toNat]!.drawn = none → ∀ d, r = .sampled d → s'.coins = c →
      Released e t.toNat c[P.windows + t.toNat]!) :
    Good e P held.reg (Verifier.kept s r s') := by
  have hi : Inv { s with coins := c } := h.inv
  have hi' := (inv_close hi he).1
  rcases close_cases he with ⟨w, rfl, rfl⟩ | ⟨f, rfl, rfl⟩ | ⟨ds, rfl, hn, hu, hd, hb, hs, rfl⟩
  · exact h
  · have hq := calm_trans (calm_final s.windows t.toNat) (calm_fail (finalAt { s with coins := c } t.toNat) t.toNat f none)
    exact h.next hi' ⟨rfl, rfl, rfl⟩ ⟨rfl, (fun h => by cases h), fun u => (hq u).1⟩ (fun h => by cases h)
      (fun u d hs hd => by cases ((hq u).2.1.trans hs).symm.trans hd) fun u hv => Or.inl ((hq u).2.2 hv)
  generalize t.toNat = u at hc hr hu hd hb hs hi' ⊢
  have hu : u < s.windows.size := hu
  have hd : s.windows[u]!.drawn = none := hd
  have hb : ∀ v < u, s.windows[v]!.drawn.isSome := hb
  let s₂ := sampleAt (finalAt { s with coins := c } u) u ds now
  have hw : ∀ v : Nat, v ≠ u → s₂.windows[v]! = s.windows[v]! := by
    intro v hv
    simp only [s₂, sampleAt, finalAt]
    rw [get!_modify, ite_eq_right (fun h => hv h.1.symm), get!_modify, ite_eq_right (fun h => hv h.1.symm)]
  have hwu : s₂.windows[u]! = { s.windows[u]! with final := true, drawn := some ds, openedNs := some now } := by
    simp only [s₂, sampleAt, finalAt]
    rw [get!_modify, ite_eq_left ⟨rfl, by simpa using hu⟩, get!_modify, ite_eq_left ⟨rfl, hu⟩]
  show Good e P held.reg s₂
  refine h.at hi' ⟨rfl, rfl, rfl⟩ u rfl id hw (fun hu => by rw [hd] at hu; cases hu) (fun v hv => ?_) (fun d _ hv => ?_) fun hv => ?_
  · exact hc v (by rintro rfl; rw [hwu] at hv; cases hv)
  · have hl : lengths s₂ u = lengths s u := by simp only [lengths, hwu]
    rw [hwu] at hv ⊢
    cases hv
    exact ⟨rfl, hb, _, hr hn hd ds rfl rfl, by rw [hl, ← h.params]; exact hs⟩
  · rw [hwu] at hv; exact .inl hv

/-- An event with its coin: the coin set, the session's step, no coin read unset, a refused event's coins dropped. -/
theorem eventOn_ok {ev : Event} {coin : Option ByteArray} {r : Session.Result}
    (h : Verifier.eventOn 2 1 s ev coin = .ok (r, s')) :
    ∃ s₁ s₂, (match coin with | some c => Verifier.withCoin 1 s ev c | none => pure s) = .ok s₁ ∧
      Session.step s₁ ev = .ok (r, s₂) ∧ Verifier.unset 1 s₂ ev (some r) = none ∧ s' = Verifier.kept s r s₂ := by
  unfold Verifier.eventOn at h
  rw [show Flight.step 2 1 = Session.step from rfl] at h
  have key : ∀ w : Except String State, (do
      let s₁ ← w
      let (res, s₂) ← Session.step s₁ ev
      if let some why := Verifier.unset 1 s₂ ev (some res) then throw why
      pure (res, Verifier.kept s res s₂)) = Except.ok (r, s') →
      ∃ s₁ s₂, w = .ok s₁ ∧ Session.step s₁ ev = .ok (r, s₂) ∧ Verifier.unset 1 s₂ ev (some r) = none ∧
        s' = Verifier.kept s r s₂ := by
    intro w hw
    cases w with
    | error w => cases hw
    | ok s₁ =>
      simp only [bind, Except.bind] at hw
      cases h₂ : Session.step s₁ ev with
      | error w => rw [h₂] at hw; cases hw
      | ok q =>
        obtain ⟨r', s₂⟩ := q
        rw [h₂] at hw
        dsimp only at hw
        cases h₃ : Verifier.unset 1 s₂ ev (some r') with
        | some w => rw [h₃] at hw; cases hw
        | none => rw [h₃] at hw; cases hw; exact ⟨s₁, s₂, rfl, h₂, h₃, rfl⟩
  cases coin <;> exact key _ h

theorem get!_set! (c : Array ByteArray) (i j : Nat) (x : ByteArray) (h : j ≠ i) : (c.set! i x)[j]! = c[j]! := by
  simp [Array.set!, getElem!_def, Array.getElem?_setIfInBounds_ne (fun h' => h h'.symm)]

/-- Setting an event's coin changes only that coin: the next window's challenge, or the closed window's sample's. -/
theorem withCoin_ok {s₁ : State} {ev : Event} {c : ByteArray} (h : Verifier.withCoin 1 s ev c = .ok s₁) :
    match ev with
    | .start _ | .boundary _ => ∃ i < s.params.windows, s₁ = { s with coins := s.coins.set! i c }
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
    exact ⟨_, by assumption, rfl⟩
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

/-- **Every request of the log keeps `Good`.** -/
theorem Good.step (h : Good e P held.reg s) (hm : 1 ≤ P.minPasses) (hs : Session.sampleBytes P.samples 1 ≠ 0)
    {op : P2Protocol.Op} (hlog : Logged e op) (he : P2Protocol.step held s op = .ok s') : Good e P held.reg s' := by
  cases op with
  | fail => cases he; exact h.fail
  | root t i now line => cases he; exact h.receive hm t i line now
  | openings t line => cases he; exact h.verify _ t line hlog
  | event ev coin =>
    unfold P2Protocol.step at he
    have key : ∀ co, (do let (_, s) ← Verifier.eventOn 2 1 s ev co; pure s : Except String State) = .ok s' →
        ∃ r s₁ s₂, (match co with | some c => Verifier.withCoin 1 s ev c | none => pure s) = .ok s₁ ∧
          Session.step s₁ ev = .ok (r, s₂) ∧ Verifier.unset 1 s₂ ev (some r) = none ∧ s' = Verifier.kept s r s₂ := by
      intro co hk
      cases h₁ : Verifier.eventOn 2 1 s ev co with
      | error w => rw [h₁] at hk; cases hk
      | ok q => rw [h₁] at hk; cases hk; exact ⟨q.1, eventOn_ok h₁⟩
    -- a start or a boundary: its coin is the next window's challenge, no sample's
    have opened : ∀ {co r s₁ s₂}, (match co with | some c => Verifier.withCoin 1 s ev c | none => pure s) = .ok s₁ →
        (∀ c, Verifier.withCoin 1 s ev c = .ok s₁ →
          ∃ i < s.params.windows, s₁ = { s with coins := s.coins.set! i c }) →
        (Inv s₁ → Inv s₂ ∧ Frame s₁ s₂ ∧ Quiet s₁ s₁.coins s₂) →
        Good e P held.reg (Verifier.kept s r s₂) := by
      intro co r s₁ s₂ h₁ hset hq
      have : ∃ c, s₁ = { s with coins := c } ∧ ∀ u : Nat, c[P.windows + u]! = s.coins[P.windows + u]! := by
        cases co with
        | none => cases h₁; exact ⟨s.coins, rfl, fun _ => rfl⟩
        | some c =>
          obtain ⟨i, hi, rfl⟩ := hset c h₁
          exact ⟨_, rfl, fun u => get!_set! _ _ _ _ (by rw [← h.params]; omega)⟩
      obtain ⟨c, rfl, hc⟩ := this
      obtain ⟨hi, hp, q, d, f, co⟩ := hq h.inv
      unfold Verifier.kept
      split
      · exact h.quiet (c := s.coins) hi hp ⟨q, d, f, rfl⟩ fun _ => rfl
      · exact h.quiet hi hp ⟨q, d, f, co⟩ hc
    cases ev with
    | start now =>
      obtain ⟨r, s₁, s₂, h₁, h₂, -, rfl⟩ := key _ he
      injection h₂ with h₂
      exact opened h₁ (fun c hc => withCoin_ok hc) fun hi => ⟨(inv_start hi h₂).1, (inv_start hi h₂).2, quiet_start h₂⟩
    | boundary now =>
      obtain ⟨r, s₁, s₂, h₁, h₂, -, rfl⟩ := key _ he
      injection h₂ with h₂
      exact opened h₁ (fun c hc => withCoin_ok hc) fun hi =>
        ⟨(inv_boundary hi h₂).1, (inv_boundary hi h₂).2, quiet_boundary h₂⟩
    | close t now =>
      obtain ⟨r, s₁, s₂, h₁, h₂, h₃, rfl⟩ := key _ he
      cases coin with
      | none =>
        cases h₁
        refine Good.close (c := s.coins) h h₂ (fun _ _ => rfl) fun hn hd d hrd hco => ?_
        subst hrd
        have hf := h.fresh hn _ hd
        have hp : s₂.params = P := (inv_close h.inv h₂).2.1.trans h.params
        simp only [Verifier.unset, Nat.div_one, hco, hp] at h₃
        have hx : (s.coins[P.windows + t.toNat]?.map (·.size != Session.sampleBytes P.samples 1)).getD true =
            true := by
          rw [getElem!_def] at hf
          cases hg : s.coins[P.windows + t.toNat]? with
          | none => rfl
          | some x => rw [hg] at hf; subst hf; simpa using fun h0 => hs h0.symm
        rw [ite_eq_left hx] at h₃
        cases h₃
      | some c =>
        obtain ⟨ht, hsz, rfl⟩ := withCoin_ok h₁
        refine h.close h₂ (fun u hu => get!_set! _ _ _ _ (by rw [← h.params]; omega)) fun _ _ _ _ _ => ⟨now, ?_⟩
        have hx : (s.coins.set! (s.params.windows + t.toNat) c)[s.params.windows + t.toNat]! = c := by
          rw [getElem!_pos _ _ (by simpa using hsz)]; simp [Array.set!]
        rw [← h.params, Int.toNat_of_nonneg ht]
        exact (congrArg (fun x => Logged e (.event (.close t now) (some x))) hx).mpr hlog
    | _ => cases he

/-- A log replays to `s` exactly when its requests, folded from the session's first state, end at `s`. -/
theorem replay_fold {p : P2Protocol.Params} {c : P2Protocol.Commitment} : P2Protocol.replay p c e = .ok s ↔
    ∃ x, P2Session.requestOf c.held P2Session.SESSION p.request = .ok x ∧
      (e.log.toList.map (·.op)).foldlM (P2Protocol.step c.held)
        (P2Session.init c.held x (Array.replicate (2 * x.windows) ByteArray.empty) p.notBeforeNs) = .ok s := by
  unfold P2Protocol.replay
  cases hr : P2Session.requestOf c.held P2Session.SESSION p.request with
  | error w => exact ⟨fun h => (nomatch h), fun ⟨_, h, _⟩ => (nomatch h)⟩
  | ok x =>
    simp only [bind, Except.bind, pure, Except.pure, Std.Legacy.Range.forIn_eq_forIn_range', Except.ok.injEq, exists_eq_left']
    have key : ∀ (f : ℕ → State → Except String (ForInStep State)),
        (∀ k x s', P2Protocol.step c.held x e.log[k]!.op = .ok s' → f k x = .ok (.yield s')) →
        (∀ k x w, P2Protocol.step c.held x e.log[k]!.op = .error w → ∃ w', f k x = .error w') →
        ∀ (m i : ℕ) (s0 : State), i + m = e.log.size → (forIn (List.range' i m) s0 f = .ok s ↔
          ((e.log.toList.map (·.op)).drop i).foldlM (P2Protocol.step c.held) s0 = .ok s) := by
      intro f hok herr m
      induction m with
      | zero =>
        intro i s0 hi
        rw [List.drop_eq_nil_of_le (by simp; omega)]
        rfl
      | succ m ih =>
        intro i s0 hi
        have e1 : (e.log.toList.map (·.op))[i]'(by simp; omega) = e.log[i]!.op := by
          rw [getElem!_pos _ i (by omega)]; simp
        rw [List.range'_succ, List.forIn_cons, List.drop_eq_getElem_cons (by simp; omega), List.foldlM_cons, e1]
        cases hs : P2Protocol.step c.held s0 e.log[i]!.op with
        | error w =>
          obtain ⟨w', hw⟩ := herr i s0 w hs
          rw [hw]
          exact ⟨fun h => (nomatch h), fun h => (nomatch h)⟩
        | ok s1 =>
          rw [hok i s0 s1 hs]
          exact ih (i + 1) s1 (by omega)
    simp only [Std.Legacy.Range.size, Nat.sub_zero, Nat.add_sub_cancel, Nat.div_one]
    generalize hF : (forIn (List.range' 0 e.log.size) _ _ : Except String State) = F
    refine Iff.trans (b := F = .ok s) (by cases F <;> simp) ?_
    rw [← hF]
    exact key _ (fun k x s' hs => by rw [hs]) (fun k x w hs => ⟨_, by rw [hs]; rfl⟩) e.log.size 0 _ (by omega)

/-- A fold in `Except` keeps what each step keeps, and each element shows what its step shows of it. -/
theorem foldlM_keeps {α σ : Type} (I : σ → Prop) (Q : α → Prop) (f : σ → α → Except String σ) :
    ∀ (l : List α), (∀ a ∈ l, ∀ s s', I s → f s a = .ok s' → I s' ∧ Q a) →
      ∀ s s', I s → l.foldlM f s = .ok s' → I s' ∧ ∀ a ∈ l, Q a
  | [], _, s, s', h, he => by cases he; exact ⟨h, by simp⟩
  | a :: l, hf, s, s', h, he => by
    rw [List.foldlM_cons] at he
    cases h₁ : f s a with
    | error w => rw [h₁] at he; cases he
    | ok s₁ =>
      rw [h₁] at he
      obtain ⟨hs₁, ha⟩ := hf a (by simp) s s₁ h h₁
      obtain ⟨hi, hq⟩ := foldlM_keeps I Q f l (fun b hb => hf b (by simp [hb])) s₁ s' hs₁ he
      exact ⟨hi, fun b hb => (List.mem_cons.1 hb).elim (fun e => e ▸ ha) (hq b)⟩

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

/-- A session before its first event is `Good`. -/
theorem Good.init (held : P2Session.Held) (P : Session.Params) (n now : Nat) :
    Good e P held.reg (P2Session.init held P (Array.replicate n ByteArray.empty) now) := by
  have hd : ∀ u : Nat, (#[] : Array Win)[u]! = default := fun u => getElem!_neg _ _ (by simp)
  have hinv : ∀ (s : State) (d : ByteArray), Inv s → Inv { s with digest := d } := fun _ _ h => h
  refine ⟨hinv _ _ (inv_init P _ _ #[] now), rfl, ⟨rfl, rfl⟩, fun _ u _ => ?_, fun u d h => ?_, fun u h => ?_⟩
  · show (Array.replicate n ByteArray.empty)[P.windows + u]! = ByteArray.empty
    rw [getElem!_def, Array.getElem?_replicate]
    split
    · split at * <;> simp_all
    · rfl
  · have h : (#[] : Array Win)[u]!.drawn = some d := h
    rw [hd] at h; cases h
  · have h : (#[] : Array Win)[u]!.verdict = some .accept := h
    rw [hd] at h; cases h

/-- What each request of a log keeps, the replay keeps from the session's first state on the auditor's own parameters,
`Good` with it; and each request shows what its step shows of it. -/
theorem replay_keeps {p : P2Protocol.Params} {c : P2Protocol.Commitment} (I : State → Prop) (Q : P2Protocol.Op → Prop)
    (start : I (P2Session.init c.held P2Session.SESSION.params (Array.replicate 12 ByteArray.empty) p.notBeforeNs))
    (keeps : ∀ s s' op, Good e P2Session.SESSION.params c.held.reg s → I s → P2Protocol.step c.held s op = .ok s' → I s' ∧ Q op)
    (h : P2Protocol.replay p c e = .ok s) :
    (Good e P2Session.SESSION.params c.held.reg s ∧ I s) ∧ ∀ op ∈ e.log.toList.map (·.op), Q op := by
  obtain ⟨x, hr, hf⟩ := replay_fold.1 h
  obtain rfl := requestOf_ok hr
  refine foldlM_keeps (fun s => Good e P2Session.SESSION.params c.held.reg s ∧ I s) Q _ _ (fun op mem s s' hs he => ?_) _ _
    ⟨Good.init _ _ _ _, start⟩ hf
  obtain ⟨l, hl, rfl⟩ := List.mem_map.1 mem
  have h64 : Session.sampleBytes P2Session.SESSION.params.samples 1 ≠ 0 := by
    unfold Session.sampleBytes Session.sampleCoins
    omega
  obtain ⟨hi, hq⟩ := keeps s s' _ hs.1 hs.2 he
  exact ⟨⟨hs.1.step (by decide) h64 ⟨l, by simpa using hl, rfl⟩ he, hi⟩, hq⟩

/-- **The replay keeps `Good`** from the session's first state, on the auditor's own parameters. -/
theorem replay_good {p : P2Protocol.Params} {c : P2Protocol.Commitment}
    (h : P2Protocol.replay p c e = .ok s) : Good e P2Session.SESSION.params c.held.reg s :=
  (replay_keeps (fun _ => True) (fun _ => True) trivial (fun _ _ _ _ _ _ => ⟨trivial, trivial⟩) h).1.1

end Verity.Constructions.Poub
