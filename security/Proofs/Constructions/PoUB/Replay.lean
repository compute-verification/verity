module

public import Proofs.Constructions.PoUB.Requests

/-!
# PoUB (P2): what the replay of a log keeps

`Good` is the invariant of the replay (`Good.step`, `replay_good`): a window is sampled once, from the coins its close came
with and after every window before it, and an accepted verdict means its presented openings all open. `Later` is the fact
under it: a request changes nothing that the record of a window already sampled reads.
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.PoUB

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
  exact record_congr hl.1 a1 a2 a3 a4 fun h0 => (hl.2.2 (u - 1) ((h.sampled u d hd).2.1 (u - 1) (by omega))).2.2.2.1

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

/-- `Good.next` where nothing is newly sampled or accepted and no sample's coin changes. -/
theorem Good.quiet (h : Good e P held.reg s) (hi : Inv s') (hp : Frame s s') (hq : Quiet s s')
    (hc : ∀ u : Nat, s'.coins[P.windows + u]! = s.coins[P.windows + u]!) : Good e P held.reg s' :=
  h.next hi hp ⟨hq.2.1, hq.2.2, fun u => (hq.1 u).1⟩ (fun _ u _ => hc u)
    (fun u d hs hd => by rw [(hq.1 u).2.1, hs] at hd; cases hd) fun u hv => Or.inl ((hq.1 u).2.2 hv)

/-! ## Each request -/

theorem Good.failed (h : Good e P held.reg s) (t : Nat) (f : Failure) (a : Option (Nat × Nat)) :
    Good e P held.reg (s.fail t f a).2 :=
  h.quiet (inv_fail h.inv t f a) ⟨rfl, rfl, rfl⟩ (quiet_fail s t f a) fun _ => rfl

theorem Good.fail (h : Good e P held.reg s) : Good e P held.reg (P2Session.fail s).2 := by
  obtain e | ⟨t, f, a, e⟩ := p2fail_cases s <;> rw [e]
  exacts [h, h.failed t f a]

/-- A root goes only into a window not yet sampled: the window filling is refused once final, and the next one holds no
root, so it isn't sampled (`minPasses ≥ 1`). -/
theorem Good.receive (h : Good e P held.reg s) (hm : 1 ≤ P.minPasses) (t i : Int) (line : ByteArray) (now : Nat) :
    Good e P held.reg (P2Session.receive held s t i line now).2 := by
  unfold P2Session.receive
  split
  · exact h.fail
  dsimp only
  generalize he : Session.receive s t i _ _ _ _ now = q
  obtain ⟨r, s'⟩ := q
  obtain ⟨hi, hp⟩ := inv_receive h.inv he
  obtain ⟨s₂, -, q, c, rfl | ⟨u, pl, f, _, _, _, -, hu, -, hf, rfl⟩⟩ := receive_cases he
  · exact h.quiet hi hp q fun v => by rw [c]
  have hd : ¬ s₂.windows[u]!.drawn.isSome := by
    rw [(q.1 u).2.1]
    intro hd
    rcases hu with ⟨-, hn⟩ | ⟨rfl, hu⟩
    · obtain ⟨d, hd⟩ := Option.isSome_iff_exists.1 hd
      exact absurd (h.sampled u d hd).1 (by simp [hn])
    · have h' : InvOn _ _ _ _ _ _ _ _ _ _ := h.inv
      rw [getElem!_pos s.windows _ hu] at hd
      have h1 := h'.few _ hu hd
      have h2 := h'.beyond _ hu (by omega)
      have h3 := h.params ▸ hm
      omega
  refine h.quiet hi hp ⟨calm_trans q.1 ?_, q.2⟩ fun v => congrArg (·[_]!) c
  refine calm_modify _ _ _ (fun h => absurd h hd) (fun w => (hf w).2.2.2.2.2.1) fun w => ?_
  rw [(hf w).2.2.2.2.2.2]; exact id

/-- A window's accepted verdict is its presented openings all opening. -/
theorem Good.verify (h : Good e P held.reg s) (size : Nat) (t : Int) (line : ByteArray)
    (hlog : Logged e (.openings t line)) : Good e P held.reg (P2Session.verify size held s t line).2 := by
  unfold P2Session.verify
  split
  · exact h.fail
  rename_i j hj
  dsimp only
  generalize he : verifyBy s t _ = q
  obtain ⟨r, s'⟩ := q
  rcases verifyBy_cases he with ⟨rfl, -⟩ | ⟨u, f, a, rfl⟩ | ⟨u, ds, rfl, hlf, hu, hd, hver, hne, hacc, rfl⟩
  · exact h
  · exact h.failed u f a
  have haw : s.awaiting (u : Int) = some (s.record u, ds) := by
    have h2 : ¬ ((u : Int) < 0) := by omega
    have h3 : ¬ s.windows.size ≤ u := by omega
    simp [State.awaiting, hlf, h2, h3, hd, hver]
  simp only [haw] at hacc
  have hin : ∀ hu : u < s.windows.size, s.windows[u].drawn.isSome := sampled_of_get! _ _ _ hd
  have hwu : (s.windows.modify u ({· with verdict := some .accept}))[u]! =
      { s.windows[u]! with verdict := some .accept } := by rw [get!_modify, ite_eq_left ⟨rfl, hu⟩]
  refine h.at (inv_accept h.inv u hin) ⟨rfl, rfl, rfl⟩ u rfl id (fun v hv => ?_) ?_ (fun _ _ => rfl) (fun d hn => ?_) fun _ => ?_
  · exact (get!_modify _ _ _ _).trans (ite_eq_right fun h => hv h.1.symm)
  · show Same _ (s.windows.modify u _)[u]!
    rw [hwu]; exact same_refl _
  · rw [hd] at hn; cases hn
  · exact .inr ⟨ds, _, hd, hne, ⟨line, j, hlog, hj, rfl⟩, allOpen_of_chunked hacc⟩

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

/-- **Every request of the log keeps `Good`.** -/
theorem Good.step (h : Good e P held.reg s) (hm : 1 ≤ P.minPasses) (hs : Session.sampleBytes P.samples 1 ≠ 0)
    {op : P2Protocol.Op} (hlog : Logged e op) (he : P2Protocol.step held s op = .ok s') : Good e P held.reg s' := by
  cases op with
  | fail => cases he; exact h.fail
  | root t i now line => cases he; exact h.receive hm t i line now
  | openings t line => cases he; exact h.verify _ t line hlog
  | event ev coin =>
    -- a start or a boundary: its coin is the next window's challenge, no sample's
    have opened : ∀ {co : Option ByteArray} {r s₁ s₂},
        (match co with | some c => Verifier.withCoin 1 s ev c | none => pure s) = .ok s₁ →
        (∀ c, Verifier.withCoin 1 s ev c = .ok s₁ →
          ∃ i < s.params.windows, s₁ = { s with coins := s.coins.set! i c }) →
        (Inv s₁ → (Inv s₂ ∧ Frame s₁ s₂) ∧ Quiet s₁ s₂ ∧ s₂.coins = s₁.coins) →
        Good e P held.reg (Verifier.kept s r s₂) := by
      intro co r s₁ s₂ h₁ hset hq
      have : ∃ c, s₁ = { s with coins := c } ∧ ∀ u : Nat, c[P.windows + u]! = s.coins[P.windows + u]! := by
        cases co with
        | none => cases h₁; exact ⟨s.coins, rfl, fun _ => rfl⟩
        | some c =>
          obtain ⟨i, hi, rfl⟩ := hset c h₁
          exact ⟨_, rfl, fun u => get!_set! _ _ _ _ (by rw [← h.params]; omega)⟩
      obtain ⟨c, rfl, hc⟩ := this
      obtain ⟨⟨hi, hp⟩, q, co⟩ := hq h.inv
      unfold Verifier.kept
      split
      · exact h.quiet hi hp q fun _ => rfl
      · exact h.quiet hi hp q fun u => (congrArg (·[_]!) co).trans (hc u)
    cases ev with
    | start now =>
      obtain ⟨r, s₁, s₂, h₁, h₂, -, rfl⟩ := step_event he
      injection h₂ with h₂
      exact opened h₁ (fun c hc => ⟨_, (withCoin_ok hc).1, (withCoin_ok hc).2.2⟩) fun hi => ⟨inv_start hi h₂, quiet_start h₂⟩
    | boundary now =>
      obtain ⟨r, s₁, s₂, h₁, h₂, -, rfl⟩ := step_event he
      injection h₂ with h₂
      exact opened h₁ (fun c hc => ⟨_, (withCoin_ok hc).1, (withCoin_ok hc).2.2⟩) fun hi => ⟨inv_boundary hi h₂, quiet_boundary h₂⟩
    | close t now =>
      obtain ⟨r, s₁, s₂, h₁, h₂, h₃, rfl⟩ := step_event he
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

/-- `Good.step` on a request of the log, at the auditor's own parameters. -/
theorem Good.logged (h : Good e P2Session.SESSION.params held.reg s) {op : P2Protocol.Op}
    (hop : op ∈ e.log.toList.map (·.op)) (he : P2Protocol.step held s op = .ok s') :
    Good e P2Session.SESSION.params held.reg s' := by
  obtain ⟨l, hl, rfl⟩ := List.mem_map.1 hop
  refine h.step (by decide) ?_ ⟨l, Array.mem_toList_iff.1 hl, rfl⟩ he
  unfold Session.sampleBytes Session.sampleCoins
  omega

/-- **The replay keeps `Good`** from the session's first state, on the auditor's own parameters. -/
theorem replay_good {p : P2Protocol.Params} {c : P2Protocol.Commitment} (h : P2Protocol.replay p c e = .ok s) :
    Good e P2Session.SESSION.params c.held.reg s :=
  (foldlM_keeps _ (fun _ => True) (fun _ m _ _ hs h => ⟨hs.logged m h, trivial⟩) (Good.init _ _ _ _) (replay_iff.1 h).2).1

end Verity.Constructions.PoUB
