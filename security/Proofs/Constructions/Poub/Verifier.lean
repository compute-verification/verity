import Proofs.Constructions.Poub.Relation
import Proofs.Properties.Poub.Remote.Run
import Proofs.Properties.Poub.Remote.Window

/-!
# PoUB (P2): the real verifier

`verify` is the deployed compiled check, unchanged (`P2Protocol.check`), which onsite Verity runs on PoUB's case.
`verify_iff` unfolds it; `relation_of_accept` says what an accept establishes (`Relation`), and `accept_of_relation` that
nothing less is accepted.

Between them is one invariant of the log's replay, `Good`, kept by every request (`Good.step`): a window is sampled once,
from the coins its close came with and after every window before it, and what its record reads never changes again
(`Quiet`), so the openings its accepted verdict checked are openings of the final session's window. `Frozen` proves the
like of the older session on top of Flock's proofs; this rests on its bookkeeping lemmas alone (`Run`).
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub

open _root_.Poub _root_.Poub.Session Properties.Poub

/-- **The verifier**: PoUB's compiled check. -/
abbrev verify : P2Protocol.Params → P2Protocol.Commitment → P2Protocol.Evidence →
    Core.Outcome P2Protocol.Public Lean.Json :=
  P2Protocol.check

/-- The check, unfolded: PoUS's root, the trusted close, whole coins, and a replay to an accepted session whose windows
drew all they should. -/
theorem verify_iff (p : P2Protocol.Params) (c : P2Protocol.Commitment) (e : P2Protocol.Evidence)
    (out : P2Protocol.Public) (prof : Lean.Json) :
    verify p c e = .accept out prof ↔
      c.held.reg.root = p.storeRoot ∧ P2Protocol.closeRefusal Lms.deployed p (P2Protocol.headOf p c) e = none ∧
        P2Protocol.coinRefusal e = none ∧
        ∃ s sm, P2Protocol.replay p c e = .ok s ∧ s.failed = none ∧ s.summary = some sm ∧
          P2Session.drawsRefusal sm s.params.samples = none ∧ (out, prof) = P2Protocol.certify c.held sm := by
  unfold verify P2Protocol.check P2Protocol.checkAt
  by_cases hr : c.held.reg.root = p.storeRoot
  · simp only [hr, true_and, bne_self_eq_false, Bool.false_eq_true, ite_false]
    cases h1 : P2Protocol.closeRefusal Lms.deployed p (P2Protocol.headOf p c) e with
    | some w => simp
    | none =>
      cases h2 : P2Protocol.coinRefusal e with
      | some w => simp
      | none =>
        cases h3 : P2Protocol.replay p c e with
        | error w => simp
        | ok s =>
          cases h4 : s.failed with
          | some f => simp [h4]
          | none =>
            cases h5 : s.summary with
            | none => simp [h4, h5]
            | some sm =>
              cases h6 : P2Session.drawsRefusal sm s.params.samples with
              | some w => simp [h4, h5, h6]
              | none => simp [h4, h5, h6, Prod.ext_iff, eq_comm]
  · have : (c.held.reg.root != p.storeRoot) = true := by simpa using hr
    simp [this, hr]

/-! ## An accepted window's openings -/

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
  generalize hL : (forIn (m := Id) (List.range' _ _ _) ((none, ()) : Option (Option Failure) × Unit) _ : Id _) = L at h
  have key := hL ▸ forIn_good (fun _ => True)
    (fun b => reg.checkPath (P2.UNIT_BLOCKS * pass.plan.block p + b) o.blocks[b]! o.paths[b]! = true)
    (fun v => v ≠ none) _ ?_ _ () trivial
  · intro b m _
    by_cases hb : reg.checkPath (P2.UNIT_BLOCKS * pass.plan.block p + b) o.blocks[b]! o.paths[b]! = true
    · left; exact ⟨(), trivial, hb, by simp [hb]⟩
    · right; exact ⟨some .payloadPath, (), by simp, by simp [hb]⟩
  · rcases key with ⟨h1, h2⟩ | ⟨v, h1, h2⟩
    · simp only [bind, Id.run] at h h1
      rw [h1] at h
      have hr : receiptOf reg seed (pass.plan.block p) (unitOf o) = y := by
        refine Decidable.byContradiction fun hne => ?_
        have hb : (receiptOf reg seed (pass.plan.block p) (unitOf o) != y) = true := by simpa using hne
        simp only [receiptOf, unitOf] at hb
        simp [hb] at h
      refine ⟨hf.1.1.1.1.1.1, hf.1.1.1.1.1.2, fun b hb => h2 b ?_, hf.1.2, by simpa using hl, hy.trans
        (congrArg some hr.symm)⟩
      simp only [Std.Legacy.Range.size, List.mem_range'_1]; omega
    · simp only [bind, Id.run] at h h1
      rw [h1] at h
      exact absurd h h2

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
  generalize hL : (forIn (m := Id) (List.range' _ _ _)
    ((none, ∅) : Option Verdict × Std.HashMap Nat (ByteArray × Array ByteArray)) _ : Id _) = L at h
  have key := hL ▸ forIn_good
    (fun m : Std.HashMap Nat (ByteArray × Array ByteArray) => ∀ i x, m.get? i = some x →
      x = (w.seedOf i, P2.unitSigns (w.seedOf i) reg.rows))
    (fun k => ∀ hk : k < ds.size, Opens reg (w.seedOf ds[k].1) w.passes[ds[k].1]! ds[k].1 ds[k].2 os[k]!)
    (fun v => v ≠ Verdict.accept) _ ?_ _ ∅ (by intro i r hr; simp at hr)
  · intro k m hm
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
         · exact hm i r hi)
  · rcases key with ⟨h1, h2⟩ | ⟨b, h1, h2⟩
    · intro k hk
      refine h2 k ?_ hk
      simp [Std.Legacy.Range.size, List.mem_range'_1]
      omega
    · exfalso
      simp only [bind, Id.run] at h h1
      rw [h1] at h
      exact h2 h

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
  generalize hL : (forIn (m := Id) (List.map _ _) ((none, ()) : Option Verdict × Unit) _ : Id _) = L at h
  have key := hL ▸ forIn_good (fun _ => True) (fun t : Task Verdict => t.get = Verdict.accept)
    (fun v => v ≠ Verdict.accept) _ ?_ _ () trivial
  · intro t m _
    by_cases ht : t.get = Verdict.accept
    · left; exact ⟨(), trivial, ht, by simp [ht]⟩
    · right; exact ⟨_, (), ht, by simp [ht]⟩
  · rcases key with ⟨-, h2⟩ | ⟨b, h1, h2⟩
    · refine ⟨hsize, fun k hk => ?_⟩
      have hc := le_ceil_mul ds.size s hs0
      have hd := Nat.div_add_mod k s
      have hm := Nat.mod_lt k hs0
      have hkc : k / s < (ds.size + s - 1) / s := (Nat.div_lt_iff_lt_mul hs0).2 (by omega)
      have h3 := allOpen_of_check (h2 _ (List.mem_map.2 ⟨k / s, List.mem_range.2 hkc, rfl⟩))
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
    · exfalso
      simp only [bind, Id.run] at h h1
      rw [h1] at h
      exact h2 h

/-! ## The replay's invariant -/

/-- A step that samples and accepts no window: what a sampled window's record reads stays, and a window is final or
accepted after it as before. -/
def Quiet (ws ws' : Array Win) : Prop :=
  ∀ u : Nat, ws'[u]!.drawn = ws[u]!.drawn ∧ (ws[u]!.final = true → ws'[u]!.final = true) ∧
    (ws'[u]!.verdict = some .accept → ws[u]!.verdict = some .accept) ∧
    (ws[u]!.drawn.isSome → ws'[u]!.challenge = ws[u]!.challenge ∧ ws'[u]!.roots = ws[u]!.roots ∧
      ws'[u]!.plans = ws[u]!.plans ∧ ws'[u]!.heads = ws[u]!.heads)

/-- What the replay of the log `e` keeps, for a session at `P` on `reg`. -/
structure Good (e : P2Protocol.Evidence) (P : Session.Params) (reg : P2.Registration) (s : State) : Prop where
  inv : Inv s
  params : s.params = P
  fresh : s.failed = none → ∀ u : Nat, s.windows[u]!.drawn = none → s.coins[P.windows + u]! = ByteArray.empty
  sampled : ∀ (u : Nat) d, s.windows[u]!.drawn = some d → s.windows[u]!.final = true ∧
    (∀ v < u, s.windows[v]!.drawn.isSome) ∧
    ∃ coin, Released e u coin ∧ receiptSample P.samples coin (lengths s u) = some d
  accepted : ∀ u : Nat, s.windows[u]!.verdict = some .accept →
    ∃ ds os, s.windows[u]!.drawn = some ds ∧ ds.size ≠ 0 ∧ Presented e u os ∧ AllOpen reg (s.record u) ds os

theorem get!_modify (ws : Array Win) (u t : Nat) (f : Win → Win) :
    (ws.modify u f)[t]! = if u = t ∧ t < ws.size then f ws[t]! else ws[t]! := by
  by_cases ht : t < ws.size
  · rw [getElem!_pos (ws.modify u f) t (by simpa using ht), getElem!_pos ws t ht, Array.getElem_modify]
    by_cases hu : u = t <;> simp [hu, ht]
  · rw [getElem!_neg (ws.modify u f) t (by simpa using ht), getElem!_neg ws t ht]
    simp [ht]

theorem quiet_refl (ws : Array Win) : Quiet ws ws := fun _ => ⟨rfl, id, id, fun _ => ⟨rfl, rfl, rfl, rfl⟩⟩

theorem quiet_trans {a b c : Array Win} (h : Quiet a b) (k : Quiet b c) : Quiet a c := fun u => by
  obtain ⟨d, f, v, r⟩ := h u
  obtain ⟨d', f', v', r'⟩ := k u
  refine ⟨d'.trans d, f' ∘ f, v ∘ v', fun hu => ?_⟩
  obtain ⟨a1, a2, a3, a4⟩ := r hu
  obtain ⟨b1, b2, b3, b4⟩ := r' (d ▸ hu)
  exact ⟨b1.trans a1, b2.trans a2, b3.trans a3, b4.trans a4⟩

theorem quiet_modify (ws : Array Win) (u : Nat) (f : Win → Win) (hd : ∀ w, (f w).drawn = w.drawn)
    (hf : ∀ w, w.final = true → (f w).final = true)
    (hv : ∀ w, (f w).verdict = some .accept → w.verdict = some .accept)
    (hr : ws[u]!.drawn.isSome → ∀ w, (f w).challenge = w.challenge ∧ (f w).roots = w.roots ∧ (f w).plans = w.plans ∧
      (f w).heads = w.heads) : Quiet ws (ws.modify u f) := fun t => by
  rw [get!_modify]
  split
  · rename_i h; obtain ⟨rfl, -⟩ := h; exact ⟨hd _, hf _, hv _, fun h => hr h _⟩
  · exact quiet_refl ws t

theorem quiet_push (ws : Array Win) (w : Win) (hd : w.drawn = none) (hv : w.verdict = none) :
    Quiet ws (ws.push w) := fun t => by
  by_cases ht : t < ws.size
  · rw [getElem!_pos (ws.push w) t (by simp; omega), getElem!_pos ws t ht, Array.getElem_push_lt ht]
    exact ⟨rfl, id, id, fun _ => ⟨rfl, rfl, rfl, rfl⟩⟩
  · rw [getElem!_neg ws t ht]
    by_cases he : t = ws.size
    · subst he
      rw [getElem!_pos (ws.push w) ws.size (by simp), Array.getElem_push_eq]
      exact ⟨hd, (by intro h; cases h), (by intro h; rw [hv] at h; cases h), (by intro h; cases h)⟩
    · rw [getElem!_neg (ws.push w) t (by simp; omega)]
      exact ⟨rfl, id, id, fun _ => ⟨rfl, rfl, rfl, rfl⟩⟩

theorem quiet_fail (s : State) (t : Nat) (f : Failure) (a : Option (Nat × Nat)) :
    Quiet s.windows (s.fail t f a).2.windows := by
  unfold State.fail
  dsimp only
  split
  · exact quiet_modify _ _ _ (fun _ => rfl) (fun _ => id) (fun _ h => by cases h) fun _ _ => ⟨rfl, rfl, rfl, rfl⟩
  · exact quiet_refl _

/-- A quiet step that leaves the coins of the windows not yet sampled empty keeps `Good`. -/
theorem Good.quiet {e : P2Protocol.Evidence} {P : Session.Params} {reg : P2.Registration} {s s' : State}
    (h : Good e P reg s) (hi : Inv s') (hp : s'.params = s.params) (hg : s'.digest = s.digest)
    (hc : s'.failed = none → s.failed = none ∧ ∀ u : Nat, s'.coins[P.windows + u]! = s.coins[P.windows + u]!)
    (hq : Quiet s.windows s'.windows) : Good e P reg s' := by
  refine ⟨hi, hp.trans h.params, fun hn u hd => ?_, fun u d hd => ?_, fun u hv => ?_⟩
  · have hd' := (hq u).1 ▸ hd
    rw [(hc hn).2 u]; exact h.fresh (hc hn).1 u hd'
  · obtain ⟨e1, e2, -, e4⟩ := hq u
    rw [e1] at hd
    obtain ⟨h1, h2, h3⟩ := h.sampled u d hd
    refine ⟨e2 h1, fun v hv => by rw [(hq v).1]; exact h2 v hv, ?_⟩
    simpa only [lengths, (e4 (by rw [hd]; rfl)).2.2.1] using h3
  · obtain ⟨e1, -, e3, e4⟩ := hq u
    obtain ⟨ds, os, hd, h0, hp, ho⟩ := h.accepted u (e3 hv)
    have hu : s.windows[u]!.drawn.isSome := by rw [hd]; rfl
    refine ⟨ds, os, e1.trans hd, h0, hp, ?_⟩
    have hrec : s'.record u = s.record u := by
      obtain ⟨a1, a2, a3, a4⟩ := e4 hu
      unfold State.record
      dsimp only
      rw [a1, a2, a3, a4, hg]
      rcases Nat.eq_zero_or_pos u with rfl | h0
      · rfl
      · rw [((hq (u - 1)).2.2.2 ((h.sampled u ds hd).2.1 (u - 1) (by omega))).2.1]
    rw [hrec]; exact ho

/-! ## Each request of the log -/

theorem quiet_start {s s' : State} {now : Nat} {r : Session.Result} (he : start s now = (r, s')) :
    Quiet s.windows s'.windows ∧ s'.digest = s.digest ∧ (s'.failed = none → s.failed = none) ∧ s'.coins = s.coins := by
  unfold start State.releaseCoin at he
  repeat' split at he
  all_goals cases he
  all_goals first
    | exact ⟨quiet_refl _, rfl, id, rfl⟩
    | exact ⟨quiet_push _ _ rfl rfl, rfl, id, rfl⟩

theorem quiet_boundary {s s' : State} {now : Nat} {r : Session.Result} (he : boundary s now = (r, s')) :
    Quiet s.windows s'.windows ∧ s'.digest = s.digest ∧ (s'.failed = none → s.failed = none) ∧ s'.coins = s.coins := by
  unfold boundary State.releaseCoin at he
  simp only [Id.run] at he
  repeat' split at he
  all_goals cases he
  all_goals first
    | exact ⟨quiet_refl _, rfl, id, rfl⟩
    | exact ⟨quiet_modify _ _ _ (fun _ => rfl) (fun _ => id) (fun _ => id) fun _ _ => ⟨rfl, rfl, rfl, rfl⟩, rfl, id, rfl⟩
    | exact ⟨quiet_trans (quiet_modify _ _ ({· with boundaryNs := some now}) (fun _ => rfl) (fun _ => id)
        (fun _ => id) fun _ _ => ⟨rfl, rfl, rfl, rfl⟩) (quiet_push _ _ rfl rfl), rfl, id, rfl⟩

theorem quiet_final (ws : Array Win) (u : Nat) : Quiet ws (ws.modify u ({· with final := true})) :=
  quiet_modify _ _ _ (fun _ => rfl) (fun _ _ => rfl) (fun _ => id) fun _ _ => ⟨rfl, rfl, rfl, rfl⟩

/-- A root goes only into a window not yet sampled: one before `filling` is refused, `filling` is refused once final,
and the next one holds no root, so it isn't sampled (`minPasses ≥ 1`). -/
theorem quiet_receive {s s' : State} {t i : Int} {root : ByteArray} {runs : Option (Array (Int × Int))}
    {change : Option (Array (Int × Int) × Array (Int × Int))} {st : Option Int} {now : Nat} {r : Session.Result}
    (h : Inv s) (hf : ∀ u : Nat, s.windows[u]!.drawn.isSome → s.windows[u]!.final = true)
    (hm : 1 ≤ s.params.minPasses) (he : receive s t i root runs change st now = (r, s')) :
    Quiet s.windows s'.windows ∧ s'.digest = s.digest ∧ (s'.failed = none → s.failed = none) ∧ s'.coins = s.coins := by
  unfold receive at he
  split at he
  · cases he; exact ⟨quiet_refl _, rfl, id, rfl⟩
  split at he
  · cases he; exact ⟨quiet_refl _, rfl, id, rfl⟩
  split at he
  · cases he; exact ⟨quiet_fail _ _ _ _, rfl, (by intro h; cases h), rfl⟩
  change (have s := s; _) = _ at he
  extract_lets s₀ jp s₁ at he
  have key : ∀ s₂ : State, Quiet s.windows s₂.windows ∧ s₂.digest = s.digest ∧ s₂.failed = s.failed ∧ s₂.coins = s.coins →
      ¬ s₂.windows[s₂.filling]!.drawn.isSome → jp () s₂ = (r, s') →
      Quiet s.windows s'.windows ∧ s'.digest = s.digest ∧ (s'.failed = none → s.failed = none) ∧ s'.coins = s.coins := by
    intro s₂ ⟨k₂, d₂, f₂, c₂⟩ hu hj
    dsimp only [jp] at hj
    repeat' split at hj
    all_goals (try dsimp only at hj)
    all_goals cases hj
    all_goals refine ⟨quiet_trans k₂ ?_, d₂, (by first | exact fun h => f₂ ▸ h | exact fun h => (by cases h)), c₂⟩
    all_goals first
      | (split
         · exact quiet_modify _ _ _ (fun _ => rfl) (fun _ => id) (fun _ h => by cases h) fun _ _ => ⟨rfl, rfl, rfl, rfl⟩
         · exact quiet_refl _)
      | (refine quiet_modify _ _ _ ?_ ?_ ?_ (fun h => absurd h hu) <;> intro _ <;> first | rfl | exact id)
  split at he
  · rename_i hc
    refine key s₁ ⟨quiet_final _ _, rfl, rfl, rfl⟩ ?_ he
    simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hc
    obtain ⟨⟨h1, -⟩, h3⟩ := hc
    change t < (s.windows.size : Int) at h3
    change t = (s.filling : Int) + 1 at h1
    have ht : t.toNat < s.windows.size := by omega
    have h' : InvOn _ _ _ _ _ _ _ _ _ _ := h
    show ¬ (s.windows.modify s.filling _)[t.toNat]!.drawn.isSome
    rw [((quiet_final s.windows s.filling) t.toNat).1, getElem!_pos s.windows t.toNat ht]
    intro hd
    have := h'.few t.toNat ht hd
    have := h'.beyond t.toNat ht (by omega)
    omega
  · split at he
    · cases he; exact ⟨quiet_fail _ _ _ _, rfl, (by intro h; cases h), rfl⟩
    · refine key s₀ ⟨quiet_refl _, rfl, rfl, rfl⟩ (fun hd => ?_) he
      apply ‹¬_›
      simp only [Bool.or_eq_true]
      exact Or.inl (Or.inr (hf _ hd))

variable {e : P2Protocol.Evidence} {P : Session.Params} {held : P2Session.Held}

theorem Good.failed {s : State} (h : Good e P held.reg s) (t : Nat) (f : Failure) (a : Option (Nat × Nat)) :
    Good e P held.reg (s.fail t f a).2 :=
  h.quiet (inv_fail h.inv t f a) rfl rfl (fun h => by cases h) (quiet_fail s t f a)

theorem Good.fail {s : State} (h : Good e P held.reg s) : Good e P held.reg (P2Session.fail s).2 := by
  unfold P2Session.fail
  split
  · exact h.failed _ _ _
  · exact h

theorem Good.receive {s : State} (h : Good e P held.reg s) (hm : 1 ≤ P.minPasses) (t i : Int) (line : ByteArray)
    (now : Nat) : Good e P held.reg (P2Session.receive held s t i line now).2 := by
  unfold P2Session.receive
  split
  · exact h.fail
  · dsimp only
    generalize he : Session.receive s t i _ _ _ _ now = q
    obtain ⟨r, s'⟩ := q
    obtain ⟨hi, hp, -, -⟩ := inv_receive h.inv he
    obtain ⟨hq, hg, hn, hc⟩ := quiet_receive h.inv (fun u hu => by
      obtain ⟨d, hd⟩ := Option.isSome_iff_exists.1 hu; exact (h.sampled u d hd).1) (by rw [h.params]; exact hm) he
    exact h.quiet hi hp hg (fun h => ⟨hn h, fun _ => by rw [hc]⟩) hq

/-- A window's accepted verdict is its presented openings all opening. -/
theorem Good.verify {s : State} (h : Good e P held.reg s) (size : Nat) (t : Int) (line : ByteArray)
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
  have hlf : s.failed.isSome = false := by
    cases hf : s.failed with
    | none => rfl
    | some f => exact (hlive _ (show s.failed.map _ = some _ by rw [hf]; rfl)).elim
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
  let f : Win → Win := ({· with verdict := some .accept})
  have hw : ∀ v : Nat, (s.windows.modify u f)[v]! = if u = v ∧ v < s.windows.size then f s.windows[v]! else s.windows[v]! :=
    fun v => get!_modify _ _ _ _
  have hdr : ∀ v : Nat, (s.windows.modify u f)[v]!.drawn = s.windows[v]!.drawn ∧
      (s.windows.modify u f)[v]!.final = s.windows[v]!.final ∧ (s.windows.modify u f)[v]!.plans = s.windows[v]!.plans ∧
      (s.windows.modify u f)[v]!.roots = s.windows[v]!.roots ∧ (s.windows.modify u f)[v]!.heads = s.windows[v]!.heads ∧
      (s.windows.modify u f)[v]!.challenge = s.windows[v]!.challenge := fun v => by
    rw [hw]; split <;> exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩
  have hrec : ∀ v, State.record { s with windows := s.windows.modify u f } v = s.record v := fun v => by
    unfold State.record
    dsimp only
    rw [(hdr v).2.2.1, (hdr v).2.2.2.1, (hdr v).2.2.2.2.1, (hdr v).2.2.2.2.2, (hdr (v - 1)).2.2.2.1]
  refine ⟨inv_accept h.inv u hin, h.params, fun hn v hv => h.fresh hn v ((hdr v).1 ▸ hv), fun v d hv => ?_, fun v hv => ?_⟩
  · obtain ⟨h1, h2, h3⟩ := h.sampled v d ((hdr v).1 ▸ hv)
    refine ⟨(hdr v).2.1.trans h1, fun k hk => (hdr k).1 ▸ h2 k hk, ?_⟩
    simp only [lengths] at h3 ⊢
    rw [(hdr v).2.2.1]; exact h3
  · by_cases hvu : u = v
    · subst hvu
      exact ⟨ds, _, (hdr u).1.trans hd, by simpa using hne, ⟨line, j, hlog, hj, rfl⟩,
        (hrec u).symm ▸ allOpen_of_chunked hacc⟩
    · have hv' : (s.windows.modify u f)[v]!.verdict = some .accept := hv
      rw [hw, ite_eq_right (fun h => hvu h.1)] at hv'
      obtain ⟨ds', os', a1, a2, a3, a4⟩ := h.accepted v hv'
      exact ⟨ds', os', (hdr v).1.trans a1, a2, a3, (hrec v).symm ▸ a4⟩

/-- `s` with window `u` final. -/
def finalAt (s : State) (u : Nat) : State := { s with windows := s.windows.modify u ({· with final := true}) }

/-- `s` with window `u` sampled as `ds`. -/
def sampleAt (s : State) (u : Nat) (ds : Array (Nat × Nat)) (now : Nat) : State :=
  { s with windows := s.windows.modify u ({· with drawn := some ds, openedNs := some now}) }

/-- What a close does: refuses and changes nothing, rejects, or samples its window, unsampled until then, when every
window before it is sampled. -/
theorem close_cases {s s' : State} {t : Int} {now : Nat} {r : Session.Result}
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
  have hlf : s.failed = none := by
    cases hf : s.failed with
    | none => rfl
    | some f => exact (hlive _ (show s.failed.map _ = some _ by rw [hf]; rfl)).elim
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
theorem Good.close {s s' : State} {c : Array ByteArray} (h : Good e P held.reg s) {t : Int} {now : Nat}
    {r : Session.Result} (he : Session.close { s with coins := c } t now = .ok (r, s'))
    (hc : ∀ u : Nat, u ≠ t.toNat → c[P.windows + u]! = s.coins[P.windows + u]!)
    (hr : s.failed = none → s.windows[t.toNat]!.drawn = none → ∀ d, r = .sampled d → s'.coins = c →
      Released e t.toNat c[P.windows + t.toNat]!) :
    Good e P held.reg (Verifier.kept s r s') := by
  have hi : Inv { s with coins := c } := h.inv
  have hi' := (inv_close hi he).1
  rcases close_cases he with ⟨w, rfl, rfl⟩ | ⟨f, rfl, rfl⟩ | ⟨ds, rfl, hn, hu, hd, hb, hs, rfl⟩
  · exact h
  · exact h.quiet hi' rfl rfl (fun h => by cases h) (quiet_trans (quiet_final _ _) (quiet_fail _ _ _ _))
  generalize t.toNat = u at hc hr hu hd hb hs hi' ⊢
  have hu : u < s.windows.size := hu
  have hd : s.windows[u]!.drawn = none := hd
  have hb : ∀ v < u, s.windows[v]!.drawn.isSome := hb
  have hrel := hr hn hd ds rfl rfl
  have hw : ∀ v : Nat, v ≠ u → (sampleAt (finalAt { s with coins := c } u) u ds now).windows[v]! = s.windows[v]! := by
    intro v hv
    simp only [sampleAt, finalAt]
    rw [get!_modify, ite_eq_right (fun h => hv h.1.symm), get!_modify, ite_eq_right (fun h => hv h.1.symm)]
  have hwu : (sampleAt (finalAt { s with coins := c } u) u ds now).windows[u]! =
      { s.windows[u]! with final := true, drawn := some ds, openedNs := some now } := by
    simp only [sampleAt, finalAt]
    rw [get!_modify, ite_eq_left ⟨rfl, by simpa using hu⟩, get!_modify, ite_eq_left ⟨rfl, hu⟩]
  have hrec : ∀ v, v < u → (sampleAt (finalAt { s with coins := c } u) u ds now).record v = s.record v := by
    intro v hv
    unfold State.record
    dsimp only
    rw [hw v (by omega), hw (v - 1) (by omega)]; rfl
  have hlt : ∀ v : Nat, s.windows[v]!.drawn.isSome → v < u := by
    intro v hv
    obtain ⟨d, hvd⟩ := Option.isSome_iff_exists.1 hv
    rcases Nat.lt_trichotomy v u with h1 | rfl | h1
    · exact h1
    · rw [hd] at hv; cases hv
    · have := (h.sampled v d hvd).2.1 u h1; rw [hd] at this; cases this
  refine ⟨hi', h.params, fun hn v hv => ?_, fun v d hv => ?_, fun v hv => ?_⟩
  · have hvu : v ≠ u := by rintro rfl; simp only [Verifier.kept] at hv; rw [hwu] at hv; cases hv
    exact (hc v hvu).trans (h.fresh hn v ((hw v hvu) ▸ hv))
  · by_cases hvu : v = u
    · subst hvu
      simp only [Verifier.kept] at hv ⊢
      rw [hwu] at hv ⊢
      cases hv
      refine ⟨rfl, fun k hk => ?_, _, hrel, ?_⟩
      · rw [hw k (by omega)]; exact hb k hk
      · simp only [lengths, hwu]
        rw [← h.params]; exact hs
    · simp only [Verifier.kept, lengths] at hv ⊢
      rw [hw v hvu] at hv ⊢
      obtain ⟨h1, h2, h3⟩ := h.sampled v d hv
      have hv' := hlt v (by rw [hv]; rfl)
      exact ⟨h1, fun k hk => by rw [hw k (by omega)]; exact h2 k hk, h3⟩
  · simp only [Verifier.kept] at hv ⊢
    by_cases hvu : v = u
    · subst hvu
      rw [hwu] at hv
      obtain ⟨ds', -, h1, -⟩ := h.accepted v hv
      rw [hd] at h1; cases h1
    · rw [hw v hvu] at hv ⊢
      obtain ⟨ds', os, h1, h2, h3, h4⟩ := h.accepted v hv
      exact ⟨ds', os, h1, h2, h3, (hrec v (hlt v (by rw [h1]; rfl))).symm ▸ h4⟩

theorem eventOn_ok {s s' : State} {ev : Event} {coin : Option ByteArray} {r : Session.Result}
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
theorem withCoin_ok {s s₁ : State} {ev : Event} {c : ByteArray} (h : Verifier.withCoin 1 s ev c = .ok s₁) :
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

/-- A start or a boundary, whose coin is the next window's challenge, keeps `Good`. -/
theorem Good.opened {s s₂ : State} {c : Array ByteArray} {r : Session.Result} (h : Good e P held.reg s)
    (hc : ∀ u : Nat, c[P.windows + u]! = s.coins[P.windows + u]!) (hi : Inv s₂) (hp : s₂.params = s.params)
    (hq : Quiet s.windows s₂.windows ∧ s₂.digest = s.digest ∧ (s₂.failed = none → s.failed = none) ∧ s₂.coins = c) :
    Good e P held.reg (Verifier.kept s r s₂) := by
  obtain ⟨q, d, f, co⟩ := hq
  unfold Verifier.kept
  split
  · exact h.quiet hi hp d (fun hn => ⟨f hn, fun _ => rfl⟩) q
  · exact h.quiet hi hp d (fun hn => ⟨f hn, fun u => by rw [co]; exact hc u⟩) q

/-- The replay's step keeps `Good`. -/
theorem Good.step {s s' : State} (h : Good e P held.reg s) (hm : 1 ≤ P.minPasses)
    (hs : Session.sampleBytes P.samples 1 ≠ 0) {op : P2Protocol.Op}
    (hlog : Logged e op) (he : P2Protocol.step held s op = .ok s') : Good e P held.reg s' := by
  have hset : ∀ i < s.params.windows, ∀ (x : ByteArray) (u : Nat),
      (s.coins.set! i x)[P.windows + u]! = s.coins[P.windows + u]! := fun i hi x u =>
    get!_set! _ _ _ _ (by rw [← h.params]; omega)
  cases op with
  | fail => cases he; exact h.fail
  | root t i now line => cases he; exact h.receive hm t i line now
  | openings t line => cases he; exact h.verify _ t line hlog
  | event ev coin =>
    unfold P2Protocol.step at he
    have key : ∀ co, (do let (_, s) ← Verifier.eventOn 2 1 s ev co; pure s : Except String State) = .ok s' →
        ∃ r, Verifier.eventOn 2 1 s ev co = .ok (r, s') := by
      intro co hk
      cases h₁ : Verifier.eventOn 2 1 s ev co with
      | error w => rw [h₁] at hk; cases hk
      | ok q => rw [h₁] at hk; cases hk; exact ⟨q.1, rfl⟩
    cases ev with
    | start now =>
      obtain ⟨r, hr⟩ := key _ he
      obtain ⟨s₁, s₂, h₁, h₂, -, rfl⟩ := eventOn_ok hr
      cases coin with
      | none =>
        cases h₁; injection h₂ with h₂
        exact h.opened (fun _ => rfl) (inv_start h.inv h₂).1 (inv_start h.inv h₂).2.1 (quiet_start h₂)
      | some c =>
        obtain ⟨i, hi, rfl⟩ := withCoin_ok h₁
        injection h₂ with h₂
        have hi' : Inv { s with coins := s.coins.set! i (c.extract 0 Codec.COIN_BYTES) } := h.inv
        exact h.opened (hset i hi _) (inv_start hi' h₂).1 (inv_start hi' h₂).2.1 (quiet_start h₂)
    | boundary now =>
      obtain ⟨r, hr⟩ := key _ he
      obtain ⟨s₁, s₂, h₁, h₂, -, rfl⟩ := eventOn_ok hr
      cases coin with
      | none =>
        cases h₁; injection h₂ with h₂
        exact h.opened (fun _ => rfl) (inv_boundary h.inv h₂).1 (inv_boundary h.inv h₂).2.1 (quiet_boundary h₂)
      | some c =>
        obtain ⟨i, hi, rfl⟩ := withCoin_ok h₁
        injection h₂ with h₂
        have hi' : Inv { s with coins := s.coins.set! i (c.extract 0 Codec.COIN_BYTES) } := h.inv
        exact h.opened (hset i hi _) (inv_boundary hi' h₂).1 (inv_boundary hi' h₂).2.1 (quiet_boundary h₂)
    | close t now =>
      obtain ⟨r, hr⟩ := key _ he
      obtain ⟨s₁, s₂, h₁, h₂, h₃, rfl⟩ := eventOn_ok hr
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

/-- A loop in `Except` that never stops early keeps what each pass keeps. -/
theorem forIn_keeps {α σ : Type} (I : σ → Prop) (f : α → σ → Except String (ForInStep σ)) :
    ∀ (l : List α), (∀ a ∈ l, ∀ s y, I s → f a s = .ok y → ∃ s', y = .yield s' ∧ I s') →
      ∀ s s', I s → forIn l s f = .ok s' → I s' := by
  intro l
  induction l with
  | nil => intro _ s s' h he; cases he; exact h
  | cons a l ih =>
    intro hf s s' h he
    rw [List.forIn_cons] at he
    cases h₁ : f a s with
    | error w => rw [h₁] at he; cases he
    | ok y =>
      obtain ⟨s₁, rfl, hs₁⟩ := hf a (by simp) s y h h₁
      rw [h₁] at he
      exact ih (fun b hb => hf b (by simp [hb])) s₁ s' hs₁ he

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
  refine ⟨hinv _ _ (inv_init P _ _ #[] now), rfl, fun _ u _ => ?_, fun u d h => ?_, fun u h => ?_⟩
  · show (Array.replicate n ByteArray.empty)[P.windows + u]! = ByteArray.empty
    rw [getElem!_def, Array.getElem?_replicate]
    split
    · split at * <;> simp_all
    · rfl
  · have h : (#[] : Array Win)[u]!.drawn = some d := h
    rw [hd] at h; cases h
  · have h : (#[] : Array Win)[u]!.verdict = some .accept := h
    rw [hd] at h; cases h

/-- **The replay keeps `Good`** from the session's first state, on the auditor's own parameters. -/
theorem replay_good {p : P2Protocol.Params} {c : P2Protocol.Commitment} {s : State}
    (h : P2Protocol.replay p c e = .ok s) : Good e P2Session.SESSION.params c.held.reg s := by
  unfold P2Protocol.replay at h
  cases hr : P2Session.requestOf c.held P2Session.SESSION p.request with
  | error w => rw [hr] at h; cases h
  | ok x =>
    obtain rfl := requestOf_ok hr
    rw [hr] at h
    simp only [bind, Except.bind, pure, Except.pure, Std.Legacy.Range.forIn_eq_forIn_range'] at h
    split at h
    · cases h
    rename_i s₁ h₁
    cases h
    refine forIn_keeps (Good e P2Session.SESSION.params c.held.reg) _ _ ?_ _ _ ?_ h₁
    · intro k hk s y hs hy
      have hk : k < e.log.size := by simp [Std.Legacy.Range.size, List.mem_range'_1] at hk; omega
      have hlog : Logged e e.log[k]!.op := ⟨e.log[k]!, by rw [getElem!_pos e.log k hk]; exact Array.getElem_mem hk, rfl⟩
      split at hy <;> cases hy
      rename_i s' hs'
      have hm : 1 ≤ P2Session.SESSION.params.minPasses := by decide
      have h64 : Session.sampleBytes P2Session.SESSION.params.samples 1 ≠ 0 := by
        unfold Session.sampleBytes Session.sampleCoins
        omega
      have hg := hs.step hm h64 hlog hs'
      exact Exists.intro s' (And.intro rfl hg)
    · exact Good.init _ _ _ _

/-! ## The accept lemma -/

/-- An accepted session's summary: its windows' lengths and the number of samples each drew. -/
theorem summary_windows {s : State} {sm : Session.Summary} (h : s.summary = some sm) :
    s.outcome = some "accepted" ∧ sm.windows.size = s.windows.size ∧ ∀ t (ht : t < sm.windows.size),
      sm.windows[t].lengths = lengths s t ∧ sm.windows[t].drawn = (s.windows[t]!.drawn.map (·.size)).getD 0 := by
  unfold State.summary at h
  split at h
  · cases h
  have hw := congrArg Session.Summary.windows (Option.some.inj h)
  refine ⟨Decidable.byContradiction fun hn => ‹¬_› (bne_iff_ne.2 hn), by simp [← hw], fun t ht => ?_⟩
  simp [← hw, lengths]

/-- The draws' check asks each window for `min(samples, U)` samples. -/
theorem drawsRefusal_iff (sm : Session.Summary) (n : Nat) :
    P2Session.drawsRefusal sm n = none ↔ ∀ w ∈ sm.windows, w.drawn = min n w.lengths.toList.sum := by
  unfold P2Session.drawsRefusal Line.ofSummary
  rw [Array.size_replicate, ite_eq_right (fun h => h rfl)]
  cases hx : sm.windows.findIdx? fun w => w.drawn != min n (Line.receipts w) with
  | none => simpa [Line.receipts] using hx
  | some i =>
    simp only [reduceCtorEq, false_iff]
    intro h
    obtain ⟨hi, hne, -⟩ := Array.findIdx?_eq_some_iff_getElem.1 hx
    simp [Line.receipts, h _ (Array.getElem_mem hi)] at hne

/-- **An accept establishes the relation.** -/
theorem relation_of_accept {p : P2Protocol.Params} {c : P2Protocol.Commitment} {out : P2Protocol.Public}
    {prof : Lean.Json} (h : verify p c e = .accept out prof) : ∃ s, Relation p c e out s := by
  obtain ⟨hr, hclose, -, s, sm, hs, hf, hsm, hdr, hout⟩ := (verify_iff p c e out prof).1 h
  have hg := replay_good hs
  obtain ⟨ho, hwsz, hw⟩ := summary_windows hsm
  unfold State.outcome at ho
  rw [hf] at ho
  dsimp only at ho
  split at ho
  rotate_left
  · cases ho
  rename_i this
  have hall : s.windows.size = 6 ∧ ∀ w ∈ s.windows, w.verdict = some .accept := by
    rw [Bool.and_eq_true, beq_iff_eq, hg.params, Array.all_eq_true] at this
    refine ⟨this.1, fun w hw => ?_⟩
    obtain ⟨i, hi, rfl⟩ := Array.mem_iff_getElem.1 hw
    exact verdict_beq (this.2 i hi)
  refine ⟨s, hr, hclose, hs, hg.params, hall.1, fun t ht => ?_, sm, hsm, congrArg Prod.fst hout⟩
  have ht' : t < s.windows.size := hall.1 ▸ ht
  have hv : s.windows[t]!.verdict = some .accept := by
    rw [getElem!_pos s.windows t ht']; exact hall.2 _ (Array.getElem_mem ht')
  obtain ⟨ds, os, hd, h0, hp, ho⟩ := hg.accepted t hv
  obtain ⟨-, -, coin, hc, hdraw⟩ := hg.sampled t ds hd
  have hi : InvOn _ _ _ _ _ _ _ _ _ _ := hg.inv
  have hts : t < sm.windows.size := by omega
  have hsize := (drawsRefusal_iff _ _).1 hdr _ (Array.getElem_mem hts)
  rw [(hw t hts).1, (hw t hts).2, hd] at hsize
  refine ⟨?_, coin, ds, os, hc, by rw [hg.params]; exact hdraw, hd, hsize, h0, hp, ho⟩
  rw [getElem!_pos s.windows t ht'] at hd ⊢
  exact hi.few t ht' (by rw [hd]; rfl)

/-- **The relation is what the check accepts**: a log that meets it, its coins whole (`coinRefusal`), is accepted. -/
theorem accept_of_relation {p : P2Protocol.Params} {c : P2Protocol.Commitment} {out : P2Protocol.Public} {s : State}
    (h : Relation p c e out s) (hc : P2Protocol.coinRefusal e = none) : ∃ prof, verify p c e = .accept out prof := by
  obtain ⟨hr, hclose, hs, -, h6, haud, sm, hsm, rfl⟩ := h
  obtain ⟨ho, hwsz, hw⟩ := summary_windows hsm
  have hf : s.failed = none := by
    cases hf : s.failed with
    | none => rfl
    | some f =>
      unfold State.outcome at ho
      rw [hf] at ho
      dsimp only at ho
      cases hn : f.failure <;> rw [hn] at ho <;> simp [Failure.name] at ho
  refine ⟨_, (verify_iff p c e _ _).2 ⟨hr, hclose, hc, s, sm, hs, hf, hsm, (drawsRefusal_iff _ _).2 fun w hmem => ?_, rfl⟩⟩
  obtain ⟨t, ht, rfl⟩ := Array.mem_iff_getElem.1 hmem
  obtain ⟨-, -, ds, -, -, -, hd, hsz, -⟩ := haud t (by omega)
  rw [(hw t ht).1, (hw t ht).2, hd, ← hsz]; rfl

end Verity.Constructions.Poub
