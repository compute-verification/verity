import Proofs.Constructions.Poub.Refines
import Proofs.Constructions.Poub.Sound

/-!
# PoUB: the deployed check of a whole session is the library's

`refines`: where the deployed check accepts, the library's `accepts` accepts the decoded messages, at the deployed
primitives and the commitment's session. A commitment's plan is the canonical one of its runs (`Canonical`), which its
decoder refuses otherwise (`canonical_of_decoded`): the session reads a pass's plan off the held runs, so a held plan
with other running ends would not be the one the openings are checked against.

`Planned` is what the replay keeps beside `Good`: the registration's digest and, for every pass, the held runs' plan.
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub.Library

open _root_.Poub _root_.Poub.P2 _root_.Poub.Session Properties.Poub
open _root_.Constructions

/-! ## The plan of every pass -/

/-- The held plan's runs as a root's line hands them to the session. -/
def runsOf (pl : Plan) : Array (ℤ × ℤ) := pl.runs.map fun (f, c) => ((f : ℤ), (c : ℤ))

/-- The held plan is the canonical plan of its runs over the store's units. -/
def Canonical (held : P2Session.Held) : Prop := Plan.make? (runsOf held.plan) held.reg.units = some held.plan

/-- The session's digest is the registration's, and every pass's plan is the held runs'. -/
def Planned (held : P2Session.Held) (s : State) : Prop :=
  s.digest = held.reg.digest ∧ ∀ u : ℕ, ∀ x ∈ s.windows[u]!.plans, Plan.make? (runsOf held.plan) held.reg.units = some x

/-- `s'` has the digest and every window's plans of `s`. -/
def Fixed (s s' : State) : Prop := s'.digest = s.digest ∧ ∀ u : ℕ, s'.windows[u]!.plans = s.windows[u]!.plans

theorem Fixed.refl (s : State) : Fixed s s := ⟨rfl, fun _ => rfl⟩

theorem Fixed.trans {a b c : State} (h : Fixed a b) (k : Fixed b c) : Fixed a c :=
  ⟨k.1.trans h.1, fun u => (k.2 u).trans (h.2 u)⟩

theorem Planned.fixed {held : P2Session.Held} {s s' : State} (h : Planned held s) (k : Fixed s s') : Planned held s' :=
  ⟨k.1.trans h.1, fun u x hx => h.2 u x (k.2 u ▸ hx)⟩

theorem plans_modify (ws : Array Win) (u v : ℕ) (f : Win → Win) (hf : ∀ w, (f w).plans = w.plans) :
    (ws.modify u f)[v]!.plans = ws[v]!.plans := by
  rw [get!_modify]
  split
  · exact hf _
  · rfl

theorem plans_push (ws : Array Win) (w : Win) (hw : w.plans = #[]) (v : ℕ) : (ws.push w)[v]!.plans = ws[v]!.plans := by
  rcases Nat.lt_trichotomy v ws.size with h | rfl | h
  · rw [getElem!_pos (ws.push w) v (by simp; omega), getElem!_pos ws v h, Array.getElem_push_lt h]
  · rw [getElem!_neg ws ws.size (by omega), getElem!_pos (ws.push w) ws.size (by simp), Array.getElem_push_eq, hw]
    rfl
  · rw [getElem!_neg ws v (by omega), getElem!_neg (ws.push w) v (by simp; omega)]

theorem fixed_fail (s : State) (t : ℕ) (f : Failure) (a : Option (ℕ × ℕ)) : Fixed s (s.fail t f a).2 := by
  refine ⟨rfl, fun u => ?_⟩
  unfold State.fail
  dsimp only
  split
  · exact plans_modify _ _ _ _ fun _ => rfl
  · rfl

theorem fixed_of_fail {s s' : State} {t : ℕ} {f : Failure} {a : Option (ℕ × ℕ)} {r : Session.Result}
    (h : s.fail t f a = (r, s')) : Fixed s s' := by
  have := fixed_fail s t f a
  rwa [h] at this

theorem fixed_p2fail (s : State) : Fixed s (P2Session.fail s).2 := by
  unfold P2Session.fail
  split
  · exact fixed_fail _ _ _ _
  · exact .refl s

theorem fixed_start {s s' : State} {now : ℕ} {r : Session.Result} (he : start s now = (r, s')) : Fixed s s' := by
  unfold start State.releaseCoin at he
  repeat' split at he
  all_goals cases he
  all_goals first
    | exact .refl _
    | exact ⟨rfl, plans_push _ _ rfl⟩

theorem fixed_boundary {s s' : State} {now : ℕ} {r : Session.Result} (he : boundary s now = (r, s')) : Fixed s s' := by
  unfold boundary State.releaseCoin at he
  simp only [Id.run] at he
  repeat' split at he
  all_goals cases he
  all_goals first
    | exact .refl _
    | exact ⟨rfl, fun u => plans_modify _ _ _ _ fun _ => rfl⟩
    | exact ⟨rfl, fun u => (plans_push _ _ rfl u).trans (plans_modify _ _ _ _ fun _ => rfl)⟩

theorem fixed_close {s s' : State} {t : ℤ} {now : ℕ} {r : Session.Result} (he : Session.close s t now = .ok (r, s')) :
    Fixed s s' := by
  have hf : Fixed s (finalAt s t.toNat) := ⟨rfl, fun u => plans_modify _ _ _ _ fun _ => rfl⟩
  rcases close_cases he with ⟨w, -, rfl⟩ | ⟨f, -, rfl⟩ | ⟨ds, -, -, -, -, -, -, rfl⟩
  · exact .refl _
  · exact hf.trans (fixed_fail _ _ _ _)
  · exact hf.trans ⟨rfl, fun u => plans_modify _ _ _ _ fun _ => rfl⟩

theorem fixed_verifyBy (s : State) (t : ℤ) (check : Array (ℕ × ℕ) → Verdict) : Fixed s (verifyBy s t check).2 := by
  generalize hs : verifyBy s t check = q
  obtain ⟨r, s'⟩ := q
  unfold verifyBy at hs
  simp only [Id.run] at hs
  repeat' split at hs
  all_goals cases hs
  all_goals first
    | exact .refl _
    | exact fixed_fail _ _ _ _
    | exact ⟨rfl, fun u => plans_modify _ _ _ _ fun _ => rfl⟩

theorem fixed_verify (size : ℕ) (held : P2Session.Held) (s : State) (t : ℤ) (line : ByteArray) :
    Fixed s (P2Session.verify size held s t line).2 := by
  unfold P2Session.verify
  split
  · exact fixed_p2fail s
  · exact fixed_verifyBy _ _ _

/-- A root adds at most the runs' own plan over the session's store. -/
theorem receive_plans {s s' : State} {t i : ℤ} {root : ByteArray} {runs : Array (ℤ × ℤ)} {st : Option ℤ} {now : ℕ}
    {r : Session.Result} (he : receive s t i root (some runs) none st now = (r, s')) :
    s'.digest = s.digest ∧ ∀ u : ℕ, ∀ x ∈ s'.windows[u]!.plans,
      x ∈ s.windows[u]!.plans ∨ Plan.make? runs s.extent = some x := by
  have of_fixed : ∀ {s₂ : State}, Fixed s s₂ → s₂.digest = s.digest ∧ ∀ u : ℕ, ∀ x ∈ s₂.windows[u]!.plans,
      x ∈ s.windows[u]!.plans ∨ Plan.make? runs s.extent = some x := fun h => ⟨h.1, fun u x hx => .inl (h.2 u ▸ hx)⟩
  unfold receive at he
  split at he
  · cases he; exact of_fixed (.refl _)
  split at he
  · cases he; exact of_fixed (.refl _)
  split at he
  · cases he; exact of_fixed (fixed_fail _ _ _ _)
  change (have s := s; _) = _ at he
  extract_lets s₀ jp s₁ at he
  have key : ∀ s₂ : State, Fixed s s₂ → s₂.extent = s.extent → jp () s₂ = (r, s') →
      s'.digest = s.digest ∧ ∀ u : ℕ, ∀ x ∈ s'.windows[u]!.plans,
        x ∈ s.windows[u]!.plans ∨ Plan.make? runs s.extent = some x := by
    intro s₂ k₂ e₂ hj
    dsimp only [jp] at hj
    repeat' split at hj
    all_goals first
      | (with_reducible have k₃ := fixed_of_fail hj
         exact of_fixed (Fixed.trans ⟨k₂.1, k₂.2⟩ k₃))
      | cases hj
    all_goals
      refine ⟨k₂.1, fun u x hx => ?_⟩
      dsimp only at hx
      rw [get!_modify] at hx
      split at hx
      · rcases Array.mem_push.1 hx with hx | rfl
        · exact .inl (k₂.2 u ▸ hx)
        · right; rw [← e₂]; assumption
      · exact .inl (k₂.2 u ▸ hx)
  split at he
  · exact key s₁ ⟨rfl, fun u => plans_modify _ _ _ _ fun _ => rfl⟩ rfl he
  · split at he
    · cases he; exact of_fixed (fixed_fail _ _ _ _)
    · exact key s₀ (.refl _) rfl he

/-! ## Every request -/

/-- A close's released coins are a whole sample's. -/
def Whole : P2Protocol.Op → Prop
  | .event (.close _ _) (some c) => c.size = COIN
  | _ => True

theorem withCoin_size {g : ℕ} {s s₁ : State} {t : ℤ} {now : ℕ} {c : ByteArray}
    (h : Verifier.withCoin g s (.close t now) c = .ok s₁) : c.size = Session.sampleBytes s.params.samples g := by
  unfold Verifier.withCoin at h
  simp only [bind, Except.bind, throw, throwThe, MonadExceptOf.throw, pure, Except.pure] at h
  split at h
  · cases h
  · rename_i hc; simpa using hc

/-- **Every request of the log keeps `Planned`**, and a close it takes came with a whole sample's coins. -/
theorem Planned.step {e : P2Protocol.Evidence} {held : P2Session.Held} {s s' : State}
    (good : Good e P2Session.SESSION.params held.reg s) (h : Planned held s) {op : P2Protocol.Op}
    (he : P2Protocol.step held s op = .ok s') : Planned held s' ∧ Whole op := by
  cases op with
  | fail => cases he; exact ⟨h.fixed (fixed_p2fail s), trivial⟩
  | openings t line => cases he; exact ⟨h.fixed (fixed_verify _ _ _ _ _), trivial⟩
  | root t i now line =>
    cases he
    refine ⟨?_, trivial⟩
    unfold P2Session.receive
    split
    · exact h.fixed (fixed_p2fail s)
    · dsimp only
      generalize hr : Session.receive s t i _ _ _ _ now = q
      obtain ⟨r, s'⟩ := q
      obtain ⟨hd, hp⟩ := receive_plans hr
      refine ⟨hd.trans h.1, fun u x hx => (hp u x hx).elim (h.2 u x) fun hm => ?_⟩
      rwa [good.extent] at hm
  | event ev coin =>
    unfold P2Protocol.step at he
    have key : ∀ co, (do let (_, s) ← Verifier.eventOn 2 1 s ev co; pure s : Except String State) = .ok s' →
        ∃ r s₁ s₂, (match co with | some c => Verifier.withCoin 1 s ev c | none => pure s) = .ok s₁ ∧
          Session.step s₁ ev = .ok (r, s₂) ∧ s' = Verifier.kept s r s₂ := by
      intro co hk
      cases h₁ : Verifier.eventOn 2 1 s ev co with
      | error w => rw [h₁] at hk; cases hk
      | ok q =>
        rw [h₁] at hk; cases hk
        obtain ⟨s₁, s₂, a, b, -, d⟩ := eventOn_ok h₁
        exact ⟨q.1, s₁, s₂, a, b, d⟩
    have done : ∀ {co r s₁ s₂}, (match co with | some c => Verifier.withCoin 1 s ev c | none => pure s) = .ok s₁ →
        (∀ c, Verifier.withCoin 1 s ev c = .ok s₁ → ∃ cs, s₁ = { s with coins := cs }) → Fixed s₁ s₂ →
        Planned held (Verifier.kept s r s₂) := by
      intro co r s₁ s₂ h₁ hset hf
      have h0 : Fixed s s₁ := by
        cases co with
        | none => cases h₁; exact .refl _
        | some c => obtain ⟨cs, rfl⟩ := hset c h₁; exact ⟨rfl, fun _ => rfl⟩
      unfold Verifier.kept
      split
      · exact h.fixed ⟨(h0.trans hf).1, (h0.trans hf).2⟩
      · exact h.fixed (h0.trans hf)
    cases ev with
    | start now =>
      obtain ⟨r, s₁, s₂, h₁, h₂, rfl⟩ := key _ he
      injection h₂ with h₂
      exact ⟨done h₁ (fun c hc => let ⟨_, _, e⟩ := withCoin_ok hc; ⟨_, e⟩) (fixed_start h₂), trivial⟩
    | boundary now =>
      obtain ⟨r, s₁, s₂, h₁, h₂, rfl⟩ := key _ he
      injection h₂ with h₂
      exact ⟨done h₁ (fun c hc => let ⟨_, _, e⟩ := withCoin_ok hc; ⟨_, e⟩) (fixed_boundary h₂), trivial⟩
    | close t now =>
      obtain ⟨r, s₁, s₂, h₁, h₂, rfl⟩ := key _ he
      refine ⟨done h₁ (fun c hc => let ⟨_, _, e⟩ := withCoin_ok hc; ⟨_, e⟩) (fixed_close h₂), ?_⟩
      cases coin with
      | none => trivial
      | some c => exact (withCoin_size h₁).trans (by rw [good.params, COIN_def]; rfl)
    | _ => cases he

/-- `forIn_keeps`, with what each pass shows of its own element. -/
theorem forIn_each {α σ : Type} (I : σ → Prop) (Q : α → Prop) (f : α → σ → Except String (ForInStep σ)) :
    ∀ (l : List α), (∀ a ∈ l, ∀ s y, I s → f a s = .ok y → (∃ s', y = .yield s' ∧ I s') ∧ Q a) →
      ∀ s s', I s → forIn l s f = .ok s' → I s' ∧ ∀ a ∈ l, Q a := by
  intro l
  induction l with
  | nil => intro _ s s' h he; cases he; exact ⟨h, by simp⟩
  | cons a l ih =>
    intro hf s s' h he
    rw [List.forIn_cons] at he
    cases h₁ : f a s with
    | error w => rw [h₁] at he; cases he
    | ok y =>
      obtain ⟨⟨s₁, rfl, hs₁⟩, ha⟩ := hf a (by simp) s y h h₁
      rw [h₁] at he
      obtain ⟨hi, hq⟩ := ih (fun b hb => hf b (by simp [hb])) s₁ s' hs₁ he
      exact ⟨hi, fun b hb => (List.mem_cons.1 hb).elim (fun e => e ▸ ha) (hq b)⟩

/-- **A session a log replays to is `Planned`**, and every close's coins in the log are a whole sample's. -/
theorem replay_planned {p : P2Protocol.Params} {c : P2Protocol.Commitment} {e : P2Protocol.Evidence} {s : State}
    (h : P2Protocol.replay p c e = .ok s) :
    Planned c.held s ∧ ∀ t coin, Released e t coin → coin.size = COIN := by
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
    obtain ⟨⟨-, hp⟩, hw⟩ := forIn_each (fun s => Good e P2Session.SESSION.params c.held.reg s ∧ Planned c.held s)
      (fun k => Whole e.log[k]!.op) _ _ (by
        intro k hk s y hs hy
        have hk : k < e.log.size := by simp [Std.Legacy.Range.size, List.mem_range'_1] at hk; omega
        have hlog : Logged e e.log[k]!.op := ⟨e.log[k]!, by rw [getElem!_pos e.log k hk]; exact Array.getElem_mem hk, rfl⟩
        split at hy <;> cases hy
        rename_i s' hs'
        have hm : 1 ≤ P2Session.SESSION.params.minPasses := by decide
        have h64 : Session.sampleBytes P2Session.SESSION.params.samples 1 ≠ 0 := by
          unfold Session.sampleBytes Session.sampleCoins
          omega
        have hg := hs.1.step hm h64 hlog hs'
        obtain ⟨h1, h2⟩ := hs.2.step hs.1 hs'
        exact ⟨⟨s', rfl, hg, h1⟩, h2⟩) _ _ ⟨Good.init _ _ _ _, rfl, fun u x hx => by
          have hd : (#[] : Array Win)[u]! = default := getElem!_neg _ _ (by simp)
          have hx : x ∈ (#[] : Array Win)[u]!.plans := hx
          rw [hd] at hx; exact absurd (show x ∈ (#[] : Array Plan) from hx) (by simp)⟩ h₁
    refine ⟨hp, fun t coin ⟨now, l, hl, ho⟩ => ?_⟩
    obtain ⟨k, hk, rfl⟩ := Array.mem_iff_getElem.1 hl
    have := hw k (by simp [Std.Legacy.Range.size, List.mem_range'_1]; omega)
    rw [getElem!_pos e.log k hk, ho] at this
    exact this

/-! ## Places -/

theorem place_at : ∀ (ls : List ℕ) (r u : ℕ), r < ls.length → (ls.take r).sum ≤ u → u < (ls.take r).sum + ls[r]! →
    PoUB.place ls u = some (r, u - (ls.take r).sum)
  | [], r, u, h, _, _ => by simp at h
  | n :: ls, 0, u, _, _, lt => by
    have : u < n := by simpa using lt
    simp [PoUB.place, this]
  | n :: ls, r + 1, u, h, le, lt => by
    simp only [List.take_succ_cons, List.sum_cons, List.getElem!_cons_succ] at le lt
    have ih := place_at ls r (u - n) (by simpa using h) (by omega) (by omega)
    have : ¬ u < n := by omega
    simp only [PoUB.place, this, ite_false, ih, Option.map_some, List.take_succ_cons, List.sum_cons]
    congr 2
    omega

/-- **The library's place of a receipt is the session's**, and it is a position of its pass. -/
theorem place_eq (ls : Array ℕ) {u : ℕ} (h : u < ls.toList.sum) :
    PoUB.place ls.toList u = some (Poub.place ls u) ∧ (Poub.place ls u).1 < ls.size ∧
      (Poub.place ls u).2 < ls[(Poub.place ls u).1]! := by
  obtain ⟨h1, h2, h3, h4⟩ := locate (ends_prefix ls) u h
  unfold Poub.place
  dsimp only
  rw [h4]
  refine ⟨place_at _ _ _ h1 h2 h3, by simpa using h1, ?_⟩
  have : ls.toList[bisectRight (ls.foldl (fun (acc : Array ℕ × ℕ) n => (acc.1.push (acc.2 + n), acc.2 + n)) (#[], 0)).1 u]! =
      ls[bisectRight (ls.foldl (fun (acc : Array ℕ × ℕ) n => (acc.1.push (acc.2 + n), acc.2 + n)) (#[], 0)).1 u]! := by
    simp [List.getElem!_eq_getElem?_getD, Array.getElem!_eq_getD, Array.getD_eq_getD_getElem?]
  omega

/-! ## A window's record -/

section Record

variable {p : P2Protocol.Params} {c : P2Protocol.Commitment} {e : P2Protocol.Evidence} {s : State}

/-- What a replayed session's window holds of its pass `i`: the held plan and no head. -/
theorem pass_eq (hc : Canonical c.held) (h : P2Protocol.replay p c e = .ok s) {t i : ℕ} (ht : t < s.windows.size)
    (hi : i < s.windows[t]!.roots.size) :
    (s.record t).passes[i]! = ⟨s.windows[t]!.roots[i]!, c.held.plan, none⟩ := by
  have good := replay_good h
  have inv : InvOn _ _ _ _ _ _ _ _ _ _ := good.inv
  have hw := getElem!_pos s.windows t ht
  obtain ⟨h1, -, h3⟩ := inv.sizes t ht
  rw [← hw] at h1 h3
  have hplan : s.windows[t]!.plans[i]! = c.held.plan := by
    have hm : s.windows[t]!.plans[i]! ∈ s.windows[t]!.plans := by
      rw [getElem!_pos _ i (by omega)]; exact Array.getElem_mem _
    exact Option.some.inj (((replay_planned h).1.2 t _ hm).symm.trans hc)
  have h0 : s.appends = #[] := by
    have := inv.sampledN
    rw [good.still.2] at this
    exact Array.size_eq_zero_iff.1 (Nat.le_zero.1 this.2)
  have hhead : s.windows[t]!.heads[i]! = none := by
    obtain ⟨m, hm, hh, -⟩ := inv.heads t ht i (by rw [← hw]; omega)
    rw [getElem!_pos s.windows[t]!.heads i (by omega)]
    simp only [hw]
    rw [hh, h0]
    simp [chainOf]
  unfold State.record
  dsimp only
  rw [getElem!_pos _ i (by simpa using hi)]
  simp only [Array.getElem_map, Array.getElem_range, hplan, hhead]

theorem record_passes (t : ℕ) : (s.record t).passes.size = s.windows[t]!.roots.size := by simp [State.record]

/-- A replayed window's passes all have the held plan's length. -/
theorem lengths_eq (hc : Canonical c.held) (h : P2Protocol.replay p c e = .ok s) {t : ℕ} (ht : t < s.windows.size) :
    (lengths s t).toList = List.replicate s.windows[t]!.roots.size c.held.plan.length := by
  have inv : InvOn _ _ _ _ _ _ _ _ _ _ := (replay_good h).inv
  obtain ⟨h1, -, -⟩ := inv.sizes t ht
  rw [← getElem!_pos s.windows t ht] at h1
  refine List.eq_replicate_iff.2 ⟨by simp [lengths, h1], fun n hn => ?_⟩
  simp only [lengths, Array.toList_map, List.mem_map] at hn
  obtain ⟨x, hx, rfl⟩ := hn
  rw [Option.some.inj (((replay_planned h).1.2 t x (by simpa using hx)).symm.trans hc)]

end Record

/-! ## The whole check -/

/-- The library's session for a deployed commitment: the pinned session's windows, samples and fewest passes, at most
`2^64 − 1` receipts a window, every pass the held plan's units, the store's root, and the registration's digest before
the first pass. -/
noncomputable def session (c : P2Protocol.Commitment) : PoUB.Session where
  windows := P2Session.SESSION.windows
  samples := P2Session.SESSION.samples
  minPasses := P2Session.SESSION.passes
  cap := 2 ^ 64 - 1
  plan _ _ := (List.range c.held.plan.length).map c.held.plan.block
  storeRoot := code c.held.reg.root
  start := code c.held.reg.digest

theorem session_cap (c : P2Protocol.Commitment) : (session c).cap = 2 ^ 64 - 1 := rfl
theorem session_samples (c : P2Protocol.Commitment) : (session c).samples = P2Session.SESSION.samples := rfl
theorem session_few (c : P2Protocol.Commitment) : (session c).minPasses = P2Session.SESSION.passes := rfl

/-- `ms` is the log's messages as the library's words: for each window, the session's challenge and roots, the coins a
close released, and the openings a line presents; a last word for the close. -/
def Decoded (e : P2Protocol.Evidence) (s : Session.State) (ms : List (List ℕ)) : Prop :=
  ms.length = 4 * 6 + 2 ∧ ∀ t < 6,
    ms.getD (PoUB.challengeIx t) [] = [code s.windows[t]!.challenge] ∧
    ms.getD (PoUB.rootsIx t) [] = s.windows[t]!.roots.toList.map code ∧
    ∃ coin os, Released e t coin ∧ coin.size = COIN ∧ Presented e t os ∧
      ms.getD (PoUB.closingIx t) [] = [coinWord coin] ∧ ms.getD (PoUB.openingsIx t) [] = os.toList.flatMap wordsOf

/-- The library's openings check, from each opening's check in order. -/
theorem opened_of {S : PoUB.Scheme} {D : PoUB.Session} {at_ : ℕ → Option PoUB.Receipt} :
    ∀ (us : List ℕ) (os : List P2.Opening), us.length = os.length →
      (∀ k (hu : k < us.length) (ho : k < os.length), ∃ r, at_ us[k] = some r ∧
        r.checks S D (code os[k].blocks.toList) (code (os[k].paths.toList.map Array.toList))
          (code (os[k].leaf, os[k].leafSalt, os[k].receiptPath.toList)) = true) →
      PoUB.opened S D at_ us (os.flatMap wordsOf) = true
  | [], [], _, _ => rfl
  | [], _ :: _, h, _ => by simp at h
  | _ :: _, [], h, _ => by simp at h
  | u :: us, o :: os, h, each => by
    obtain ⟨r, hr, hk⟩ := each 0 (by simp) (by simp)
    have ih := opened_of (S := S) (D := D) (at_ := at_) us os (by simpa using h) fun k hu ho =>
      each (k + 1) (by simpa using hu) (by simpa using ho)
    simp only [List.getElem_cons_zero] at hr hk
    show PoUB.opened S D at_ (u :: us) (code o.blocks.toList :: code (o.paths.toList.map Array.toList) ::
      code (o.leaf, o.leafSalt, o.receiptPath.toList) :: os.flatMap wordsOf) = true
    simp only [PoUB.opened, hr, Option.any_some, hk, ih, Bool.and_self]

/-- The root before a pass, in the library's words. -/
theorem previous_eq {s : State} {t i : ℕ} (hi : i < s.windows[t]!.roots.size) :
    (code (s.record t).previous :: s.windows[t]!.roots.toList.map code).getD i 0 =
      code (if i = 0 then (s.record t).previous else s.windows[t]!.roots[i - 1]!) := by
  cases i with
  | zero => simp
  | succ i =>
    have : i < s.windows[t]!.roots.size := by omega
    simp [List.getD_eq_getElem?_getD, this]

/-- **A window of a replayed session passes the library's check**, on its words. -/
theorem window_ok {p : P2Protocol.Params} {c : P2Protocol.Commitment} {e : P2Protocol.Evidence} {s : State}
    (hc : Canonical c.held) (h : P2Protocol.replay p c e = .ok s) {t : ℕ} (ht : t < s.windows.size)
    (few : P2Session.SESSION.passes ≤ s.windows[t]!.roots.size) {coin : ByteArray} (hcoin : coin.size = COIN)
    {ds : Array (ℕ × ℕ)} (hd : receiptSample P2Session.SESSION.samples coin (lengths s t) = some ds) (h0 : ds.size ≠ 0)
    {os : Array P2.Opening} (ho : AllOpen c.held.reg (s.record t) ds os) (width : ℕ) :
    PoUB.windowOk (scheme c.held.reg c.held.plan width) (session c) t
      ⟨code s.windows[t]!.challenge, code (s.record t).previous, s.windows[t]!.roots.toList.map code, coinWord coin,
        os.toList.flatMap wordsOf⟩ = true := by
  have hlen : PoUB.lengths (session c) t s.windows[t]!.roots.size = (lengths s t).toList := by
    rw [lengths_eq hc h ht]
    simp [PoUB.lengths, session]
  have hcap : (lengths s t).toList.sum ≤ 2 ^ 64 - 1 := by
    have inv : InvOn _ _ _ _ _ _ _ _ _ _ := (replay_good h).inv
    have := inv.receipts t ht
    rw [← getElem!_pos s.windows t ht] at this
    exact Nat.le_sub_one_of_lt this
  obtain ⟨us, read, hus, rfl⟩ := sample_draw hd h0
  simp only [PoUB.windowOk, List.length_map, Array.length_toList, PoUB.size, hlen, session_cap, session_few,
    Bool.and_eq_true, decide_eq_true_eq]
  refine ⟨⟨few, hcap⟩, ?_⟩
  have hs : (scheme c.held.reg c.held.plan width).sample (coinWord coin) (lengths s t).toList.sum
      (session c).samples = us.toList := by
    rw [session_samples, scheme_sample]
    exact draws_ok (by rw [coinOf_coinWord hcoin]; exact hus)
  rw [hs]
  have hsz : os.size = us.size := by simpa using ho.1
  refine opened_of _ _ (by simp [hsz]) fun k hu hk => ?_
  have hu : k < us.size := by simpa using hu
  have hk : k < os.size := by simpa using hk
  have hlt : us[k] < (lengths s t).toList.sum := sample_lt hus (Array.getElem_mem hu)
  obtain ⟨hp, hi, hq⟩ := place_eq (lengths s t) hlt
  have open_ := ho.2 k (by simpa using hu)
  rw [Array.getElem_map, getElem!_pos os k hk] at open_
  generalize Poub.place (lengths s t) us[k] = x at hp hi hq open_
  obtain ⟨i, q⟩ := x
  dsimp only at hi hq open_
  have hi' : i < s.windows[t]!.roots.size := by
    have := congrArg List.length (lengths_eq hc h ht)
    simp only [Array.length_toList, List.length_replicate] at this
    omega
  have hq' : q < c.held.plan.length := by
    have : (lengths s t)[i]! ∈ (lengths s t).toList := by
      rw [getElem!_pos _ i hi]; exact Array.mem_toList_iff.2 (Array.getElem_mem hi)
    rw [lengths_eq hc h ht] at this
    rwa [List.eq_of_mem_replicate this] at hq
  have hpass := pass_eq hc h ht hi'
  have hseed : (s.record t).seedOf i =
      Poub.seed s.windows[t]!.challenge i (if i = 0 then (s.record t).previous else s.windows[t]!.roots[i - 1]!) := by
    unfold WindowRecord.seedOf WindowRecord.previousOf
    rw [hpass]
    dsimp only [chained]
    by_cases hz : i = 0
    · simp only [hz, ite_true]; rfl
    · rw [ite_eq_right hz, ite_eq_right hz, pass_eq hc h ht (by omega : i - 1 < _)]; rfl
  refine ⟨receiptOfPass ((s.record t).seedOf i) (s.record t).passes[i]! q, ?_, ?_⟩
  · unfold PoUB.receiptAt
    simp only [List.length_map, Array.length_toList, hlen, Array.getElem_toList, hp, Option.bind_eq_bind,
      Option.bind_some, previous_eq hi']
    have h1 : ((session c).plan t i)[q]? = some (c.held.plan.block q) := by simp [session, hq']
    have h2 : (s.windows[t]!.roots.toList.map code)[i]? = some (code s.windows[t]!.roots[i]!) := by simp [hi']
    rw [h1, h2]
    simp only [Option.bind_some, receiptOfPass, hpass, hseed, scheme, uncode_code]
  · have hck := opens_checks open_ (session c) rfl width
    rw [hpass] at hck ⊢
    simpa only [Array.getElem_toList] using hck

/-- **The refinement of the whole check.** Where the deployed check accepts, on a commitment whose plan is canonical,
the library's check accepts the decoded messages, at the deployed primitives and the commitment's session. -/
def Refines : Prop :=
  ∀ (p : P2Protocol.Params) (c : P2Protocol.Commitment) (e : P2Protocol.Evidence) (out : P2Protocol.Public)
    (prof : Lean.Json) (width : ℕ), Canonical c.held → verify p c e = .accept out prof →
    ∃ s ms, P2Protocol.replay p c e = .ok s ∧ Decoded e s ms ∧
      PoUB.accepts (scheme c.held.reg c.held.plan width) (session c) ms = true

theorem refines : Refines := by
  intro p c e out prof width hc ok
  obtain ⟨s, -, -, hs, hpar, h6, haud, -⟩ := relation_of_accept ok
  have each : ∀ t : Fin 6, ∃ x : ByteArray × Array P2.Opening, Released e t x.1 ∧ x.1.size = COIN ∧ Presented e t x.2 ∧
      PoUB.windowOk (scheme c.held.reg c.held.plan width) (session c) t
        ⟨code s.windows[(t : ℕ)]!.challenge, code (s.record t).previous, s.windows[(t : ℕ)]!.roots.toList.map code,
          coinWord x.1, x.2.toList.flatMap wordsOf⟩ = true := by
    intro t
    obtain ⟨few, coin, ds, os, hrel, hdraw, -, -, h0, hpres, hopen⟩ := haud t t.isLt
    have hcoin := (replay_planned hs).2 t coin hrel
    rw [hpar] at few hdraw
    exact ⟨(coin, os), hrel, hcoin, hpres, window_ok hc hs (by omega) few hcoin hdraw h0 hopen width⟩
  choose x hrel hcoin hpres hok using each
  let y : ℕ → ByteArray × Array P2.Opening := fun t => if h : t < 6 then x ⟨t, h⟩ else default
  have hy : ∀ t (h : t < 6), y t = x ⟨t, h⟩ := fun t h => dite_eq_left h
  let word : ℕ → List ℕ := fun i =>
    if i = 25 then [0] else if i % 4 = 1 then s.windows[i / 4]!.roots.toList.map code
    else if i % 4 = 3 then [coinWord (y (i / 4)).1]
    else if i % 4 = 0 ∧ i ≠ 0 then (y (i / 4 - 1)).2.toList.flatMap wordsOf
    else [code s.windows[(i + 2) / 4]!.challenge]
  have hget : ∀ i < 26, ((List.range 26).map word).getD i [] = word i := fun i hi => by
    simp [List.getD_eq_getElem?_getD, hi]
  have hchal : ∀ t < 6, ((List.range 26).map word).getD (PoUB.challengeIx t) [] = [code s.windows[t]!.challenge] := by
    intro t ht
    rw [hget _ (by unfold PoUB.challengeIx; omega)]
    simp only [word, PoUB.challengeIx]
    rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega)]
    rw [show (4 * t - 2 + 2) / 4 = t by omega]
  have hroot : ∀ t < 6, ((List.range 26).map word).getD (PoUB.rootsIx t) [] = s.windows[t]!.roots.toList.map code := by
    intro t ht
    rw [hget _ (by unfold PoUB.rootsIx; omega)]
    simp only [word, PoUB.rootsIx]
    rw [ite_eq_right (by omega), ite_eq_left (by omega), show (4 * t + 1) / 4 = t by omega]
  have hclose : ∀ t < 6, ((List.range 26).map word).getD (PoUB.closingIx t) [] = [coinWord (y t).1] := by
    intro t ht
    rw [hget _ (by unfold PoUB.closingIx; omega)]
    simp only [word, PoUB.closingIx]
    rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega), show (4 * t + 3) / 4 = t by omega]
  have hopens : ∀ t < 6, ((List.range 26).map word).getD (PoUB.openingsIx t) [] =
      (y t).2.toList.flatMap wordsOf := by
    intro t ht
    rw [hget _ (by unfold PoUB.openingsIx; omega)]
    simp only [word, PoUB.openingsIx]
    rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega),
      show (4 * t + 4) / 4 - 1 = t by omega]
  refine ⟨s, (List.range 26).map word, hs, ⟨by simp, fun t ht => ⟨hchal t ht, hroot t ht, (y t).1, (y t).2, ?_⟩⟩, ?_⟩
  · rw [hy t ht]
    exact ⟨hrel ⟨t, ht⟩, hcoin ⟨t, ht⟩, hpres ⟨t, ht⟩, by rw [hclose t ht, hy t ht], by rw [hopens t ht, hy t ht]⟩
  · simp only [PoUB.accepts, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range]
    refine ⟨⟨by simp; rfl, rfl⟩, fun t ht => ?_⟩
    have ht : t < 6 := ht
    have hprev : (if t = 0 then (session c).start else
        (((List.range 26).map word).getD (PoUB.rootsIx (t - 1)) []).getLastD (session c).start) =
        code (s.record t).previous := by
      by_cases hz : t = 0
      · subst hz
        show code c.held.reg.digest = code s.digest
        rw [(replay_planned hs).1.1]
      · rw [ite_eq_right hz, hroot (t - 1) (by omega)]
        have hne : s.windows[t - 1]!.roots.size ≠ 0 := by
          have := (haud (t - 1) (by omega)).1
          rw [hpar] at this
          have h4 : P2Session.SESSION.params.minPasses = 4 := rfl
          omega
        have hr : (s.record t).previous = s.windows[t - 1]!.roots.back?.getD ByteArray.empty := by
          unfold State.record
          exact ite_eq_left (by omega)
        rw [hr]
        obtain ⟨l, r, hl⟩ : ∃ l r, s.windows[t - 1]!.roots = Array.push l r :=
          Array.eq_push_of_size_ne_zero hne
        rw [hl]
        simp
    have := hok ⟨t, ht⟩
    unfold PoUB.window
    rw [hprev, hchal t ht, hroot t ht, hclose t ht, hopens t ht, hy t ht]
    exact this

end Verity.Constructions.Poub.Library
