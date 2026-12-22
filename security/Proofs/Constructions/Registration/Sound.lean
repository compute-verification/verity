import Proofs.Constructions.Policy.Sound
import Proofs.Constructions.Registration.Relation
import Proofs.Constructions.Registration.Verifier
import Proofs.Properties.Core.Site
import security.Proofs.Protocols.Registration

/-!
# An accepted log satisfies the relation, with error 0
-/

set_option autoImplicit false

namespace Verity.Constructions.Registration

open Core.Registration (Log State)
open Properties.Site (digests auditor site regEntry)
open Core.Site.Registration (sha512)

attribute [local irreducible] Flock.Sha512.hash

/-! ## The deployed check is the model's -/

section Check

variable (compiler : String → Compiler)

/-- **`D` names a log's things as the deployed check does**: its sheets and genesis by the Site's digests, and each
entry of the log by its own. -/
structure Names (D : Registration.Digests) (log : Log) : Prop where
  sheet : D.sheet = (digests sha512).sheet
  genesis : D.genesis = sha512.genesis
  entry : ∀ e ∈ log, D.entry (entryOf compiler e) = e.digest

/-- The fold holds what the entry registers. -/
def Kept (s : State) : Core.Registration.Entry → Prop
  | .site _ => True
  | .information _ items => ∀ i ∈ items, i ∈ s.items
  | .declaration _ d => d ∈ s.declared

/-- What the check's fold holds after the entries `p`. -/
structure Folded (D : Registration.Digests) (A : Core.Site.Registration.Auditor) (c : Core.Site.Registration.Composite)
    (p : Log) (s : State) : Prop where
  valid : Registration.Valid D (auditor A) c (denote compiler p)
  site : Properties.Site.site s.site = Site.ofLog (denote compiler p)
  items : s.items.filterMap (item? compiler) = (denote compiler p).items
  once : (s.items.map Core.Registration.Item.key).Nodup
  kept : ∀ e ∈ p, Kept s e
  known : ∀ i ∈ s.items, (item? compiler i).map Registration.Item.key = some i.key
  declared : s.declared.map declaredOf = (denote compiler p).filterMap Registration.Entry.declared?
  head : s.head = Registration.head D c (denote compiler p)
  count : s.entries = p.length
  heads : s.heads = Registration.heads D c (denote compiler p)

/-- The check's fold over the entries, before the Site's completeness. -/
def Ran (A : Core.Site.Registration.Auditor) (c : Core.Site.Registration.Composite) (log : Log) (s : State) : Prop :=
  log.foldlM (fun s e => match e.refusal A c s with
    | some r => Except.error (s.entries, r)
    | none => Except.ok (s.add e)) (State.empty c) = .ok s

variable {compiler} {D : Registration.Digests} {A : Core.Site.Registration.Auditor}
  {c : Core.Site.Registration.Composite}

theorem except_bind {ε α β : Type} {x : Except ε α} {f : α → Except ε β} {b : β} (h : x >>= f = .ok b) :
    ∃ a, x = .ok a ∧ f a = .ok b := by
  cases x with
  | error => cases h
  | ok a => exact ⟨a, rfl, h⟩

theorem nodup_iff : ∀ xs : List String, Core.Registration.nodup xs = true ↔ xs.Nodup
  | [] => by simp [Core.Registration.nodup]
  | x :: xs => by simp [Core.Registration.nodup, nodup_iff xs, List.nodup_cons]

theorem ran_nil {s : State} (h : Ran A c [] s) : s = State.empty c := (Except.ok.inj h).symm

theorem ran_snoc {p : Log} {e : Core.Registration.Entry} {s : State} (h : Ran A c (p ++ [e]) s) :
    ∃ t, Ran A c p t ∧ e.refusal A c t = none ∧ s = t.add e := by
  unfold Ran at h
  rw [List.foldlM_append] at h
  obtain ⟨t, ht, h⟩ := except_bind h
  cases pass : e.refusal A c t with
  | some r => simp [pass, bind, Except.bind] at h
  | none =>
    simp only [bind, Except.bind, List.foldlM_cons, List.foldlM_nil, pass, pure, Except.pure, Except.ok.injEq] at h
    exact ⟨t, ht, pass, h.symm⟩

theorem ran_of_accepted {log : Log} {s : State} (ok : accepted A c log = some s) :
    Ran A c log s ∧ Core.Site.Registration.Complete sha512 A s.site := by
  unfold accepted at ok
  cases hc : Core.Registration.check A c log with
  | error => simp [hc, Except.toOption] at ok
  | ok t =>
    obtain rfl : t = s := by simpa [hc, Except.toOption] using ok
    unfold Core.Registration.check at hc
    obtain ⟨t, ht, hc⟩ := except_bind hc
    split at hc
    · obtain rfl := Except.ok.inj hc
      exact ⟨ht, by assumption⟩
    · cases hc

theorem kept_add {s : State} {x : Core.Registration.Entry} (e : Core.Registration.Entry) (h : Kept s x) :
    Kept (s.add e) x := by
  have items : ∀ i ∈ s.items, i ∈ (s.add e).items := by
    cases e <;> simp only [State.add] <;> first | exact fun _ h => h | exact fun _ h => List.mem_append_left _ h
  have days : ∀ d ∈ s.declared, d ∈ (s.add e).declared := by
    cases e <;> simp only [State.add] <;> first | exact fun _ h => h | exact fun _ h => List.mem_append_left _ h
  cases x with
  | site _ => trivial
  | information _ is => exact fun i hi => items i (h i hi)
  | declaration _ d => exact days d h

theorem kept_self (s : State) (e : Core.Registration.Entry) : Kept (s.add e) e := by
  cases e with
  | site _ => trivial
  | information _ is => exact fun i hi => List.mem_append_right _ hi
  | declaration _ d => exact List.mem_append_right _ (List.mem_singleton_self d)

/-- Items that all denote something keep their keys. -/
theorem keys_eq {is : List Core.Registration.Item}
    (known : ∀ i ∈ is, (item? compiler i).map Registration.Item.key = some i.key) :
    (is.filterMap (item? compiler)).map Registration.Item.key = is.map Core.Registration.Item.key := by
  rw [List.map_filterMap, ← List.filterMap_eq_map]
  exact List.filterMap_congr known

theorem valid_congr {D' : Registration.Digests} (h : D.sheet = D'.sheet) {A : Registration.Auditor}
    {S : Site} {t : String} {e : Registration.Entry} (v : e.Valid D A c S t) : e.Valid D' A c S t := by
  cases D; cases D'; cases h; exact v

theorem heads_concat (l : Registration) (e : Registration.Entry) :
    Registration.heads D c (l ++ [e]) = Registration.heads D c l ++ [(l.length + 1, D.entry e)] := by
  unfold Registration.heads
  rw [List.length_append, List.length_singleton, List.range_succ, List.map_append]
  congr 1
  · refine List.map_congr_left fun n hn => ?_
    rw [List.take_append_of_le_length (by simpa [Nat.lt_succ_iff] using hn)]
  · rw [List.map_singleton, List.take_of_length_le (by simp), Registration.head_concat]

/-- One entry the check passes keeps `Folded`. -/
theorem Folded.add {p : Log} {s : State} {e : Core.Registration.Entry} (h : Folded compiler D A c p s)
    (names : Names compiler D (p ++ [e])) (pass : e.refusal A c s = none) :
    Folded compiler D A c (p ++ [e]) (s.add e) := by
  have den : denote compiler (p ++ [e]) = denote compiler p ++ [entryOf compiler e] := by simp [denote]
  have dig : D.entry (entryOf compiler e) = e.digest := names.entry e (by simp)
  have keys : (denote compiler p).items.map Registration.Item.key = s.items.map Core.Registration.Item.key := by
    rw [← h.items, keys_eq h.known]
  have hhead : (s.add e).head = Registration.head D c (denote compiler (p ++ [e])) := by
    rw [den, Registration.head_concat, dig]
    cases e <;> simp only [State.add]
  have hcount : (s.add e).entries = (p ++ [e]).length := by
    rw [List.length_append, ← h.count]
    cases e <;> simp only [State.add, List.length_singleton]
  have hheads : (s.add e).heads = Registration.heads D c (denote compiler (p ++ [e])) := by
    rw [den, heads_concat, dig, ← h.heads, show (denote compiler p).length = s.entries by simp [denote, h.count]]
    cases e <;> simp only [State.add]
  have hkept : ∀ x ∈ p ++ [e], Kept (s.add e) x := fun x hx =>
    (List.mem_append.1 hx).elim (fun hx => kept_add e (h.kept x hx)) fun hx => List.mem_singleton.1 hx ▸ kept_self s e
  cases e with
  | site x =>
    have v := (Properties.Site.entryValid _ _ _ _ _ _).1 (Option.map_eq_none_iff.1 pass)
    refine ⟨?_, ?_, ?_, h.once, hkept, h.known, ?_, hhead, hcount, hheads⟩
    · rw [den, Registration.valid_append_singleton, ← h.site, ← h.head]
      refine ⟨h.valid, valid_congr names.sheet.symm v, ?_, ?_⟩
      · cases x
        simpa [Registration.Entry.ItemsOnce, entryOf, regEntry, Registration.Entry.items, keys] using h.once
      · cases x
        simp [Registration.Entry.DayOnce, entryOf, regEntry, Registration.Entry.declared?]
    · rw [den, Site.ofLog_concat, ← h.site]
      exact (Properties.Site.site_add ..).trans
        (congrArg _ (Properties.Site.regEntry_added x).symm)
    · rw [den]
      cases x
      simpa [Registration.items, entryOf, regEntry, Registration.Entry.items, State.add] using h.items
    · rw [den, List.filterMap_append]
      cases x
      exact h.declared.trans (List.append_nil _).symm
  | information q items =>
    simp only [Core.Registration.Entry.refusal] at pass
    split_ifs at pass with hq conf once
    have none' : ∀ i ∈ items, (item? compiler i).map Registration.Item.key = some i.key := fun i hi => by
      cases i with
      | configuration d => exact absurd (List.any_eq_true.2 ⟨_, hi, rfl⟩) conf
      | theta t => rfl
      | builder b => rfl
    have known : ∀ i ∈ s.items ++ items, (item? compiler i).map Registration.Item.key = some i.key :=
      fun i hi => (List.mem_append.1 hi).elim (h.known i) (none' i)
    have once := (nodup_iff _).1 once
    refine ⟨?_, ?_, ?_, once, hkept, known, ?_, hhead, hcount, hheads⟩
    · rw [den, Registration.valid_append_singleton, ← h.head]
      refine ⟨h.valid, ⟨not_not.1 hq, trivial⟩, ?_, by
        simp [Registration.Entry.DayOnce, entryOf, Registration.Entry.declared?]⟩
      unfold Registration.Entry.ItemsOnce
      rw [← h.items, show (entryOf compiler (.information q items)).items = items.filterMap (item? compiler) from rfl,
        ← List.filterMap_append, keys_eq known]
      exact once
    · rw [den, Site.ofLog_concat, ← h.site]
      simp [entryOf, Registration.Entry.added, State.add]
    · rw [den]
      simp [Registration.items, entryOf, Registration.Entry.items, State.add, List.filterMap_append, h.items]
    · rw [den, List.filterMap_append]
      exact h.declared.trans (List.append_nil _).symm
  | declaration q d =>
    simp only [Core.Registration.Entry.refusal] at pass
    split_ifs at pass with hq day
    refine ⟨?_, ?_, ?_, h.once, hkept, h.known, ?_, hhead, hcount, hheads⟩
    · rw [den, Registration.valid_append_singleton, ← h.head]
      refine ⟨h.valid, ⟨not_not.1 hq, trivial⟩, ?_, fun x hx mem => day ?_⟩
      · simpa [Registration.Entry.ItemsOnce, entryOf, Registration.Entry.items, keys] using h.once
      · obtain rfl : declaredOf d = x := by simpa [entryOf, Registration.Entry.declared?] using hx
        have : Registration.days (denote compiler p) =
            ((denote compiler p).filterMap Registration.Entry.declared?).map (·.day) := by
          rw [Registration.days, List.map_filterMap]
        rw [this, ← h.declared] at mem
        obtain ⟨_, hy, eq⟩ := List.mem_map.1 mem
        obtain ⟨z, hz, rfl⟩ := List.mem_map.1 hy
        exact List.any_eq_true.2 ⟨z, hz, beq_iff_eq.2 eq⟩
    · rw [den, Site.ofLog_concat, ← h.site]
      simp [entryOf, Registration.Entry.added, State.add]
    · rw [den]
      simpa [Registration.items, entryOf, Registration.Entry.items, State.add] using h.items
    · rw [den]
      simp [entryOf, Registration.Entry.declared?, State.add, h.declared]

theorem folded {log : Log} : ∀ {s : State}, Names compiler D log → Ran A c log s → Folded compiler D A c log s := by
  induction log using List.reverseRecOn with
  | nil =>
    rintro s names h
    obtain rfl := ran_nil h
    have head : (State.empty c).head = D.genesis c := (congrFun names.genesis c).symm
    exact ⟨by simp [denote], rfl, rfl, by simp [State.empty], by simp, by simp [State.empty], rfl,
      by simpa [denote] using head, rfl, (congrArg (fun h => [(0, h)]) head).trans
        (by simp [denote, Registration.heads])⟩
  | append_singleton p e ih =>
    intro s names h
    obtain ⟨t, ht, pass, rfl⟩ := ran_snoc h
    exact (ih ⟨names.sheet, names.genesis, fun e he => names.entry e (List.mem_append_left _ he)⟩ ht).add names pass

/-- Two entries the check passes that denote one thing have one digest. -/
theorem digest_of_denote {p : Log} {s : State} {e₀ e : Core.Registration.Entry} (h : Folded compiler D A c p s)
    (mem : e₀ ∈ p) (pass : e.refusal A c s = none) (same : entryOf compiler e₀ = entryOf compiler e) : e₀ = e := by
  have kept := h.kept e₀ mem
  cases e₀ <;> cases e <;> simp only [entryOf, regEntry, Registration.Entry.information.injEq,
    Registration.Entry.declaration.injEq, reduceCtorEq] at same
  case site.site x y => exact congrArg _ ((Properties.Site.ofRegEntry_regEntry x).symm.trans
      ((congrArg _ same).trans (Properties.Site.ofRegEntry_regEntry y)))
  case information.information q items₀ q' items =>
    obtain ⟨rfl, same⟩ := same
    simp only [Core.Registration.Entry.refusal] at pass
    split_ifs at pass with hq conf once
    have once := (nodup_iff _).1 once
    cases items₀ with
    | cons i is =>
      obtain ⟨x, hx, key⟩ := Option.map_eq_some_iff.1 (h.known i (kept i List.mem_cons_self))
      obtain ⟨i', hi', hx'⟩ := List.mem_filterMap.1 (same ▸ List.mem_filterMap.2 ⟨i, List.mem_cons_self, hx⟩)
      have key' : i'.key = i.key := by
        rw [← key]
        cases i' <;> simp [item?] at hx' <;> subst hx' <;> rfl
      rw [List.map_append, List.nodup_append] at once
      exact absurd key'.symm (once.2.2 _ (List.mem_map_of_mem (kept i List.mem_cons_self)) _ (List.mem_map_of_mem hi'))
    | nil =>
      cases items with
      | nil => rfl
      | cons i is =>
        cases i with
        | configuration d => simp at conf
        | _ => simp [item?] at same
  case declaration.declaration q d₀ q' d =>
    simp only [Core.Registration.Entry.refusal] at pass
    split_ifs at pass with hq day
    exact (day (List.any_eq_true.2 ⟨d₀, kept, beq_iff_eq.2 (congrArg Registration.Declared.day same.2)⟩)).elim

/-- **An accepted log's digests are a function of what it denotes**, so the model's `Digests` can name its entries. -/
theorem names_of_ran {log : Log} : ∀ {s : State}, Ran A c log s → ∃ D, Names compiler D log := by
  classical
  induction log using List.reverseRecOn with
  | nil => exact fun _ => ⟨digests sha512, rfl, rfl, by simp⟩
  | append_singleton p e ih =>
    intro s h
    obtain ⟨t, hp, pass, -⟩ := ran_snoc h
    obtain ⟨D, names⟩ := ih hp
    refine ⟨{ D with entry := fun x => if x = entryOf compiler e then e.digest else D.entry x },
      names.sheet, names.genesis, fun x hx => ?_⟩
    dsimp only
    split
    · rcases List.mem_append.1 hx with hx | hx
      · rw [digest_of_denote (folded names hp) hx pass (by assumption)]
      · rw [List.mem_singleton.1 hx]
    · rcases List.mem_append.1 hx with hx | hx
      · exact names.entry x hx
      · exact absurd (congrArg _ (List.mem_singleton.1 hx)) (by assumption)

/-- **Soundness, error 0.** A log the deployed check accepts denotes one that satisfies the relation, under digests that
name it as the check does, and what a protocol reads of it is the model's view. -/
theorem sound {log : Log} {s : State} (ok : accepted A c log = some s) :
    ∃ D, Names compiler D log ∧ Holds D (auditor A) c (denote compiler log) ∧
      viewOf compiler s.view = Registration.view D c (denote compiler log) := by
  obtain ⟨ran, full⟩ := ran_of_accepted ok
  obtain ⟨D, names⟩ := names_of_ran (compiler := compiler) ran
  have h := folded names ran
  refine ⟨D, names, ⟨h.valid, ?_⟩, ?_⟩
  · rw [← h.site]
    have full := (Properties.Site.complete_iff sha512 A s.site).2 full
    revert full
    unfold Registration.Complete
    rw [names.sheet]
    exact id
  · unfold viewOf State.view Registration.view Registration.theta Registration.builder?
    rw [← h.site, ← h.items, ← h.declared, ← h.head, ← h.heads]
    congr 1
    · rw [List.map_filterMap, List.filterMap_filterMap]
      exact List.filterMap_congr fun i _ => by cases i <;> rfl
    · induction s.items with
      | nil => rfl
      | cons i is ih =>
        cases i with
        | configuration d => rw [List.filterMap_cons_none rfl]; exact ih
        | theta t => simpa [item?] using ih
        | builder b => simp [item?]

end Check

/-! ## What a valid log gives -/

section Facts

variable {D : Registration.Digests} {A : Registration.Auditor} {c : Registration.Composite}

theorem empty_add (S : Site) : (⟨[], [], []⟩ : Site).add S.asEntry = S := by
  simp [Site.add, Site.asEntry]

theorem kind?_add {S : Site} {e : Site.Entry} {i : String} (h : S.Known i) : (S.add e).kind? i = S.kind? i := by
  obtain ⟨k, hk⟩ := Option.isSome_iff_exists.1 (Site.kind?_isSome_of_known h)
  rw [hk, Site.kind?_of_prefix (by simp [Site.add]) hk]

theorem timeUnit_add {S : Site} {e : Site.Entry} {u : ℚ≥0} (h : S.timeUnit = some u) :
    (S.add e).timeUnit = some u := by
  unfold Site.timeUnit at *
  cases hf : S.locs.find? (·.kind = .site) with
  | none => simp [hf] at h
  | some x => simpa [Site.add, List.find?_append, hf] using h

/-- Checks passed entry by entry are passed by the whole Site at once. -/
theorem checked_add {S : Site} {e : Site.Entry} (whole : S.Checked D A c)
    (parents : ∀ x ∈ S.locs, ∀ p ∈ x.parent, S.Known p) (new : e.Valid D A c S) : (S.add e).Checked D A c := by
  have pre : S.locs <+: (S.add e).locs := by simp [Site.add]
  have same : ∀ x ∈ S.locs, x.parent.bind (S.add e).kind? = x.parent.bind S.kind? := fun x hx => by
    cases hp : x.parent with
    | none => rfl
    | some p => exact kind?_add (parents x hx p hp)
  unfold Site.Checked Site.Entry.Valid at *
  unfold Site.Entry.Fresh Site.Entry.Refs Site.Entry.Kinds Site.Entry.Sheets Site.Entry.Rates Site.Entry.Timed
    Site.Entry.Capacity Site.Entry.Covered Site.Entry.Reached at *
  rw [empty_add] at whole ⊢
  obtain ⟨-, refs, ⟨kl, kk, -⟩, sheets, ⟨figs, rates, timed, chips⟩, ⟨caps, -⟩, owners, -, -⟩ := whole
  obtain ⟨fresh, refs', ⟨kl', kk', kc'⟩, sheets', ⟨figs', rates', timed', chips'⟩, ⟨caps', capw⟩, owners', cov,
    reach⟩ := new
  have locs {P : Site.Loc → Prop} (a : ∀ x ∈ S.locs, P x) (b : ∀ x ∈ e.locs, P x) : ∀ x ∈ (S.add e).asEntry.locs, P x :=
    fun x hx => (List.mem_append.1 hx).elim (a x) (b x)
  have links {P : Site.Link → Prop} (a : ∀ x ∈ S.links, P x) (b : ∀ x ∈ e.links, P x) :
      ∀ x ∈ (S.add e).asEntry.links, P x := fun x hx => (List.mem_append.1 hx).elim (a x) (b x)
  have shs {P : Site.Sheet → Prop} (a : ∀ x ∈ S.sheets, P x) (b : ∀ x ∈ e.sheets, P x) :
      ∀ x ∈ (S.add e).asEntry.sheets, P x := fun x hx => (List.mem_append.1 hx).elim (a x) (b x)
  refine ⟨fresh, ⟨locs (fun x hx p hp => Site.known_of_prefix pre (refs.1 x hx p hp)) refs'.1,
    links (fun k hk => ⟨Site.known_of_prefix pre (refs.2 k hk).1, Site.known_of_prefix pre (refs.2 k hk).2⟩) refs'.2⟩,
    ⟨locs (fun x hx => by rw [same x hx]; exact kl x hx) kl', links (fun k hk => ?_) kk', kc'⟩,
    ⟨shs sheets.1 sheets'.1, locs (fun x hx hk => ?_) sheets'.2⟩,
    ⟨shs figs figs', locs (fun x hx => by rw [same x hx]; exact rates x hx) rates', locs (fun x hx => ?_) timed',
      locs chips chips'⟩,
    ⟨locs caps caps', capw⟩, locs owners owners', cov, reach⟩
  · obtain ⟨ne, ⟨q, hq, join⟩, pos, none'⟩ := kk k hk
    refine ⟨ne, ⟨q, hq, ?_⟩, pos, none'⟩
    unfold Site.Joins at *
    rwa [kind?_add (refs.2 k hk).1, kind?_add (refs.2 k hk).2]
  · simpa [Site.add] using Or.inl (by simpa using sheets.2 x hx hk)
  · have := timed x hx
    split at this
    · obtain ⟨u, hu, pos, eq⟩ := this
      rw [ite_eq_left (by assumption)]
      exact ⟨u, hu, pos, timeUnit_add eq⟩
    · rw [ite_eq_right (by assumption)]
      exact this

theorem checked {log : Registration} (h : Registration.Valid D A c log) : (Site.ofLog log).Checked D A c := by
  induction log using List.reverseRecOn with
  | nil =>
    unfold Site.Checked Site.Entry.Valid Site.Entry.Fresh Site.Entry.Refs Site.Entry.Kinds Site.Entry.Sheets
      Site.Entry.Figures Site.Entry.Rates Site.Entry.Timed Site.Entry.Chips Site.Entry.Capacity Site.Entry.Owners
      Site.Entry.Covered Site.Entry.Reached
    simp [Site.asEntry, Site.add, Site.ids]
  | append_singleton l e ih =>
    obtain ⟨hl, ⟨-, he⟩, -⟩ := Registration.valid_append_singleton.1 h
    rw [Site.ofLog_concat]
    cases e with
    | site _ s => exact checked_add (ih hl) (fun x hx => (hl.parents x hx).1) he
    | information _ _ => simpa [Registration.Entry.added] using ih hl
    | declaration _ _ => simpa [Registration.Entry.added] using ih hl

/-- **What the deployed `RegistrationSound` should say, proved**: a valid log's view holds the registered facts, and the
log is chained. -/
theorem facts {log : Registration} (h : Registration.Valid D A c log) :
    Facts (Registration.view D c log) D A c ∧ Registration.Chained D c log := by
  have whole := checked h
  have once : ((log.items).map Registration.Item.key).Nodup := by
    rcases List.eq_nil_or_concat log with rfl | ⟨l, e, rfl⟩
    · simp [Registration.items]
    · rw [List.concat_eq_append] at h ⊢
      simpa [Registration.items, Registration.Entry.ItemsOnce] using
        (Registration.valid_append_singleton.1 h).2.2.1
  unfold Site.Checked Site.Entry.Valid Site.Entry.Kinds Site.Entry.Sheets Site.Entry.Covered Site.Entry.Reached
    at whole
  rw [empty_add] at whole
  obtain ⟨-, -, -, ⟨known, named⟩, ⟨figures, -⟩, -, -, covered, reached⟩ := whole
  refine ⟨⟨fun x hx hk => ?_, fun hc => ⟨covered hc, fun x hx hk => ?_⟩, ⟨?_, ?_⟩, checked h⟩,
    fun i hi => (h i hi).1.1⟩
  · obtain ⟨k, hk', eq⟩ := List.mem_map.1 (named x hx hk)
    obtain ⟨k, find⟩ : ∃ k, (Site.ofLog log).sheet? D.sheet x = some k :=
      Option.isSome_iff_exists.1 (List.find?_isSome.2 ⟨k, hk', by simp [eq]⟩)
    obtain ⟨a, ha⟩ := Option.isSome_iff_exists.1 (known k (List.mem_of_find?_eq_some find))
    exact ⟨k, find, a, ha, figures k (List.mem_of_find?_eq_some find) a ha⟩
  · obtain ⟨i, hi⟩ : ∃ i, (Site.ofLog log).host? x = some i := by
      have par := (h.parents x hx).2
      rw [hk] at par
      cases hp : x.parent with
      | none => simp [hp, Site.Kind.parents] at par
      | some q =>
        simp only [Site.host?, hp, Option.bind_some]
        split
        · exact ⟨_, rfl⟩
        · simp only [hp, Option.bind_some, Site.Kind.parents, List.mem_cons, List.not_mem_nil, or_false] at par
          have acc := par.resolve_right (by assumption)
          unfold Site.kind? at acc
          split at acc
          · simp at acc
          · obtain ⟨y, hy, kind⟩ := Option.map_eq_some_iff.1 acc
            have par := (h.parents y (List.mem_of_find?_eq_some hy)).2
            rw [kind] at par
            cases hq : y.parent with
            | none => simp [hq, Site.Kind.parents] at par
            | some r => exact ⟨r, by simp [hy, hq]⟩
    exact ⟨i, hi, reached hc x hx hk i hi⟩
  · show (log.theta.map (·.value)).Nodup
    refine List.Nodup.of_map ("theta " ++ ·) ?_
    refine List.Nodup.sublist ?_ once
    unfold Registration.theta
    generalize log.items = is
    induction is with
    | nil => simp
    | cons i is ih =>
      cases i with
      | theta t => exact List.Sublist.cons_cons _ ih
      | builder b => exact List.Sublist.cons _ ih
  · have := h.days_nodup
    simpa [Registration.view, Registration.days, List.map_filterMap] using this

end Facts

/-! ## Core's `RegisteredAtSetup` -/

/-- What an entry's digest hashes. -/
def message (e : Core.Registration.Entry) : ByteArray :=
  e.format.toUTF8.push 0 ++ ((Flock.canon e.toJson).toOption.getD "").toUTF8

/-- What a composite's genesis hashes. -/
def genesisMessage (c : Core.Site.Registration.Composite) : ByteArray :=
  Core.Site.GENESIS.toUTF8.push 0 ++
    ((Flock.canon (Lean.Json.mkObj [("composite", .str c.name)])).toOption.getD "").toUTF8

/-- Two different messages hashed for one of two logs have one SHA-512 digest. -/
def Collides (c : Core.Site.Registration.Composite) (log log' : Log) : Prop :=
  ∃ m ∈ genesisMessage c :: (log ++ log').map message, ∃ m' ∈ genesisMessage c :: (log ++ log').map message,
    m ≠ m' ∧ Flock.Sha512.hash m = Flock.Sha512.hash m'

/-- **A head names one log** (open): two accepted logs with one head are one, or their entries collide. The deployed
text cites it as `Properties.Registration.HeadBinds` and defines it nowhere. `headBinds` proves it from `Encodes`. -/
def HeadBinds : Prop :=
  ∀ (A A' : Core.Site.Registration.Auditor) (c : Core.Site.Registration.Composite) (log log' : Log) (s s' : State),
    accepted A c log = some s → accepted A' c log' = some s' → s.head = s'.head → log = log' ∨ Collides c log log'

/-- **An entry's canonical text determines it** (open), and none is a genesis's. What is missing is that
`Entry.toJson` followed by `Flock.canon` is injective on entries: no theorem reads an entry back from its text
(`Entry.ofJson` is only tested against `Entry.toJson`). -/
def Encodes : Prop :=
  (∀ e e', message e = message e' → e = e') ∧ ∀ c e, genesisMessage c ≠ message e

theorem digest_eq (e : Core.Registration.Entry) : e.digest = Flock.hexOf (Flock.Sha512.hash (message e)) := rfl

theorem genesis_eq (c : Core.Site.Registration.Composite) :
    (State.empty c).head = Flock.hexOf (Flock.Sha512.hash (genesisMessage c)) := rfl

theorem hexOf_inj {a b : ByteArray} (h : Flock.hexOf a = Flock.hexOf b) : a = b :=
  Except.ok.inj ((Flock.Hex.unhex_hexOf a).symm.trans ((congrArg _ h).trans (Flock.Hex.unhex_hexOf b)))

theorem head_add (s : State) (e : Core.Registration.Entry) : (s.add e).head = e.digest := by
  cases e <;> simp only [State.add]

theorem previous_of_pass {A : Core.Site.Registration.Auditor} {c : Core.Site.Registration.Composite} {s : State}
    {e : Core.Registration.Entry} (pass : e.refusal A c s = none) : e.previous = s.head := by
  cases e with
  | site x => exact ((Properties.Site.entryValid _ _ _ _ _ _).1 (Option.map_eq_none_iff.1 pass)).1 |>
      (Properties.Site.regEntry_previous x).symm.trans
  | information q _ =>
    simp only [Core.Registration.Entry.refusal] at pass
    split_ifs at pass with hq
    exact not_not.1 hq
  | declaration q _ =>
    simp only [Core.Registration.Entry.refusal] at pass
    split_ifs at pass with hq
    exact not_not.1 hq

theorem Collides.mono {c : Core.Site.Registration.Composite} {p p' log log' : Log} (h : Collides c p p')
    (sub : p ⊆ log) (sub' : p' ⊆ log') : Collides c log log' := by
  have all : genesisMessage c :: (p ++ p').map message ⊆ genesisMessage c :: (log ++ log').map message :=
    List.cons_subset_cons _ (List.map_subset _ (List.append_subset.2
      ⟨fun _ h => List.mem_append_left _ (sub h), fun _ h => List.mem_append_right _ (sub' h)⟩))
  obtain ⟨m, hm, m', hm', h⟩ := h
  exact ⟨m, all hm, m', all hm', h⟩

/-- **`HeadBinds` from `Encodes`**: walk back from the heads, each entry naming the head before it. -/
theorem headBinds (enc : Encodes) : HeadBinds := by
  intro A A' c log log' s s' ok ok' heads
  replace ok := (ran_of_accepted ok).1
  replace ok' := (ran_of_accepted ok').1
  induction log using List.reverseRecOn generalizing log' s s' with
  | nil =>
    obtain rfl := ran_nil ok
    rcases List.eq_nil_or_concat' log' with rfl | ⟨p', e', rfl⟩
    · exact .inl rfl
    · obtain ⟨t', -, -, rfl⟩ := ran_snoc ok'
      rw [genesis_eq, head_add, digest_eq] at heads
      exact .inr ⟨_, List.mem_cons_self, message e', by simp, enc.2 c e', hexOf_inj heads⟩
  | append_singleton p e ih =>
    obtain ⟨t, ht, pass, rfl⟩ := ran_snoc ok
    rcases List.eq_nil_or_concat' log' with rfl | ⟨p', e', rfl⟩
    · obtain rfl := ran_nil ok'
      rw [genesis_eq, head_add, digest_eq] at heads
      exact .inr ⟨message e, by simp, _, List.mem_cons_self, (enc.2 c e).symm, hexOf_inj heads⟩
    · obtain ⟨t', ht', pass', rfl⟩ := ran_snoc ok'
      rw [head_add, head_add, digest_eq, digest_eq] at heads
      by_cases same : message e = message e'
      · obtain rfl := enc.1 _ _ same
        rcases ih _ _ _ ((previous_of_pass pass).symm.trans (previous_of_pass pass')) ht ht' with rfl | h
        · exact .inl rfl
        · exact .inr (h.mono (List.subset_append_left _ _) (List.subset_append_left _ _))
      · exact .inr ⟨message e, by simp, message e', by simp, same, hexOf_inj heads⟩

/-- **Core's `RegisteredAtSetup`** for a family of runs, each with an accepted log, where setup is the log's head: the
registered values are fixed by the head, and each run's references read them. It takes `HeadBinds`, that no two of the
runs' logs collide, and that each run's registered gates hold their entries (`reads`: Policy's `roots` and openings). -/
theorem registeredAtSetup (binds : HeadBinds) {W : Type} {Gate : W → Type} {A : Core.Site.Registration.Auditor}
    {c : Core.Site.Registration.Composite} {log : W → Log} {s : W → State} {one : W → Prop}
    (ok : ∀ w, accepted A c (log w) = some (s w)) (clean : ∀ u v, ¬ Collides c (log u) (log v))
    {ref : ∀ w, Gate w → Option String} {values : ∀ w, Gate w → Option Core.Registration.Theta}
    (reads : ∀ w, one w → Security.Registered (s w).view.value? (ref w) (values w)) :
    Security.RegisteredAtSetup (fun w => (s w).head) (fun w => (s w).view.value?) one ref values := by
  refine ⟨fun u v same => ?_, reads⟩
  have one := (binds _ _ _ _ _ _ _ (ok u) (ok v) same).resolve_right (clean u v)
  have : s u = s v := Option.some.inj ((ok u).symm.trans (one ▸ ok v))
  simp only [this]

/-! ## Policy's docket and the log -/

/-- **The docket registers what the log does** (open): each value the docket's first record registers is one of the
log's θ entries, under the same root. Policy reads θ's provenance from docket records (`verity/registration/v1`, `v2`);
the registration check validates a log of `site`, `information` and `declaration` entries. No deployed check compares
the two, so a run can pass both on different registered values. -/
def DocketLogged (docket : Array Lean.Json) (v : Core.Registration.View) : Prop :=
  ∀ V R, Policy.Registers docket[0]! V R → ∃ t ∈ v.theta, t.value = V ∧ t.root = R

/-- **Where the docket is the log's, every gate Policy takes as registered lies under a root of the accepted log.** -/
theorem roots_logged {p : InferenceOnlyVerifier.Protocol.Params} {c : InferenceOnlyVerifier.Protocol.Commitment}
    {e : InferenceOnlyVerifier.Protocol.Evidence} {d : RegisteredCircuit} {v : Core.Registration.View}
    (ok : Policy.accepts p c e = true) (decl : Policy.Declares p e d) (logged : DocketLogged (p.log.push c.record) v) :
    ∃ P run ps, ∀ g ∈ d.θ, ∃ R, Policy.RootOf P run ps g R ∧ ∃ t ∈ v.theta, t.root = R := by
  obtain ⟨P, run, ps, -, all⟩ := Policy.roots ok decl
  refine ⟨P, run, ps, fun g hg => ?_⟩
  obtain ⟨R, root, V, first⟩ := all g hg
  obtain ⟨t, ht, -, eq⟩ := logged V R first
  exact ⟨R, root, t, ht, eq⟩

end Verity.Constructions.Registration
