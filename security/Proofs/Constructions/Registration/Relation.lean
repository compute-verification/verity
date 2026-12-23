import Definitions.Registration.Guarantees
import Proofs.Core.Site
import security.Definitions.Protocols.Registration

/-!
# What an accepted registration log establishes

The model's relation is `Registration.Valid` with `Registration.Complete`; Core's is `Security.RegisteredAtSetup`. Both
are imported. `Facts` is what theorems read of a valid log: the deployed `View.Holds` with one conjunct weakened to
what the Site's coverage rule gives, that an onsite boundary link is certified *or states why no certifier splits it*.
The deployed `RegistrationSound` drops the second case, and is false (`not_registrationSound`).
-/

set_option autoImplicit false

namespace Verity.Constructions.Registration

open Verity.Registration (Digests Auditor Composite View)

/-- **The relation**: the log is valid entry by entry, and its Site complete against the auditor's figures. -/
def Holds (D : Digests) (A : Auditor) (c : Composite) (log : Registration) : Prop :=
  Registration.Valid D A c log ∧ Registration.Complete D A (Site.ofLog log)

/-- Every onsite boundary link is certified or states why no certifier splits it, and every onsite memory leaf is in a
host a memory challenger reaches. -/
def Covered (v : View) (c : Composite) : Prop :=
  c = .onsite →
    (∀ k ∈ v.site.links, v.site.Boundary k → v.site.Certified k ∨ k.unmediated.isSome) ∧
    ∀ x ∈ v.site.locs, x.kind = .memory → ∃ h, v.site.host? x = some h ∧ h ∈ v.site.reached

/-- **The registered facts a valid log gives**: `View.Holds` with `Covered` for `View.Onsite`. -/
def Facts (v : View) (D : Digests) (A : Auditor) (c : Composite) : Prop :=
  v.Devices D A ∧ Covered v c ∧ v.Once ∧ v.site.Checked D A c

/-- **How `Facts` differs from the deployed `View.Holds`**: by exactly the unmediated boundary links of an onsite
Site, each of which `View.Holds` asks to be certified. -/
theorem holds_iff_facts (v : View) (D : Digests) (A : Auditor) (c : Composite) :
    v.Holds D A c ↔ Facts v D A c ∧
      (c = .onsite → ∀ k ∈ v.site.links, v.site.Boundary k → k.unmediated.isSome → v.site.Certified k) := by
  constructor
  · rintro ⟨h, on, once, checked⟩
    exact ⟨⟨h, fun hc => ⟨fun k hk b => .inl ((on hc).1 k hk b), (on hc).2⟩, once, checked⟩,
      fun hc k hk b _ => (on hc).1 k hk b⟩
  · rintro ⟨⟨h, on, once, checked⟩, all⟩
    exact ⟨h, fun hc => ⟨fun k hk b => ((on hc).1 k hk b).elim id (all hc k hk b), (on hc).2⟩, once, checked⟩

/-- An onsite log of one host, whose uplink states that no certifier splits it. -/
def unmediatedLog : Registration := [.site "genesis" {
  locs := [{ id := "dc", kind := .site, timeUnit := some 1 },
    { id := "h0", kind := .host, parent := some "dc", chip := some 1 }]
  links := [{ id := "uplink", ends := ("h0", Site.outside), β := some 1, latency := 1, unmediated := some "none" }] }]

/-- An auditor whose one figure is the host's. -/
def hostAuditor : Auditor where
  sheet _ := none
  tolerance := ⟨0⟩
  key _ := none
  hosts := [("h0", { chip := 1 })]

/-- **The deployed `RegistrationSound` is false**: `unmediatedLog` is valid, and its boundary link is not certified. -/
theorem not_registrationSound : ¬ Guarantees.RegistrationSound := fun sound => by
  have h := (sound Registration.Example.digests hostAuditor .onsite unmediatedLog (by decide +kernel)).1.2.1 rfl
  exact absurd (h.1 _ List.mem_cons_self (by decide +kernel)) (by decide +kernel)

/-! ## A valid log holds the facts -/

variable {D : Registration.Digests} {A : Registration.Auditor} {c : Registration.Composite}

theorem items_once {log : Registration} (h : Registration.Valid D A c log) :
    (log.items.map Registration.Item.key).Nodup := by
  rcases List.eq_nil_or_concat' log with rfl | ⟨l, e, rfl⟩
  · simp [Registration.items]
  · simpa [Registration.items, Registration.Entry.ItemsOnce] using
      (Registration.valid_append_singleton.1 h).2.2.1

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
  have locs {P : Site.Loc → Prop} (a : ∀ x ∈ S.locs, P x) (b : ∀ x ∈ e.locs, P x) := List.forall_mem_append.2 ⟨a, b⟩
  have links {P : Site.Link → Prop} (a : ∀ x ∈ S.links, P x) (b : ∀ x ∈ e.links, P x) := List.forall_mem_append.2 ⟨a, b⟩
  have shs {P : Site.Sheet → Prop} (a : ∀ x ∈ S.sheets, P x) (b : ∀ x ∈ e.sheets, P x) := List.forall_mem_append.2 ⟨a, b⟩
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
    refine List.Nodup.sublist ?_ (items_once h)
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

end Verity.Constructions.Registration
