import Definitions.Registration.Guarantees
import Proofs.Core.Site

/-!
# What an accepted registration log establishes

The relation is the model's, `Registration.Valid` with `Registration.Complete`. `Facts` is what theorems read of a valid log: the deployed `View.Holds` with one conjunct weakened to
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
host a memory attester reaches. -/
def Covered (v : View) (c : Composite) : Prop :=
  c = .onsite →
    (∀ k ∈ v.site.links, v.site.Boundary k → v.site.Certified k ∨ k.unmediated.isSome) ∧
    ∀ x ∈ v.site.locs, x.kind = .memory → ∃ h, v.site.host? x = some h ∧ h ∈ v.site.reached

/-- **The registered facts a valid log gives**: `View.Holds` with `Covered` for `View.Onsite`. -/
def Facts (v : View) (D : Digests) (A : Auditor) (c : Composite) : Prop :=
  v.Devices D A ∧ Covered v c ∧ v.Once ∧ v.site.Checked D A c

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

end Verity.Constructions.Registration
