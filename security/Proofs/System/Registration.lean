module

public import Definitions.System.Registration
public import Proofs.Core.Site
public import Proofs.System.Accounting.Network.Count
import all Init.Data.Repr
import all Init.Data.ToString.Basic

/-!
# Registration: the proofs

`RegistrationCovered`: a link of a log the check accepts joins two kinds a link may join (`Site.Kind.links`), at
the entry that registers it and so at the whole log, since a later entry changes no registered id's kind
(`kind?_mono`); and the log's last site entry is checked for coverage against every link (`checked`). Two hosts, or
a network attester and the outside, are on one side of the developer's boundary; a host and the outside are joined
by no mediated link on site, since no network attester is at an end of one (`not_joins_host_outside`); and the
other two have an auditor's device at an end. `RegistrationEnters` is `CoveredCount` at that coverage.

The statement's premises hold at the example's onsite log, whose uplink crosses the developer's boundary to the
network attester (`RegistrationCovered_honest`). Its conclusion fails at the example's remote log, which the remote
check accepts with no device on the uplink, and at an onsite log with a boundary link that is not mediated
(`RegistrationCovered_nontrivial`).
-/

@[expose] public section

namespace Slowdown.SecurityProofs

open Verity Verity.Site ResourceAccounting Slowdown.Security

theorem mem_boundary {L E : Type*} [Fintype E] (ends : E → L × L) (X : Finset L) (e : E) :
    e ∈ boundary ends X ↔ ((ends e).1 ∈ X ↔ (ends e).2 ∉ X) := by
  classical
  unfold boundary
  rw [Finset.mem_filter]
  exact ⟨fun h => h.2, fun h => ⟨Finset.mem_univ e, h⟩⟩

/-- A location is covered where every link across its boundary has an end at an attester's leaf. -/
theorem covered_of_forall {L E : Type*} [Fintype E] (ends : E → L × L) (β : E → ℕ) (cert X : Finset L)
    (h : ∀ e ∈ boundary ends X, (ends e).1 ∈ cert ∨ (ends e).2 ∈ cert) : Covered ends β cert X := by
  classical
  unfold Covered uncertifiedLinkCapacity
  refine Finset.sum_eq_zero fun e he => ?_
  rw [Finset.mem_filter] at he
  rcases h e he.1 with h | h
  · exact absurd h he.2.1
  · exact absurd h he.2.2

/-- A location is not covered where a link of some capacity crosses its boundary with no end at an attester's leaf. -/
theorem not_covered_of_mem {L E : Type*} [Fintype E] (ends : E → L × L) (β : E → ℕ) (cert X : Finset L) (e : E)
    (he : e ∈ boundary ends X) (h1 : (ends e).1 ∉ cert) (h2 : (ends e).2 ∉ cert) (hβ : β e ≠ 0) :
    ¬ Covered ends β cert X := by
  classical
  unfold Covered uncertifiedLinkCapacity
  intro h
  exact hβ (Finset.sum_eq_zero_iff.1 h e (Finset.mem_filter.2 ⟨he, h1, h2⟩))

/-- An id of a registered kind is a registered location's. -/
theorem mem_ids_of_kind? (S : Site) {i : String} {k : Kind} (h : S.kind? i = some k) (hk : k ≠ .outside) :
    i ∈ (S.locs.map (·.id)).toFinset := by
  unfold Site.kind? at h
  split_ifs at h with ho
  · exact absurd (Option.some.inj h).symm hk
  · obtain ⟨x, hx, -⟩ := Option.map_eq_some_iff.1 h
    have hid : x.id = i := by simpa using List.find?_some hx
    exact List.mem_toFinset.2 (List.mem_map.2 ⟨x, List.mem_of_find?_eq_some hx, hid⟩)

theorem mem_developer (S : Site) {i : String} :
    i ∈ S.developer ↔ S.kind? i = some .host ∨ S.kind? i = some .accelerator ∨ S.kind? i = some .memory := by
  unfold Site.developer
  rw [Finset.mem_filter, and_iff_right_iff_imp]
  rintro (h | h | h) <;> exact mem_ids_of_kind? S h (by decide)

theorem mem_auditors (S : Site) {i : String} :
    i ∈ S.auditors ↔ S.kind? i = some .certifier ∨ S.kind? i = some .challenger := by
  unfold Site.auditors
  rw [Finset.mem_filter, and_iff_right_iff_imp]
  rintro (h | h) <;> exact mem_ids_of_kind? S h (by decide)

/-- Where every boundary link is certified or says why not, and none says why not, no link joins a host and the
outside. -/
theorem not_joins_host_outside (S : Site)
    (hcov : ∀ k ∈ S.links, S.Boundary k → S.Certified k ∨ k.unmediated.isSome) (hmed : S.Mediated) {k : Link}
    (hk : k ∈ S.links) : ¬ S.Joins k .host .outside := by
  intro hj
  rcases hcov k hk (Or.inl hj) with hc | hu
  · unfold Site.Joins at hj
    unfold Site.Certified at hc
    rcases hj with h | h <;> rcases hc with hc | hc <;> simp_all
  · rw [hmed k hk (Or.inl hj)] at hu
    exact absurd hu (by simp)

/-- Of two kinds a link may join, not a host and the outside, with one on the developer's side and the other not,
one is an auditor's device. -/
theorem auditor_of_kinds (a b : Kind) (hl : (a, b) ∈ Kind.links ∨ (b, a) ∈ Kind.links)
    (hno : ¬((some a, some b) = (some Kind.host, some Kind.outside) ∨
      (some a, some b) = (some Kind.outside, some Kind.host)))
    (hb : (some a = some Kind.host ∨ some a = some Kind.accelerator ∨ some a = some Kind.memory) ↔
      ¬(some b = some Kind.host ∨ some b = some Kind.accelerator ∨ some b = some Kind.memory)) :
    (some a = some Kind.certifier ∨ some a = some Kind.challenger) ∨
      (some b = some Kind.certifier ∨ some b = some Kind.challenger) := by
  cases a <;> cases b <;> simp [Kind.links] at hl hno hb ⊢

/-- A hardware description whose links each join two kinds a link may join, with every boundary link certified or
saying why not and none saying why not, has an auditor's device at an end of every link across the boundary of the
developer's leaves. -/
theorem covered_of_links (S : Site) (β : Fin S.links.length → ℕ)
    (hkinds : ∀ k ∈ S.links, ∃ p ∈ Kind.links, S.Joins k p.1 p.2)
    (hcov : ∀ k ∈ S.links, S.Boundary k → S.Certified k ∨ k.unmediated.isSome) (hmed : S.Mediated) :
    Covered S.linkEnds β S.auditors S.developer := by
  refine covered_of_forall _ _ _ _ fun e he => ?_
  have hmem : S.links[e] ∈ S.links := List.getElem_mem e.isLt
  obtain ⟨p, hp, hj⟩ := hkinds S.links[e] hmem
  have hb : (S.links[e].ends.1 ∈ S.developer ↔ S.links[e].ends.2 ∉ S.developer) := (mem_boundary _ _ e).1 he
  have hno := not_joins_host_outside S hcov hmed hmem
  rw [mem_developer, mem_developer] at hb
  change S.links[e].ends.1 ∈ S.auditors ∨ S.links[e].ends.2 ∈ S.auditors
  rw [mem_auditors, mem_auditors]
  unfold Site.Joins at hj hno
  rcases hj with h | h
  · obtain ⟨h1, h2⟩ := Prod.mk.inj h
    rw [h1, h2] at hb hno ⊢
    exact auditor_of_kinds p.1 p.2 (Or.inl hp) hno hb
  · obtain ⟨h1, h2⟩ := Prod.mk.inj h
    rw [h1, h2] at hb hno ⊢
    exact auditor_of_kinds p.2 p.1 (Or.inr hp) hno hb

/-- An entry that adds locations changes no registered id's kind. -/
theorem kind?_mono (S : Site) (e : Site.Entry) {i : String} {k : Kind} (h : S.kind? i = some k) :
    (S.add e).kind? i = some k := by
  unfold Site.kind? at h ⊢
  split_ifs at h ⊢ with ho
  · exact h
  · obtain ⟨x, hx, hk⟩ := Option.map_eq_some_iff.1 h
    unfold Site.loc? at hx ⊢
    simp [Site.add, List.find?_append, hx, hk]

theorem joins_mono (S : Site) (e : Site.Entry) {k : Link} {a b : Kind} (h : S.Joins k a b) :
    (S.add e).Joins k a b := by
  unfold Site.Joins at h ⊢
  rcases h with h | h
  · exact Or.inl (Prod.ext (kind?_mono S e (Prod.mk.inj h).1) (kind?_mono S e (Prod.mk.inj h).2))
  · exact Or.inr (Prod.ext (kind?_mono S e (Prod.mk.inj h).1) (kind?_mono S e (Prod.mk.inj h).2))

theorem ofLog_concat (pre : Registration) (e : Registration.Entry) :
    Site.ofLog (pre ++ [e]) = (Site.ofLog pre).add e.added := by
  simp [Site.ofLog, Site.add]

/-- The log before a valid log's last entry is valid, and the last entry passes its kind's checks against it. -/
theorem valid_concat {D : Registration.Digests} {A : Registration.Auditor} {c : Registration.Composite}
    {pre : Registration} {e : Registration.Entry} (h : Registration.Valid D A c (pre ++ [e])) :
    Registration.Valid D A c pre ∧ e.Checks D A c (Site.ofLog pre) := by
  refine ⟨fun i hi => ?_, ?_⟩
  · have := h i (by simp; omega)
    rwa [List.getElem_append_left hi, List.take_append_of_le_length hi.le] at this
  · have := (h pre.length (by simp)).1.2
    rwa [List.getElem_concat_length rfl, List.take_left] at this

/-- **What the check holds of the whole log**: each link of a log the check accepts joins two kinds a link may
join, and on site each boundary link is certified or says why not. -/
theorem checked (D : Registration.Digests) (A : Registration.Auditor) (log : Registration)
    (h : Registration.Valid D A Registration.Composite.onsite log) :
    (∀ k ∈ (Site.ofLog log).links, ∃ p ∈ Kind.links, (Site.ofLog log).Joins k p.1 p.2) ∧
      ∀ k ∈ (Site.ofLog log).links, (Site.ofLog log).Boundary k →
        (Site.ofLog log).Certified k ∨ k.unmediated.isSome := by
  induction log using List.reverseRecOn with
  | nil => exact ⟨fun k hk => absurd hk (by simp [Site.ofLog]), fun k hk => absurd hk (by simp [Site.ofLog])⟩
  | append_singleton pre e ih =>
    obtain ⟨hpre, he⟩ := valid_concat h
    obtain ⟨ihk, ihc⟩ := ih hpre
    rw [ofLog_concat]
    cases e with
    | site p s =>
      obtain ⟨-, -, hkinds, -, -, -, -, hcov, -⟩ := he
      refine ⟨fun k hk => ?_, hcov rfl⟩
      rcases List.mem_append.1 hk with hk | hk
      · obtain ⟨q, hq, hj⟩ := ihk k hk
        exact ⟨q, hq, joins_mono _ _ hj⟩
      · exact (hkinds.2.1 k hk).2.1
    | information p x =>
      have hS : (Site.ofLog pre).add (Registration.Entry.information p x).added = Site.ofLog pre := by
        simp [Site.add, Registration.Entry.added]
      rw [hS]
      exact ⟨ihk, ihc⟩
    | declaration p x =>
      have hS : (Site.ofLog pre).add (Registration.Entry.declaration p x).added = Site.ofLog pre := by
        simp [Site.add, Registration.Entry.added]
      rw [hS]
      exact ⟨ihk, ihc⟩

theorem RegistrationCovered : Guarantees.RegistrationCovered := by
  intro D A log β h hmed
  exact covered_of_links _ β (checked D A log h).1 (checked D A log h).2 hmed

/-- A verdict that holds only of a hardware covered at each server enforces registration's set. -/
theorem registration_enforces {L E : Type*} [Fintype E] [DecidableEq L] {α : Type}
    (I : Interaction α (Computation L E)) (F : Frame L) (hw : Hardware L E) (cert : Finset L)
    (registered : α → Prop) (h : ∀ a, registered a → ∀ i, Covered hw.ends hw.β cert (F.server i)) :
    (registration F hw cert registered).Enforces I := by
  intro P
  change Sound (I.run P) registered (fun a => I.circuit P a ∈ EntersAttested F hw cert) 0
  exact Verity.sound_of_imp _ fun a ha hM i j => CoveredCount F hw cert i j _ (h a ha i) hM

theorem RegistrationEnters : Guarantees.RegistrationEnters := by
  intro α D A log t cuts I hw hends
  refine registration_enforces I _ hw _ _ fun _ ha _ => ?_
  rw [hends]
  exact RegistrationCovered D A log hw.β ha.1 ha.2

open Verity.Registration.Example in
/-- **`RegistrationCovered`'s honest lemma**: the example's onsite log passes the check, none of its boundary links
says why no network attester splits it, and a link crosses the boundary of the developer's leaves, the host's
uplink, with the network attester at its other end. -/
theorem RegistrationCovered_honest :
    Registration.Valid digests auditor .onsite [onsite] ∧ (Site.ofLog [onsite]).Mediated ∧
      ∃ e, e ∈ boundary (Site.ofLog [onsite]).linkEnds (Site.ofLog [onsite]).developer ∧
        ((Site.ofLog [onsite]).linkEnds e).2 ∈ (Site.ofLog [onsite]).auditors := by
  refine ⟨onsite_valid, ?_, ⟨0, by decide +kernel⟩, ?_, ?_⟩
  · intro k hk _
    revert k
    decide +kernel
  · rw [mem_boundary]
    decide +kernel
  · decide +kernel

open Verity.Registration.Example in
/-- The example's onsite log, then a link from its host to the outside that says why no network attester splits
it. -/
def unmediatedLog : Registration :=
  [onsite,
    next [] [{ id := "u9", ends := ("node0", outside), β := none, latency := 1, unmediated := some "no line rate" }]]

open Verity.Registration.Example in
/-- **`RegistrationCovered`'s nontrivial lemma**: its conclusion fails without either premise. The example's remote
log passes the remote check, which asks for no device, and `unmediatedLog` passes the check on site with a boundary
link that is not mediated. In each a link joins the host and the outside with no auditor's device at an end, so at
one bit a link the developer's leaves are not covered. -/
theorem RegistrationCovered_nontrivial :
    (Registration.Valid digests auditor .remote [remote] ∧
      ¬ Covered (Site.ofLog [remote]).linkEnds (fun _ => 1) (Site.ofLog [remote]).auditors
        (Site.ofLog [remote]).developer) ∧
      Registration.Valid digests auditor .onsite unmediatedLog ∧
        ¬ Covered (Site.ofLog unmediatedLog).linkEnds (fun _ => 1) (Site.ofLog unmediatedLog).auditors
          (Site.ofLog unmediatedLog).developer := by
  refine ⟨⟨remote_valid, not_covered_of_mem _ _ _ _ ⟨0, by decide +kernel⟩ ?_ ?_ ?_ one_ne_zero⟩, by decide +kernel,
    not_covered_of_mem _ _ _ _ ⟨3, by decide +kernel⟩ ?_ ?_ ?_ one_ne_zero⟩
  all_goals first
    | (rw [mem_boundary]; decide +kernel)
    | decide +kernel

end Slowdown.SecurityProofs
