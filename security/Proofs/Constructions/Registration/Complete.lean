import Proofs.Constructions.Registration.Sound

/-!
# A log that satisfies the relation is accepted
-/

set_option autoImplicit false

namespace Verity.Constructions.Registration

open Core.Registration (Log State)
open Properties.Site (auditor)
open Core.Site.Registration (sha512)

variable {compiler : String → Compiler} {D : Registration.Digests} {A : Core.Site.Registration.Auditor}
  {c : Core.Site.Registration.Composite}

/-- The log registers no configuration, the one item the check always refuses and the model lacks. -/
def Modelled (log : Log) : Prop :=
  ∀ q items, Core.Registration.Entry.information q items ∈ log → ∀ d, Core.Registration.Item.configuration d ∉ items

theorem Folded.pass {p : Log} {s : State} {e : Core.Registration.Entry} (h : Folded compiler D A c p s)
    (names : Names compiler D (p ++ [e])) (modelled : Modelled (p ++ [e]))
    (valid : Registration.Valid D (auditor A) c (denote compiler (p ++ [e]))) : e.refusal A c s = none := by
  have den : denote compiler (p ++ [e]) = denote compiler p ++ [entryOf compiler e] := by simp [denote]
  rw [den, Registration.valid_append_singleton, ← h.site, ← h.head] at valid
  obtain ⟨-, v, items, day⟩ := valid
  cases e with
  | site x => exact Option.map_eq_none_iff.2 ((Properties.Site.entryValid _ _ _ _ _ _).2 (valid_congr names.sheet v))
  | information q is =>
    have conf : ¬ is.any (fun | .configuration _ => true | _ => false) = true := fun bad => by
      obtain ⟨i, hi, hd⟩ := List.any_eq_true.1 bad
      cases i with
      | configuration d => exact modelled q is (by simp) d hi
      | _ => simp at hd
    have known : ∀ i ∈ s.items ++ is, (item? compiler i).map Registration.Item.key = some i.key := fun i hi => by
      rcases List.mem_append.1 hi with hi | hi
      · exact h.known i hi
      · cases i with
        | configuration d => exact absurd hi (modelled q is (by simp) d)
        | theta t => rfl
        | builder b => rfl
    have once : ((s.items ++ is).map Core.Registration.Item.key).Nodup := by
      rw [← keys_eq known, List.filterMap_append, h.items]
      exact items
    simp only [Core.Registration.Entry.refusal]
    split_ifs with prev bad
    · exact absurd v.1 prev
    · exact (conf bad).elim
    · rfl
    · exact absurd ((nodup_iff _).2 once) (by assumption)
  | declaration q d =>
    have new : ¬ s.declared.any (·.day == d.day) = true := fun bad => by
      obtain ⟨x, hx, eq⟩ := List.any_eq_true.1 bad
      refine day (declaredOf d) rfl ?_
      rw [Registration.days, ← List.map_filterMap, ← h.declared]
      exact List.mem_map.2 ⟨_, List.mem_map_of_mem hx, beq_iff_eq.1 eq⟩
    simp only [Core.Registration.Entry.refusal]
    split_ifs with prev
    · exact absurd v.1 prev
    · rfl

theorem ran {log : Log} (names : Names compiler D log) (modelled : Modelled log)
    (valid : Registration.Valid D (auditor A) c (denote compiler log)) : ∃ s, Ran A c log s := by
  induction log using List.reverseRecOn with
  | nil => exact ⟨_, rfl⟩
  | append_singleton p e ih =>
    have names' : Names compiler D p :=
      ⟨names.sheet, names.genesis, fun e he => names.entry e (List.mem_append_left _ he)⟩
    obtain ⟨s, hs⟩ := ih names' (fun q is h => modelled q is (List.mem_append_left _ h))
      (valid.of_prefix (by simp [denote]))
    have pass := (folded names' hs).pass names modelled valid
    refine ⟨s.add e, ?_⟩
    unfold Ran at *
    simp [List.foldlM_append, hs, pass, bind, Except.bind, pure, Except.pure]

/-- **Completeness**: a log with no configuration item that satisfies the relation, under digests that name it as the
check does, is accepted. -/
theorem complete {log : Log} (names : Names compiler D log) (modelled : Modelled log)
    (h : Holds D (auditor A) c (denote compiler log)) : ∃ s, accepted A c log = some s := by
  obtain ⟨s, hs⟩ := ran names modelled h.1
  have full := h.2
  rw [← (folded names hs).site] at full
  have full : Core.Site.Registration.Complete sha512 A s.site := by
    rw [← Properties.Site.complete_iff]
    revert full
    unfold Registration.Complete
    rw [names.sheet]
    exact id
  have run : Core.Registration.check A c log = (Except.ok s >>= fun s =>
      if Core.Site.Registration.Complete sha512 A s.site then pure s else .error (s.entries, .site .inventory)) :=
    congrArg (· >>= _) hs
  refine ⟨s, ?_⟩
  rw [accepted, run]
  simp [full, bind, Except.bind, pure, Except.pure, Except.toOption]

end Verity.Constructions.Registration
