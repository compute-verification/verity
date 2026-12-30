module

public import Proofs.Constructions.Registration.Sound

/-!
# A log that satisfies the relation is accepted
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.Registration

open Core.Registration (Log State)
open Properties.Site (auditor)
open Core.Site.Registration (sha512)

variable {compiler : String → Compiler} {D : Registration.Digests} {A : Core.Site.Registration.Auditor}
  {c : Core.Site.Registration.Composite}

/-- The log registers no configuration, the one item the check always refuses and the model lacks. -/
def Modelled (log : Log) : Prop := ∀ e ∈ log, Clean e

theorem ran {log : Log} (names : Names compiler D log) (modelled : Modelled log)
    (valid : Registration.Valid D (auditor A) c (denote compiler log)) : ∃ s, Ran A c log s := by
  induction log using List.reverseRecOn with
  | nil => exact ⟨_, rfl⟩
  | append_singleton p e ih =>
    have names' : Names compiler D p :=
      ⟨names.sheet, names.genesis, fun e he => names.entry e (List.mem_append_left _ he)⟩
    obtain ⟨s, hs⟩ := ih names' (fun e he => modelled e (List.mem_append_left _ he))
      (valid.of_prefix (by simp [denote]))
    have pass := ((folded names' hs).pass_iff names.sheet e).2 ⟨modelled e (by simp), by simpa [denote] using valid⟩
    exact ⟨s.add e, ran_snoc.2 ⟨s, hs, pass, rfl⟩⟩

/-- **Completeness**: a log with no configuration item that satisfies the relation, under digests that name it as the
check does, is accepted. -/
theorem complete {log : Log} (names : Names compiler D log) (modelled : Modelled log)
    (h : Holds D (auditor A) c (denote compiler log)) : ∃ s, accepted A c log = some s := by
  obtain ⟨s, hs⟩ := ran names modelled h.1
  exact ⟨s, accepted_iff.2 ⟨hs, (complete_congr names.sheet).1 ((folded names hs).site ▸ h.2)⟩⟩

end Verity.Constructions.Registration
