import Proofs.Flock.Argument.Statement.Tabled
import Proofs.Flock.Argument.Statement.Premises

/-!
# An accepted run's statement has no shared rows

`Plain.setup` accepts a public file with shared rows; `Plain.verify` refuses it after the session's checks
(`ProvedScope.circuitRules`). So the statement of a setting some record is accepted for has none.
-/

set_option autoImplicit false

namespace FlockArgument

open Flock FlockSoundness FlockSoundness.Discharge

/-- `ProvedScope.checkOf` accepts no public file with shared rows where the verifier holds no registered reads. -/
theorem unshared_of_check {parsed : V Circuit} {tags : Tags} {zk own : Bool} {pf : ByteArray} {count : ℕ}
    (h : ProvedScope.checkOf parsed tags zk pf count own false = .ok ()) :
    ∃ c pop, parsed = .ok c ∧ ProvedScope.publicOf tags c pf = .ok pop ∧ pop.tables = none := by
  unfold ProvedScope.checkOf at h
  split at h
  · cases h
  split at h
  · cases h
  rename_i c
  split at h
  · cases h
  rename_i pop loaded
  refine ⟨c, pop, rfl, loaded, ?_⟩
  unfold ProvedScope.circuitRules at h
  split at h
  · cases h
  · rename_i none
    simpa [ProvedScope.sharedRowsOk] using none

/-- `Plain.verify`'s accept holds the scope check's. -/
theorem check_of_verify {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {record : String}
    {proofs : Array ByteArray} (h : Verity.Flock.Plain.verify p sample record proofs = .ok ()) :
    ProvedScope.checkOf (ProvedScope.circuitOf p.files.tags p.files.circuitFile p.files.tables) p.files.tags false
      p.files.publicFile p.files.count false false = .ok () := by
  unfold Verity.Flock.Plain.verify at h
  dsimp only at h
  split at h
  case isFalse => cases h
  obtain ⟨_, -, h⟩ := except_bind_ok h
  obtain ⟨_, -, h⟩ := except_bind_ok h
  unfold Refusals.after at h
  obtain ⟨_, scope, -⟩ := except_bind_ok h
  exact scope

/-- A sampled statement has shared rows only when its population has. -/
theorem drawn_unshared {c : Circuit} {pub pub' : Public} {d : Lean.Json} (h : HmRow.drawn c pub d = .ok pub')
    (ht : pub.tables = none) : pub'.tables = none := by
  unfold HmRow.drawn at h
  dsimp only at h
  simp only [Refine.throw_bind'] at h
  repeat' walk_step
  all_goals
    simp only [pure, Except.pure, Except.ok.injEq] at h
    subst h
    simp [ht]

/-- **The statement of an accepted run has no shared rows**: where `Plain.verify` accepts some record and proofs
for a profile's sample, the statement `Plain.setup` returns for it has none. -/
theorem unshared_of_verify {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {spec : SessionSpec} {t : Stmt}
    {record : String} {proofs : Array ByteArray} (tags : PlainTags p.files.tags) (count : p.files.count ≤ 1)
    (setup : Verity.Flock.Plain.setup p sample = .ok (spec, t))
    (accepted : Verity.Flock.Plain.verify p sample record proofs = .ok ()) : t.pub.tables = none := by
  have hs := (setupHidden_of_plain tags.hidden tags.hm96 count setup).1
  obtain ⟨c, pop, parsed, loaded, none⟩ := unshared_of_check (check_of_verify accepted)
  rw [ProvedScope.circuitOf_hidden tags.hidden, (Hidden.setupHidden_spec hs).parse] at parsed
  obtain rfl := Except.ok.inj parsed
  obtain ⟨pop', loaded', drawn⟩ := HiddenExec.setupHidden_sampled hs
  unfold ProvedScope.publicOf at loaded
  rw [ite_eq_left tags.hidden, loaded'] at loaded
  obtain rfl := Except.ok.inj loaded
  exact drawn_unshared drawn none

end FlockArgument
