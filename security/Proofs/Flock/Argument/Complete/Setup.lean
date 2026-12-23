import Proofs.Flock.Argument.Statement.Plain
import Proofs.Flock.Soundness.Discharge.HiddenExec.Accepts

/-!
# The setting's setup and the deployed setup

`Plain.setup` builds the session and the statement a setting runs on; the deployed verifier builds its own with
`Stmt.setupTables`. They return the same session and the same one table when the deployed setup is given the
profile's files, the keyed coin tree of the profile's one table, and the sample, rebuilt (`plain_setup_eq`).

`plain_setupTables`: the setting's setup is itself an accept of that function, at no work table, strata or closure.

The coins are a condition, not a convention: a statement keeps the coin tree its setup was given, and the session's
`Hello` names it. A deployed setup at the committed seed (`Coins.seed`) therefore returns another session than the
setting's.
-/

set_option autoImplicit false

namespace FlockArgument

open Flock
open Lean (Json)

variable {p : Verity.Flock.Plain.Profile} {sample : Json} {spec spec' : SessionSpec} {t : Stmt} {sts : Array Stmt}

/-- **The deployed setup at the setting's inputs returns the setting's session and table**, for tags with hidden
outputs and `hm96` rows and one table: at the profile's files, the keyed coin tree of its table and the sample,
rebuilt, whatever the work table, strata and closure. -/
theorem plain_setup_eq (hh : p.files.tags.hiddenOutputs = true) (hm : p.files.tags.hm96Rows = true)
    (hc : p.files.count ≤ 1) (h : Verity.Flock.Plain.setup p sample = .ok (spec, t))
    {work : Option (ℕ × Array (String × ℕ × ℕ))} {stratified : Option ℕ} {closure : Option (Std.HashMap ℕ (Array ℕ))}
    (h' : Stmt.setupTables p.files.tags p.files.circuitFile p.files.publicFile
      (.tree (Zk.coinSpec #[p.files.tags.table])) p.files.count p.files.tables (some (norm sample)) p.files.partition
      p.files.program work stratified closure = .ok (spec', sts)) :
    spec' = spec ∧ sts = #[t] := by
  obtain ⟨hst, rfl⟩ := setupHidden_of_plain hh hm hc h
  rcases FlockSoundness.Discharge.HiddenExec.setupTables_okH hh h' with ⟨-, st, hst', rfl, rfl⟩ | ⟨hc', -⟩
  · obtain rfl := Except.ok.inj (hst'.symm.trans hst)
    exact ⟨rfl, rfl⟩
  · omega

open FlockSoundness FlockSoundness.Refine FlockSoundness.Discharge in
set_option maxHeartbeats 2000000 in
/-- **What `Refusals.setup` accepts is the deployed verifier's `Stmt.setupTables`'s**, in either mode, for tags with
hidden outputs and `hm96` rows. -/
theorem setupTables_of_setup {zk : Bool} {tags : Tags} {cf pf : ByteArray} {coins : Flock.Coins}
    {tables : List (String × ByteArray)} {count : ℕ} {sample partition : Option Json} {program : Option ByteArray}
    {links : Array Stmt → V Unit} (hh : tags.hiddenOutputs = true) (hm : tags.hm96Rows = true)
    (h : Refusals.setup TemplateQuery.Desc.parse Program.decode zk false (ProvedScope.circuitOf tags cf tables) tags cf
      pf .empty coins tables count sample partition program none none none none none none #[] #[] #[] none (pure ())
      (fun _ => pure ()) links = .ok (spec', sts)) :
    Stmt.setupTables tags cf pf coins count tables sample partition program none none none = .ok (spec', sts) := by
  unfold Refusals.setup at h
  split at h
  swap
  · cases h
  rename_i r hr
  have hrs : r = (spec', sts) := by
    cases hs : (if sample.isSome = true then ProvedScope.sampleDesign zk tags false sample else Except.ok ()) with
    | error e => rw [hs] at h; cases h
    | ok u => rw [hs] at h; exact Except.ok.inj h
  subst hrs
  obtain ⟨_, _, hr⟩ := ebind_ok hr
  obtain ⟨_, _, hr⟩ := ebind_ok hr
  obtain ⟨r', hb, hr⟩ := ebind_ok hr
  have hr' : r' = (spec', sts) := by
    clear h
    rename' hr => h
    dsimp only at h
    repeat' walk_step
    all_goals exact (Except.ok.inj h)
  subst hr'
  unfold buildSessionBy at hb
  rw [ite_eq_left (by rw [hh, hm]; rfl)] at hb
  obtain ⟨⟨spec₁, sts₁⟩, ht, hb⟩ := ebind_ok hb
  dsimp only at hb
  obtain ⟨_, _, hb⟩ := ebind_ok hb
  obtain ⟨_, _, hb⟩ := ebind_ok hb
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Except.ok.inj hb)
  rwa [← Stmt.setupTablesOf_eq_by, show ProvedScope.circuitOf tags cf tables = HmOut.parseCommit tags cf tables by
      unfold ProvedScope.circuitOf; rw [ite_eq_left hh], ← Stmt.setupTables_eq] at ht

open FlockSoundness FlockSoundness.Refine FlockSoundness.Discharge in
/-- **The setting's setup is the deployed verifier's `Stmt.setupTables`**, for tags with hidden outputs and `hm96`
rows and one table, at the profile's files, the keyed coin tree of its table and the sample, rebuilt. -/
theorem plain_setupTables (hh : p.files.tags.hiddenOutputs = true) (hm : p.files.tags.hm96Rows = true)
    (hc : p.files.count ≤ 1)
    (h : Verity.Flock.Plain.setup p sample = .ok (spec, t)) :
    Stmt.setupTables p.files.tags p.files.circuitFile p.files.publicFile
      (.tree (Zk.coinSpec #[p.files.tags.table])) p.files.count p.files.tables (some (norm sample)) p.files.partition
      p.files.program none none none = .ok (spec, #[t]) := by
  unfold Verity.Flock.Plain.setup at h
  obtain ⟨⟨spec', sts⟩, hs, h⟩ := except_bind_ok h
  have hr := setupTables_of_setup hh hm hs
  obtain ⟨t', -, rfl, rfl⟩ := setupHidden_of_setup hh hm hc hs
  have key : ∀ b : Bool, (if b = true then (pure (t'.spec, t') : V (SessionSpec × Stmt))
      else (throw "different proof dimensions" : V PUnit) >>= fun _ => pure (t'.spec, t')) = .ok (spec, t) →
      (t'.spec, t') = (spec, t) := fun b hb => by
    cases b
    · cases hb
    · exact Except.ok.inj hb
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (key _ h)
  exact hr

end FlockArgument
