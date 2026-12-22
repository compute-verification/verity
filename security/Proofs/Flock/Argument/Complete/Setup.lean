import Proofs.Flock.Argument.Statement.Plain
import Proofs.Flock.Soundness.Discharge.HiddenExec.Accepts

/-!
# The setting's setup and the deployed setup

`Plain.setup` builds the session and the statement a setting runs on; the deployed verifier builds its own with
`Stmt.setupTables`. They return the same session and the same one table when the deployed setup is given the
profile's files, the keyed coin tree of the profile's one table, and the sample, rebuilt (`plain_setup_eq`).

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

end FlockArgument
