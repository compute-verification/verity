import Proofs.Flock.Argument.Statement.Parse
import Proofs.Flock.Soundness.Discharge.HiddenExec.AcceptsP
import Proofs.Flock.Soundness.Refine.Walk
import Proofs.Flock.Soundness.Refine.Setup
import Flock.Refusals
import evidence.Constructions.Flock.Plain

/-!
# The executable's setup is `Stmt.setupHidden`'s

The executable sets its one table up through `Refusals.setup` on the committed circuit
(`evidence/Constructions/Flock/Plain.lean`). `setupHidden_of_setup`: where that accepts, at tags with hidden
outputs and `hm96` rows, one table and no public inputs, the table's statement is the one
`Stmt.setupHidden` returns on the same files, the equation `Statement/Setup.lean` and `Statement/Parse.lean` take.

`setupHidden_of_plain` is the same for `Plain.setup` on a profile, and from it the accepted table is well
formed (`plain_wf`), commits under `hm96-sha512/v1` leaves where its tags name them (`plain_hm96`), and has
the link layout at the session's points (`plain_linkLayout`); with `table`'s accept it is `TableAccepted`
(`tableAccepted_of_plain`).
-/

namespace FlockArgument

open Flock FlockSoundness FlockSoundness.Discharge FlockSoundness.Refine
open Lean (Json)

set_option maxHeartbeats 2000000 in
/-- **What `Refusals.setup` accepts is the deployed verifier's `Stmt.setupTables`'s**, in either mode. -/
theorem setupTables_of_setup {tags : Tags} {cf pf compB : ByteArray} {coins : Flock.Coins}
    {tables : List (String × ByteArray)} {count : ℕ} {sample partition : Option Json} {program : Option ByteArray}
    {work : Option (ℕ × Array (String × ℕ × ℕ))} {stratified : Option ℕ}
    {closure : Option (Std.HashMap ℕ (Array ℕ))} {registered : Option (Array Registered.Port)}
    {identifier : Option String} {known : Array (String × Array (Array ℕ × ByteArray))} {params : Array String}
    {bound : Array RegBound.Bound} {declared : Option (Array (String × String))} {inner : V Unit}
    {recursive links : Array Stmt → V Unit} {zk plainTables : Bool} {spec : SessionSpec} {sts : Array Stmt}
    (hh : tags.hiddenOutputs = true) (hm : tags.hm96Rows = true)
    (h : Refusals.setup TemplateQuery.Desc.parse Program.decode zk plainTables (ProvedScope.circuitOf tags cf tables)
      tags cf pf compB coins tables count sample partition program work stratified closure registered none identifier
      known params bound declared inner recursive links = .ok (spec, sts)) :
    Stmt.setupTables tags cf pf coins count tables sample partition program work stratified closure =
      .ok (spec, sts) := by
  unfold Refusals.setup at h
  split at h
  swap
  · cases h
  rename_i r hr
  have hrs : r = (spec, sts) := by
    cases hs : (if sample.isSome = true then ProvedScope.sampleDesign zk tags plainTables sample else Except.ok ()) with
    | error e => rw [hs] at h; cases h
    | ok u => rw [hs] at h; exact Except.ok.inj h
  subst hrs
  obtain ⟨_, _, hr⟩ := ebind_ok hr
  obtain ⟨_, _, hr⟩ := ebind_ok hr
  obtain ⟨r', hb, hr⟩ := ebind_ok hr
  have hr' : r' = (spec, sts) := by
    clear h
    rename' hr => h
    dsimp only at h
    repeat' walk_step
    all_goals exact (Except.ok.inj h)
  subst hr'
  unfold buildSessionBy at hb
  rw [ite_eq_left (by rw [hh, hm]; rfl)] at hb
  obtain ⟨⟨spec', sts'⟩, ht, hb⟩ := ebind_ok hb
  dsimp only at hb
  obtain ⟨_, _, hb⟩ := ebind_ok hb
  obtain ⟨_, _, hb⟩ := ebind_ok hb
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Except.ok.inj hb)
  rwa [← Stmt.setupTablesOf_eq_by, show ProvedScope.circuitOf tags cf tables = HmOut.parseCommit tags cf tables by
    unfold ProvedScope.circuitOf; rw [ite_eq_left hh], ← Stmt.setupTables_eq] at ht

/-- **The table `Refusals.setup` returns is `Stmt.setupHidden`'s statement.** -/
theorem setupHidden_of_setup {tags : Tags} {cf pf compB : ByteArray} {coins : Flock.Coins}
    {tables : List (String × ByteArray)} {count : ℕ} {sample partition : Option Json} {program : Option ByteArray}
    {work : Option (ℕ × Array (String × ℕ × ℕ))} {stratified : Option ℕ}
    {closure : Option (Std.HashMap ℕ (Array ℕ))} {registered : Option (Array Registered.Port)}
    {identifier : Option String} {known : Array (String × Array (Array ℕ × ByteArray))} {params : Array String}
    {bound : Array RegBound.Bound} {declared : Option (Array (String × String))} {inner : V Unit}
    {recursive links : Array Stmt → V Unit} {zk plainTables : Bool} {spec : SessionSpec} {sts : Array Stmt}
    (hh : tags.hiddenOutputs = true) (hm : tags.hm96Rows = true) (hc : count ≤ 1)
    (h : Refusals.setup TemplateQuery.Desc.parse Program.decode zk plainTables (ProvedScope.circuitOf tags cf tables)
      tags cf pf compB coins tables count sample partition program work stratified closure registered none identifier
      known params bound declared inner recursive links = .ok (spec, sts)) :
    ∃ st, Stmt.setupHidden tags cf pf coins tables sample partition program = .ok st ∧ sts = #[st] ∧
      spec = st.spec := by
  rcases HiddenExec.setupTables_okHP hh (setupTables_of_setup hh hm h) with ⟨-, st, hst, hspec, hsts⟩ | ⟨hlt, -⟩
  · exact ⟨st, hst, hsts, hspec⟩
  · omega

/-- Setup's last check returns what it was given. -/
theorem dimensions_ok {b : Bool} {a a' : SessionSpec × Stmt}
    (h : (if b = true then (pure a : V (SessionSpec × Stmt))
      else (throw "different proof dimensions" : V PUnit) >>= fun _ => pure a) = .ok a') : a = a' := by
  cases b
  · cases h
  · exact Except.ok.inj h

variable {p : Verity.Flock.Plain.Profile} {sample : Json} {spec : SessionSpec} {t : Stmt}

/-- **What setup returns in either mode**, on the profile's files, the keyed coin tree of its table and the sample,
rebuilt, for tags with hidden outputs and `hm96` rows and one table: the session and table of the deployed verifier's
`Stmt.setupTables`, and `Stmt.setupHidden`'s statement. -/
theorem setupWith_ok {zk : Bool} {tg : _root_.Flock.Witness.Inputs → Tags}
    (hh : (tg p.files).hiddenOutputs = true) (hm : (tg p.files).hm96Rows = true) (hc : p.files.count ≤ 1)
    (h : Verity.Flock.Plain.setupWith zk tg p sample = .ok (spec, t)) :
    Stmt.setupTables (tg p.files) p.files.circuitFile p.files.publicFile (.tree (Zk.coinSpec #[p.files.tags.table]))
        p.files.count p.files.tables (some (norm sample)) p.files.partition p.files.program none none none =
          .ok (spec, #[t]) ∧
      Stmt.setupHidden (tg p.files) p.files.circuitFile p.files.publicFile
        (.tree (Zk.coinSpec #[p.files.tags.table])) p.files.tables (some (norm sample)) p.files.partition
        p.files.program = .ok t ∧ spec = t.spec := by
  unfold Verity.Flock.Plain.setupWith at h
  obtain ⟨⟨spec', sts⟩, hs, h⟩ := except_bind_ok h
  have hr := setupTables_of_setup hh hm hs
  obtain ⟨st, hst, rfl, rfl⟩ := setupHidden_of_setup hh hm hc hs
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (dimensions_ok h)
  exact ⟨hr, hst, rfl⟩

/-- **The table `Plain.setup` returns is `Stmt.setupHidden`'s statement** (`setupWith_ok`). -/
theorem setupHidden_of_plain (hh : p.files.tags.hiddenOutputs = true) (hm : p.files.tags.hm96Rows = true)
    (hc : p.files.count ≤ 1) (h : Verity.Flock.Plain.setup p sample = .ok (spec, t)) :
    Stmt.setupHidden p.files.tags p.files.circuitFile p.files.publicFile
        (.tree (Zk.coinSpec #[p.files.tags.table])) p.files.tables (some (norm sample)) p.files.partition
        p.files.program = .ok t ∧ spec = t.spec :=
  (setupWith_ok (zk := false) (tg := fun i => i.tags) hh hm hc h).2

/-- **The accepted table is well formed.** -/
theorem plain_wf (hh : p.files.tags.hiddenOutputs = true) (hm : p.files.tags.hm96Rows = true)
    (hc : p.files.count ≤ 1) (h : Verity.Flock.Plain.setup p sample = .ok (spec, t)) : StmtWF t ∧ RegionsWF t :=
  HiddenExec.setupHidden_wf (setupHidden_of_plain hh hm hc h).1

/-- **The accepted table's Merkle leaves are `hm96-sha512/v1`**, where its tags name them. -/
theorem plain_hm96 (hh : p.files.tags.hiddenOutputs = true) (hm : p.files.tags.hm96Rows = true)
    (hc : p.files.count ≤ 1) (hl : p.files.tags.merkleLeaf = "hm96-sha512/v1")
    (h : Verity.Flock.Plain.setup p sample = .ok (spec, t)) : t.merkle = MerkleScheme.hm96Sha512 :=
  Hidden.setupHidden_hm96 hl (setupHidden_of_plain hh hm hc h).1

/-- **The accepted table has the link layout at the session's points**, which are the table's, two a
region. -/
theorem plain_linkLayout (hh : p.files.tags.hiddenOutputs = true) (hm : p.files.tags.hm96Rows = true)
    (hc : p.files.count ≤ 1) (h : Verity.Flock.Plain.setup p sample = .ok (spec, t)) :
    spec.mPts = t.mPts ∧ spec.points = 2 ∧
      (stmtOf t (plain_wf hh hm hc h).1 (regionsOf t)).LinkLayout PT_LOCAL spec.mPts := by
  obtain rfl := (setupHidden_of_plain hh hm hc h).2
  exact ⟨rfl, rfl, stmtOf_linkLayout t _ (plain_wf hh hm hc h).2⟩

/-- **What the executable accepted of the profile's table**: `Plain.setup`'s accept and `table`'s on the
statement it returned, as `TableAccepted`, at untyped, flat tags. -/
theorem tableAccepted_of_plain (hh : p.files.tags.hiddenOutputs = true) (hm : p.files.tags.hm96Rows = true)
    (hc : p.files.count ≤ 1) (ht : p.files.tags.typed = false) (hi : p.files.tags.isTmpl = false)
    (h : Verity.Flock.Plain.setup p sample = .ok (spec, t)) {tb : Verity.Flock.Argument.Table}
    (htab : Verity.Flock.Argument.table t = .ok tb) :
    TableAccepted p.files.tags p.files.circuitFile p.files.publicFile
      (.tree (Zk.coinSpec #[p.files.tags.table])) p.files.tables (some (norm sample)) p.files.partition
      p.files.program t tb :=
  ⟨ht, hi, (setupHidden_of_plain hh hm hc h).1, htab⟩

end FlockArgument
