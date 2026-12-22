import Proofs.Flock.Chain.PlacedSetup
import Proofs.Flock.Soundness.Discharge.HiddenExec.AcceptsP
import Proofs.Flock.Soundness.Refine.Walk
import Flock.Refusals

/-!
# The executable's setup is `Stmt.setupHidden`'s

The executable sets its one table up through `Refusals.setup` on the committed circuit
(`evidence/Constructions/Flock/Plain.lean`). `setupHidden_of_setup`: where that accepts, at tags with hidden
outputs and `hm96` rows, one table and no public inputs, the table's statement is the one
`Stmt.setupHidden` returns on the same files, the equation `PlacedSetup.lean` and `PlacedTable.lean` take.
-/

set_option autoImplicit false

namespace FlockChain

open Flock FlockSoundness FlockSoundness.Discharge FlockSoundness.Refine
open Lean (Json)

set_option maxHeartbeats 2000000 in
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
  rw [← Stmt.setupTablesOf_eq_by, show ProvedScope.circuitOf tags cf tables = HmOut.parseCommit tags cf tables by
    unfold ProvedScope.circuitOf; rw [ite_eq_left hh], ← Stmt.setupTables_eq] at ht
  rcases HiddenExec.setupTables_okHP hh ht with ⟨-, st, hst, hspec, hsts⟩ | ⟨hlt, -⟩
  · exact ⟨st, hst, hsts, hspec⟩
  · omega

end FlockChain
