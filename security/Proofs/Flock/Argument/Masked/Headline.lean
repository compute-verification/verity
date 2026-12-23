import Proofs.Flock.Argument.Masked.Simulate
import Proofs.Flock.Argument.Masked.TableCoins
import Proofs.Flock.Claims.ZK.Rewind

/-!
# Soundness and knowledge soundness of the masked executable at Core's run, from the simulation

`knowledge_sound_of_masked_setting` and `sound_of_masked_setting` prove `Plan.KnowledgeSoundOfMaskedSetting` and
`Plan.SoundOfMaskedSetting` from: Core's masked runs as plays of the masked table game (`simulatesZk`,
`Masked/Simulate.lean`), whose repetitions draw the plan's coins at every masked setting (`planAgreesZ`,
`Masked/TableCoins.lean`), masked setup's deployed masked table (`maskedTable_of_setup`),
the masked table game's extractor (`Masked.rerun_sound`'s joint bound, through `knowledge_sound_masked_code`), the
executable's table placed in the masked table's statement (`maskedAccepted`, `TableAccepted.placed` at the `--zk` tags)
and the family over first messages (`KnowledgeSound.family`). Soundness is the knowledge bound at a statement no
witness satisfies, so it holds with `Masked.knowledgeError` at every `K ≥ 1`.
-/

set_option autoImplicit false

namespace FlockArgument.Masked

open Verity Verity.Flock.Argument FlockSoundness FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge
open FlockSoundness.Discharge.ZkExec FlockSoundness.Discharge.ZkHidden FlockSoundness.Discharge.ZkLink
open FlockSoundness.Discharge.ZkSession FlockSoundness.Discharge.Composed Verity.Game
open _root_.Flock (SessionSpec Stmt V Setup Tags)
open Rounds (Message)

/-- An event of the first of two independent uniform draws has the first's probability. -/
theorem Pr_fst {Ω Ω' : Type} [Fintype Ω] [Fintype Ω'] [Nonempty Ω'] (q : Ω → Prop) :
    Claims.Pr (fun r : Ω × Ω' => q r.1) = Claims.Pr q := by
  classical
  rw [Claims.ZKMal.Pr_prod_left]
  simp only [Claims.ZKMal.Pr_const]
  exact Claims.Ex_ind q

/-- **The executable's table, accepted at the `--zk` tags**: masked setup's statement and `table`'s accept on it, as
`TableAccepted`, which places the table in the masked table's statement. -/
theorem maskedAccepted {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {spec : SessionSpec} {t : Stmt}
    (hT : PlainTags p.files.tags) (hc : p.files.count ≤ 1) (h : Verity.Flock.Masked.setup p sample = .ok (spec, t))
    {tb : Table} (htab : table t = .ok tb) :
    TableAccepted (zkTags (Recursion.Witness.toExec p.files)) p.files.circuitFile p.files.publicFile
      (zkCoins (Recursion.Witness.toExec p.files)) p.files.tables (some (_root_.Flock.norm sample)) p.files.partition
      p.files.program t tb :=
  ⟨(zkTags_typed _).trans hT.untyped, hT.flat, (masked_setupHidden hT hc h).1, htab⟩

variable {n : ℕ} {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting}

/-- **The witness map of a masked table**: for a deployed masked table of masked setup's statement and a table and
ports the executable accepts of it, a map of the masked table's witnesses to the executable statement's that carries
every satisfying witness to one that holds. -/
theorem masked_witness (hT : PlainTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) {t : Stmt}
    (hsu : Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t))
    (y : SampleSetupZKH (Plan.zkIn s) s.spec.mPts (∅ : Finset (Fin n)) (_root_.Flock.norm s.sample))
    (hS : ∃ hwf : StmtWF t, y.table.S = stmtOf t hwf (regionsOf t))
    {tb : Table} {l : Security.Ports tb.circuit.Gate 1024} (htab : table t = .ok tb) (hl : tb.ports = .ok l) :
    ∃ f : Witness y.table.S.m → (tb.statement l).Witness,
      ∀ z, y.table.S.Satisfies z → (tb.statement l).Holds Op.eval (f z) := by
  obtain ⟨hwf, hS⟩ := hS
  have a := maskedAccepted hT hc hsu htab
  obtain ⟨salt, hopen⟩ := a.opens hl
  obtain ⟨salt', hopen'⟩ := RowsOpen.cast (hS.symm) hopen
  exact ⟨(hS.symm ▸ a.placed : Placed tb y.table.S).witness l salt',
    fun z hz => (hS.symm ▸ a.placed : Placed tb y.table.S).holds l salt' hopen' hz⟩

open Classical in
/-- **Knowledge soundness of the masked executable at Core's run, one first message**, from a simulation. -/
theorem masked_knowledge_sound_at {mPts : ℕ} (Tz : TabZK FlockLevel3.GF128 mPts) {W : Type} (R : W → Prop)
    (f : Witness Tz.S.m → W) (hf : ∀ z, Tz.S.Satisfies z → R (f z)) (first : Message)
    (sim : Simulates (runAtWith Verity.Flock.Masked.ops s first) (Accepted s) (maskedTable execArith hs512 Tz)
      (fun outs => (outs.getD 0 dfltOutZC).accepted = true) (openings hs512 Tz)) (reruns : ℕ) (hK : 1 ≤ reruns) :
    Security.KnowledgeSound (Statement := Unit) (Prover := Rounds.Reply Ask) (Seed := Fin reruns → Live s)
      (fun _ wit => R wit) id (fun prover ω _ => runAtWith Verity.Flock.Masked.ops s first prover ω)
      (fun _ run => Accepted s run) (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = reruns)
      (fun prover _ ev => Claims.Pr ev ≤ knowledgeError execArith hs512 Tz reruns (sim.strategy prover)) :=
  knowledge_sound_masked_code execArith execArith_correct hs512 Tz R f hf _ _ sim reruns hK

open Classical in
/-- **Knowledge soundness of the masked executable verifier at Core's run.** -/
theorem knowledge_sound_of_masked_setting : Plan.KnowledgeSoundOfMaskedSetting := by
  intro n p sample bound s h hT hc hgood
  obtain ⟨t, -, hsu, -⟩ := settingWith_ok Verity.Flock.Masked.ops h
  obtain ⟨-, -, y, hy, hM, hM1, hS⟩ := maskedTable_of_setup (n := n) hT hc hsu
  refine ⟨t, hsu, y, hy, hM, hM1, fun tb l htab hl => ?_⟩
  obtain ⟨f, hf⟩ := masked_witness hT hc hsu y hS htab hl
  have hplan := planAgreesZ h hT hc hsu y hy hS
  let sim := fun first => simulatesZk h hT hc hgood hsu y hy hplan first
  refine ⟨fun prover first => (sim first).strategy prover, fun reruns hK => ?_⟩
  exact Security.KnowledgeSound.family (Pv := fun _ => Rounds.Reply Ask) (Co := fun _ => Live s)
    (Sd := fun _ => Fin reruns → Live s) (fun _ wit => (tb.statement l).Holds Op.eval wit)
    (fun first prover ω => runAtWith Verity.Flock.Masked.ops s first prover ω) (fun _ run => Accepted s run) reruns
    (fun first prover ev => Claims.Pr ev ≤ knowledgeError execArith hs512 y.table reruns ((sim first).strategy prover))
    fun first => masked_knowledge_sound_at y.table _ f hf first (sim first) reruns hK

/-- **Soundness of the masked executable verifier at Core's run**: with no witness of the
executable's statement, the knowledge bound bounds acceptance. -/
theorem sound_of_masked_setting : Plan.SoundOfMaskedSetting := by
  intro n p sample bound s h hT hc hgood
  obtain ⟨t, -, hsu, -⟩ := settingWith_ok Verity.Flock.Masked.ops h
  obtain ⟨-, -, y, hy, hM, hM1, hS⟩ := maskedTable_of_setup (n := n) hT hc hsu
  refine ⟨t, hsu, y, hy, hM, hM1, ?_⟩
  have hplan := planAgreesZ h hT hc hsu y hy hS
  let sim := fun first => simulatesZk h hT hc hgood hsu y hy hplan first
  refine ⟨fun prover first => (sim first).strategy prover, fun tb l htab hl prover first hno K hK => ?_⟩
  obtain ⟨f, hf⟩ := masked_witness hT hc hsu y hS htab hl
  obtain ⟨E, -, hE⟩ := masked_knowledge_sound_at y.table _ f hf first (sim first) K hK
  have hb := hE prover ()
  refine le_trans (le_of_eq ?_) hb
  rw [← Pr_fst (Ω' := Fin K → Live s)]
  congr 1
  funext r
  exact propext ⟨fun ha => ⟨ha, fun ⟨w, _, hw⟩ => hno ⟨w, hw⟩⟩, fun ha => ha.1⟩

end FlockArgument.Masked
