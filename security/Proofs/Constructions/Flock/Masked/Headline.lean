import Proofs.Constructions.Flock.Masked.Simulate
import Proofs.Constructions.Flock.Masked.TableCoins
import Proofs.Flock.Claims.ZK.Rewind

/-!
# Soundness and knowledge soundness of masked Flock at Core's run

`knowledge_sound_of_masked_setting_numbered` and `sound_of_masked_setting_numbered`, probabilities over the live coins. Soundness is the
knowledge bound at a statement no witness satisfies, so it has the same error at every number of reruns.
-/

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

/-- Masked setup's statement and `table`'s accept on it are `TableAccepted` at the `--zk` tags. -/
theorem maskedAccepted {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {spec : SessionSpec} {t : Stmt}
    (hT : FlockTags p.files.tags) (hc : p.files.count ≤ 1) (h : Verity.Flock.Masked.setup p sample = .ok (spec, t))
    {tb : Table} (htab : table t = .ok tb) :
    TableAccepted (zkTags (Recursion.Witness.toExec p.files)) p.files.circuitFile p.files.publicFile
      (zkCoins (Recursion.Witness.toExec p.files)) p.files.tables (some (_root_.Flock.norm sample)) p.files.partition
      p.files.program t tb :=
  ⟨(zkTags_typed _).trans hT.untyped, hT.flat, (masked_setupHidden hT hc h).1, htab⟩

variable {n : ℕ} {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting}

/-- Every witness satisfying the masked table's statement gives one of the executable's statement. -/
theorem masked_witness (hT : FlockTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) {t : Stmt}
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
/-- Knowledge soundness of masked Flock at Core's run and one first message, from a simulation. -/
theorem masked_knowledge_sound_at {mPts : ℕ} (Tz : TabZK FlockLevel3.GF128 mPts) {W : Type} (R : W → Prop)
    (f : Witness Tz.S.m → W) (hf : ∀ z, Tz.S.Satisfies z → R (f z)) (first : Message)
    (sim : Simulates (runAtWith Verity.Flock.Masked.ops s first) (Accepted s) (maskedTable execArith hs512 Tz)
      (fun outs => (outs.getD 0 dfltOutZC).accepted = true) (openings hs512 Tz)) (reruns : ℕ) (hK : 1 ≤ reruns) :
    RerunKnowledgeAt (runAtWith Verity.Flock.Masked.ops s first) (Accepted s) R reruns fun prover =>
      knowledgeError execArith hs512 Tz reruns (sim.strategy prover) :=
  knowledge_sound_masked_code execArith execArith_correct hs512 Tz R f hf _ _ sim reruns hK

/-- **The masked table game's strategy that a prover of Core's run gives**: the one `simulatesZk` builds, whose plays
are Core's masked runs at the same coins. -/
noncomputable def strategyZk (h : Verity.Flock.Masked.setting p sample bound = .ok s)
    (hT : FlockTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) (hgood : Claims.Json.Good s.sample) {t : Stmt}
    (hsu : Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t))
    (y : SampleSetupZKH (Plan.zkIn s) s.spec.mPts (∅ : Finset (Fin n)) (_root_.Flock.norm s.sample)) (hy : y.x.st = t)
    (hS : ∃ hwf : StmtWF t, y.table.S = stmtOf t hwf (regionsOf t)) (prover : Rounds.Reply Ask) (first : Message) :
    Strategy (maskedTable execArith hs512 y.table) :=
  (simulatesZk h hT hc hgood hsu y hy (planAgreesZ h hT hc hsu y hy hS) first).strategy prover

open Classical in
/-- Knowledge soundness of masked Flock at Core's run, with the masked knowledge error at `strategyZk`. -/
theorem knowledge_sound_of_masked_setting_numbered (h : Verity.Flock.Masked.setting p sample bound = .ok s)
    (hT : FlockTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) (hgood : Claims.Json.Good s.sample) :
    ∃ t, ∃ hsu : Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t),
      ∃ y : SampleSetupZKH (Plan.zkIn s) s.spec.mPts (∅ : Finset (Fin n)) (_root_.Flock.norm s.sample),
        ∃ hy : y.x.st = t, MaskSlot t ∧ y.table.M1 ∧ ∃ hS : (∃ hwf : StmtWF t, y.table.S = stmtOf t hwf (regionsOf t)),
          ∀ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb → tb.ports = .ok l →
            ∀ reruns : ℕ, 1 ≤ reruns →
              RerunKnowledge (runAtWith Verity.Flock.Masked.ops s) (Accepted s) ((tb.statement l).Holds Op.eval) reruns
                fun Pv first => knowledgeError execArith hs512 y.table reruns
                  (strategyZk h hT hc hgood hsu y hy hS (Pv first) first) := by
  obtain ⟨t, -, hsu, -⟩ := settingWith_ok Verity.Flock.Masked.ops h
  obtain ⟨-, -, y, hy, hM, hM1, hS⟩ := maskedTable_of_setup (n := n) hT hc hsu
  refine ⟨t, hsu, y, hy, hM, hM1, hS, fun tb l htab hl reruns hK => ?_⟩
  obtain ⟨f, hf⟩ := masked_witness hT hc hsu y hS htab hl
  let sim := fun first => simulatesZk h hT hc hgood hsu y hy (planAgreesZ h hT hc hsu y hy hS) first
  exact Security.KnowledgeSound.family (Pv := fun _ => Rounds.Reply Ask) (Co := fun _ => Live s)
    (Sd := fun _ => Fin reruns → Live s) (fun _ wit => (tb.statement l).Holds Op.eval wit)
    (fun first prover ω => runAtWith Verity.Flock.Masked.ops s first prover ω) (fun _ run => Accepted s run) reruns
    (fun first prover ev => Claims.Pr ev ≤ knowledgeError execArith hs512 y.table reruns ((sim first).strategy prover))
    fun first => masked_knowledge_sound_at y.table _ f hf first (sim first) reruns hK

/-- Soundness of masked Flock at Core's run: on a statement no witness satisfies, any prover is accepted with
probability at most the masked knowledge error at `strategyZk`, at every `K ≥ 1` reruns. -/
theorem sound_of_masked_setting_numbered (h : Verity.Flock.Masked.setting p sample bound = .ok s)
    (hT : FlockTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) (hgood : Claims.Json.Good s.sample) :
    ∃ t, ∃ hsu : Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t),
      ∃ y : SampleSetupZKH (Plan.zkIn s) s.spec.mPts (∅ : Finset (Fin n)) (_root_.Flock.norm s.sample),
        ∃ hy : y.x.st = t, MaskSlot t ∧ y.table.M1 ∧ ∃ hS : (∃ hwf : StmtWF t, y.table.S = stmtOf t hwf (regionsOf t)),
          ∀ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb → tb.ports = .ok l →
            ∀ (prover : Rounds.Reply Ask) (first : Message), (¬∃ wit, (tb.statement l).Holds Op.eval wit) →
              ∀ K : ℕ, 1 ≤ K →
                Claims.Pr (fun ω : Live s => Accepted s (runAtWith Verity.Flock.Masked.ops s first prover ω)) ≤
                  knowledgeError execArith hs512 y.table K (strategyZk h hT hc hgood hsu y hy hS prover first) := by
  obtain ⟨t, -, hsu, -⟩ := settingWith_ok Verity.Flock.Masked.ops h
  obtain ⟨-, -, y, hy, hM, hM1, hS⟩ := maskedTable_of_setup (n := n) hT hc hsu
  refine ⟨t, hsu, y, hy, hM, hM1, hS, fun tb l htab hl prover first hno K hK => ?_⟩
  obtain ⟨f, hf⟩ := masked_witness hT hc hsu y hS htab hl
  obtain ⟨E, -, hE⟩ := masked_knowledge_sound_at y.table _ f hf first
    (simulatesZk h hT hc hgood hsu y hy (planAgreesZ h hT hc hsu y hy hS) first) K hK
  have hb := hE prover ()
  refine le_trans (le_of_eq ?_) hb
  rw [← Pr_fst (Ω' := Fin K → Live s)]
  congr 1
  funext r
  exact propext ⟨fun ha => ⟨ha, fun ⟨w, _, hw⟩ => hno ⟨w, hw⟩⟩, fun ha => ha.1⟩

end FlockArgument.Masked
