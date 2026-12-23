import Proofs.Flock.Argument.TwoStage
import Proofs.Flock.Argument.Headline
import Proofs.Flock.Argument.Statement.Registered
import Proofs.Flock.Argument.Masked.Headline
import Proofs.Flock.Argument.Masked.Collisions

/-!
# Two-stage SPOT over Flock, with every instance from the executable's accepts

`Child` is what the executable accepted of one selected statement: `Session.setting`'s accept at the plain
circuit profile's tag class, a printable sample, the table and the ports. `Child.instance` is the `Instance`
of `TwoStage.lean` it gives (`premises_of_setting`), with no field assumed. `good_of_registered` gives
`Child.good` for a registered child; `selects_registered` gives `Selects` at these instances from the
registration (`Premises.selects`), and `two_stage_registered` is `two_stage_table` with `Selects` discharged.
-/

set_option autoImplicit false

namespace FlockArgument

open Verity Verity.Flock.Argument Verity.Security Verity.Security.Sampled FlockSoundness FlockSoundness.Refine
open Rounds (Message History)

/-- **What the executable accepted of one selected statement**, with the verifier's first message. -/
structure Child where
  profile : Verity.Flock.Plain.Profile
  sample : Lean.Json
  bound : ℕ
  setting : Setting
  first : Message
  built : Verity.Flock.Argument.setting profile sample bound = .ok setting
  tags : PlainTags setting.profile.files.tags
  count : setting.profile.files.count ≤ 1
  good : Claims.Json.Good setting.sample
  table : Table
  ports : Security.Ports table.circuit.Gate 1024
  read : ∀ t, Verity.Flock.Plain.setup setting.profile setting.sample = .ok (setting.spec, t) →
    Verity.Flock.Argument.table t = .ok table
  stated : table.ports = .ok ports
  plan : ∀ {t : _root_.Flock.Stmt} {sch : _root_.Flock.Schedule} {m k0 : ℕ} {l₀ l₁ : Accounting.Level}
    {rest : List Accounting.Level} {ext : ℕ} (P : Premises setting t table ports sch m k0 l₀ l₁ rest ext),
    PlanAgrees P.scope.table.S.m P.scope.table.S.kLog (2 * P.scope.table.S.regions.length + 2)

/-- **The instance a selected statement's accepts give**: every field proved. -/
noncomputable def Child.instance (c : Child) : Instance :=
  have h := premises_of_setting c.built c.tags c.count
  let t := Classical.choose h
  let sch := Classical.choose (Classical.choose_spec h)
  let l₀ := Classical.choose (Classical.choose_spec (Classical.choose_spec h))
  let l₁ := Classical.choose (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h)))
  let rest := Classical.choose (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec
    (Classical.choose_spec h))))
  have hrest := Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec
    (Classical.choose_spec h))))
  have P : Premises c.setting t c.table c.ports sch (schedOf sch).m (schedOf sch).k0 l₀ l₁ rest (schedOf sch).ext :=
    hrest.2 c.table c.ports (c.read t hrest.1) c.stated
  { setting := c.setting, first := c.first, scope := P.scope, table := c.table, placed := P.placed,
    ports := c.ports, salt := Classical.choose P.opens, opens := Classical.choose_spec P.opens,
    simulates := P.simulates (P.scope.plan_of_setting c.built (c.plan P)) c.good c.first }

/-- **The sample of a statement the registration sets up is a printable value**: it is the executable's own
subset sample (`Registered.setting_eq`, `good_subset`), so `Child.good` holds of every registered child. -/
theorem good_of_registered {r : Verity.Flock.Argument.Registered} {stageOne stageTwo : ByteArray}
    {i : Fin r.shape.blocks} {k : Fin r.shape.children} {s : Setting}
    (h : r.setting stageOne stageTwo i k = .ok s) : Claims.Json.Good s.sample := by
  obtain ⟨_, _, _, _, hs⟩ := Verity.Flock.Argument.Registered.setting_eq r h
  rw [hs]
  exact good_subset _ _

theorem Child.instance_table (c : Child) : c.instance.table = c.table := rfl

theorem Child.instance_setting (c : Child) : c.instance.setting = c.setting := rfl

section Layout

variable {Q : Type} (D : Q → Child)

/-- The premises of a child, at the statement and schedule its setting has. -/
theorem Child.premises (c : Child) :
    ∃ t sch l₀ l₁ rest, Nonempty (Premises c.setting t c.table c.ports sch (schedOf sch).m (schedOf sch).k0 l₀ l₁
      rest (schedOf sch).ext) := by
  obtain ⟨t, sch, l₀, l₁, rest, hs, hP⟩ := premises_of_setting c.built c.tags c.count
  exact ⟨t, sch, l₀, l₁, rest, ⟨hP c.table c.ports (c.read t hs) c.stated⟩⟩

/-- **`Selects` at the executable's instances, from the registration.** `R` is what the executable accepted
of the registered table `R.table`, whose layout the verifier accepts; each selected key's setting is the one
the registration `r` sets up for that child, on the registered table's tags, circuit file and tables. No
hypothesis is about a child's wiring, rows or commitments. -/
theorem selects_registered {blocks : ℕ} (R : Child)
    {L : PortLayout (R.table.chain.circuit (2 * (R.table.population / 2)))} (accepted : R.table.layout = .ok L)
    {key : CircuitStatement (R.table.chain.circuit (2 * blocks)) rowCommitment → Q}
    {stageOne : ByteArray} {stageTwo : Fin blocks → ByteArray}
    (r : Verity.Flock.Argument.Registered) (size : r.blocks = blocks)
    (registered : ∀ (a i : Fin blocks) (k : Fin 2), ∃ (i' : Fin r.shape.blocks) (k' : Fin r.shape.children),
      i'.val = i.val ∧ k'.val = k.val ∧
        r.setting stageOne (stageTwo a) i' k' =
          .ok (D (key (selected (layout R.table.chain blocks (middle R.table)) stageOne (stageTwo a) i k))).setting)
    (same : ∀ q, (D q).setting.profile.files.tags = R.setting.profile.files.tags ∧
      (D q).setting.profile.files.circuitFile = R.setting.profile.files.circuitFile ∧
      (D q).setting.profile.files.tables = R.setting.profile.files.tables) :
    Selects (fun q => (D q).instance.argued) key (middle R.table) stageOne stageTwo := by
  subst size
  obtain ⟨_, _, _, _, _, ⟨P'⟩⟩ := R.premises
  refine { wiring := ?_, population := ?_, ids := ?_, ports := ?_, rows := ?_, commitments := ?_ }
  all_goals
    intro a i k
    obtain ⟨i', k', hi, hk, h⟩ := registered a i k
    obtain rfl : i' = i := Fin.ext hi
    obtain rfl : k' = k := Fin.ext hk
    obtain ⟨_, _, _, _, _, ⟨P⟩⟩ := (D (key (selected (layout R.table.chain r.blocks (middle R.table)) stageOne
      (stageTwo a) i' k'))).premises
    have S := Premises.selects h P P' (same _).1 (same _).2.1 (same _).2.2 accepted
  exacts [S.1, S.2.1, S.2.2.1, S.2.2.2.1, S.2.2.2.2.1, S.2.2.2.2.2]

/-- **Two-stage SPOT over Flock at a registered table, from the executable's accepts and the registration.**
The verifier accepts the registered table's layout `L`, `L.check` passes, the table has sixteen pairs of
instances; `R` and each `D q` are what the executable accepted of the registered table and of the selected
statements (`Child`: the plain tag class, one table, a printable sample, the table's and the ports' accepts,
the decidable `PlanAgrees`); each selected key's setting is the one the registration `r` sets up for that
child, on the registered table's tags, circuit file and tables. Then for every prover: `Bound`. Nothing is assumed of a wiring, a row, a commitment or a run. -/
theorem two_stage_registered (R : Child)
    {L : PortLayout (R.table.chain.circuit (2 * (R.table.population / 2)))}
    {key : CircuitStatement (R.table.chain.circuit (2 * (R.table.population / 2))) rowCommitment → Q}
    (accepted : R.table.layout = .ok L) (ok : L.check = true) (sixteen : R.table.population / 2 = 16) [Fintype Q]
    (reruns : ℕ) (positive : 1 ≤ reruns)
    (p : Prover ByteArray (Fin (R.table.population / 2)) ByteArray (Fin 2)
      (layout R.table.chain (R.table.population / 2) (middle R.table)).design.Child (Rounds.Reply Ask))
    (r : Verity.Flock.Argument.Registered) (size : r.blocks = R.table.population / 2)
    (registered : ∀ (a i : Fin (R.table.population / 2)) (k : Fin 2),
      ∃ (i' : Fin r.shape.blocks) (k' : Fin r.shape.children), i'.val = i.val ∧ k'.val = k.val ∧
        r.setting p.first (p.second a) i' k' =
          .ok (D (key (selected (layout R.table.chain (R.table.population / 2) (middle R.table)) p.first
            (p.second a) i k))).setting)
    (same : ∀ q, (D q).setting.profile.files.tags = R.setting.profile.files.tags ∧
      (D q).setting.profile.files.circuitFile = R.setting.profile.files.circuitFile ∧
      (D q).setting.profile.files.tables = R.setting.profile.files.tables) :
    Bound p (reading (chain_of_table accepted).1 (chain_of_table accepted).2.1
      (selects_registered D R accepted r size registered same)) reruns :=
  two_stage_table accepted ok sixteen reruns positive p _

end Layout

namespace Masked

open FlockSoundness.Discharge.ZkHidden FlockSoundness.Discharge.ZkLink FlockSoundness.Discharge.ZkExec Verity.Game

/-- **What the masked executable accepted of one selected statement**, with the verifier's first message: `Child`
at `Masked.setting` and `Masked.setup`, with no plan (`planAgreesZ` holds at every masked setting). -/
structure Child where
  profile : Verity.Flock.Plain.Profile
  sample : Lean.Json
  bound : ℕ
  setting : Setting
  first : Message
  built : Verity.Flock.Masked.setting profile sample bound = .ok setting
  tags : PlainTags setting.profile.files.tags
  count : setting.profile.files.count ≤ 1
  good : Claims.Json.Good setting.sample
  table : Table
  ports : Security.Ports table.circuit.Gate 1024
  read : ∀ t, Verity.Flock.Masked.setup setting.profile setting.sample = .ok (setting.spec, t) →
    Verity.Flock.Argument.table t = .ok table
  stated : table.ports = .ok ports

/-- **A masked child's knowledge soundness**: at the masked table masked setup gives and the simulation into its
game (`simulatesZk`), the masked knowledge error at the simulated strategy bounds Core's masked run. -/
theorem Child.knows (c : Child) : ∃ error : ℕ → Rounds.Reply Ask → ℝ, (∀ reruns prover, 0 ≤ error reruns prover) ∧
    KnowsAt Verity.Flock.Masked.ops c.setting c.first c.table c.ports error ∧
    ∃ (y : SampleSetupZKH (Plan.zkIn c.setting) c.setting.spec.mPts (∅ : Finset (Fin 0))
        (_root_.Flock.norm c.setting.sample))
      (sim : Simulates (runAtWith Verity.Flock.Masked.ops c.setting c.first) (Accepted c.setting)
        (maskedTable execArith hs512 y.table) (fun outs => (outs.getD 0 dfltOutZC).accepted = true)
        (openings hs512 y.table)),
      error = fun reruns prover => knowledgeError execArith hs512 y.table reruns (sim.strategy prover) := by
  obtain ⟨t, -, hsu, -⟩ := settingWith_ok Verity.Flock.Masked.ops c.built
  obtain ⟨-, -, y, hy, -, -, hS⟩ := maskedTable_of_setup (n := 0) c.tags c.count hsu
  obtain ⟨f, hf⟩ := masked_witness c.tags c.count hsu y hS (c.read t hsu) c.stated
  let sim := simulatesZk c.built c.tags c.count c.good hsu y hy (planAgreesZ c.built c.tags c.count hsu y hy hS)
    c.first
  exact ⟨_, fun _ _ => knowledgeError_nonneg _ _ _ _ _,
    fun R g hg reruns hK => masked_knowledge_sound_at y.table R (fun z => g (f z)) (fun z hz => hg _ (hf z hz))
      c.first sim reruns hK, y, sim, rfl⟩

/-- **The masked instance a selected statement's accepts give**: Core's run of `Masked.ops`, the masked knowledge
error (`Child.knows`). -/
noncomputable def Child.argued (c : Child) : Argued where
  ops := Verity.Flock.Masked.ops
  setting := c.setting
  first := c.first
  table := c.table
  ports := c.ports
  bound := Classical.choose c.knows
  nonneg := (Classical.choose_spec c.knows).1
  sound := (Classical.choose_spec c.knows).2.1

end Masked

end FlockArgument
