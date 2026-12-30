module

public import Proofs.Constructions.Flock.Spot.Chain
public import Proofs.Constructions.Flock.Headline

/-!
# Flock's instances from the executable's accepts

`Child` is what the executable accepted of one selected statement, and `Child.instance` the `Instance` it gives, with no
field assumed. `selects_registered` gives `Selects` at these instances from the registration.
-/

@[expose] public section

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
  tags : FlockTags setting.profile.files.tags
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

section Layout

variable {Q : Type} (D : Q → Child)

/-- The premises of a child, at the statement and schedule its setting has. -/
theorem Child.premises (c : Child) :
    ∃ t sch l₀ l₁ rest, Nonempty (Premises c.setting t c.table c.ports sch (schedOf sch).m (schedOf sch).k0 l₀ l₁
      rest (schedOf sch).ext) := by
  obtain ⟨t, sch, l₀, l₁, rest, hs, hP⟩ := premises_of_setting c.built c.tags c.count
  exact ⟨t, sch, l₀, l₁, rest, ⟨hP c.table c.ports (c.read t hs) c.stated⟩⟩

/-- **`Selects` at the executable's instances, from the registration `r`**: each selected key's setting is the one `r`
sets up for that child on `R.table`'s files; no hypothesis is on a child's wiring, rows or digests. -/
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
  intro a i k
  obtain ⟨i', k', hi, hk, h⟩ := registered a i k
  obtain rfl : i' = i := Fin.ext hi
  obtain rfl : k' = k := Fin.ext hk
  obtain ⟨_, _, _, _, _, ⟨P⟩⟩ := (D (key (selected (layout R.table.chain r.blocks (middle R.table)) stageOne
    (stageTwo a) i' k'))).premises
  exact Premises.selects h P P' (same _).1 (same _).2.1 (same _).2.2 accepted

end Layout

end FlockArgument
