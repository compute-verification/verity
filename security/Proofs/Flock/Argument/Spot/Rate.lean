import Proofs.Flock.Argument.Spot.CoreStages
import Proofs.Flock.Argument.Spot.Children
import Proofs.Flock.Argument.Numbers
import security.Proofs.Protocols.SPOT.Layout

/-!
# SPOT over Flock at a registered table of sixteen pairs of instances

`spot_flock_table` (`Spot/CoreStages.lean`) at a registered table of sixteen blocks of two, each instance what the
executable accepted of a selected statement, with Core's `Coverage` at 31 of 32: `TableCount` for any bound on Flock's
error (`spot_flock_registered`), and `TableRate` at `m = 25` (`rate_registered_25`).
-/

set_option autoImplicit false

namespace FlockArgument.Spot

open Verity Rounds Rounds.Execution Verity.Flock.Argument Verity.Security Verity.Security.Sampled
open FlockSoundness.Refine (H512 enc512 leaf512)

/-! ## Flock's knowledge error at `m = 25` -/

/-- Flock's knowledge error at `m = 25` and `2^(13+b)` reruns, for finders below `κ`. -/
noncomputable def knowledge25 (κ : ℝ) (b : ℕ) : ℝ :=
  (2 : ℝ) ^ (-(205 : ℝ)) + κ + 1478 * Real.sqrt κ + (2 ^ (13 + b) * κ + (1 / 2) ^ b)

theorem knowledge25_nonneg {κ : ℝ} (hκ : 0 ≤ κ) (b : ℕ) : 0 ≤ knowledge25 κ b := by
  unfold knowledge25
  positivity

/-! ## A registered table -/

variable {Q Wit : Type} (C : Q → Child) (R : Child)
  {L : PortLayout (R.table.chain.circuit (2 * (R.table.population / 2)))}
  {key : CircuitStatement (R.table.chain.circuit (2 * (R.table.population / 2))) rowCommitment → Q}
  (accepted : R.table.layout = .ok L) (ok : L.check = true) (sixteen : R.table.population / 2 = 16) [Fintype Q]
  (q₀ : Q) (reruns : ℕ) (positive : 1 ≤ reruns) (b : ℕ)
  (one : ByteArray) (two : Fin (R.table.population / 2) → ByteArray) (τ : Strategy)
  (r : Verity.Flock.Argument.Registered) (size : r.blocks = R.table.population / 2)
  (registered : ∀ (a i : Fin (R.table.population / 2)) (k : Fin 2),
    ∃ (i' : Fin r.shape.blocks) (k' : Fin r.shape.children), i'.val = i.val ∧ k'.val = k.val ∧
      r.setting one (two a) i' k' =
        .ok (C (key (selected (layout R.table.chain (R.table.population / 2) (middle R.table)) one (two a) i
          k))).setting)
  (same : ∀ q, (C q).setting.profile.files.tags = R.setting.profile.files.tags ∧
    (C q).setting.profile.files.circuitFile = R.setting.profile.files.circuitFile ∧
    (C q).setting.profile.files.tables = R.setting.profile.files.tables)

/-- The selected children's statements at a registered table: the child `j` the challenges `w` select is proved at
the instance `key` of its statement, with the table's ports. -/
noncomputable def registeredStatements :=
  coreStatements (F := fun q => (C q).instance.argued)
    (assign := (layout R.table.chain (R.table.population / 2) (middle R.table)).owner)
    (kq := fun w j => key ((Verity.Flock.Argument.design
      (layout R.table.chain (R.table.population / 2) (middle R.table))).statement () one w.1 (two w.1) w.2 j)) q₀
    (reading (chain_of_table accepted).1 (chain_of_table accepted).2.1
      (selects_registered C R accepted r size registered same)).ports
    (fun w j a => (reading (chain_of_table accepted).1 (chain_of_table accepted).2.1
      (selects_registered C R accepted r size registered same)).witness w j ⟨_, a⟩)
    (fun w j a h => (reading (chain_of_table accepted).1 (chain_of_table accepted).2.1
      (selects_registered C R accepted r size registered same)).holds w j ⟨_, a⟩ ⟨a, rfl, h⟩)

variable (witness : Ask "prover" Wit) (first second : Ask "verifier" Message × ℕ) (wide : ℕ)
  (stage : Wit → Fin (R.table.population / 2) → List (Fin (R.table.population / 2)) → Option Message)
  {design : Message → Option ((m : Fin (R.table.population / 2) → ℕ) ×
    SPOT.SamplingDesign (Fin (R.table.population / 2)) (Fin 2) m)}
  {decode₁ : Message → Option (Fin (R.table.population / 2))} {decode₂ : Message → Option (Fin 2)}
  {encode : Message → Message → Fin (R.table.population / 2) → Fin (R.table.population / 2) → ℕ →
    Option Message}
  (widths : ℕ → ℕ) (turns : List Turn) (check : List Message → Bool) (n : ℕ)
  (d : Message)
  (fixed : design d = some (layout R.table.chain (R.table.population / 2) (middle R.table)).design.sampler)
  (msg₁ : Fin (R.table.population / 2) → Message) (msg₂ : Fin 2 → Message)
  (read₁ : ∀ a, decode₁ (msg₁ a) = some a) (read₂ : ∀ k, decode₂ (msg₂ k) = some k)
  {g : Graph Ask 1}
  (prepared : (normalize (Rounds.spot witness first second wide stage design decode₁ decode₂ encode n
    (fun _ => moves widths turns check) none)).graph = .ok g)
  (reads : ∀ (a : Fin (R.table.population / 2)) (k : Fin 2) (q : Message),
    encode d (headReply g d τ [msg₁ a, msg₂ k] 0) a a k.val = some q →
    Reads Verity.Flock.Plain.ops
      (C (key ((Verity.Flock.Argument.design (layout R.table.chain (R.table.population / 2) (middle R.table))).statement
        () one a (two a) k ⟨a, k⟩))).setting turns check q)

include sixteen fixed read₁ read₂ prepared reads

open Classical in
/-- **SPOT over Flock at a registered table of sixteen blocks of two: a COUNT against any prover `τ`.** From the
executable's accepts and the registration, `TableCount` holds at 31 of 32, `κ` bounding Flock's error. -/
theorem spot_flock_registered
    (κ : ℝ) (knows : ∀ cs b ω,
      (C ((registeredStatements C R accepted q₀ one two r size registered same).key cs b)).instance.argued.bound
        reruns (leafProver g d τ (Constructions.Spot.coreStages first second wide stage design decode₁) turns
          (Sum.elim msg₁ msg₂) (registeredStatements C R accepted q₀ one two r size registered same)
          (Constructions.Spot.ofCore (layout R.table.chain (R.table.population / 2) (middle R.table)).design.design)
          cs b ω) ≤ κ) :
    TableCount (F := fun q => (C q).instance.argued)
      (kq := fun w j => key ((Verity.Flock.Argument.design
        (layout R.table.chain (R.table.population / 2) (middle R.table))).statement () one w.1 (two w.1) w.2 j))
      (wit := fun w j a => (reading (chain_of_table accepted).1 (chain_of_table accepted).2.1
        (selects_registered C R accepted r size registered same)).witness w j ⟨_, a⟩)
      q₀
      (fun w j a h => (reading (chain_of_table accepted).1 (chain_of_table accepted).2.1
        (selects_registered C R accepted r size registered same)).holds w j ⟨_, a⟩ ⟨a, rfl, h⟩)
      (fun M => 1 ≤ (layout R.table.chain (R.table.population / 2) (middle R.table)).bad M) ⟨31, 32⟩
      ((layout R.table.chain (R.table.population / 2) (middle R.table)).tables
        (Verity.Flock.Argument.first _ one) (Verity.Flock.Argument.second _ two) ((chain_of_table accepted).2.2 ▸ ok))
      first second wide stage design decode₁ turns g τ d msg₁ msg₂ reruns positive (fun _ _ => κ) :=
  spot_flock_table (F := fun q => (C q).instance.argued)
    (kq := fun w j => key ((Verity.Flock.Argument.design
      (layout R.table.chain (R.table.population / 2) (middle R.table))).statement () one w.1 (two w.1) w.2 j)) (τ := τ)
    ((layout R.table.chain (R.table.population / 2) (middle R.table)).coverage_pairs sixteen rfl)
    ((layout R.table.chain (R.table.population / 2) (middle R.table)).ported_ports
      (Verity.Flock.Argument.first _ one) (Verity.Flock.Argument.second _ two) ((chain_of_table accepted).2.2 ▸ ok))
    witness widths n prepared fixed read₁ read₂ (child := fun w => ⟨w.1, w.2⟩) (fun _ => rfl) reads knows

open Classical in
/-- **SPOT over Flock at sixteen registered blocks of two and `m = 25`**: with a parent incorrect, accepted runs
are at most `31/32 + knowledge25 κ b + β / runs` of the runs if `τ`'s finders find SHA-512 collisions below `κ`. -/
theorem rate_registered_25
    (h25 : ∀ q, At25 (C q).instance.stmt) (κ : ℝ) (hκ : 0 ≤ κ)
    (finders : ∀ cs c ω,
      (C ((registeredStatements C R accepted q₀ one two r size registered same).key cs c)).instance.scope.table.FindersBelow
        H512 enc512 leaf512
        ((C ((registeredStatements C R accepted q₀ one two r size registered same).key cs c)).instance.simulates.strategy
          (leafProver g d τ (Constructions.Spot.coreStages first second wide stage design decode₁) turns
            (Sum.elim msg₁ msg₂) (registeredStatements C R accepted q₀ one two r size registered same)
            (Constructions.Spot.ofCore (layout R.table.chain (R.table.population / 2) (middle R.table)).design.design)
            cs c ω)) κ) :
    TableRate (F := fun q => (C q).instance.argued)
      (kq := fun w j => key ((Verity.Flock.Argument.design
        (layout R.table.chain (R.table.population / 2) (middle R.table))).statement () one w.1 (two w.1) w.2 j))
      (wit := fun w j a => (reading (chain_of_table accepted).1 (chain_of_table accepted).2.1
        (selects_registered C R accepted r size registered same)).witness w j ⟨_, a⟩)
      q₀
      (fun w j a h => (reading (chain_of_table accepted).1 (chain_of_table accepted).2.1
        (selects_registered C R accepted r size registered same)).holds w j ⟨_, a⟩ ⟨a, rfl, h⟩)
      (fun M => 1 ≤ (layout R.table.chain (R.table.population / 2) (middle R.table)).bad M) ⟨31, 32⟩
      ((layout R.table.chain (R.table.population / 2) (middle R.table)).tables
        (Verity.Flock.Argument.first _ one) (Verity.Flock.Argument.second _ two) ((chain_of_table accepted).2.2 ▸ ok))
      first second wide stage design decode₁ turns g τ d msg₁ msg₂ (2 ^ (13 + b)) Nat.one_le_two_pow
      (knowledge25 κ b) :=
  TableCount.rate (knowledge25_nonneg hκ b) (design_single _)
    (spot_flock_registered C R accepted ok sixteen q₀ (2 ^ (13 + b)) Nat.one_le_two_pow one two τ r size registered
      same witness first second wide stage widths turns check n d fixed msg₁ msg₂ read₁ read₂ prepared reads
      (knowledge25 κ b) fun cs c ω =>
        Instance.error_le_25 (G := fun q => (C q).instance) _ _ (h25 _) (finders cs c ω) b rfl)

end FlockArgument.Spot
