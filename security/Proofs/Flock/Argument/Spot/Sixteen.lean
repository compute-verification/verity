import Proofs.Flock.Argument.Spot.CoreStages
import Proofs.Flock.Argument.Spot.Children

/-!
# SPOT over Flock at a registered table of sixteen pairs of instances

`spot_flock_registered`: the count `TableCount` (`Spot/CoreStages.lean`), a value of `spot_flock`, at the layout of a
registered table of sixteen blocks of two children, with every instance what the executable accepted of a selected
statement. Core's `Coverage` at 31 of 32 is the layout's (`coverage_pairs`), its `Tables` and `Ported` are the
layout's checks, and the statements are Flock's tables for the selected children (`selects_registered`, `reading`).
-/

set_option autoImplicit false

namespace FlockArgument.Spot

open Verity Rounds Rounds.Execution Verity.Flock.Argument Verity.Security Verity.Security.Sampled

variable {Q Wit : Type}

/-- The selected children's statements at a registered table: the child `j` the challenges `w` select is proved at
the instance `key` of its statement, with the table's ports. -/
noncomputable def registeredStatements (C : Q → Child) (R : Child)
    {L : PortLayout (R.table.chain.circuit (2 * (R.table.population / 2)))}
    {key : CircuitStatement (R.table.chain.circuit (2 * (R.table.population / 2))) rowCommitment → Q}
    (accepted : R.table.layout = .ok L) (q₀ : Q) (one : ByteArray) (two : Fin (R.table.population / 2) → ByteArray)
    (r : Verity.Flock.Argument.Registered) (size : r.blocks = R.table.population / 2)
    (registered : ∀ (a i : Fin (R.table.population / 2)) (k : Fin 2),
      ∃ (i' : Fin r.shape.blocks) (k' : Fin r.shape.children), i'.val = i.val ∧ k'.val = k.val ∧
        r.setting one (two a) i' k' =
          .ok (C (key (selected (layout R.table.chain (R.table.population / 2) (middle R.table)) one (two a) i
            k))).setting)
    (same : ∀ q, (C q).setting.profile.files.tags = R.setting.profile.files.tags ∧
      (C q).setting.profile.files.circuitFile = R.setting.profile.files.circuitFile ∧
      (C q).setting.profile.files.tables = R.setting.profile.files.tables) :=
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

open Classical in
/-- **SPOT over plain Flock at a registered table of sixteen blocks of two, against any prover of Core's composed
graph, from the executable's accepts and the registration: a COUNT.** The verifier accepts the registered table's
layout `L`, `L.check` passes and the table has sixteen pairs of instances; `R` and each `C q` are what the executable
accepted of the registered table and of the selected statements; `r` is the registration. The prover `τ` is any
prover of the graph Core compiles from `spot` with Flock's session for each of `n` requests, and `κ` bounds Flock's
knowledge error at each selected child's instance against the session prover `τ` gives there. Then `TableCount` holds at the rate 31 of 32, with `⌊κ · |Ω|⌋` charged
to the argument for each pair of challenges. -/
theorem spot_flock_registered (C : Q → Child) (R : Child)
    {L : PortLayout (R.table.chain.circuit (2 * (R.table.population / 2)))}
    {key : CircuitStatement (R.table.chain.circuit (2 * (R.table.population / 2))) rowCommitment → Q}
    (accepted : R.table.layout = .ok L) (ok : L.check = true) (sixteen : R.table.population / 2 = 16) [Fintype Q]
    (q₀ : Q) (reruns : ℕ) (positive : 1 ≤ reruns)
    (one : ByteArray) (two : Fin (R.table.population / 2) → ByteArray)
    (τ : Strategy)
    (r : Verity.Flock.Argument.Registered) (size : r.blocks = R.table.population / 2)
    (registered : ∀ (a i : Fin (R.table.population / 2)) (k : Fin 2),
      ∃ (i' : Fin r.shape.blocks) (k' : Fin r.shape.children), i'.val = i.val ∧ k'.val = k.val ∧
        r.setting one (two a) i' k' =
          .ok (C (key (selected (layout R.table.chain (R.table.population / 2) (middle R.table)) one (two a) i
            k))).setting)
    (same : ∀ q, (C q).setting.profile.files.tags = R.setting.profile.files.tags ∧
      (C q).setting.profile.files.circuitFile = R.setting.profile.files.circuitFile ∧
      (C q).setting.profile.files.tables = R.setting.profile.files.tables)
    (witness : Ask "prover" Wit) (first second : Ask "verifier" Message × ℕ) (wide : ℕ)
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
      (layout R.table.chain (R.table.population / 2) (middle R.table))).statement () one w.1 (two w.1) w.2 j))
    ((layout R.table.chain (R.table.population / 2) (middle R.table)).coverage_pairs sixteen rfl) _
    ((layout R.table.chain (R.table.population / 2) (middle R.table)).ported_ports
      (Verity.Flock.Argument.first _ one) (Verity.Flock.Argument.second _ two) ((chain_of_table accepted).2.2 ▸ ok))
    witness first second wide stage widths turns check n prepared τ d fixed msg₁ msg₂ read₁ read₂
    (fun w => ⟨w.1, w.2⟩) (fun _ => rfl) reads reruns positive _ knows

end FlockArgument.Spot
