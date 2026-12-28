import Proofs.Flock.Argument.Spot.Sixteen
import Proofs.Flock.Argument.Numbers

/-!
# SPOT over Flock as a share of the runs, at sixteen blocks of two and `m = 25`

`TableCount.rate` reads `TableCount` as a share of the runs of the joint experiment through `Spot.allowance_joint`,
for a table whose pairs of challenges each select at most one child. `rate_registered_25` is the value at a registered
table of sixteen blocks of two, with Flock's knowledge error at `m = 25` (`knowledge25`, from `Instance.error_le_25`).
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

/-- **Flock's knowledge error at an instance at `m = 25`, as a number**: against a prover whose named finders find a
collision of SHA-512 with probability at most `κ`, at most `knowledge25 κ b` at `2^(13+b)` reruns. -/
theorem knows_25 {Q : Type} {G : Q → Instance} (q : Q) (h25 : At25 (G q).stmt) (b : ℕ) {κ : ℝ}
    (prover : Rounds.Reply Ask)
    (finders : (G q).scope.table.FindersBelow H512 enc512 leaf512 ((G q).simulates.strategy prover) κ) :
    (G q).argued.bound (2 ^ (13 + b)) prover ≤ knowledge25 κ b :=
  Instance.error_le_25 q prover h25 finders b rfl

/-! ## The rate form -/

variable {A R B Q Blind Wit : Type} {Op' : ℕ → Type} {width : ℕ} {D : CircuitDescription Op'} {F : Q → Argued}
  {s : SPOT.Table A R B} {assign : D.Gate → Option s.Child} {commit : Commitment Blind width}
  {eval : ∀ {n}, Op' n → Bits n → Bool}
  {kq : A × R → s.Child → Q} {ports : A × R → s.Child → Ports D.Gate width}
  {wit : ∀ w j, ((F (kq w j)).table.statement (F (kq w j)).ports).Witness →
    (⟨(s.partition assign).child j.1 j.2, ports w j⟩ : CircuitStatement D commit).Witness}

open Classical in
/-- **The share of accepted runs of SPOT over Flock at Core's stages and a table.** With `β` the runs that depart from
a reference: `β²` is at most the entries times the pairs of runs that share an entry and exhibit two values; no run
reads an entry two ways; and either the parents incorrect at the declaration's reference trace are not harmful, or the
accepted runs are at most the share `δ`, `κ` and `β` over the runs. -/
def TableRate [Fintype Q] (q₀ : Q) (sound : ∀ w j a,
      ((F (kq w j)).table.statement (F (kq w j)).ports).Holds Op.eval a → CircuitStatement.Holds _ eval (wit w j a))
    (harmful : (B → Bool) → Prop) (δ : ErrorRate) (T : Sampled.Tables s D assign ports)
    (first second : Ask "verifier" Message × ℕ) (wide : ℕ) (stage : Wit → A → List B → Option Message)
    (design : Message → Option ((m : B → ℕ) × SPOT.SamplingDesign A R m)) (decode₁ : Message → Option A)
    (turns : List Turn) (g : Graph Ask 1) (τ : Strategy) (d : Message) (msg₁ : A → Message) (msg₂ : R → Message)
    (reruns : ℕ) (positive : 1 ≤ reruns) (κ : ℝ) : Prop :=
  let dz := Constructions.Spot.ofCore s.design
  let coins := Constructions.Spot.coreCoins s
  let S := coreStatements (assign := assign) (commit := commit) kq q₀ ports wit sound
  let table := Constructions.Spot.coreTable (R := R) T.one T.two
  let x := S.extracted (leafProver g d τ (Constructions.Spot.coreStages first second wide stage design decode₁) turns
    (Sum.elim msg₁ msg₂) S dz) reruns positive
  let ref := Constructions.Spot.reference (x.value dz) (trials (id : Argued.Coins F × Argued.Seed F reruns → _))
  let accepted := fun u : List (A ⊕ R) × (Argued.Coins F × Argued.Seed F reruns) =>
    wins g d τ turns (u.1.map (Sum.elim msg₁ msg₂)) (leafCoins S dz u.1 u.2.1)
  let runs := Constructions.Spot.joint coins (trials (id : Argued.Coins F × Argued.Seed F reruns → _))
  let β := hits runs (Constructions.Spot.Strays table (x.value dz) ref coins [])
  β * β ≤ (Constructions.Spot.slots table coins []).length *
      ((Constructions.Spot.slots table coins []).map (Constructions.Spot.colliding (x.value dz) (trials id))).sum ∧
    hits runs (x.twofold dz table) = 0 ∧
    (¬harmful (fun b => decide (Constructions.Spot.bad table ref coins (Constructions.Spot.coreBlocks s assign) eval []
        (.inl b))) ∨
      (hits runs accepted : ℝ) / runs.length ≤ (δ.numerator : ℝ) / δ.denominator + κ + (β : ℝ) / runs.length)

/-- A sum over a list of lists of at most one element each, every term `k`, is at most the length times `k`. -/
theorem sum_le_length {α γ : Type} (l : List α) (sel : α → List γ) (k : ℕ) (short : ∀ x ∈ l, (sel x).length ≤ 1) :
    (l.map fun x => ((sel x).map fun _ => k).sum).sum ≤ l.length * k := by
  induction l with
  | nil => simp
  | cons x t ih =>
    have one : ((sel x).map fun _ => k).sum ≤ k := by
      have := short x (List.mem_cons_self ..)
      rcases hs : sel x with _ | ⟨y, _ | ⟨y', t'⟩⟩
      · simp
      · simp
      · rw [hs] at this; simp at this
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul]
    have := ih fun x' h => short x' (List.mem_cons_of_mem _ h)
    omega

open Classical in
/-- **`TableCount` as a share of the runs**, through `Spot.allowance_joint`: at a table whose pairs of challenges each
select at most one child and a bound `κ ≥ 0` on Flock's knowledge error at every selected child, the runs charged to
the argument are at most `κ` of the runs and no run reads an entry two ways. -/
theorem TableCount.rate [Fintype Q] {q₀ : Q} {sound : ∀ w j a,
      ((F (kq w j)).table.statement (F (kq w j)).ports).Holds Op.eval a → CircuitStatement.Holds _ eval (wit w j a)}
    {harmful : (B → Bool) → Prop} {δ : ErrorRate} {T : Sampled.Tables s D assign ports}
    {first second : Ask "verifier" Message × ℕ} {wide : ℕ} {stage : Wit → A → List B → Option Message}
    {design : Message → Option ((m : B → ℕ) × SPOT.SamplingDesign A R m)} {decode₁ : Message → Option A}
    {turns : List Turn} {g : Graph Ask 1} {τ : Strategy} {d : Message} {msg₁ : A → Message} {msg₂ : R → Message}
    {reruns : ℕ} {positive : 1 ≤ reruns} {κ : ℝ} (hκ : 0 ≤ κ) (single : ∀ w, (s.selected w).length ≤ 1)
    (count : TableCount q₀ sound harmful δ T first second wide stage design decode₁ turns g τ d msg₁ msg₂ reruns
      positive fun _ _ => κ) :
    TableRate q₀ sound harmful δ T first second wide stage design decode₁ turns g τ d msg₁ msg₂ reruns positive κ := by
  unfold TableCount at count
  unfold TableRate
  intro dz coins S table x ref accepted runs β
  obtain ⟨small, -, survive, charged⟩ := count
  have short : ∀ cs ∈ Constructions.Spot.runs coins, ((dz.selected cs).getD []).length ≤ 1 := by
    intro cs mem
    obtain ⟨a, r, rfl⟩ := Constructions.Spot.mem_runs_core mem
    have one : dz.selected [.inl a, .inr r] = some ((s.selected (a, r)).map Sum.inr) := rfl
    rw [one]
    simpa using single (a, r)
  have none : hits runs (x.twofold dz table) = 0 := hits.zero _ fun u mem => by
    obtain ⟨t, ht, at_⟩ := List.mem_flatMap.mp mem
    obtain ⟨q, -, rfl⟩ := List.mem_map.mp at_
    exact Constructions.Spot.Extracted.not_twofold x dz (short t ht)
  refine ⟨small, none, survive.imp id fun le => ?_⟩
  rw [none] at le
  have N := trials_length (id : Argued.Coins F × Argued.Seed F reruns → _)
  have pairs : (Constructions.Spot.runs coins).length = s.pairs.length := by
    rw [Constructions.Spot.runs_core, List.length_map]
  have size : runs.length = s.pairs.length * Fintype.card (Argued.Coins F × Argued.Seed F reruns) := by
    rw [Constructions.Spot.joint_length, pairs, N]
  have joint := Constructions.Spot.allowance_joint δ coins (trials (id : Argued.Coins F × Argued.Seed F reruns → _))
  rw [pairs] at joint
  have lost := charged.trans (sum_le_length _ _ _ short)
  rw [pairs] at lost
  set n := runs.length
  set c := Fintype.card (Argued.Coins F × Argued.Seed F reruns)
  have allowance : ((δ.allowance n : ℕ) : ℝ) ≤ (δ.numerator : ℝ) / δ.denominator * n := by
    unfold ErrorRate.allowance
    calc ((n * δ.numerator / δ.denominator : ℕ) : ℝ) ≤ ((n * δ.numerator : ℕ) : ℝ) / δ.denominator :=
          Nat.cast_div_le
      _ = (δ.numerator : ℝ) / δ.denominator * n := by push_cast; ring
  have floor : ((s.pairs.length * ⌊κ * c⌋₊ : ℕ) : ℝ) ≤ κ * n := by
    rw [size]
    push_cast
    have := Nat.floor_le (mul_nonneg hκ (Nat.cast_nonneg c))
    nlinarith [Nat.cast_nonneg (α := ℝ) s.pairs.length]
  have total : (hits runs accepted : ℝ) ≤ (δ.numerator : ℝ) / δ.denominator * n + κ * n + β := by
    have := le.trans (Nat.add_le_add_right (Nat.add_le_add_right (Nat.add_le_add_left lost _) _) _)
    have cast : (hits runs accepted : ℝ) ≤ ((δ.allowance n : ℕ) : ℝ) + ((s.pairs.length * ⌊κ * c⌋₊ : ℕ) : ℝ) + β := by
      have := this.trans (Nat.add_le_add_right (Nat.add_le_add_right (Nat.add_le_add_right joint _) _) _)
      exact_mod_cast (by omega : hits runs accepted ≤ δ.allowance n + s.pairs.length * ⌊κ * c⌋₊ + β)
    linarith
  rcases Nat.eq_zero_or_pos n with zero | pos
  · rw [zero, Nat.cast_zero, div_zero, div_zero]
    have : (0 : ℝ) ≤ (δ.numerator : ℝ) / δ.denominator := by positivity
    linarith
  · have hn : (0 : ℝ) < n := by exact_mod_cast pos
    rw [div_le_iff₀ hn, add_mul, add_mul, div_mul_cancel₀ _ hn.ne']
    linarith

/-! ## Sixteen blocks of two at `m = 25` -/

open Classical in
/-- **SPOT over plain Flock at a registered table of sixteen blocks of two and `m = 25`, as a share of the runs.**
The prover `τ` is any prover of Core's composed graph. When some parent is incorrect at the reference trace, the
accepted runs are at most this share of the runs of the joint experiment:

  `31/32 + knowledge25 κ b + β / runs`,

each term once for the run: coverage, 31 of the 32 pairs of challenges; knowledge, Flock's error `knowledge25 κ b`
at `m = 25` and `2^(13+b)` reruns for each selected pair, which is `lost` over the runs; no run reads an entry two
ways (`twofold` is zero); and `β`, the runs that depart from a reference, with `β²` at most the entries times the
pairs of runs that exhibit two values for one. Hypotheses, by kind: no binding of a commitment (collisions are `β`);
a restriction on the prover's computation, `finders`: the finders built from each session prover `τ` gives find a
collision of SHA-512 with probability at most `κ`; and `Prop`s on the registration and the request encoding:
`registered`, `same`, `fixed`, `read₁`, `read₂`, `reads` and `At25` of each instance. -/
theorem rate_registered_25 (C : Q → Child) (R : Child)
    {L : PortLayout (R.table.chain.circuit (2 * (R.table.population / 2)))}
    {key : CircuitStatement (R.table.chain.circuit (2 * (R.table.population / 2))) rowCommitment → Q}
    (accepted : R.table.layout = .ok L) (ok : L.check = true) (sixteen : R.table.population / 2 = 16) [Fintype Q]
    (q₀ : Q) (b : ℕ)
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
      (knowledge25 κ b) fun cs c ω => knows_25 (G := fun q => (C q).instance) _ (h25 _) b _ (finders cs c ω))

end FlockArgument.Spot
