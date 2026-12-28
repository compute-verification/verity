import Proofs.Flock.Argument.Spot.Leaves
import constructions.Spot.Core
import security.Proofs.Protocols.SPOT.Layout

/-!
# SPOT over Flock at Core's stages, and at sixteen blocks of two

Values of `spot_flock` (`Spot/Leaves.lean`). The stages are `Spot.coreStages`: Core's first challenge with the
commitment to the children of the blocks it selects, then the challenge that closes the selection; by
`Spot.spot_core` the graph is Core's `Rounds.spot`. The design is a `SPOT.Table` whose pairs of challenges each select
one child, read as a design of the stages (`Spot.ofCore`).

* `requests_core`: `Requests` at Core's stages, from what Core's decoders read and `Reads` of the one request.
* `spot_flock_core`: the count at Core's stages, with Core's `Coverage` of the table.
* `spot_flock_sixteen`: the count at a layout of sixteen blocks of two children, where at most 31 of the 32 pairs of
  challenges miss an incorrect block.
-/

set_option autoImplicit false

namespace FlockArgument.Spot

open Verity Rounds Rounds.Execution Verity.Flock.Argument Verity.Security

variable {A R B Q Blind Wit : Type} {Op' : ℕ → Type} {width : ℕ} {D : CircuitDescription Op'} {F : Q → Argued}
  {s : SPOT.Table A R B} {assign : D.Gate → Option s.Child} {commit : Commitment Blind width}
  {eval : ∀ {n}, Op' n → Bits n → Bool}

/-- **`Requests` at Core's stages**, for a table whose pairs of challenges each select one child. The declaration
fixes the table's design, the challenge messages `msg₁` and `msg₂` decode to their challenges, and the request Core
encodes for the selected child, after the prover's stage reply, is read as the setting of that child's instance. -/
theorem requests_core (S : Statements F (Constructions.Spot.coreBlocks s assign) commit eval (A ⊕ R))
    (first second : Ask "verifier" Message × ℕ) (wide : ℕ) (stage : Wit → A → List B → Option Message)
    {design : Message → Option ((m : B → ℕ) × SPOT.SamplingDesign A R m)}
    {decode₁ : Message → Option A} {decode₂ : Message → Option R}
    {encode : Message → Message → A → B → ℕ → Option Message} {d : Message}
    (fixed : design d = some s.sampler) (msg₁ : A → Message) (msg₂ : R → Message)
    (read₁ : ∀ a, decode₁ (msg₁ a) = some a) (read₂ : ∀ r, decode₂ (msg₂ r) = some r)
    (child : A × R → s.Child) (single : ∀ w, s.selected w = [child w])
    (reply : List Message → ℕ → Message) (turns : List Turn) (check : List Message → Bool)
    (reads : ∀ (a : A) (r : R) (q : Message),
      encode d (reply [msg₁ a, msg₂ r] 0) a (child (a, r)).1 (child (a, r)).2.val = some q →
      Reads (F (S.key [.inl a, .inr r] (.inr (child (a, r))))).ops
        (F (S.key [.inl a, .inr r] (.inr (child (a, r))))).setting turns check q) :
    Requests (Constructions.Spot.ofCore s.design) S (Constructions.Spot.coreCoins s)
      (Constructions.Spot.coreSelect design decode₁ decode₂ encode none) d
      (fun cs => headMessages (stageKinds (Constructions.Spot.coreStages first second wide stage design decode₁))
        (fun k => (cs.map (Sum.elim msg₁ msg₂))[k]?.getD []) (reply (cs.map (Sum.elim msg₁ msg₂))) 0 0)
      turns check := by
  have asked_single : ∀ (a : A) (r : R) (qs : List Message),
      Constructions.Spot.coreSelect design decode₁ decode₂ encode none
        (d :: headMessages (stageKinds (Constructions.Spot.coreStages first second wide stage design decode₁))
          (fun k => (([.inl a, .inr r] : List (A ⊕ R)).map (Sum.elim msg₁ msg₂))[k]?.getD [])
          (reply (([.inl a, .inr r] : List (A ⊕ R)).map (Sum.elim msg₁ msg₂))) 0 0) = some qs →
      ∃ q, encode d (reply [msg₁ a, msg₂ r] 0) a (child (a, r)).1 (child (a, r)).2.val = some q ∧ qs = [q] :=
    fun a r qs asked => requests_single fixed (read₁ a) (read₂ r) (single (a, r)) asked
  have sel : ∀ (a : A) (r : R),
      (Constructions.Spot.ofCore s.design).selected [.inl a, .inr r] = some [.inr (child (a, r))] := fun a r => by
    have two : s.design.stageTwo a r = some [child (a, r)] := by
      show some (s.selected (a, r)) = _
      rw [single]
    show (s.design.stageTwo a r).map (fun l => l.map (Sum.inr : s.Child → B ⊕ s.Child)) = _
    rw [two]
    rfl
  have zero : ∀ {α : Type} {x y : α} {j : ℕ}, [x][j]? = some y → j = 0 ∧ x = y := fun {α x y j} at_ => by
    have lt := (List.getElem?_eq_some_iff.mp at_).1
    obtain rfl : j = 0 := by simpa using lt
    exact ⟨rfl, by simpa using at_⟩
  refine ⟨fun cs mem qs asked => ?_, fun cs mem sel' selected j j' b b' at_ at' _ => ?_,
    fun cs mem qs sel' asked selected j q b atq atb => ?_⟩
  · obtain ⟨a, r, rfl⟩ := Constructions.Spot.mem_runs_core mem
    obtain ⟨q, -, rfl⟩ := asked_single a r qs asked
    exact ⟨_, sel a r, rfl⟩
  · obtain ⟨a, r, rfl⟩ := Constructions.Spot.mem_runs_core mem
    obtain rfl := Option.some.inj ((sel a r).symm.trans selected)
    rw [(zero at_).1, (zero at').1]
  · obtain ⟨a, r, rfl⟩ := Constructions.Spot.mem_runs_core mem
    obtain ⟨q', encoded, rfl⟩ := asked_single a r qs asked
    obtain rfl := Option.some.inj ((sel a r).symm.trans selected)
    obtain ⟨-, rfl⟩ := zero atq
    obtain ⟨-, rfl⟩ := zero atb
    exact reads a r q' encoded

variable {table : List (A ⊕ R) → List (Verity.Security.Entry D.Gate width)}
  {ref : List (A ⊕ R) → List (List (A ⊕ R)) → Verity.Security.Entry D.Gate width → Option (List Bool)}

open Classical in
/-- **SPOT over Flock at Core's stages: a COUNT against any prover of Core's composed graph.** `spot_flock` at the
stages of Core's `Rounds.spot` and a table `s` whose pairs of challenges each select one child, with Core's
`Coverage` of the table at the rate `δ`. The prover `τ` is any prover of the graph Core compiles from `spot` with
Flock's session for each of `n` requests. The terms: `δ`'s allowance of the pairs of challenges for each trial;
`lost`, at most `⌊e · |Ω|⌋` for each pair of challenges, `e` Flock's knowledge error at the selected child's instance
over every session prover `τ` can be there; and the collisions `twofold` and `β`. -/
theorem spot_flock_core [Fintype Q] {harmful : (B → Bool) → Prop} {δ : ErrorRate}
    (coverage : Security.Coverage s.design s.first s.second harmful δ)
    (witness : Ask "prover" Wit) (first second : Ask "verifier" Message × ℕ) (wide : ℕ)
    (stage : Wit → A → List B → Option Message)
    {design : Message → Option ((m : B → ℕ) × SPOT.SamplingDesign A R m)}
    {decode₁ : Message → Option A} {decode₂ : Message → Option R}
    {encode : Message → Message → A → B → ℕ → Option Message}
    (widths : ℕ → ℕ) (turns : List Turn) (check : List Message → Bool) (n : ℕ) {g : Graph Ask 1}
    (prepared : (normalize (Rounds.spot witness first second wide stage design decode₁ decode₂ encode n
      (fun _ => moves widths turns check) none)).graph = .ok g)
    (τ : Strategy) (d : Message) (fixed : design d = some s.sampler) (msg₁ : A → Message) (msg₂ : R → Message)
    (read₁ : ∀ a, decode₁ (msg₁ a) = some a) (read₂ : ∀ r, decode₂ (msg₂ r) = some r)
    (child : A × R → s.Child) (single : ∀ w, s.selected w = [child w])
    (S : Statements F (Constructions.Spot.coreBlocks s assign) commit eval (A ⊕ R))
    (total : S.Total (Constructions.Spot.ofCore s.design) (Constructions.Spot.coreCoins s))
    (reads : ∀ (a : A) (r : R) (q : Message),
      encode d (headReply g d τ [msg₁ a, msg₂ r] 0) a (child (a, r)).1 (child (a, r)).2.val = some q →
      Reads (F (S.key [.inl a, .inr r] (.inr (child (a, r))))).ops
        (F (S.key [.inl a, .inr r] (.inr (child (a, r))))).setting turns check q)
    (reruns : ℕ) (positive : 1 ≤ reruns)
    (T : Constructions.Spot.Tables (Constructions.Spot.ofCore s.design) (Constructions.Spot.coreBlocks s assign)
      (S.extracted (leafProver g d τ (Constructions.Spot.coreStages first second wide stage design decode₁) turns
        (Sum.elim msg₁ msg₂) S (Constructions.Spot.ofCore s.design)) reruns positive) table (Constructions.Spot.coreCoins s))
    (ported : Constructions.Spot.Ported (Constructions.Spot.ofCore s.design) (Constructions.Spot.coreBlocks s assign)
      (S.extracted (leafProver g d τ (Constructions.Spot.coreStages first second wide stage design decode₁) turns
        (Sum.elim msg₁ msg₂) S (Constructions.Spot.ofCore s.design)) reruns positive) (Constructions.Spot.coreCoins s))
    (few : Constructions.Spot.Few table ((S.extracted (leafProver g d τ
        (Constructions.Spot.coreStages first second wide stage design decode₁) turns (Sum.elim msg₁ msg₂) S
        (Constructions.Spot.ofCore s.design)) reruns positive).value (Constructions.Spot.ofCore s.design))
      (trials id) ref (Constructions.Spot.coreCoins s))
    (e : List (A ⊕ R) → B ⊕ s.Child → ℝ)
    (knows : ∀ cs b ω, (F (S.key cs b)).bound reruns (leafProver g d τ
      (Constructions.Spot.coreStages first second wide stage design decode₁) turns (Sum.elim msg₁ msg₂) S
      (Constructions.Spot.ofCore s.design) cs b ω) ≤ e cs b) :
    let dz := Constructions.Spot.ofCore s.design
    let coins := Constructions.Spot.coreCoins s
    let x := S.extracted (leafProver g d τ (Constructions.Spot.coreStages first second wide stage design decode₁) turns
      (Sum.elim msg₁ msg₂) S dz) reruns positive
    let accepted := fun u : List (A ⊕ R) × (Argued.Coins F × Argued.Seed F reruns) =>
      wins g d τ turns (u.1.map (Sum.elim msg₁ msg₂)) (leafCoins S dz u.1 u.2.1)
    let runs := Constructions.Spot.joint coins (trials (id : Argued.Coins F × Argued.Seed F reruns → _))
    let β := hits runs (Constructions.Spot.Strays table (x.value dz) ref coins [])
    let lost := hits runs fun u => accepted u ∧ x.lost dz u
    let twofold := hits runs (x.twofold dz table)
    β * β ≤ (Constructions.Spot.slots table coins []).length *
        ((Constructions.Spot.slots table coins []).map (Constructions.Spot.colliding (x.value dz) (trials id))).sum ∧
      hits runs (fun u => accepted u ∧ Constructions.Spot.Unexplained dz (Constructions.Spot.coreBlocks s assign) x table ref
        coins u.1) ≤ lost + twofold + β ∧
      (¬harmful (fun b => decide (Constructions.Spot.bad table ref coins (Constructions.Spot.coreBlocks s assign) eval []
          (.inl b))) ∨
        hits runs accepted ≤ δ.allowance (s.first.flatMap fun a => s.second.map (Prod.mk a)).length *
          (trials (id : Argued.Coins F × Argued.Seed F reruns → _)).length + lost + twofold + β) ∧
      lost ≤ ((Constructions.Spot.runs coins).map fun cs => (((dz.selected cs).getD []).map fun b =>
        ⌊e cs b * Fintype.card (Argued.Coins F × Argued.Seed F reruns)⌋₊).sum).sum :=
  spot_flock (harmful := fun bad => harmful fun b => decide (bad (.inl b)))
    ((Constructions.Spot.coverage_core coverage).kid_mono (kid' := (Constructions.Spot.coreBlocks s assign).kid)
      fun b b' child => by
        match b', child with
        | .inr j, child => cases child; rfl)
    Constructions.Spot.refined_core witness (Constructions.Spot.coreStages first second wide stage design decode₁)
    (Constructions.Spot.coreSelect design decode₁ decode₂ encode none) widths turns check n prepared τ d
    (Sum.elim msg₁ msg₂) rfl S total
    (requests_core S first second wide stage fixed msg₁ msg₂ read₁ read₂ child single (headReply g d τ) turns check
      reads)
    reruns positive T ported few e knows

/-! ## Every layout check discharged at a table -/

section Table

variable (kq : A × R → s.Child → Q) (q₀ : Q) (ports : A × R → s.Child → Ports D.Gate width)
  (wit : ∀ w j, ((F (kq w j)).table.statement (F (kq w j)).ports).Witness →
    (⟨(s.partition assign).child j.1 j.2, ports w j⟩ : CircuitStatement D commit).Witness)
  (sound : ∀ w j a, ((F (kq w j)).table.statement (F (kq w j)).ports).Holds Op.eval a →
    CircuitStatement.Holds _ eval (wit w j a))

/-- The instance of a selected child of the table, by the stages' challenges and blocks. -/
def coreKey : List (A ⊕ R) → B ⊕ s.Child → Q
  | [.inl a, .inr r], .inr j => kq (a, r) j
  | _, _ => q₀

/-- Core's ports with no witness: what `Spot.coreExtracted` reads the ports of. -/
def portsOnly : Sampled.Extracted s Unit D assign commit eval :=
  ⟨ports, fun _ _ _ => none, fun _ _ _ _ h => nomatch h⟩

/-- **A table's children as Flock statements**: the child `j` selected by the challenges `a`, `r` is proved by the
instance at `kq (a, r) j`, with the ports `ports (a, r) j` and the witness map `wit`. -/
def coreStatements : Statements F (Constructions.Spot.coreBlocks s assign) commit eval (A ⊕ R) where
  key := coreKey kq q₀
  ports := (Constructions.Spot.coreExtracted (portsOnly (assign := assign) (commit := commit) (eval := eval) ports)).ports
  witness cs b := match cs, b with
    | [.inl a, .inr r], .inr j => fun w => some (wit (a, r) j w)
    | _, _ => fun _ => none
  holds cs b := match cs, b with
    | [.inl a, .inr r], .inr j => fun w c h found => by
      cases found
      exact sound (a, r) j w h
    | [.inl _, .inr _], .inl _ => fun _ _ _ h => nomatch h
    | [], _ => fun _ _ _ h => nomatch h
    | [.inl _], _ => fun _ _ _ h => nomatch h
    | [.inr _], _ => fun _ _ _ h => nomatch h
    | .inr _ :: _ :: _, _ => fun _ _ _ h => nomatch h
    | .inl _ :: .inl _ :: _, _ => fun _ _ _ h => nomatch h
    | .inl _ :: .inr _ :: _ :: _, .inl _ => fun _ _ _ h => nomatch h
    | .inl _ :: .inr _ :: _ :: _, .inr _ => fun _ _ _ h => nomatch h

/-- Every selected child's witness is read. -/
theorem total_core :
    (coreStatements kq q₀ ports wit sound).Total (Constructions.Spot.ofCore s.design) (Constructions.Spot.coreCoins s) := by
  intro cs mem sel selected b hb w _
  obtain ⟨a, r, rfl⟩ := Constructions.Spot.mem_runs_core mem
  cases selected
  obtain ⟨j, -, rfl⟩ := List.mem_map.mp hb
  rfl

variable {kq q₀ ports wit sound}

open Classical in
/-- **The count of SPOT over Flock at Core's stages and a table**, as `spot_flock_table` concludes it. With `β` the
runs that depart from a reference, `lost` the runs accepted with no witness extracted and `twofold` the runs that read
an entry two ways: `β²` is at most the entries times the pairs of runs that share an entry and exhibit two values;
the runs accepted with a selected child unexplained are at most `lost + twofold + β`; either the parents incorrect at
the declaration's reference trace are not harmful, or the accepted runs are at most `δ`'s allowance of the pairs of
challenges for each trial and the same three terms; and `lost` is at most `⌊e · |Ω|⌋` for each pair of challenges. -/
def TableCount [Fintype Q] (q₀ : Q) (sound : ∀ w j a,
      ((F (kq w j)).table.statement (F (kq w j)).ports).Holds Op.eval a → CircuitStatement.Holds _ eval (wit w j a))
    (harmful : (B → Bool) → Prop) (δ : ErrorRate) (T : Sampled.Tables s D assign ports)
    (first second : Ask "verifier" Message × ℕ) (wide : ℕ) (stage : Wit → A → List B → Option Message)
    (design : Message → Option ((m : B → ℕ) × SPOT.SamplingDesign A R m)) (decode₁ : Message → Option A)
    (turns : List Turn) (g : Graph Ask 1) (τ : Strategy) (d : Message) (msg₁ : A → Message) (msg₂ : R → Message)
    (reruns : ℕ) (positive : 1 ≤ reruns) (e : List (A ⊕ R) → B ⊕ s.Child → ℝ) : Prop :=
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
  let lost := hits runs fun u => accepted u ∧ x.lost dz u
  let twofold := hits runs (x.twofold dz table)
  β * β ≤ (Constructions.Spot.slots table coins []).length *
      ((Constructions.Spot.slots table coins []).map (Constructions.Spot.colliding (x.value dz) (trials id))).sum ∧
    hits runs (fun u => accepted u ∧ Constructions.Spot.Unexplained dz (Constructions.Spot.coreBlocks s assign) x table ref
      coins u.1) ≤ lost + twofold + β ∧
    (¬harmful (fun b => decide (Constructions.Spot.bad table ref coins (Constructions.Spot.coreBlocks s assign) eval []
        (.inl b))) ∨
      hits runs accepted ≤ δ.allowance (s.first.flatMap fun a => s.second.map (Prod.mk a)).length *
        (trials (id : Argued.Coins F × Argued.Seed F reruns → _)).length + lost + twofold + β) ∧
    lost ≤ ((Constructions.Spot.runs coins).map fun cs => (((dz.selected cs).getD []).map fun b =>
      ⌊e cs b * Fintype.card (Argued.Coins F × Argued.Seed F reruns)⌋₊).sum).sum

open Classical in
/-- **SPOT over Flock at Core's stages, with every layout check discharged from Core's: a COUNT against any prover
of Core's composed graph.** `spot_flock_core` at the statements `coreStatements`, where the hypotheses of `spot_flock`
that are checks of the layout hold together: `Spot.Refined` (`Spot.refined_core`), `Spot.Tables` and `Spot.Ported`
(from Core's `Tables` and `Ported` of the same ports, `Spot.tables_core` and `Spot.ported_core`), `Requests`
(`requests_core`), `Total` (`total_core`) and `Spot.Few` at the library's reference (`Spot.reference_few`). What is
left: Core's `Coverage`, `Tables` and `Ported` of the table, `Reads` of each request, and the bound `e` on Flock's
knowledge error. -/
theorem spot_flock_table [Fintype Q] {harmful : (B → Bool) → Prop} {δ : ErrorRate}
    (coverage : Security.Coverage s.design s.first s.second harmful δ)
    (T : Sampled.Tables s D assign ports) (ported : Sampled.Ported s D assign ports)
    (witness : Ask "prover" Wit) (first second : Ask "verifier" Message × ℕ) (wide : ℕ)
    (stage : Wit → A → List B → Option Message)
    {design : Message → Option ((m : B → ℕ) × SPOT.SamplingDesign A R m)}
    {decode₁ : Message → Option A} {decode₂ : Message → Option R}
    {encode : Message → Message → A → B → ℕ → Option Message}
    (widths : ℕ → ℕ) (turns : List Turn) (check : List Message → Bool) (n : ℕ) {g : Graph Ask 1}
    (prepared : (normalize (Rounds.spot witness first second wide stage design decode₁ decode₂ encode n
      (fun _ => moves widths turns check) none)).graph = .ok g)
    (τ : Strategy) (d : Message) (fixed : design d = some s.sampler) (msg₁ : A → Message) (msg₂ : R → Message)
    (read₁ : ∀ a, decode₁ (msg₁ a) = some a) (read₂ : ∀ r, decode₂ (msg₂ r) = some r)
    (child : A × R → s.Child) (single : ∀ w, s.selected w = [child w])
    (reads : ∀ (a : A) (r : R) (q : Message),
      encode d (headReply g d τ [msg₁ a, msg₂ r] 0) a (child (a, r)).1 (child (a, r)).2.val = some q →
      Reads (F (kq (a, r) (child (a, r)))).ops (F (kq (a, r) (child (a, r)))).setting turns check q)
    (reruns : ℕ) (positive : 1 ≤ reruns) (e : List (A ⊕ R) → B ⊕ s.Child → ℝ)
    (knows : ∀ cs b ω, (F (coreKey kq q₀ cs b)).bound reruns (leafProver g d τ
      (Constructions.Spot.coreStages first second wide stage design decode₁) turns (Sum.elim msg₁ msg₂)
      (coreStatements kq q₀ ports wit sound) (Constructions.Spot.ofCore s.design) cs b ω) ≤ e cs b) :
    TableCount q₀ sound harmful δ T first second wide stage design decode₁ turns g τ d msg₁ msg₂ reruns positive
      e := by
  unfold TableCount
  exact
    have t := Constructions.Spot.tables_core (portsOnly (assign := assign) (commit := commit) (eval := eval) ports) T
    have p := Constructions.Spot.ported_core (portsOnly (assign := assign) (commit := commit) (eval := eval) ports) ported
    spot_flock_core coverage witness first second wide stage widths turns check n prepared τ d fixed msg₁ msg₂ read₁
      read₂ child single (coreStatements kq q₀ ports wit sound) (total_core kq q₀ ports wit sound) reads reruns positive
      ⟨t.separate, t.shared⟩ p (Constructions.Spot.reference_few _ _ _ _) e knows

end Table

/-! ## Sixteen blocks of two children

The design of a layout `L` with sixteen blocks of two children is a value of the table above: each pair of challenges
selects the one child it names, and `L.coverage_pairs` is Core's `Coverage` at 31 of 32. So `spot_flock_core` at
`L.coverage_pairs blocks children`, with `requests_sixteen`, is the count at this design, and its first term is 31 for
each trial (`allowance_sixteen`). -/

section Sixteen

open Verity.Security.Sampled

variable (L : PortLayout D)

/-- Each pair of challenges of the layout's design selects the one child it names. -/
theorem single_sixteen (w : Fin L.blocks × Fin L.children) : L.design.selected w = [⟨w.1, w.2⟩] := rfl

/-- **`Requests` at Core's stages and the layout's design.** -/
theorem requests_sixteen (S : Statements F (Constructions.Spot.coreBlocks L.design L.owner) commit eval
      (Fin L.blocks ⊕ Fin L.children))
    (first second : Ask "verifier" Message × ℕ) (wide : ℕ)
    (stage : Wit → Fin L.blocks → List (Fin L.blocks) → Option Message)
    {design : Message → Option ((m : Fin L.blocks → ℕ) × SPOT.SamplingDesign (Fin L.blocks) (Fin L.children) m)}
    {decode₁ : Message → Option (Fin L.blocks)} {decode₂ : Message → Option (Fin L.children)}
    {encode : Message → Message → Fin L.blocks → Fin L.blocks → ℕ → Option Message} {d : Message}
    (fixed : design d = some L.design.sampler) (msg₁ : Fin L.blocks → Message) (msg₂ : Fin L.children → Message)
    (read₁ : ∀ a, decode₁ (msg₁ a) = some a) (read₂ : ∀ r, decode₂ (msg₂ r) = some r)
    (reply : List Message → ℕ → Message) (turns : List Turn) (check : List Message → Bool)
    (reads : ∀ (a : Fin L.blocks) (r : Fin L.children) (q : Message),
      encode d (reply [msg₁ a, msg₂ r] 0) a a r.val = some q →
      Reads (F (S.key [.inl a, .inr r] (.inr ⟨a, r⟩))).ops (F (S.key [.inl a, .inr r] (.inr ⟨a, r⟩))).setting turns
        check q) :
    Requests (Constructions.Spot.ofCore L.design.design) S (Constructions.Spot.coreCoins L.design)
      (Constructions.Spot.coreSelect design decode₁ decode₂ encode none) d
      (fun cs => headMessages (stageKinds (Constructions.Spot.coreStages first second wide stage design decode₁))
        (fun k => (cs.map (Sum.elim msg₁ msg₂))[k]?.getD []) (reply (cs.map (Sum.elim msg₁ msg₂))) 0 0)
      turns check :=
  requests_core S first second wide stage fixed msg₁ msg₂ read₁ read₂ (fun w => ⟨w.1, w.2⟩) (single_sixteen L) reply
    turns check reads

/-- With sixteen blocks of two children there are 32 pairs of challenges, and the allowance at 31 of 32 is 31: the
first term of `spot_flock_core` at `L.coverage_pairs` is 31 for each trial. -/
theorem allowance_sixteen (blocks : L.blocks = 16) (children : L.children = 2) :
    (⟨31, 32⟩ : ErrorRate).allowance
      (L.design.first.flatMap fun a => L.design.second.map (Prod.mk a)).length = 31 := by
  have size : (L.design.first.flatMap fun a => L.design.second.map (Prod.mk a)).length = 32 := by
    simp [PortLayout.design, List.length_flatMap, List.map_const', List.sum_replicate_nat, blocks, children]
  rw [size]
  rfl

end Sixteen

end FlockArgument.Spot
