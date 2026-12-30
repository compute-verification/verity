module

public import Proofs.Constructions.Chance
public import Proofs.Constructions.Flock.Spot.Leaves
public import constructions.Spot.Core

/-!
# SPOT over Flock at Core's stages and a table

`spot_flock` (`Spot/Leaves.lean`) at `coreStages`, whose graph is Core's `Rounds.spot` (`spot_core`), and a `SPOT.Table`
whose pairs of challenges each select one child, with every layout check discharged: as a count (`spot_flock_table`),
as a share of the runs (`TableCount.rate`) and as Core's `Extracted.Bounded` (`spot_flock_bounded`).
-/

@[expose] public section

set_option autoImplicit false

namespace FlockArgument.Spot

open Verity Rounds Rounds.Execution Verity.Flock.Argument Verity.Security
open Constructions.Spot (Strays reference joint slots colliding bad ofCore coreBlocks coreCoins coreStages coreSelect
  coreTable coreExtracted)
open Constructions.Common (vectors)

variable {A R B Q Blind Wit : Type} {Op' : ℕ → Type} {width : ℕ} {D : CircuitDescription Op'} {F : Q → Argued}
  {s : SPOT.Table A R B} {assign : D.Gate → Option s.Child} {commit : Commitment Blind width}
  {eval : ∀ {n}, Op' n → Bits n → Bool}

/-! ## The children of a table as Flock statements -/

section Statements

variable (kq : A × R → s.Child → Q) (q₀ : Q) (ports : A × R → s.Child → Ports D.Gate width)
  (wit : ∀ w j, ((F (kq w j)).table.statement (F (kq w j)).ports).Witness →
    (⟨(s.partition assign).child j.1 j.2, ports w j⟩ : CircuitStatement D commit).Witness)
  (sound : ∀ w j a, ((F (kq w j)).table.statement (F (kq w j)).ports).Holds Op.eval a →
    CircuitStatement.Holds _ eval (wit w j a))

/-- The instance of a selected child of the table, by the stages' challenges and blocks. -/
def coreKey : List (A ⊕ R) → B ⊕ s.Child → Q
  | [.inl a, .inr r], .inr j => kq (a, r) j
  | _, _ => q₀

/-- Core's ports with no witness: what `Constructions.Spot.coreExtracted` reads the ports of. -/
def portsOnly : Sampled.Extracted s Unit D assign commit eval :=
  ⟨ports, fun _ _ _ => none, fun _ _ _ _ h => nomatch h⟩

/-- **A table's children as Flock statements**: the child `j` selected by the challenges `a`, `r` is proved by the
instance at `kq (a, r) j`, with the ports `ports (a, r) j` and the witness map `wit`. -/
def coreStatements : Statements F (coreBlocks s assign) commit eval (A ⊕ R) where
  key := coreKey kq q₀
  ports := (coreExtracted (portsOnly (assign := assign) (commit := commit) (eval := eval) ports)).ports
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
    (coreStatements kq q₀ ports wit sound).Total (ofCore s.design) (coreCoins s) := by
  intro cs mem sel selected b hb w _
  obtain ⟨a, r, rfl⟩ := Constructions.Spot.mem_runs_core mem
  cases selected
  obtain ⟨j, -, rfl⟩ := List.mem_map.mp hb
  rfl

end Statements

/-! ## The conclusion and its proof -/

variable {kq : A × R → s.Child → Q} {ports : A × R → s.Child → Ports D.Gate width}
  {wit : ∀ w j, ((F (kq w j)).table.statement (F (kq w j)).ports).Witness →
    (⟨(s.partition assign).child j.1 j.2, ports w j⟩ : CircuitStatement D commit).Witness}

section Extracted

variable (q₀ : Q) (sound : ∀ w j a,
    ((F (kq w j)).table.statement (F (kq w j)).ports).Holds Op.eval a → CircuitStatement.Holds _ eval (wit w j a))
  (σ : List (A ⊕ R) → B ⊕ s.Child → Argued.Coins F → Rounds.Reply Ask) (reruns : ℕ) (positive : 1 ≤ reruns)

/-- **What Flock's extractor returns, as Core's `Extracted`**: the table's ports, and for each pair of challenges, run
and child what `Statements.extracted` returns there. -/
noncomputable def flockExtracted :
    Sampled.Extracted s (Argued.Coins F × Argued.Seed F reruns) D assign commit eval where
  ports := ports
  witness w q j := ((coreStatements (commit := commit) (eval := eval) kq q₀ ports wit sound).extracted σ reruns
    positive).witness ([.inl w.1, .inr w.2], q) (.inr j)
  holds w q j a h := ((coreStatements (commit := commit) (eval := eval) kq q₀ ports wit sound).extracted σ reruns
    positive).holds ([.inl w.1, .inr w.2], q) (.inr j) a h

/-- `Statements.extracted` at a table's children is `coreExtracted` of `flockExtracted`: it returns no witness at any
other challenges, nor at a parent. -/
theorem extracted_core :
    coreExtracted (flockExtracted (commit := commit) (eval := eval) q₀ sound σ reruns positive) =
      (coreStatements kq q₀ ports wit sound).extracted σ reruns positive := by
  have same : (coreExtracted (flockExtracted (commit := commit) (eval := eval) q₀ sound σ reruns positive)).witness =
      ((coreStatements (commit := commit) (eval := eval) kq q₀ ports wit sound).extracted σ reruns positive).witness := by
    funext u b
    rcases u with ⟨_ | ⟨_ | _, _ | ⟨_ | _, _ | _⟩⟩, _⟩ <;> cases b <;> first
      | rfl
      | exact (Option.bind_eq_none_iff.mpr fun w _ => by split <;> rfl).symm
  unfold Statements.extracted coreExtracted at *
  congr 1

end Extracted

section Conclusion

variable [Fintype Q] (q₀ : Q) (sound : ∀ w j a,
    ((F (kq w j)).table.statement (F (kq w j)).ports).Holds Op.eval a → CircuitStatement.Holds _ eval (wit w j a))
  (harmful : (B → Bool) → Prop) (δ : ErrorRate) (T : Sampled.Tables s D assign ports)
  (first second : Ask "verifier" Message × ℕ) (wide : ℕ) (stage : Wit → A → List B → Option Message)
  (design : Message → Option ((m : B → ℕ) × SPOT.SamplingDesign A R m)) (decode₁ : Message → Option A)
  (turns : List Turn) (g : Protocol (Local Ask) (Fin 1) Unit) (τ : Strategy) (d : Message) (msg₁ : A → Message) (msg₂ : R → Message)
  (reruns : ℕ) (positive : 1 ≤ reruns)

open Classical in
/-- **What `spot_flock_table` concludes**: `Counted` at Core's stages and the table, its harmful sets those of parents
and its allowance `δ`'s for each trial. -/
def TableCount (e : List (A ⊕ R) → B ⊕ s.Child → ℝ) : Prop :=
  let dz := ofCore s.design
  let S := coreStatements (assign := assign) (commit := commit) kq q₀ ports wit sound
  let x := S.extracted (leafProver g d τ (coreStages first second wide stage design decode₁) turns
    (Sum.elim msg₁ msg₂) S dz) reruns positive
  Counted dz x (coreTable T.one T.two) (reference (x.value dz) (trials id))
    (coreCoins s) (fun bad => harmful fun b => decide (bad (.inl b)))
    (δ.allowance (s.first.flatMap fun a => s.second.map (Prod.mk a)).length)
    (fun u => wins g d τ turns (u.1.map (Sum.elim msg₁ msg₂)) (leafCoins S dz u.1 u.2.1)) e

open Classical in
/-- **The share of accepted runs at Core's stages and a table**: the bound on `β²`, no run reading an entry two ways,
and no harmful incorrect parent or the accepted runs at most the share `δ`, `κ` and `β` over the runs. -/
def TableRate (κ : ℝ) : Prop :=
  let dz := ofCore s.design
  let coins := coreCoins s
  let S := coreStatements (assign := assign) (commit := commit) kq q₀ ports wit sound
  let table := coreTable (R := R) T.one T.two
  let x := S.extracted (leafProver g d τ (coreStages first second wide stage design decode₁) turns
    (Sum.elim msg₁ msg₂) S dz) reruns positive
  let ref := reference (x.value dz) (trials (id : Argued.Coins F × Argued.Seed F reruns → _))
  let accepted := fun u : List (A ⊕ R) × (Argued.Coins F × Argued.Seed F reruns) =>
    wins g d τ turns (u.1.map (Sum.elim msg₁ msg₂)) (leafCoins S dz u.1 u.2.1)
  let runs := joint coins (trials (id : Argued.Coins F × Argued.Seed F reruns → _))
  let β := hits runs (Strays table (x.value dz) ref coins [])
  β * β ≤ (slots table coins []).length *
      ((slots table coins []).map (colliding (x.value dz) (trials id))).sum ∧
    hits runs (x.twofold dz table) = 0 ∧
    (¬harmful (fun b => decide (bad table ref coins (coreBlocks s assign) eval []
        (.inl b))) ∨
      Claims.Pr (fun i : Fin runs.length => accepted runs[i]) ≤ (δ.numerator : ℝ) / δ.denominator + κ +
        Claims.Pr fun i : Fin runs.length => Strays table (x.value dz) ref coins [] runs[i])

end Conclusion

variable {first second : Ask "verifier" Message × ℕ} {wide : ℕ} {stage : Wit → A → List B → Option Message}
  {design : Message → Option ((m : B → ℕ) × SPOT.SamplingDesign A R m)} {decode₁ : Message → Option A}
  {decode₂ : Message → Option R} {encode : Message → Message → A → B → ℕ → Option Message}
  {turns : List Turn} {check : List Message → Bool} {d : Message} {msg₁ : A → Message} {msg₂ : R → Message}
  {child : A × R → s.Child}

/-- **The requests of a pair of challenges that selects one child.** If the design is the table `s` and the challenge
messages decode to `a` and `r`, which select the one child `j`, Core prepares the one request encoded for `j`. -/
theorem requests_single {x t y : Message} {a : A} {r : R} {j : s.Child}
    (fixed : design d = some s.sampler) (first_read : decode₁ x = some a) (second_read : decode₂ y = some r)
    (single : s.selected (a, r) = [j]) {qs : List Message}
    (asked : spotRequests design decode₁ decode₂ encode none d x t y = some qs) :
    ∃ q, encode d t a j.1 j.2.val = some q ∧ qs = [q] := by
  simp only [spotRequests, fixed, SPOT.Table.sampler, first_read, second_read] at asked
  change (s.design.statements a r (fun b k => encode d t a b k.val)).bind (packStatements none) = some qs at asked
  obtain ⟨ms, made, packed⟩ := Option.bind_eq_some_iff.mp asked
  cases packed
  have listed : s.design.statements a r (fun b k => encode d t a b k.val) =
      (encode d t a j.1 j.2.val).bind fun q => some [q] := by
    simp only [SPOT.SamplingDesign.statements, SPOT.Table.design, single]
    cases encoded : encode d t a j.1 j.2.val <;> simp [encoded]
  rw [listed] at made
  obtain ⟨q, encoded, same⟩ := Option.bind_eq_some_iff.mp made
  cases same
  exact ⟨q, encoded, rfl⟩

/-- **`Requests` at Core's stages**, at a table whose pairs of challenges each select one child: the design is fixed,
`msg₁` and `msg₂` decode, and the selected child's request is read as its instance's setting. -/
theorem requests_core (S : Statements F (coreBlocks s assign) commit eval (A ⊕ R))
    (fixed : design d = some s.sampler) (read₁ : ∀ a, decode₁ (msg₁ a) = some a)
    (read₂ : ∀ r, decode₂ (msg₂ r) = some r) (single : ∀ w, s.selected w = [child w])
    (reply : List Message → ℕ → Message)
    (reads : ∀ (a : A) (r : R) (q : Message),
      encode d (reply [msg₁ a, msg₂ r] 0) a (child (a, r)).1 (child (a, r)).2.val = some q →
      Reads (F (S.key [.inl a, .inr r] (.inr (child (a, r))))).ops
        (F (S.key [.inl a, .inr r] (.inr (child (a, r))))).setting turns check q) :
    Requests (ofCore s.design) S (coreCoins s)
      (coreSelect design decode₁ decode₂ encode none) d
      (fun cs => headMessages (stageKinds (coreStages first second wide stage design decode₁))
        (fun k => (cs.map (Sum.elim msg₁ msg₂))[k]?.getD []) (reply (cs.map (Sum.elim msg₁ msg₂))))
      turns check := by
  have asked_single : ∀ (a : A) (r : R) (qs : List Message),
      coreSelect design decode₁ decode₂ encode none
        (d :: headMessages (stageKinds (coreStages first second wide stage design decode₁))
          (fun k => (([.inl a, .inr r] : List (A ⊕ R)).map (Sum.elim msg₁ msg₂))[k]?.getD [])
          (reply (([.inl a, .inr r] : List (A ⊕ R)).map (Sum.elim msg₁ msg₂)))) = some qs →
      ∃ q, encode d (reply [msg₁ a, msg₂ r] 0) a (child (a, r)).1 (child (a, r)).2.val = some q ∧ qs = [q] :=
    fun a r qs asked => requests_single fixed (read₁ a) (read₂ r) (single (a, r)) asked
  have sel : ∀ (a : A) (r : R),
      (ofCore s.design).selected [.inl a, .inr r] = some [.inr (child (a, r))] := fun a r => by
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

variable [Fintype Q] {q₀ : Q} {sound : ∀ w j a,
    ((F (kq w j)).table.statement (F (kq w j)).ports).Holds Op.eval a → CircuitStatement.Holds _ eval (wit w j a)}
  {harmful : (B → Bool) → Prop} {δ : ErrorRate} {T : Sampled.Tables s D assign ports} {g : Protocol (Local Ask) (Fin 1) Unit} {τ : Strategy}
  {reruns : ℕ} {positive : 1 ≤ reruns}

section Conclusions

variable (coverage : Security.Coverage s.design s.first s.second harmful δ)
  (ported : Sampled.Ported s D assign ports) (witness : Ask "prover" Wit) (widths : ℕ → ℕ) (n : ℕ)
  (prepared : normalize (Rounds.spot witness first second wide stage design decode₁ decode₂ encode n
      (fun _ => moves widths turns check) none) = g)
  (fixed : design d = some s.sampler) (read₁ : ∀ a, decode₁ (msg₁ a) = some a)
  (read₂ : ∀ r, decode₂ (msg₂ r) = some r) (single : ∀ w, s.selected w = [child w])
  (reads : ∀ (a : A) (r : R) (q : Message),
      encode d (headReply g d τ [msg₁ a, msg₂ r] 0) a (child (a, r)).1 (child (a, r)).2.val = some q →
      Reads (F (kq (a, r) (child (a, r)))).ops (F (kq (a, r) (child (a, r)))).setting turns check q)
  {e : List (A ⊕ R) → B ⊕ s.Child → ℝ}
  (knows : ∀ cs b ω, (F (coreKey kq q₀ cs b)).bound reruns (leafProver g d τ
      (coreStages first second wide stage design decode₁) turns (Sum.elim msg₁ msg₂)
      (coreStatements kq q₀ ports wit sound) (ofCore s.design) cs b ω) ≤ e cs b)
include coverage ported prepared fixed read₁ read₂ single reads knows

open Classical in
/-- **SPOT over Flock at Core's stages, every layout check discharged: a COUNT against any prover `τ`.** Left: Core's
`Coverage`, `Tables` and `Ported` of the table, `Reads`, and `e` at the session provers `τ` gives. -/
theorem spot_flock_table :
    TableCount q₀ sound harmful δ T first second wide stage design decode₁ turns g τ d msg₁ msg₂ reruns positive
      e := by
  rw [Constructions.Spot.spot_core] at prepared
  unfold TableCount
  have t := Constructions.Spot.tables_core (portsOnly (assign := assign) (commit := commit) (eval := eval) ports) T
  exact spot_flock (harmful := fun bad => harmful fun b => decide (bad (.inl b)))
    ((Constructions.Spot.coverage_core coverage).kid_mono (kid' := (coreBlocks s assign).kid)
      fun b b' child => by
        match b', child with
        | .inr j, child => cases child; rfl)
    Constructions.Spot.refined_core witness (coreStages first second wide stage design decode₁)
    (coreSelect design decode₁ decode₂ encode none) widths turns check n prepared τ d (Sum.elim msg₁ msg₂) rfl
    (coreStatements kq q₀ ports wit sound) (total_core kq q₀ ports wit sound)
    (requests_core _ fixed read₁ read₂ single (headReply g d τ) reads) reruns positive ⟨t.separate, t.shared⟩
    (Constructions.Spot.ported_core (portsOnly (assign := assign) (commit := commit) (eval := eval) ports) ported)
    (Constructions.Spot.reference_few _ _ _ _) e knows

open Classical in
/-- **Core's `Extracted.Bounded` for SPOT over Flock**, from the hypotheses of `spot_flock_table`: Core's conclusion of
two-stage SPOT, for what Flock's extractor returns (`flockExtracted`), against any prover `τ` of the composed graph. The
runs charged to the argument are at most `⌊e · |Ω|⌋` for each pair of challenges and child it selects. -/
theorem spot_flock_bounded :
    let S := coreStatements (assign := assign) (commit := commit) kq q₀ ports wit sound
    let σ := leafProver g d τ (coreStages first second wide stage design decode₁) turns (Sum.elim msg₁ msg₂) S
      (ofCore s.design)
    (flockExtracted (commit := commit) q₀ sound σ reruns positive).Bounded harmful δ (trials id) T.one T.two
      (fun u => wins g d τ turns [msg₁ u.1.1, msg₂ u.1.2]
        (leafCoins S (ofCore s.design) [.inl u.1.1, .inr u.1.2] u.2.1))
      (s.pairs.map fun w => ((s.selected w).map fun j => ⌊e [.inl w.1, .inr w.2] (.inr j) *
        Fintype.card (Argued.Coins F × Argued.Seed F reruns)⌋₊).sum).sum := by
  rw [Constructions.Spot.spot_core] at prepared
  intro S σ
  refine (Constructions.Spot.two_stage_extracted (flockExtracted (commit := commit) q₀ sound σ reruns positive)
    (T := T) (trials id) _ coverage ported).mono ?_
  have lost := lost_count S σ reruns positive _
    (leaves witness (coreStages first second wide stage design decode₁) (coreSelect design decode₁ decode₂ encode none)
      widths turns check n prepared τ d (Sum.elim msg₁ msg₂) rfl S
      (requests_core S fixed read₁ read₂ single (headReply g d τ) reads) reruns)
    (total_core kq q₀ ports wit sound) e knows
  rw [Constructions.Spot.joint_core, Constructions.Common.hits_map, Constructions.Spot.runs_core, List.map_map] at lost
  refine Nat.le_trans (hits.mono _ ?_) (Nat.le_trans lost (Nat.le_of_eq ?_))
  · rintro ⟨⟨a, r⟩, q⟩ ⟨yes, j, hj, none⟩
    refine ⟨yes, fun _ sel => ?_⟩
    cases sel
    exact ⟨.inr j, List.mem_map_of_mem hj, none⟩
  · refine congrArg List.sum (List.map_congr_left fun w _ => ?_)
    show (((s.selected w).map Sum.inr).map _).sum = _
    rw [List.map_map]
    rfl

end Conclusions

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
/-- **`TableCount` as a share of the runs**: at most one child per pair and `κ ≥ 0` bounding Flock's error at every
selected child, the runs charged to the argument are at most `κ` of the runs and none reads an entry twice. -/
theorem TableCount.rate {κ : ℝ} (hκ : 0 ≤ κ) (single : ∀ w, (s.selected w).length ≤ 1)
    (count : TableCount q₀ sound harmful δ T first second wide stage design decode₁ turns g τ d msg₁ msg₂ reruns
      positive fun _ _ => κ) :
    TableRate q₀ sound harmful δ T first second wide stage design decode₁ turns g τ d msg₁ msg₂ reruns positive κ := by
  unfold TableCount Counted at count
  unfold TableRate
  intro dz coins S table x ref accepted runs β
  obtain ⟨small, -, survive, charged⟩ := count
  have short : ∀ cs ∈ vectors coins, ((dz.selected cs).getD []).length ≤ 1 := by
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
  have pairs : (vectors coins).length = s.pairs.length := by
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
  rw [← Constructions.Chance.share_eq_pr, ← Constructions.Chance.share_eq_pr]
  change (hits runs accepted : ℝ) / n ≤ (δ.numerator : ℝ) / δ.denominator + κ + (β : ℝ) / n
  rcases Nat.eq_zero_or_pos n with zero | pos
  · rw [zero, Nat.cast_zero, div_zero, div_zero]
    have : (0 : ℝ) ≤ (δ.numerator : ℝ) / δ.denominator := by positivity
    linarith
  · have hn : (0 : ℝ) < n := by exact_mod_cast pos
    rw [div_le_iff₀ hn, add_mul, add_mul, div_mul_cancel₀ _ hn.ne']
    linarith

end FlockArgument.Spot
