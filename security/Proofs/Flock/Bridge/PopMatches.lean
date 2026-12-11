module

public import Proofs.Flock.Bridge.Defs
public import Proofs.Flock.Claims.Sampling.Reference.DeployedCode
import Mathlib.Algebra.Order.Floor.Extended
import Mathlib.Algebra.Order.Interval.Basic
import Mathlib.Analysis.Complex.UpperHalfPlane.Basic
import Mathlib.Analysis.SpecialFunctions.Bernstein
import Mathlib.Analysis.SpecialFunctions.Gamma.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Combinatorics.Enumerative.DyckWord
import Mathlib.Combinatorics.SimpleGraph.Triangle.Removal
import Mathlib.Data.NNRat.Floor
import Mathlib.Data.Nat.Choose.Multinomial
import Mathlib.Geometry.Euclidean.Altitude
import Mathlib.NumberTheory.Chebyshev
import Mathlib.NumberTheory.Height.NumberField
import Mathlib.NumberTheory.Height.Projectivization
import Mathlib.NumberTheory.LucasLehmer
import Mathlib.NumberTheory.SelbergSieve
import Mathlib.RingTheory.Radical.NatInt
import Mathlib.Tactic.Echelon.Zsqrtd
import Mathlib.Tactic.NormNum.Irrational
import Mathlib.Tactic.NormNum.IsCoprime
import Mathlib.Tactic.NormNum.IsSquare
import Mathlib.Tactic.NormNum.LegendreSymbol
import Mathlib.Tactic.NormNum.ModEq
import Mathlib.Tactic.NormNum.NatFib
import Mathlib.Tactic.NormNum.NatLog
import Mathlib.Tactic.NormNum.NatSqrt
import Mathlib.Tactic.NormNum.Ordinal
import Mathlib.Tactic.NormNum.Parity
import Mathlib.Tactic.NormNum.Prime
import Mathlib.Tactic.NormNum.RealSqrt
import Mathlib.Topology.Sheaves.Init

/-!
# The registration's population is the game's units, in some order (`Bridge.PopMatches`)

`Bridge.PopMatches desc q n`, a decidable check on the files, as `Bridge.RowsOk` is: the descriptor bytes `desc` parse
(`Spot.Program.parse`), the layout the deployed verifier evaluates on them under the registration's query `q`
(`Spot.Slots.layout`, which reads the query as JSON, `Reg.query`) is defined, and its population, the layout's
first class, is `n` proof blocks whose units are `0, …, n − 1`, each once, in an order the strata fix
(`Spot.Slots.popTiles`). It says nothing of the units' gates: that slot `v`'s gates are its unit's lowered gates
needs the descriptor-to-circuit-file lowering, which is not yet stated.

* `popOf l`: a layout's population, its first class's proof blocks in slot order.
* `popMatches_iff`: `PopMatches` is that the parse and the layout succeed and the population's units are a
  permutation of `0, …, n − 1`.
* `ordOf desc q`: the population's units in slot order, the order `partOf` reads; `popOf_units`, `ordOf_perm`: at
  `PopMatches`, slot `v` is unit `ordOf desc q` at `v`, and `ordOf desc q` is a permutation of `0, …, n − 1`.
* `popOf_size`: at `PopMatches`, the population has `n` slots.
* `nsOf desc q`: the sizes of the population's strata, one per template in the order of its first unit, at the layout
  `PopMatches` reads; `nsOf_sum`: at `PopMatches`, they sum to `n`.
* `popCount Pt`: the number of proof blocks in a claims partition's first class, its population.
* `popCount_slotPartition`: the claims' partition of a layout (`slotPartition`) has `popOf`'s slots as its population.
* `popCount_partOf`: at `PopMatches`, that population has as many slots as the game's partition `partOf P κ ord ns`'s
  population (`popCount_partOf_eq`): N = n.
* `popCount_regMatches`: where `RegMatches` names a statement's registration and `PopMatches` holds at the statement's
  descriptor and the registration's query, the statement's partition has `popCount (partOf P κ ord ns)` population
  slots.
-/

@[expose] public section

namespace Flock.Bridge

open Properties.Spot

/-- **A layout's population**: its first class's proof blocks, in slot order. -/
def popOf (l : Spot.Slots.SlotOrder) : List Spot.Slots.ProofBlock :=
  ((l.classes.toList.headD #[]).toList.map Array.toList).flatten

/-- `PopMatches`'s check. -/
def popCheck (desc : Hash.Msg) (q : Lean.Json) (n : ℕ) : Bool :=
  match Spot.Program.parse ⟨desc.toArray⟩ with
  | .error _ => false
  | .ok p =>
    match Spot.Slots.layout p q with
    | .error _ => false
    | .ok l => ((popOf l).map (·.unit)).isPerm ((List.range n).map some)

/-- **The registration's population is `n` units**: `desc` parses, its layout under the query `q` is defined, and the
layout's population is `n` proof blocks whose units are `0, …, n − 1`, each once, in some order. -/
@[reducible] def PopMatches (desc : Hash.Msg) (q : Lean.Json) (n : ℕ) : Prop := popCheck desc q n = true

instance instDecidablePopMatches (desc : Hash.Msg) (q : Lean.Json) (n : ℕ) : Decidable (PopMatches desc q n) :=
  inferInstanceAs (Decidable (_ = true))

theorem popMatches_iff {desc : Hash.Msg} {q : Lean.Json} {n : ℕ} :
    PopMatches desc q n ↔ ∃ p l, Spot.Program.parse ⟨desc.toArray⟩ = .ok p ∧
      Spot.Slots.layout p q = .ok l ∧ ((popOf l).map (·.unit)).Perm ((List.range n).map some) := by
  unfold PopMatches popCheck
  constructor
  · intro h
    split at h
    · exact absurd h Bool.false_ne_true
    · rename_i p hp
      split at h
      · exact absurd h Bool.false_ne_true
      · rename_i l hl
        exact ⟨p, l, hp, hl, List.isPerm_iff.1 h⟩
  · rintro ⟨p, l, hp, hl, h⟩
    rw [hp]
    show (match Spot.Slots.layout p q with
      | .error _ => false
      | .ok l => ((popOf l).map (·.unit)).isPerm ((List.range n).map some)) = true
    rw [hl]
    exact List.isPerm_iff.2 h

/-- The population's units at the layout `PopMatches` reads. -/
theorem popOf_units {desc : Hash.Msg} {q : Lean.Json} {n : ℕ} {p : Spot.Program}
    {l : Spot.Slots.SlotOrder} (h : PopMatches desc q n)
    (hp : Spot.Program.parse ⟨desc.toArray⟩ = .ok p) (hl : Spot.Slots.layout p q = .ok l) :
    ((popOf l).map (·.unit)).Perm ((List.range n).map some) := by
  obtain ⟨p', l', hp', hl', hu⟩ := popMatches_iff.1 h
  rw [hp] at hp'
  cases hp'
  rw [hl] at hl'
  cases hl'
  exact hu

/-- **N = n at the layout**: at `PopMatches`, the population has `n` slots. -/
theorem popOf_size {desc : Hash.Msg} {q : Lean.Json} {n : ℕ} {p : Spot.Program}
    {l : Spot.Slots.SlotOrder} (h : PopMatches desc q n)
    (hp : Spot.Program.parse ⟨desc.toArray⟩ = .ok p) (hl : Spot.Slots.layout p q = .ok l) :
    (popOf l).length = n := by
  have := (popOf_units h hp hl).length_eq
  simpa only [List.length_map, List.length_range] using this

/-- **The registration's strata**: the sizes of the strata of the population, the first class of the layout the deployed
verifier evaluates on `desc` under the query `q`, in slot order; none where the parse or the layout fails. -/
def nsOf (desc : Hash.Msg) (q : Lean.Json) : List ℕ :=
  match Spot.Program.parse ⟨desc.toArray⟩ with
  | .error _ => []
  | .ok p =>
    match Spot.Slots.layout p q with
    | .error _ => []
    | .ok l => (l.classes.toList.headD #[]).toList.map Array.size

theorem nsOf_eq {desc : Hash.Msg} {q : Lean.Json} {p : Spot.Program} {l : Spot.Slots.SlotOrder}
    (hp : Spot.Program.parse ⟨desc.toArray⟩ = .ok p) (hl : Spot.Slots.layout p q = .ok l) :
    nsOf desc q = (l.classes.toList.headD #[]).toList.map Array.size := by
  unfold nsOf
  rw [hp]
  show (match Spot.Slots.layout p q with
    | .error _ => []
    | .ok l => (l.classes.toList.headD #[]).toList.map Array.size) = _
  rw [hl]

/-- A layout's strata sizes sum to its population's slots. -/
theorem sum_strata_popOf (l : Spot.Slots.SlotOrder) :
    ((l.classes.toList.headD #[]).toList.map Array.size).sum = (popOf l).length := by
  simp only [popOf, List.length_flatten, List.map_map]
  congr 1

/-- **The strata sum to `n`**: at `PopMatches`, the registration's strata cover the population's `n` slots. -/
theorem nsOf_sum {desc : Hash.Msg} {q : Lean.Json} {n : ℕ} (h : PopMatches desc q n) : (nsOf desc q).sum = n := by
  obtain ⟨p, l, hp, hl, -⟩ := popMatches_iff.1 h
  rw [nsOf_eq hp hl, sum_strata_popOf, popOf_size h hp hl]

/-- **The registration's order of its units**: the units of the population, the first class of the layout the deployed
verifier evaluates on `desc` under the query `q`, in slot order; none where the parse or the layout fails. -/
def ordOf (desc : Hash.Msg) (q : Lean.Json) : List ℕ :=
  match Spot.Program.parse ⟨desc.toArray⟩ with
  | .error _ => []
  | .ok p =>
    match Spot.Slots.layout p q with
    | .error _ => []
    | .ok l => (popOf l).map fun b : Spot.Slots.ProofBlock => b.unit.getD 0

theorem ordOf_eq {desc : Hash.Msg} {q : Lean.Json} {p : Spot.Program} {l : Spot.Slots.SlotOrder}
    (hp : Spot.Program.parse ⟨desc.toArray⟩ = .ok p) (hl : Spot.Slots.layout p q = .ok l) :
    ordOf desc q = (popOf l).map fun b : Spot.Slots.ProofBlock => b.unit.getD 0 := by
  unfold ordOf
  rw [hp]
  show (match Spot.Slots.layout p q with
    | .error _ => []
    | .ok l => (popOf l).map fun b : Spot.Slots.ProofBlock => b.unit.getD 0) = _
  rw [hl]

/-- **Slot `v` is unit `ordOf desc q` at `v`**: at `PopMatches`, the population's units are `ordOf`'s. -/
theorem popOf_ordOf {desc : Hash.Msg} {q : Lean.Json} {n : ℕ} {p : Spot.Program}
    {l : Spot.Slots.SlotOrder} (h : PopMatches desc q n)
    (hp : Spot.Program.parse ⟨desc.toArray⟩ = .ok p) (hl : Spot.Slots.layout p q = .ok l) :
    (popOf l).map (·.unit) = (ordOf desc q).map some := by
  rw [ordOf_eq hp hl, List.map_map]
  refine List.map_congr_left fun b hb => ?_
  have hm : b.unit ∈ (List.range n).map some := (popOf_units h hp hl).subset (List.mem_map_of_mem hb)
  obtain ⟨u, -, hu⟩ := List.mem_map.1 hm
  simp only [Function.comp_apply, ← hu, Option.getD_some]

/-- **The registration's order is a permutation of the units**: at `PopMatches`, `ordOf desc q` holds each of
`0, …, n − 1` once. -/
theorem ordOf_perm {desc : Hash.Msg} {q : Lean.Json} {n : ℕ} (h : PopMatches desc q n) :
    (ordOf desc q).Perm (List.range n) := by
  obtain ⟨p, l, hp, hl, hu⟩ := popMatches_iff.1 h
  have h1 := popOf_ordOf h hp hl
  rw [h1] at hu
  simpa [List.map_map, Function.comp_def] using hu.map fun o : Option ℕ => o.getD 0

theorem ordOf_length {desc : Hash.Msg} {q : Lean.Json} {n : ℕ} (h : PopMatches desc q n) : (ordOf desc q).length = n := by
  rw [(ordOf_perm h).length_eq, List.length_range]

/-- **The population's slot count** of a claims partition: the proof blocks of its first class. -/
def popCount (Pt : Claims.Sampling.Partition) : ℕ := (Pt.classes.headD []).flatten.length

/-- The claims' partition of a layout has the layout's population as its population. -/
theorem popCount_slotPartition (l : Spot.Slots.SlotOrder) : popCount (slotPartition l) = (popOf l).length := by
  rcases l with ⟨⟨cl⟩⟩
  cases cl with
  | nil => rfl
  | cons c cs => simp [popCount, slotPartition, popOf, List.length_flatten, Function.comp_def]

/-- `partOf P κ ord ns`'s population has one slot per unit of `ord`, at strata that sum to `ord`'s length. -/
theorem popCount_partOf_eq {C : Verity.Boolean.Circuit} {n : ℕ} (P : Spot.Sampling.Partition C n)
    (κ : Fin C.N → Option Bool) {ord ns : List ℕ} (hns : ns.sum = ord.length) :
    popCount (partOf P κ ord ns) = ord.length := by
  show (ns.splitLengths (ord.map (blockAt P κ))).flatten.length = ord.length
  rw [List.flatten_splitLengths (ord.map (blockAt P κ)) ns (by simp [hns]), List.length_map]

/-- **N = n**: at `PopMatches`, the claims' partition of the deployed layout has as many population slots as the
game's partition `partOf P κ ord ns` has population slots, at `n` units in `ord` and strata that sum to `n`. -/
theorem popCount_partOf {desc : Hash.Msg} {q : Lean.Json} {n : ℕ} {p : Spot.Program}
    {l : Spot.Slots.SlotOrder} (h : PopMatches desc q n)
    (hp : Spot.Program.parse ⟨desc.toArray⟩ = .ok p) (hl : Spot.Slots.layout p q = .ok l)
    {C : Verity.Boolean.Circuit} (P : Spot.Sampling.Partition C n) (κ : Fin C.N → Option Bool)
    {ord ns : List ℕ} (hord : ord.length = n) (hns : ns.sum = n) :
    popCount (slotPartition l) = popCount (partOf P κ ord ns) := by
  rw [popCount_slotPartition, popOf_size h hp hl, popCount_partOf_eq P κ (hns.trans hord.symm), hord]

/-- **N = n at the registration**: where `RegMatches` names the statement's registration, and `PopMatches` holds at
the statement's descriptor and that registration's query, the statement's partition has as many population slots as
`partOf P κ ord ns` has population slots, at `n` units in `ord` and strata that sum to `n`. -/
theorem popCount_regMatches {c : SamplingDeploy.Code} {reg : Hash.Msg → Option SamplingDeploy.Reg}
    (hreg : SamplingDeploy.RegMatches c reg) {x : Hash.Msg} {s : Claims.Sampling.AuditStatement}
    {Pt : Claims.Sampling.Partition} (hx : c.parse x = some s) (hP : c.partition s = some Pt) {n : ℕ}
    (hpop : ∀ g, reg x = some g → PopMatches s.desc g.query n)
    {C : Verity.Boolean.Circuit} (P : Spot.Sampling.Partition C n) (κ : Fin C.N → Option Bool)
    {ord ns : List ℕ} (hord : ord.length = n) (hns : ns.sum = n) :
    popCount Pt = popCount (partOf P κ ord ns) := by
  obtain ⟨g, l, hg, hd, hl, hPt, -⟩ := hreg x s Pt hx hP
  rw [hPt]
  exact popCount_partOf (hpop g hg) hd hl P κ hord hns

end Flock.Bridge
