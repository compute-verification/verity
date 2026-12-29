import evidence.Examples.PearlLowered.Tile

/-! Two tiles on the same rows of the fixed operand, as one graph; and where the fit ends. -/
set_option autoImplicit false
namespace PearlLowered
open Verity Verity.Dataflow Constructions.PearlPlus Constructions.PearlPlus.Toy

section Pair
variable (m n k : Nat)

/-- The rows of A of tile t, among those of both. -/
def rowOf (t : Fin 2) (i : Fin m) : Fin (m+m) := if t = 0 then i.castAdd m else i.natAdd m

def share : Fin 2 × Rows m n k → Rows (m+m) n k
  | (t, .inl (i, l)) => .inl (rowOf m t i, l)
  | (_, .inr r) => .inr r

def part (t : Fin 2) : Input m n k → Input (m+m) n k
  | .root => .root
  | .a i l => .a (rowOf m t i) l
  | .col j => .col j
  | .b j l => .b j l

/-- Each row is loaded once, then both tiles' cells read it. -/
def pair : Program (Input (m+m) n k) (Fin 2 × Fin m × Fin n) :=
  (load (m+m) n k).pipe (((cellsGraph m n k).map 2).rewire (share m n k))

/-- Two whole tiles on shared input wires. -/
def apart : Program (Input (m+m) n k) (Fin 2 × Fin m × Fin n) :=
  ((tile m n k).map 2).rewire fun (t, r) => part m n k t r

/-- **Step 4.** The lowered pair is the lowered rows, piped into the lowered cells under the same wiring. -/
theorem pair_lowered (salt : Nat) : lower (rule salt) (pair m n k) =
    (lower (rule salt) (load (m+m) n k)).pipe
      ((lower (rule salt) ((cellsGraph m n k).map 2)).rewire (share m n k)) := by
  rw [pair, lower_pipe, lower_rewire]

/-- In that wiring a salted entry of the fixed operand is one wire for both tiles. -/
theorem one_wire (r : Fin n × Fin k) : share m n k (0, .inr r) = share m n k (1, .inr r) := rfl

variable {m n k}

theorem pair_eq (salt : Nat) (x : Input (m+m) n k → Nat) (t : Fin 2) (p : Fin m × Fin n) :
    evalG (pair m n k) salt x (t, p) = evalG (tile m n k) salt (x ∘ part m n k t) p := by
  obtain ⟨i, j⟩ := p
  rw [evalG_eq, evalG_eq, pair, tile, eval_pipe, eval_pipe, eval_rewire, eval_map, eval_cells, eval_cells,
    eval_load, eval_load]
  refine congrArg (fun y => salted salt (.dot k) y ()) (funext fun l => ?_)
  refine Fin.addCases (fun l => ?_) (fun l => ?_) l <;>
    simp only [Function.comp_apply, argsDot, Fin.addCases_left, Fin.addCases_right, share, Sum.elim_inl, Sum.elim_inr]
  · refine congrArg (fun y => salted salt (.rowA k) y l) (funext fun r => ?_)
    cases r using Fin.cases <;> rfl
  · refine congrArg (fun y => salted salt (.rowB k) y l) (funext fun r => ?_)
    cases r using Fin.cases with
    | zero => rfl
    | succ r => cases r using Fin.cases <;> rfl

/-- Loading per tile gives the same values, so no evaluation shows whether a row was salted once or twice. -/
theorem apart_eq (salt : Nat) (x : Input (m+m) n k → Nat) (t : Fin 2) (p : Fin m × Fin n) :
    evalG (apart m n k) salt x (t, p) = evalG (pair m n k) salt x (t, p) := by
  rw [pair_eq, evalG_eq, evalG_eq, apart, eval_rewire, eval_map]
  rfl

/-- The local computations in a graph, each loop body once an iteration. -/
def locals {I O : Type} : PureGraph Local I O → Nat
  | .ret _ => 0
  | .apply op .. => nomatch op
  | .letMany _ _ rest => locals rest + 1
  | .cond _ t e rest => locals t + locals e + locals rest
  | .loop body _ rest => ((List.finRange _).map fun i => locals (body i)).sum + locals rest

-- 4 rows of A, 2 of B, 8 cells; and 2 rows of B more when each tile loads its own.
#guard locals (lower (rule 5) (pair 2 2 3)) = 14
#guard locals (lower (rule 5) (apart 2 2 3)) = 16
end Pair

/-! (a) The noise of an entry of A reads the whole row, the blind included, so no operation on single entries has
    it: `Op.rowA` is there for this. -/
#guard noiseA 5 7 [3, 1, 4, 81] 0 != noiseA 5 7 [3, 1, 4, 82] 0

/-- (b) The toy product is never none: it truncates. -/
theorem total (salt rootB : Nat) (shape : List Nat) (t : Tile) (a b : List (List Nat)) :
    (scheme.product salt rootB shape t a b).isSome := rfl

/-- What a partial product would break: one projection cannot return every plain value of a refused wire. -/
theorem refused (h : Option Wire → Word) : ¬∀ y : Word, h none = y :=
  fun all => absurd ((all 0).symm.trans (all 1)) (by decide)

/-- One row of B too few for the tile. -/
def short : Operands := {operands with b := [[1, 2, 3, 91]]}
#guard (useful.g short 5).map (·.1.length) = some 2

-- The theorem's hypotheses hold of the library's tile, and the graph gives its words.
theorem shaped : Shaped 2 2 3 operands := ⟨rfl, rfl, rfl, by decide, by decide⟩
#guard (useful.g operands 5).any fun T =>
  let y := evalG (tile 2 2 3) 5 (wires 2 2 3 operands)
  (T.1 : List Nat) == grid (fun p => (y p).wire.value.toNat) &&
    (show List Nat from T.2) == grid fun p => (y p).wire.shifted.toNat

/-- (c) A salted wire holds reduced words only, so an input the noise hashes unreduced has to stay a raw wire. -/
theorem reduced (w : Wire) : w.value.toNat < 65536 := w.value.isLt

/-- (d) The noise of two neighbouring entries at each of 64 salts. -/
def neighbours : List (Nat × Nat) := (List.range 64).map fun salt => (noiseB salt 7 0 0, noiseB salt 7 0 1)
-- Independent digits would take all 16 pairs. These take 4: the toy's second digit is a function of the first.
#guard neighbours.eraseDups.length = 4
#guard neighbours.all fun p => p.2 = (p.1 + 1) % 4

/-- A lowering whose rule reads ambient wires C, here the salt, as the graph's own inputs. Only the type is checked:
    no theorem is proved of it. -/
def lowerWith {L W : Nat → Type → Type} {Op : Nat → Type} {C : Type}
    (rule : ∀ {n K}, L n K → Dataflow Op W (C ⊕ Fin n) K) {I O : Type} : PureGraph L I O → Dataflow Op W (C ⊕ I) O
  | .ret refs => .ret (.inr ∘ refs)
  | .apply op .. => nomatch op
  | .letMany f args rest => ((rule f).rewire (Sum.map id args)).plug ((lowerWith rule rest).rewire past)
  | .cond b t e rest =>
    .cond (.inr b) (lowerWith rule t) (lowerWith rule e) ((lowerWith rule rest).rewire past)
  | .loop body args rest =>
    .loop (X := C ⊕ _) (fun i => (lowerWith rule (body i)).rewire
        (Sum.elim (.inr ∘ .inl) (Sum.map id .inr)))
      (Sum.elim (.inr ∘ args ∘ .inl) fun | (_, .inl c) => .inl c | (i, .inr a) => .inr (args (.inr (i, a))))
      ((lowerWith rule rest).rewire past)
where
  past {A B D : Type} : A ⊕ (B ⊕ D) → (A ⊕ B) ⊕ D
    | .inl a => .inl (.inl a)
    | .inr (.inl b) => .inl (.inr b)
    | .inr (.inr d) => .inr d

end PearlLowered
