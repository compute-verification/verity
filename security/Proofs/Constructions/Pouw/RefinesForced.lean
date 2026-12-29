import Proofs.Constructions.Pouw.Refines

/-!
# PoUW, the tiles the deployed check opens whatever the sample

The deployed plan opens each pass's exclusion tiles beside the sampled ones (`todo`), and where a call commits its
outputs y it opens the tile's y rows and checks them (`TileEquation`'s last clause). The library's check opens the
sampled tiles only (`checks` reads `picks`), and its `Tile.Holds` reads no y: an `TileOpening` is the A rows, the B rows and
the leaf, and `product`, `rule` and `within` read the opened A and B rows and the shape. So neither has room in
`checks`, and `refines` holds with them present: it assumes no exclusion tile and no y, and drops what the library
does not read.

What the library has room for is the equation of a tile: `refines_excluded` gives, at every exclusion tile of every
pass, the library's `Tile.Holds` at the ticket's tile `slot` places there, on the opening the run sent for it. A library
reading of a run with its forced tiles would take that list of places as a parameter beside the sample's; the y rows
would need a fourth tree in `Tile.Holds` and a field of `TileOpening`.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pouw.Refines

open PouwCommit PouwVerifier.PearlPlus Properties.Pouw.PearlPlus
open Verity.Constructions.Pouw

theorem locate_sum : ∀ (ns : List ℕ) (j n t : ℕ), ns[j]? = some n → t < n → locate ns ((ns.take j).sum + t) = some (j, t)
  | [], _, _, _, h, _ => by cases h
  | m :: ns, 0, n, t, h, lt => by
    cases h
    simp [locate, lt]
  | m :: ns, j + 1, n, t, h, lt => by
    simp only [List.getElem?_cons_succ] at h
    rw [List.take_succ_cons, List.sum_cons, locate, ite_eq_right (by omega),
      show m + (ns.take j).sum + t - m = (ns.take j).sum + t by omega, locate_sum ns j n t h lt]
    rfl

/-- Every tile of a pass has a place among the ticket's tiles. -/
theorem slot_of {ps : List Pass} {j tid : ℕ} {p : Pass} (hp : ps[j]? = some p) (lt : tid < (cellsOf p).length) :
    ∃ u, slot ps u = some (j, tid) :=
  ⟨((ps.map fun p => (cellsOf p).length).take j).sum + tid,
    locate_sum _ j _ tid (by rw [List.getElem?_map, hp]; rfl) lt⟩

theorem tile?_lt {p : Pass} {tid pos : ℕ} {rows cols : List ℕ} (h : p.tile? tid = some (pos, rows, cols)) :
    tid < (cellsOf p).length :=
  (List.getElem?_eq_some_iff.1 (enumerated p tid pos rows cols h)).1

variable (width t : ℕ) {B : Boundary} {P : Params} {select : Rounds.Message → Option Declaration}

/-- **The exclusion tiles refine the library's equation.** In an accepted run, under what `refines` takes of the
deployed code, every exclusion tile `tid` of every pass `j` has a place `u` among the ticket's tiles (`slot`), and the
library's `Tile.Holds` holds there on the opening the run sent for it, at the declaration's roots and the salt of any
coin whose salt is every pass's. ONE execution; any prover. -/
theorem refines_excluded (r : AcceptedRun B P select) (declared : List (ℕ × ByteArray)) (coin : ℕ)
    (salted : ∀ p ∈ r.passes, (deployed width t).salt coin (rootsOf declared) = code p.salt)
    (registered : ∀ p ∈ r.passes, ∀ tid pos rows cols, p.tile? tid = some (pos, rows, cols) →
      operandAt p p.records[pos]! ∈ declared)
    (folded : ∀ p ∈ r.passes, PouwCommit.weightsRoot declared = .ok p.weightsRoot)
    (counted : ∀ p ∈ r.passes, (cellsOf p).length = p.count) :
    ∀ j p, r.passes[j]? = some p → ∀ tid ∈ p.exclusionTiles, ∃ u, slot r.passes u = some (j, tid) ∧
      ∃ b, _root_.Constructions.PearlPlus.Tile.Holds (deployed width t) (rootsOf declared)
        ((deployed width t).salt coin (rootsOf declared)) (ticketOf declared r.passes) u (openingOf (openingAt r u)) b := by
  intro j p hp tid mem
  obtain ⟨-, -, -, -, -, -, -, key, drawn, -, -, htodo, -, -⟩ := planMeans r.input r.decoded.plan r.decoded.planned
  have hm : (j, tid) ∈ r.decoded.plan.todo := by
    rw [htodo, todo]
    exact List.mem_flatMap.2 ⟨(p, j), List.mem_zipIdx_iff_getElem?.2 hp,
      List.mem_append_right _ (List.mem_map.2 ⟨tid, mem, rfl⟩)⟩
  obtain ⟨q, o, bound, hq, ho, tile⟩ := r.opened j tid hm
  have hpq : q = p := Option.some.inj (hq.symm.trans hp)
  subst hpq
  obtain ⟨pos, rows, cols, -, -, htile, -⟩ := id tile
  obtain ⟨u, hu⟩ := slot_of hq (tile?_lt htile)
  exact ⟨u, hu, refines_opened width t r declared coin salted registered folded counted hu hm⟩

/-- **The refinement on a declared version-2 record, with the exclusion tiles.** `refines_declared`'s accept, and
beside it the library's `Tile.Holds` at every exclusion tile of every pass (`refines_excluded`); or one of its three
collisions. ONE execution; any prover. -/
theorem refines_declared_excluded (r : AcceptedRun Boundary.bytes P select) {c : ByteArray} {k : Coins}
    (hc : bytes? r.transcript.salt = some c) (hk : Coins.ofChallenge? c = some k) {w : Lean.Json}
    (hw : r.declared.window = some w) (version : wVersion w = .ok W_VERSION)
    (hW : ticketTotal (tickets r.passes) ≠ 0) :
    ((_root_.Constructions.PearlPlus.checks (deployed width P.draws) (rootsOf (declaredRoots w)) (code c)
      (ticketOf (declaredRoots w) r.passes).words (code r.decoded.source)
      (openingsOf width P.draws r (declaredRoots w) (code r.decoded.source))).isSome ∧
      ∀ j p, r.passes[j]? = some p → ∀ tid ∈ p.exclusionTiles, ∃ u, slot r.passes u = some (j, tid) ∧
        ∃ b, _root_.Constructions.PearlPlus.Tile.Holds (deployed width P.draws) (rootsOf (declaredRoots w))
          ((deployed width P.draws).salt (code c) (rootsOf (declaredRoots w))) (ticketOf (declaredRoots w) r.passes) u
          (openingOf (openingAt r u)) b) ∨
      r.CoinBreak k ∨
      (saltBreak k r.passes).isSome = true ∨
      (foldBreak r.passes).isSome = true := by
  rcases r.salt_declared (k := k) (by rw [hc]; exact hk) hw version with ok | col
  · obtain ⟨salted, registered, folded, counted⟩ := premises_declared width P.draws r hk ok
    refine .inl ⟨?_, refines_excluded width P.draws r _ _ salted registered folded counted⟩
    refine refines width P.draws r _ _ _ salted registered folded counted ?_ (drawn_of_run width r _ hW)
    rw [total_ticketOf]; exact Nat.pos_of_ne_zero hW
  · exact .inr col

/-- **The refinement on a declared version-2 record.** An accepted run of the deployed boundary, of any number of
retained passes whose tickets hold weight, on a declaration whose record `w` states version 2: the library's check at
`deployed width P.draws` accepts the words read from the run (`refines`), at the first challenge's bytes as its coin,
the operands `w` registers as its declaration and the run's own source; or the run exhibits one of the three
collisions of `AcceptedRun.salt_declared`, returned: on one pass (the coin) or on a pair of the run's passes (the salt,
the fold). Three kinds, whatever the number of passes. No hypothesis on the deployed code: the salt, the enumeration,
the counts, the fold, the stated operands and the sample are each proved. ONE execution. -/
theorem refines_declared (r : AcceptedRun Boundary.bytes P select) {c : ByteArray} {k : Coins}
    (hc : bytes? r.transcript.salt = some c) (hk : Coins.ofChallenge? c = some k) {w : Lean.Json}
    (hw : r.declared.window = some w) (version : wVersion w = .ok W_VERSION)
    (hW : ticketTotal (tickets r.passes) ≠ 0) :
    (_root_.Constructions.PearlPlus.checks (deployed width P.draws) (rootsOf (declaredRoots w)) (code c)
      (ticketOf (declaredRoots w) r.passes).words (code r.decoded.source)
      (openingsOf width P.draws r (declaredRoots w) (code r.decoded.source))).isSome ∨
      r.CoinBreak k ∨
      (saltBreak k r.passes).isSome = true ∨
      (foldBreak r.passes).isSome = true :=
  (refines_declared_excluded width r hc hk hw version hW).imp_left (·.1)

end Verity.Constructions.Pouw.Refines
