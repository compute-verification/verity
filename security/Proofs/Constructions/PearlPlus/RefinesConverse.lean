import Proofs.Constructions.PearlPlus.RefinesForced

/-!
# PoUW, the library's tile equation gives the deployed one where no y is committed

`converse_tile` is the converse of `refines_tile` at the scope where it holds: a tile of a pass whose call commits no
outputs y, within its inert-work bound. There the library's `Tile.Holds` at `deployed`, on any opening, gives the
deployed `TileEquation` on the opening read back from it (`tileOpeningOf`), bound `none`. ONE tile; any prover.

Past that scope it fails, and `converse_fails_y` says where: the library's words of an opening do not read its y rows
(`openingOf_y`), so a tile whose call commits y has openings with the same library words, one the deployed equation
holds of and one it refuses (`y` an error). Two more places, neither a theorem here: the library's `within` is `false`
both where the deployed bound check finds the tile over its bound and where it errs, and the deployed check of a run
reads its passes' loading, records and exclusion tiles, which the library's `checks` does not.
-/

set_option autoImplicit false

namespace Verity.Constructions.PearlPlus.Refines

open PouwCommit PouwVerifier.PearlPlus PouwVerifier.PearlPlus.Words Properties.Pouw.PearlPlus
open Verity.Constructions.PearlPlus

/-! ## The deployed enumeration, backwards -/

theorem tileGo_of_cells (G : UnitRecord → List (List ℕ × List ℕ)) (tid : ℕ) : ∀ (L : List (UnitRecord × ℕ)) (b : ℕ)
    (r : UnitRecord) (pos : ℕ) (rows cols : List ℕ), b ≤ tid →
    (cellsAt G L)[tid - b]? = some ((r, pos), (rows, cols)) → tileGo G tid L b = some (pos, rows, cols)
  | [], _, _, _, _, _, _, h => by simp [cellsAt] at h
  | x :: L, b, r, pos, rows, cols, hle, h => by
    unfold tileGo
    rw [cellsAt, List.flatMap_cons] at h
    by_cases lt : tid < b + (G x.1).length
    · rw [ite_eq_left lt]
      have i : tid - b < (G x.1).length := by omega
      rw [List.getElem?_append_left (by simpa using i), List.getElem?_map, List.getElem?_eq_getElem i] at h
      simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨h1, h2⟩ := h
      rw [getElem!_pos (G x.1) (tid - b) i, h2]
      subst h1
      rfl
    · rw [ite_eq_right lt]
      rw [List.getElem?_append_right (by simp; omega), List.length_map, show tid - b - (G x.1).length =
        tid - (b + (G x.1).length) by omega] at h
      exact tileGo_of_cells G tid L _ r pos rows cols (by omega) h

/-- The tile at an id of the pass's tiles in order is the one `tile?` gives there. -/
theorem tile?_of_cells {p : Pass} {tid pos : ℕ} {r : UnitRecord} {rows cols : List ℕ}
    (h : (cellsOf p)[tid]? = some ((r, pos), (rows, cols))) : p.tile? tid = some (pos, rows, cols) := by
  rw [tile?_tileGo]
  exact tileGo_of_cells _ tid _ 0 r pos rows cols (Nat.zero_le _) (by rw [Nat.sub_zero, cellsAt_zipIdx]; exact h)

/-! ## An opening read back -/

/-- A row of the library's opening at a position, read back as the deployed leaf. -/
def leafOf (i : ℕ) (vp : List ℕ × List ℕ) : LeafOpening := ⟨i, bytesOf vp.1, vp.2.map uncode⟩

def leavesOf : List ℕ → List (List ℕ × List ℕ) → List LeafOpening
  | i :: is, vp :: os => leafOf i vp :: leavesOf is os
  | _, _ => []

/-- **The library's opening of a tile of rows `rows`, columns `cols` and id `tid`, read back as the deployed one.** It
opens no y rows. -/
def tileOpeningOf (rows cols : List ℕ) (tid : ℕ) (O : _root_.Constructions.PearlPlus.TileOpening) : TileOpening :=
  ⟨leavesOf rows O.a, leavesOf cols O.b, leafOf tid (O.blind, O.path), .ok []⟩

theorem opensAll_leaves (S : _root_.Constructions.PearlPlus.Scheme) (dom : List ℕ) (root : ℕ) (Q : LeafOpening → Bool)
    (hQ : ∀ i vp, S.opens dom root i vp.1 vp.2 = Q (leafOf i vp)) :
    ∀ (is : List ℕ) (os : List (List ℕ × List ℕ)), _root_.Constructions.PearlPlus.opensAll S dom root is os = true →
      (leavesOf is os).map (·.position) = is ∧ (leavesOf is os).all Q = true ∧
      (leavesOf is os).map (openedValue ·.value) = (os.map (·.1)).map fun v => openedValue (bytesOf v)
  | [], [], _ => ⟨rfl, rfl, rfl⟩
  | [], _ :: _, h => by simp [_root_.Constructions.PearlPlus.opensAll] at h
  | _ :: _, [], h => by simp [_root_.Constructions.PearlPlus.opensAll] at h
  | i :: is, vp :: os, h => by
    simp only [_root_.Constructions.PearlPlus.opensAll, Bool.and_eq_true] at h
    obtain ⟨e1, e2, e3⟩ := opensAll_leaves S dom root Q hQ is os h.2
    refine ⟨by simp [leavesOf, e1, leafOf], ?_, ?_⟩
    · simp only [leavesOf, List.all_cons, ← hQ, h.1, e2, Bool.and_self]
    · simp only [leavesOf, List.map_cons, e3]
      rfl

theorem toOption_eq_some {ε α : Type} {e : Except ε α} {a : α} (h : e.toOption = some a) : e = .ok a := by
  cases e with
  | error => cases h
  | ok b => cases h; rfl

variable (width t : ℕ)

theorem deployed_rule (s : PouwVerifier.PearlPlus.Scheme) (r : UnitRecord) (den : ℕ)
    (g : _root_.Constructions.PearlPlus.Tile) (w : Ops × Checked) :
    (deployed width t).rule (shapeOf s r den) g w = (Rule.rowsFailure r g.rows g.cols w.1).isNone := by
  show (match recordOf (shapeOf s r den) with
    | some (_, r, _) => (Rule.rowsFailure r g.rows g.cols w.1).isNone
    | none => false) = _
  rw [recordOf_shapeOf]

theorem deployed_within (s : PouwVerifier.PearlPlus.Scheme) (r : UnitRecord) (den : ℕ)
    (g : _root_.Constructions.PearlPlus.Tile) (w : Ops × Checked) :
    (deployed width t).within (shapeOf s r den) g w =
      (match Rule.inertBoundCheck s r g.rows g.cols w.1 with | .ok none => true | _ => false) := by
  show (match recordOf (shapeOf s r den) with
    | some (s, r, _) => (match Rule.inertBoundCheck s r g.rows g.cols w.1 with | .ok none => true | _ => false)
    | none => false) = _
  rw [recordOf_shapeOf]

set_option maxHeartbeats 1000000 in
/-- **The converse at one tile.** Where the library's `Tile.Holds` at `deployed` holds at the ticket's tile `u`, within
its bound, on an opening `O`, and `slot` places `u` at tile `tid` of pass `j`, whose call commits no y: the deployed
`TileEquation` holds at that tile on `O` read back (`tileOpeningOf`), within its bound. It takes what `refines_tile`
takes: the declaration registers the operand, its fold is the pass's, every pass counts its tiles. ONE tile; any
prover. -/
theorem converse_tile {declared : List (ℕ × ByteArray)} {ps : List Pass} {j u tid : ℕ} {p : Pass}
    {O : _root_.Constructions.PearlPlus.TileOpening} (hp : ps[j]? = some p) (hu : slot ps u = some (j, tid))
    (registered : ∀ pos rows cols, p.tile? tid = some (pos, rows, cols) → operandAt p p.records[pos]! ∈ declared)
    (folded : PouwCommit.weightsRoot declared = .ok p.weightsRoot)
    (counted : ∀ q ∈ ps, (cellsOf q).length = q.count)
    (noY : ∀ pos rows cols, p.tile? tid = some (pos, rows, cols) → p.yRoots[pos]! = none)
    (eq : _root_.Constructions.PearlPlus.Tile.Holds (deployed width t) (rootsOf declared) (code p.salt)
      (ticketOf declared ps) u O true) :
    ∃ pos rows cols, p.tile? tid = some (pos, rows, cols) ∧ TileEquation p tid (tileOpeningOf rows cols tid O) none := by
  obtain ⟨c, g, rootB, words, ht, hroot, hA, hB, hprod, hT, hrule, hwithin⟩ := eq
  obtain ⟨n, hn, lt⟩ := locate_lt _ _ _ hu
  rw [List.getElem?_map, hp] at hn
  cases hn
  obtain ⟨⟨⟨r, pos⟩, rows, cols⟩, hx⟩ : ∃ x, (cellsOf p)[tid]? = some x := ⟨_, List.getElem?_eq_getElem lt⟩
  have htile := tile?_of_cells hx
  have hr : r = p.records[pos]! := by
    have e := enumerated p tid pos rows cols htile
    rw [hx] at e
    cases e
    rfl
  subst hr
  rw [tiles_slot width t declared hu hp hx] at ht
  cases ht
  have mem := registered pos rows cols htile
  have hB' : rootB = rootWord (operandAt p p.records[pos]!) := by
    rw [rootsOf, List.getElem?_map] at hroot
    change (declared[placeOf declared (operandAt p p.records[pos]!)]?).map rootWord = some rootB at hroot
    rw [placeOf_spec mem] at hroot
    exact (Option.some.inj hroot).symm
  subst hB'
  obtain ⟨ops, ch⟩ := words
  refine ⟨pos, rows, cols, htile, pos, rows, cols, ops, ch, htile, ?_⟩
  obtain ⟨a1, a2, a3⟩ := opensAll_leaves (deployed width t) _ _
    (opens (rowsDomain (activationBinding p.salt p.records[pos]!.matmul.index) p.records[pos]!.matmul.index
      p.records[pos]!.matmul.m HM96 false) p.rootsA[pos]! ROW_SCHEMA) (fun i vp => by
        simp only [deployed_opens, _root_.Constructions.PearlPlus.domainA, opensWord, callOf, recordOf_shapeOf,
          uncode_code, leafOf]) rows O.a hA
  obtain ⟨b1, b2, b3⟩ := opensAll_leaves (deployed width t) _ _
    (opens (rowsDomain (weightBinding p.records[pos]!.matmul.weight) (-2) p.records[pos]!.matmul.n HM96 false)
      ((p.weightRoots.lookup p.records[pos]!.matmul.weight).getD ByteArray.empty) ROW_SCHEMA) (fun i vp => by
        simp only [deployed_opens, _root_.Constructions.PearlPlus.domainB, opensWord, callOf, recordOf_shapeOf,
          operandOfWord_rootWord, operandAt, leafOf]) cols O.b hB
  rw [deployed_opens, deployed_digest] at hT
  simp only [_root_.Constructions.PearlPlus.domainT] at hT
  rw [opensWord_transcript _ _ _ (entryAt_slot declared hu hp counted), rootsOf, operandsOf_map, folded,
    uncode_code, uncode_code, Bool.and_eq_true] at hT
  have hf : formed p (noiseOf p tid) rows cols p.records[pos]!.matmul (tileOpeningOf rows cols tid O) = .ok (ops, ch) := by
    simp only [formed, noiseOf, htile, tileOpeningOf, a3, b3]
    refine toOption_eq_some (Eq.trans ?_ hprod)
    show _ = (match recordOf (shapeOf p.scheme p.records[pos]! (ticketDen ps)),
        operandOfWord (rootWord (operandAt p p.records[pos]!)) with
      | some (_, r, _), some (_, x) => (do
          let wn ← fixedNoise (uncode (code p.salt)) x r.matmul.k
          let ops ← encode (uncode (code p.salt)) x wn r.matmul.index r.matmul.k rows
            ((O.a.map fun x : List ℕ × List ℕ => x.1).map fun v => openedValue (bytesOf v))
            cols ((O.b.map fun x : List ℕ × List ℕ => x.1).map fun v => openedValue (bytesOf v))
          pure (ops, ← checked ops)).toOption
      | _, _ => none)
    simp only [recordOf_shapeOf, operandOfWord_rootWord, uncode_code, operandAt]
  refine ⟨a1, b1, rfl, a2, b2, hT.1, hf, of_decide_eq_true hT.2, ?_, ?_, ?_⟩
  · have e := (deployed_rule width t p.scheme p.records[pos]! (ticketDen ps) _ (ops, ch)).symm.trans hrule
    exact Option.isNone_iff_eq_none.1 e
  · have e := (deployed_within width t p.scheme p.records[pos]! (ticketDen ps) _ (ops, ch)).symm.trans hwithin
    split at e
    · assumption
    · cases e
  · intro yRoot hy
    rw [noY pos rows cols htile] at hy
    cases hy

/-! ## Where the converse fails -/

/-- The library's words of an opening do not read its y rows. -/
theorem openingOf_y (o : TileOpening) (y : Except String (List LeafOpening)) : openingOf { o with y := y } = openingOf o :=
  rfl

/-- **The converse fails where a call commits y.** At a tile whose call commits y, an opening whose y rows do not open
is refused by the deployed equation, at every bound, while its library words are those of the same opening with any
y rows (`openingOf_y`). ONE tile; any prover. -/
theorem converse_fails_y {p : Pass} {tid pos : ℕ} {rows cols : List ℕ} {yRoot : ByteArray} (o : TileOpening)
    (why : String) (htile : p.tile? tid = some (pos, rows, cols)) (hy : p.yRoots[pos]! = some yRoot)
    (bound : Option String) : ¬ TileEquation p tid { o with y := .error why } bound := by
  rintro ⟨pos', rows', cols', ops, ch, ht, -, -, -, -, -, -, -, -, -, -, ys⟩
  rw [htile] at ht
  cases ht
  obtain ⟨_, e, -⟩ := ys yRoot hy
  cases e

end Verity.Constructions.PearlPlus.Refines
