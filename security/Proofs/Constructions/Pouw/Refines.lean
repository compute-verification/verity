import Proofs.Constructions.Pouw.General
import constructions.PearlPlus.Complete

/-!
# PoUW, the deployed check refines the library's

`constructions/PearlPlus` states Pearl+ over words, its primitives the fields of a `Scheme`. Here the scheme is
`deployed`: its commitment is the deployed `hm96-sha512` opening check under the deployed domains, its salt the
deployed `saltOf` at the fold of the declared roots, its words the deployed `encode` and `checked`, its rules
`Rule.rowsFailure` and `Rule.inertBoundCheck`. `refines_tile` is one tile: the deployed tile check's meaning
(`TileEquation`) gives the library's `Equation` on the tile's words. `refines` is one run of one retained pass: the
library's check accepts the words read from the messages the deployed check accepted.

The sample is not instantiated: `deployed` takes the tickets of a tile and the function that draws the sample, and
`refines` takes that the library's draws are tiles the deployed plan asked for (`Drawn`). The bits of the library's
wire are not read: the statement is on words.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pouw.Refines

open PouwCommit PouwVerifier.PearlPlus PouwVerifier.PearlPlus.Words Properties.Pouw.PearlPlus
open Verity.Constructions.Pouw

/-! ## Bytes as words -/

def natsOf (b : ByteArray) : List ℕ := b.data.toList.map (·.toNat)
def bytesOf (l : List ℕ) : ByteArray := ⟨(l.map UInt8.ofNat).toArray⟩

theorem bytesOf_natsOf (b : ByteArray) : bytesOf (natsOf b) = b := by
  cases b with
  | mk data => simp [natsOf, bytesOf, Function.comp_def]

/-- A byte string as one word, and back. -/
def code (b : ByteArray) : ℕ := Encodable.encode (natsOf b)
def uncode (n : ℕ) : ByteArray := bytesOf ((Encodable.decode (α := List ℕ) n).getD [])

@[simp] theorem uncode_code (b : ByteArray) : uncode (code b) = b := by
  simp [uncode, code, bytesOf_natsOf]

/-- A declared fixed operand, its number and root, as one word, and back. -/
def rootWord (e : ℕ × ByteArray) : ℕ := Encodable.encode [[e.1], natsOf e.2]
def operandOfWord (n : ℕ) : Option (ℕ × ByteArray) :=
  match Encodable.decode (α := List (List ℕ)) n with
  | some [[a], x] => some (a, bytesOf x)
  | _ => none

@[simp] theorem operandOfWord_rootWord (e : ℕ × ByteArray) : operandOfWord (rootWord e) = some e := by
  simp [operandOfWord, rootWord, bytesOf_natsOf]

def operandsOf (roots : List ℕ) : List (ℕ × ByteArray) := roots.filterMap operandOfWord

@[simp] theorem operandsOf_map (l : List (ℕ × ByteArray)) : operandsOf (l.map rootWord) = l := by
  induction l with
  | nil => rfl
  | cons e l ih => simp_all [operandsOf]

/-- A call's shape: the scheme's tiling and the record, as words, and back. -/
def shapeOf (s : PouwVerifier.PearlPlus.Scheme) (r : UnitRecord) : List ℕ :=
  _root_.Constructions.PearlPlus.unframes
    [[s.kMin, s.tileM, s.tileN, r.matmul.index, r.matmul.m, r.matmul.k, r.matmul.n, r.matmul.weight, r.realRows,
      r.kKept], r.excludedA, r.excludedB, r.voluntaryA, r.voluntaryB]

def recordOf (shape : List ℕ) : Option (PouwVerifier.PearlPlus.Scheme × UnitRecord) :=
  match _root_.Constructions.PearlPlus.frames shape with
  | some [[kMin, tileM, tileN, index, m, k, n, weight, realRows, kKept], eA, eB, vA, vB] =>
    some (⟨kMin, tileM, tileN⟩, ⟨⟨index, m, k, n, weight⟩, realRows, kKept, eA, eB, vA, vB⟩)
  | _ => none

@[simp] theorem recordOf_shapeOf (s : PouwVerifier.PearlPlus.Scheme) (r : UnitRecord) :
    recordOf (shapeOf s r) = some (s, r) := by
  simp [recordOf, shapeOf, _root_.Constructions.PearlPlus.frames_unframes]

/-! ## The deployed primitives as the library's scheme -/

/-- The deployed opening check in the library's domains: a call's activation rows under the salt, a fixed operand's
rows, and the transcript, whose opened value is the leaf's digest and then the opened bytes. -/
def opensWord (domain : List ℕ) (root i : ℕ) (v π : List ℕ) : Bool :=
  match domain with
  | 0 :: salt :: shape =>
    match recordOf shape with
    | some (_, r) => opens (rowsDomain (activationBinding (uncode salt) r.matmul.index) r.matmul.index r.matmul.m HM96 false)
        (uncode root) ROW_SCHEMA ⟨i, bytesOf v, π.map uncode⟩
    | none => false
  | 1 :: _ :: shape =>
    match recordOf shape, operandOfWord root with
    | some (_, r), some (_, x) => opens (rowsDomain (weightBinding r.matmul.weight) (-2) r.matmul.n HM96 false) x
        ROW_SCHEMA ⟨i, bytesOf v, π.map uncode⟩
    | _, _ => false
  | 2 :: salt :: tiles :: roots =>
    match v with
    | digest :: opened =>
      opens (transcriptDomain (uncode salt) ((PouwCommit.weightsRoot (operandsOf roots)).toOption.getD .empty) tiles HM96)
        (uncode root) TILE_SCHEMA ⟨i, bytesOf opened, π.map uncode⟩ &&
      decide (uncode digest = openedValue (bytesOf opened))
    | [] => false
  | _ => false

theorem opensWord_transcript (salt tiles : ℕ) (roots : List ℕ) (root i digest : ℕ) (opened π : List ℕ) :
    opensWord (2 :: salt :: tiles :: roots) root i (digest :: opened) π =
      (opens (transcriptDomain (uncode salt) ((PouwCommit.weightsRoot (operandsOf roots)).toOption.getD .empty) tiles HM96)
        (uncode root) TILE_SCHEMA ⟨i, bytesOf opened, π.map uncode⟩ &&
      decide (uncode digest = openedValue (bytesOf opened))) := rfl

/-- **The deployed scheme.** Every field but the sample's is the deployed function. `tickets` is a tile's tickets and
`sample` the draw; `commit` and `path`, the prover's, are not read by the check. -/
noncomputable def deployed (tickets : PouwVerifier.PearlPlus.Scheme → UnitRecord → List ℕ → List ℕ → ℕ)
    (sample : ℕ → List ℕ → ℕ → List ℕ) : _root_.Constructions.PearlPlus.Scheme where
  width := 0
  Words := Ops × Checked
  salt coin roots := code (((PouwCommit.weightsRoot (operandsOf roots)).bind fun fold =>
    match Coins.ofChallenge? (uncode coin) with
    | some k => k.saltAt fold
    | none => .error "").toOption.getD .empty)
  commit _ := 0
  path _ _ := []
  opens := opensWord
  digest w := code (leaf w.2)
  layout shape := match recordOf shape with
    | some (s, r) => (s.tiles r.matmul.m r.matmul.n).map fun rc => ⟨rc.1, rc.2, tickets s r rc.1 rc.2⟩
    | none => []
  product salt rootB shape g a b := match recordOf shape, operandOfWord rootB with
    | some (_, r), some (_, x) => (do
        let wn ← fixedNoise (uncode salt) x r.matmul.k
        let ops ← encode (uncode salt) x wn r.matmul.index r.matmul.k g.rows (a.map fun v => openedValue (bytesOf v))
          g.cols (b.map fun v => openedValue (bytesOf v))
        pure (ops, ← checked ops)).toOption
    | _, _ => none
  rule shape g w := match recordOf shape with
    | some (_, r) => (Rule.rowsFailure r g.rows g.cols w.1).isNone
    | none => false
  within shape g w := match recordOf shape with
    | some (s, r) => (match Rule.inertBoundCheck s r g.rows g.cols w.1 with | .ok none => true | _ => false)
    | none => false
  sample := sample

/-! ## The messages as words -/

/-- The declaration's words: the fixed operands it registers. -/
def rootsOf (declared : List (ℕ × ByteArray)) : List ℕ := declared.map rootWord

/-- The place of a fixed operand in the declaration. -/
noncomputable def placeOf (declared : List (ℕ × ByteArray)) (e : ℕ × ByteArray) : ℕ := by
  classical exact if h : ∃ i, declared[i]? = some e then Classical.choose h else 0

theorem placeOf_spec {declared : List (ℕ × ByteArray)} {e : ℕ × ByteArray} (mem : e ∈ declared) :
    declared[placeOf declared e]? = some e := by
  have h : ∃ i, declared[i]? = some e := List.mem_iff_getElem?.mp mem
  unfold placeOf
  rw [dite_eq_left_of_eq_true (eq_true h)]
  exact Classical.choose_spec h

/-- A pass's fixed operand of a record: its number and the root the pass states for it. -/
def operandAt (p : Pass) (r : UnitRecord) : ℕ × ByteArray :=
  (r.matmul.weight, (p.weightRoots.lookup r.matmul.weight).getD ByteArray.empty)

/-- A record of the pass as the library's call. -/
noncomputable def callOf (declared : List (ℕ × ByteArray)) (p : Pass) (rp : UnitRecord × ℕ) :
    _root_.Constructions.PearlPlus.Call :=
  ⟨placeOf declared (operandAt p rp.1), code p.rootsA[rp.2]!, shapeOf p.scheme rp.1⟩

/-- **The pass as the library's ticket**: the transcript's root, and one call a record. -/
noncomputable def ticketOf (declared : List (ℕ × ByteArray)) (p : Pass) : _root_.Constructions.PearlPlus.Ticket :=
  ⟨code p.transcriptRoot, p.records.zipIdx.map (callOf declared p)⟩

/-- **A tile's opening as the library's**: each row its bytes and its path; the leaf's opened bytes are the blind. -/
def openingOf (o : TileOpening) : _root_.Constructions.PearlPlus.Opening :=
  ⟨o.a.map fun l => (natsOf l.value, l.path.map code), o.b.map fun l => (natsOf l.value, l.path.map code),
    natsOf o.leaf.value, o.leaf.path.map code⟩

/-- The pass's tiles in the order of its records, each with its record and the record's place. -/
def cellsOf (p : Pass) : List ((UnitRecord × ℕ) × (List ℕ × List ℕ)) :=
  p.records.zipIdx.flatMap fun rp => (p.scheme.tiles rp.1.matmul.m rp.1.matmul.n).map (Prod.mk rp)

variable (tickets : PouwVerifier.PearlPlus.Scheme → UnitRecord → List ℕ → List ℕ → ℕ)
  (sample : ℕ → List ℕ → ℕ → List ℕ)

theorem deployed_opens : (deployed tickets sample).opens = opensWord := rfl

theorem deployed_digest (w : Ops × Checked) : (deployed tickets sample).digest w = code (leaf w.2) := rfl

theorem deployed_layout (s : PouwVerifier.PearlPlus.Scheme) (r : UnitRecord) :
    (deployed tickets sample).layout (shapeOf s r) =
      (s.tiles r.matmul.m r.matmul.n).map fun rc => ⟨rc.1, rc.2, tickets s r rc.1 rc.2⟩ := by
  show (match recordOf (shapeOf s r) with
    | some (s, r) => (s.tiles r.matmul.m r.matmul.n).map fun rc : List ℕ × List ℕ =>
        (⟨rc.1, rc.2, tickets s r rc.1 rc.2⟩ : _root_.Constructions.PearlPlus.Tile)
    | none => []) = _
  rw [recordOf_shapeOf]

/-- The library lays the ticket out as the pass's tiles. -/
theorem tiles_ticketOf (declared : List (ℕ × ByteArray)) (p : Pass) :
    _root_.Constructions.PearlPlus.tiles (deployed tickets sample) (ticketOf declared p) =
      (cellsOf p).map fun x => (callOf declared p x.1, ⟨x.2.1, x.2.2, tickets p.scheme x.1.1 x.2.1 x.2.2⟩) := by
  simp only [_root_.Constructions.PearlPlus.tiles, ticketOf, cellsOf, List.flatMap_map, List.map_flatMap, List.map_map]
  refine List.flatMap_congr fun rp _ => ?_
  show ((deployed tickets sample).layout (shapeOf p.scheme rp.1)).map _ = _
  rw [deployed_layout, List.map_map]
  rfl

/-- **Open: the deployed enumeration.** The tile `tile?` gives at an id is the one at that place among the pass's
tiles in the order of its records. A property of `Pass.tile?` and `Scheme.tiles` alone. -/
def Enumerated (p : Pass) : Prop :=
  ∀ tid pos rows cols, p.tile? tid = some (pos, rows, cols) →
    (cellsOf p)[tid]? = some ((p.records[pos]!, pos), (rows, cols))

private theorem opensAll_map (S : _root_.Constructions.PearlPlus.Scheme) (domain : List ℕ) (root : ℕ)
    (f : LeafOpening → List ℕ × List ℕ) : ∀ os : List LeafOpening,
    _root_.Constructions.PearlPlus.opensAll S domain root (os.map (·.position)) (os.map f) =
      os.all fun l => S.opens domain root l.position (f l).1 (f l).2
  | [] => rfl
  | l :: os => by simp [_root_.Constructions.PearlPlus.opensAll, opensAll_map S domain root f os]

@[simp] private theorem map_uncode_code (π : List ByteArray) : (π.map code).map uncode = π := by
  simp [Function.comp_def]

set_option maxHeartbeats 1000000 in
/-- **One tile.** The deployed tile check's meaning gives the library's equation, on the pass read as a ticket and
the opening read as words, with the deployed primitives: at the pass's salt, under the declaration's roots. It takes
the deployed enumeration (`Enumerated`), that the declaration registers every record's fixed operand under the
pass's root for it, that its fold is the pass's, and that the pass counts its tiles. ONE tile of one execution. -/
theorem refines_tile {declared : List (ℕ × ByteArray)} {p : Pass} {tid : ℕ} {o : TileOpening}
    {bound : Option String} (h : TileEquation p tid o bound) (enumerated : Enumerated p)
    (registered : ∀ pos rows cols, p.tile? tid = some (pos, rows, cols) → operandAt p p.records[pos]! ∈ declared)
    (folded : PouwCommit.weightsRoot declared = .ok p.weightsRoot) (counted : (cellsOf p).length = p.count) :
    _root_.Constructions.PearlPlus.Equation (deployed tickets sample) (rootsOf declared) (code p.salt)
      (ticketOf declared p) tid (openingOf o) bound.isNone := by
  obtain ⟨pos, rows, cols, ops, ch, htile, hrows, hcols, hpos, hoa, hob, hot, hf, hleaf, hrule, hbound, -⟩ := h
  have cell := enumerated tid pos rows cols htile
  have mem := registered pos rows cols htile
  refine ⟨callOf declared p (p.records[pos]!, pos),
    ⟨rows, cols, tickets p.scheme p.records[pos]! rows cols⟩, rootWord (operandAt p p.records[pos]!), (ops, ch),
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [tiles_ticketOf, List.getElem?_map, cell]; rfl
  · show (rootsOf declared)[placeOf declared (operandAt p p.records[pos]!)]? = _
    rw [rootsOf, List.getElem?_map, placeOf_spec mem]; rfl
  · have key : ∀ l : LeafOpening, (deployed tickets sample).opens
        (_root_.Constructions.PearlPlus.domainA (code p.salt) (callOf declared p (p.records[pos]!, pos)))
        (code p.rootsA[pos]!) l.position (natsOf l.value) (l.path.map code) =
        opens (rowsDomain (activationBinding p.salt p.records[pos]!.matmul.index) p.records[pos]!.matmul.index
          p.records[pos]!.matmul.m HM96 false) p.rootsA[pos]! ROW_SCHEMA l := by
      intro l
      cases l
      simp only [deployed_opens, _root_.Constructions.PearlPlus.domainA, opensWord, callOf, recordOf_shapeOf,
        uncode_code, bytesOf_natsOf, map_uncode_code]
    rw [← hrows]
    show _root_.Constructions.PearlPlus.opensAll (deployed tickets sample)
      (_root_.Constructions.PearlPlus.domainA (code p.salt) (callOf declared p (p.records[pos]!, pos)))
      (code p.rootsA[pos]!) (o.a.map (·.position)) (o.a.map fun l => (natsOf l.value, l.path.map code)) = true
    rw [opensAll_map]
    simp only [key]
    exact hoa
  · have key : ∀ l : LeafOpening, (deployed tickets sample).opens
        (_root_.Constructions.PearlPlus.domainB (callOf declared p (p.records[pos]!, pos)))
        (rootWord (operandAt p p.records[pos]!)) l.position (natsOf l.value) (l.path.map code) =
        opens (rowsDomain (weightBinding p.records[pos]!.matmul.weight) (-2) p.records[pos]!.matmul.n HM96 false)
          ((List.lookup p.records[pos]!.matmul.weight p.weightRoots).getD ByteArray.empty) ROW_SCHEMA l := by
      intro l
      cases l
      simp only [deployed_opens, _root_.Constructions.PearlPlus.domainB, opensWord, callOf, recordOf_shapeOf,
        operandOfWord_rootWord, operandAt, bytesOf_natsOf, map_uncode_code]
    rw [← hcols]
    show _root_.Constructions.PearlPlus.opensAll (deployed tickets sample)
      (_root_.Constructions.PearlPlus.domainB (callOf declared p (p.records[pos]!, pos)))
      (rootWord (operandAt p p.records[pos]!)) (o.b.map (·.position))
      (o.b.map fun l => (natsOf l.value, l.path.map code)) = true
    rw [opensAll_map]
    simp only [key]
    exact hob
  · simp only [formed, noiseOf, htile] at hf
    show (match recordOf (shapeOf p.scheme p.records[pos]!), operandOfWord (rootWord (operandAt p p.records[pos]!)) with
      | some (_, r), some (_, x) => (do
          let wn ← fixedNoise (uncode (code p.salt)) x r.matmul.k
          let ops ← encode (uncode (code p.salt)) x wn r.matmul.index r.matmul.k rows
            (((openingOf o).a.map fun x : List ℕ × List ℕ => x.1).map fun v => openedValue (bytesOf v))
            cols (((openingOf o).b.map fun x : List ℕ × List ℕ => x.1).map fun v => openedValue (bytesOf v))
          pure (ops, ← checked ops)).toOption
      | _, _ => none) = some (ops, ch)
    simp only [recordOf_shapeOf, operandOfWord_rootWord, uncode_code, openingOf, List.map_map, Function.comp_def,
      bytesOf_natsOf, operandAt]
    rw [hf]; rfl
  · subst hpos
    rw [deployed_opens, deployed_digest]
    simp only [_root_.Constructions.PearlPlus.domainT]
    rw [tiles_ticketOf, List.length_map, counted]
    simp only [ticketOf, openingOf]
    rw [opensWord_transcript, rootsOf, operandsOf_map, folded, uncode_code, uncode_code, uncode_code,
      bytesOf_natsOf, map_uncode_code, Bool.and_eq_true]
    exact ⟨hot, decide_eq_true hleaf⟩
  · show (match recordOf (shapeOf p.scheme p.records[pos]!) with
      | some (_, r) => (Rule.rowsFailure r rows cols ops).isNone
      | none => false) = true
    simp only [recordOf_shapeOf, hrule]; rfl
  · show (match recordOf (shapeOf p.scheme p.records[pos]!) with
      | some (s, r) => (match Rule.inertBoundCheck s r rows cols ops with | .ok none => true | _ => false)
      | none => false) = bound.isNone
    simp only [recordOf_shapeOf, hbound]
    cases bound <;> rfl

end Verity.Constructions.Pouw.Refines
