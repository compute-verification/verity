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

private theorem mem_zip_map {α β : Type} (f : α → β) : ∀ (l : List α) (x : α × β), x ∈ l.zip (l.map f) →
    x.1 ∈ l ∧ x.2 = f x.1
  | [], _, h => by simp at h
  | a :: l, x, h => by
    rw [List.map_cons, List.zip_cons_cons] at h
    rcases List.mem_cons.mp h with rfl | h
    · exact ⟨List.mem_cons_self, rfl⟩
    · exact ⟨List.mem_cons_of_mem _ (mem_zip_map f l x h).1, (mem_zip_map f l x h).2⟩

private theorem lookup_mem {α β : Type} [BEq α] [LawfulBEq α] : ∀ (l : List (α × β)) (a : α) (b : β),
    l.lookup a = some b → (a, b) ∈ l
  | [], _, _, h => by simp at h
  | (a', b') :: l, a, b, h => by
    rw [List.lookup_cons] at h
    by_cases e : a == a'
    · simp only [e] at h
      cases h
      rw [eq_of_beq e]
      exact List.mem_cons_self
    · simp only [e] at h
      exact List.mem_cons_of_mem _ (lookup_mem l a b h)

variable {B : Boundary} {P : Params} {select : Rounds.Message → Option Declaration}

/-- The openings a run sends for the tiles the library draws, as the library's words. -/
noncomputable def openingsOf (r : AcceptedRun B P select) (declared : List (ℕ × ByteArray)) (p : Pass) (source : ℕ) :
    List ℕ :=
  _root_.Constructions.PearlPlus.unframes
    (((_root_.Constructions.PearlPlus.picks (deployed tickets sample) (ticketOf declared p) source).map fun tid =>
      openingOf ((r.opener 0 tid).toOption.getD default)).map _root_.Constructions.PearlPlus.Opening.words)

/-- **The deployed check refines the library's**, for a run of one retained pass. If the deployed `check` accepted
the run's bytes, the library's check accepts the words read from them: the declaration's operands, the ticket read
from the pass, the openings read from the run's, under the scheme of the deployed primitives, at any coin whose salt
is the pass's. ONE execution. It takes, of the deployed code, what is not proved here: the enumeration
(`Enumerated`), that the declaration registers the operands the pass's tiles read, that its fold is the pass's, that
the pass counts its tiles; and of the sample, which `deployed` does not instantiate, that the ticket has tickets and
that every tile the library draws is one the deployed plan asked for (`drawn`). -/
theorem refines (r : AcceptedRun B P select) (p : Pass) (one : r.passes = [p]) (declared : List (ℕ × ByteArray))
    (coin source : ℕ) (salted : (deployed tickets sample).salt coin (rootsOf declared) = code p.salt)
    (enumerated : Enumerated p)
    (registered : ∀ tid pos rows cols, p.tile? tid = some (pos, rows, cols) → operandAt p p.records[pos]! ∈ declared)
    (folded : PouwCommit.weightsRoot declared = .ok p.weightsRoot) (counted : (cellsOf p).length = p.count)
    (ticketed : 0 < _root_.Constructions.PearlPlus.total (deployed tickets sample) (ticketOf declared p))
    (drawn : ∀ tid ∈ _root_.Constructions.PearlPlus.picks (deployed tickets sample) (ticketOf declared p) source,
      (0, tid) ∈ r.decoded.plan.todo) :
    (_root_.Constructions.PearlPlus.checks (deployed tickets sample) (rootsOf declared) coin
      (ticketOf declared p).words source (openingsOf tickets sample r declared p source)).isSome := by
  refine _root_.Constructions.PearlPlus.checks_of_equations (rootsOf declared) coin source (ticketOf declared p) _
    ticketed (by simp) fun x mem => ?_
  obtain ⟨at_, eq⟩ := mem_zip_map _ _ x mem
  obtain ⟨q, o, bound, hq, ho, tile⟩ := r.opened 0 x.1 (drawn x.1 at_)
  rw [one] at hq
  cases Option.some.inj hq
  refine ⟨bound.isNone, ?_⟩
  rw [eq, ho, salted]
  exact refines_tile tickets sample tile enumerated (registered x.1) folded counted

/-- **The salt the library computes is the pass's**, where the first challenge decodes to the coins `k` and the
deployed `declaredSalt` of them and a record `w` is the pass's salt: the library's scheme, on the challenge's bytes as
its coin and the operands `w` registers as its declaration, gives that salt. -/
theorem salted {c : ByteArray} {k : Coins} (hk : Coins.ofChallenge? c = some k) {w : Lean.Json} {p : Pass}
    (hs : declaredSalt k w = .ok p.salt) :
    (deployed tickets sample).salt (code c) (rootsOf (declaredRoots w)) = code p.salt := by
  show code (((PouwCommit.weightsRoot (operandsOf (rootsOf (declaredRoots w)))).bind fun fold =>
    match Coins.ofChallenge? (uncode (code c)) with
    | some k => k.saltAt fold
    | none => .error "").toOption.getD .empty) = _
  rw [rootsOf, operandsOf_map, uncode_code, hk]
  unfold declaredSalt at hs
  rw [hs]; rfl

/-- **The refinement on a declared version-2 record.** An accepted run of the deployed boundary, of one retained
pass, on a declaration whose record `w` states version 2: the library's check accepts the words read from the run
(`refines`), at the first challenge's bytes as its coin and the operands `w` registers as its declaration; or the
run exhibits one of the three collisions of `AcceptedRun.salt_declared`, returned. The salt needs no hypothesis: it
is the library's. -/
theorem refines_declared (r : AcceptedRun Boundary.bytes P select) {c : ByteArray} {k : Coins}
    (hc : bytes? r.transcript.salt = some c) (hk : Coins.ofChallenge? c = some k) {w : Lean.Json}
    (hw : r.declared.window = some w) (version : wVersion w = .ok W_VERSION) (p : Pass) (one : r.passes = [p])
    (source : ℕ) (enumerated : Enumerated p)
    (stated : ∀ tid pos rows cols, p.tile? tid = some (pos, rows, cols) →
      (p.weightRoots.lookup p.records[pos]!.matmul.weight).isSome)
    (folded : PouwCommit.weightsRoot (declaredRoots w) = .ok p.weightsRoot)
    (counted : (cellsOf p).length = p.count)
    (ticketed : 0 < _root_.Constructions.PearlPlus.total (deployed tickets sample) (ticketOf (declaredRoots w) p))
    (drawn : ∀ tid ∈ _root_.Constructions.PearlPlus.picks (deployed tickets sample) (ticketOf (declaredRoots w) p)
      source, (0, tid) ∈ r.decoded.plan.todo) :
    (_root_.Constructions.PearlPlus.checks (deployed tickets sample) (rootsOf (declaredRoots w)) (code c)
      (ticketOf (declaredRoots w) p).words source (openingsOf tickets sample r (declaredRoots w) p source)).isSome ∨
      (∃ o, CoinCollision 0 o (k.opening 0 p.weightsRoot)) ∨ SaltCollision k p.weightsRoot p.weightsRoot ∨
      FoldCollision p.weightRoots p.weightRoots := by
  rcases r.salt_declared (k := k) (by rw [hc]; exact hk) hw version with ok | coin | salt | fold
  · obtain ⟨perm, hs⟩ := ok p (by rw [one]; exact List.mem_singleton_self p)
    refine .inl (refines tickets sample r p one _ _ source (salted tickets sample hk hs) enumerated
      (fun tid pos rows cols ht => ?_) folded counted ticketed drawn)
    obtain ⟨x, hx⟩ := Option.isSome_iff_exists.mp (stated tid pos rows cols ht)
    refine perm.mem_iff.mp ?_
    rw [operandAt, hx]
    exact lookup_mem _ _ _ hx
  · obtain ⟨q, hq, o, h⟩ := coin
    rw [one] at hq
    cases List.mem_singleton.mp hq
    exact .inr (.inl ⟨o, h⟩)
  · obtain ⟨q, hq, q', hq', h⟩ := salt
    rw [one] at hq hq'
    cases List.mem_singleton.mp hq
    cases List.mem_singleton.mp hq'
    exact .inr (.inr (.inl h))
  · obtain ⟨q, hq, q', hq', h⟩ := fold
    rw [one] at hq hq'
    cases List.mem_singleton.mp hq
    cases List.mem_singleton.mp hq'
    exact .inr (.inr (.inr h))

end Verity.Constructions.Pouw.Refines
