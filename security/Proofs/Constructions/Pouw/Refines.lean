import Proofs.Constructions.Pouw.General
import Proofs.Constructions.Pouw.RefinesCells
import constructions.PearlPlus.Complete

/-!
# PoUW, the deployed check refines the library's

`constructions/PearlPlus` states Pearl+ over words, its primitives the fields of a `Scheme`. Here the scheme is
`deployed`: its commitment is the deployed `hm96-sha512` opening check under the deployed domains, its salt the
deployed `saltOf` at the fold of the declared roots, its words the deployed `encode` and `checked`, its rules
`Rule.rowsFailure` and `Rule.inertBoundCheck`. `refines_tile` is one tile: the deployed tile check's meaning
(`TileEquation`) gives the library's `Equation` on the tile's words. `refines` is one run of one retained pass: the
library's check accepts the words read from the messages the deployed check accepted.

`deployed width t` is every deployed function, the sample included: a tile's tickets are the deployed `tickets` of a
lone pass (the shape carries the pass's denominator), and the draw is the deployed key (`drawKey` of the source on the
run's commitment) and streams. The deployed sample is keyed on `runCommitment`, which reads the records root and the
salt; the library's sample reads only the ticket's words, so the ticket's root word carries the commitment beside the
transcript root (`rootPair`). `drawn_of_run`: the tiles the library draws are those the deployed plan opened.
`refines_declared` is the refinement with no hypothesis on the deployed code (`RefinesCells.lean`: `enumerated`,
`load_count`, the tickets); its scope is one retained pass whose tickets hold weight. The bits of the library's wire
are not read: the statement is on words.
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

/-- A call's shape: the scheme's tiling, the record and the denominator its pass scales tickets by, as words, and
back. -/
def shapeOf (s : PouwVerifier.PearlPlus.Scheme) (r : UnitRecord) (den : ℕ) : List ℕ :=
  _root_.Constructions.PearlPlus.unframes
    [[s.kMin, s.tileM, s.tileN, r.matmul.index, r.matmul.m, r.matmul.k, r.matmul.n, r.matmul.weight, r.realRows,
      r.kKept, den], r.excludedA, r.excludedB, r.voluntaryA, r.voluntaryB]

def recordOf (shape : List ℕ) : Option (PouwVerifier.PearlPlus.Scheme × UnitRecord × ℕ) :=
  match _root_.Constructions.PearlPlus.frames shape with
  | some [[kMin, tileM, tileN, index, m, k, n, weight, realRows, kKept, den], eA, eB, vA, vB] =>
    some (⟨kMin, tileM, tileN⟩, ⟨⟨index, m, k, n, weight⟩, realRows, kKept, eA, eB, vA, vB⟩, den)
  | _ => none

@[simp] theorem recordOf_shapeOf (s : PouwVerifier.PearlPlus.Scheme) (r : UnitRecord) (den : ℕ) :
    recordOf (shapeOf s r den) = some (s, r, den) := by
  simp [recordOf, shapeOf, _root_.Constructions.PearlPlus.frames_unframes]

/-- The ticket's root word: the pass's transcript root and the run's commitment, which the sample is keyed on. -/
def rootPair (transcript commitment : ByteArray) : ℕ := Encodable.encode [natsOf transcript, natsOf commitment]

def transcriptOf (n : ℕ) : ByteArray :=
  match Encodable.decode (α := List (List ℕ)) n with
  | some [x, _] => bytesOf x
  | _ => .empty

def commitmentOf (n : ℕ) : ByteArray :=
  match Encodable.decode (α := List (List ℕ)) n with
  | some [_, y] => bytesOf y
  | _ => .empty

@[simp] theorem transcriptOf_rootPair (x y : ByteArray) : transcriptOf (rootPair x y) = x := by
  simp [transcriptOf, rootPair, bytesOf_natsOf]

@[simp] theorem commitmentOf_rootPair (x y : ByteArray) : commitmentOf (rootPair x y) = y := by
  simp [commitmentOf, rootPair, bytesOf_natsOf]

/-- The deployed sample on the library's words: the run's key `drawKey` of the source on the commitment the ticket's
root carries, then sample `j`'s integer below the total from its stream `("u", j)` (`DrawIsOnItsStreams`). A stream
that gives none gives 0 here; the deployed check refuses that run. -/
def drawSample (t source : ℕ) (words : List ℕ) (W : ℕ) : List ℕ :=
  match _root_.Constructions.PearlPlus.readTicket words with
  | some T =>
    match PouwVerifier.PearlPlus.drawKey (uncode source) (commitmentOf T.root) with
    | .ok key => (List.range t).map fun j =>
        (FlockSoundness.Randomness.uniformOn W
          (FlockSoundness.Randomness.stream key [.str "u", .int j] (DRAW_WORDS * Flock.Draw.width W))).getD 0
    | .error _ => []
  | none => []

/-! ## The deployed primitives as the library's scheme -/

/-- The deployed opening check in the library's domains: a call's activation rows under the salt, a fixed operand's
rows, and the transcript, whose opened value is the leaf's digest and then the opened bytes. -/
def opensWord (domain : List ℕ) (root i : ℕ) (v π : List ℕ) : Bool :=
  match domain with
  | 0 :: salt :: shape =>
    match recordOf shape with
    | some (_, r, _) => opens (rowsDomain (activationBinding (uncode salt) r.matmul.index) r.matmul.index r.matmul.m HM96 false)
        (uncode root) ROW_SCHEMA ⟨i, bytesOf v, π.map uncode⟩
    | none => false
  | 1 :: _ :: shape =>
    match recordOf shape, operandOfWord root with
    | some (_, r, _), some (_, x) => opens (rowsDomain (weightBinding r.matmul.weight) (-2) r.matmul.n HM96 false) x
        ROW_SCHEMA ⟨i, bytesOf v, π.map uncode⟩
    | _, _ => false
  | 2 :: salt :: tiles :: roots =>
    match v with
    | digest :: opened =>
      opens (transcriptDomain (uncode salt) ((PouwCommit.weightsRoot (operandsOf roots)).toOption.getD .empty) tiles HM96)
        (transcriptOf root) TILE_SCHEMA ⟨i, bytesOf opened, π.map uncode⟩ &&
      decide (uncode digest = openedValue (bytesOf opened))
    | [] => false
  | _ => false

theorem opensWord_transcript (salt tiles : ℕ) (roots : List ℕ) (root i digest : ℕ) (opened π : List ℕ) :
    opensWord (2 :: salt :: tiles :: roots) root i (digest :: opened) π =
      (opens (transcriptDomain (uncode salt) ((PouwCommit.weightsRoot (operandsOf roots)).toOption.getD .empty) tiles HM96)
        (transcriptOf root) TILE_SCHEMA ⟨i, bytesOf opened, π.map uncode⟩ &&
      decide (uncode digest = openedValue (bytesOf opened))) := rfl

/-- **The deployed scheme**, at `width` bits a word on the library's wire and `t` draws. Every field is the deployed
function; `commit` and `path`, the prover's, are not read by the check. -/
noncomputable def deployed (width t : ℕ) : _root_.Constructions.PearlPlus.Scheme where
  width := width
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
    | some (s, r, den) => (s.tiles r.matmul.m r.matmul.n).map fun rc => ⟨rc.1, rc.2, tileTickets r den rc.1 rc.2⟩
    | none => []
  product salt rootB shape g a b := match recordOf shape, operandOfWord rootB with
    | some (_, r, _), some (_, x) => (do
        let wn ← fixedNoise (uncode salt) x r.matmul.k
        let ops ← encode (uncode salt) x wn r.matmul.index r.matmul.k g.rows (a.map fun v => openedValue (bytesOf v))
          g.cols (b.map fun v => openedValue (bytesOf v))
        pure (ops, ← checked ops)).toOption
    | _, _ => none
  rule shape g w := match recordOf shape with
    | some (_, r, _) => (Rule.rowsFailure r g.rows g.cols w.1).isNone
    | none => false
  within shape g w := match recordOf shape with
    | some (s, r, _) => (match Rule.inertBoundCheck s r g.rows g.cols w.1 with | .ok none => true | _ => false)
    | none => false
  sample := drawSample t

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
  ⟨placeOf declared (operandAt p rp.1), code p.rootsA[rp.2]!, shapeOf p.scheme rp.1 (denOf p)⟩

/-- **The pass as the library's ticket**: the transcript's root with the run's commitment, and one call a record. -/
noncomputable def ticketOf (declared : List (ℕ × ByteArray)) (p : Pass) : _root_.Constructions.PearlPlus.Ticket :=
  ⟨rootPair p.transcriptRoot (runCommitment [p]), p.records.zipIdx.map (callOf declared p)⟩

/-- **A tile's opening as the library's**: each row its bytes and its path; the leaf's opened bytes are the blind. -/
def openingOf (o : TileOpening) : _root_.Constructions.PearlPlus.Opening :=
  ⟨o.a.map fun l => (natsOf l.value, l.path.map code), o.b.map fun l => (natsOf l.value, l.path.map code),
    natsOf o.leaf.value, o.leaf.path.map code⟩

variable (width t : ℕ)

theorem deployed_opens : (deployed width t).opens = opensWord := rfl

theorem deployed_digest (w : Ops × Checked) : (deployed width t).digest w = code (leaf w.2) := rfl

theorem deployed_layout (s : PouwVerifier.PearlPlus.Scheme) (r : UnitRecord) (den : ℕ) :
    (deployed width t).layout (shapeOf s r den) =
      (s.tiles r.matmul.m r.matmul.n).map fun rc => ⟨rc.1, rc.2, tileTickets r den rc.1 rc.2⟩ := by
  show (match recordOf (shapeOf s r den) with
    | some (s, r, den) => (s.tiles r.matmul.m r.matmul.n).map fun rc : List ℕ × List ℕ =>
        (⟨rc.1, rc.2, tileTickets r den rc.1 rc.2⟩ : _root_.Constructions.PearlPlus.Tile)
    | none => []) = _
  rw [recordOf_shapeOf]

/-- The library lays the ticket out as the pass's tiles. -/
theorem tiles_ticketOf (declared : List (ℕ × ByteArray)) (p : Pass) :
    _root_.Constructions.PearlPlus.tiles (deployed width t) (ticketOf declared p) =
      (cellsOf p).map fun x => (callOf declared p x.1, ⟨x.2.1, x.2.2, tileTickets x.1.1 (denOf p) x.2.1 x.2.2⟩) := by
  simp only [_root_.Constructions.PearlPlus.tiles, ticketOf, cellsOf, List.flatMap_map, List.map_flatMap, List.map_map]
  refine List.flatMap_congr fun rp _ => ?_
  show ((deployed width t).layout (shapeOf p.scheme rp.1 (denOf p))).map _ = _
  rw [deployed_layout, List.map_map]
  rfl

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
    _root_.Constructions.PearlPlus.Equation (deployed width t) (rootsOf declared) (code p.salt)
      (ticketOf declared p) tid (openingOf o) bound.isNone := by
  obtain ⟨pos, rows, cols, ops, ch, htile, hrows, hcols, hpos, hoa, hob, hot, hf, hleaf, hrule, hbound, -⟩ := h
  have cell := enumerated tid pos rows cols htile
  have mem := registered pos rows cols htile
  refine ⟨callOf declared p (p.records[pos]!, pos),
    ⟨rows, cols, tileTickets p.records[pos]! (denOf p) rows cols⟩, rootWord (operandAt p p.records[pos]!), (ops, ch),
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [tiles_ticketOf, List.getElem?_map, cell]; rfl
  · show (rootsOf declared)[placeOf declared (operandAt p p.records[pos]!)]? = _
    rw [rootsOf, List.getElem?_map, placeOf_spec mem]; rfl
  · have key : ∀ l : LeafOpening, (deployed width t).opens
        (_root_.Constructions.PearlPlus.domainA (code p.salt) (callOf declared p (p.records[pos]!, pos)))
        (code p.rootsA[pos]!) l.position (natsOf l.value) (l.path.map code) =
        opens (rowsDomain (activationBinding p.salt p.records[pos]!.matmul.index) p.records[pos]!.matmul.index
          p.records[pos]!.matmul.m HM96 false) p.rootsA[pos]! ROW_SCHEMA l := by
      intro l
      cases l
      simp only [deployed_opens, _root_.Constructions.PearlPlus.domainA, opensWord, callOf, recordOf_shapeOf,
        uncode_code, bytesOf_natsOf, map_uncode_code]
    rw [← hrows]
    show _root_.Constructions.PearlPlus.opensAll (deployed width t)
      (_root_.Constructions.PearlPlus.domainA (code p.salt) (callOf declared p (p.records[pos]!, pos)))
      (code p.rootsA[pos]!) (o.a.map (·.position)) (o.a.map fun l => (natsOf l.value, l.path.map code)) = true
    rw [opensAll_map]
    simp only [key]
    exact hoa
  · have key : ∀ l : LeafOpening, (deployed width t).opens
        (_root_.Constructions.PearlPlus.domainB (callOf declared p (p.records[pos]!, pos)))
        (rootWord (operandAt p p.records[pos]!)) l.position (natsOf l.value) (l.path.map code) =
        opens (rowsDomain (weightBinding p.records[pos]!.matmul.weight) (-2) p.records[pos]!.matmul.n HM96 false)
          ((List.lookup p.records[pos]!.matmul.weight p.weightRoots).getD ByteArray.empty) ROW_SCHEMA l := by
      intro l
      cases l
      simp only [deployed_opens, _root_.Constructions.PearlPlus.domainB, opensWord, callOf, recordOf_shapeOf,
        operandOfWord_rootWord, operandAt, bytesOf_natsOf, map_uncode_code]
    rw [← hcols]
    show _root_.Constructions.PearlPlus.opensAll (deployed width t)
      (_root_.Constructions.PearlPlus.domainB (callOf declared p (p.records[pos]!, pos)))
      (rootWord (operandAt p p.records[pos]!)) (o.b.map (·.position))
      (o.b.map fun l => (natsOf l.value, l.path.map code)) = true
    rw [opensAll_map]
    simp only [key]
    exact hob
  · simp only [formed, noiseOf, htile] at hf
    show (match recordOf (shapeOf p.scheme p.records[pos]! (denOf p)), operandOfWord (rootWord (operandAt p p.records[pos]!)) with
      | some (_, r, _), some (_, x) => (do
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
    rw [opensWord_transcript, rootsOf, operandsOf_map, folded, transcriptOf_rootPair, uncode_code, uncode_code,
      bytesOf_natsOf, map_uncode_code, Bool.and_eq_true]
    exact ⟨hot, decide_eq_true hleaf⟩
  · show (match recordOf (shapeOf p.scheme p.records[pos]! (denOf p)) with
      | some (_, r, _) => (Rule.rowsFailure r rows cols ops).isNone
      | none => false) = true
    simp only [recordOf_shapeOf, hrule]; rfl
  · show (match recordOf (shapeOf p.scheme p.records[pos]! (denOf p)) with
      | some (s, r, _) => (match Rule.inertBoundCheck s r rows cols ops with | .ok none => true | _ => false)
      | none => false) = bound.isNone
    simp only [recordOf_shapeOf, hbound]
    cases bound <;> rfl

/-! ## The sample -/

theorem weights_ticketOf (declared : List (ℕ × ByteArray)) (p : Pass) :
    _root_.Constructions.PearlPlus.weights (deployed width t) (ticketOf declared p) = (tickets [p]).map (·.2) := by
  rw [tickets_weights, _root_.Constructions.PearlPlus.weights, tiles_ticketOf, List.map_map]
  rfl

theorem total_ticketOf (declared : List (ℕ × ByteArray)) (p : Pass) :
    _root_.Constructions.PearlPlus.total (deployed width t) (ticketOf declared p) = ticketTotal (tickets [p]) := by
  rw [_root_.Constructions.PearlPlus.total, weights_ticketOf]
  rfl

theorem owner_pickIdx : ∀ (ws : List ℕ) (n : ℕ), _root_.Constructions.PearlPlus.owner ws n = pickIdx ws n
  | [], _ => rfl
  | w :: ws, n => by
    simp only [_root_.Constructions.PearlPlus.owner, pickIdx, owner_pickIdx ws]

/-- The library's sample at `deployed`, on a lone pass's ticket and the source `src`: sample `j` is the integer of
stream `("u", j)` of the run's key. -/
theorem drawSample_ticketOf (declared : List (ℕ × ByteArray)) (p : Pass) (src key : ByteArray)
    (hkey : PouwVerifier.PearlPlus.drawKey src (runCommitment [p]) = .ok key) :
    (deployed width t).sample (code src) (ticketOf declared p).words
        (_root_.Constructions.PearlPlus.total (deployed width t) (ticketOf declared p)) =
      (List.range t).map fun j => (FlockSoundness.Randomness.uniformOn (ticketTotal (tickets [p]))
        (FlockSoundness.Randomness.stream key [.str "u", .int j] (sampleBytes (tickets [p])))).getD 0 := by
  show drawSample t _ _ _ = _
  rw [drawSample, _root_.Constructions.PearlPlus.readTicket_words, total_ticketOf]
  simp only [ticketOf, commitmentOf_rootPair, uncode_code, hkey]
  rfl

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
    (((_root_.Constructions.PearlPlus.picks (deployed width t) (ticketOf declared p) source).map fun tid =>
      openingOf ((r.opener 0 tid).toOption.getD default)).map _root_.Constructions.PearlPlus.Opening.words)

/-- **The library draws the tiles the deployed check drew.** In an accepted run of one retained pass whose tickets
hold weight, every tile the library's sample at `deployed` draws, on the ticket read from the pass and the run's own
source, is one the deployed plan opens. ONE execution. -/
theorem drawn_of_run (r : AcceptedRun B P select) (p : Pass) (one : r.passes = [p]) (declared : List (ℕ × ByteArray))
    (hW : ticketTotal (tickets [p]) ≠ 0) :
    ∀ tid ∈ _root_.Constructions.PearlPlus.picks (deployed width P.draws) (ticketOf declared p)
      (code r.decoded.source), (0, tid) ∈ r.decoded.plan.todo := by
  obtain ⟨-, -, -, -, hroot, -, hsrc, key, drawn, hkey, hdraw, htodo, -, -⟩ :=
    planMeans r.input r.decoded.plan r.decoded.planned
  have hp : r.decoded.plan.passes = [p] := one
  have hs : r.decoded.plan.source = r.decoded.source :=
    Option.some.inj ((hsrc rfl).symm.trans rfl)
  rw [hroot, hp, hs] at hkey
  rw [hp] at hdraw htodo
  change draw [p] key P.draws = _ at hdraw
  have hd := drawIsOnItsStreams [p] key P.draws
  rw [hdraw, ite_eq_right hW] at hd
  obtain ⟨hlen, hall⟩ := mapM_eq_some_iff.1 hd.symm
  intro tid mem
  rw [_root_.Constructions.PearlPlus.picks, drawSample_ticketOf width P.draws declared p _ key hkey] at mem
  obtain ⟨n, hn, rfl⟩ := List.mem_map.1 mem
  obtain ⟨j, hj, rfl⟩ := List.mem_map.1 hn
  have hj' : j < (List.range P.draws).length := by simpa using List.mem_range.1 hj
  have e := hall j hj'
  rw [List.getElem_range] at e
  obtain ⟨x, hx, e⟩ := Option.bind_eq_some_iff.1 e
  split at e
  · rename_i lt
    have ht := tileOf_ticketAt (tickets [p]) x lt
    have hb := ticketAt_fst (tickets [p]) x lt
    rw [ht, getElem!_pos _ _ (hb ▸ (ticketAt (tickets [p]) ⟨x, lt⟩).1.isLt), tickets_ids] at e
    rw [htodo, todo]
    simp only [hx, Option.getD_some, weights_ticketOf, owner_pickIdx]
    refine List.mem_flatMap.2 ⟨(p, 0), by simp, List.mem_append_left _ (List.mem_filter.2 ⟨?_, by simp⟩)⟩
    rw [Option.some.inj e]
    exact List.getElem_mem _
  · cases e


/-- **The deployed check refines the library's**, for a run of one retained pass. If the deployed `check` accepted
the run's bytes, the library's check accepts the words read from them: the declaration's operands, the ticket read
from the pass, the openings read from the run's, under the scheme of the deployed primitives, at any coin whose salt
is the pass's. ONE execution. It takes, of the deployed code, what is not proved here: the enumeration
(`Enumerated`), that the declaration registers the operands the pass's tiles read, that its fold is the pass's, that
the pass counts its tiles; and of the sample, which `deployed` does not instantiate, that the ticket has tickets and
that every tile the library draws is one the deployed plan asked for (`drawn`). -/
theorem refines (r : AcceptedRun B P select) (p : Pass) (one : r.passes = [p]) (declared : List (ℕ × ByteArray))
    (coin source : ℕ) (salted : (deployed width t).salt coin (rootsOf declared) = code p.salt)
    (enumerated : Enumerated p)
    (registered : ∀ tid pos rows cols, p.tile? tid = some (pos, rows, cols) → operandAt p p.records[pos]! ∈ declared)
    (folded : PouwCommit.weightsRoot declared = .ok p.weightsRoot) (counted : (cellsOf p).length = p.count)
    (ticketed : 0 < _root_.Constructions.PearlPlus.total (deployed width t) (ticketOf declared p))
    (drawn : ∀ tid ∈ _root_.Constructions.PearlPlus.picks (deployed width t) (ticketOf declared p) source,
      (0, tid) ∈ r.decoded.plan.todo) :
    (_root_.Constructions.PearlPlus.checks (deployed width t) (rootsOf declared) coin
      (ticketOf declared p).words source (openingsOf width t r declared p source)).isSome := by
  refine _root_.Constructions.PearlPlus.checks_of_equations (rootsOf declared) coin source (ticketOf declared p) _
    ticketed (by simp) fun x mem => ?_
  obtain ⟨at_, eq⟩ := mem_zip_map _ _ x mem
  obtain ⟨q, o, bound, hq, ho, tile⟩ := r.opened 0 x.1 (drawn x.1 at_)
  rw [one] at hq
  cases Option.some.inj hq
  refine ⟨bound.isNone, ?_⟩
  rw [eq, ho, salted]
  exact refines_tile width t tile enumerated (registered x.1) folded counted

/-- **The salt the library computes is the pass's**, where the first challenge decodes to the coins `k` and the
deployed `declaredSalt` of them and a record `w` is the pass's salt: the library's scheme, on the challenge's bytes as
its coin and the operands `w` registers as its declaration, gives that salt. -/
theorem salted {c : ByteArray} {k : Coins} (hk : Coins.ofChallenge? c = some k) {w : Lean.Json} {p : Pass}
    (hs : declaredSalt k w = .ok p.salt) :
    (deployed width t).salt (code c) (rootsOf (declaredRoots w)) = code p.salt := by
  show code (((PouwCommit.weightsRoot (operandsOf (rootsOf (declaredRoots w)))).bind fun fold =>
    match Coins.ofChallenge? (uncode (code c)) with
    | some k => k.saltAt fold
    | none => .error "").toOption.getD .empty) = _
  rw [rootsOf, operandsOf_map, uncode_code, hk]
  unfold declaredSalt at hs
  rw [hs]; rfl

/-- **The refinement on a declared version-2 record.** An accepted run of the deployed boundary, of one retained
pass whose tickets hold weight, on a declaration whose record `w` states version 2: the library's check at
`deployed width P.draws` accepts the words read from the run (`refines`), at the first challenge's bytes as its coin,
the operands `w` registers as its declaration and the run's own source; or the run exhibits one of the three
collisions of `AcceptedRun.salt_declared`, returned. No hypothesis on the deployed code: the salt, the enumeration,
the count, the fold, the stated operands and the sample are each proved. ONE execution. -/
theorem refines_declared (r : AcceptedRun Boundary.bytes P select) {c : ByteArray} {k : Coins}
    (hc : bytes? r.transcript.salt = some c) (hk : Coins.ofChallenge? c = some k) {w : Lean.Json}
    (hw : r.declared.window = some w) (version : wVersion w = .ok W_VERSION) (p : Pass) (one : r.passes = [p])
    (hW : ticketTotal (tickets [p]) ≠ 0) :
    (_root_.Constructions.PearlPlus.checks (deployed width P.draws) (rootsOf (declaredRoots w)) (code c)
      (ticketOf (declaredRoots w) p).words (code r.decoded.source)
      (openingsOf width P.draws r (declaredRoots w) p (code r.decoded.source))).isSome ∨
      (∃ o, CoinCollision 0 o (k.opening 0 p.weightsRoot)) ∨ SaltCollision k p.weightsRoot p.weightsRoot ∨
      FoldCollision p.weightRoots p.weightRoots := by
  have mem : p ∈ r.passes := by rw [one]; exact List.mem_singleton_self p
  obtain ⟨man, -, hman⟩ := mapM_ok_mem (planMeans _ _ r.decoded.planned).2.1 p mem
  have stated := r.stated p mem
  rcases r.salt_declared (k := k) (by rw [hc]; exact hk) hw version with ok | coin | salt | fold
  · obtain ⟨perm, hs⟩ := ok p mem
    have folded : PouwCommit.weightsRoot (declaredRoots w) = .ok p.weightsRoot :=
      (weightsRoot_perm perm stated.distinct).symm.trans (load_salt hman).2
    have counted : (cellsOf p).length = p.count := (tileCount_cells p).trans (load_count hman)
    have ticketed : 0 < _root_.Constructions.PearlPlus.total (deployed width P.draws) (ticketOf (declaredRoots w) p) := by
      rw [total_ticketOf]; exact Nat.pos_of_ne_zero hW
    refine .inl (refines width P.draws r p one _ _ _ (salted width P.draws hk hs) (enumerated p)
      (fun tid pos rows cols ht => ?_) folded counted ticketed (drawn_of_run width r p one _ hW))
    obtain ⟨x, hx⟩ := Option.isSome_iff_exists.mp (stated.committed _ (tile?_mem ht))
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
