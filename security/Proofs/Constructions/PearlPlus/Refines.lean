module

public import Proofs.Constructions.PearlPlus.General
public import Proofs.Constructions.PearlPlus.Prove.Product
public import Proofs.Constructions.PearlPlus.RefinesCells
public import constructions.PearlPlus.Converse

/-!
# PoUW, the deployed check refines the library's

`constructions/PearlPlus` states Pearl+ over words, its primitives the fields of a `Scheme`. Here the scheme is
`deployed`: its commitment is the deployed `hm96-sha512` opening check under the deployed domains, its salt the
deployed `saltOf` at the fold of the declared roots, its words the deployed `encode` and `checked`, its rules
`Rule.rowsFailure` and `Rule.inertBoundCheck`. `refines_tile` is one tile: the deployed tile check's meaning
(`TileEquation`) gives the library's `Tile.Holds` on the tile's words; `converse_tile` is the converse where the call
commits no y. `refines` is one run of any number of retained
passes: the library's check accepts the words read from the messages the deployed check accepted.

`deployed width t` is every deployed function, the sample included: a tile's tickets are the deployed `tickets` of the
run (the shape carries the run's denominator), and the draw is the deployed key (`drawKey` of the source on the run's
commitment) and streams. The run's passes are one library ticket: its calls are every pass's in order, and its root
word carries the run's commitment, which the deployed sample is keyed on, and each pass's transcript root and count
(`runRoot`); a tile's place among the ticket's tiles names its pass and its id there (`slot`). `drawn_of_run`: the
tiles the library draws are those the deployed plan opened. `refines_declared` is the refinement with no hypothesis on
the deployed code (`RefinesCells.lean`: `enumerated`, the tickets); its scope is a run whose tickets hold
weight. The bits of the library's wire are not read: the statement is on words.
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.PearlPlus.Refines

open PouwCommit PouwVerifier.PearlPlus PouwVerifier.PearlPlus.Words Properties.Pouw.PearlPlus
open _root_.Constructions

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
  PearlPlus.unframes
    [[s.kMin, s.tileM, s.tileN, r.matmul.index, r.matmul.m, r.matmul.k, r.matmul.n, r.matmul.weight, r.realRows,
      r.kKept, den], r.excludedA, r.excludedB, r.voluntaryA, r.voluntaryB]

def recordOf (shape : List ℕ) : Option (PouwVerifier.PearlPlus.Scheme × UnitRecord × ℕ) :=
  match PearlPlus.frames shape with
  | some [[kMin, tileM, tileN, index, m, k, n, weight, realRows, kKept, den], eA, eB, vA, vB] =>
    some (⟨kMin, tileM, tileN⟩, ⟨⟨index, m, k, n, weight⟩, realRows, kKept, eA, eB, vA, vB⟩, den)
  | _ => none

@[simp] theorem recordOf_shapeOf (s : PouwVerifier.PearlPlus.Scheme) (r : UnitRecord) (den : ℕ) :
    recordOf (shapeOf s r den) = some (s, r, den) := by
  simp [recordOf, shapeOf, PearlPlus.frames_unframes]

/-- The ticket's root word: the run's commitment, which the sample is keyed on, then each pass's transcript root and
count of tiles. -/
def runRoot (commitment : ByteArray) (es : List (ByteArray × ℕ)) : ℕ :=
  Encodable.encode (natsOf commitment, es.map fun e => (natsOf e.1, e.2))

def commitmentOf (n : ℕ) : ByteArray :=
  match Encodable.decode (α := List ℕ × List (List ℕ × ℕ)) n with
  | some (c, _) => bytesOf c
  | none => .empty

def entriesOf (n : ℕ) : List (ByteArray × ℕ) :=
  match Encodable.decode (α := List ℕ × List (List ℕ × ℕ)) n with
  | some (_, es) => es.map fun e => (bytesOf e.1, e.2)
  | none => []

@[simp] theorem commitmentOf_runRoot (c : ByteArray) (es : List (ByteArray × ℕ)) :
    commitmentOf (runRoot c es) = c := by
  simp [commitmentOf, runRoot, bytesOf_natsOf]

@[simp] theorem entriesOf_runRoot (c : ByteArray) (es : List (ByteArray × ℕ)) : entriesOf (runRoot c es) = es := by
  simp [entriesOf, runRoot, bytesOf_natsOf, Function.comp_def]

/-- The transcript a place among the ticket's tiles is in, by the root word's counts, and the place in it. -/
def entryAt (root i : ℕ) : Option ((ByteArray × ℕ) × ℕ) :=
  (List.locate ((entriesOf root).map (·.2)) i).bind fun x => ((entriesOf root)[x.1]?).map fun e => (e, x.2)

/-- The deployed sample on the library's words: the run's key `drawKey` of the source on the commitment the ticket's
root carries, then sample `j`'s integer below the total from its stream `("u", j)` (`DrawIsOnItsStreams`). A stream
that gives none gives 0 here; the deployed check refuses that run. -/
def drawSample (t source : ℕ) (words : List ℕ) (W : ℕ) : List ℕ :=
  match PearlPlus.readTicket words with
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
  | 2 :: salt :: _ :: roots =>
    match v, entryAt root i with
    | digest :: opened, some ((transcript, count), tid) =>
      opens (transcriptDomain (uncode salt) ((PouwCommit.weightsRoot (operandsOf roots)).toOption.getD .empty) count HM96)
        transcript TILE_SCHEMA ⟨tid, bytesOf opened, π.map uncode⟩ &&
      decide (uncode digest = openedValue (bytesOf opened))
    | _, _ => false
  | _ => false

/-- **The deployed scheme**, at `width` bits a word on the library's wire and `t` draws. Every field is the deployed
function; `commit` and `path`, the prover's, are not read by the check. -/
noncomputable def deployed (width t : ℕ) : PearlPlus.Scheme where
  width := width
  Product := Prove.Product
  salt coin roots := code (((PouwCommit.weightsRoot (operandsOf roots)).bind fun fold =>
    match Coins.ofChallenge? (uncode coin) with
    | some k => k.saltAt fold
    | none => .error "").toOption.getD .empty)
  commit _ := 0
  path _ _ := []
  opens := opensWord
  digest w := code (leaf w.2)
  layout shape := match recordOf shape with
    | some (s, r, _) => (s.tiles r.matmul.m r.matmul.n).map fun rc => ⟨rc.1, rc.2⟩
    | none => []
  tickets shape g := match recordOf shape with
    | some (_, r, den) => tileTickets r den g.rows g.cols
    | none => 0
  product salt input := match recordOf input.shape, operandOfWord input.rootB with
    | some (_, r, _), some (_, x) => (do
        let wn ← fixedNoise (uncode salt) x r.matmul.k
        Prove.product (uncode salt) x wn r.matmul.index r.matmul.k
          input.tile.rows (input.a.map fun v => openedValue (bytesOf v))
          input.tile.cols (input.b.map fun v => openedValue (bytesOf v))).toOption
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

/-- A record of a pass as the library's call, its tickets at the run's denominator `den`. -/
noncomputable def callOf (declared : List (ℕ × ByteArray)) (den : ℕ) (p : Pass) (rp : UnitRecord × ℕ) :
    PearlPlus.Call :=
  ⟨placeOf declared (operandAt p rp.1), code p.rootsA[rp.2]!, shapeOf p.scheme rp.1 den⟩

/-- **The run's passes as the library's ticket**: the root word of the run's commitment and each pass's transcript
root and count, and one call a record, pass after pass. -/
noncomputable def ticketOf (declared : List (ℕ × ByteArray)) (ps : List Pass) : PearlPlus.Ticket :=
  ⟨runRoot (runCommitment ps) (ps.map fun p => (p.transcriptRoot, p.count)),
    ps.flatMap fun p => p.records.zipIdx.map (callOf declared (ticketDen ps) p)⟩

/-- **A tile's opening as the library's**: each row its bytes and its path; the leaf's opened bytes are the blind. -/
def openingOf (o : TileOpening) : PearlPlus.TileOpening :=
  ⟨o.a.map fun l => (natsOf l.value, l.path.map code), o.b.map fun l => (natsOf l.value, l.path.map code),
    natsOf o.leaf.value, o.leaf.path.map code⟩

variable (width t : ℕ)

theorem deployed_opens : (deployed width t).opens = opensWord := rfl

section Fields

variable (s : PouwVerifier.PearlPlus.Scheme) (r : UnitRecord) (den : ℕ) (g : PearlPlus.Tile)
  (w : Ops × Checked)

theorem deployed_layout : (deployed width t).layout (shapeOf s r den) =
    (s.tiles r.matmul.m r.matmul.n).map fun rc => ⟨rc.1, rc.2⟩ := by
  simp only [deployed, recordOf_shapeOf]

theorem deployed_product (salt : ByteArray) (e : ℕ × ByteArray) (a b : List (List ℕ)) :
    (deployed width t).product (code salt) ⟨rootWord e, shapeOf s r den, g, a, b⟩ = (do
      let wn ← fixedNoise salt e.2 r.matmul.k
      Prove.product salt e.2 wn r.matmul.index r.matmul.k
        g.rows (a.map fun v => openedValue (bytesOf v))
        g.cols (b.map fun v => openedValue (bytesOf v))).toOption := by
  simp only [deployed, recordOf_shapeOf, operandOfWord_rootWord, uncode_code]

theorem deployed_rule : (deployed width t).rule (shapeOf s r den) g w = (Rule.rowsFailure r g.rows g.cols w.1).isNone := by
  simp only [deployed, recordOf_shapeOf]

theorem within_deployed : (deployed width t).within (shapeOf s r den) g w =
    (match Rule.inertBoundCheck s r g.rows g.cols w.1 with | .ok none => true | _ => false) := by
  simp only [deployed, recordOf_shapeOf]

end Fields

/-- The library lays the ticket out as the passes' tiles, pass after pass. -/
theorem tiles_ticketOf (declared : List (ℕ × ByteArray)) (ps : List Pass) :
    PearlPlus.tiles (deployed width t) (ticketOf declared ps) = ps.flatMap fun p => (cellsOf p).map fun x =>
        (callOf declared (ticketDen ps) p x.1, ⟨x.2.1, x.2.2⟩) := by
  simp only [PearlPlus.tiles, ticketOf, List.flatMap_assoc, List.flatMap_map]
  refine List.flatMap_congr fun p _ => ?_
  simp only [cellsOf, List.map_flatMap, List.map_map]
  refine List.flatMap_congr fun rp _ => ?_
  rw [callOf, deployed_layout, List.map_map]
  rfl

/-- The ticket's tile at a place is the tile of the pass and id `slot` names there. -/
theorem tiles_slot (declared : List (ℕ × ByteArray)) {ps : List Pass} {u j tid : ℕ} {p : Pass}
    {x : (UnitRecord × ℕ) × (List ℕ × List ℕ)} (hu : slot ps u = some (j, tid)) (hp : ps[j]? = some p)
    (hx : (cellsOf p)[tid]? = some x) : (PearlPlus.tiles (deployed width t) (ticketOf declared ps))[u]? =
      some (callOf declared (ticketDen ps) p x.1, ⟨x.2.1, x.2.2⟩) := by
  rw [tiles_ticketOf, List.getElem?_flatMap_locate]
  simp only [List.length_map]
  rw [show List.locate (ps.map fun p => (cellsOf p).length) u = some (j, tid) from hu]
  simp [hp, hx]

/-- The root word places the ticket's tile `u` in the transcript of the pass `slot` names, at its id, where every
pass counts its tiles. -/
theorem entryAt_slot (declared : List (ℕ × ByteArray)) {ps : List Pass} {u j tid : ℕ} {p : Pass}
    (hu : slot ps u = some (j, tid)) (hp : ps[j]? = some p) (counted : ∀ q ∈ ps, (cellsOf q).length = q.count) :
    entryAt (ticketOf declared ps).root u = some ((p.transcriptRoot, p.count), tid) := by
  have hc : (ps.map fun q => (q.transcriptRoot, q.count)).map (·.2) = ps.map fun q => (cellsOf q).length := by
    rw [List.map_map]
    exact List.map_congr_left fun q mq => (counted q mq).symm
  simp only [entryAt, ticketOf, entriesOf_runRoot, hc]
  rw [show List.locate (ps.map fun p => (cellsOf p).length) u = some (j, tid) from hu]
  simp [hp]

/-! ## One tile -/

/-- A row of the library's opening at a position, read back as the deployed leaf. -/
def leafOf (i : ℕ) (vp : List ℕ × List ℕ) : LeafOpening := ⟨i, bytesOf vp.1, vp.2.map uncode⟩

/-- **The library's opening of a tile of rows `rows`, columns `cols` and id `tid`, read back as the deployed one.** It
opens no y rows. -/
def tileOpeningOf (rows cols : List ℕ) (tid : ℕ) (O : PearlPlus.TileOpening) : TileOpening :=
  ⟨List.zipWith leafOf rows O.a, List.zipWith leafOf cols O.b, leafOf tid (O.blind, O.path), .ok []⟩

/-- What the library's words of an opening keep of it: all but its y rows. -/
theorem tileOpeningOf_openingOf (o : TileOpening) :
    tileOpeningOf (o.a.map (·.position)) (o.b.map (·.position)) o.leaf.position (openingOf o) = { o with y := .ok [] } := by
  have back : ∀ l : LeafOpening, leafOf l.position (natsOf l.value, l.path.map code) = l := fun l => by
    simp [leafOf, bytesOf_natsOf, Function.comp_def]
  have rows : ∀ os : List LeafOpening,
      List.zipWith leafOf (os.map (·.position)) (os.map fun l => (natsOf l.value, l.path.map code)) = os := fun os => by
    simp [List.zipWith_map, List.zipWith_self, back]
  simp only [tileOpeningOf, openingOf, rows, back]

/-- The library opens a tree's rows as the deployed check opens them read back. -/
theorem opensAll_iff (S : PearlPlus.Scheme) (dom : List ℕ) (root : ℕ) (Q : LeafOpening → Bool)
    (hQ : ∀ i vp, S.opens dom root i vp.1 vp.2 = Q (leafOf i vp)) : ∀ (is : List ℕ) (os : List (List ℕ × List ℕ)),
    PearlPlus.opensAll S dom root is os = true ↔
      (List.zipWith leafOf is os).map (·.position) = is ∧ os.length ≤ is.length ∧ (List.zipWith leafOf is os).all Q = true
  | [], [] => by simp [PearlPlus.opensAll]
  | [], _ :: _ => by simp [PearlPlus.opensAll]
  | _ :: _, [] => by simp [PearlPlus.opensAll]
  | i :: is, vp :: os => by
    simp only [PearlPlus.opensAll, Bool.and_eq_true, opensAll_iff S dom root Q hQ is os, hQ i vp,
      List.zipWith_cons_cons, List.map_cons, List.all_cons, List.length_cons, Nat.add_le_add_iff_right, leafOf,
      List.cons.injEq, true_and]
    tauto

theorem opened_values : ∀ (is : List ℕ) (os : List (List ℕ × List ℕ)), os.length ≤ is.length →
    (List.zipWith leafOf is os).map (openedValue ·.value) = (os.map (·.1)).map fun v => openedValue (bytesOf v)
  | _, [], _ => by simp
  | [], _ :: _, h => by simp at h
  | _ :: is, _ :: os, h => by simp [leafOf, opened_values is os (by simpa using h)]

/-- **One tile.** At the ticket's tile `u` that `slot` places at tile `tid` of pass `j`, the library's equation on an
opening `O` is the deployed check's on `O` read back (`tileOpeningOf`), y apart. It takes that the declaration registers
the tile's fixed operand under the pass's root for it, that its fold is the pass's, and that every pass counts its
tiles. ONE tile; any opening. -/
theorem holds_iff {declared : List (ℕ × ByteArray)} {ps : List Pass} {j u tid pos : ℕ} {p : Pass} {rows cols : List ℕ}
    (hp : ps[j]? = some p) (hu : slot ps u = some (j, tid)) (htile : p.tile? tid = some (pos, rows, cols))
    (registered : operandAt p p.records[pos]! ∈ declared)
    (folded : PouwCommit.weightsRoot declared = .ok p.weightsRoot)
    (counted : ∀ q ∈ ps, (cellsOf q).length = q.count) (O : PearlPlus.TileOpening) (b : Bool) :
    PearlPlus.Tile.Holds (deployed width t) (rootsOf declared) (code p.salt) (ticketOf declared ps) u O b ↔
    let r := p.records[pos]!
    let o := tileOpeningOf rows cols tid O
    ∃ ops ch, (o.a.map (·.position) = rows ∧ O.a.length ≤ rows.length ∧
        o.a.all (opens (rowsDomain (activationBinding p.salt r.matmul.index) r.matmul.index r.matmul.m HM96 false)
          p.rootsA[pos]! ROW_SCHEMA) = true) ∧
      (o.b.map (·.position) = cols ∧ O.b.length ≤ cols.length ∧
        o.b.all (opens (rowsDomain (weightBinding r.matmul.weight) (-2) r.matmul.n HM96 false)
          (operandAt p r).2 ROW_SCHEMA) = true) ∧
      formed p (noiseOf p tid) rows cols r.matmul o = .ok (ops, ch) ∧
      (opens (transcriptDomain p.salt p.weightsRoot p.count HM96) p.transcriptRoot TILE_SCHEMA o.leaf = true ∧
        leaf ch = openedValue o.leaf.value) ∧
      Rule.rowsFailure r rows cols ops = none ∧
      (match Rule.inertBoundCheck p.scheme r rows cols ops with | .ok none => true | _ => false) = b := by
  have tile := tiles_slot width t declared hu hp (enumerated p tid pos rows cols htile)
  have root : (rootsOf declared)[(callOf declared (ticketDen ps) p (p.records[pos]!, pos)).operand]? =
      some (rootWord (operandAt p p.records[pos]!)) := by
    simp only [rootsOf, List.getElem?_map, callOf, placeOf_spec registered, Option.map_some]
  have hA := opensAll_iff (deployed width t)
    (PearlPlus.domainA (code p.salt) (callOf declared (ticketDen ps) p (p.records[pos]!, pos))) (code p.rootsA[pos]!)
    (opens (rowsDomain (activationBinding p.salt p.records[pos]!.matmul.index) p.records[pos]!.matmul.index
      p.records[pos]!.matmul.m HM96 false) p.rootsA[pos]! ROW_SCHEMA) (fun i vp => by
      simp only [deployed_opens, PearlPlus.domainA, opensWord, callOf, recordOf_shapeOf, uncode_code, leafOf]) rows O.a
  have hB := opensAll_iff (deployed width t)
    (PearlPlus.domainB (callOf declared (ticketDen ps) p (p.records[pos]!, pos))) (rootWord (operandAt p p.records[pos]!))
    (opens (rowsDomain (weightBinding p.records[pos]!.matmul.weight) (-2) p.records[pos]!.matmul.n HM96 false)
      (operandAt p p.records[pos]!).2 ROW_SCHEMA) (fun i vp => by
      simp only [deployed_opens, PearlPlus.domainB, opensWord, callOf, recordOf_shapeOf, operandOfWord_rootWord,
        leafOf]) cols O.b
  have hT : ∀ ch : Checked, opensWord (PearlPlus.domainT (code p.salt)
      (PearlPlus.tiles (deployed width t) (ticketOf declared ps)).length (rootsOf declared))
      (ticketOf declared ps).root u (code (leaf ch) :: O.blind) O.path = true ↔
      opens (transcriptDomain p.salt p.weightsRoot p.count HM96) p.transcriptRoot TILE_SCHEMA
        (leafOf tid (O.blind, O.path)) = true ∧ leaf ch = openedValue (bytesOf O.blind) := fun ch => by
    simp only [PearlPlus.domainT, opensWord, entryAt_slot declared hu hp counted, rootsOf, operandsOf_map, folded,
      Except.toOption, Option.getD_some, uncode_code, leafOf, Bool.and_eq_true, decide_eq_true_eq]
  have hP : ∀ ops ch, O.a.length ≤ rows.length → O.b.length ≤ cols.length →
      ((deployed width t).product (code p.salt)
        ⟨rootWord (operandAt p p.records[pos]!), shapeOf p.scheme p.records[pos]! (ticketDen ps),
         ⟨rows, cols⟩, O.a.map Prod.fst, O.b.map Prod.fst⟩ = some (ops, ch) ↔
      formed p (noiseOf p tid) rows cols p.records[pos]!.matmul (tileOpeningOf rows cols tid O) = .ok (ops, ch)) :=
    fun ops ch la lb => by
      rw [deployed_product]
      refine toOption_eq_some.trans ?_
      simp only [formed, Prove.product, noiseOf, htile, tileOpeningOf, opened_values _ _ la, opened_values _ _ lb, operandAt]
  constructor
  · rintro ⟨c, g, rootB, ⟨ops, ch⟩, ht, hroot, a, b, product, leaf, rule, within⟩
    cases tile.symm.trans ht
    cases root.symm.trans hroot
    exact ⟨ops, ch, hA.1 a, hB.1 b, (hP ops ch (hA.1 a).2.1 (hB.1 b).2.1).1 product, (hT ch).1 leaf,
      Option.isNone_iff_eq_none.1 ((deployed_rule ..).symm.trans rule), (within_deployed ..).symm.trans within⟩
  · rintro ⟨ops, ch, a, b, product, leaf, rule, within⟩
    exact ⟨_, _, _, (ops, ch), tile, root, hA.2 a, hB.2 b, (hP ops ch a.2.1 b.2.1).2 product, (hT ch).2 leaf,
      (deployed_rule ..).trans (Option.isNone_iff_eq_none.2 rule), (within_deployed ..).trans within⟩

/-- **A deployed tile is a library tile**, on the opening read as words: the deployed tile check's meaning, at tile `tid`
of pass `j`, gives the library's equation at the ticket's tile `u` (`holds_iff`). ONE tile of one execution. -/
theorem refines_tile {declared : List (ℕ × ByteArray)} {ps : List Pass} {j u tid : ℕ} {p : Pass} {o : TileOpening}
    {bound : Option String} (hp : ps[j]? = some p) (hu : slot ps u = some (j, tid)) (h : TileEquation p tid o bound)
    (registered : ∀ pos rows cols, p.tile? tid = some (pos, rows, cols) → operandAt p p.records[pos]! ∈ declared)
    (folded : PouwCommit.weightsRoot declared = .ok p.weightsRoot)
    (counted : ∀ q ∈ ps, (cellsOf q).length = q.count) :
    PearlPlus.Tile.Holds (deployed width t) (rootsOf declared) (code p.salt)
      (ticketOf declared ps) u (openingOf o) bound.isNone := by
  obtain ⟨pos, rows, cols, ops, ch, htile, rfl, rfl, rfl, hoa, hob, hot, hf, hleaf, hrule, hbound, -⟩ := h
  refine (holds_iff width t hp hu htile (registered _ _ _ htile) folded counted _ _).2 ?_
  rw [tileOpeningOf_openingOf]
  exact ⟨ops, ch, ⟨rfl, by simp [openingOf], hoa⟩, ⟨rfl, by simp [openingOf], hob⟩, hf, ⟨hot, hleaf⟩, hrule, by
    rw [hbound]; cases bound <;> rfl⟩

/-- **The converse at one tile.** Where the library's `Tile.Holds` at `deployed` holds at the ticket's tile `u`, within
its bound, on an opening `O`, and `slot` places `u` at tile `tid` of pass `j`, whose call commits no y: the deployed
`TileEquation` holds at that tile on `O` read back (`tileOpeningOf`), within its bound. It takes what `refines_tile`
takes: the declaration registers the operand, its fold is the pass's, every pass counts its tiles. ONE tile; any
prover. Past that scope it fails (`converse_fails_y`); and `within` is `false` both where the deployed bound check finds
the tile over its bound and where it errs. -/
theorem converse_tile {declared : List (ℕ × ByteArray)} {ps : List Pass} {j u tid : ℕ} {p : Pass}
    {O : PearlPlus.TileOpening} (hp : ps[j]? = some p) (hu : slot ps u = some (j, tid))
    (registered : ∀ pos rows cols, p.tile? tid = some (pos, rows, cols) → operandAt p p.records[pos]! ∈ declared)
    (folded : PouwCommit.weightsRoot declared = .ok p.weightsRoot) (counted : ∀ q ∈ ps, (cellsOf q).length = q.count)
    (noY : ∀ pos rows cols, p.tile? tid = some (pos, rows, cols) → p.yRoots[pos]! = none)
    (eq : PearlPlus.Tile.Holds (deployed width t) (rootsOf declared) (code p.salt) (ticketOf declared ps) u O true) :
    ∃ pos rows cols, p.tile? tid = some (pos, rows, cols) ∧ TileEquation p tid (tileOpeningOf rows cols tid O) none := by
  obtain ⟨n, hn, lt⟩ := (List.locate_eq_some_iff.mp hu).1
  rw [List.getElem?_map, hp] at hn
  cases hn
  obtain ⟨⟨⟨_, pos⟩, rows, cols⟩, hx⟩ : ∃ x, (cellsOf p)[tid]? = some x := ⟨_, List.getElem?_eq_getElem lt⟩
  have htile : p.tile? tid = some (pos, rows, cols) := by rw [tile?_cells, hx]; rfl
  obtain ⟨ops, ch, ⟨a1, -, a2⟩, ⟨b1, -, b2⟩, hf, ⟨hT, hleaf⟩, hrule, hwithin⟩ :=
    (holds_iff width t hp hu htile (registered _ _ _ htile) folded counted O true).1 eq
  refine ⟨_, _, _, htile, _, _, _, ops, ch, htile, a1, b1, rfl, a2, b2, hT, hf, hleaf, hrule, ?_, fun yRoot hy => ?_⟩
  · split at hwithin
    · assumption
    · cases hwithin
  · rw [noY _ _ _ htile] at hy
    cases hy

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

/-! ## The sample -/

theorem weights_ticketOf (declared : List (ℕ × ByteArray)) (ps : List Pass) :
    PearlPlus.weights (deployed width t) (ticketOf declared ps) = (tickets ps).map (·.2) := by
  rw [tickets_weights, PearlPlus.weights, tiles_ticketOf, List.map_flatMap]
  simp only [List.map_map, Function.comp_def, callOf, deployed, recordOf_shapeOf]

theorem total_ticketOf (declared : List (ℕ × ByteArray)) (ps : List Pass) :
    PearlPlus.total (deployed width t) (ticketOf declared ps) = ticketTotal (tickets ps) := by
  rw [PearlPlus.total, weights_ticketOf]
  rfl

theorem owner_pickIdx : ∀ (ws : List ℕ) (n : ℕ), PearlPlus.owner ws n = pickIdx ws n
  | [], _ => rfl
  | w :: ws, n => by
    simp only [PearlPlus.owner, pickIdx, owner_pickIdx ws]

/-- The library's sample at `deployed`, on the run's ticket and the source `src`: sample `j` is the integer of stream
`("u", j)` of the run's key. -/
theorem drawSample_ticketOf (declared : List (ℕ × ByteArray)) (ps : List Pass) (src key : ByteArray)
    (hkey : PouwVerifier.PearlPlus.drawKey src (runCommitment ps) = .ok key) :
    (deployed width t).sample (code src) (ticketOf declared ps).words
        (PearlPlus.total (deployed width t) (ticketOf declared ps)) =
      (List.range t).map fun j => (FlockSoundness.Randomness.uniformOn (ticketTotal (tickets ps))
        (FlockSoundness.Randomness.stream key [.str "u", .int j] (sampleBytes (tickets ps)))).getD 0 := by
  show drawSample t _ _ _ = _
  rw [drawSample, PearlPlus.readTicket_words, total_ticketOf]
  simp only [ticketOf, commitmentOf_runRoot, uncode_code, hkey]
  rfl

variable {B : Boundary} {P : Params} {select : Rounds.Message → Option Declaration}

/-- The opening a run sends for the ticket's tile `u`: its pass's opening of the tile `slot` names. -/
noncomputable def openingAt (r : AcceptedRun B P select) (u : ℕ) : TileOpening :=
  match slot r.passes u with
  | some x => (r.opener x.1 x.2).toOption.getD default
  | none => default

/-- The openings a run sends for the tiles the library draws, as the library's words. -/
noncomputable def openingsOf (r : AcceptedRun B P select) (declared : List (ℕ × ByteArray)) (source : ℕ) : List ℕ :=
  PearlPlus.unframes
    (((PearlPlus.picks (deployed width t) (ticketOf declared r.passes) source).map fun u =>
      openingOf (openingAt r u)).map PearlPlus.TileOpening.words)

/-- **The library draws the tiles the deployed check drew.** In an accepted run whose tickets hold weight, every tile
the library's sample at `deployed` draws, on the ticket read from the run's passes and the run's own source, is at a
place `slot` names a tile of, and that tile is one the deployed plan opens. ONE execution. -/
theorem drawn_of_run (r : AcceptedRun B P select) (declared : List (ℕ × ByteArray))
    (hW : ticketTotal (tickets r.passes) ≠ 0) :
    ∀ u ∈ PearlPlus.picks (deployed width P.draws) (ticketOf declared r.passes)
      (code r.decoded.source), ∃ x, slot r.passes u = some x ∧ x ∈ r.decoded.plan.todo := by
  obtain ⟨key, c, n, hkey, hnum, _, hpl, -, -, -, hpicks⟩ := drawn_of_accept r.decoded.planned r.decoded.accept rfl hW
  cases r.decoded.planned.symm.trans hpl
  intro u mem
  rw [PearlPlus.picks, drawSample_ticketOf width P.draws declared r.passes _ key (hkey _ rfl)] at mem
  obtain ⟨_, hn, rfl⟩ := List.mem_map.1 mem
  obtain ⟨j, hj, rfl⟩ := List.mem_map.1 hn
  have hj := List.mem_range.1 hj
  have at_ : pickIdx ((tickets r.passes).map (·.2)) (finSigmaFinEquiv (c ⟨j, hj⟩)).val = (c ⟨j, hj⟩).1 :=
    (ticketAt_fst (tickets r.passes) _ (finSigmaFinEquiv (c ⟨j, hj⟩)).isLt).symm.trans
      (congrArg (fun k => (Sigma.fst k).val) (finSigmaFinEquiv.symm_apply_apply (c ⟨j, hj⟩)))
  rw [show FlockSoundness.Randomness.uniformOn (ticketTotal (tickets r.passes))
    (FlockSoundness.Randomness.stream key [.str "u", .int j] (sampleBytes (tickets r.passes))) = some _ from hnum ⟨j, hj⟩,
    Option.getD_some, weights_ticketOf, owner_pickIdx, at_]
  have hid := tickets_ids r.passes _ (c ⟨j, hj⟩).1.isLt
  refine ⟨_, hid.symm, picks_todo r.decoded.planned ?_ ?_⟩
  · obtain ⟨_, h, -⟩ := (List.locate_eq_some_iff.mp hid.symm).1
    exact (by simpa using (List.getElem?_eq_some_iff.1 h).1 : _ < r.passes.length)
  · rw [hpicks]
    exact List.mem_ofFn.2 ⟨_, rfl⟩

/-- Every tile an accepted run opens is a library tile at its place among the ticket's, on the opening the run sent. -/
theorem holds_of_opened (r : AcceptedRun B P select) {declared : List (ℕ × ByteArray)} {coin j tid u : ℕ}
    (salted : ∀ p ∈ r.passes, (deployed width t).salt coin (rootsOf declared) = code p.salt)
    (registered : ∀ p ∈ r.passes, ∀ tid pos rows cols, p.tile? tid = some (pos, rows, cols) →
      operandAt p p.records[pos]! ∈ declared)
    (folded : ∀ p ∈ r.passes, PouwCommit.weightsRoot declared = .ok p.weightsRoot)
    (counted : ∀ p ∈ r.passes, (cellsOf p).length = p.count)
    (hm : (j, tid) ∈ r.decoded.plan.todo) (hu : slot r.passes u = some (j, tid)) :
    ∃ b, PearlPlus.Tile.Holds (deployed width t) (rootsOf declared)
      ((deployed width t).salt coin (rootsOf declared)) (ticketOf declared r.passes) u (openingOf (openingAt r u)) b := by
  obtain ⟨q, o, bound, hq, ho, tile⟩ := r.opened j tid hm
  have mq : q ∈ r.passes := List.mem_of_getElem? hq
  refine ⟨bound.isNone, ?_⟩
  simp only [openingAt, hu, ho, Except.toOption, Option.getD_some, salted q mq]
  exact refines_tile width t hq hu tile (registered q mq tid) (folded q mq) counted

/-- **The deployed check refines the library's**, for a run of any number of retained passes. If the deployed `check`
accepted the run's bytes, the library's check accepts the words read from them: the declaration's operands, the ticket
read from the passes, the openings read from the run's, under the scheme of the deployed primitives, at any coin whose
salt is every pass's. ONE execution. It takes, of the deployed code, what is not proved here: that the declaration
registers the operands each pass's tiles read, that its fold is each pass's, that each pass counts its tiles; and of
the sample, which `deployed` does not instantiate, that the ticket has tickets and that every tile the library draws
is one the deployed plan asked for (`drawn`). -/
theorem refines (r : AcceptedRun B P select) (declared : List (ℕ × ByteArray)) (coin source : ℕ)
    (salted : ∀ p ∈ r.passes, (deployed width t).salt coin (rootsOf declared) = code p.salt)
    (registered : ∀ p ∈ r.passes, ∀ tid pos rows cols, p.tile? tid = some (pos, rows, cols) →
      operandAt p p.records[pos]! ∈ declared)
    (folded : ∀ p ∈ r.passes, PouwCommit.weightsRoot declared = .ok p.weightsRoot)
    (counted : ∀ p ∈ r.passes, (cellsOf p).length = p.count)
    (ticketed : 0 < PearlPlus.total (deployed width t) (ticketOf declared r.passes))
    (drawn : ∀ u ∈ PearlPlus.picks (deployed width t) (ticketOf declared r.passes) source,
      ∃ x, slot r.passes u = some x ∧ x ∈ r.decoded.plan.todo) :
    (PearlPlus.checks (deployed width t) (rootsOf declared) coin
      (ticketOf declared r.passes).words source (openingsOf width t r declared source)).isSome := by
  refine PearlPlus.checks_of_holds (rootsOf declared) coin source (ticketOf declared r.passes)
    _ ticketed (by simp) fun x mem => ?_
  obtain ⟨at_, eq⟩ := PearlPlus.mem_zip_map _ _ x mem
  obtain ⟨⟨j, tid⟩, hs, hm⟩ := drawn x.1 at_
  rw [eq]
  exact holds_of_opened width t r salted registered folded counted hm hs

/-- **The exclusion tiles refine the library's equation.** In an accepted run, under what `refines` takes of the
deployed code, every exclusion tile `tid` of every pass `j` has a place `u` among the ticket's tiles (`slot`), and the
library's `Tile.Holds` holds there on the opening the run sent for it, at the declaration's roots and the salt of any
coin whose salt is every pass's. The library's `checks` opens the sampled tiles alone, so it has no room for these; nor has
`Tile.Holds` for a call's y rows, which `refines` drops. ONE execution; any prover. -/
theorem refines_excluded (r : AcceptedRun B P select) (declared : List (ℕ × ByteArray)) (coin : ℕ)
    (salted : ∀ p ∈ r.passes, (deployed width t).salt coin (rootsOf declared) = code p.salt)
    (registered : ∀ p ∈ r.passes, ∀ tid pos rows cols, p.tile? tid = some (pos, rows, cols) →
      operandAt p p.records[pos]! ∈ declared)
    (folded : ∀ p ∈ r.passes, PouwCommit.weightsRoot declared = .ok p.weightsRoot)
    (counted : ∀ p ∈ r.passes, (cellsOf p).length = p.count) :
    ∀ j p, r.passes[j]? = some p → ∀ tid ∈ p.exclusionTiles, ∃ u, slot r.passes u = some (j, tid) ∧
      ∃ b, PearlPlus.Tile.Holds (deployed width t) (rootsOf declared)
        ((deployed width t).salt coin (rootsOf declared)) (ticketOf declared r.passes) u (openingOf (openingAt r u)) b := by
  intro j p hp tid mem
  obtain ⟨-, -, -, -, -, -, -, key, drawn, -, -, htodo, -, -⟩ := planMeans r.input r.decoded.plan r.decoded.planned
  have hm : (j, tid) ∈ r.decoded.plan.todo := by
    rw [htodo, todo]
    exact List.mem_flatMap.2 ⟨(p, j), List.mem_zipIdx_iff_getElem?.2 hp,
      List.mem_append_right _ (List.mem_map.2 ⟨tid, mem, rfl⟩)⟩
  obtain ⟨q, o, bound, hq, -, pos, rows, cols, -, -, htile, -⟩ := r.opened j tid hm
  obtain ⟨u, hu⟩ := slot_of hq (tile?_lt htile)
  exact ⟨u, hu, holds_of_opened width t r salted registered folded counted hm hu⟩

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

/-- What `refines` takes of the deployed code, from an accepted run whose every pass commits the operands a version-2
record `w` registers under its salt (`AcceptedRun.salt_declared`'s first case). ONE execution. -/
theorem premises_declared (r : AcceptedRun Boundary.bytes P select) {c : ByteArray} {k : Coins}
    (hk : Coins.ofChallenge? c = some k) {w : Lean.Json}
    (ok : ∀ p ∈ r.passes, p.weightRoots.Perm (declaredRoots w) ∧ declaredSalt k w = .ok p.salt) :
    (∀ p ∈ r.passes, (deployed width t).salt (code c) (rootsOf (declaredRoots w)) = code p.salt) ∧
    (∀ p ∈ r.passes, ∀ tid pos rows cols, p.tile? tid = some (pos, rows, cols) →
      operandAt p p.records[pos]! ∈ declaredRoots w) ∧
    (∀ p ∈ r.passes, PouwCommit.weightsRoot (declaredRoots w) = .ok p.weightsRoot) ∧
    (∀ p ∈ r.passes, (cellsOf p).length = p.count) := by
  refine ⟨fun p mem => salted width t hk (ok p mem).2, fun p mem tid pos rows cols ht => ?_, fun p mem => ?_,
    fun p mem => ?_⟩
  · have stated := r.stated p mem
    obtain ⟨x, hx⟩ := Option.isSome_iff_exists.mp (stated.committed _ (List.mem_of_getElem? (tile?_record ht)))
    refine (ok p mem).1.mem_iff.mp ?_
    rw [operandAt, hx]
    exact mem_of_lookup hx
  · obtain ⟨_, -, hm⟩ := r.loaded p mem
    exact (weightsRoot_perm (ok p mem).1 (r.stated p mem).distinct).symm.trans (load_ok hm).weightsRoot
  · obtain ⟨_, -, hm⟩ := r.loaded p mem
    exact (tileCount_cells p).trans (load_ok hm).count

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
    (PearlPlus.checks (deployed width P.draws) (rootsOf (declaredRoots w)) (code c)
      (ticketOf (declaredRoots w) r.passes).words (code r.decoded.source)
      (openingsOf width P.draws r (declaredRoots w) (code r.decoded.source))).isSome ∨
      r.CoinBreak k ∨
      (saltBreak k r.passes).isSome = true ∨
      (foldBreak r.passes).isSome = true := by
  rcases r.salt_declared (k := k) (by rw [hc]; exact hk) hw version with ok | col
  · obtain ⟨salted, registered, folded, counted⟩ := premises_declared width P.draws r hk ok
    refine .inl (refines width P.draws r _ _ _ salted registered folded counted ?_ (drawn_of_run width r _ hW))
    rw [total_ticketOf]; exact Nat.pos_of_ne_zero hW
  · exact .inr col

end Verity.Constructions.PearlPlus.Refines
