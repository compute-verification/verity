module

public import constructions.Common.MerkleCorrect
public import constructions.FlockTyped.OpeningProver
public import constructions.Common.Consistency

/-! The Flock wire layout adds widths and separates the three columns of
a Merkle answer. Neither change affects authentication. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Common

variable {D : Type} [DecidableEq D] (node : D → D → D)
  (leaf : List Word → List Bool → D) (saltBits width : Nat)
  (lv : Level) (pos : List Nat)

omit [DecidableEq D] in
theorem answersAt_rows [Inhabited D] (tree : Committed D) :
    (answersAt tree lv pos).rows = Oracle.read tree.rows pos := by
  simp only [answersAt,Merkle.Tree.batch,Oracle.gather_eq,List.map_map]
  rfl

/-- The path selects an actual cap entry, so accepted queries cannot
use high address bits beyond the public tree height. -/
theorem pathsAt_valid (cap : List D) (o : Queried D) (hcap : lv.cap ≤ lv.d)
    (pass : pathsAt node leaf saltBits width lv cap pos o = true) :
    ∀ i ∈ pos, i < 2^lv.d := by
  simp only [pathsAt,Bool.and_eq_true,beq_iff_eq,List.all_eq_true] at pass
  obtain ⟨⟨⟨⟨n,hr⟩,hs⟩,hp⟩,all⟩ := pass
  intro i hi
  obtain ⟨j,hj,rfl⟩ := List.getElem_of_mem hi
  have hit := all _ (List.getElem_mem (n := j) (by simp; omega))
  simp only [List.getElem_zip,opens_eq,Bool.and_eq_true] at hit
  have bound := Merkle.opensAt_lt node hit.2
  rwa [n,← Nat.pow_add,Nat.add_sub_of_le hcap] at bound

theorem pathsAt_iff (cap : List D) (o : Queried D)
    (hcap : lv.cap ≤ lv.d) :
    pathsAt node leaf saltBits width lv cap pos o = true ↔
      let answers := o.rows.zip (o.salts.zip o.paths)
      o.rows.length = pos.length ∧ o.salts.length = pos.length ∧ o.paths.length = pos.length ∧
      (∀ a ∈ answers, a.1.length = width ∧ a.2.1.length = saltBits) ∧
      (Merkle.authenticate node leaf lv.d (lv.d-lv.cap) cap pos answers).isSome := by
  have valid := pathsAt_valid node leaf saltBits width lv pos cap o hcap
  simp only [pathsAt,Bool.and_eq_true,beq_iff_eq,List.all_eq_true,opens_eq] at valid
  let xs := o.rows.zip (o.salts.zip o.paths)
  have lengths : o.rows.length = pos.length → o.salts.length = pos.length →
      o.paths.length = pos.length → xs.length = pos.length := by
    intros
    simp_all [xs]
  have mem (a) (ha : a ∈ xs) (len : xs.length = pos.length) : ∃ i, (i,a) ∈ pos.zip xs := by
    obtain ⟨i,hi,rfl⟩ := List.getElem_of_mem ha
    exact ⟨pos[i]'(by omega),by
      have h := List.getElem_mem (l := pos.zip xs) (n := i) (by simp; omega)
      simpa only [List.getElem_zip] using h⟩
  have both (i a) (h : (i,a) ∈ pos.zip xs) := List.of_mem_zip h
  simp only [pathsAt, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, opens_eq,
    Merkle.authenticate, Nat.sub_sub_self hcap, Option.isSome_ite]
  grind [Nat.sub_le]

/-- Authentication of a Flock batch reduces to the generic compiler law.
The only extra premises concern the protocol's dimensions. -/
theorem pathsAt_publish [Inhabited D] (rows : List (List Word)) (salts : List (List Bool))
    (hcap : lv.cap ≤ lv.d) (valid : ∀ i ∈ pos, i < 2^lv.d)
    (size : rows.length = 2^lv.d) (count : salts.length = rows.length)
    (hw : ∀ r ∈ rows, r.length = width) (hs : ∀ s ∈ salts, s.length = saltBits) :
    let tree := Merkle.publish node leaf (lv.d-lv.cap) rows salts
    pathsAt node leaf saltBits width lv tree.cap pos (answersAt tree lv pos) = true := by
  have h := Merkle.authenticate_compile node leaf (Nat.sub_le lv.d lv.cap) rows salts size pos valid
  let tree := Merkle.publish node leaf (lv.d-lv.cap) rows salts
  let xs := tree.batch (lv.d-lv.cap) pos
  have len : xs.length = pos.length := by simp [xs,Merkle.Tree.batch,Oracle.gather_eq]
  have pair : (xs.map Prod.fst).zip ((xs.map (·.2.1)).zip (xs.map (·.2.2))) = xs := by
    rw [List.zip_map',List.zip_map']
    exact List.map_id _
  apply (pathsAt_iff node leaf saltBits width lv pos _ _ hcap).mpr
  change Merkle.authenticate node leaf lv.d (lv.d-lv.cap) tree.cap pos xs = _ at h
  simp only [answersAt, List.length_map]
  rw [len, pair, h]
  refine ⟨rfl,rfl,rfl,?_,rfl⟩
  simp only [xs,Merkle.Tree.batch,Oracle.gather_eq,List.forall_mem_map]
  intro i hi
  have hi' := valid i hi
  simp only [tree,Merkle.Tree.answer,Merkle.publish,List.getD_eq_getElem?_getD,
    List.getElem?_eq_getElem (show i < rows.length by omega),
    List.getElem?_eq_getElem (show i < salts.length by omega),Option.getD_some]
  exact ⟨hw _ (List.getElem_mem _), hs _ (List.getElem_mem _)⟩

theorem pathsAt_width (cap : List D) (o : Queried D)
    (pass : pathsAt node leaf saltBits width lv cap pos o = true) :
    o.rows.all (·.length == width) = true := by
  simp only [pathsAt,Bool.and_eq_true,beq_iff_eq,List.all_eq_true] at pass
  obtain ⟨⟨⟨⟨_,hr⟩,hs⟩,hp⟩,all⟩ := pass
  rw [List.all_eq_true]
  intro row mem
  obtain ⟨i,hi,rfl⟩ := List.getElem_of_mem mem
  have h := List.getElem_mem (l := pos.zip (o.rows.zip (o.salts.zip o.paths))) (n := i) (by simp; omega)
  have ok := all _ h
  simp only [List.getElem_zip,opens,Bool.and_eq_true] at ok
  exact ok.1.1.1

/-- A fixed cap and history admit one ideal table exactly when the
successful responses still possible from that history agree on each
address. The verifier may request the same address multiple times. -/
theorem paths_table_iff (cap : List D) (possible : List Nat → Queried D → Prop)
    (hcap : lv.cap ≤ lv.d) :
    Verity.Commitment.Binding (Oracle.Reads fun is xs => ∃ o, possible is o ∧
      pathsAt node leaf saltBits width lv cap is o = true ∧ o.rows = xs) ↔
    ∃ t : List (List Word), t.length = 2^lv.d ∧
      ∀ ⦃is o⦄, possible is o → pathsAt node leaf saltBits width lv cap is o = true →
        Oracle.query lv.d t is = some o.rows := by
  let batches := fun is xs => ∃ o, possible is o ∧
    pathsAt node leaf saltBits width lv cap is o = true ∧ o.rows = xs
  have shape : ∀ ⦃is xs⦄, batches is xs → xs.length = is.length ∧ ∀ i ∈ is, i < 2^lv.d := by
    rintro is xs ⟨o,_,pass,rfl⟩
    have valid := pathsAt_valid node leaf saltBits width lv is cap o hcap pass
    simp only [pathsAt,Bool.and_eq_true,beq_iff_eq] at pass
    exact ⟨pass.1.1.1.2,valid⟩
  rw [Oracle.binding_iff lv.d batches shape]
  constructor
  · rintro ⟨t,n,h⟩
    exact ⟨t,n,fun _ o p a => h ⟨o,p,a,rfl⟩⟩
  · rintro ⟨t,n,h⟩
    refine ⟨t,n,?_⟩
    rintro is xs ⟨o,p,a,rfl⟩
    exact h p a

open Verity.Circuit

/-- The circuit checks exactly the paths accepted by the list verifier.
The caller chooses a faithful digest representation and proves the local
gate programs compute the hashes and equality. Packing a row only needs
to be correct at its declared widths. The batch may be empty or malformed. -/
theorem pathsAt_program {Op : Nat → Type} [GateCodec Op] {H R : Shape} {V : Type}
    (eval : ∀ {n}, Op n → (Fin n → V) → V) (test : V → Bool)
    (flag : Bool → V) (ok : ∀ b, test (flag b) = b)
    (first : Program Op R H) (hash : Program Op (H.sum H) H)
    (equal : Program Op (H.sum H) (Shape.axis 1))
    (exactEq : ∀ x y, test (equal.run eval test (Sum.elim x y) 0) = true ↔ x = y)
    (encode : D → H.Pos → V) (faithful : ∀ x y, encode x = encode y → x = y)
    (parent : ∀ x y, Merkle.combine hash eval test (encode x) (encode y) = encode (node x y))
    (pack : List Word → List Bool → R.Pos → V)
    (digest : ∀ (r : List Word) (s : List Bool), r.length = width → s.length = saltBits →
      first.run eval test (pack r s) = encode (leaf r s))
    (cap : List D) (o : Queried D) :
    pathsAt node leaf saltBits width lv cap pos o =
      (cap.length == 2 ^ lv.cap && o.rows.length == pos.length && o.salts.length == pos.length &&
        o.paths.length == pos.length &&
        (pos.zip (o.rows.zip (o.salts.zip o.paths))).all fun (i,r,s,p) =>
          r.length == width && s.length == saltBits &&
            Merkle.checkList eval test flag first hash encode equal lv.cap (lv.d-lv.cap) i cap (pack r s) p) := by
  apply Bool.eq_iff_iff.mpr
  simp only [pathsAt, opens_eq, Bool.and_eq_true, beq_iff_eq, List.all_eq_true]
  apply and_congr_right
  intro h
  apply forall_congr'
  rintro ⟨i,r,s,p⟩
  apply forall_congr'
  intro _
  apply and_congr_right
  intro widths
  rw [Merkle.checkList_iff eval test flag ok first hash encode equal exactEq faithful node parent
    _ _ _ _ _ _ _ (digest r s widths.1 widths.2)]
  exact (and_iff_right h.1.1.1).symm

section program
variable {Op : Nat → Type} [GateCodec Op] {H : Shape} {R : Nat → Shape} {V : Type}
    (eval : ∀ {n}, Op n → (Fin n → V) → V) (test : V → Bool)
    (flag : Bool → V) (first : ∀ w, Program Op (R w) H) (hash : Program Op (H.sum H) H)
    (equal : Program Op (H.sum H) (Shape.axis 1)) (encode : D → H.Pos → V)
    (pack : ∀ w, List Word → List Bool → (R w).Pos → V)

/-- The public width selects the leaf program. Reject malformed inputs
before packing so truncating a row or a salt cannot repair it. -/
def CheckPath.program : CheckPath D :=
  fun cap c d w i row salt path =>
    row.length == w && salt.length == saltBits &&
      Merkle.checkList eval test flag (first w) hash encode equal c (d-c) i cap (pack w row salt) path

theorem CheckPath.program_agrees (ok : ∀ b, test (flag b) = b)
    (exactEq : ∀ x y, test (equal.run eval test (Sum.elim x y) 0) = true ↔ x = y)
    (faithful : ∀ x y, encode x = encode y → x = y)
    (parent : ∀ x y, Merkle.combine hash eval test (encode x) (encode y) = encode (node x y))
    (digest : ∀ w (r : List Word) (s : List Bool), r.length = w → s.length = saltBits →
      (first w).run eval test (pack w r s) = encode (leaf r s)) :
    CheckPath.Agrees node leaf saltBits (CheckPath.program saltBits eval test flag first hash equal encode pack) := by
  intro cap c size
  funext d w i row salt path
  apply Bool.eq_iff_iff.mpr
  simp only [CheckPath.program, opens_eq, Bool.and_eq_true, beq_iff_eq]
  apply and_congr_right
  intro widths
  rw [Merkle.checkList_iff eval test flag ok (first w) hash encode equal exactEq faithful node parent
    _ _ _ _ _ _ _ (digest w row salt widths.1 widths.2)]
  exact and_iff_right size

end program

end Constructions.FlockTyped
