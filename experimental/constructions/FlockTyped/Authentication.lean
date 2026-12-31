module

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

theorem pathsAt_iff (cap : List D) (o : Queried D)
    (hcap : lv.cap ≤ lv.d) (valid : ∀ i ∈ pos, i < 2^lv.d) :
    pathsAt node leaf saltBits width lv cap pos o = true ↔
      let answers := o.rows.zip (o.salts.zip o.paths)
      o.rows.length = pos.length ∧ o.salts.length = pos.length ∧ o.paths.length = pos.length ∧
      (∀ a ∈ answers, a.1.length = width ∧ a.2.1.length = saltBits) ∧
      (Merkle.authenticate node leaf lv.d (lv.d-lv.cap) cap pos answers).isSome := by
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
  apply (pathsAt_iff node leaf saltBits width lv pos _ _ hcap valid).mpr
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
    (valid : ∀ ⦃is o⦄, possible is o → ∀ i ∈ is, i < 2^lv.d) :
    Oracle.Consistent (fun is xs => ∃ o, possible is o ∧
      pathsAt node leaf saltBits width lv cap is o = true ∧ o.rows = xs) ↔
    ∃ t : List (List Word), t.length = 2^lv.d ∧
      ∀ ⦃is o⦄, possible is o → pathsAt node leaf saltBits width lv cap is o = true →
        Oracle.query lv.d t is = some o.rows := by
  let batches := fun is xs => ∃ o, possible is o ∧
    pathsAt node leaf saltBits width lv cap is o = true ∧ o.rows = xs
  have shape : ∀ ⦃is xs⦄, batches is xs → xs.length = is.length ∧ ∀ i ∈ is, i < 2^lv.d := by
    rintro is xs ⟨o,h,pass,rfl⟩
    simp only [pathsAt,Bool.and_eq_true,beq_iff_eq] at pass
    exact ⟨pass.1.1.1.2,valid h⟩
  rw [Oracle.consistent_iff lv.d batches shape]
  constructor
  · rintro ⟨t,n,h⟩
    exact ⟨t,n,fun _ o p a => h ⟨o,p,a,rfl⟩⟩
  · rintro ⟨t,n,h⟩
    refine ⟨t,n,?_⟩
    rintro is xs ⟨o,p,a,rfl⟩
    exact h p a

end Constructions.FlockTyped
