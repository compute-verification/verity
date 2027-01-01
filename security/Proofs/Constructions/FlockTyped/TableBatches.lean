module

public import Proofs.Constructions.FlockTyped.OpeningShape
public import Proofs.Constructions.FlockTyped.CompiledLayout
public import constructions.FlockTyped.Authentication

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.IOP
open Common

def Sized (lv : Level) (t : Codeword) : Prop :=
  t.length = 2^lv.d ∧ ∀ row ∈ t, row.length = 2^lv.lanes

variable {D : Type} [DecidableEq D] [Inhabited D] (node : D → D → D) (leaf : Row → List Bool → D)
    (salt : Nat)

private theorem batch (lv : Level) (is : List Nat) (valid : ∀ i ∈ is, i < 2^lv.d)
    (t : Codeword) (size : Sized lv t) (salts : List (List Bool)) (n : salts.length = 2^lv.d)
    (long : ∀ s ∈ salts, s.length = salt) :
    let tree := prepareTree node leaf lv t salts
    let o := answersAt tree lv is
    (Oracle.query lv.d t is = some o.rows ∧ o.rows.all (·.length == 2^lv.lanes) = true) ∧
    pathsAt node leaf salt (2^lv.lanes) lv tree.cap is o = true := by
  intro tree o
  refine ⟨?_,pathsAt_publish node leaf salt _ lv is t salts lv.cap_le valid size.1
    (n.trans size.1.symm) size.2 long⟩
  unfold o
  rw [answersAt_rows]
  change Oracle.query lv.d t is = some (Oracle.read t is) ∧ _
  rw [Oracle.query,ite_eq_left ⟨size.1,valid⟩]
  refine ⟨rfl,?_⟩
  change (Oracle.read t is).all _ = true
  simp only [Oracle.read,List.all_eq_true,List.forall_mem_map,beq_iff_eq]
  intro i hi
  have h : i < t.length := by rw [size.1]; exact valid i hi
  rw [List.getD_eq_getElem?_getD,List.getElem?_eq_getElem h,Option.getD_some]
  exact size.2 _ (List.getElem_mem _)

/-- Across the whole schedule the verifier gets exactly the addressed
rows and every authentication succeeds, even with repeated addresses. -/
theorem batches_correct (ts : List Codeword) (gs : List (Committed D)) (qs : List (Level × List Nat))
    (nt : ts.length = qs.length) (ng : gs.length = qs.length)
    (ok : ∀ i (h : i < qs.length),
      let lv := qs[i].1
      let t := ts[i]'(by omega)
      Sized lv t ∧ (∀ j ∈ qs[i].2, j < 2^lv.d) ∧
      ∃ salts : List (List Bool), salts.length = 2^lv.d ∧ (∀ s ∈ salts, s.length = salt) ∧
        gs[i]'(by omega) = prepareTree node leaf lv t salts) :
    let os := batches gs qs
    let levels := ((gs.map Merkle.Tree.cap).zip qs).map fun (a,l,is) => (l,a,is)
    read (fun _ lv => Oracle.query lv.d) ts qs = some (os.map values) ∧
      opened node leaf salt (fun _ lv => 2^lv.lanes) levels os = true := by
  have atLevel (i : Nat) (h : i < qs.length) :
      let lv := qs[i].1
      let is := qs[i].2
      let g := gs[i]'(by omega)
      let o := answersAt g lv is
      (Oracle.query lv.d (ts[i]'(by omega)) is = some o.rows ∧
        o.rows.all (·.length == 2^lv.lanes) = true) ∧
      pathsAt node leaf salt (2^lv.lanes) lv g.cap is o = true := by
    obtain ⟨size,valid,s,n,w,e⟩ := ok i h
    dsimp only at *
    rw [e]
    exact batch node leaf salt _ _ valid _ size s n w
  intro os levels
  constructor
  · refine read_of_queries _ _ _ nt (by simp [os,batches,ng]) ?_
    intro t lv is o mem
    obtain ⟨i,hi,e⟩ := List.getElem_of_mem mem
    have h : i < qs.length := by simpa [os,batches,nt,ng] using hi
    simp only [os,batches,List.getElem_zip,List.getElem_map,Prod.mk.injEq] at e
    obtain ⟨⟨rfl,hq⟩,rfl⟩ := e
    simpa only [hq] using (atLevel i h).1
  · apply List.all_eq_true.mpr
    intro x hx
    obtain ⟨i,hi,rfl⟩ := List.getElem_of_mem hx
    have h : i < qs.length := by simpa [levels,ng] using hi
    have ho : i < os.length := by simpa [os,batches,ng] using h
    simp only [List.getElem_zipIdx,Nat.zero_add,List.getD_eq_getElem?_getD,
      List.getElem?_eq_getElem ho,Option.getD_some]
    simpa only [os,batches,levels,List.getElem_map,List.getElem_zip] using (atLevel i h).2

end Constructions.FlockTyped.IOP
