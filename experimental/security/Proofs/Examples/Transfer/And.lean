module

public import security.Proofs.Transfer.Reuse

/-! Two NANDs compute AND. Checking only AND permits a full gate of reuse. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.AndExample
open Verity Program
abbrev Input := Bool → Bool
abbrev X (x : Input) := x
abbrev R : CircuitDescription BitOp where
  size := 4
  gate
    | ⟨0,_⟩ => .input
    | ⟨1,_⟩ => .input
    | ⟨2,_⟩ => .apply .nand id
    | ⟨3,_⟩ => .apply .nand (fun _ => 2)
  outputCount := 1
  output := fun _ => 3
def feed (i : R.Gate) := i.val == 1
def T (x : Input) (_ : Unit) := x false && x true

theorem middle (x : Input) : trace R feed X x 2 = !(T x ()) := by
  have h := R.evaluate_correct BitOp.eval (x ∘ feed) 2
  change trace R feed X x 2 = !(trace R feed X x 0 && trace R feed X x 1) at h
  rw [h]
  unfold trace
  rw [R.evaluate_input _ _ 0 (by decide),R.evaluate_input _ _ 1 (by decide)]
  rfl

theorem last (x : Input) : trace R feed X x 3 = T x () := by
  have h := R.evaluate_correct BitOp.eval (x ∘ feed) 3
  change trace R feed X x 3 = !(trace R feed X x 2 && trace R feed X x 2) at h
  simp [h,middle]

private theorem mem {C : CircuitDescription BitOp} {i : C.Gate}
    (h : C.computed i = true) : i ∈ C.computedGates :=
  List.mem_filter.mpr ⟨List.mem_finRange _,h⟩

/-- AND is neither a projection nor a single NAND of primary inputs. -/
theorem two {a : Nat} (h : X ⟶[BitOp.eval,fun _ => True,a] T) : 2 ≤ a := by
  obtain ⟨C,size,f,r,ok⟩ := h
  let i := r ()
  have out (x : Input) : C.evaluate BitOp.eval (x ∘ f) i = T x () := congrFun (ok x trivial) ()
  have ci : C.computed i = true := by
    cases no : C.computed i <;> try rfl
    have e := out (fun j => j == f i)
    rw [C.evaluate_input _ _ _ no] at e
    simp [T] at e
  apply Nat.le_of_not_lt
  intro small
  have raw (j : C.Gate) (earlier : j.val < i.val) :
      C.evaluate BitOp.eval ((fun _ => true) ∘ f) j = true := by
    suffices C.computed j = false from C.evaluate_input _ _ _ this
    cases no : C.computed j <;> try rfl
    have ne : i ≠ j := fun eq => (Nat.lt_irrefl _) (eq ▸ earlier)
    have nd : [i,j].Nodup := by simp [ne]
    have sub : [i,j] ⊆ C.computedGates := by
      intro k hk
      simp only [List.mem_cons,List.not_mem_nil,or_false] at hk
      rcases hk with rfl | rfl
      · exact mem ci
      · exact mem no
    exact False.elim <| Nat.not_lt_of_le (Nat.le_trans (nd.length_le_of_subset sub) size) small
  have e := C.evaluate_correct BitOp.eval ((fun _ => true) ∘ f) i
  rw [CircuitDescription.correctAt] at e
  cases p : C.gate i with
  | input => simp [CircuitDescription.computed,p] at ci
  | apply op src =>
    cases op
    rw [p,out] at e
    have val (j : Fin 2) := raw ((src j).castLE (Nat.le_of_lt i.isLt)) (src j).isLt
    simp only [T,BitOp.eval,val] at e
    contradiction

/-- The two-gate optimum already provides NAND. Reconstructing that
private bit from the inputs and AND takes at least one further gate. -/
theorem reuse_needed : ¬LimitedReuse X T 0 := by
  intro limit
  have yes : Matches (fun _ => True) (trace R feed X) T (fun _ => True) (fun _ => True) :=
    fun _ _ => ⟨3,trivial,fun x _ => last x⟩
  obtain ⟨a,b,price,left,D,size,f,r,ok⟩ := limited_iff_trace.mp limit R feed (fun _ => True) yes
  have lower := two left
  have count : R.computedGates.length = 2 := by decide
  have prim : D.computed (r 2) = false := by
    cases h : D.computed (r 2) <;> try rfl
    have pos := List.length_pos_of_mem (mem h)
    omega
  let x : Input := fun _ => true
  have e : D.evaluate BitOp.eval (Complexity.joint X T x ∘ f) (r 2) = trace R feed X x 2 :=
    congrFun (ok x trivial) 2
  rw [D.evaluate_input _ _ _ prim,middle,Function.comp_apply] at e
  cases h : f (r 2) <;> rw [h] at e <;> contradiction

theorem one_suffices : LimitedReuse X T 1 := by
  classical
  let pin : Unit → R.Gate := fun _ => 3
  have ref (x : Input) : trace R feed X x ∘ pin = T x := funext fun _ => last x
  apply limited_of_trace R feed pin ref
  obtain ⟨D,size,f,r,ok⟩ := splice R feed pin X T (fun _ => True) (fun x _ => ref x) id
  have pos : 0 < (used R pin).length := List.length_pos_of_mem (a := 3)
    (List.mem_filter.mpr ⟨mem (by decide),decide_eq_true ⟨(),rfl⟩⟩)
  have count : R.computedGates.length = 2 := by decide
  exact ⟨D,by omega,f,r,ok⟩

/-- With both wire values checked, the same example has zero loss. -/
theorem both : LimitedReuse X (fun x j => trace R feed X x (if j = true then 3 else 2)) 0 := by
  apply full_trace R feed (fun j : Bool => if j = true then 3 else 2) (fun _ => rfl)
  intro i hi
  have h : i ∈ ([2,3] : List R.Gate) := by
    rw [show ([2,3] : List R.Gate) = R.computedGates by decide]
    exact mem hi
  simp only [List.mem_cons,List.not_mem_nil,or_false] at h
  rcases h with e|e
  · exact ⟨false,e.symm⟩
  · exact ⟨true,e.symm⟩

end Verity.Transfer.AndExample
