module

public import constructions.Common.Oracle
public import security.Definitions.Protocols.Commitment

/-! What does it mean to have committed to a table?
Fix the entire history at the time of commitment. Consider all successful
batches still possible from this history, including different continuations.
One table explains them exactly when a position never has two values.
The table can be chosen before the next query. This is an existence result. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.Common
namespace Oracle

/-- A partial assignment can be extended to a total function if every
input has at most one assigned value. Unobserved inputs are arbitrary. -/
theorem select_unique {α β : Type} [Inhabited β] (r : α → β → Prop)
    (unique : ∀ x y z, r x y → r x z → y = z) : ∃ f : α → β, ∀ x y, r x y → f x = y := by
  classical
  refine ⟨fun x => if h : ∃ y, r x y then Classical.choose h else default, ?_⟩
  intro x y hy
  have h : ∃ y, r x y := ⟨y,hy⟩
  simp only [dite_eq_left h]
  exact unique x _ _ (Classical.choose_spec h) hy

variable {R : Type} [Inhabited R]

/-- `Reads batches i x` means some successful batch returned x at i. -/
def Reads (batches : List Nat → List R → Prop) (i : Nat) (x : R) : Prop :=
  ∃ is xs, batches is xs ∧ (i,x) ∈ is.zip xs

theorem read_eq_of_zip (t : List R) (is : List Nat) (xs : List R)
    (len : xs.length = is.length)
    (one : ∀ i x, (i,x) ∈ is.zip xs → t.getD i default = x) : read t is = xs := by
  induction is generalizing xs with
  | nil => simp_all [read]
  | cons i is ih =>
    cases xs with
    | nil => simp at len
    | cons a xs =>
      have hd := one i a (by simp)
      have tl := ih xs (by simpa using len) (fun j x h => one j x (by simp [h]))
      exact (congrArg (fun x => x :: read t is) hd).trans (congrArg (List.cons a) tl)

/-- Binding at each address, within and across batches, is exactly what
is required to read all of them from one table. -/
theorem binding_iff (d : Nat) (batches : List Nat → List R → Prop)
    (shape : ∀ ⦃is xs⦄, batches is xs → xs.length = is.length ∧ ∀ i ∈ is, i < 2^d) :
    Verity.Commitment.Binding (Reads batches) ↔ ∃ t : List R, t.length = 2^d ∧
      ∀ ⦃is xs⦄, batches is xs → query d t is = some xs := by
  constructor
  · intro h
    obtain ⟨atIndex,fixed⟩ := select_unique (Reads batches) h
    let t := (List.range (2^d)).map atIndex
    have size : t.length = 2^d := by simp [t]
    refine ⟨t,size,?_⟩
    intro is xs b
    obtain ⟨len,valid⟩ := shape b
    unfold query
    rw [ite_eq_left ⟨size,valid⟩]
    refine congrArg some (read_eq_of_zip t is xs len ?_)
    intro i x hx
    have hix : Reads batches i x := ⟨is,xs,b,hx⟩
    have hi := valid i (List.of_mem_zip hx).1
    simp only [t,List.getD_eq_getElem?_getD,List.getElem?_map,List.getElem?_range,hi,
      Option.map_some,Option.getD_some]
    exact fixed i x hix
  · rintro ⟨t,size,all⟩
    have get (i : Nat) (x : R) (hx : Reads batches i x) : x = t.getD i default := by
      obtain ⟨is,xs,b,mem⟩ := hx
      have same := all b
      simp only [query,ite_eq_left (And.intro size (shape b).2),Option.some.injEq] at same
      subst xs
      obtain ⟨j,hj,eq⟩ := List.getElem_of_mem mem
      simp only [List.getElem_zip,read,List.getElem_map,Prod.mk.injEq] at eq
      rw [← eq.1, ← eq.2]
    intro i x y hx hy
    exact (get i x hx).trans (get i y hy).symm

end Oracle
namespace Merkle

variable {R S D : Type} [Inhabited R] [DecidableEq D]
    (node : D → D → D) (leaf : R → S → D)

/-- The allowed requests and answers may be correlated. They can include
adaptive queries, failures and repeated positions. -/
def batches (d k : Nat) (cap : List D) (possible : List Nat → List (Answer R S D) → Prop)
    (is : List Nat) (xs : List R) : Prop :=
  ∃ a, possible is a ∧ authenticate node leaf d k cap is a = some xs

theorem table_iff (d k : Nat) (cap : List D) (possible : List Nat → List (Answer R S D) → Prop) :
    Verity.Commitment.Binding (Oracle.Reads (batches node leaf d k cap possible)) ↔
      ∃ t : List R, t.length = 2^d ∧ ∀ ⦃is a xs⦄, possible is a →
        authenticate node leaf d k cap is a = some xs → Oracle.query d t is = some xs := by
  have shape : ∀ ⦃is xs⦄, batches node leaf d k cap possible is xs →
      xs.length = is.length ∧ ∀ i ∈ is, i < 2^d := by
    rintro is xs ⟨a,_,h⟩
    unfold authenticate at h
    split at h
    · rename_i valid
      cases h
      exact ⟨(List.length_map _).trans valid.2.2.1,valid.2.2.2.1⟩
    · contradiction
  rw [Oracle.binding_iff d _ shape]
  constructor
  · rintro ⟨t,n,h⟩
    exact ⟨t,n,fun _ a _ ha ok => h ⟨a,ha,ok⟩⟩
  · rintro ⟨t,n,h⟩
    refine ⟨t,n,?_⟩
    rintro is xs ⟨a,ha,ok⟩
    exact h ha ok

end Merkle
end Constructions.Common
