module

@[expose] public section

set_option autoImplicit false
namespace Verity.Learning

def vectors : (n : Nat) → List (Fin n → Bool)
  | 0 => [Fin.elim0]
  | s+1 => (vectors s).map (fun f => Fin.cases false f) ++
           (vectors s).map (fun f => Fin.cases true f)

theorem size (q : Nat) : (vectors q).length = 2^q := by
  induction q with
  | zero => rfl
  | succ q ih => simp [vectors,ih,Nat.pow_succ,Nat.mul_two]

theorem complete {q : Nat} (x : Fin q → Bool) : x ∈ vectors q := by
  induction q with
  | zero =>
    have eq : x = Fin.elim0 := funext fun i => Fin.elim0 i
    exact List.mem_singleton.mpr eq
  | succ q ih =>
    have eq : Fin.cases (x 0) (fun i => x i.succ) = x := by
      funext i; cases i using Fin.cases <;> rfl
    have mem := ih (fun i => x i.succ)
    rw [vectors]
    cases head : x 0 <;> rw [head] at eq
    · exact List.mem_append.mpr (.inl (List.mem_map.mpr ⟨_,mem,eq⟩))
    · exact List.mem_append.mpr (.inr (List.mem_map.mpr ⟨_,mem,eq⟩))

theorem distinct (q : Nat) : (vectors q).Nodup := by
  induction q with
  | zero => simp [vectors]
  | succ q ih =>
    have same (b : Bool) : ((vectors q).map (fun f => (Fin.cases b f : Fin (q+1) → Bool))).Nodup := by
      apply List.pairwise_map.mpr
      exact ih.imp fun ne eq => ne (funext fun i => congrFun eq i.succ)
    rw [vectors]
    refine List.nodup_append.mpr ⟨same _,same _,?_⟩
    intro a ha b hb eq
    obtain ⟨_,_,rfl⟩ := List.mem_map.mp ha
    obtain ⟨_,_,rfl⟩ := List.mem_map.mp hb
    have no : false = true := congrFun eq 0
    contradiction

variable {A B : Type}

def product (xs : List A) (ys : List B) := xs.flatMap fun a => ys.map (Prod.mk a)

theorem product_size (xs : List A) (ys : List B) :
    (product xs ys).length = xs.length * ys.length := by
  unfold product
  induction xs with
  | nil => simp
  | cons _ _ ih => simp [ih,Nat.add_mul,Nat.add_comm]

theorem product_unique {xs : List A} {ys : List B} (h : xs.Nodup) (k : ys.Nodup) :
    (product xs ys).Nodup := by
  unfold product
  induction xs with
  | nil => simp
  | cons a xs ih =>
    obtain ⟨out,tail⟩ := List.nodup_cons.mp h
    rw [List.flatMap_cons]
    refine List.nodup_append.mpr ⟨List.pairwise_map.mpr
      (k.imp fun ne eq => ne (Prod.mk.inj eq).2),ih tail,?_⟩
    intro u hu v hv eq
    obtain ⟨_,_,rfl⟩ := List.mem_map.mp hu
    obtain ⟨b,mem,map⟩ := List.mem_flatMap.mp hv
    obtain ⟨_,_,rfl⟩ := List.mem_map.mp map
    exact out ((Prod.mk.inj eq).1.symm ▸ mem)

end Verity.Learning
