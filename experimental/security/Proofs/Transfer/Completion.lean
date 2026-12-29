import security.Proofs.Transfer.Reuse

/-! The loss is the fewest additional values needed to bring it to
    zero. An optimal choice can be read from an optimal circuit
    without increasing the gate count. -/
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program Classical
variable {W I J : Type} {X : W → I → Bool} {T : W → J → Bool}
  {E : W → Prop} {g h k r : Nat}

private theorem append_bits (bits : X ⟶[BitOp.eval,E,0,k] T) (U : W → Bits r) :
    X ⟶[BitOp.eval,E,0,k+r] Complexity.joint T U := by
  obtain ⟨m,C,size,f,pin,ok⟩ := bits
  let msg (w : W) : Bits (k+r) := Fin.addCases (m w) (U w)
  let p : I ⊕ Fin k → I ⊕ Fin (k+r) := Sum.map id (Fin.castAdd r)
  have left : Complexity.joint X msg ⟶[BitOp.eval,E,0] T := by
    refine ⟨C,size,p ∘ f,pin,?_⟩
    intro w hw
    have eq : Complexity.joint X msg w ∘ p = Complexity.joint X m w := by
      funext i
      cases i <;> simp [p,msg,Complexity.joint]
    change C.evaluate BitOp.eval ((Complexity.joint X msg w ∘ p) ∘ f) ∘ pin = T w
    rw [eq,ok w hw]
  have right : Complexity.joint X msg ⟶[BitOp.eval,E,0] U := by
    let R : CircuitDescription BitOp :=
      {size := r, gate := fun _ => .input, outputCount := 0, output := Fin.elim0}
    refine ⟨R,by simp [R,CircuitDescription.computedGates,CircuitDescription.computed],
      Sum.inr ∘ Fin.natAdd k,id,?_⟩
    intro w _
    funext j
    rw [Function.comp_apply,R.evaluate_input _ _ _ rfl]
    simp [Complexity.joint,msg]
  exact ⟨msg,Complexity.together BitOp.eval E left right⟩

/-- Dropping r coordinates can increase the loss by at most r, even
    though the unobserved coordinates might be costly to compute. -/
theorem LimitedReuse.drop [Nonempty I] {U : W → Bits r}
    (reuse : LimitedReuse X (Complexity.joint T U) h)
    (run : X ⟶[BitOp.eval,fun _ => True,g] Complexity.joint T U) :
    LimitedReuse X T (r+h) := by
  apply limited_iff_price.mpr
  intro F _ k _ bits
  obtain ⟨C,sz,f,out,ok⟩ := reuse.price (run.restrict (fun _ _ => trivial : ∀ w, F w → True))
    (append_bits bits U)
  exact ⟨C,by omega,f,out ∘ Sum.inl,fun w hw => congrArg (· ∘ Sum.inl) (ok w hw)⟩

/-- For any circuit budget that suffices for T, one can check at most
    h additional bits and achieve zero loss in the same gate budget. -/
theorem LimitedReuse.complete [Nonempty I] (reuse : LimitedReuse X T h)
    (run : X ⟶[BitOp.eval,fun _ => True,g] T) :
    ∃ r ≤ h, ∃ U : W → Bits r,
      (X ⟶[BitOp.eval,fun _ => True,g] Complexity.joint T U) ∧
      LimitedReuse X (Complexity.joint T U) 0 := by
  induction g using Nat.strongRecOn with
  | ind g ih =>
    obtain ⟨C,size,f,pin,ok⟩ := run
    by_cases lower : (used C pin).length+h < g
    · have small := reuse.price (g := g) ⟨C,size,f,pin,ok⟩ (supply_zero ok)
      obtain ⟨r,le,U,⟨D,d,rest⟩,zero⟩ := ih _ lower small
      exact ⟨r,le,U,⟨D,Nat.le_trans d (Nat.le_of_lt lower),rest⟩,zero⟩
    let given := fun i => decide (∃ j, pin j = i)
    let extra := C.computedGates.filter fun i => decide (¬given i = true)
    have count : C.computedGates.length = (used C pin).length + extra.length := by
      rw [List.length_eq_countP_add_countP given (l := C.computedGates),
        List.countP_eq_length_filter,List.countP_eq_length_filter]
      rfl
    let U w := trace C f X w ∘ extra.get
    let out : J ⊕ Fin extra.length → C.Gate := Sum.elim pin extra.get
    have ref (w) : trace C f X w ∘ out = Complexity.joint T U w := by
      funext j
      cases j with
      | inl j => exact congrFun (ok w trivial) j
      | inr j => rfl
    refine ⟨extra.length,by omega,U,⟨C,size,f,out,fun w _ => ref w⟩,full_trace C f out ref ?_⟩
    intro i paid
    by_cases m : ∃ j, pin j = i
    · exact ⟨.inl m.choose,m.choose_spec⟩
    have hi : i ∈ extra := List.mem_filter.mpr
      ⟨List.mem_filter.mpr ⟨List.mem_finRange _,paid⟩,by simp [given,m]⟩
    exact ⟨.inr (List.get_of_mem hi).choose,(List.get_of_mem hi).choose_spec⟩

/-- Holding the computation budget fixed, h is sufficient for the
    split exactly when at most h extra checked bits can remove its loss. -/
theorem completion_iff [Nonempty I] (run : X ⟶[BitOp.eval,fun _ => True,g] T) :
    LimitedReuse X T h ↔
    ∃ r ≤ h, ∃ U : W → Bits r,
      (X ⟶[BitOp.eval,fun _ => True,g] Complexity.joint T U) ∧
      LimitedReuse X (Complexity.joint T U) 0 := by
  refine ⟨fun reuse => reuse.complete run,?_⟩
  rintro ⟨r,le,U,work,zero⟩
  apply (limited_iff run).mpr
  intro k bits
  obtain ⟨C,c,rest⟩ := (zero.drop work).price run bits
  exact ⟨C,by omega,rest⟩

/-- Reveal a prefix of one zero-loss completion. At most one unit
    of loss per remaining coordinate. For a shortest completion this
    is exact, since drop bounds the improvement by the prefix length. -/
theorem LimitedReuse.prefix_bound [Nonempty I] {s : Nat} {U : W → Bits (r+s)}
    (zero : LimitedReuse X (Complexity.joint T U) 0)
    (run : X ⟶[BitOp.eval,fun _ => True,g] Complexity.joint T U) :
    let V := Complexity.joint T (fun w => U w ∘ Fin.castAdd s)
    (X ⟶[BitOp.eval,fun _ => True,g] V) ∧ LimitedReuse X V s := by
  intro V
  let keep : J ⊕ Fin r → J ⊕ Fin (r+s) := Sum.map id (Fin.castAdd s)
  have project_cost {c : Nat} (full : X ⟶[BitOp.eval,fun _ => True,c] Complexity.joint T U) :
      X ⟶[BitOp.eval,fun _ => True,c] V := by
    obtain ⟨C,cost,f,p,ok⟩ := full
    refine ⟨C,cost,f,p ∘ keep,?_⟩
    intro w hw
    have e : Complexity.joint T U w ∘ keep = V w := by
      funext i
      cases i <;> rfl
    exact (congrArg (· ∘ keep) (ok w hw)).trans e
  refine ⟨project_cost run,(limited_iff (project_cost run)).mpr ?_⟩
  intro k bits
  let rest := fun w => U w ∘ Fin.natAdd r
  let index : J ⊕ Fin (r+s) → (J ⊕ Fin r) ⊕ Fin s :=
    Sum.elim (Sum.inl ∘ Sum.inl) (Fin.addCases (Sum.inl ∘ Sum.inr) Sum.inr)
  have eq : (fun w => Complexity.joint V rest w ∘ index) = Complexity.joint T U := by
    funext w i
    cases i with
    | inl => rfl
    | inr i =>
      induction i using Fin.addCases <;> simp [index,Complexity.joint,V,rest]
  have supplied := Complexity.project BitOp.eval _ (append_bits bits rest) index
  rw [eq] at supplied
  exact project_cost (zero.price run supplied)

end Verity.Transfer
