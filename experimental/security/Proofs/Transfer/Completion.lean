module

public import security.Proofs.Transfer.Stages

/-! The loss is the fewest additional values needed to bring it to
    zero. An optimal choice can be read from an optimal circuit
    without increasing the gate count. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program Classical
variable {W I J : Type} {X : W → I → Bool} {T : W → J → Bool}
  {E : W → Prop} {g Δ k r : Nat}

theorem follow_bits [Nonempty I] {K : Type} {U : W → K → Bool}
    (bits : X ⟶[BitOp.eval,E,0,k] T) (extra : Complexity.joint X T ⟶[BitOp.eval,E,0,r] U) :
    X ⟶[BitOp.eval,E,0,k+r] Complexity.joint T U := by
  obtain ⟨m,C,size,f,pin,ok⟩ := bits
  obtain ⟨n,D,cost,a,o,good⟩ := extra
  let msg (w : W) : Bits (k+r) := Fin.addCases (m w) (n w)
  let p : I ⊕ Fin k → I ⊕ Fin (k+r) := Sum.map id (Fin.castAdd r)
  have left : Complexity.joint X msg ⟶[BitOp.eval,E,0] T := by
    refine ⟨C,size,p ∘ f,pin,?_⟩
    intro w hw
    have eq : Complexity.joint X msg w ∘ p = Complexity.joint X m w := by
      funext i
      cases i <;> simp [p,msg,Complexity.joint]
    change C.evaluate BitOp.eval ((Complexity.joint X msg w ∘ p) ∘ f) ∘ pin = T w
    rw [eq,ok w hw]
  let pass : (I ⊕ J) ⊕ Fin r → (I ⊕ Fin (k+r)) ⊕ J :=
    Sum.elim (Sum.map Sum.inl id) (Sum.inl ∘ Sum.inr ∘ Fin.natAdd k)
  have right : Complexity.joint (Complexity.joint X msg) T ⟶[BitOp.eval,E,0] U := by
    refine ⟨D,cost,pass ∘ a,o,?_⟩
    intro w hw
    have eq : Complexity.joint (Complexity.joint X msg) T w ∘ pass =
        Complexity.joint (Complexity.joint X T) n w := by
      funext i
      rcases i with (i|j)|v <;> simp [pass,msg,Complexity.joint]
    change D.evaluate BitOp.eval ((Complexity.joint (Complexity.joint X msg) T w ∘ pass) ∘ a)
      ∘ o = U w
    rw [eq,good w hw]
  exact ⟨msg,follow left right⟩

private theorem append_bits [Nonempty I] (bits : X ⟶[BitOp.eval,E,0,k] T) (U : W → Bits r) :
    X ⟶[BitOp.eval,E,0,k+r] Complexity.joint T U :=
  follow_bits bits (Complexity.raw BitOp.eval E _ U 0)

/-- Giving the first checked answer as input can only reduce the
    joint loss. The bound still applies to the whole second problem,
    even when the implementation uses different intermediate wires. -/
theorem LimitedReuse.conditional [Nonempty I] {K : Type} {U : W → K → Bool}
    (reuse : LimitedReuse X (Complexity.joint T U) Δ)
    (run : X ⟶[BitOp.eval,fun _ => True,g] Complexity.joint T U) :
    LimitedReuse (Complexity.joint X T) U Δ := by
  have right : Complexity.joint X T ⟶[BitOp.eval,fun _ => True,g] U := by
    obtain ⟨C,c,f,p,ok⟩ := run
    exact ⟨C,c,Sum.inl ∘ f,p ∘ Sum.inr,fun w hw => congrArg (· ∘ Sum.inr) (ok w hw)⟩
  apply (limited_iff right).mpr
  clear right
  intro k bits
  induction g using Nat.strongRecOn with
  | ind g ih =>
    obtain ⟨C,size,f,p,ok⟩ := run
    have left (w) (hw : True) : trace C f X w ∘ (p ∘ Sum.inl) = T w :=
      congrArg (· ∘ Sum.inl) (ok w hw)
    by_cases lower : (used C (p ∘ Sum.inl)).length+k+Δ < g
    · exact ih _ lower (reuse.price (g := g) ⟨C,size,f,p,ok⟩
        (follow_bits (supply_zero left) bits))
    obtain ⟨D,d,feed,out,eq⟩ := splice C f (p ∘ Sum.inl) X T _ left (p ∘ Sum.inr)
    exact ⟨D,by omega,feed,out,fun w hw =>
      (eq w hw).trans (congrArg (· ∘ Sum.inr) (ok w hw))⟩

/-- Omission costs at most the number of new bits U contains beyond
    the inputs and retained answers. Duplicate coordinates cost nothing. -/
theorem LimitedReuse.omit_bits [Nonempty I] {K : Type} {U : W → K → Bool}
    (reuse : LimitedReuse X (Complexity.joint T U) Δ)
    (run : X ⟶[BitOp.eval,fun _ => True,g] Complexity.joint T U)
    (extra : Complexity.joint X T ⟶[BitOp.eval,fun _ => True,0,r] U) :
    LimitedReuse X T (r+Δ) := by
  have first : X ⟶[BitOp.eval,fun _ => True,g] T := by
    obtain ⟨C,c,f,p,eq⟩ := run
    exact ⟨C,c,f,p ∘ Sum.inl,fun w hw => congrArg (· ∘ Sum.inl) (eq w hw)⟩
  apply (limited_iff first).mpr
  intro k bits
  obtain ⟨C,sz,f,out,ok⟩ := reuse.price run (follow_bits bits extra)
  exact ⟨C,by omega,f,out ∘ Sum.inl,fun w hw => congrArg (· ∘ Sum.inl) (ok w hw)⟩

/-- Dropping r coordinates can increase the loss by at most r, even
    though the unobserved coordinates might be costly to compute. -/
theorem LimitedReuse.drop [Nonempty I] {U : W → Bits r}
    (reuse : LimitedReuse X (Complexity.joint T U) Δ)
    (run : X ⟶[BitOp.eval,fun _ => True,g] Complexity.joint T U) :
    LimitedReuse X T (r+Δ) :=
  reuse.omit_bits run (Complexity.raw BitOp.eval _ _ U 0)

/-- Exposing the remaining gates of this particular implementation
    makes every value it computes a projection of the augmented inputs. -/
private theorem expose [Nonempty I] (C : CircuitDescription BitOp) (f : C.Gate → I)
    (pin : J → C.Gate) (ok : ∀ w, True → trace C f X w ∘ pin = T w) :
    ∃ r, C.computedGates.length = (used C pin).length + r ∧ ∃ U : W → Bits r,
      (X ⟶[BitOp.eval,fun _ => True,C.computedGates.length] Complexity.joint T U) ∧
      LimitedReuse X (Complexity.joint T U) 0 ∧
      ∃ read : C.Gate → I ⊕ (J ⊕ Fin r),
        ∀ w, Complexity.joint X (Complexity.joint T U) w ∘ read = trace C f X w := by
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
  have all (i) (paid : C.computed i = true) : ∃ j, out j = i := by
    by_cases m : ∃ j, pin j = i
    · exact ⟨.inl m.choose,m.choose_spec⟩
    have hi : i ∈ extra := List.mem_filter.mpr
      ⟨List.mem_filter.mpr ⟨List.mem_finRange _,paid⟩,by simp [given,m]⟩
    exact ⟨.inr (List.get_of_mem hi).choose,(List.get_of_mem hi).choose_spec⟩
  refine ⟨extra.length,count,U,⟨C,Nat.le_refl _,f,out,fun w _ => ref w⟩,
    full_trace C f out ref all,?_⟩
  have read (i : C.Gate) : ∃ p, ∀ w,
      Complexity.joint X (Complexity.joint T U) w p = trace C f X w i := by
    cases e : C.computed i with
    | false => exact ⟨.inl (f i),fun w => (C.evaluate_input BitOp.eval (X w ∘ f) i e).symm⟩
    | true =>
      obtain ⟨j,rfl⟩ := all i e
      exact ⟨.inr j,fun w => (congrFun (ref w) j).symm⟩
  exact ⟨fun i => (read i).choose,fun w => funext fun i => (read i).choose_spec w⟩

/-- Extra primary inputs can reduce the loss. A declared implementation
    computable from the original inputs still gives the old upper bound,
    with exactly the same choice of additional checked bits. -/
private theorem complete_with [Nonempty I] {D : Type} [Nonempty D] (Z : W → D → Bool)
    (give : I → D) (same : ∀ w, Z w ∘ give = X w)
    (reuse : LimitedReuse X T Δ) (run : X ⟶[BitOp.eval,fun _ => True,g] T) :
    ∃ r ≤ Δ, ∃ U : W → Bits r,
      (Z ⟶[BitOp.eval,fun _ => True,g] Complexity.joint T U) ∧
      LimitedReuse Z (Complexity.joint T U) 0 := by
  induction g using Nat.strongRecOn with
  | ind g ih =>
    obtain ⟨C,size,f,pin,ok⟩ := run
    by_cases lower : (used C pin).length+Δ < g
    · have small := reuse.price (g := g) ⟨C,size,f,pin,ok⟩ (supply_zero ok)
      obtain ⟨r,le,U,⟨D,d,rest⟩,zero⟩ := ih _ lower small
      exact ⟨r,le,U,⟨D,Nat.le_trans d (Nat.le_of_lt lower),rest⟩,zero⟩
    have ref (w) (hw : True) : trace C (give ∘ f) Z w ∘ pin = T w := by
      change C.evaluate BitOp.eval ((Z w ∘ give) ∘ f) ∘ pin = _
      rw [same w,ok w hw]
    obtain ⟨r,count,U,⟨D,d,rest⟩,zero,_⟩ := expose C _ pin ref
    exact ⟨r,by omega,U,⟨D,by omega,rest⟩,zero⟩

/-- For any circuit budget that suffices for T, one can check at most
    Δ additional bits and achieve zero loss in the same gate budget. -/
theorem LimitedReuse.complete [Nonempty I] (reuse : LimitedReuse X T Δ)
    (run : X ⟶[BitOp.eval,fun _ => True,g] T) :
    ∃ r ≤ Δ, ∃ U : W → Bits r,
      (X ⟶[BitOp.eval,fun _ => True,g] Complexity.joint T U) ∧
      LimitedReuse X (Complexity.joint T U) 0 :=
  complete_with X id (fun _ => rfl) reuse run

/-- Holding the computation budget fixed, Δ is sufficient for the
    split exactly when at most Δ extra checked bits can remove its loss. -/
theorem completion_iff [Nonempty I] (run : X ⟶[BitOp.eval,fun _ => True,g] T) :
    LimitedReuse X T Δ ↔
    ∃ r ≤ Δ, ∃ U : W → Bits r,
      (X ⟶[BitOp.eval,fun _ => True,g] Complexity.joint T U) ∧
      LimitedReuse X (Complexity.joint T U) 0 := by
  refine ⟨fun reuse => reuse.complete run,?_⟩
  rintro ⟨r,le,U,work,zero⟩
  apply (limited_iff run).mpr
  intro k bits
  obtain ⟨C,c,rest⟩ := (zero.drop work).price run bits
  exact ⟨C,by omega,rest⟩

/-- The losses add as an upper bound also for independently written
    declarations, including when they share outputs. The second must
    be computable on the full domain from the original inputs. -/
theorem LimitedReuse.parallel [Nonempty I] {K : Type} {V : W → K → Bool}
    {Δ₁ Δ₂ : Nat} (first : LimitedReuse X T Δ₁) (second : LimitedReuse X V Δ₂)
    (run : X ⟶[BitOp.eval,fun _ => True,g] V) :
    LimitedReuse X (Complexity.joint T V) (Δ₁+Δ₂) := by
  apply first.compose
  have work : Complexity.joint X T ⟶[BitOp.eval,fun _ => True,g] V := by
    obtain ⟨C,c,f,p,ok⟩ := run
    exact ⟨C,c,Sum.inl ∘ f,p,ok⟩
  exact (completion_iff work).mpr
    (complete_with (Complexity.joint X T) Sum.inl (fun _ => rfl) second run)

/-- Which other answers fit alongside T? Exactly the ones available by
    wiring alone from X and some zero-loss completion affordable in the
    same budget. If k counts the distinct new coordinates of T, only
    g-k further bits are needed. At the optimum these completions are
    shortest. The projection must be fixed across all inputs. -/
theorem joint_completion_iff [Nonempty I] {q : Nat} {Y : W → Bits q}
    (needed : ∀ b, (X ⟶[BitOp.eval,fun _ => True,0,b] T) → k ≤ b) :
    (X ⟶[BitOp.eval,fun _ => True,g] Complexity.joint T Y) ↔
    ∃ r, k+r ≤ g ∧ ∃ U : W → Bits r,
      (X ⟶[BitOp.eval,fun _ => True,g] Complexity.joint T U) ∧
      LimitedReuse X (Complexity.joint T U) 0 ∧
      ∃ pick : Fin q → I ⊕ (J ⊕ Fin r),
        ∀ w, Complexity.joint X (Complexity.joint T U) w ∘ pick = Y w := by
  constructor
  · rintro ⟨C,size,f,out,ok⟩
    have first (w) (hw : True) : trace C f X w ∘ (out ∘ Sum.inl) = T w :=
      congrArg (· ∘ Sum.inl) (ok w hw)
    have lower := needed _ (supply_zero first)
    obtain ⟨r,count,U,⟨D,d,rest⟩,zero,read,eq⟩ := expose C f _ first
    refine ⟨r,by omega,U,⟨D,by omega,rest⟩,zero,read ∘ (out ∘ Sum.inr),?_⟩
    intro w
    exact (congrArg (· ∘ (out ∘ Sum.inr)) (eq w)).trans
      (congrArg (· ∘ Sum.inr) (ok w trivial))
  · rintro ⟨r,_,U,work,_,pick,eq⟩
    -- Only finitely many primary inputs can be requested by the private answer.
    let raw (i : Fin q) := (pick i).elim id (fun _ => Classical.choice (inferInstance : Nonempty I))
    obtain ⟨D,size,f,p,ok⟩ := retain work raw
    let sel (i : Fin q) : (J ⊕ Fin r) ⊕ Fin q :=
      (pick i).elim (fun _ => Sum.inr i) Sum.inl
    let wire := Sum.elim (Sum.inl ∘ Sum.inl) sel
    refine ⟨D,size,f,p ∘ wire,?_⟩
    intro w hw
    apply (congrArg (· ∘ wire) (ok w hw)).trans
    funext j
    cases j with
    | inl => rfl
    | inr i =>
      apply Eq.trans _ (congrFun (eq w) i)
      cases e : pick i <;> simp [wire,sel,raw,Complexity.joint,e]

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
