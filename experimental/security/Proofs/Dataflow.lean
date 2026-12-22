import verity.Dataflow

set_option autoImplicit false
namespace Verity.Dataflow
universe u
variable {Op : Nat → Type u} {I J K O S X Y V : Type}
    {m : Type → Type} [Monad m] [LawfulMonad m]
    (perform : ∀ {n}, Op n → (Fin n → V) → m V)
    (choose : ∀ {k : Nat}, (Unit → List (Σ n, Op n)) →
      V → (Unit → m (Fin k → V)) → (Unit → m (Fin k → V)) → m (Fin k → V))

omit [LawfulMonad m] in
theorem operations_rewire (p : Dataflow Op I O) (f : I → J) :
    (p.rewire f).operations = p.operations := by
  induction p generalizing J <;> simp_all [rewire,operations]

omit [LawfulMonad m] in
theorem foldM_rewire (p : Dataflow Op I O) (f : I → J) (x : J → V) :
    (p.rewire f).foldM perform choose x = p.foldM perform choose (x ∘ f) := by
  induction p generalizing J with
  | ret refs => rfl
  | apply op args rest ih =>
    simp only [rewire,foldM,ih]
    congr 1
    funext r
    congr 1
    funext i
    cases i <;> rfl
  | cond b t e rest it ie ih =>
    simp only [rewire,foldM,operations_rewire,it,ie,ih]
    congr 1
    funext r
    congr 1
    funext i
    cases i <;> rfl

/-- Connecting a child evaluates the parent once, including its effects. -/
theorem foldM_plug (p : Dataflow Op I J) (q : Dataflow Op (I ⊕ J) O) (x : I → V) :
    (p.plug q).foldM perform choose x =
      (p.foldM perform choose x >>= fun y => q.foldM perform choose (Sum.elim x y)) := by
  induction p with
  | ret refs =>
    simp only [plug,foldM_rewire,foldM,pure_bind]
    congr 1
    funext i
    cases i <;> rfl
  | apply op args rest ih =>
    simp only [plug,foldM,ih,foldM_rewire,bind_assoc]
    congr 1
    funext r
    congr 1
    funext y
    congr 1
    funext i
    cases i <;> rfl
  | cond b t e rest _ _ ih =>
    simp only [plug,foldM,ih,foldM_rewire,bind_assoc]
    congr 1
    funext r
    congr 1
    funext y
    congr 1
    funext i
    cases i <;> rfl

/-- Ordinary functional scan as a reference for the expanded graph. -/
def iterateM (f : ((S ⊕ X) → V) → m ((S ⊕ Y) → V)) :
    (n : Nat) → (Batch S n X → V) → m (Batch S n Y → V)
  | 0, x => pure <| Sum.elim (fun s => x (.inl s)) fun z => Fin.elim0 z.1
  | n+1, x => do
    let first ← f (Sum.elim (fun s => x (.inl s)) fun a => x (.inr (0,a)))
    let tail ← iterateM f n (Sum.elim (fun s => first (.inl s)) fun (i,a) => x (.inr (i.succ,a)))
    return Sum.elim (fun s => tail (.inl s)) fun (i,y) =>
      Fin.cases (first (.inr y)) (fun j => tail (.inr (j,y))) i

private theorem precomp (f : J → V) (g : I → J) (h : K → J) :
    f ∘ Sum.elim g h = Sum.elim (fun i => f (g i)) (fun k => f (h k)) := by
  funext a; cases a <;> rfl

theorem foldM_scan (p : Dataflow Op (S ⊕ X) (S ⊕ Y)) (n : Nat) (x : Batch S n X → V) :
    (p.scan n).foldM perform choose x = iterateM (p.foldM perform choose) n x := by
  induction n with
  | zero =>
    simp only [scan,foldM,iterateM]
    congr 1
    funext i
    cases i with
    | inl => rfl
    | inr z => exact Fin.elim0 z.1
  | succ n ih =>
    simp only [scan,iterateM,foldM_plug,foldM_rewire,foldM,ih]
    have head : (x ∘ Sum.map id (fun a : X => ((0 : Fin (n+1)),a))) =
        Sum.elim (fun s => x (.inl s)) fun a => x (.inr (0,a)) := by
      funext j; cases j <;> rfl
    rw [head]
    simp only [precomp,Sum.elim_inl,Sum.elim_inr]
    congr 1
    funext first
    congr 1
    funext tail
    congr 1
    funext i
    cases i with
    | inl s => rfl
    | inr z => obtain ⟨i,y⟩ := z; cases i using Fin.cases <;> rfl

section Pure
private theorem bind_id {α β : Type} (x : Id α) (f : α → Id β) : (x >>= f) = f x := rfl
private theorem pure_id {α : Type} (x : α) : (pure x : Id α) = x := rfl

variable (eval : ∀ {n}, Op n → (Fin n → V) → V)
  (choose : ∀ {k : Nat}, (Unit → List (Σ n, Op n)) →
      V → (Unit → Fin k → V) → (Unit → Fin k → V) → (Fin k → V))

private theorem no_carry (f : (Empty ⊕ X → V) → (Empty ⊕ Y → V))
    (n : Nat) (x : Batch Empty n X → V) (i : Fin n) (y : Y) :
    iterateM (m := Id) f n x (.inr (i,y)) =
      f (Sum.elim Empty.elim fun a => x (.inr (i,a))) (.inr y) := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
    cases i using Fin.cases with
    | zero =>
      simp only [bind_id,pure_id,iterateM,Sum.elim_inr,Fin.cases_zero]
      congr 2
      funext a
      cases a
    | succ i =>
      simp only [bind_id,pure_id,iterateM,Sum.elim_inr,Fin.cases_succ,ih]

/-- Every output uses only the corresponding item's inputs. -/
theorem foldM_map (p : Dataflow Op X Y) (n : Nat) (x : Fin n × X → V) (i : Fin n) (y : Y) :
    (p.map n).foldM (m := Id) eval choose x (i,y) = p.foldM (m := Id) eval choose (fun a => x (i,a)) y := by
  simp only [bind_id,pure_id,map,foldM_plug,foldM_rewire,foldM_scan,foldM,Function.comp_apply,
    Sum.elim_inr,no_carry,id_eq]
  rfl

end Pure

section Bits
variable (gate : ∀ {n}, Op n → (Fin n → Bool) → Bool)

/-- Value semantics of a Boolean choice. -/
def bits (p : Dataflow Op I O) (x : I → Bool) : O → Bool :=
  p.foldM (m := Id) gate (fun _ b t f => if b then t () else f ()) x

/-- Interpret the arms as total circuits with a selector per output.
    Both arms contribute to circuit size. Only values are compared here. -/
theorem mux_values (p : Dataflow Op I O) (x : I → Bool) :
    p.bits gate x = p.foldM (m := Id) gate
      (fun _ b t f i => (b && t () i) || (!b && f () i)) x := by
  unfold bits
  congr 1
  funext k _ b t f i
  cases b <;> simp

/-- A caller supplying a length must check its bound and derive these
    bits. Arbitrary independent enables have different semantics. -/
theorem prefix_iterations {width : Nat} (p : Dataflow Op (Fin width) (Fin width))
    (n k : Nat) (ok : k ≤ n) (x : Fin width → Bool) :
    (p.repeatWhen n).bits gate (Sum.elim x fun i => decide (i.val < k)) =
      Nat.repeat (p.bits gate) k x := by
  simp only [bits,repeatWhen,foldM_plug,foldM_rewire,foldM_scan,foldM,bind_id,pure_id]
  have bindMask {n : Nat} (a : Fin width → Bool) (b : Fin n → Bool) :
      (Sum.elim a b ∘ Sum.map id (@Prod.fst (Fin n) Unit)) = Sum.elim a (b ∘ Prod.fst) := by
    funext i; cases i <;> rfl
  simp only [bindMask]
  have step (f : (Fin width → Bool) → Fin width → Bool) (i : Nat) (x : Fin width → Bool) :
      Nat.repeat f (i+1) x = Nat.repeat f i (f x) := by
    induction i with
    | zero => rfl
    | succ i ih => exact congrArg f ih
  induction n generalizing k x with
  | zero =>
    have h : k = 0 := by omega
    subst k
    rfl
  | succ n ih =>
    cases k with
    | zero =>
      funext s
      simpa [iterateM,foldM,bind_id,pure_id,Nat.repeat,Function.comp_def] using
        congrFun (ih 0 (by omega) x) s
    | succ k =>
      funext s
      simpa [iterateM,foldM,bind_id,pure_id,step,foldM_rewire,Function.comp_def,bits] using
        congrFun (ih k (by omega) (p.bits gate x)) s

end Bits
end Verity.Dataflow
