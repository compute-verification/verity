import evidence.Examples.TwoProducts.Arithmetic
import security.Proofs.Dataflow
set_option autoImplicit false
namespace Verity.Dataflow

variable {L W : Nat → Type → Type} {I J O V U : Type}
private theorem bind_id {A B : Type} (a : Id A) (b : A → Id B) : (a >>= b) = b a := rfl
private theorem pure_id {A : Type} (a : A) : (pure a : Id A) = a := rfl

private theorem project_loop {S X Y : Type} {n : Nat} (proj : V → U)
    (f : Fin n → ((S ⊕ X) → V) → Id ((S ⊕ Y) → V))
    (g : Fin n → ((S ⊕ X) → U) → Id ((S ⊕ Y) → U))
    (step : ∀ i x, proj ∘ f i x = g i (proj ∘ x)) (x : Batch S n X → V) :
    proj ∘ iterateM f x = iterateM g (proj ∘ x) := by
  induction n with
  | zero => funext i; cases i with
            | inl => rfl
            | inr k => exact Fin.elim0 k.1
  | succ n ih =>
    let args : S ⊕ X → V := Sum.elim (fun s => x (.inl s)) fun a => x (.inr (0,a))
    let tail : Batch S n X → V :=
      Sum.elim (fun s => f 0 args (.inl s)) fun (i,a) => x (.inr (i.succ,a))
    have first := step 0 args
    have rest := ih (fun i => f i.succ) (fun i => g i.succ) (fun i => step i.succ) tail
    have headEq : proj ∘ args =
        Sum.elim (fun s => proj (x (.inl s))) (fun a => proj (x (.inr (0,a)))) := by
      funext i; cases i <;> rfl
    have tailEq : proj ∘ tail = Sum.elim (fun s => g 0 (proj ∘ args) (.inl s))
        (fun (i,a) => proj (x (.inr (i.succ,a)))) := by
      rw [← first]; funext i; cases i <;> rfl
    rw [tailEq,headEq] at rest
    rw [headEq] at first
    simp only [iterateM,bind_id,pure_id]
    funext i
    match i with
    | .inl s => exact congrFun rest (.inl s)
    | .inr (⟨0,_⟩,y) => exact congrFun first (.inr y)
    | .inr (⟨j+1,h⟩,y) => exact congrFun rest (.inr (⟨j,Nat.lt_of_succ_lt_succ h⟩,y))

/-- A local correctness proof lifts to a whole program. Branches follow
    the original test and loop bodies see the projected carry. -/
theorem lower_project (rule : ∀ {n K}, L n K → PureGraph W (Fin n) K)
    (source : ∀ {n K}, L n K → (Fin n → U) → K → U)
    (target : ∀ {n K}, W n K → (Fin n → V) → K → V)
    (test : U → Bool) (proj : V → U)
    (local_ok : ∀ {n K} (op : L n K) x,
      proj ∘ evalPure target (test ∘ proj) (rule op) x = source op (proj ∘ x))
    (p : PureGraph L I O) (x : I → V) :
    proj ∘ evalPure target (test ∘ proj) (lower rule p) x = evalPure source test p (proj ∘ x) := by
  have split {A B : Type} (x : A → V) (y : B → V) :
      proj ∘ Sum.elim x y = Sum.elim (proj ∘ x) (proj ∘ y) := by
    funext i; cases i <;> rfl
  unfold evalPure evalWith at *
  induction p with
  | ret => rfl
  | apply op => nomatch op
  | letMany f args rest ih =>
    simp only [lower, foldM_plug, foldM_rewire, foldM, bind_id]
    rw [ih, split, local_ok]
    rfl
  | cond b yes no rest hy hn ih =>
    simp only [lower, foldM, bind_id, ih, split]
    rw [show (test ∘ proj) (x b) = test ((proj ∘ x) b) from rfl]
    split <;> simp only [hy,hn]
  | loop body args rest hb ih =>
    have loop := project_loop proj _ _ hb
    simp only [lower, foldM, bind_id, ih, split, loop]
    rfl

end Verity.Dataflow

namespace Demo
open Verity
variable {I J O : Type} {n : Nat}

theorem compile_pipe (p : Program I J) (q : Program J O) :
    Mask.compile (p.pipe q) = (Mask.compile p).pipe (Mask.compile q) :=
  Dataflow.lower_pipe Mask.rule p q

private theorem mul_correct (x y : Mask.Wire) :
    Mask.value (Mask.mul x y) = (Mask.value x && Mask.value y) := by
  rcases x with ⟨a,s⟩
  rcases y with ⟨b,t⟩
  revert a s b t
  decide

private theorem add_correct (x y : Mask.Wire) :
    Mask.value (Mask.add x y) = (Mask.value x ^^ Mask.value y) := by
  rcases x with ⟨a,s⟩
  rcases y with ⟨b,t⟩
  revert a s b t
  decide

theorem force_correct (p : Program (Fin n) O) (x c : Bits n) :
    (force p x c).1 = evaluate p x := by
  have local_ok : ∀ {m K} (op : Op m K) (a : Fin m → Mask.Wire),
      Mask.value ∘ Mask.run (Mask.rule op) a = ordinary op (Mask.value ∘ a) := by
    intro m K op a
    cases op <;> funext i
    · exact mul_correct (a 0) (a 1)
    · exact add_correct (a 0) (a 1)
  have inputs : Mask.value ∘ Mask.inputs x c = x := by
    funext i
    simp only [Function.comp_apply,Mask.inputs,Vector.getElem_ofFn,Mask.input,Mask.value]
    cases x i <;> cases c i <;> rfl
  have h := Dataflow.lower_project Mask.rule ordinary (fun f => f) id Mask.value local_ok p (Mask.inputs x c)
  rw [inputs] at h
  exact h

/-- Every column uses the shared left input and its own right input. -/
theorem perturbed (n : Nat) (x c : Bits (n+1)) (i : Fin n) :
    (force (mulRow n) x c).2 i = ((x 0 ^^ c 0) && (x i.succ ^^ c i.succ)) := by
  have h : Mask.compile (mulRow n) =
      (((Mask.gate Mask.mul).map n).rewire fun (j,k) => if k = 0 then (0 : Fin (n+1)) else j.succ).pipe
        (.ret fun j => (j, ())) := by
    simp only [mulRow, Mask.compile, Dataflow.lower_pipe, Dataflow.lower_rewire, Dataflow.lower]
    congr 2
    simp only [Dataflow.map, Dataflow.mapIndexed,Dataflow.scanIndexed,Dataflow.plug,Dataflow.rewire,Dataflow.lower,binary,Mask.rule,Mask.gate]
    congr 1
    funext _
    congr 2
    funext j
    cases j with
    | inl e => exact e.elim
    | inr => rfl
  unfold force
  rw [h]
  let a := Mask.inputs x c
  let args := fun z : Fin n × Fin 2 => if z.2 = 0 then (0 : Fin (n+1)) else z.1.succ
  have hm : Mask.run ((Mask.gate Mask.mul).map n) (a ∘ args) (i,()) =
      Mask.run (Mask.gate Mask.mul) (fun k => a (args (i,k))) () :=
    Dataflow.foldM_map (Op := fun _ => Empty) (W := Mask.Local) (V := Mask.Wire) (fun e => nomatch e) (fun f x => Thunk.pure (f x))
      (fun _ b yes no => if Mask.value b then yes () else no ()) (Mask.gate Mask.mul) n (a ∘ args) i ()
  simp only [Mask.run, Dataflow.evalPure, Dataflow.evalWith, Dataflow.foldM_pipe, Dataflow.foldM_rewire] at hm ⊢
  change (Mask.run ((Mask.gate Mask.mul).map n) (a ∘ args) (i,())).shifted = _
  unfold Mask.run Dataflow.evalPure Dataflow.evalWith
  rw [hm]
  change ((Mask.inputs x c 0).shifted && (Mask.inputs x c i.succ).shifted) = _
  simp [Mask.inputs, Mask.input]

end Demo
