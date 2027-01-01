module

public import verity.circuits.Structured

@[expose] public section
set_option autoImplicit false
namespace Verity
namespace Dataflow

variable {V W : Type} (encode : V → W)

theorem iterateM_encode {S X Y : Type} (f : (S ⊕ X → V) → S ⊕ Y → V)
    (g : (S ⊕ X → W) → S ⊕ Y → W)
    (step : ∀ x, g (encode ∘ x) = encode ∘ f x) (n : Nat) (x : Batch S n X → V) :
    iterateM (m := Id) (n := n) (fun _ => g) (encode ∘ x) =
      encode ∘ iterateM (m := Id) (n := n) (fun _ => f) x := by
  induction n with
  | zero =>
    funext j
    cases j with
    | inl => rfl
    | inr p => exact Fin.elim0 p.1
  | succ n ih =>
    let a := Sum.elim (fun s => x (.inl s)) fun b => x (.inr (0,b))
    let b : Batch S n X → V := Sum.elim (fun s => f a (.inl s)) fun (i,j) => x (.inr (i.succ,j))
    let u := Sum.elim (fun s => (encode ∘ x) (.inl s)) fun t => (encode ∘ x) (.inr (0,t))
    have first : g u = encode ∘ f a := by
      rw [← step]
      congr 1
      funext i
      cases i <;> rfl
    have tail : iterateM (m := Id) (n := n) (fun _ => g)
        (Sum.elim (fun s => g u (.inl s)) fun (i,j) => encode (x (.inr (i.succ,j)))) =
        encode ∘ iterateM (m := Id) (n := n) (fun _ => f) b := by
      rw [first, ← ih]
      congr 1
      funext i
      cases i <;> rfl
    funext j
    cases j with
    | inl s => exact congrFun tail (.inl s)
    | inr p =>
      obtain ⟨i,y⟩ := p
      cases i using Fin.cases with
      | zero => exact congrFun first (.inr y)
      | succ i => exact congrFun tail (.inr (i,y))

theorem Program.run_encode {G : Type → Type → Type _} {Tag : Type _} {I O : Type}
    (f : ∀ {A B}, G A B → (A → V) → B → V) (g : ∀ {A B}, G A B → (A → W) → B → W)
    (a : V → Bool) (b : W → Bool) (test : ∀ v, b (encode v) = a v)
    (step : ∀ {A B} (op : G A B) x, g op (encode ∘ x) = encode ∘ f op x)
    (p : Program G Tag I O) (x : I → V) :
    p.run (m := Id) @g b (encode ∘ x) = encode ∘ p.run (m := Id) @f a x := by
  induction p with
  | prim op => exact step op x
  | ret => rfl
  | annotate _ _ ih => exact ih x
  | scan n body ih => exact iterateM_encode encode _ _ ih n x
  | branch i y z hy hz =>
    simp only [run, runWith, Function.comp_apply, test]
    split
    · exact hy x
    · exact hz x
  | «let» p w q hp hq =>
    change q.run (m := Id) @g b (Sum.elim (encode ∘ x) (p.run (m := Id) @g b (encode ∘ (x ∘ w)))) = _
    rw [hp]
    refine Eq.trans ?_ (hq (Sum.elim x (p.run (m := Id) @f a (x ∘ w))))
    congr 1
    funext j
    cases j <;> rfl

end Dataflow
namespace Circuit.Program

/-- Change both gate set and wire representation. The gate laws are
needed only for encoded inputs, even inside branches and scans. -/
theorem expand_encode {Op Other : Nat → Type} [GateCodec Op] [GateCodec Other]
    {V W : Type} {I O : Shape}
    (rule : ∀ {n}, Op n → Program Other (.axis n) (.axis 1))
    (encode : V → W) (f : ∀ {n}, Op n → (Fin n → V) → V)
    (g : ∀ {n}, Other n → (Fin n → W) → W)
    (a : V → Bool) (b : W → Bool) (test : ∀ v, b (encode v) = a v)
    (step : ∀ {n} (op : Op n) x, (rule op).run @g b (encode ∘ x) 0 = encode (f op x))
    (p : Program Op I O) (x : I.Pos → V) :
    (p.expand @rule).run @g b (encode ∘ x) = encode ∘ p.run @f a x := by
  rw [run_expand]
  apply Dataflow.Program.run_encode encode (interpret @f) _ a b test _ p.graph x
  intro A B op y
  cases op with
  | action op => exact funext fun _ => step op y
  | compute w => nomatch w

end Circuit.Program
end Verity
