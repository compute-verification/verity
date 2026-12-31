module

public import verity.Program

/-! Execution laws for programs. The equalities include the gate handler's effects. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Dataflow.Program
universe u v w
variable {G : Type → Type → Type u} {Tag T : Type v} {I J O S X Y V : Type} {n : Nat}
  {m : Type → Type w} [Monad m]
  (eval : ∀ {A B}, G A B → (A → V) → m (B → V)) (test : V → Bool)

theorem run_ret (r : O → I) (x : I → V) :
    run (Tag := Tag) eval test (.ret r) x = pure (x ∘ r) := rfl

theorem run_let {A B : Type} (p : Program G Tag A B) (args : A → I)
    (rest : Program G Tag (I ⊕ B) O) (x : I → V) :
    run eval test (.let p args rest) x =
      (run eval test p (x ∘ args) >>= fun y => run eval test rest (Sum.elim x y)) := rfl

theorem run_branch (b : I) (yes no : Program G Tag I O) (x : I → V) :
    run eval test (.branch b yes no) x =
      (if test (x b) then run eval test yes x else run eval test no x) := rfl

theorem run_prim (g : G I O) (x : I → V) :
    run (Tag := Tag) eval test (.prim g) x = eval g x := rfl

theorem run_annotate (tag : Tag) (p : Program G Tag I O) :
    run eval test (.annotate tag p) = run eval test p := by
  funext x
  rfl

theorem run_filterMapAnnotations (f : Tag → Option T) (p : Program G Tag I O) :
    run eval test (filterMapAnnotations f p) = run eval test p := by
  unfold run
  induction p with
  | annotate tag p ih =>
    cases h : f tag <;> simp only [filterMapAnnotations, h, runWith, ih]
  | _ =>
    funext x
    simp_all only [filterMapAnnotations, runWith]

universe z

/-- A local gate implementation law lifts to a whole program, including effects. -/
theorem run_expand {Other : Type → Type → Type z}
    (rule : ∀ {A B}, Other A B → Program G Tag A B) (p : Program Other Tag I O) :
    run eval test (p.expand rule) = run (fun op => run eval test (rule op)) test p := by
  unfold run
  induction p <;> funext x <;> simp_all only [expand, runWith]

theorem expand_id (p : Program G Tag I O) : p.expand Program.prim = p := by
  induction p <;> simp_all only [expand]

theorem expand_expand {H : Type → Type → Type w} {K : Type → Type → Type z}
    (f : ∀ {A B}, G A B → Program H Tag A B)
    (g : ∀ {A B}, H A B → Program K Tag A B) (p : Program G Tag I O) :
    (p.expand f).expand g = p.expand (fun op => (f op).expand g) := by
  induction p <;> simp_all only [expand]

theorem run_withInput (p : Program G Tag I O) (x : I → V) :
    run eval test p.withInput x = (do
      let y ← run eval test p x
      pure (Sum.elim x y)) := by
  simp only [withInput, run, runWith, Function.comp_id]

private theorem go_succ (body : Fin (n+1) → Program G Tag (S ⊕ X) (S ⊕ Y))
    (k offset : Nat) (h : offset + k ≤ n) :
    scanIndexed.go body k (offset+1) (by omega) =
      scanIndexed.go (fun i : Fin n => body i.succ) k offset h := by
  induction k generalizing offset with
  | zero => rfl
  | succ k ih => rw [scanIndexed.go, scanIndexed.go, ih (offset+1) (by omega)]; rfl

theorem scanIndexed_zero (body : Fin 0 → Program G Tag (S ⊕ X) (S ⊕ Y)) :
    scanIndexed body = .ret (Sum.elim Sum.inl fun z => Fin.elim0 z.1) := rfl

theorem scanIndexed_succ (body : Fin (n+1) → Program G Tag (S ⊕ X) (S ⊕ Y)) :
    scanIndexed body =
      .let (body 0) (Sum.map id (fun x => (0,x))) (
      .let (scanIndexed (fun i : Fin n => body i.succ))
        (Sum.elim (fun s => .inr (.inl s)) fun (i,x) => .inl (.inr (i.succ,x))) (
      .ret (Sum.elim (fun s => .inr (.inl s)) fun (i,y) =>
        Fin.cases (.inl (.inr (.inr y))) (fun j => .inr (.inr (j,y))) i))) := by
  unfold scanIndexed
  rw [scanIndexed.go, go_succ body n 0 (by simp)]
  rfl

theorem runWith_scanIndexed
    (choose : ∀ {O : Type}, (Unit → List (Operation G)) → V → (Unit → m (O → V)) → (Unit → m (O → V)) → m (O → V))
    (p : Fin n → Program G Tag (S ⊕ X) (S ⊕ Y))
    (x : Batch S n X → V) :
    runWith eval choose (scanIndexed p) x = iterateM (fun i => runWith eval choose (p i)) x := by
  induction n with
  | zero =>
    simp only [scanIndexed_zero, runWith, iterateM]
    congr 1
    funext i
    cases i with
    | inl => rfl
    | inr z => exact Fin.elim0 z.1
  | succ n ih =>
    simp only [scanIndexed_succ, iterateM, runWith, ih]
    have head : (x ∘ Sum.map id (fun a : X => ((0 : Fin (n+1)),a))) =
        Sum.elim (fun s => x (.inl s)) fun a => x (.inr (0,a)) := by
      funext j
      cases j <;> rfl
    rw [head]
    simp only [Sum.comp_elim]
    congr 1
    funext first
    congr 1
    funext tail
    congr 1
    funext i
    cases i with
    | inl s => rfl
    | inr z => obtain ⟨i,y⟩ := z; cases i using Fin.cases <;> rfl

theorem run_scanIndexed (p : Fin n → Program G Tag (S ⊕ X) (S ⊕ Y))
    (x : Batch S n X → V) :
    run eval test (scanIndexed p) x = iterateM (fun i => run eval test (p i)) x :=
  runWith_scanIndexed eval (fun _ b yes no => if test b then yes () else no ()) p x

theorem run_iterate (step : Program G Tag (S ⊕ X) (S ⊕ Y))
    (x : Batch S n X → V) :
    run eval test (.scan n step) x = iterateM (n := n) (fun _ => run eval test step) x := rfl

theorem run_scan (step : Program G Tag (S ⊕ X) (S ⊕ Y))
    (x : Batch S n X → V) :
    run eval test (.scan n step) x = run eval test (scanIndexed (fun _ : Fin n => step)) x := by
  rw [run_scanIndexed]
  rfl

variable [LawfulMonad m]

theorem run_seq (p : Program G Tag I J) (q : Program G Tag J O) (x : I → V) :
    run eval test (p ≫ q) x = (run eval test p x >>= run eval test q) := by
  simp [seq, run_let, run_ret]

theorem run_rewire (p : Program G Tag I O) (args : I → J) (x : J → V) :
    run eval test (p.rewire args) x = run eval test p (x ∘ args) := by
  simp [rewire, run_let, run_ret]

theorem run_fold_zero (step : Program G Tag (S ⊕ X) S) (x : S → V) (w : Fin 0 × X → V) :
    run eval test (fold 0 step) (Sum.elim x w) = pure x := by
  simp only [fold, run_seq, run_ret, run_iterate, iterateM, pure_bind]
  rfl

theorem run_fold_succ (step : Program G Tag (S ⊕ X) S) (n : Nat) (x : S → V)
    (w : Fin (n+1) × X → V) :
    run eval test (fold (n+1) step) (Sum.elim x w) = (do
      let y ← run eval test step (Sum.elim x (fun i => w (0,i)))
      run eval test (fold n step) (Sum.elim y (fun j => w (j.1.succ,j.2)))) := by
  simp only [fold, run_seq, run_ret, run_iterate, iterateM, bind_assoc, pure_bind]
  rfl

end Verity.Dataflow.Program
