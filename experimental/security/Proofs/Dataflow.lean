module

public import security.Proofs.Foundations
public import verity.Instruction

/-! Protocol laws follow from the same interpreter as circuits and endpoints. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Dataflow.Program
universe u v w
variable {G : Type → Type → Type u} {I J O S X Y : Type}

/-- A scan stores its body once. For a property preserved by expansion
    to a sequence, it suffices to prove the four loop-free cases. -/
@[elab_as_elim] theorem inductionScan
    {motive : ∀ {I O : Type}, Program G Empty I O → Prop}
    (ret : ∀ {I O} (r : O → I), motive (.ret r))
    (prim : ∀ {I O} (op : G I O), motive (.prim op))
    (seq : ∀ {I O A B} (p : Program G Empty A B) (a : A → I) (t : Program G Empty (I ⊕ B) O),
      motive p → motive t → motive (.let p a t))
    (branch : ∀ {I O} (b : I) (y n : Program G Empty I O),
      motive y → motive n → motive (.branch b y n))
    (scan : ∀ {S X Y} (n : Nat) (p : Program G Empty (S ⊕ X) (S ⊕ Y)),
      motive (scanIndexed (fun _ : Fin n => p)) → motive (.scan n p))
    (p : Program G Empty I O) : motive p := by
  induction p with
  | ret r => exact ret r
  | prim g => exact prim g
  | «let» p a t hp ht => exact seq p a t hp ht
  | branch b y n hy hn => exact branch b y n hy hn
  | annotate e => nomatch e
  | scan n p ih =>
    apply scan
    induction n with
    | zero => rw [scanIndexed_zero]; exact ret _
    | succ n more =>
      rw [scanIndexed_succ]
      exact seq _ _ _ ih (seq _ _ _ more (ret _))

variable {Op : Nat → Type u} {W : Nat → Type → Type} {V : Type}
local notation "D" => Program (Instruction Op W) Empty

theorem mapActions_eq_expand {B : Nat → Type v} (p : D I O) (f : ∀ {n}, Op n → B n) :
    p.mapActions f = p.expand (implement fun a => .prim (.action (f a))) := rfl

theorem mapActions_step {B : Nat → Type v} {i n} (f : ∀ {m}, Op m → B m)
    (op : Op n) (args : Vector (Fin i) n) (t : D (Fin (i+1)) O) :
    (step op args t).mapActions f = step (f op) args (t.mapActions f) := rfl

theorem mapActions_ret {B : Nat → Type v} (f : ∀ {m}, Op m → B m) (a : O → I) :
    (ret a : D I O).mapActions f = ret a := rfl

theorem actions_ret (refs : O → I) : (ret refs : D I O).actions = [] := rfl

theorem actions_action {n} (op : Op n) (a : Fin n → I) (t : D (I ⊕ Unit) O) :
    (letOp (.action op) a t).actions = ⟨n, op⟩ :: t.actions := rfl

theorem actions_let {A B} (p : D A B) (a : A → I) (t : D (I ⊕ B) O) :
    (Program.let p a t).actions = p.actions ++ t.actions := by
  simp only [actions, operations, List.filterMap_append]

theorem actions_branch (b : I) (p q : D I O) :
    (Program.branch b p q).actions = p.actions ++ q.actions := by
  simp only [actions, operations, List.filterMap_append]

theorem actions_cond {k} (b : I) (p q : D I (Fin k)) (t : D (I ⊕ Fin k) O) :
    (cond b p q t).actions = p.actions ++ q.actions ++ t.actions := by
  rw [cond, actions_let, actions_branch]

theorem actions_scanIndexed {n} (body : Fin n → D (S ⊕ X) (S ⊕ Y)) :
    (scanIndexed body).actions = (List.finRange n).flatMap (fun i => (body i).actions) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [scanIndexed_succ, actions_let, actions_ret, ih, List.append_nil,
      List.finRange_succ, List.flatMap_cons, List.flatMap_map]

theorem actions_scan (n : Nat) (p : D (S ⊕ X) (S ⊕ Y)) :
    (scan n p).actions = (scanIndexed (fun _ : Fin n => p)).actions := by
  rw [actions_scanIndexed]
  simp only [actions, operations, List.filterMap_flatMap]

theorem actions_rewire (p : D I O) (f : I → J) : (p.rewire f).actions = p.actions := by
  simp [rewire,actions_let,actions_ret]

theorem actions_comp (g : D J O) (f : D I J) :
    (g.comp f).actions = f.actions ++ g.actions := by
  simp [comp,seq,actions_let,actions_ret]

theorem actions_withInput (f : D I O) : f.withInput.actions = f.actions := by
  simp [withInput,actions_let,actions_ret]

theorem actions_implement {Other : Nat → Type v}
    (rule : ∀ {n}, Op n → Program (Instruction Other W) Empty (Fin n) Unit) (g : D I O) :
    (g.expand (implement rule)).actions = g.actions.flatMap fun a => (rule a.2).actions := by
  induction g with
  | ret => rfl
  | prim op =>
    cases op with
    | action => simp [expand,implement,actions,operations,action?]
    | compute => rfl
  | «let» | branch =>
    simp_all only [expand,actions_let,actions_branch,List.flatMap_append]
  | scan n p ih =>
    rw [expand,actions_scan,actions_scan,actions_scanIndexed,actions_scanIndexed,List.flatMap_assoc]
    simp only [ih]
  | annotate e => nomatch e

section
variable {m : Type → Type w} [Monad m]
  (perform : ∀ {n}, Op n → (Fin n → V) → m V)
  (compute : ∀ {n K}, W n K → (Fin n → V) → m (Thunk (K → V)))
  (select : ∀ {K : Type}, (Unit → List (Σ n, Op n)) → V →
    (Unit → m (K → V)) → (Unit → m (K → V)) → m (K → V))

theorem foldActions_ret (r : O → I) (x : I → V) :
    (ret r : D I O).foldActions perform compute select x = pure (x ∘ r) := rfl

theorem foldActions_let {A B} (p : D A B) (a : A → I) (t : D (I ⊕ B) O) (x : I → V) :
    (Program.let p a t).foldActions perform compute select x =
      (p.foldActions perform compute select (x ∘ a) >>= fun y =>
        t.foldActions perform compute select (Sum.elim x y)) := rfl

theorem foldActions_branch (b : I) (yes no : D I O) (x : I → V) :
    (Program.branch b yes no).foldActions perform compute select x =
      select (fun _ => yes.actions ++ no.actions) (x b)
        (fun _ => yes.foldActions perform compute select x)
        (fun _ => no.foldActions perform compute select x) := by
  simp only [foldActions, runWith, List.filterMap_append, actions]

theorem foldActions_cond {k : Nat} (b : I) (yes no : D I (Fin k)) (t : D (I ⊕ Fin k) O) (x : I → V) :
    (cond b yes no t).foldActions perform compute select x = (do
      let y ← select (fun _ => yes.actions ++ no.actions) (x b)
        (fun _ => yes.foldActions perform compute select x)
        (fun _ => no.foldActions perform compute select x)
      t.foldActions perform compute select (Sum.elim x y)) := by
  rw [cond,foldActions_let,foldActions_branch]; rfl

theorem foldActions_scanIndexed {n} (body : Fin n → D (S ⊕ X) (S ⊕ Y))
    (x : Batch S n X → V) :
    (scanIndexed body).foldActions perform compute select x =
      iterateM (fun i => (body i).foldActions perform compute select) x :=
  runWith_scanIndexed _ _ _ _

theorem foldActions_scan (n : Nat) (p : D (S ⊕ X) (S ⊕ Y)) (x : Batch S n X → V) :
    (scan n p).foldActions perform compute select x =
      (scanIndexed (fun _ : Fin n => p)).foldActions perform compute select x := by
  rw [foldActions_scanIndexed]; rfl

variable [LawfulMonad m]

theorem foldActions_rewire (p : D I O) (a : I → J) (x : J → V) :
    (p.rewire a).foldActions perform compute select x = p.foldActions perform compute select (x ∘ a) := by
  simp [rewire, foldActions_let, foldActions_ret]

theorem foldActions_compute {n K} (f : W n K) (a : Fin n → I) (t : D (I ⊕ K) O) (x : I → V) :
    (letOp (.compute f) a t).foldActions perform compute select x =
      (do let y ← compute f (x ∘ a); t.foldActions perform compute select (Sum.elim x y.get)) := by
  simp only [letOp, foldActions, runWith, dispatch, bind_assoc, pure_bind]

theorem foldActions_action {n} (op : Op n) (a : Fin n → I) (t : D (I ⊕ Unit) O) (x : I → V) :
    (letOp (.action op) a t).foldActions perform compute select x = (do
      let y ← perform op (x ∘ a)
      t.foldActions perform compute select (Sum.elim x fun _ => y)) := by
  simp only [letOp, foldActions, runWith, dispatch, bind_assoc, pure_bind]

theorem foldActions_comp (g : D J O) (f : D I J) (x : I → V) :
    (g.comp f).foldActions perform compute select x =
      (f.foldActions perform compute select x >>= g.foldActions perform compute select) :=
  by simp [comp,seq,foldActions_let,foldActions_ret]

theorem foldActions_comp_withInput (g : D (I ⊕ J) O) (f : D I J) (x : I → V) :
    (g.comp f.withInput).foldActions perform compute select x =
      (f.foldActions perform compute select x >>= fun y => g.foldActions perform compute select (Sum.elim x y)) :=
  by simp [comp,seq,withInput,foldActions_let,foldActions_ret]

end

section Pure
variable {Tag : Type v} {n : Nat}
private theorem bind_id {α β : Type} (x : Id α) (f : α → Id β) : (x >>= f) = f x := rfl
private theorem pure_id {α : Type} (x : α) : (pure x : Id α) = x := rfl

theorem expand_comp {H : Type → Type → Type w} (f : Program G Tag I J) (g : Program G Tag J O)
    (rule : ∀ {A B}, G A B → Program H Tag A B) :
    (f ≫ g).expand rule = (f.expand rule ≫ g.expand rule) := rfl

theorem expand_withInput {H : Type → Type → Type w} (p : Program G Tag I O)
    (rule : ∀ {A B}, G A B → Program H Tag A B) :
    p.withInput.expand rule = (p.expand rule).withInput := rfl

private theorem no_carry (f : (Empty ⊕ X → V) → (Empty ⊕ Y → V))
    (n : Nat) (x : Batch Empty n X → V) (i : Fin n) (y : Y) :
    iterateM (m := Id) (fun _ => f) x (.inr (i,y)) =
      f (Sum.elim Empty.elim fun a => x (.inr (i,a))) (.inr y) := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
    cases i using Fin.cases with
    | zero =>
      simp only [bind_id,pure_id,iterateM,Sum.elim_inr]
      change f (Sum.elim (fun s => x (.inl s)) fun a => x (.inr (0,a))) (.inr y) = _
      congr 2
      funext a
      cases a
    | succ i =>
      simp only [bind_id,pure_id,iterateM,Sum.elim_inr,ih]
      rfl

/-- A uniform map is one scan. Each result depends only on its own item. -/
theorem run_map (eval : ∀ {A B}, G A B → (A → V) → Id (B → V)) (test : V → Bool)
    (p : Program G Tag X Y) (n : Nat) (x : Fin n × X → V) (i : Fin n) (y : Y) :
    (p.map n).run eval test x (i,y) = p.run eval test (fun a => x (i,a)) y := by
  simp only [bind_id,pure_id,map,run_seq,run_rewire,run_iterate,run_ret,
    Function.comp_apply,Sum.elim_inr,no_carry,id_eq]
  rfl

end Pure

section Bits
variable (gate : ∀ {n}, Op n → (Fin n → Bool) → Bool)

/-- Value semantics of a Boolean choice. -/
def bits (p : Program (Instruction Op GatesOnly) Empty I O) (x : I → Bool) : O → Bool :=
  p.foldActions (m := Id) gate (fun h => h.elim) (fun _ b t f => if b then t () else f ()) x

/-- A choice preserves its named outputs without needing to enumerate them. -/
theorem bits_branch (test : I) (yes no : Program (Instruction Op GatesOnly) Empty I O)
    (x : I → Bool) :
    (branch test yes no).bits gate x = (if x test then yes else no).bits gate x := by
  simp only [bits,foldActions_branch]
  cases x test <;> rfl

/-- Interpret the arms as total circuits with a selector per output.
    Both arms contribute to circuit size. Only values are compared here. -/
theorem mux_values (p : Program (Instruction Op GatesOnly) Empty I O) (x : I → Bool) :
    p.bits gate x = p.foldActions (m := Id) gate (fun h => h.elim)
      (fun _ b t f i => (b && t () i) || (!b && f () i)) x := by
  unfold bits
  congr 1
  funext k _ b t f i
  cases b <;> simp

/-- A caller supplying a length must check its bound and derive these
    bits. Arbitrary independent enables have different semantics. -/
theorem prefix_iterations {width : Nat} (p : Program (Instruction Op GatesOnly) Empty (Fin width) (Fin width))
    (n k : Nat) (ok : k ≤ n) (x : Fin width → Bool) :
    (p.repeatWhen n).bits gate (Sum.elim x fun i => decide (i.val < k)) =
      Nat.repeat (p.bits gate) k x := by
  simp only [bits,repeatWhen,foldActions_comp,foldActions_rewire,foldActions_scan,foldActions_scanIndexed,foldActions_ret,bind_id,pure_id]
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
      simpa [iterateM,foldActions_cond,foldActions_ret,bind_id,pure_id,Nat.repeat,Function.comp_def] using
        congrFun (ih 0 (by omega) x) s
    | succ k =>
      funext s
      simpa [iterateM,foldActions_cond,foldActions_ret,bind_id,pure_id,step,foldActions_rewire,Function.comp_def,bits] using
        congrFun (ih k (by omega) (p.bits gate x)) s

end Bits
end Verity.Dataflow.Program
