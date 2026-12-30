module

public import verity.Dataflow

@[expose] public section

set_option autoImplicit false
namespace Verity.Dataflow
universe u v w
variable {Op : Type → Type → Type u} {Other : Type → Type → Type v}
  {A B I J K O R S X Y : Type} {n : Nat}

theorem rewire_id (g : Dataflow Op I O) : g.rewire id = g := by
  induction g <;> simp_all [rewire]

theorem rewire_rewire (g : Dataflow Op I O) (f : I → J) (h : J → K) :
    (g.rewire f).rewire h = g.rewire (h ∘ f) := by
  induction g generalizing J K <;> simp_all [rewire] <;> rfl

theorem comp_id (f : Dataflow Op I O) : f.comp (.ret id) = f := rewire_id f

theorem id_comp (f : Dataflow Op I O) : (ret id).comp f = f := by
  induction f <;> simp_all [comp, rewire]

theorem rewire_comp (g : Dataflow Op J O) (f : Dataflow Op I J) (r : I → K) :
    (g.comp f).rewire r = g.comp (f.rewire r) := by
  induction f generalizing K <;> simp_all [comp, rewire, rewire_rewire]

theorem comp_assoc (h : Dataflow Op K O) (g : Dataflow Op J K) (f : Dataflow Op I J) :
    (h.comp g).comp f = h.comp (g.comp f) := by
  induction f with
  | ret => exact rewire_comp _ _ _
  | _ => simp_all only [comp]

open Internal

private theorem comp_splice (h : Dataflow Op K O) (f : Dataflow Op I J) (g : Dataflow Op (I ⊕ J) K) :
    h.comp (splice f g) = splice f (h.comp g) := by
  induction f <;> simp_all [splice, comp, rewire_comp]

theorem comp_withInput (g : Dataflow Op (I ⊕ J) O) (f : Dataflow Op I J) :
    g.comp f.withInput = splice f g := by
  simp only [withInput, comp_splice, comp, rewire_id]

private theorem rewire_splice (f : Dataflow Op I J) (g : Dataflow Op (I ⊕ J) O) (r : I → K) :
    (splice f g).rewire r = splice (f.rewire r) (g.rewire (Sum.map r id)) := by
  induction f generalizing K <;>
    simp_all [splice, rewire, rewire_rewire, Sum.elim_comp_map, Sum.comp_elim] <;> rfl

private theorem splice_splice (f : Dataflow Op I J) (g : Dataflow Op (I ⊕ J) K)
    (h : Dataflow Op (I ⊕ K) O) :
    splice (splice f g) h = splice f (splice g (h.rewire (Sum.map Sum.inl id))) := by
  induction f <;> simp_all only [splice, rewire_splice, rewire_rewire, Sum.map_comp_map,
    Function.comp_id, Sum.elim_comp_inl, Sum.map_id_id, rewire_id] <;> rfl

theorem letOp_eq (op : Op A B) (a : A → I) (t : Dataflow Op (I ⊕ B) O) :
    letOp op a t = t.comp ((atom op).rewire a).withInput := by
  have right : (Sum.map a (id : B → B)) ∘ Sum.inr = Sum.inr := rfl
  simp [comp_withInput, atom, rewire, splice, rewire_rewire, right, Sum.elim_comp_map, rewire_id]

theorem expand_id (p : Dataflow Op I O) : p.expand atom = p := by
  induction p <;> simp_all only [expand, ← letOp_eq]

variable (r : ∀ {A B}, Op A B → Dataflow Other A B)

theorem expand_rewire (p : Dataflow Op I O) (a : I → J) :
    (p.rewire a).expand r = (p.expand r).rewire a := by
  induction p generalizing J <;>
    simp_all [expand, rewire, comp_withInput, rewire_splice, rewire_rewire]

theorem expand_comp (g : Dataflow Op J O) (f : Dataflow Op I J) :
    (g.comp f).expand r = (g.expand r).comp (f.expand r) := by
  induction f <;> simp_all only [expand, comp, expand_rewire, comp_assoc]

private theorem expand_splice (f : Dataflow Op I J) (g : Dataflow Op (I ⊕ J) O) :
    (splice f g).expand r = splice (f.expand r) (g.expand r) := by
  induction f <;> simp_all only [expand, splice, expand_rewire, comp_withInput, splice_splice]

theorem expand_withInput (p : Dataflow Op I J) :
    p.withInput.expand r = (p.expand r).withInput := by
  simp only [withInput, expand_splice, expand]

private theorem comp_eq_splice (g : Dataflow Op J O) (f : Dataflow Op I J) :
    g.comp f = splice f (g.rewire Sum.inr) := by
  induction f <;> simp_all only [comp, splice, rewire_rewire] <;> rfl

theorem expand_atom (op : Op A B) : (atom op).expand r = r op := by
  rw [atom, expand, expand, rewire_id, comp_withInput]
  exact (comp_eq_splice (.ret id) (r op)).symm.trans (id_comp _)

theorem expand_expand {Target : Type → Type → Type w}
    (s : ∀ {A B}, Other A B → Dataflow Target A B) (f : Dataflow Op I O) :
    (f.expand r).expand s = f.expand (fun op => (r op).expand s) := by
  induction f <;> simp_all only [expand, expand_comp, expand_withInput, expand_rewire]

theorem comp_ret (p : Dataflow Op I O) (a : I → J) :
    p.comp (.ret a) = p.rewire a := rfl

theorem branch_fin (test : I) (yes no : Dataflow Op I (Fin n)) :
    branch test yes no = .cond test yes no (.ret Sum.inr) := by
  change cond test ((ret id).comp yes) ((ret id).comp no) (.ret Sum.inr) = _
  rw [id_comp, id_comp]

section
theorem cond_eq (b : I) (p q : Dataflow Op I (Fin n)) (t : Dataflow Op (I ⊕ Fin n) O) :
    cond b p q t = t.comp (branch b p q).withInput := by
  simp [branch_fin, comp_withInput, splice, rewire_rewire, Sum.elim_comp_map, rewire_id]

theorem loop_eq (body : Fin n → Dataflow Op (S ⊕ X) (S ⊕ Y)) (a : Batch S n X → I)
    (t : Dataflow Op (I ⊕ Batch S n Y) O) :
    loop body a t = t.comp ((scan body).rewire a).withInput := by
  have right : (Sum.map a (id : Batch S n Y → Batch S n Y)) ∘ Sum.inr = Sum.inr := rfl
  simp [comp_withInput, scan, rewire, splice, rewire_rewire, right, Sum.elim_comp_map, rewire_id]

variable (r : ∀ {A B}, Op A B → Dataflow Other A B)

theorem expand_branch [Numbering O] (b : I) (p q : Dataflow Op I O) :
    (branch b p q).expand r = branch b (p.expand r) (q.expand r) := by
  simp only [branch, expand, expand_comp]

theorem expand_scan (body : Fin n → Dataflow Op (S ⊕ X) (S ⊕ Y)) :
    (scan body).expand r = scan (fun i => (body i).expand r) := rfl

/-- An implementation of the atoms extends in exactly one way if it respects
    wiring, composition, input sharing, choice and structured iteration. -/
theorem expand_unique
    (F : ∀ {I O}, Dataflow Op I O → Dataflow Other I O)
    (onAtom : ∀ {I O} (op : Op I O), F (atom op) = r op)
    (onRet : ∀ {I O} (a : O → I), F (ret a) = ret a)
    (onComp : ∀ {I J O} (g : Dataflow Op J O) (f : Dataflow Op I J),
      F (g.comp f) = (F g).comp (F f))
    (onInput : ∀ {I O} (p : Dataflow Op I O), F p.withInput = (F p).withInput)
    (onBranch : ∀ {I n} (b : I) (p q : Dataflow Op I (Fin n)),
      F (branch b p q) = branch b (F p) (F q))
    (onScan : ∀ {S X Y n} (body : Fin n → Dataflow Op (S ⊕ X) (S ⊕ Y)),
      F (scan body) = scan (fun i => F (body i)))
    (p : Dataflow Op I O) : F p = p.expand r := by
  have wire {I J O} (g : Dataflow Op J O) (a : J → I) :
      F (g.rewire a) = (F g).rewire a := by
    change F (g.comp (ret a)) = _
    rw [onComp, onRet]
    rfl
  induction p with
  | ret => exact onRet _
  | letOp op a t ih =>
    rw [letOp_eq, onComp, onInput, wire, onAtom, ih, expand_comp, expand_withInput,
        expand_rewire, expand_atom]
  | cond b p q t hp hq ih =>
    rw [cond_eq, onComp, onInput, onBranch, hp, hq, ih, expand_comp, expand_withInput,
        expand_branch]
  | loop body a t hb ih =>
    rw [loop_eq, onComp, onInput, wire, onScan, ih, expand_comp, expand_withInput,
        expand_rewire, expand_scan, funext hb]

end

section
variable {V : Type} {m : Type → Type w} [Monad m]
theorem operations_rewire (p : Dataflow Op I O) (a : I → J) :
    (p.rewire a).operations = p.operations := by
  induction p generalizing J <;> simp_all [rewire, operations]

theorem operations_comp (g : Dataflow Op J O) (f : Dataflow Op I J) :
    (g.comp f).operations = f.operations ++ g.operations := by
  induction f <;> simp_all [comp, operations, operations_rewire]

theorem operations_withInput (f : Dataflow Op I O) : f.withInput.operations = f.operations := by
  have aux {I J O} (p : Dataflow Op I J) (q : Dataflow Op (I ⊕ J) O) :
      (splice p q).operations = p.operations ++ q.operations := by
    induction p <;> simp_all [splice, operations, operations_rewire]
  simp [withInput, aux, operations]

theorem operations_expand (r : ∀ {A B}, Op A B → Dataflow Other A B) (f : Dataflow Op I O) :
    (f.expand r).operations = f.operations.flatMap fun a => (r a.2.2).operations := by
  induction f <;> simp_all [expand, operations, operations_comp, operations_withInput,
    operations_rewire, List.flatMap_assoc]

variable (run : ∀ {A B}, Op A B → (A → V) → m (Thunk (B → V)))
  (choose : ∀ {k : Nat}, (Unit → List (Operation Op)) →
    V → (Unit → m (Fin k → V)) → (Unit → m (Fin k → V)) → m (Fin k → V))

theorem foldM_rewire (f : Dataflow Op I O) (a : I → J) (x : J → V) :
    (f.rewire a).foldM run choose x = f.foldM run choose (x ∘ a) := by
  induction f generalizing J <;>
    simp_all only [rewire, foldM, operations_rewire, Sum.elim_comp_map, Function.comp_id] <;> rfl

/-- Fix the primitive and branch handlers. Any evaluator following the
    syntax's four equations agrees on every graph, even for effectful results. -/
theorem foldM_unique
    (F : ∀ {I O}, Dataflow Op I O → (I → V) → m (O → V))
    (retCase : ∀ {I O} (a : O → I) x, F (ret a) x = pure (x ∘ a))
    (letCase : ∀ {A B I O} (op : Op A B) (a : A → I) (t : Dataflow Op (I ⊕ B) O) x,
      F (letOp op a t) x = (do
        let y ← run op (x ∘ a)
        F t (Sum.elim x y.get)))
    (condCase : ∀ {I O k} (b : I) (p q : Dataflow Op I (Fin k)) (t : Dataflow Op (I ⊕ Fin k) O) x,
      F (cond b p q t) x = (do
        let y ← choose (fun _ => p.operations ++ q.operations) (x b) (fun _ => F p x) (fun _ => F q x)
        F t (Sum.elim x y)))
    (loopCase : ∀ {I O S X Y n} (body : Fin n → Dataflow Op (S ⊕ X) (S ⊕ Y))
        (a : Batch S n X → I) (t : Dataflow Op (I ⊕ Batch S n Y) O) x,
      F (loop body a t) x = (do
        let y ← iterateM (fun i => F (body i)) (x ∘ a)
        F t (Sum.elim x y)))
    (f : Dataflow Op I O) (x : I → V) :
    F f x = f.foldM run choose x := by
  induction f with
  | ret => exact retCase _ _
  | letOp _ _ _ ih => simp only [letCase, foldM, ih]
  | cond _ _ _ _ hp hq ih => simp only [condCase, foldM, hp, hq, ih, Thunk.get]
  | loop _ _ _ hb ih =>
    simp only [loopCase, foldM, ih]
    congr 2
    funext i x
    exact hb i x

variable [LawfulMonad m]

theorem foldM_comp (g : Dataflow Op J O) (f : Dataflow Op I J) (x : I → V) :
    (g.comp f).foldM run choose x =
      (f.foldM run choose x >>= g.foldM run choose) := by
  induction f <;> simp_all only [comp, foldM, foldM_rewire, pure_bind, bind_assoc]

theorem foldM_withInput (f : Dataflow Op I J) (x : I → V) :
    f.withInput.foldM run choose x = (do
      let y ← f.foldM run choose x
      pure (Sum.elim x y)) := by
  have aux {I J O} (p : Dataflow Op I J) (q : Dataflow Op (I ⊕ J) O) (x : I → V) :
      (splice p q).foldM run choose x =
      (p.foldM run choose x >>= fun y => q.foldM run choose (Sum.elim x y)) := by
    induction p <;> simp_all only [splice, foldM, foldM_rewire, bind_assoc, pure_bind,
      Sum.comp_elim, Sum.elim_comp_map, Sum.elim_comp_inl, Function.comp_id] <;> rfl
  exact aux f (.ret id) x

omit [LawfulMonad m] in
theorem foldM_atom (op : Op I O) (x : I → V) :
    (atom op).foldM run choose x = (do let y ← run op x; pure y.get) := by
  simp only [atom, foldM, Sum.elim_comp_inr, Function.comp_id]

/-- Implementing each operation suffices, including all effects. If a branch
    handler inspects the arms, give it the inventory after expansion. -/
theorem foldM_expand (r : ∀ {A B}, Other A B → Dataflow Op A B)
    (source : ∀ {A B}, Other A B → (A → V) → m (Thunk (B → V)))
    (step : ∀ {A B} (op : Other A B) x, (r op).foldM run choose x =
      (do let y ← source op x; pure y.get))
    (f : Dataflow Other I O) (x : I → V) :
    (f.expand r).foldM run choose x =
      f.foldM source (fun ops => choose
        (fun _ => (ops ()).flatMap fun a => (r a.2.2).operations)) x := by
  induction f with
  | ret => rfl
  | letOp _ _ _ ih =>
    simp only [expand, foldM_comp, foldM_withInput, foldM_rewire, step, bind_assoc, pure_bind, ih, foldM]
  | cond _ _ _ _ hy hn ih =>
    simp only [expand, foldM, operations_expand, List.flatMap_append, hy, hn, ih]
  | loop _ _ _ hb ih =>
    simp only [expand, foldM, ih]
    congr 2
    funext i x
    exact hb i x

theorem foldM_scan (p : Fin n → Dataflow Op (S ⊕ X) (S ⊕ Y)) (x : Batch S n X → V) :
    (scan p).foldM run choose x = iterateM (fun i => (p i).foldM run choose) x := by
  simp only [scan, foldM]
  simp [Function.comp_def]

theorem foldM_comp_withInput (g : Dataflow Op (I ⊕ J) O) (f : Dataflow Op I J) (x : I → V) :
    (g.comp f.withInput).foldM run choose x = (do
      let y ← f.foldM run choose x
      g.foldM run choose (Sum.elim x y)) := by
  rw [foldM_comp, foldM_withInput, bind_assoc]
  simp only [pure_bind]
end

section
variable {V : Type}
/-- A graph in the three-constructor fragment. -/
def Flat {I O : Type} (p : Dataflow Op I O) : Prop :=
  match p with
  | .ret _ => True
  | .letOp _ _ t => t.Flat
  | .cond _ y n t => y.Flat ∧ n.Flat ∧ t.Flat
  | .loop .. => False

private theorem flat_rewire (f : Dataflow Op I O) (a : I → J) :
    (f.rewire a).Flat ↔ f.Flat := by
  induction f generalizing J <;> simp_all [rewire, Flat]

private theorem flat_comp (g : Dataflow Op J O) (f : Dataflow Op I J) :
    (g.comp f).Flat ↔ f.Flat ∧ g.Flat := by
  induction f <;> simp_all [comp, Flat, flat_rewire, and_assoc]

private theorem flat_withInput (f : Dataflow Op I J) : f.withInput.Flat ↔ f.Flat := by
  have aux {I J O} (p : Dataflow Op I J) (q : Dataflow Op (I ⊕ J) O) :
      (Internal.splice p q).Flat ↔ p.Flat ∧ q.Flat := by
    induction p <;> simp_all [Internal.splice, Flat, flat_rewire, and_assoc]
  simp [withInput, aux, Flat]

private theorem flat_unrollLoop {n : Nat} (p : Fin n → Dataflow Op (S ⊕ X) (S ⊕ Y))
    (h : ∀ i, (p i).Flat) : (unrollLoop p).Flat := by
  induction n with
  | zero => trivial
  | succ n ih =>
    simp only [unrollLoop, flat_comp, flat_withInput, flat_rewire]
    exact ⟨h 0, ih _ (fun i => h i.succ), trivial⟩

theorem flat_unrollLoops (p : Dataflow Op I O) : p.unrollLoops.Flat := by
  induction p <;> simp_all [unrollLoops, Flat, flat_comp, flat_withInput, flat_rewire, flat_unrollLoop]

private theorem operations_unrollLoop {n : Nat} (p : Fin n → Dataflow Op (S ⊕ X) (S ⊕ Y)) :
    (unrollLoop p).operations = (List.finRange n).flatMap (fun i => (p i).operations) := by
  induction n <;> simp_all [unrollLoop, operations_comp, operations_withInput, operations_rewire,
    operations, List.finRange_succ, List.flatMap_map]

theorem operations_unrollLoops (p : Dataflow Op I O) : p.unrollLoops.operations = p.operations := by
  induction p <;> simp_all [unrollLoops, operations, operations_comp, operations_withInput,
    operations_rewire, operations_unrollLoop]

variable {m : Type → Type w} [Monad m] [LawfulMonad m]
  (run : ∀ {A B}, Op A B → (A → V) → m (Thunk (B → V)))
  (choose : ∀ {k : Nat}, (Unit → List (Operation Op)) →
    V → (Unit → m (Fin k → V)) → (Unit → m (Fin k → V)) → m (Fin k → V))

private theorem foldM_unrollLoop {n : Nat} (p : Fin n → Dataflow Op (S ⊕ X) (S ⊕ Y))
    (x : Batch S n X → V) :
    (unrollLoop p).foldM run choose x = iterateM (fun i => (p i).foldM run choose) x := by
  induction n with
  | zero =>
    simp only [unrollLoop, foldM, iterateM]
    congr 1
    funext i
    cases i with
    | inl => rfl
    | inr z => exact Fin.elim0 z.1
  | succ n ih =>
    simp only [unrollLoop, iterateM, foldM_comp, foldM_withInput, foldM_rewire, foldM, ih, bind_assoc, pure_bind]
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

theorem foldM_unrollLoops (p : Dataflow Op I O) (x : I → V) :
    p.unrollLoops.foldM run choose x = p.foldM run choose x := by
  induction p <;> simp_all only [unrollLoops, foldM, foldM_comp, foldM_withInput, foldM_rewire,
    foldM_unrollLoop, operations_unrollLoops, bind_assoc, pure_bind]
  case loop ih _ =>
    congr 2
    funext i y
    exact ih i y

end

section Pure
variable {V : Type}
private theorem bind_id {α β : Type} (x : Id α) (f : α → Id β) : (x >>= f) = f x := rfl
private theorem pure_id {α : Type} (x : α) : (pure x : Id α) = x := rfl

variable (eval : ∀ {A B}, Op A B → (A → V) → Thunk (B → V))
  (choose : ∀ {k : Nat}, (Unit → List (Operation Op)) →
      V → (Unit → Fin k → V) → (Unit → Fin k → V) → (Fin k → V))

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

/-- Every output uses only the corresponding item's inputs. -/
theorem foldM_map (p : Dataflow Op X Y) (n : Nat) (x : Fin n × X → V) (i : Fin n) (y : Y) :
    (p.map n).foldM (m := Id) eval choose x (i,y) = p.foldM (m := Id) eval choose (fun a => x (i,a)) y := by
  simp only [bind_id,pure_id,map,mapIndexed,foldM_comp,foldM_rewire,foldM_scan,foldM,Function.comp_apply,
    Sum.elim_inr,no_carry,id_eq]
  rfl

end Pure

end Verity.Dataflow

namespace Verity.Dataflow
universe u v w
variable {Op : Nat → Type u} {W : Nat → Type → Type} {I J O V : Type}
local notation "D" => Dataflow (Instruction Op W)

theorem mapActions_eq_expand {B : Nat → Type v} (p : D I O) (f : ∀ {n}, Op n → B n) :
    p.mapActions f = p.expand (implement fun a => .atom (.action (f a))) := by
  induction p with
  | letOp op => cases op <;> simp_all only [mapActions, expand, implement, ← letOp_eq]
  | _ => simp_all only [mapActions, expand]

theorem mapActions_step {B : Nat → Type v} {i n} (f : ∀ {m}, Op m → B m)
    (op : Op n) (args : Vector (Fin i) n) (t : D (Fin (i+1)) O) :
    (step op args t).mapActions f = step (f op) args (t.mapActions f) := by
  simp only [step, mapActions_eq_expand, letOp_eq, expand_comp, expand_withInput, expand_rewire,
    expand_atom, implement]

theorem mapActions_ret {B : Nat → Type v} (f : ∀ {m}, Op m → B m) (a : O → I) :
    (ret a : D I O).mapActions f = ret a := rfl

theorem comp_step {i n} (g : D J O) (op : Op n) (args : Vector (Fin i) n) (t : D (Fin (i+1)) J) :
    g.comp (step op args t) = step op args (g.comp t) := by
  simp only [step, comp, rewire_comp]

theorem actions_ret (refs : O → I) : (ret refs : D I O).actions = [] := rfl

theorem actions_action {n} (op : Op n) (a : Fin n → I) (t : D (I ⊕ Unit) O) :
    (letOp (.action op) a t).actions = ⟨n, op⟩ :: t.actions := rfl

theorem actions_cond {k} (b : I) (p q : D I (Fin k)) (t : D (I ⊕ Fin k) O) :
    (cond b p q t).actions = p.actions ++ q.actions ++ t.actions := by
  simp only [actions, operations, List.filterMap_append]

theorem actions_loop {n S X Y} (body : Fin n → D (S ⊕ X) (S ⊕ Y))
    (args : Batch S n X → I) (t : D (I ⊕ Batch S n Y) O) :
    (loop body args t).actions = (List.finRange n).flatMap (fun i => (body i).actions) ++ t.actions := by
  simp only [actions, operations, List.filterMap_append, List.filterMap_flatMap]


theorem actions_rewire (p : D I O) (f : I → J) : (p.rewire f).actions = p.actions := by
  rw [actions, operations_rewire]; rfl

theorem actions_comp (g : D J O) (f : D I J) :
    (g.comp f).actions = f.actions ++ g.actions := by
  simp only [actions, operations_comp, List.filterMap_append]

theorem actions_withInput (f : D I O) : f.withInput.actions = f.actions := by
  rw [actions, operations_withInput]; rfl

theorem actions_implement {Other : Nat → Type v}
    (rule : ∀ {n}, Op n → Dataflow (Instruction Other W) (Fin n) Unit) (g : D I O) :
    (g.expand (implement rule)).actions = g.actions.flatMap fun a => (rule a.2).actions := by
  simp only [actions, operations_expand, List.filterMap_flatMap]
  induction g.operations with
  | nil => rfl
  | cons a t ih =>
    rcases a with ⟨_, _, op⟩
    cases op <;> simp only [List.flatMap_cons, List.filterMap_cons, action?, ih] <;> rfl

section
variable {m : Type → Type w} [Monad m]
  (perform : ∀ {n}, Op n → (Fin n → V) → m V)
  (compute : ∀ {n K}, W n K → (Fin n → V) → m (Thunk (K → V)))
  (select : ∀ {k : Nat}, (Unit → List (Σ n, Op n)) → V →
    (Unit → m (Fin k → V)) → (Unit → m (Fin k → V)) → m (Fin k → V))

theorem foldActions_rewire (p : D I O) (a : I → J) (x : J → V) :
    (p.rewire a).foldActions perform compute select x = p.foldActions perform compute select (x ∘ a) :=
  foldM_rewire _ _ _ _ _

theorem foldActions_ret (r : O → I) (x : I → V) :
    (ret r : D I O).foldActions perform compute select x = pure (x ∘ r) := rfl

theorem foldActions_compute {n K} (f : W n K) (a : Fin n → I) (t : D (I ⊕ K) O) (x : I → V) :
    (letOp (.compute f) a t).foldActions perform compute select x =
      (do let y ← compute f (x ∘ a); t.foldActions perform compute select (Sum.elim x y.get)) := rfl

theorem foldActions_cond {k : Nat} (b : I) (yes no : D I (Fin k)) (t : D (I ⊕ Fin k) O) (x : I → V) :
    (cond b yes no t).foldActions perform compute select x = (do
      let y ← select (fun _ => yes.actions ++ no.actions) (x b)
        (fun _ => yes.foldActions perform compute select x)
        (fun _ => no.foldActions perform compute select x)
      t.foldActions perform compute select (Sum.elim x y)) := by
  simp only [foldActions, foldM, List.filterMap_append, actions, Thunk.get]

theorem foldActions_loop {n S X Y} (body : Fin n → D (S ⊕ X) (S ⊕ Y))
    (args : Batch S n X → I) (t : D (I ⊕ Batch S n Y) O) (x : I → V) :
    (loop body args t).foldActions perform compute select x = (do
      let y ← iterateM (fun i => (body i).foldActions perform compute select) (x ∘ args)
      t.foldActions perform compute select (Sum.elim x y)) := rfl

variable [LawfulMonad m]

theorem foldActions_action {n} (op : Op n) (a : Fin n → I) (t : D (I ⊕ Unit) O) (x : I → V) :
    (letOp (.action op) a t).foldActions perform compute select x = (do
      let y ← perform op (x ∘ a)
      t.foldActions perform compute select (Sum.elim x fun _ => y)) := by
  simp only [foldActions, foldM, dispatch, bind_assoc, pure_bind, Thunk.pure, Thunk.get]

theorem foldActions_comp (g : D J O) (f : D I J) (x : I → V) :
    (g.comp f).foldActions perform compute select x =
      (f.foldActions perform compute select x >>= g.foldActions perform compute select) :=
  foldM_comp _ _ _ _ _

theorem foldActions_comp_withInput (g : D (I ⊕ J) O) (f : D I J) (x : I → V) :
    (g.comp f.withInput).foldActions perform compute select x =
      (f.foldActions perform compute select x >>= fun y => g.foldActions perform compute select (Sum.elim x y)) :=
  foldM_comp_withInput _ _ _ _ _

theorem foldActions_unrollLoops (p : D I O) (x : I → V) :
    p.unrollLoops.foldActions perform compute select x = p.foldActions perform compute select x :=
  foldM_unrollLoops _ _ _ _

end

section Bits
variable (gate : ∀ {n}, Op n → (Fin n → Bool) → Bool)

/-- Value semantics of a Boolean choice. -/
def bits (p : Dataflow (Instruction Op GatesOnly) I O) (x : I → Bool) : O → Bool :=
  p.foldActions (m := Id) gate (fun h => h.elim) (fun _ b t f => if b then t () else f ()) x

/-- A finite numbering changes neither the selected arm nor its named values. -/
theorem bits_branch [n : Numbering O] (test : I) (yes no : Dataflow (Instruction Op GatesOnly) I O)
    (x : I → Bool) :
    (branch test yes no).bits gate x = (if x test then yes else no).bits gate x := by
  funext o
  cases h : x test <;>
    simp only [branch, bits, foldActions_cond, foldActions_comp, foldActions_ret, h,
      Bool.false_eq_true, ↓reduceIte] <;>
    exact congrArg _ (n.name_index o)

/-- Interpret the arms as total circuits with a selector per output.
    Both arms contribute to circuit size. Only values are compared here. -/
theorem mux_values (p : Dataflow (Instruction Op GatesOnly) I O) (x : I → Bool) :
    p.bits gate x = p.foldActions (m := Id) gate (fun h => h.elim)
      (fun _ b t f i => (b && t () i) || (!b && f () i)) x := by
  unfold bits
  congr 1
  funext k _ b t f i
  cases b <;> simp

/-- A caller supplying a length must check its bound and derive these
    bits. Arbitrary independent enables have different semantics. -/
theorem prefix_iterations {width : Nat} (p : Dataflow (Instruction Op GatesOnly) (Fin width) (Fin width))
    (n k : Nat) (ok : k ≤ n) (x : Fin width → Bool) :
    (p.repeatWhen n).bits gate (Sum.elim x fun i => decide (i.val < k)) =
      Nat.repeat (p.bits gate) k x := by
  simp only [bits,foldActions,repeatWhen,foldM_comp,foldM_rewire,foldM_scan,foldM,bind_id,pure_id]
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
      simpa [iterateM,foldM,Thunk.get,bind_id,pure_id,Nat.repeat,Function.comp_def] using
        congrFun (ih 0 (by omega) x) s
    | succ k =>
      funext s
      simpa [iterateM,foldM,Thunk.get,bind_id,pure_id,step,foldM_rewire,Function.comp_def,bits,foldActions] using
        congrFun (ih k (by omega) (p.bits gate x)) s

end Bits
end Verity.Dataflow
