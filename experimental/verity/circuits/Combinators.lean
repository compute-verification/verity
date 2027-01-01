module

public import verity.circuits.Notation

/-! Wiring, evaluation and array operations on finite circuits. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Circuit.Program
open Shape
variable {Op : Nat → Type} [GateCodec Op] {I O X Y S : Shape} {V : Type}
  {eval : ∀ {n}, Op n → (Fin n → V) → V} {test : V → Bool}

theorem run_graph (p : Program Op I O) :
    p.graph.run (m := Id) (interpret @eval) test = p.run @eval test := rfl

/-- Values presented to a call by its input wiring. -/
def feed (w : Wiring I O) (x : I.Pos → V) : O.Pos → V := x ∘ w.get

theorem run_prim {n : Nat} (g : Op n) (x : Fin n → V) :
    (prim g).run @eval test x = fun _ => eval g x := by
  unfold run
  rw [graph_prim]
  rfl

theorem run_ret (w : Wiring I O) (x : I.Pos → V) :
    (ret w).run @eval test x = feed w x := by
  unfold run
  rw [graph_ret]
  rfl

theorem run_let (p : Program Op X Y) (w : Wiring I X) (q : Program Op (.sum I Y) O) (x : I.Pos → V) :
    (Program.let p w q).run @eval test x =
      q.run @eval test (Sum.elim x (p.run @eval test (feed w x))) := by
  unfold run
  rw [graph_let]
  rfl

theorem run_branch (i : I.Pos) (yes no : Program Op I O) (x : I.Pos → V) :
    (branch i yes no).run @eval test x =
      if test (x i) then yes.run @eval test x else no.run @eval test x := by
  unfold run
  rw [graph_branch]
  rfl

theorem inputs_pair {A B : Shape} (x : I.Pos → V) (a : Wiring I A) (b : Wiring I B) :
    feed (a.append b) x = Sum.elim (feed a x) (feed b x) := by
  unfold feed
  funext i
  cases i
  · erw [Function.comp_apply, Wiring.get_append_left]; rfl
  · erw [Function.comp_apply, Wiring.get_append_right]; rfl

theorem inputs_left (x : (I.sum Y).Pos → V) (w : Wiring I X) :
    feed (w.left Y) x = feed w (fun i => x (.inl i)) := by
  unfold feed
  funext i
  erw [Function.comp_apply, Wiring.get_left]; rfl

theorem inputs_right (x : (I.sum Y).Pos → V) (w : Wiring Y X) :
    feed (w.right I) x = feed w (fun i => x (.inr i)) := by
  unfold feed
  funext i
  erw [Function.comp_apply, Wiring.get_right]; rfl

theorem inputs_id (x : I.Pos → V) : feed (Wiring.id I) x = x := by
  unfold feed
  funext i
  simp

def parallel (p : Program Op I O) (q : Program Op X Y) : Program Op (I.sum X) (O.sum Y) :=
  program (a,b) do
    let u ← p a
    let v ← q b
    return (u,v)

theorem run_parallel (p : Program Op I O) (q : Program Op X Y) (x : I.Pos → V) (y : X.Pos → V) :
    (p.parallel q).run @eval test (Sum.elim x y) = Sum.elim (p.run @eval test x) (q.run @eval test y) := by
  simp only [parallel, run_let, run_ret, inputs_pair, inputs_left, inputs_right, inputs_id,
    Sum.elim_inl, Sum.elim_inr]

theorem run_annotate (k : Nat) (p : Program Op I O) :
    (annotate k p).run @eval test = p.run @eval test := by
  unfold run
  rw [graph_annotate]
  rfl

/-- Prove one call from its value law. Annotations leave values unchanged.
    Delivery and projection proofs must still account for placement. -/
theorem run_call {p body : Program Op X Y} {w : Wiring I X} {q : Program Op (.sum I Y) O}
    {state : I.Pos → V} {x : X.Pos → V} {y : Y.Pos → V} {out : O.Pos → V}
    (call : body.run @eval test x = y)
    (next : q.run @eval test (Sum.elim state y) = out)
    (wires : feed w state = x := by
      simp only [Verity.Circuit.Program.inputs_pair, Verity.Circuit.Program.inputs_left,
        Verity.Circuit.Program.inputs_right, Verity.Circuit.Program.inputs_id, Sum.elim_inl, Sum.elim_inr]
      all_goals rfl)
    (same : p.run @eval test = body.run @eval test := by
      try simp only [Verity.Circuit.Program.run_annotate]
      all_goals rfl) :
    (Program.let p w q).run @eval test state = out := by
  rw [run_let, wires, same, call]
  exact next

theorem run_seq (p : Program Op I X) (q : Program Op X O) (x : I.Pos → V) :
    (p ≫ q).run @eval test x = q.run @eval test (p.run @eval test x) := by
  unfold run
  rw [graph_seq]
  rfl

theorem run_scan (n : Nat) (p : Program Op (.sum S X) (.sum S Y)) (x : (batch n S X).Pos → V) :
    (scan n p).run @eval test x =
      Dataflow.iterateM (n := n) (m := Id) (fun _ => p.run @eval test) x := by
  unfold run
  rw [graph_scan]
  rfl

/-- If the carry is unchanged, each output depends only on that item and the initial carry. -/
theorem run_scan_fixed (p : Program Op (.sum S X) (.sum S Y))
    (keep : ∀ x s, p.run @eval test x (.inl s) = x (.inl s))
    (n : Nat) (x : (batch n S X).Pos → V) (i : Fin n) (j : Y.Pos) :
    (scan n p).run @eval test x (.inr (i,j)) =
      p.run @eval test (Sum.elim (fun k => x (.inl k)) (fun k => x (.inr (i,k)))) (.inr j) := by
  rw [run_scan]
  exact Dataflow.iterateM_fixed _ keep n x i j

/-- The carry of a scan simulates a left fold. The state can occupy any
number of wires, and its representation need only be preserved by each step. -/
theorem run_scan_foldl {A B : Type} (p : Program Op (S.sum X) (S.sum Y))
    (state : A → S.Pos → V) (item : B → X.Pos → V) (step : A → B → A)
    (body : ∀ s b, p.run @eval test (Sum.elim (state s) (item b)) ∘ Sum.inl = state (step s b))
    (bs : List B) (s : A) :
    (scan bs.length p).run @eval test
      (Sum.elim (state s) fun (i,j) => item (bs.get i) j) ∘ Sum.inl =
        state (bs.foldl step s) := by
  induction bs generalizing s with
  | nil => rfl
  | cons b bs ih =>
    let next := p.run @eval test (Sum.elim (state s) (item b)) ∘ Sum.inl
    change (scan bs.length p).run @eval test
      (Sum.elim next fun (i,j) => item (bs.get i) j) ∘ Sum.inl = _
    unfold next
    rw [body]
    exact ih _

/-- Run a reduction in the order of a right fold. -/
def reverseInputs (n : Nat) (s : S.Pos → V) (f : Nat → X.Pos → V) :
    (batch n S X).Pos → V :=
  Sum.elim s fun (i,j) => f (n - (i.val + 1)) j

/-- A right fold on any one carry wire. Other wires can evolve independently. -/
theorem run_scan_foldr (p : Program Op (S.sum X) (S.sum Y)) (f : Nat → X.Pos → V)
    (n : Nat) (s : S.Pos → V) (j : S.Pos) (combine : Nat → V → V)
    (step : ∀ (v : S.Pos → V) i,
      p.run @eval test (Sum.elim v (f i)) (.inl j) = combine i (v j)) :
    (scan n p).run @eval test (reverseInputs (S := S) (X := X) n s f) (.inl j) =
      (List.range n).foldr combine (s j) := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih =>
    let first := p.run @eval test (Sum.elim s (f n))
    rw [List.range_succ, List.foldr_append, List.foldr_cons, List.foldr_nil, ← step s n]
    let u := reverseInputs (S := S) (X := X) (n+1) s f
    let a := Sum.elim (fun k => u (.inl k)) (fun k => u (.inr (0,k)))
    let t : (batch n S X).Pos → V :=
      Sum.elim (fun k => p.run @eval test a (.inl k)) (fun v => u (.inr (v.1.succ,v.2)))
    change (scan n p).run @eval test t (.inl j) = _
    have ht : t = reverseInputs (S := S) (X := X) n (fun k => first (.inl k)) f := by
      funext i
      cases i <;> simp [t, a, u, reverseInputs, first, Nat.succ_sub_succ_eq_sub]
    rw [ht]
    exact ih (fun k => first (.inl k))

/-- Present two named scalar wires to a gate in left-to-right order. -/
def binary (g : Op 2) : Program Op (sum (axis 1) (axis 1)) (axis 1) :=
  .ret (.ofFn fun i : Fin 2 => if i == 0 then .inl 0 else .inr 0) ≫ .prim g

section
open Verity.Dataflow (iterateM)
variable {R : Shape}

/-- The body reads a parameter, state and one item. It can only return state and output. -/
def scanWith (p : Program Op (R.sum (S.sum X)) (S.sum Y)) (n : Nat) :
    Program Op (R.sum (batch n S X)) (batch n S Y) :=
  program (shared, state, xs) do
    let ((unused, last), ys) ← scan n step ((shared, state), xs)
    return (last, ys)
where
  step : Program Op ((R.sum S).sum X) ((R.sum S).sum Y) :=
    program ((shared, state), x) do
      let (next, y) ← p (shared, state, x)
      return ((shared, next), y)

private theorem scanWith.step_eq (p : Program Op (R.sum (S.sum X)) (S.sum Y))
    (r : R.Pos → V) (s : S.Pos → V) (x : X.Pos → V) :
    (scanWith.step p).run @eval test (Sum.elim (Sum.elim r s) x) =
      let y := p.run @eval test (Sum.elim r (Sum.elim s x))
      Sum.elim (Sum.elim r (fun a => y (.inl a))) (fun b => y (.inr b)) := by
  simp only [scanWith.step, run_let, run_ret, inputs_pair, inputs_left, inputs_right, inputs_id,
    Sum.elim_inl, Sum.elim_inr]

/-- For every iteration count, execution agrees with closing over the original r. -/
theorem run_scanWith (p : Program Op (R.sum (S.sum X)) (S.sum Y))
    (n : Nat) (r : R.Pos → V) (x : (batch n S X).Pos → V) :
    (p.scanWith n).run @eval test (Sum.elim r x) =
      iterateM (m := Id) (n := n) (S := S.Pos) (X := X.Pos) (Y := Y.Pos)
        (fun _ t => p.run @eval test (Sum.elim r t)) x := by
  unfold scanWith
  erw [run_let, run_ret, run_scan]
  unfold batch
  simp -index only [inputs_pair, inputs_left, inputs_right, inputs_id, Sum.elim_inr]
  induction n with
  | zero =>
    funext j
    cases j with
    | inl => rfl
    | inr i => exact Fin.elim0 i.1
  | succ n ih =>
    simp only [iterateM, pure, bind]
    erw [scanWith.step_eq]
    let y := p.run @eval test (Sum.elim r (Sum.elim (fun a => x (.inl a)) (fun b => x (.inr (0,b)))))
    let t : (batch n S X).Pos → V :=
      Sum.elim (fun a => y (.inl a)) fun (i,b) => x (.inr (i.succ,b))
    have h := ih t
    funext j
    cases j with
    | inl a => exact congrFun h (.inl a)
    | inr z =>
      rcases z with ⟨i,b⟩
      cases i using Fin.cases with
      | zero => rfl
      | succ i => exact congrFun h (.inr (i,b))

end

/-- Reuse one bundle across the whole array. Feeding the shared wires back
    unchanged avoids listing a copy of them for each occurrence. -/
def mapWith (p : Program Op (.sum S X) Y) (n : Nat) :
    Program Op (batch n S X) (.prod (.axis n) Y) :=
  let step : Program Op (.sum S X) (.sum S Y) :=
    program (shared, x) do
      let y ← p (shared, x)
      return (shared, y)
  .scan n step ≫ .ret (.right _ (.id _))

theorem run_mapWith (p : Program Op (.sum S X) Y) (n : Nat)
    (x : (batch n S X).Pos → V) (i : Fin n) (j : Y.Pos) :
    (p.mapWith n).run @eval test x (i,j) =
      p.run @eval test (Sum.elim (fun s => x (.inl s)) (fun a => x (.inr (i,a)))) j := by
  unfold mapWith
  erw [run_seq, run_ret]
  unfold feed
  erw [Function.comp_apply, Wiring.get_right, Wiring.get_id]
  erw [run_scan_fixed _ (by
    intro v b
    rw [run_let, run_ret]
    simp only [inputs_pair, inputs_left, inputs_id, Sum.elim_inl])]
  rw [run_let, run_ret]
  simp only [inputs_pair, inputs_left, inputs_right, inputs_id, Sum.elim_inl, Sum.elim_inr]

/-- A uniform map has an empty shared bundle. -/
def map (p : Program Op X Y) (n : Nat) : Program Op (.prod (.axis n) X) (.prod (.axis n) Y) :=
  let step : Program Op (.sum (.axis 0) X) Y := .ret (.right _ (.id X)) ≫ p
  .ret (.append (.ofFn fun i => Fin.elim0 i) (.id _)) ≫ step.mapWith n

theorem run_map (p : Program Op X Y) (n : Nat) (x : (.prod (.axis n) X : Shape).Pos → V)
    (i : Fin n) (j : Y.Pos) :
    (p.map n).run @eval test x (i,j) = p.run @eval test (fun a => x (i,a)) j := by
  simp only [map]
  erw [run_seq, run_mapWith, run_seq, run_ret, run_ret]
  simp only [inputs_pair, inputs_right, inputs_id, Sum.elim_inr]

/-- Reinterpret an outer coordinate without changing the position in its record. -/
private theorem reshape_outer {a b : Shape} (k : Shape) (h : (a.prod k).width = (b.prod k).width)
    (i : a.Pos) (j : b.Pos) (e : (a.order.index i).val = (b.order.index j).val) (t : k.Pos) :
    (Wiring.reshape (a.prod k) (b.prod k) h).get (j,t) = (i,t) := by
  let o := (a.prod k).order
  refine (o.name_index _).symm.trans ((congrArg o.name (Fin.ext ?_)).trans (o.name_index _))
  rw [Wiring.index_reshape]
  change k.width * (b.order.index j).val + _ = k.width * (a.order.index i).val + _
  rw [e]

/-- Apply the same source map to whole records. A record may contain
    fields of different widths, such as a flag and a 32-bit word. -/
def bundles (w : Wiring I O) (k : Shape) : Program Op (I.prod k) (O.prod k) :=
  .ret (.transpose I k) ≫
  .ret (.reshape _ ((axis k.width).prod I) (by simp)) ≫
  (Program.ret w).map k.width ≫
  .ret (.reshape _ (k.prod O) (by simp)) ≫
  .ret (.transpose k O)

theorem run_bundles (w : Wiring I O) (k : Shape) (x : I.Pos × k.Pos → V)
    (j : O.Pos) (b : k.Pos) :
    (bundles (Op := Op) w k).run @eval test x (j,b) = x (w.get j,b) := by
  unfold bundles
  simp only [run_seq, run_ret, feed, Function.comp_apply]
  erw [Wiring.get_transpose, reshape_outer (a := axis k.width) (b := k) O _ (k.order.index b) b rfl, run_map, run_ret]
  simp only [feed, Function.comp_apply]
  erw [reshape_outer (a := k) (b := axis k.width) I _ b (k.order.index b) rfl, Wiring.get_transpose]


/-- Run the second check on the same input only if the first succeeds. -/
def guardThen (p q : Program Op I (axis 1)) : Program Op I (axis 1) :=
  .let p (.id _) (.branch (.inr 0) (.ret (.left _ (.id _)) ≫ q) (.ret (.right _ (.id _))))

theorem run_guardThen (p q : Program Op I (axis 1)) (x : I.Pos → V) :
    test ((p.guardThen q).run @eval test x 0) =
      (test (p.run @eval test x 0) && test (q.run @eval test x 0)) := by
  simp only [guardThen, run_let, inputs_id, run_branch, Sum.elim_inr]
  by_cases ok : test (p.run @eval test x 0) = true <;>
    simp [ok, run_seq, run_ret, inputs_left, inputs_right, inputs_id]

end Verity.Circuit.Program
