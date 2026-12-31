module

public import verity.circuits.Structured
public import security.Proofs.Dataflow

/-! Evaluation rules for the finite programs used by the local computations. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Circuit.Program
open Shape
variable {Op : Nat → Type} [GateCodec Op] {I O X Y S : Shape} {V : Type}
  {eval : ∀ {n}, Op n → (Fin n → V) → V} {test : V → Bool}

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

theorem run_call {p : Program Op X Y} {w : Wiring I X} {q : Program Op (.sum I Y) O}
    {state : I.Pos → V} {x : X.Pos → V} {y : Y.Pos → V} {out : O.Pos → V}
    (call : p.run @eval test x = y)
    (next : q.run @eval test (Sum.elim state y) = out)
    (wires : feed w state = x := by
      simp only [Verity.Circuit.Program.inputs_pair, Verity.Circuit.Program.inputs_left,
        Verity.Circuit.Program.inputs_right, Verity.Circuit.Program.inputs_id, Sum.elim_inl, Sum.elim_inr]
      all_goals rfl) :
    (Program.let p w q).run @eval test state = out := by
  rw [run_let, wires, call]
  exact next

theorem run_seq (p : Program Op I X) (q : Program Op X O) (x : I.Pos → V) :
    (p ≫ q).run @eval test x = q.run @eval test (p.run @eval test x) := by
  unfold run
  rw [graph_seq]
  rfl

theorem run_annotate (k : Nat) (p : Program Op I O) :
    (annotate k p).run @eval test = p.run @eval test := by
  unfold run
  rw [graph_annotate]
  rfl

theorem run_scan (n : Nat) (p : Program Op (.sum S X) (.sum S Y)) (x : (batch n S X).Pos → V) :
    (scan n p).run @eval test x =
      Dataflow.iterateM (n := n) (m := Id) (fun _ => p.run @eval test) x := by
  unfold run
  rw [graph_scan]
  rfl

/-- Present two named scalar wires to a gate in left-to-right order. -/
def binary (g : Op 2) : Program Op (sum (axis 1) (axis 1)) (axis 1) :=
  .ret (.ofFn fun i : Fin 2 => if i == 0 then .inl 0 else .inr 0) ≫ .prim g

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
  erw [run_seq, run_ret, run_scan]
  unfold feed
  erw [Function.comp_apply, Wiring.get_right, Wiring.get_id]
  erw [Dataflow.Program.iterateM_fixed _ (by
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

end Verity.Circuit.Program
