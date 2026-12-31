module

public import constructions.Flock.Plain.Program
public import security.Proofs.Rendezvous

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

/- Evaluate each placed body once while reading the plan. In native code an
   eta-expanded Id computation can otherwise run again at each output bit. -/
set_option autoImplicit false
namespace Constructions.Flock.Plain
open Verity Verity.Dataflow Projection Endpoint
variable {I O : Type}

@[noinline, nospecialize] private def result {m : Type → Type} [Monad m]
    (e : ∀ {X Y}, Op X Y → (X → Bool) → m (Y → Bool))
    (p : Program Op Party I O) (x : I → Bool) : Thunk (m (O → Bool)) :=
  Thunk.pure (p.run e id x)

@[noinline] private def forceResult {W : Type → Type} {A B : Type}
    (op : W A → Thunk (W B)) (x : W A) : W B := (op x).get

def cached (p : Program Op Party I O) (x : I → Bool) :=
  result (m := Id) (forceResult (W := fun i => i → Bool)) p x

private def collect : {I O : Type} → (g : Program Op Party I O) → g.Orders →
    (I → Party) → (I → Bool) → Option ((O → Party) × List (Delivery Party Bool))
  | _, _, .let p args rest, d, src, x => do
    let (mid, before) ← collect p d.1 (src ∘ args) (x ∘ args)
    let y := cached p (x ∘ args)
    let (dst, after) ← collect rest d.2 (Sum.elim src mid) (Sum.elim x y.get)
    return (dst, before ++ after)
  | _, _, g, d, src, x => describe eval id g d src x

private theorem collect_eq (g : Program Op Party I O) (d : g.Orders) (src : I → Party) (x : I → Bool) :
    collect g d src x = describe eval id g d src x := by
  induction g with
  | «let» p args rest hp hr =>
    rw [collect, describe, hp]
    simp only [hr]
    rfl
  | _ => rfl

def traffic [Numbering O] (g : Program Op Party I O) (src : I → Party) (x : I → Bool)
    (dst : O → Party) (orders : g.Orders := by deriveOrders) :=
  let p := expose g orders
  match collect p.1 p.2 src x with
  | none => []
  | some (last,t) => t ++ deliveries last dst (cached g x).get

theorem traffic_eq [Numbering O] (g : Program Op Party I O) (src : I → Party) (x : I → Bool)
    (dst : O → Party) (orders : g.Orders) :
    traffic g src x dst orders = plan eval id g src x (some dst) orders := by
  unfold traffic plan
  simp only [collect_eq]
  split <;> rename_i h <;> rw [h] <;> rfl

end Constructions.Flock.Plain

namespace Constructions.Flock.Plain
open Verity Verity.Dataflow Projection Endpoint
variable {I O : Type} [Numbering O] {src : I → Party} {dst : O → Party}
  {g : Program Op Party I O} {d : g.Orders} {net : Network Op src dst}
  (ok : project? src dst g d = some net)
include ok

/-- Run the actual projected endpoints up to any cut, in sender order.
    The refused bit does not appear in the log. -/
theorem delivered_prefix (x : I → Bool) (k : Nat) (allow : Delivery Party Bool → Bool) :
    let t := (Plain.traffic g src x dst d).take k
    (executePrefix (Projection.start net eval id x) (t.map Delivery.src) allow).1 =
      t.takeWhile allow := by
  intro t
  have legal : (executePrefix (Projection.start net eval id x) (t.map Delivery.src)).1 = t := by
    apply (project_prefix_iff eval id ok x t (fun _ => true)).mpr
    unfold t
    rw [traffic_eq]
    exact ⟨fun _ _ => rfl,fun _ => List.IsPrefix.filter _ (List.take_prefix _ _)⟩
  let s := Projection.start net eval id x
  let sched := t.map Delivery.src
  have ran : execute s sched = some (t, (executePrefix s sched).2) := by
    unfold execute
    dsimp only
    have len : (executePrefix s sched).1.length = sched.length := by
      rw [show (executePrefix s sched).1 = t from legal, List.length_map]
    rw [ite_eq_left len]
    exact congrArg some (Prod.ext legal rfl)
  exact executePrefix_takeWhile ran allow

theorem complete (x : I → Bool) :
    let t := Plain.traffic g src x dst d
    execute (Projection.start net eval id x) (t.map Delivery.src) =
      some (t, fun l => .done (localValues dst (cached g x).get l)) := by
  intro t
  apply (project_execute_iff eval id ok x t _).mpr
  unfold t
  rw [traffic_eq]
  exact ⟨fun _ => rfl,rfl⟩
end Constructions.Flock.Plain
