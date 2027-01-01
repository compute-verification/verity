module

public import Proofs.Constructions.FlockTyped.TableProgram
public import Proofs.Constructions.FlockTyped.CapProgram

/-! Authentication from the cap message, the fold messages and the final reply. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Rounds Constructions.FlockTyped.Frame

variable {n : Nat}

def readCaps {α β : Type} (initial first later : α → Option β)
    (root : α) (folds : List α) : Option (List β) := do
  let cap ← initial root
  match folds with
  | [] => return [cap]
  | m :: ms =>
    let next ← first m
    return cap :: next :: (← ms.mapM later)

private theorem bind_rel {A B C D : Type} {R : A → B → Prop} {S : C → D → Prop}
    {x : Option A} {y : Option B} {f : A → Option C} {g : B → Option D}
    (h : Option.Rel R x y) (k : ∀ a b, R a b → Option.Rel S (f a) (g b)) :
    Option.Rel S (x.bind f) (y.bind g) := by
  cases h with
  | none => exact .none
  | some p => exact k _ _ p

private theorem readCaps_rel {α β A B : Type} {R : A → B → Prop}
    (encode : α → β) {f g h : β → Option A} {u v w : α → Option B}
    (root : α) (folds : List α)
    (initial : Option.Rel R (f (encode root)) (u root))
    (first : ∀ x ∈ folds, Option.Rel R (g (encode x)) (v x))
    (later : ∀ x ∈ folds, Option.Rel R (h (encode x)) (w x)) :
    Option.Rel (List.Forall₂ R) (readCaps f g h (encode root) (folds.map encode))
      (readCaps u v w root folds) := by
  have more (xs : List α) (ok : ∀ x ∈ xs, Option.Rel R (h (encode x)) (w x)) :
      Option.Rel (List.Forall₂ R) ((xs.map encode).mapM h) (xs.mapM w) := by
    induction xs with
    | nil => exact .some .nil
    | cons x xs ih =>
      simp only [List.map_cons, List.mapM_cons]
      refine bind_rel (ok x (List.mem_cons_self ..)) fun _ _ hx => ?_
      refine bind_rel (ih (fun y hy => ok y (List.mem_cons_of_mem x hy))) fun _ _ ht => ?_
      exact .some (.cons hx ht)
  unfold readCaps
  refine bind_rel initial fun _ _ hr => ?_
  cases folds with
  | nil => exact .some (.cons hr .nil)
  | cons x xs =>
    simp only [List.map_cons]
    refine bind_rel (first x (List.mem_cons_self ..)) fun _ _ hx => ?_
    refine bind_rel (more xs (fun y hy => later y (List.mem_cons_of_mem x hy))) fun _ _ ht => ?_
    exact .some (.cons hr (.cons hx ht))

local notation "num" => Format.number numberCodec 128
local notation "digests" => Format.fixedList digestCodec 512

def capWires (n : Nat) (masked : Bool) :=
  readCaps (capResult (n := n) (readCap n)) (capResult (n := n) (readFoldCap n masked))
    (capResult (n := n) (readFoldCap n false))

def capValues (masked : Bool) :=
  let later := fun m => ((((num).said.list.pair digests).codec.decode m).map Prod.snd)
  let first := fun m => ((((num).said.list.pair ((num).wide.pair ((num).wide.list.pair
    ((num).said.pair digests)))).codec.decode m).map fun z => z.2.2.2.2)
  readCaps (digests).codec.decode (if masked then first else later) later

theorem capWires_eq (masked : Bool) (root : Message) (folds : List Message)
    (hr : root.length ≤ n) (hf : ∀ m ∈ folds, m.length ≤ n) :
    Option.Rel (List.Forall₂ (SameCap (n := n)))
      (capWires n masked (delivered n root) (folds.map (delivered n))) (capValues masked root folds) := by
  unfold capWires capValues
  rw [show capResult (n := n) (readCap n) = finalBlock n 512 from funext readCap_eq,
    funext (readFoldCap_eq (n := n) masked), funext (readFoldCap_eq (n := n) false)]
  refine readCaps_rel (delivered n) root folds (initialCap_eq root hr) ?_ ?_
  · intro x hx
    cases masked with
    | false => exact foldCap_eq x (hf x hx)
    | true => exact firstMaskedCap_eq x (hf x hx)
  · exact fun x hx => foldCap_eq x (hf x hx)

def capMessages (n : Nat) (masked : Bool) (root : (buffer n).Pos → Bool)
    (folds : List ((buffer n).Pos → Bool)) : List (CapMessage n) :=
  (readCap n,root) :: match folds with
    | [] => []
    | x :: xs => (readFoldCap n masked,x) :: xs.map fun m => (readFoldCap n false,m)

theorem parseCaps_eq (masked : Bool) (root : (buffer n).Pos → Bool)
    (folds : List ((buffer n).Pos → Bool)) :
    parseCaps (capMessages n masked root folds) = capWires n masked root folds := by
  cases folds <;> simp only [capMessages, parseCaps, List.mapM_cons, List.mapM_nil,
    List.mapM_map, Function.comp_def, capWires, readCaps, bind_assoc, pure_bind]

def tableWidth (masked : Bool) : Nat → Level → Nat :=
  if masked then (fun (l : Nat) (lv : Level) => 2^lv.lanes + if l = 0 then extraLanes else 0)
  else fun _ lv => 2^lv.lanes

def authenticateTables (n : Nat) (masked : Bool) (sch : List Level) (pos : List (List Nat))
    (root : (buffer n).Pos → Bool) (folds : List ((buffer n).Pos → Bool))
    (reply : (buffer n).Pos → Bool) : Bool :=
  tableDecision masked (tableWidth masked) (capMessages n masked root folds) (sch.zip pos) reply

theorem authenticateTables_eq (masked : Bool) (sch : List Level) (pos : List (List Nat))
    (root : Message) (folds : List Message) (reply : Message)
    (hr : root.length ≤ n) (hf : ∀ m ∈ folds, m.length ≤ n) (ht : reply.length ≤ n) :
    authenticateTables n masked sch pos (delivered n root) (folds.map (delivered n))
      (delivered n reply) =
    (capValues masked root folds).any fun roots =>
      let levels := sch.zip (roots.zip pos)
      if masked then
        ((Format.maskedReply numberCodec 128 digestCodec 512).codec.decode reply).any fun o =>
          opened sizedNode sizedLeaf 1536
            (fun l lv => 2^lv.lanes + if l = 0 then extraLanes else 0) levels o.table
      else
        ((Format.queries digestCodec 512).codec.decode reply).any fun o =>
          opened sizedNode sizedLeaf 1536 (fun _ lv => 2^lv.lanes) levels o := by
  have same := capWires_eq masked root folds hr hf
  unfold authenticateTables
  rw [tableDecision_eq _ _ _ sch pos reply ht, parseCaps_eq]
  generalize capWires n masked (delivered n root) (folds.map (delivered n)) = x at same ⊢
  generalize capValues masked root folds = y at same ⊢
  cases same with
  | none => rfl
  | some caps =>
    have levels := SameLevel.zip caps sch pos
    cases masked with
    | false =>
      simp only [tableWidth, Bool.false_eq_true, ↓reduceIte, Option.any_some]
      exact plainLevels_eq (fun _ lv => 2^lv.lanes) _ _ levels reply ht
    | true =>
      simp only [tableWidth, ↓reduceIte, Option.any_some]
      exact maskedLevels_eq (fun l lv => 2^lv.lanes + if l = 0 then extraLanes else 0)
        _ _ levels reply ht

end Constructions.FlockTyped.Deployed
