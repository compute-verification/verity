module

public import verity.circuits.Index
public import security.Proofs.Foundations

/-! Compare direct gate recording with the compact structural index. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Dataflow
open Verity.Dataflow.Program
open CircuitIndex (Basis Wire Unsupported)
variable {Tag : Type} {Op : Nat → Type}
variable (eval : ∀ {n}, Op n → (Fin n → Bool) → Bool)
local infixr:25 " ⟶ " => Program (Basis Op) Tag
variable {I J O S X Y : Type}

/-- Sequence the evaluations. Capture each bit once before exposing its wire. -/
def Program.evalBits (p : I ⟶ O) (input : I → Bool) : O → Bool :=
  (p.run (m := StateM Unit) (fun op x => match op with
    | .action g => fun s =>
      let b := eval g x
      (fun _ => b, s)
    | .compute f => nomatch f) id input ()).1

theorem evalBits_comp (p : I ⟶ J) (q : J ⟶ O) (x : I → Bool) :
    evalBits @eval (p ≫ q) x = evalBits @eval q (evalBits @eval p x) := by
  unfold evalBits
  rw [run_seq]
  rfl

theorem evalBits_zero (step : (S ⊕ X) ⟶ S) (x : S → Bool) (w : Fin 0 × X → Bool) :
    evalBits @eval (fold 0 step) (Sum.elim x w) = x := by
  unfold evalBits
  rw [run_fold_zero]
  rfl

theorem evalBits_succ (step : (S ⊕ X) ⟶ S) (n : Nat) (x : S → Bool)
    (w : Fin (n+1) × X → Bool) :
    evalBits @eval (fold (n+1) step) (Sum.elim x w) =
    evalBits @eval (fold n step) (Sum.elim (evalBits @eval step (Sum.elim x (fun i => w (0,i))))
      (fun j => w (j.1.succ,j.2))) := by
  unfold evalBits
  rw [run_fold_succ]
  rfl

/-- Record each operation with all its operands in order.
    The array position is also the number of the resulting gate. -/
abbrev GateInputs (Op : Nat → Type) (I : Type) := Array (Application Op (Wire I))

def record {A B : Type} (op : Basis Op A B)
    (x : A → Wire I × Bool) : StateM (GateInputs Op I) (B → Wire I × Bool) :=
  match op with
  | .action g => do
    let t ← get
    let bit := eval g (Prod.snd ∘ x)
    set (t.push ⟨_,g,Prod.fst ∘ x⟩)
    return fun _ => (.inr t.size, bit)
  | .compute f => nomatch f

def recordGates (p : I ⟶ O) (x : I → Bool) :=
  (p.run (record @eval) Prod.snd (fun i => (.inl i, x i))).run #[]

theorem Application.map_id : Application.map (Op := Op) (id : I → I) = id := rfl

namespace CircuitIndex

variable {A B : Type}

/-- Resolve local inputs in the caller and fresh gate numbers after the prefix. -/
private def resolve (x : I → Wire J × Bool) (base : Nat) : Wire I → Wire J :=
  Sum.elim (Prod.fst ∘ x) fun g => .inr (base + g)

/-- Run a fragment with arbitrary names on its inputs. Later fragments
    may see both original inputs and earlier computed wires. -/
private def Correct (l : CircuitIndex Op I O Tag) (p : I ⟶ O) : Prop :=
  ∀ (eval : ∀ {n}, Op n → (Fin n → Bool) → Bool) {J : Type} (x : I → Wire J × Bool) (t : GateInputs Op J),
    let r := p.run (record @eval) Prod.snd x t
    let f := resolve x t.size
    (∀ i, r.1 i = (f (l.output i), evalBits @eval p (Prod.snd ∘ x) i)) ∧
    r.2.toList = t.toList ++ l.gates.toList.map (Application.map f)

private theorem Correct.scope {p : I ⟶ O} {l : CircuitIndex Op I O Tag} (h : l.Correct p)
    (slot : Option Nat) : (l.scope slot).Correct p := by
  cases slot <;> exact h

private theorem Correct.link {p : A ⟶ B} {q : (I ⊕ B) ⟶ O} {l : CircuitIndex Op A B Tag} {r : CircuitIndex Op (I ⊕ B) O Tag}
    (hp : l.Correct p) (hq : r.Correct q) (args : A → I) (slot : Nat) :
    (l.link args slot r).Correct (.let p args q) := by
  intro eval J x t
  let first := p.run (record @eval) Prod.snd (x ∘ args) t
  obtain ⟨out, log⟩ := hp @eval (x ∘ args) t
  obtain ⟨out', log'⟩ := hq @eval (Sum.elim x first.1) first.2
  let here : Wire A → Wire I := Sum.map args id
  let later := l.after here
  have left (w) : resolve (x ∘ args) t.size w = resolve x t.size (here w) := by
    cases w <;> rfl
  have right (w) : resolve (Sum.elim x first.1) first.2.size w = resolve x t.size (later w) := by
    rcases w with (i|b)|g
    · rfl
    · exact (congrArg Prod.fst (out b)).trans (left _)
    · have size := congrArg List.length log
      simp only [Array.length_toList, List.length_append, List.length_map, Family.toList,
        List.length_ofFn] at size
      change Sum.inr (first.2.size + g) = (Sum.inr (t.size + (l.gates.count + g)) : Wire J)
      rw [← Nat.add_assoc, show first.2.size = _ from size]
  constructor
  · intro i
    refine (out' i).trans (Prod.ext (right _) ?_)
    have val : Prod.snd ∘ Sum.elim x first.1 =
        Sum.elim (Prod.snd ∘ x) (evalBits @eval p (Prod.snd ∘ (x ∘ args))) := by
      funext z
      cases z with
      | inl => rfl
      | inr b => exact congrArg Prod.snd (out b)
    dsimp only
    rw [val]
    rfl
  · refine log'.trans ?_
    change first.2.toList = _ at log
    simp only [log, CircuitIndex.link, Family.toList_append, Family.toList_map, List.map_append,
      List.append_assoc, List.map_map, Application.map_comp, funext left, funext right]
    rfl

/-- The input of a scan's tail contains the first result. Following
    a forwarded carry backward in the index must reach that same wire. -/
private theorem Correct.scan {p : (S ⊕ X) ⟶ (S ⊕ Y)} {l : CircuitIndex Op (S ⊕ X) (S ⊕ Y) Tag}
    (hp : l.Correct p) (n : Nat) : (l.scan n).Correct (.scan n p) := by
  induction n with
  | zero =>
    intro eval J x t
    constructor
    · rintro (s|⟨i,y⟩)
      · rfl
      · exact Fin.elim0 i
    · change t.toList = t.toList ++ _
      rw [show (l.scan 0).gates.toList = [] from List.eq_nil_of_length_eq_zero
        ((List.length_ofFn).trans (Nat.zero_mul _))]
      simp
  | succ n ih =>
    intro eval J x t
    let a : S ⊕ X → Wire J × Bool := Sum.elim (fun s => x (.inl s)) (fun i => x (.inr (0,i)))
    let first := p.run (record @eval) Prod.snd a t
    let b : Batch S n X → Wire J × Bool :=
      Sum.elim (fun s => first.1 (.inl s)) (fun (i,j) => x (.inr (i.succ,j)))
    obtain ⟨out, log⟩ := hp @eval a t
    obtain ⟨out', log'⟩ := ih @eval b first.2
    change first.2.toList = _ at log
    have size : first.2.size = t.size + l.gates.count := by
      simpa only [Array.length_toList, List.length_append, List.length_map, Family.toList,
        List.length_ofFn] using congrArg List.length log
    have head (w) : resolve x t.size (l.source (0 : Fin (n+1)) w) = resolve a t.size w := by
      rcases w with (s|i)|g
      · exact congrArg (resolve x t.size) (source.eq_3 (n := n+1) l s (by omega))
      · rw [source]; rfl
      · simp [source, resolve]
    have next (i : Fin n) (w) : resolve x t.size (l.source i.succ w) =
        resolve b first.2.size (l.source i w) := by
      obtain ⟨i,h⟩ := i
      induction i generalizing w with
      | zero =>
        rcases w with (s|i)|g
        · simp only [Fin.succ, source]
          exact (head _).trans (congrArg Prod.fst (out (.inl s))).symm
        · rw [source, source]; rfl
        · rw [source, source, size]
          simp [resolve, Nat.add_assoc]
      | succ i ih' =>
        rcases w with (s|i)|g
        · simp only [Fin.succ, source]
          exact ih' _ (by omega)
        · rw [source, source]; rfl
        · rw [source, source, size]
          simp [resolve, Nat.succ_mul, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm]
    constructor
    · have val : Prod.snd ∘ b =
          Sum.elim (fun s => evalBits @eval p (Prod.snd ∘ a) (.inl s)) (fun (i,y) => (x (.inr (i.succ,y))).2) := by
        funext j
        cases j with
        | inl s => exact congrArg Prod.snd (out (.inl s))
        | inr => rfl
      rw [val] at out'
      have initial : Prod.snd ∘ a = Sum.elim (fun s => (x (.inl s)).2) (fun i => (x (.inr (0,i))).2) := by
        funext i; cases i <;> rfl
      rw [initial] at out out'
      rintro (s|⟨i,y⟩)
      · refine (out' (.inl s)).trans (Prod.ext ?_ rfl)
        dsimp only
        cases n with
        | zero => exact (congrArg Prod.fst (out (.inl s))).trans (head _).symm
        | succ n => exact (next (Fin.last n) (l.output (.inl s))).symm
      · cases i using Fin.cases with
        | zero => exact (out (.inr y)).trans (Prod.ext (head _).symm rfl)
        | succ i => exact (out' (.inr (i,y))).trans (Prod.ext (next i _).symm rfl)
    · have firstWire : resolve x t.size ∘ l.source (0 : Fin (n+1)) = resolve a t.size := funext head
      refine log'.trans ?_
      simp only [log, CircuitIndex.scan, scanFrom, Family.toList_copies, List.map_append, List.map_map, Application.map_comp,
        List.append_assoc, firstWire]
      congr 2
      simp only [Family.toList, List.map_ofFn]
      congr 1
      funext j
      dsimp only [Function.comp, Family.copies, Application.map]
      congr 1
      funext z
      exact (next _ _).symm

private theorem scope_count (l : CircuitIndex Op I O Tag) (slot : Option Nat) :
    (l.scope slot).calls.count = l.calls.count := by
  cases slot <;> rfl

variable [BEq Tag]

private theorem fromIndex (select : Tag → Bool) (slot : Option Nat)
    (p : I ⟶ O) (a : Orders p) {l : CircuitIndex Op I O Tag}
    (h : indexBody select slot p a = .ok l) :
    l.Correct p ∧ ∀ name : Tag, select = (· == name) → l.calls.count = p.count name := by
  induction p generalizing slot with
  | prim g =>
    cases g with
    | compute f => nomatch f
    | action g =>
      cases h
      refine ⟨?_, fun _ _ => rfl⟩
      intro eval J x t
      constructor
      · intro i; rfl
      · exact Array.toList_push
  | ret f =>
    cases h
    refine ⟨?_, fun _ _ => rfl⟩
    intro eval J x t
    exact ⟨fun _ => rfl, (List.append_nil _).symm⟩
  | «let» p args rest first next =>
    rw [indexBody,CircuitIndex.bind] at h
    cases hp : indexBody select none p a.1 <;> rw [hp] at h
    · contradiction
    cases hq : indexBody select (some (slot.getD 0 + 1)) rest a.2 <;> rw [hq] at h
    · contradiction
    cases h
    obtain ⟨h₁, c₁⟩ := first _ _ hp
    obtain ⟨h₂, c₂⟩ := next _ _ hq
    exact ⟨Correct.link h₁ h₂ _ _, fun tag eq => congr (congrArg Nat.add (c₁ tag eq)) (c₂ tag eq)⟩
  | branch => contradiction
  | scan n step ih =>
    rw [indexBody] at h
    cases hs : indexBody select none step a <;> rw [hs] at h
    · contradiction
    cases h
    obtain ⟨ok, count⟩ := ih _ _ hs
    refine ⟨Correct.scope (Correct.scan ok n) slot, fun tag eq => ?_⟩
    rw [scope_count, (scan_count _ _).2, count tag eq]
    rfl
  | annotate name body ih =>
    rw [indexBody,CircuitIndex.annotate] at h
    cases hb : indexBody select (some 0) body a.2.2 <;> rw [hb] at h
    · contradiction
    obtain ⟨ok, cnt⟩ := ih _ _ hb
    cases hs : select name <;> simp only [hs] at h <;> cases h <;>
      constructor <;> first | (apply Correct.scope; exact ok) | rintro tag rfl
    all_goals
      change (name == tag) = _ at hs <;> rw [scope_count, count, hs]
    · rw [cnt tag rfl]; simp
    · exact congrArg (1 + ·) (cnt tag rfl)

end CircuitIndex

variable [BEq Tag]

/-- Every successful static index describes precisely the gates observed
    during direct evaluation, and points to the resulting output bits. -/
theorem Program.buildIndex_correct (p : I ⟶ O) (select : Tag → Bool) (a : Orders p)
    {l : CircuitIndex Op I O Tag} (h : buildIndex p select a = .ok l) (x : I → Bool) :
    (recordGates @eval p x).2.toList = List.ofFn l.gates.get ∧
    ∀ i, (recordGates @eval p x).1 i = (l.output i, evalBits @eval p x i) := by
  obtain ⟨out, log⟩ := (CircuitIndex.fromIndex select none p a h).1 @eval (fun i => (Sum.inl i, x i)) #[]
  have eq : CircuitIndex.resolve (fun i => (Sum.inl i, x i)) (#[] : GateInputs Op I).size = id := by
    funext w; cases w <;> simp [CircuitIndex.resolve]
  rw [eq] at out log
  refine ⟨?_, out⟩
  simp only [List.map_id_fun, Application.map_id, List.nil_append] at log
  exact log

/-- A query by natural number agrees with direct recording, including
    out-of-range indices. No enumeration is needed to answer it. -/
theorem Program.gate_correct (p : I ⟶ O) (select : Tag → Bool) (a : Orders p)
    {l : CircuitIndex Op I O Tag} (h : buildIndex p select a = .ok l) (x : I → Bool) (i : Nat) :
    l.gates.get? i = (recordGates @eval p x).2[i]? := by
  rw [← Array.getElem?_toList, (buildIndex_correct @eval p select a h x).1, List.getElem?_ofFn]
  rfl

/-- The query index counts exactly the selected static calls. -/
theorem Program.calls_count (p : I ⟶ O) (name : Tag) (a : Orders p)
    {cs : Family (Call Tag (Wire I))} (h : calls p name a = .ok cs) : cs.count = p.count name := by
  unfold calls at h
  cases eq : buildIndex p (· == name) a <;> rw [eq] at h
  · contradiction
  cases h
  exact (CircuitIndex.fromIndex _ _ _ _ eq).2 name rfl

end Verity.Dataflow
