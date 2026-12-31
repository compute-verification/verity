module

public import verity.circuits.Program

/-! Index a static NAND program by gate or call without expanding a scan.
    Dynamic branches require prior resolution. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Family
open Verity.Dataflow (Numbering)
variable {α β : Type}

def copies (f : Family α) (n : Nat) (g : Fin n → α → β) : Family β :=
  let order : Numbering (Fin n × Fin f.count) := inferInstance
  ⟨order.size, fun k => let (i,j) := order.name k; g i (f.get j)⟩

theorem copies_get (f : Family α) (n : Nat) (g : Fin n → α → β)
    (i : Fin n) (j : Fin f.count) :
    (f.copies n g).get (Numbering.index (i,j)) = g i (f.get j) := by
  simp [copies, Numbering.name_index]

/-- Peeling one row off the compact index gives the same order as a scan. -/
theorem toList_copies {n : Nat} (a : Family α) (g : Fin (n+1) → α → β) :
    (a.copies (n+1) g).toList =
      a.toList.map (g 0) ++ (a.copies n fun i => g i.succ).toList := by
  apply List.ext_getElem
  · simp only [List.length_append, List.length_map, toList, List.length_ofFn]
    exact (Nat.succ_mul n a.count).trans (Nat.add_comm _ _)
  intro k h₁ h₂
  unfold toList at *
  rw [List.getElem_ofFn]
  by_cases h : k < a.count
  · rw [List.getElem_append_left (by simpa only [List.length_map, List.length_ofFn] using h),
      List.getElem_map, List.getElem_ofFn]
    have hk : (Numbering.index ((0 : Fin (n+1)),(⟨k,h⟩ : Fin a.count))).val = k := by
      change a.count * 0 + k = k
      simp
    exact (congrArg (a.copies (n+1) g).get (Fin.ext hk.symm)).trans (copies_get a _ g _ _)
  · rw [List.getElem_append_right (by simp; omega), List.getElem_ofFn]
    generalize hi : (⟨_,_⟩ : Fin (a.copies n fun i => g i.succ).count) = i
    obtain ⟨⟨u,v⟩, hv⟩ : ∃ z : Fin n × Fin a.count, Numbering.index z = i :=
      ⟨Numbering.name i, Numbering.index_name i⟩
    rw [← hv, copies_get]
    have hk : (Numbering.index (u.succ,v)).val = k := by
      have he := congrArg Fin.val (hi.trans hv.symm)
      simp only [List.length_map, List.length_ofFn] at he
      change k - a.count = a.count * u.val + v.val at he
      change a.count * (u.val+1) + v.val = k
      rw [Nat.mul_succ]
      omega
    exact (congrArg (a.copies (n+1) g).get (Fin.ext hk.symm)).trans (copies_get a _ g _ _)
end Verity.Family

namespace Verity.Dataflow
open Verity.Dataflow.Program
abbrev CircuitIndex.Basis := Instruction Verity.Program.BitOp GatesOnly

/-- Input wires keep their names. Computed gates are numbered from zero. -/
abbrev CircuitIndex.Wire (I : Type) := I ⊕ Nat

/-- A static index cannot name the arm taken by a data-dependent branch. -/
inductive CircuitIndex.Unsupported where
  | branch
  deriving DecidableEq, Repr

open CircuitIndex (Basis Wire Unsupported)
local infixr:25 " ⟶ " => Program Basis String
variable {I J O S X Y : Type}

/-- For the NAND basis, each gate has two ordered sources. The index
    describes the static circuit, including outputs that nobody uses. -/
structure CircuitIndex (I O : Type) where
  gates : Family (Wire I × Wire I)
  calls : Family (Call String (Wire I))
  output : O → Wire I

namespace CircuitIndex
variable {A B : Type}
/-- Reserve a path component for a child, even if its name is filtered out. -/
def scope (slot : Option Nat) (p : CircuitIndex I O) : CircuitIndex I O :=
  match slot with
  | none => p
  | some i => {p with calls := p.calls.map fun c => {c with path := i :: c.path}}

/-- A reference after a binding can name an original input, a result
    of the bound program, or a gate allocated after it. -/
def after (p : CircuitIndex A B) (here : Wire A → Wire I) : Wire (I ⊕ B) → Wire I :=
  Sum.elim (Sum.elim Sum.inl (here ∘ p.output)) (fun g => .inr (p.gates.count + g))

def link (p : CircuitIndex A B) (args : A → I) (slot : Nat)
    (t : CircuitIndex (I ⊕ B) O) : CircuitIndex I O :=
  let here : Wire A → Wire I := Sum.map args id
  let later := p.after here
  ⟨(p.gates.map (Prod.map here here)).append (t.gates.map (Prod.map later later)),
   (p.calls.map (fun c => c.reindex id here (some slot))).append
     (t.calls.map (fun c => c.reindex (p.gates.count + ·) later)),
   later ∘ t.output⟩

/-- Resolve only the requested source. A carry produced by a gate needs
    one backward step. A pass-through carry can require a longer walk. -/
def source (p : CircuitIndex (S ⊕ X) (S ⊕ Y)) {n : Nat} (i : Fin n)
    (w : Wire (S ⊕ X)) : Wire (Batch S n X) :=
  match w with
  | .inr g => .inr (i.val * p.gates.count + g)
  | .inl (.inr x) => .inl (.inr (i,x))
  | .inl (.inl s) =>
    match i with
    | ⟨0,_⟩ => .inl (.inl s)
    | ⟨j+1,h⟩ => source p ⟨j,by omega⟩ (p.output (.inl s))
termination_by i.val

def scan (n : Nat) (p : CircuitIndex (S ⊕ X) (S ⊕ Y)) : CircuitIndex (Batch S n X) (Batch S n Y) :=
  ⟨p.gates.copies n fun i => Prod.map (p.source i) (p.source i),
   p.calls.copies n fun i c => c.reindex (i.val * p.gates.count + ·) (p.source i) (some i.val),
   Sum.elim
     (fun s => if h : n = 0 then .inl (.inl s) else p.source ⟨n-1,by omega⟩ (p.output (.inl s)))
     (fun (i,y) => p.source i (p.output (.inr y)))⟩

theorem scan_count (n : Nat) (step : CircuitIndex (S ⊕ X) (S ⊕ Y)) :
    (step.scan n).gates.count = n * step.gates.count ∧
    (step.scan n).calls.count = n * step.calls.count := ⟨rfl,rfl⟩
end CircuitIndex

/-- Resolve one call from this index. Keep every external read in NAND
    operand order. A declared input may appear repeatedly, or never. -/
def CircuitIndex.reads? (p : CircuitIndex I O) (k : Nat) : Option (List (Wire I)) := do
  let c ← p.calls.get? k
  let mut reads := []
  for g in [c.start:c.stop] do
    let (a,b) ← p.gates.get? g
    for w in [a,b] do
      match w with
      | .inl _ => reads := w :: reads
      | .inr j => if j < c.start then reads := w :: reads
  return reads.reverse

/-- Check the stronger property that nonempty call intervals tile all
    computed gates in order. This test visits calls, never individual gates. -/
def CircuitIndex.tiles (p : CircuitIndex I O) : Bool := Id.run do
  let mut next := 0
  for i in [:p.calls.count] do
    let some c := p.calls.get? i | return false
    if c.start != next || c.stop ≤ c.start then return false
    next := c.stop
  return next == p.gates.count

/-- A let binds its left child at the next slot. The child may then use
    the empty path. An annotation inside that child starts a new scope. -/
def CircuitIndex.indexBody (select : String → Bool) (slot : Option Nat) :
    {A B : Type} → (p : A ⟶ B) → Orders p → Except Unsupported (CircuitIndex A B)
  | _, _, .prim (.action .nand), _ => .ok ⟨.one (.inl 0, .inl 1), .empty, fun _ => .inr 0⟩
  | _, _, .prim (.compute f), _ => nomatch f
  | _, _, .ret f, _ => .ok ⟨.empty,.empty,Sum.inl ∘ f⟩
  | _, _, .let p args rest, a => do
    let i := slot.getD 0
    return CircuitIndex.link (← indexBody select none p a.1) args i
      (← indexBody select (some (i + 1)) rest a.2)
  | _, _, .branch .., _ => .error .branch
  | _, _, .scan n body, a => do
    return CircuitIndex.scope slot ((← indexBody select none body a).scan n)
  | _, _, .annotate name body, a => do
    let p ← indexBody select (some 0) body a.2.2
    if !select name then return p.scope slot
    let c : Call String (Wire _) := ⟨name, [], 0, p.gates.count,
      ⟨_,Sum.inl ∘ a.1.name⟩, ⟨_,p.output ∘ a.2.1.name⟩⟩
    return CircuitIndex.scope slot {p with calls := (Family.one c).append p.calls}

def Program.inspect (p : I ⟶ O) (select : String → Bool := fun _ => true)
    (a : Orders p := by deriveOrders) := CircuitIndex.indexBody select none p a

def Program.calls (p : I ⟶ O) (name : String) (a : Orders p := by deriveOrders) :
    Except Unsupported (Family (Call String (Wire I))) :=
  return (← inspect p (· == name) a).calls

end Verity.Dataflow
