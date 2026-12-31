module

public import verity.circuits.ProgramCode
public import security.Proofs.Foundations
meta import verity.Program
meta import verity.circuits.ProgramCode

/-! A Boolean network written once. Run the program, or inspect
    the hierarchy without expanding its scans. Read Example.network,
    Example.network_correct and Example.secondProduct first. For the
    general query laws see inspect_correct, gate_correct and calls_count. -/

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

namespace Foundations
open Verity (Call Instruction GatesOnly Family)
open Verity.Dataflow (Batch Numbering Program)
open Verity.Dataflow.Program

abbrev Basis := Instruction Verity.Program.BitOp GatesOnly
scoped infixr:25 " ⟶ " => Program Basis String
variable {I J O S X Y : Type}

def named (name : String) (p : I ⟶ O) : I ⟶ O := p.annotate name

/-- Inputs have typed names. Computed gate numbers start at zero. -/
abbrev Wire (I : Type) := I ⊕ Nat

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

/-- A static index cannot name the arm taken by a data-dependent branch. -/
inductive Unsupported where
  | branch
  deriving DecidableEq, Repr

/-- A let binds its left child at the next slot. The child may then use
    the empty path. An annotation inside that child starts a new scope. -/
def indexBody (select : String → Bool) (slot : Option Nat) :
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

def inspect (p : I ⟶ O) (select : String → Bool := fun _ => true)
    (a : Orders p := by deriveOrders) := indexBody select none p a

def calls (p : I ⟶ O) (name : String) (a : Orders p := by deriveOrders) :
    Except Unsupported (Family (Call String (Wire I))) :=
  return (← inspect p (· == name) a).calls

/-- Sequence the evaluations. Capture each bit once before exposing its wire. -/
def run (p : I ⟶ O) (input : I → Bool) : O → Bool :=
  (p.run (m := StateM Unit) (fun op x => match op with
    | .action g => fun s =>
      let b := Verity.Program.BitOp.eval g x
      (fun _ => b, s)
    | .compute f => nomatch f) id input ()).1

theorem run_comp (p : I ⟶ J) (q : J ⟶ O) (x : I → Bool) :
    run (p ≫ q) x = run q (run p x) := by
  unfold run
  rw [run_seq]
  rfl

theorem run_zero (step : (S ⊕ X) ⟶ S) (x : S → Bool) (w : Fin 0 × X → Bool) :
    run (fold 0 step) (Sum.elim x w) = x := by
  unfold run
  rw [run_fold_zero]
  rfl

theorem run_succ (step : (S ⊕ X) ⟶ S) (n : Nat) (x : S → Bool)
    (w : Fin (n+1) × X → Bool) :
    run (fold (n+1) step) (Sum.elim x w) =
    run (fold n step) (Sum.elim (run step (Sum.elim x (fun i => w (0,i))))
      (fun j => w (j.1.succ,j.2))) := by
  unfold run
  rw [run_fold_succ]
  rfl

/-- The evaluator records each pair of operands as it executes its NAND.
    The array position is also the number of the resulting gate. -/
abbrev GateInputs (I : Type) := Array (Wire I × Wire I)

def record {A B : Type} (op : Basis A B)
    (x : A → Wire I × Bool) : StateM (GateInputs I) (B → Wire I × Bool) :=
  match op with
  | .action .nand => do
    let t ← get
    let bit := Verity.Program.BitOp.nand.eval (fun i => (x i).2)
    set (t.push ((x 0).1,(x 1).1))
    return fun _ => (.inr t.size, bit)
  | .compute f => nomatch f

def recordGates (p : I ⟶ O) (x : I → Bool) :=
  (p.run record Prod.snd (fun i => (.inl i, x i))).run #[]

namespace CircuitIndex

variable {A B : Type}

/-- Resolve local inputs in the caller and fresh gate numbers after the prefix. -/
private def resolve (x : I → Wire J × Bool) (base : Nat) : Wire I → Wire J :=
  Sum.elim (Prod.fst ∘ x) fun g => .inr (base + g)

/-- Run a fragment with arbitrary names on its inputs. Later fragments
    may see both original inputs and earlier computed wires. -/
private def Correct (l : CircuitIndex I O) (p : I ⟶ O) : Prop :=
  ∀ {J : Type} (x : I → Wire J × Bool) (t : GateInputs J),
    let r := p.run record Prod.snd x t
    let f := resolve x t.size
    (∀ i, r.1 i = (f (l.output i), run p (Prod.snd ∘ x) i)) ∧
    r.2.toList = t.toList ++ l.gates.toList.map (Prod.map f f)

private theorem Correct.scope {p : I ⟶ O} {l : CircuitIndex I O} (h : l.Correct p)
    (slot : Option Nat) : (l.scope slot).Correct p := by
  cases slot <;> exact h

private theorem Correct.link {p : A ⟶ B} {q : (I ⊕ B) ⟶ O} {l : CircuitIndex A B} {r : CircuitIndex (I ⊕ B) O}
    (hp : l.Correct p) (hq : r.Correct q) (args : A → I) (slot : Nat) :
    (l.link args slot r).Correct (.let p args q) := by
  intro J x t
  let first := p.run record Prod.snd (x ∘ args) t
  obtain ⟨out, log⟩ := hp (x ∘ args) t
  obtain ⟨out', log'⟩ := hq (Sum.elim x first.1) first.2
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
        Sum.elim (Prod.snd ∘ x) (run p (Prod.snd ∘ (x ∘ args))) := by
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
      List.append_assoc, List.map_map, Prod.map_comp_map, funext left, funext right]
    rfl

/-- The input of a scan's tail contains the first result. Following
    a forwarded carry backward in the index must reach that same wire. -/
private theorem Correct.scan {p : (S ⊕ X) ⟶ (S ⊕ Y)} {l : CircuitIndex (S ⊕ X) (S ⊕ Y)}
    (hp : l.Correct p) (n : Nat) : (l.scan n).Correct (.scan n p) := by
  induction n with
  | zero =>
    intro J x t
    constructor
    · rintro (s|⟨i,y⟩)
      · rfl
      · exact Fin.elim0 i
    · change t.toList = t.toList ++ _
      rw [show (l.scan 0).gates.toList = [] from List.eq_nil_of_length_eq_zero
        ((List.length_ofFn).trans (Nat.zero_mul _))]
      simp
  | succ n ih =>
    intro J x t
    let a : S ⊕ X → Wire J × Bool := Sum.elim (fun s => x (.inl s)) (fun i => x (.inr (0,i)))
    let first := p.run record Prod.snd a t
    let b : Batch S n X → Wire J × Bool :=
      Sum.elim (fun s => first.1 (.inl s)) (fun (i,j) => x (.inr (i.succ,j)))
    obtain ⟨out, log⟩ := hp a t
    obtain ⟨out', log'⟩ := ih b first.2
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
          Sum.elim (fun s => run p (Prod.snd ∘ a) (.inl s)) (fun (i,y) => (x (.inr (i.succ,y))).2) := by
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
      simp only [log, CircuitIndex.scan, Family.toList_copies, List.map_append, List.map_map, Prod.map_comp_map,
        List.append_assoc, firstWire]
      congr 2
      simp only [Family.toList, List.map_ofFn]
      congr 1
      funext j
      dsimp only [Function.comp, Family.copies, Prod.map]
      rw [next, next]

private theorem scope_count (l : CircuitIndex I O) (slot : Option Nat) :
    (l.scope slot).calls.count = l.calls.count := by
  cases slot <;> rfl

private theorem fromIndex (select : String → Bool) (slot : Option Nat)
    (p : I ⟶ O) (a : Orders p) {l : CircuitIndex I O}
    (h : indexBody select slot p a = .ok l) :
    l.Correct p ∧ ∀ name : String, select = (· == name) → l.calls.count = p.count name := by
  induction p generalizing slot with
  | prim g =>
    cases g with
    | compute f => nomatch f
    | action g =>
      cases g
      cases h
      refine ⟨?_, fun _ _ => rfl⟩
      intro J x t
      constructor
      · intro i; rfl
      · exact Array.toList_push
  | ret f =>
    cases h
    refine ⟨?_, fun _ _ => rfl⟩
    intro J x t
    exact ⟨fun _ => rfl, (List.append_nil _).symm⟩
  | «let» p args rest first next =>
    rw [indexBody] at h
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
    rw [indexBody] at h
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

/-- Every successful static index describes precisely the gates observed
    during direct evaluation, and points to the resulting output bits. -/
theorem inspect_correct (p : I ⟶ O) (select : String → Bool) (a : Orders p)
    {l : CircuitIndex I O} (h : inspect p select a = .ok l) (x : I → Bool) :
    (recordGates p x).2.toList = List.ofFn l.gates.get ∧
    ∀ i, (recordGates p x).1 i = (l.output i, run p x i) := by
  obtain ⟨out, log⟩ := (CircuitIndex.fromIndex select none p a h).1 (fun i => (Sum.inl i, x i)) #[]
  have eq : CircuitIndex.resolve (fun i => (Sum.inl i, x i)) (#[] : GateInputs I).size = id := by
    funext w; cases w <;> simp [CircuitIndex.resolve]
  rw [eq] at out log
  refine ⟨?_, out⟩
  simp only [List.map_id_fun, Prod.map_id, List.nil_append] at log
  exact log

/-- A query by natural number agrees with direct recording, including
    out-of-range indices. No enumeration is needed to answer it. -/
theorem gate_correct (p : I ⟶ O) (select : String → Bool) (a : Orders p)
    {l : CircuitIndex I O} (h : inspect p select a = .ok l) (x : I → Bool) (i : Nat) :
    l.gates.get? i = (recordGates p x).2[i]? := by
  rw [← Array.getElem?_toList, (inspect_correct p select a h x).1, List.getElem?_ofFn]
  rfl

/-- The query index counts exactly the selected static calls. -/
theorem calls_count (p : I ⟶ O) (name : String) (a : Orders p)
    {cs : Family (Call String (Wire I))} (h : calls p name a = .ok cs) : cs.count = p.count name := by
  unfold calls at h
  cases eq : inspect p (· == name) a <;> rw [eq] at h
  · contradiction
  cases h
  exact (CircuitIndex.fromIndex _ _ _ _ eq).2 name rfl

namespace Example
abbrev Row := Fin 2
abbrev Matrix := Fin 2 × Fin 2
abbrev Weights := Fin 2 × Matrix

theorem row_cases : ∀ j : Fin 2, j = 0 ∨ j = 1 := by decide

def pair {A : Type} (x y : A) (i : Fin 2) := if i == 0 then x else y

def nand : Row ⟶ Unit := .prim (.action .nand)

/- The Boolean dot product (a₀ ∧ b₀) ∨ (a₁ ∧ b₁) in three NANDs. -/
def dot : (Row ⊕ Row) ⟶ Unit :=
  named "dot" <|
  .let nand (pair (.inl 0) (.inr 0)) <|
  .let nand (pair (.inl (.inl 1)) (.inl (.inr 1))) <|
  .let nand (pair (.inl (.inr ())) (.inr ())) (.ret Sum.inr)

def column (j : Fin 2) : (Row ⊕ Matrix) ⟶ Unit :=
  dot.rewire (Sum.map id (fun i => (i,j)))

def matmul : (Row ⊕ Matrix) ⟶ Row :=
  named "matmul" <|
  .let (column 0) id <|
  .let (column 1) Sum.inl <|
  .ret (pair (.inl (.inr ())) (.inr ()))

def layer := fold 2 matmul |> named "layer"
def network (n : Nat) := fold n layer

def mul (x : Row → Bool) (w : Matrix → Bool) (j : Row) : Bool :=
  (x 0 && w (0,j)) || (x 1 && w (1,j))

theorem matmul_correct (x : Row → Bool) (w : Matrix → Bool) :
    run matmul (Sum.elim x w) = mul x w := by
  funext j
  have dm (a b : Bool) : (!(!a && !b)) = (a || b) := by cases a <;> cases b <;> rfl
  rcases row_cases j with rfl | rfl
  · exact dm (x 0 && w (0,0)) (x 1 && w (1,0))
  · exact dm (x 0 && w (0,1)) (x 1 && w (1,1))

theorem layer_correct (x : Row → Bool) (w : Weights → Bool) :
    run layer (Sum.elim x w) = mul (mul x (fun i => w (0,i))) (fun i => w (1,i)) := by
  change run (fold 2 matmul) (Sum.elim x w) = _
  rw [run_succ, run_succ, run_zero, matmul_correct, matmul_correct]
  rfl

/-- Mathematical recurrence, with one pair of matrices per layer. -/
def layers : (n : Nat) → (Row → Bool) → (Fin n × Weights → Bool) → Row → Bool
  | 0, x, _ => x
  | n+1, x, w =>
    let y := mul (mul x (fun i => w (0,0,i))) (fun i => w (0,1,i))
    layers n (pair (y 0) (y 1)) (fun j => w (j.1.succ,j.2))

theorem network_correct (n : Nat) (x : Row → Bool) (w : Fin n × Weights → Bool) :
    run (network n) (Sum.elim x w) = layers n x w := by
  unfold network
  induction n generalizing x with
  | zero => exact run_zero layer x w
  | succ n ih =>
    have tab (y : Row → Bool) : pair (y 0) (y 1) = y := by
      funext j
      rcases row_cases j with rfl | rfl <;> rfl
    rw [layers, tab]
    rw [run_succ, layer_correct, ih]

/-- Both the layer number and the position inside it are zero-based. -/
def secondProduct : Except Unsupported (Option (Call String (Wire (Batch Row 96 Weights)))) := do
  let products ← calls (network 96) "matmul"
  return products.get? 145

/- Compare every indexed NAND and output against actual evaluation. The
   recorder follows Core's branch choice and records only executed gates. -/
private def agrees [DecidableEq I] [ord : Numbering O] (p : I ⟶ O) (x : I → Bool)
    (a : Orders p := by deriveOrders) : Bool := Id.run do
  let .ok plan := inspect p (a := a) | return false
  let (y,t) := recordGates p x
  if t.toList != plan.gates.toList then return false
  let out := run p x
  return (List.finRange ord.size).all fun j =>
    let o := ord.name j
    y o == (plan.output o, out o)

private def checkNetwork (n seed : Nat) : Bool :=
  let x : Batch Row n Weights → Bool := fun i => seed.testBit ((Numbering.index i).val % 13)
  let y := run (network n) x
  let z := layers n (x ∘ Sum.inl) (x ∘ Sum.inr)
  agrees (network n) x && y 0 == z 0 && y 1 == z 1

#guard [0,1,2,3,96].all fun n => [0,1,42,1234,8191].all (checkNetwork n)

-- Compare every annotated interface with the static index, including
-- nested calls, iteration paths and aliased operands. Offset the static
-- gate numbers by the two input constants of a closed program.
private def checkCalls (n : Nat) : Bool := Id.run do
  let tag := fun name : String => if name == "layer" then 0 else if name == "matmul" then 1 else 2
  let input := fun i : Batch Row n Weights => (⟨(Numbering.index i).val % 2, by omega⟩ : Fin 2)
  let wire : Wire (Batch Row n Weights) → Nat := Sum.elim (Fin.val ∘ input) (2 + ·)
  let .ok index := inspect (network n) | return false
  let expected : List Call := index.calls.toList.map fun c =>
    ⟨tag c.tag,c.path,2+c.start,2+c.stop,c.inputs.map wire,c.outputs.map wire⟩
  let body := Verity.Program.recordAnnotations tag (network n)
  let p : Verity.Program Verity.Program.BitOp 2 := .let body input (.ret Fin.elim0)
  let some c := p.execute Verity.Program.BitOp.eval (fun i => i == 1) | return false
  let some ⟨d,_⟩ := p.unroll [] | return false
  return c.circuit.calls == expected && d.calls == expected && d.unitWork == index.gates.count

#guard [0,1,2,3,96].all checkCalls

-- A named permutation of the request axis. Recover inputs and outputs
-- at opposite ends without allocating any of the intervening cache.
private def cache : Bool := Id.run do
  let p : (Fin 256 × Fin 80 × Fin 131072) ⟶ (Fin 256 × Fin 80 × Fin 131072) :=
    named "turn" (.ret fun (q,l,i) => (q+1,l,i))
  let .ok index := inspect p | return false
  let some c := index.calls.get? 0 | return false
  let order : Numbering (Fin 256 × Fin 80 × Fin 131072) := inferInstance
  let n := order.size
  if n != 256 * 80 * 131072 then return false
  let body := Verity.Program.recordAnnotations (fun _ => 1) p
  let q : Verity.Program Verity.Program.BitOp n :=
    .let body order.index (.ret Fin.elim0)
  let some ran := q.execute Verity.Program.BitOp.eval (fun _ => false) | return false
  let some ⟨d,_⟩ := q.unroll [] | return false
  let wire : Wire (Fin 256 × Fin 80 × Fin 131072) → Nat :=
    Sum.elim (Fin.val ∘ order.index) (n + ·)
  for circuit in [ran.circuit, d] do
    let [a] := circuit.calls | return false
    if a.start != n || a.stop != n || a.path != c.path then return false
    for j in [0, n-1, n] do
      if a.inputs.get? j != (c.inputs.get? j).map wire ||
         a.outputs.get? j != (c.outputs.get? j).map wire then return false
  return c.inputs.count == n && c.outputs.count == n &&
    c.inputs.get? (n-1) == some (.inl (255,79,131071)) &&
    c.outputs.get? (n-1) == some (.inl (0,79,131071)) &&
    c.outputs.get? 0 == some (.inl (1,0,0)) &&
    c.outputs.get? n == none && index.gates.count == 0

#guard cache

private def checkCall : Bool := Id.run do
  let .ok products := calls (network 96) "matmul" | return false
  let some c := products.get? 145 | return false
  return products.count == 192 && c.start == 870 && c.stop == 876 &&
    c.path == [0,72,0,0,1,0] &&
    c.inputs.toList == [.inr 866, .inr 869, .inl (.inr (72,1,0,0)), .inl (.inr (72,1,0,1)),
      .inl (.inr (72,1,1,0)), .inl (.inr (72,1,1,1))] &&
    c.outputs.toList == [.inr 872,.inr 875] && (products.get? 192).isNone

#guard checkCall

/-- The two activation wires each enter two column computations. Selecting
    both layers and their children visits the same computed gates twice. -/
private def checkBoundaries : Bool := Id.run do
  let .ok products := inspect (network 96) (· == "matmul") | return false
  let .ok layers := inspect (network 96) (· == "layer") | return false
  let .ok both := inspect (network 96) (fun s => s == "layer" || s == "matmul") | return false
  let some reads := products.reads? 145 | return false
  return products.tiles && layers.tiles && !both.tiles &&
    reads == [.inr 866, .inl (.inr (72,1,0,0)), .inr 869, .inl (.inr (72,1,1,0)),
              .inr 866, .inl (.inr (72,1,0,1)), .inr 869, .inl (.inr (72,1,1,1))]

#guard checkBoundaries

private def checkLarge (n : Nat) : Bool := Id.run do
  let .ok p := inspect (network n) (· == "matmul") | return false
  if n == 0 then return p.calls.count == 0 && p.gates.count == 0 && (p.calls.get? 0).isNone
  let some c := p.calls.get? (2*n - 1) | return false
  return p.gates.count == 12*n && p.calls.count == 2*n &&
    c.start == 12*n - 6 && c.outputs.toList == [.inr (12*n-4), .inr (12*n-1)] &&
    p.gates.get? (12*n-1) == some (.inr (12*n-3), .inr (12*n-2)) &&
    p.gates.get? (12*n) == none

#guard checkLarge 0
#guard checkLarge 1000000000000

theorem products (n : Nat) : (network n).count "matmul" = n * 2 := by
  simp [network, layer, matmul, column, dot, rewire, named, fold, seq, nand, count]

/-- Querying only multiplications counts both uses in every layer. -/
def counts (n : Nat) : Except Unsupported (Nat × Nat) := do
  let p ← inspect (network n) (· == "matmul")
  return (p.calls.count, p.gates.count)

theorem network_counts (n : Nat) : counts n = .ok (n * 2, n * 12) := by
  rfl

example : (named "nand" nand).Orders := by deriveOrders

#guard Id.run do
  let .ok xs := calls (named "x" (named "x" nand)) "x" | return false
  return xs.count == 2 && (xs.get? 0).map Call.path == some [] &&
    (xs.get? 1).map Call.path == some [0]

/-- Reusing a result and repeating its producer give equal answers here. -/
def shared : Row ⟶ Row := nand ≫ ret (fun _ => ())
def twice : Row ⟶ Row :=
  .let nand id <| .let nand Sum.inl <|
  .ret (pair (.inl (.inr ())) (.inr ()))

theorem same_values (x : Row → Bool) : run shared x = run twice x := by
  funext i
  rcases row_cases i with rfl | rfl <;> rfl

#guard (recordGates shared (fun _ => true)).2.size == 1
#guard (recordGates twice (fun _ => true)).2.size == 2

def optional : Row ⟶ Row := branch 0 twice (ret id)
#guard (recordGates optional (fun _ => false)).2.size == 0
#guard (recordGates optional (fun _ => true)).2.size == 2
#guard match inspect optional with | .error .branch => true | _ => false

/-- Running a program never enumerates its outputs, even at branch joins. -/
example (x : Nat → Bool) : run (named "shift" (.branch 0 (.ret id) (.ret Nat.succ))) x =
    if x 0 then x else x ∘ Nat.succ := by
  cases h : x 0 <;> simp [run, named, Program.run, Program.runWith, h] <;> rfl

/-- Uniform scans can emit a value at each iteration as well as the final state. -/
def running : (Unit ⊕ Unit) ⟶ (Unit ⊕ Unit) :=
  .let nand (pair (.inl ()) (.inr ())) <|
  .ret (Sum.elim Sum.inr (fun _ => .inl (.inl ())))

#guard agrees (.scan 3 running) (fun _ => true)
#guard agrees (unroll (fun i : Fin 3 => if i == 1 then .ret id else running)) (fun _ => true)

end Example
end Foundations
