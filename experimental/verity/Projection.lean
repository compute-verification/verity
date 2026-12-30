module

public import verity.Dataflow

@[expose] public section

/-! Endpoint projection for ordered Dataflow. Only the vocabulary of operations changes. -/
set_option autoImplicit false
namespace Verity.Dataflow
-- Scoped to Dataflow. Use the existing composition definition in execution order.
scoped notation:80 f:81 " ≫ " g:80 => Dataflow.comp g f

universe u v
variable {L I O A B : Type} {Op : Type → Type → Type u}

/-- Port order for a saved input followed by a result, as in 'withInput'. -/
instance [a : Numbering A] [b : Numbering B] : Numbering (A ⊕ B) where
  size := a.size + b.size
  index := Sum.elim (fun i => (a.index i).castAdd b.size) (fun i => (b.index i).natAdd a.size)
  name := Fin.addCases (fun j => .inl (a.name j)) (fun j => .inr (b.name j))
  name_index := by
    intro x
    cases x <;> simp [Fin.addCases_left, Fin.addCases_right, a.name_index, b.name_index]
  index_name := by
    intro i
    induction i using Fin.addCases <;>
      simp [Fin.addCases_left, Fin.addCases_right, a.index_name, b.index_name]

/-- Row-major order for maps and scans. The right coordinate varies first. -/
instance [a : Numbering A] [b : Numbering B] : Numbering (A × B) where
  size := a.size * b.size
  index x := ⟨b.size * (a.index x.1).val + (b.index x.2).val, by
    have h := Nat.mul_le_mul_left b.size (Nat.succ_le_of_lt (a.index x.1).isLt)
    rw [Nat.mul_succ, Nat.mul_comm b.size a.size] at h
    exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left (b.index x.2).isLt _) h⟩
  name i :=
    have pos := Nat.pos_of_mul_pos_left (Nat.zero_lt_of_lt i.isLt)
    (a.name ⟨i.val / b.size, (Nat.div_lt_iff_lt_mul pos).mpr i.isLt⟩,
     b.name ⟨i.val % b.size, Nat.mod_lt _ pos⟩)
  name_index := by
    rintro ⟨x, y⟩
    have h := (b.index y).isLt
    simp [Nat.mul_add_div (Nat.zero_lt_of_lt h), Nat.div_eq_of_lt h,
      Nat.mod_eq_of_lt h, a.name_index, b.name_index]
  index_name := by
    intro i
    apply Fin.ext
    simp [a.index_name, b.index_name, Nat.div_add_mod]

/-- One application of a local subgraph. Its whole input bundle is delivered on entry. -/
structure Placed (L : Type) (Op : Type → Type → Type u) (I O : Type) where
  location : L
  body : Dataflow Op I O
  ports : Numbering I

/-- Retain the inputs at this location when the local computation returns. -/
def Placed.withInput (op : Placed L Op I O) : Placed L Op I (I ⊕ O) :=
  ⟨op.location, op.body.withInput, op.ports⟩

def place [n : Numbering I] (location : L) (f : Dataflow Op I O) :
    Dataflow (Placed L Op) I O :=
  .atom ⟨location, f, n⟩

/-- Vocabulary of a compiled endpoint. Channels are ordered per directed pair. -/
inductive LocalOp (L : Type) (Op : Type → Type → Type u) :
    Type → Type → Type (max 1 u) where
  | op {A B : Type} (f : Op A B) : LocalOp L Op A B
  | send (dest : L) : LocalOp L Op Unit Empty
  | recv (src : L) : LocalOp L Op Empty Unit

/-- Ordinary branch semantics for either a global graph or an endpoint. -/
def run {m : Type → Type v} [Monad m] {V : Type}
    (eval : ∀ {A B : Type}, Op A B → (A → V) → m (B → V))
    (test : V → Bool) (g : Dataflow Op I O) (x : I → V) : m (O → V) :=
  g.foldM (fun op xs => do
    let y ← eval op xs
    pure (.pure y)) (fun _ b yes no => if test b then yes () else no ()) x

namespace Projection

abbrev Here (owner : I → L) (l : L) := {i // owner i = l}
def localValues {V : Type} (owner : I → L) (x : I → V) (l : L) : Here owner l → V := fun i => x i.val
abbrev Network (Op : Type → Type → Type u) (src : I → L) (dst : O → L) :=
  ∀ l, Dataflow (LocalOp L Op) (Here src l) (Here dst l)

def both (f : Dataflow Op I A) (g : Dataflow Op I B) : Dataflow Op I (A ⊕ B) :=
  f.withInput ≫ (g.rewire (@Sum.inl I A)).withInput ≫ ret (Sum.map Sum.inr id)

-- Perform all transfers in port order, keeping only outputs for this location.
def gather : (n : Nat) → (keep : Fin n → Prop) →
    ((i : Fin n) → Dataflow Op I {_u : Unit // keep i}) →
    Dataflow Op I {i : Fin n // keep i}
  | 0, _, _ => .ret fun i => Fin.elim0 i.val
  | n+1, keep, f =>
    let all := both (f 0) (gather n (fun i => keep i.succ) (fun i => f i.succ))
    all ≫ ret fun i =>
      Fin.cases (motive := fun j => keep j →
          {_u : Unit // keep 0} ⊕ {k : Fin n // keep k.succ})
        (fun h => .inl ⟨(), h⟩) (fun j h => .inr ⟨j, h⟩) i.val i.property

variable [DecidableEq L]

def transfer [num : Numbering A] (src dst : A → L) (l : L) :
    Dataflow (LocalOp L Op) (Here src l) (Here dst l) :=
  let one (i : A) : Dataflow (LocalOp L Op) (Here src l) {_u : Unit // dst i = l} :=
    if hs : src i = l then
      if hd : dst i = l then .ret fun _ => ⟨i, hs⟩
      else .letOp (.send (dst i)) (fun _ => ⟨i, hs⟩) (.ret fun j => False.elim (hd j.property))
    else if hd : dst i = l then .letOp (.recv (src i)) Empty.elim (.ret fun _ => .inr ())
    else .ret fun j => False.elim (hd j.property)
  let all := gather num.size (fun k => dst (num.name k) = l) (fun k => one (num.name k))
  all ≫ ret fun j => ⟨num.index j.val, by rw [num.name_index]; exact j.property⟩

def bindAt {src : I → L} {dst : B → L} {l : L}
    (f : Dataflow Op (Here src l) (Here dst l))
    (rest : Dataflow Op (Here (Sum.elim src dst) l) O) : Dataflow Op (Here src l) O :=
  let split : Here (Sum.elim src dst) l → Here src l ⊕ Here dst l
    | ⟨.inl i, h⟩ => .inl ⟨i, h⟩
    | ⟨.inr j, h⟩ => .inr ⟨j, h⟩
  f.withInput ≫ rest.rewire split

def stepHere (src : I → L) (f : Placed L Op A B) (args : A → I) (l : L) :
    Dataflow (LocalOp L Op) (Here src l) (Here (fun _ : B => f.location) l) :=
  letI := f.ports
  let get := (transfer (Op := Op) (src ∘ args) (fun _ => f.location) l).rewire
    (fun i => (⟨args i.val, i.property⟩ : Here src l))
  if h : f.location = l then
    let act := (f.body.expand (Other := LocalOp L Op) (fun op => .atom (.op op))).rewire
      (fun i => (⟨i, h⟩ : Here (fun _ : A => f.location) l))
    get ≫ act ≫ ret (fun b => b.val)
  else
    get ≫ ret (fun b => False.elim (h b.property))

def branchHere {k : Nat} (src : I → L) (b : I) {ys ns : Fin k → L}
    (yes : Network Op src ys) (no : Network Op src ns)
    (ok : (∀ i, ys i = src b) ∧ (∀ i, ns i = src b)) (l : L) :
    Dataflow (LocalOp L Op) (Here src l) (Here (fun _ : Fin k => src b) l) :=
  if h : src b = l then
    .cond (k := k) ⟨b, h⟩
      (yes l ≫ ret (fun j => ⟨j, (ok.1 j).trans h⟩))
      (no l ≫ ret (fun j => ⟨j, (ok.2 j).trans h⟩))
      (.ret fun j => .inr j.val)
  else .ret fun j => False.elim (h j.property)

-- Inside an arm every operation, input, nested guard and result must be local
-- to the owner of the guard. The continuation has the enclosing restriction.
def build {I O : Type} (g : Dataflow (Placed L Op) I O) (src : I → L)
    (inside : Option L) : Option (Σ dst : O → L, Network Op src dst) :=
  match g with
  | .ret r => some ⟨src ∘ r, fun _ => .ret fun o => ⟨r o.val, o.property⟩⟩
  | .letOp f args t => do
    let ok := inside.all fun q =>
      decide (f.location = q) &&
      (List.finRange f.ports.size).all fun j => decide (src (args (f.ports.name j)) = q)
    if ok then
      let ⟨dst, rest⟩ ← build t (Sum.elim src (fun _ => f.location)) inside
      return ⟨dst, fun l => bindAt (stepHere src f args l) (rest l)⟩
    else none
  | .cond b y n t => do
    let q := src b
    if inside.any (fun outer => decide (q ≠ outer)) then failure
    let ⟨ys, yes⟩ ← build y src (some q)
    let ⟨ns, no⟩ ← build n src (some q)
    if ok : (∀ i, ys i = q) ∧ (∀ i, ns i = q) then
      let ⟨dst, rest⟩ ← build t (Sum.elim src (fun _ => q)) inside
      return ⟨dst, fun l => bindAt (branchHere src b yes no ok l) (rest l)⟩
    else none
  | .loop .. => none  -- expanded before entering build

end Projection

open Projection
variable [DecidableEq L]

/-- Project before execution. Reject unsupported branches without sending the guard. -/
def project? [Numbering O] (inputs : I → L) (outputs : O → L)
    (g : Dataflow (Placed L Op) I O) :
    Option (∀ l : L, Dataflow (LocalOp L Op) {i // inputs i = l} {o // outputs o = l}) := do
  let ⟨last, net⟩ ← build g.unrollLoops inputs none
  return fun l => net l ≫ transfer last outputs l

end Verity.Dataflow
