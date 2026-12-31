module

public import verity.Program

@[expose] public section

/-! Compile a placed graph into a program for each endpoint. -/
set_option autoImplicit false
namespace Verity.Dataflow
universe u
variable {L I O A B : Type} {Op : Type → Type → Type u}

/-- Enter a local computation by delivering its declared inputs. -/
def place (location : L) (p : Program Op L I O) : Program Op L I O :=
  .annotate location p

/-- Vocabulary of a compiled endpoint. Channels are ordered per directed pair. -/
inductive LocalOp (L : Type) (Op : Type → Type → Type u) :
    Type → Type → Type (max 1 u) where
  | op {A B : Type} (f : Op A B) : LocalOp L Op A B
  | send (dest : L) : LocalOp L Op Unit Empty
  | recv (src : L) : LocalOp L Op Empty Unit

universe v
variable {G : Type → Type → Type u} {H : Type → Type → Type v}

/-- A gate implementation is local. The channel operations pass through unchanged. -/
def LocalOp.expand (r : ∀ {A B}, G A B → Program H Empty A B) :
    ∀ {A B}, LocalOp L G A B → Program (LocalOp L H) Empty A B
  | _, _, .send d => .prim (.send d)
  | _, _, .recv s => .prim (.recv s)
  | _, _, .op g => (r g).expand (fun h => .prim (.op h))

namespace Projection
open scoped Program

abbrev Here (owner : I → L) (l : L) := {i // owner i = l}
def localValues {V : Type} (owner : I → L) (x : I → V) (l : L) : Here owner l → V := fun i => x i.val
abbrev Network (Op : Type → Type → Type u) (src : I → L) (dst : O → L) :=
  ∀ l, Program (LocalOp L Op) Empty (Here src l) (Here dst l)

/-- Merge two projections after the caller has wired the choice.
    A location without a selector must have a common continuation.
    No communication is inserted here. -/
def branch {src : I → L} {dst : O → L} (yes no : Network Op src dst)
    (guard : ∀ l, Option (Here src l))
    (_shared : ∀ l, guard l = none → yes l = no l) : Network Op src dst :=
  fun l => match guard l with
    | some i => .branch i (yes l) (no l)
    | none => no l

def both (f : Program Op Empty I A) (g : Program Op Empty I B) : Program Op Empty I (A ⊕ B) :=
  .let f id <| .let g Sum.inl <| .ret (Sum.map Sum.inr id)

-- Perform all transfers in port order, keeping only outputs for this location.
def gather : (n : Nat) → (keep : Fin n → Prop) →
    ((i : Fin n) → Program Op Empty I {_u : Unit // keep i}) →
    Program Op Empty I {i : Fin n // keep i}
  | 0, _, _ => .ret fun i => Fin.elim0 i.val
  | n+1, keep, f =>
    let all := both (f 0) (gather n (fun i => keep i.succ) (fun i => f i.succ))
    -- Match on the port directly. Fin.cases recurses down to zero on every lookup.
    all ≫ .ret fun
      | ⟨⟨0, _⟩, h⟩ => .inl ⟨(), h⟩
      | ⟨⟨j+1, hj⟩, h⟩ => .inr ⟨⟨j, Nat.lt_of_succ_lt_succ hj⟩, h⟩

variable [DecidableEq L]

def transfer [num : Numbering A] (src dst : A → L) (l : L) :
    Program (LocalOp L Op) Empty (Here src l) (Here dst l) :=
  let one (i : A) : Program (LocalOp L Op) Empty (Here src l) {_u : Unit // dst i = l} :=
    if hs : src i = l then
      if hd : dst i = l then .ret fun _ => ⟨i, hs⟩
      else .let (.prim (.send (dst i))) (fun _ => ⟨i, hs⟩) (.ret fun j => False.elim (hd j.property))
    else if hd : dst i = l then .let (.prim (.recv (src i))) Empty.elim (.ret fun _ => .inr ())
    else .ret fun j => False.elim (hd j.property)
  let all := gather num.size (fun k => dst (num.name k) = l) (fun k => one (num.name k))
  all ≫ .ret fun j => ⟨num.index j.val, by rw [num.name_index]; exact j.property⟩

def bindAt {src : I → L} {dst : B → L} {l : L}
    (f : Program Op Empty (Here src l) (Here dst l))
    (rest : Program Op Empty (Here (Sum.elim src dst) l) O) : Program Op Empty (Here src l) O :=
  let split : Here (Sum.elim src dst) l → Here src l ⊕ Here dst l
    | ⟨.inl i, h⟩ => .inl ⟨i, h⟩
    | ⟨.inr j, h⟩ => .inr ⟨j, h⟩
  .let f id (rest.rewire split)

def stepHere [Numbering I] (src : I → L) (q : L) (p : Program Op L I O) (l : L) :
    Program (LocalOp L Op) Empty (Here src l) (Here (fun _ : O => q) l) :=
  let get := transfer (Op := Op) src (fun _ => q) l
  if h : q = l then
    let act := (p.expand (Other := LocalOp L Op) (fun op => .prim (.op op))).filterMapAnnotations
      (T := Empty) (fun _ => none)
    get ≫ act.rewire (fun i => (⟨i, h⟩ : Here (fun _ : I => q) l)) ≫ .ret (fun b => b.val)
  else get ≫ .ret (fun b => False.elim (h b.property))

def branchHere (src : I → L) (b : I) {ys ns : O → L}
    (yes : Network Op src ys) (no : Network Op src ns)
    (ok : (∀ i, ys i = src b) ∧ (∀ i, ns i = src b)) (l : L) :
    Program (LocalOp L Op) Empty (Here src l) (Here (fun _ : O => src b) l) :=
  if h : src b = l then
    .branch ⟨b, h⟩
      (yes l ≫ .ret (fun j => ⟨j.val, (ok.1 j.val).trans h⟩))
      (no l ≫ .ret (fun j => ⟨j.val, (ok.2 j.val).trans h⟩))
  else .ret fun j => False.elim (h j.property)

/-- All nested placements within a local computation must agree. -/
def localTo (l : L) : {I O : Type} → Program Op L I O → Bool
  | _, _, .ret _ | _, _, .prim _ => true
  | _, _, .let p _ t | _, _, .branch _ p t => localTo l p && localTo l t
  | _, _, .scan _ p => localTo l p
  | _, _, .annotate q p => decide (q = l) && localTo l p

def orderedScanIndexed {S X Y : Type} (n : Nat) (p : Program Op L (S ⊕ X) (S ⊕ Y))
    (orders : p.Orders) : (Program.scanIndexed (fun _ : Fin n => p)).Orders :=
  go n 0 (by simp)
where
  go (k i : Nat) (h : i + k ≤ n) :
      (Program.scanIndexed.go (fun _ : Fin n => p) k i h).Orders :=
    match k with
    | 0 => ()
    | k+1 => (orders, go k (i+1) (by omega), ())

/-- Expand only control that can span locations. A placed body stays intact. -/
def expose : {I O : Type} → (g : Program Op L I O) → g.Orders →
    (Σ p : Program Op L I O, p.Orders)
  | _, _, .let p a t, d =>
    let first := expose p d.1
    let rest := expose t d.2
    ⟨.let first.1 a rest.1, first.2, rest.2⟩
  | _, _, .branch b y n, d =>
    let yes := expose y d.2.1
    let no := expose n d.2.2
    ⟨.branch b yes.1 no.1, d.1, yes.2, no.2⟩
  | _, _, .scan k p, d =>
    let step := expose p d
    ⟨Program.scanIndexed (fun _ : Fin k => step.1), orderedScanIndexed k step.1 step.2⟩
  | _, _, p, d => ⟨p,d⟩

def atLocation [n : Numbering O] (ys : O → L) (q : L) : Decidable (∀ i, ys i = q) :=
  decidable_of_iff (∀ j, ys (n.name j) = q)
    ⟨fun h i => by simpa only [n.name_index] using h (n.index i), fun h j => h (n.name j)⟩

/-- Inside a branch every local computation, nested guard and result must
    belong to the owner of the guard. No party is sent the guard implicitly. -/
def build : {I O : Type} → (g : Program Op L I O) → g.Orders → (src : I → L) →
    Option L → Option (Σ dst : O → L, Network Op src dst)
  | _, _, .ret r, _, src, _ => some ⟨src ∘ r, fun _ => .ret fun o => ⟨r o.val, o.property⟩⟩
  | _, _, .prim _, _, _, _ | _, _, .scan .., _, _, _ => none
  | _, _, .annotate q p, d, src, inside =>
    letI := d.1
    let ok := inside.all fun outer =>
      decide (q = outer) &&
      (List.finRange d.1.size).all fun j => decide (src (d.1.name j) = outer)
    if ok && localTo q p then some ⟨fun _ => q, stepHere src q p⟩ else none
  | _, _, .let p args t, d, src, inside => do
    let ⟨mid, first⟩ ← build p d.1 (src ∘ args) inside
    let ⟨dst, rest⟩ ← build t d.2 (Sum.elim src mid) inside
    return ⟨dst, fun l => bindAt ((first l).rewire
      (fun i => (⟨args i.val, i.property⟩ : Here src l))) (rest l)⟩
  | _, _, .branch b y n, d, src, inside => do
    let q := src b
    if inside.any (fun outer => decide (q ≠ outer)) then failure
    let ⟨ys, yes⟩ ← build y d.2.1 src (some q)
    let ⟨ns, no⟩ ← build n d.2.2 src (some q)
    letI := d.1
    letI := atLocation ys q
    letI := atLocation ns q
    if ok : (∀ i, ys i = q) ∧ (∀ i, ns i = q) then
      return ⟨fun _ => q, branchHere src b yes no ok⟩
    else none

end Projection

open Projection
open scoped Program
variable [DecidableEq L]

/-- Project before execution. Reject unplaced operations, conflicting
    placements and unsupported branches without sending the guard. -/
def project? [Numbering O] (inputs : I → L) (outputs : O → L)
    (g : Program Op L I O) (orders : g.Orders := by deriveOrders) :
    Option (Network Op inputs outputs) := do
  let p := expose g orders
  let ⟨last, net⟩ ← build p.1 p.2 inputs none
  return fun l => net l ≫ transfer last outputs l

end Verity.Dataflow
