module

public import constructions.Common.MerkleProgram

/-! Compile the three operations on a fixed-height table. The prover
retains the layers between commitment and query. Only the cap, the
selected row (including any salt) and the siblings cross the boundary. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.Common.Merkle
open Verity.Circuit
open Shape (axis prod batch)
open scoped Program

variable {Op : Nat → Type} [GateCodec Op] {D R : Shape}

abbrev Rows (R : Shape) (c k : Nat) := Layer R (count (count 1 c) k)
abbrev Cap (D : Shape) (c : Nat) := Layer D (count 1 c)
abbrev Proof (R D : Shape) (k : Nat) := R.sum (Layer D k)

/-- At the bottom of the recursion only the cap remains. -/
def Layers (D : Shape) (c : Nat) : Nat → Shape
  | 0 => Cap D c
  | k+1 => (Rows D c (k+1)).sum (Layers D c k)

/-- Extract both coordinates of a layer, consuming the lowest address bit. -/
def parity (R : Shape) (m : Nat) (odd : Bool) : Program Op (Layer R (m*2)) (Layer R m) :=
  Program.bundles (I := axis (m*2)) (O := axis m) (.ofFn fun i =>
    ⟨2*i.val + odd.toNat,by cases odd <;> simp <;> omega⟩) R

def halve (R : Shape) (m : Nat) (sibling : Bool) :
    Program Op ((Layer R (m*2)).sum (axis 1)) (Layer R m) :=
  let take := fun odd => Program.seq (.ret (.left (axis 1) (.id (Layer R (m*2))))) (parity (Op := Op) R m odd)
  .branch (.inr 0) (take (!sibling)) (take sibling)

def splitAddress (n : Nat) : Program Op (axis (n+1)) ((axis 1).sum (axis n)) :=
  .ret (.ofFn (Sum.elim (fun _ => 0) Fin.succ))

def lookup (R : Shape) : (n : Nat) → Program Op ((Cap R n).sum (axis n)) R
  | 0 => .ret (.ofFn fun j => .inl (⟨0,by decide⟩,j))
  | n+1 =>
    program (rows,address) do
      let (b,rest) ← splitAddress n address
      let part ← halve R (count 1 n) false (rows,b)
      let row ← lookup R n (part,rest)
      return row

def flatten (R : Shape) (c k : Nat) : Program Op (Rows R c k) (Cap R (c+k)) :=
  .ret (.reshape _ _ (by simp [Rows,Cap,Layer,count_eq,Nat.pow_add]))

variable (leaf : Program Op R D) (hash : Program Op (D.sum D) D)

def buildLayers (c : Nat) : (k : Nat) →
    Program Op (Rows D c k) ((Layers D c k).sum (Cap D c))
  | 0 => .ret (.append (.id _) (.id _))
  | k+1 =>
    program rows do
      let above ← parents hash (count (count 1 c) k) rows
      let (layers,cap) ← buildLayers c k above
      return ((rows,layers),cap)

def prepare (c k : Nat) :
    Program Op (Rows R c k) ((Layers D c k).sum (Cap D c)) :=
  leaf.map _ ≫ buildLayers hash c k

def path (D : Shape) (c : Nat) : (k : Nat) →
    Program Op ((Layers D c k).sum (axis (c+k))) (Layer D k)
  | 0 => .ret (.ofFn fun (i,_) => Fin.elim0 i)
  | k+1 =>
    let unpack : Program Op (Layers D c (k+1)) ((Rows D c (k+1)).sum (Layers D c k)) := .ret (.id _)
    let prepend : Program Op (D.sum (Layer D k)) (Layer D (k+1)) :=
      .ret (.ofFn fun (i,j) => Fin.cases (.inl j) (fun t => .inr (t,j)) i)
    program (layers,address) do
      let (rows,above) ← unpack layers
      let (b,rest) ← splitAddress (c+k) address
      let side ← halve D (count (count 1 c) k) true (rows,b)
      let xs ← flatten D c k side
      let sibling ← lookup D (c+k) (xs,rest)
      let tail ← path D c k (above,rest)
      let proof ← prepend (sibling,tail)
      return proof

def answerProgram (R D : Shape) (c k : Nat) :
    Program Op ((Rows R c k).sum ((Layers D c k).sum (axis (c+k)))) (Proof R D k) :=
  program (rows,layers,address) do
    let table ← flatten R c k rows
    let row ← lookup R (c+k) (table,address)
    let siblings ← path D c k (layers,address)
    return (row,siblings)

def edges (D : Shape) (c k : Nat) :
    Program Op ((axis (c+k)).sum (Layer D k)) ((axis c).sum (Layer (Edge D) k)) :=
  .ret (.ofFn (Sum.elim (fun i => .inl ⟨i.val+k,by omega⟩) fun (i,j) => match j with
    | .inl _ => .inl ⟨i.val,by omega⟩
    | .inr a => .inr (i,a)))

/-- Use the original address twice, once to order the siblings at each
step and once to select the expected digest. -/
def checkProgram (equal : Program Op (D.sum D) (axis 1)) (c k : Nat) :
    Program Op ((Cap D c).sum ((axis (c+k)).sum (Proof R D k))) (axis 1) :=
  program (cap,address,row,siblings) do
    let digest ← leaf row
    let (index,steps) ← edges D c k (address,siblings)
    let actual ← climbProgram hash k (digest,steps)
    let expected ← lookup D c (cap,index)
    let ok ← equal (actual,expected)
    return ok

end Constructions.Common.Merkle
