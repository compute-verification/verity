module

public import evidence.Examples.Matrix.Batch
public import evidence.Examples.Matrix.Memory
public import evidence.Constructions.Link

@[expose] public section

namespace Verity.Matrix
abbrev Net := Link.Observation 16
abbrev Registration := Fin 4 → Bits 16
abbrev Private := Bits 8 → Table

def register (data : Store.Data) : Registration :=
  fun j => (Rows.encode (⟨data (Fin.natAdd 4 j),fun _ => false⟩ : Rows.Row 8 8)).get

def pinned (reg : Registration) (d : Declaration) : Bool :=
  (List.finRange 4).all fun j => (List.finRange 16).all fun k =>
    root d (registeredInput j) k == reg j k

def first (bits : Bits 2) : Fin 4 :=
  if bits 0 then (if bits 1 then 3 else 2) else (if bits 1 then 1 else 0)

def sampleBits (i : Fin 4) : Bits 2 :=
  fun j => if j == 0 then i.val ≥ 2 else i.val % 2 == 1

theorem sampledIndex (i : Fin 4) : first (sampleBits i) = i := by revert i; decide

def declare (salt : Bits 8) (w : Private) := Rows.publish Rows.encode (w salt).get

def valid (_ : Request) := validTiles (List.finRange 4) && policy 4 2

namespace Example

def bits (x : UInt8) : Bits 8 := fun i => x.toBitVec.getLsbD i.val

/-- The 256-bit port example sends eight operands, four salted products
    and four results. Each tile computes its product and result together. -/
def compute (input : Store.Data) : Private := fun salt =>
  let ys := Vector.ofFn (Pearl.honest salt (byte ∘ input))
  Vector.ofFn fun g =>
    let value := if h : g.val < 8 then input ⟨g.val,h⟩ else
      let y := ys[g.val%4]'(by omega)
      bits (if g.val < 12 then y.1 else y.2)
    ⟨value,fun _ => false⟩

end Example
end Verity.Matrix
