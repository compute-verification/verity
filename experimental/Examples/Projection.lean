import Examples.RoPE
import Policy

/- Word-level CPU workload. Two 1024-term dot products consume disjoint
   halves of the rotation outputs and the very same registered vector.
   The block budgets here count words and operations, not Boolean gates. -/
namespace Verity.Example.Projection

inductive Op : Nat → Type where
  | rotate {n : Nat} (op : RoPE.Op n) : Op n
  | dot : Op 2048

abbrev Address := Fin 6146

def result (j : Fin 2) : Address := ⟨6144+j.val,by omega⟩

def source (j : Fin 2) (k : Fin 2048) : Fin 6144 :=
  if h : k.val < 1024 then ⟨4096+1024*j.val+k.val,by omega⟩
  else ⟨2048+(k.val-1024),by omega⟩

/-- Paths [0,h] identify heads. Paths [1,j] identify products. -/
def circuit : CircuitDescription Op where
  size := 6146
  gate g :=
    if h : g.val < 6144 then
      match RoPE.circuit.gate ⟨g.val,h⟩ with
      | .input => .input
      | .apply op inputs => .apply (.rotate op) inputs
    else
      let j : Fin 2 := ⟨g.val-6144,by omega⟩
      .apply .dot fun k => (source j k).castLE (by omega)
  outputCount := 2
  output := result
  locate
    | [0,h] => do
      let (ops,outs) ← RoPE.circuit.locate [h]
      return (ops.map (·.castAdd 2),outs.map (·.castAdd 2))
    | [1,j] => if h : j < 2 then
        let g := result ⟨j,h⟩
        some ([g],[g])
      else none
    | _ => none

def registered (a : Address) : Bool := 2048 ≤ a.val && a.val < 3072

def block (a : Address) : Fin 34 :=
  if a.val < 6144 then ⟨a.val / 64 % 32,by omega⟩
  else ⟨32+(a.val-6144),by omega⟩

def policy (c k : Nat) := circuit.policy registered block c k

end Verity.Example.Projection
