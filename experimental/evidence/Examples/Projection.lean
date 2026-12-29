module

public import verity.circuits.Growth
public import evidence.Examples.RoPE
public import verity.protocols.policy.Inference

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

/- Word-level CPU workload. Two 1024-term dot products consume disjoint
   halves of the rotation outputs and the very same registered vector.
   The block budgets here count words and operations, not Boolean gates. -/
namespace Verity.Example.Projection

inductive Op : Nat → Type where
  | rotate {n : Nat} (op : RoPE.Op n) : Op n
  | dot : Op 2048

abbrev Address := Fin 6146

private def heads : CircuitDescription Op :=
  { RoPE.circuit with
    gate := fun g => match RoPE.circuit.gate g with
      | .input => .input
      | .apply op inputs => .apply (.rotate op) inputs }

private def source (j : Fin 2) (k : Fin 2048) : Fin 6144 :=
  let word : Fin 64 := ⟨k.val%64,by omega⟩
  if h : k.val < 1024 then RoPE.gate ⟨16*j.val+k.val/64,by omega⟩ 2 word
  else RoPE.gate ⟨(k.val-1024)/64,by omega⟩ 1 word

/-- Composition supplies the paths [0,h] and [1,j] and rewires the
    product inputs to the original gates. Only the products are exported. -/
def circuit : CircuitDescription Op :=
  let dots := Repeat.map (fun _ : Fin 2 => Op.dot) source
  let joined := heads.append dots (m := 6144) (fun i => i) (by change 6144 ≤ 6144+2; decide) (by
    intro j
    exact dite_eq_left j.isLt)
  { joined with outputCount := 2, output := fun j => heads.later dots (m := 6144) id (dots.output j) }

def registered (a : Address) : Bool := 2048 ≤ a.val && a.val < 3072

def block (a : Address) : Fin 34 :=
  if a.val < 6144 then ⟨a.val / 64 % 32,by omega⟩
  else ⟨32+(a.val-6144),by omega⟩

def policy (c k : Nat) := circuit.policy registered block c k

end Verity.Example.Projection
