module

public import evidence.Examples.Matrix.Pearl
public import verity.protocols.policy.Inference
public import verity.protocols.accounting.compute.Nominations
public import verity.circuits.Repeat
meta import evidence.Examples.Matrix.Pearl
meta import verity.protocols.policy.Inference
meta import verity.protocols.accounting.compute.Nominations
meta import verity.circuits.Repeat

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

namespace Verity.Matrix

/-- Each tile has two word outputs. Both name the same four sources.
    The two projections are a circuit description, never two work credits. -/
inductive Op : Nat → Type where
  | project (tile : Fin 4) (raw : Bool) : Op 4

def eval (salt : Bits 8) : ∀ {n}, Op n → (Fin n → UInt8) → UInt8
  | _, .project t raw, v =>
    let out := Pearl.tile salt t v
    if raw then out.1 else out.2

abbrev Gate := Fin 16
abbrev Trace := Gate → UInt8

def raw (t : Fin 4) : Gate := ⟨8+t.val,by omega⟩
def result (t : Fin 4) : Gate := ⟨12+t.val,by omega⟩
def source (t : Fin 4) (i : Fin 4) : Gate := (Pearl.inputs t i).castAdd 8

/-- One address for every shared input. The SPOT boundary uses four
    inputs, the formed product and the result, in that order. -/
def ports (t : Fin 4) : Fin 6 → Gate :=
  Fin.addCases (m := 4) (n := 2) (motive := fun _ => Gate) (source t) (fun j => if j == 0 then raw t else result t)

private def index (i : Fin 8) : Fin 4 := ⟨i.val%4,by omega⟩

def circuit : CircuitDescription Op :=
  let ops := Repeat.map (fun i : Fin 8 => Op.project (index i) (i.val < 4))
    (fun i => Pearl.inputs (index i))
  { ops with
    parts := .group fun t : Fin 4 =>
      let outputs := [raw t, result t]
      SelectionTree.leaf outputs outputs }

/-- The circuit is fixed for this construction. A nomination names a
    pair of projections of the designated operation, in port order. -/
def validTiles (ts : List (Fin 4)) : Bool :=
  Compute.checkNominations circuit (fun path q => match path with
    | [i] => if h : i < 4 then
        let t := (⟨i,h⟩ : Fin 4)
        let ins := List.ofFn (source t)
        q.inputs == ins ++ ins && q.outputs == [raw t,result t]
      else false
    | _ => false) (ts.map fun t => [t.val])

/-- The four B entries occupy input gates 4 through 7. The verifier
    checks these addresses and policy consults the same assignment. -/
def registeredInput (i : Fin 4) : Gate := (Fin.natAdd 4 i).castAdd 8

def registeredAt (g : Gate) : Option (Fin 4) :=
  (List.finRange 4).find? fun i => registeredInput i == g

theorem registeredAt_iff : ∀ (g : Gate) (i : Fin 4),
    registeredAt g = some i ↔ g = registeredInput i := by decide

/-- Group by A row independently of the tiling used for sampling. -/
def policy (maxOps maxInputs : Nat) :=
  circuit.policy (fun g => (registeredAt g).isSome)
    (fun g => (⟨g.val % 4 / 2,by omega⟩ : Fin 2)) maxOps maxInputs

def correct (salt : Bits 8) (t : Fin 4) (τ : Trace) :=
  circuit.correctAt (eval salt) τ (raw t) ∧ circuit.correctAt (eval salt) τ (result t)

theorem check_iff (salt : Bits 8) (t : Fin 4) (τ : Trace) :
    Pearl.checkTile salt t (τ ∘ ports t) = true ↔ correct salt t τ := by
  simp only [Pearl.checkTile,decide_eq_true_eq,Prod.ext_iff,Function.comp_apply,ports,Fin.addCases_left]
  change (τ (raw t) = (Pearl.tile salt t (τ ∘ source t)).1 ∧ τ (result t) = (Pearl.tile salt t (τ ∘ source t)).2) ↔ _
  have eq (g : Gate) (h : 8 ≤ g.val) (isRaw : Bool) (idx : (g.val - 8) % 4 = t.val)
      (flag : decide (g.val - 8 < 4) = isRaw) :
      circuit.correctAt (eval salt) τ g ↔
        τ g = (if isRaw then (Pearl.tile salt t (τ ∘ source t)).1 else
          (Pearl.tile salt t (τ ∘ source t)).2) := by
    have gate : circuit.gate g = .apply (.project t isRaw)
        (fun i => (Pearl.inputs t i).castLE h) := by
      have ht : index ⟨g.val - 8,by omega⟩ = t := Fin.ext idx
      simp only [circuit,Repeat.map,Repeat.scan, Repeat.ofOperations,dite_eq_right (Nat.not_lt.mpr h),ht,flag]
      rfl
    unfold CircuitDescription.correctAt
    rw [gate]
    rfl
  have r := eq (raw t) (by unfold raw; simp) true
    (by unfold raw; simp [Nat.mod_eq_of_lt t.isLt]) (by simp [raw])
  have y := eq (result t) (by unfold result; simp; omega) false
    (by change (12 + t.val - 8) % 4 = _; omega) (by apply decide_eq_false; change ¬(12 + t.val - 8 < 4); omega)
  exact (and_congr r y).symm

#guard validTiles (List.finRange 4) && !validTiles [1,1] && policy 4 2 && !policy 4 1
end Verity.Matrix
