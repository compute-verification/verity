import evidence.Constructions.Flock.Verifier.Statement

/-! A test reference. It reads the prover's private openings, evaluates the
    circuit and checks the pinned relation directly. No verifier calls it. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Reference
open Verity.Security

/-- Evaluate every gate once, in circuit order. -/
def evaluate (C : CircuitDescription Op) (input : Nat → Bool) : Array Bool :=
  (List.finRange C.size).foldl (fun values g =>
    values.push (match C.gate g with
      | .input => input g.val
      | .apply op src => op.eval fun i => values.getD (src i).val false)) (Array.mkEmpty C.size)

def follows (C : CircuitDescription Op) (τ : C.Trace) (g : C.Gate) : Bool :=
  match C.gate g with
  | .input => true
  | .apply op src => τ g == op.eval fun i => τ ((src i).castLE (Nat.le_of_lt g.isLt))

def gates (C : CircuitDescription Op) (claimed : C.Gate → Bool) (τ : C.Trace) : Bool :=
  (List.finRange C.size).all fun g => !claimed g || follows C τ g

def opens {C : CircuitDescription Op} (p : Port C.Gate) (commitment : Bits 1024) (τ : C.Trace)
    (salt : Bits 1536) : Bool :=
  let bytes := rowBytes (p.read τ) salt
  (List.finRange 1024).all fun i => bitsOf 1024 bytes i == commitment i

variable {C : CircuitDescription Op} (s : CircuitStatement C rowCommitment)

def ports (w : s.Witness) : Bool :=
  (List.finRange s.ports.length).all fun i => opens (s.ports.get i).1 (s.ports.get i).2 w.trace (w.blind i)

/-- What the two checks establish is the pinned relation itself. -/
theorem holds (claimed : C.Gate → Bool) (all : ∀ g, s.inside g → claimed g = true) (w : s.Witness)
    (equations : gates C claimed w.trace = true) (opened : ports s w = true) : s.Holds Op.eval w := by
  constructor
  · intro g inside
    have h := List.all_eq_true.mp equations g (List.mem_finRange g)
    simp only [all g inside, Bool.not_true, Bool.false_or] at h
    change C.correctAt Op.eval w.trace g
    unfold CircuitDescription.correctAt
    unfold follows at h
    split at h <;> simp_all
  · intro i
    have h := List.all_eq_true.mp opened i (List.mem_finRange i)
    funext j
    exact eq_of_beq (List.all_eq_true.mp h j (List.mem_finRange j))

end Verity.Flock.Argument.Reference
