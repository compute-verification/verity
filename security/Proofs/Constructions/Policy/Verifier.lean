module

public import InferenceOnlyVerifier.Protocol
public import Proofs.Constructions.Outcome
public import Proofs.Constructions.Policy.Relation
public import Proofs.Core.Expand
public import verity.circuits.Evaluation
public import Properties.InferenceOnly.Desc

/-!
# The verifier, and the statement it reads

`accepts` is the deployed check. `describe` is a one-bit circuit in Core's gate language. The deployed Program fixes a
circuit's gates, widths, inputs and wires (`LaysOut`), and leaves its operations to the primitives, so the statement
is a function of a registered circuit the Program lays out (`Declares`), read bit by bit.
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.Policy

open InferenceOnlyVerifier (natOf?)
open InferenceOnlyVerifier.Protocol (Params Commitment Evidence instanceOf)
open InferenceOnlyVerifier.Properties (Expands Parses LaysOut Names Divides)

/-- **The verifier**: the deployed protocol's check accepts. -/
def accepts (p : Params) (c : Commitment) (e : Evidence) : Bool :=
  accepted (InferenceOnlyVerifier.Protocol.check p c e)

/-! ## A one-bit circuit in Core's gate language -/

/-- An operation: a function of the bits on its wires. -/
abbrev BitOp (n : ℕ) := (Fin n → Bool) → Bool

variable (C : Circuit)

/-- Gate `g`'s wires, in the order of the gates they name. -/
def wire (g : Fin C.N) (i : Fin (C.reads g).card) : Fin g.val :=
  ⟨(C.reads g).orderEmbOfFin rfl i, C.reads_lt g _ (Finset.orderEmbOfFin_mem _ rfl i)⟩

/-- The bits on `g`'s wires as values of the gates `g` reads. -/
def onWires (g : Fin C.N) (v : Fin (C.reads g).card → Bool) : C.Trace := fun a =>
  if h : a ∈ C.reads g then BitVec.ofNat _ (v (((C.reads g).orderIsoOfFin rfl).symm ⟨a, h⟩)).toNat else 0

/-- **A one-bit circuit as Core's description**: the same gates, inputs, wires and outputs. -/
def describe : CircuitDescription BitOp where
  size := C.N
  gate g := if C.isInput g then .input else .apply (fun v => (C.op g (onWires C g v)).getLsbD 0) (wire C g)
  outputCount := C.outputs.card
  output := C.outputs.orderEmbOfFin rfl

theorem computed_describe (g : Fin C.N) : (describe C).computed g = !C.isInput g := by
  unfold CircuitDescription.computed describe
  cases h : C.isInput g <;> simp [h]

theorem mem_sources_describe (g a : Fin C.N) : a ∈ (describe C).sources g ↔ a ∈ C.reads g := by
  unfold CircuitDescription.sources describe
  cases h : C.isInput g
  · simp only [h, Bool.false_eq_true, ↓reduceIte, List.mem_ofFn]
    rw [← Finset.mem_coe, ← Finset.range_orderEmbOfFin (C.reads g) rfl]
    exact Iff.rfl
  · simp [h, C.input_reads g h]

/-- **The description computes the circuit.** -/
theorem evaluate_describe (one : ∀ g, C.w g = 1) (a : C.Trace) :
    (describe C).evaluate (fun op x => op x) (fun g : Fin C.N => (a g).getLsbD 0) =
      fun g : Fin C.N => (C.eval a g).getLsbD 0 := by
  refine CircuitDescription.evaluate_eq _ _ _ _ (fun g => ?_) fun g h => ?_
  · unfold CircuitDescription.correctAt describe
    cases h : C.isInput g
    · simp only [h, Bool.false_eq_true, ↓reduceIte]
      rw [C.eval_op a h]
      refine congrArg (·.getLsbD 0) (C.op_congr g _ _ fun b hb => BitVec.eq_of_getLsbD_eq fun i hi => ?_)
      obtain rfl : i = 0 := by have := one b; omega
      have hq : (C.reads g).orderEmbOfFin rfl (((C.reads g).orderIsoOfFin rfl).symm ⟨b, hb⟩) = b :=
        congrArg Subtype.val (((C.reads g).orderIsoOfFin rfl).apply_symm_apply ⟨b, hb⟩)
      simp only [onWires, hb, ↓reduceDIte]
      refine Eq.trans ?_ (congrArg (fun v : Bool => (BitVec.ofNat (C.w b) v.toNat).getLsbD 0)
        (congrArg (fun x : Fin C.N => (C.eval a x).getLsbD 0) (Fin.ext (congrArg Fin.val hq)))).symm
      cases (C.eval a b).getLsbD 0 <;> simp [hi]
    · simp [h]
  · have h : C.isInput g = true := by simpa [computed_describe C g] using h
    exact congrArg (·.getLsbD 0) (C.eval_input a h).symm

/-- A partition's units as Core's blocks, with one more block that holds the inputs and no operation. -/
def blockOf {C : Circuit} {n : ℕ} (P : Partition C n) (g : (describe C).Gate) : Fin (n + 1) :=
  ((P.unit g).map Fin.castSucc).getD (Fin.last n)

/-! ## The statement -/

/-- **The auditor's limits**: at most `gamma` gates a block, `num / den` fresh bits a gate, and gates of at most
`width` bits. -/
structure Limits where
  gamma : ℕ
  num : ℕ
  den : ℕ
  width : ℕ

/-- The parameters carry the limits the auditor fixed. -/
def Limits.FixedIn (l : Limits) (p : Params) : Prop :=
  natOf? p.gamma = some l.gamma ∧ ∃ a b, p.alpha = .arr #[a, b] ∧ natOf? a = some l.num ∧ natOf? b = some l.den

/-- **The statement of a registered circuit**: its bits, registered where their gate is. `ops = gamma * width` counts
bit operations, a gate of `w` bits being `w` of them, and `fresh = num * gamma / den` counts bits. The deployed `gamma`
counts word-level gates and its fresh input is already in bits, so both state one bound: a block of at most `gamma`
gates reads at most `(num / den) * gamma` fresh bits. The deployed `ExpandComplies` instead applies the rate to the
expanded block, and so allows `width` times as many. -/
def statement (l : Limits) (d : RegisteredCircuit) : Statement where
  Op := BitOp
  D := describe d.expand.D
  registered := fun b : Fin d.expand.D.N => decide (b ∈ d.expand.θ)
  ops := l.gamma * l.width
  fresh := l.num * l.gamma / l.den

/-- The declared division, bit by bit. -/
def division (l : Limits) (d : RegisteredCircuit) : (statement l d).Witness := ⟨d.n + 1, blockOf d.𝓘.expand⟩

/-- **`d` is what the parameters and the evidence declare**: the Program lays out its circuit, `theta` names its
registered gates and `owner` its inference blocks, root node by root node (`Expands`). -/
def Declares (p : Params) (e : Evidence) (d : RegisteredCircuit) : Prop :=
  ∃ P j i, Expands (instanceOf p e) j ∧ Parses j i ∧ Flock.Program.decode i.program.toUTF8 = .ok P ∧
    LaysOut P d.D ∧ Names i.theta d.θ ∧ Divides i.owner d.𝓘

end Verity.Constructions.Policy
