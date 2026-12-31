module
public import verity.runtime.Endpoint
public import verity.circuits.Structured

/-! Evaluate a local gate at its definition, sharing the result across all reads. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Circuit.Program
open Dataflow.Projection
variable {Op : Nat → Type} {I O L V : Type} {src : I → L} {out : O → L}
  (net : Network (Instruction Op GatesOnly) src out)
  (eval : ∀ {n}, Op n → (Fin n → V) → V) (test : V → Bool) (x : I → V)

/-- Compute once before returning the output function. Keeping the effect
polymorphic prevents the compiler from delaying evaluation to each read. -/
@[noinline, nospecialize] def gate {M : Type → Type} [Pure M] :
    ∀ {A B}, Instruction Op GatesOnly A B → (A → V) → M (B → V)
  | _, _, .action g, args =>
    let y := eval g args
    pure fun _ => y
  | _, _, .compute w, _ => nomatch w

-- Keep the effect abstract at the call to run. Specializing it to Id here
-- lets the compiler turn the output index into one more argument to gate,
-- which repeats the computation on every read.
@[noinline, nospecialize] def runGates {M : Type → Type} [Monad M]
    {G : Nat → Type} [GateCodec G] {A B : Shape} {W : Type}
    (eval : ∀ {n}, G n → (Fin n → W) → W) (test : W → Bool)
    (p : Program G A B) (x : A.Pos → W) : M (B.Pos → W) :=
  p.graph.run (m := M) (gate eval) test x

def evaluate {G : Nat → Type} [GateCodec G] {A B : Shape} {W : Type}
    (eval : ∀ {n}, G n → (Fin n → W) → W) (test : W → Bool)
    (p : Program G A B) : (A.Pos → W) → B.Pos → W :=
  runGates (M := Id) eval test p

/-- The same single evaluation rule applies to pure programs and local gates. -/
@[csimp] theorem run_eq_evaluate : @run = @evaluate := by
  funext Op codec A B V eval test p x
  have h : @gate Op V eval Id _ = @interpret Op V eval := by
    funext A B op args
    cases op with
    | action => rfl
    | compute w => nomatch w
  unfold run evaluate runGates
  rw [h]

def stepGate : ∀ {A B}, Dataflow.LocalOp L (Instruction Op GatesOnly) A B →
    (A → V) → Endpoint L V (B → V)
  | _, _, .op g, args => gate eval g args
  | _, _, op, args => Endpoint.handle (interpret eval) op args

/-- Start the projected programs. Each local gate stores one value even if many wires read it. -/
def endpoints (l : L) : Endpoint L V (Here out l → V) :=
  (net l).run (stepGate eval) test (localValues src x l)

theorem endpoints_eq : endpoints net eval test x = start net (interpret eval) test x := by
  have h : @stepGate Op L V eval = @Endpoint.handle L V (Instruction Op GatesOnly) (@interpret Op V eval) := by
    funext A B op args
    cases op with
    | op a =>
      cases a with
      | action => rfl
      | compute w => nomatch w
    | _ => rfl
  funext l
  unfold endpoints
  rw [h]
  rfl

end Verity.Circuit.Program
