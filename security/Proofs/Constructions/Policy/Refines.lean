module

public import Proofs.Constructions.Policy.Complete
public import Proofs.Constructions.Policy.Graph
public import constructions.Policy.Sound

/-!
# Policy: the deployed check refines the library's

`refines_iff`: on a case in the check's form, the deployed check accepts exactly when the library's check
(`Constructions.Policy.accepts`) accepts the circuit the case declares, word by word, at the auditor's limits.
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.Policy

open Finset
open InferenceOnlyVerifier.Protocol (Params Commitment Evidence)
open _root_.Constructions.Policy (Declared)

variable {p : Params} {c : Commitment} {e : Evidence} {l : Limits} {d : RegisteredCircuit}

/-- **The declaration a registered circuit decodes to**: its gates and wires, its registered inputs, each gate's width,
and its inference blocks, with one more block that holds the inputs. A gate is charged one operation, as the deployed
check counts gates. -/
def decoded (d : RegisteredCircuit) : Declared BitOp where
  circuit := describe d.D
  registered := fun b : Fin d.D.N => decide (b ∈ d.θ)
  cost := fun _ => 1
  width := d.D.w
  blocks := d.n + 1
  blockOf := blockOf d.𝓘

/-- The library's limits at the auditor's. -/
def limits (l : Limits) : _root_.Constructions.Policy.Params := ⟨l.gamma, l.num, l.den⟩

/-- A block is charged its unit's gates. -/
theorem size_eq (u : Fin d.n) : (decoded d).size u.castSucc = d.D.size (d.𝓘.gates u) := by
  show (((describe d.D).blockGates (blockOf d.𝓘) u.castSucc).map fun _ => 1).sum = _
  rw [List.map_const', List.sum_replicate, smul_eq_mul, mul_one]
  exact blockGates_length d.𝓘 u

/-- A block's fresh bits are its unit's fresh input. -/
theorem fresh_eq (u : Fin d.n) : (decoded d).fresh u.castSucc = InferenceOnly.freshInput d (d.𝓘.gates u) :=
  (List.sum_toFinset d.D.w ((describe d.D).chargedSources_nodup (fun b : Fin d.D.N => decide (b ∈ d.θ)) (blockOf d.𝓘)
    u.castSucc)).symm.trans (Finset.sum_congr (charged_unit d.𝓘 u) fun _ _ => rfl)

/-- **The library's check is the deployed bounds**: it passes the declared circuit exactly when the rate's denominator
is positive and the division meets the limits. -/
theorem check_iff_complies :
    _root_.Constructions.Policy.accepts (limits l) (decoded d) = true ↔ 0 < l.den ∧ Complies l d := by
  rw [_root_.Constructions.Policy.accepts_iff]
  refine and_congr_right fun _ => ⟨fun h u => ?_, fun h j => ?_⟩
  · have := h u.castSucc
    rwa [size_eq, fresh_eq] at this
  · induction j using Fin.lastCases with
    | last =>
      show (((describe d.D).blockGates (blockOf d.𝓘) (Fin.last d.n)).map fun _ => 1).sum ≤ _ ∧
        (((describe d.D).chargedSources (fun b : Fin d.D.N => decide (b ∈ d.θ)) (blockOf d.𝓘) (Fin.last d.n)).map
          d.D.w).sum * _ ≤ _
      rw [blockGates_last, charged_last]
      exact ⟨Nat.zero_le _, (Nat.zero_mul _).trans_le (Nat.zero_le _)⟩
    | cast u => rw [size_eq, fresh_eq]; exact h u

/-- **The refinement.** Where the deployed check accepts at limits the auditor fixed, the library's check accepts the
circuit the case declares. -/
theorem refines (ok : accepts p c e = true) (fixed : l.FixedIn p) (decl : Declares p e d) :
    _root_.Constructions.Policy.accepts (limits l) (decoded d) = true := by
  have ⟨_, _, _, hx, hi, _⟩ := decl
  exact check_iff_complies.2 ⟨(complies_iff (d := d) hx hi fixed).1, complies_of_accepts ok fixed decl⟩

/-- **The refinement, both ways**: on a case in the check's form, the deployed check accepts exactly when the library's
does. Error 0. -/
theorem refines_iff (formed : Formed p c e) (fixed : l.FixedIn p) (decl : Declares p e d) :
    accepts p c e = true ↔ _root_.Constructions.Policy.accepts (limits l) (decoded d) = true :=
  ⟨fun ok => refines ok fixed decl, fun h => complete formed fixed decl (check_iff_complies.1 h).2⟩

/-- **An accepted execution of the deployed graph**, against any prover, read a declaration whose case declares a
registered circuit, and the library's check accepts every circuit it declares. -/
theorem play_refines (σ : Rounds.Execution.Strategy) {I : Rounds.Inputs} {B : Boundary} {alpha gamma : Lean.Json}
    (fixed : l.FixedIn ⟨alpha, gamma, #[], .null, ""⟩) {prover v : Rounds.Party} (hv : v ≠ prover)
    {input : Nat → Rounds.Provider I Id} {m : Rounds.Message}
    (yes : ((σ.play prover input (declaredPolicy B alpha gamma v) fun _ => some m).run []).1 () = some [true]) :
    ∃ p c e, B.case m = some (p, c, e) ∧ (∃ r, Declares (limited alpha gamma p) e r) ∧
      ∀ r, Declares (limited alpha gamma p) e r →
        _root_.Constructions.Policy.accepts (limits l) (decoded r) = true := by
  obtain ⟨p, c, e, case_, ok, some_, -⟩ := play_accepted σ fixed hv yes
  exact ⟨p, c, e, case_, some_, fun r decl => refines ok fixed decl⟩

end Verity.Constructions.Policy
