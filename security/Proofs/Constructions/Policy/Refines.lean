import Proofs.Constructions.Policy.Complete
import Proofs.Constructions.Policy.Graph
import constructions.Policy.Sound

/-!
# Policy: the deployed check refines the library's

`refines_iff`: on a case in the check's form, the deployed check accepts exactly when the library's check
(`Constructions.Policy.accepts`) accepts the circuit the case declares, word by word, at the auditor's limits.
-/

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

/-- The block of the inputs computes nothing. -/
theorem size_eq (j : Fin (d.n + 1)) : (decoded d).size j = ((decoded d).gates j).length := by
  show (((decoded d).gates j).map fun _ => 1).sum = _
  simp

theorem last_gates : (decoded d).gates (Fin.last d.n) = [] := by
  refine List.eq_nil_iff_forall_not_mem.2 fun g hg => ?_
  obtain ⟨u, -, hj⟩ := (mem_block d.𝓘 g _).1 ((CircuitDescription.mem_blockGates ..).1 hg)
  exact absurd hj (Fin.castSucc_lt_last u).ne'

theorem last_fresh : (decoded d).fresh (Fin.last d.n) = 0 := by
  have : (decoded d).circuit.chargedSources (decoded d).registered (decoded d).blockOf (Fin.last d.n) = [] := by
    refine List.eq_nil_iff_forall_not_mem.2 fun g hg => ?_
    obtain ⟨⟨r, inside, -⟩, -⟩ := (CircuitDescription.mem_chargedSources ..).1 hg
    obtain ⟨u, -, hj⟩ := (mem_block d.𝓘 r _).1 inside
    exact absurd hj (Fin.castSucc_lt_last u).ne'
  simp [Declared.fresh, this]

/-- A gate computes in a unit's block exactly when it is the unit's. -/
theorem mem_unit {C : Circuit} {n : ℕ} (P : Partition C n) (x : Fin C.N) (u : Fin n) :
    ((describe C).computed x = true ∧ blockOf P x = u.castSucc) ↔ x ∈ P.gates u :=
  (mem_block P x _).trans ⟨fun ⟨_, hv, hj⟩ => mem_gates.2 (Fin.castSucc_injective _ hj ▸ hv),
    fun h => ⟨u, mem_gates.1 h, rfl⟩⟩

/-- A block's gates are its unit's. -/
theorem gates_length (u : Fin d.n) : ((decoded d).gates u.castSucc).length = d.D.size (d.𝓘.gates u) := by
  have nd : ((describe d.D).blockGates (blockOf d.𝓘) u.castSucc).Nodup := (List.nodup_finRange _).filter _
  have eq : List.toFinset (α := Fin d.D.N) ((describe d.D).blockGates (blockOf d.𝓘) u.castSucc) = d.𝓘.gates u := by
    ext g
    exact List.mem_toFinset.trans (((describe d.D).mem_blockGates _ _ g).trans (mem_unit d.𝓘 g u))
  exact (List.toFinset_card_of_nodup nd).symm.trans (congrArg Finset.card eq)

/-- A block's fresh bits are its unit's fresh input. -/
theorem fresh_eq (u : Fin d.n) : (decoded d).fresh u.castSucc = InferenceOnly.freshInput d (d.𝓘.gates u) := by
  have nd := (describe d.D).chargedSources_nodup (fun b : Fin d.D.N => decide (b ∈ d.θ)) (blockOf d.𝓘) u.castSucc
  have eq : List.toFinset (α := Fin d.D.N)
      ((describe d.D).chargedSources (fun b : Fin d.D.N => decide (b ∈ d.θ)) (blockOf d.𝓘) u.castSucc) =
      d.D.into (d.𝓘.gates u) \ d.θ := by
    ext g
    refine List.mem_toFinset.trans (((describe d.D).mem_chargedSources _ _ _ g).trans ?_)
    constructor
    · rintro ⟨⟨r, inside, read⟩, paid⟩
      have out : g ∉ d.𝓘.gates u := fun hg => by
        obtain ⟨op, same⟩ := (mem_unit d.𝓘 g u).2 hg
        rw [ite_eq_left op] at paid
        exact paid same
      refine mem_sdiff.2 ⟨mem_filter.2 ⟨mem_univ _, out, r, (mem_unit d.𝓘 r u).1 inside,
        (mem_sources_describe _ r g).1 read⟩, fun hθ => ?_⟩
      have op : (describe d.D).computed g = false := by rw [computed_describe d.D g, d.θ_input g hθ]; rfl
      rw [ite_eq_right (by simp [op])] at paid
      simp [hθ] at paid
    · intro h
      obtain ⟨into, fresh⟩ := mem_sdiff.1 h
      obtain ⟨-, out, r, hr, read⟩ := mem_filter.1 into
      refine ⟨⟨r, (mem_unit d.𝓘 r u).2 hr, (mem_sources_describe _ r g).2 read⟩, ?_⟩
      split
      · rename_i op
        exact fun same => out ((mem_unit d.𝓘 g u).1 ⟨op, same⟩)
      · simp [fresh]
  exact (List.sum_toFinset d.D.w nd).symm.trans (Finset.sum_congr eq fun _ _ => rfl)

/-- **The library's check is the deployed bounds**: it passes the declared circuit exactly when the rate's denominator
is positive and the division meets the limits. -/
theorem check_iff_complies :
    _root_.Constructions.Policy.accepts (limits l) (decoded d) = true ↔ 0 < l.den ∧ Complies l d := by
  rw [_root_.Constructions.Policy.accepts_iff]
  refine and_congr_right fun _ => ⟨fun h u => ?_, fun h j => ?_⟩
  · have := h u.castSucc
    rwa [size_eq, gates_length, fresh_eq] at this
  · induction j using Fin.lastCases with
    | last => simp [size_eq, last_gates, last_fresh]
    | cast u => rw [size_eq, gates_length, fresh_eq]; exact h u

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

/-- **An accepted execution of the deployed graph**, against any strategy, read a declaration whose case declares a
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
