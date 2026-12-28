import constructions.Spot.Reference

/-! What acceptance establishes, counted over the runs of the stages: one theorem for every sequence
    of stages, any prover and any base argument.

    The prover does not appear: `accepted`, `value` and `bad` are any functions of the run, so the
    prover's messages may depend on everything it has seen, and the sessions of the base argument on
    one another. -/
set_option autoImplicit false
namespace Spot
open Verity Verity.Security
variable {C B Q E V : Type} {d : Design C B} {kid : B → B → Prop} {coins : List (List C)}
  {harmful : (B → Prop) → Prop} {n : Nat}

/-- COUNT. Coverage with the runs it does not explain charged apart: from a harmful start, the runs
    in `one` are at most n for each trial and those in `exception`. -/
theorem Coverage.bound (coverage : Coverage d kid coins harmful n) (bad : List C → B → Prop)
    (forced : Forced d kid coins.length bad) (trials : List Q) (one exception : List C × Q → Prop)
    (checked : ∀ u ∈ joint coins trials, one u → ¬exception u → Clean d bad u.1) :
    ¬harmful (bad []) ∨
      hits (joint coins trials) one ≤ n * trials.length + hits (joint coins trials) exception := by
  by_cases harm : harmful (bad [])
  · right
    rw [hits.restrict]
    refine Nat.le_trans (hits.split (b := fun u => Clean d bad u.1) (c := exception) _ fun u ⟨mem, yes⟩ =>
      Classical.byCases (fun e : exception u => .inr e) fun e => .inl (checked u mem yes e))
      (Nat.add_le_add_right ?_ _)
    show hits ((runs coins).flatMap fun t => trials.map (Prod.mk t)) _ ≤ _
    rw [hits.columns, Nat.mul_comm, ← sum_const]
    exact sum_le _ fun _ _ => coverage bad harm forced
  · exact .inl harm

variable (table : List C → List E) (value : E → List C × Q → Option V) (trials : List Q)

/-- **SPOT over a sequence of stages.** COUNT over the runs: every sequence of challenges under every
    trial. Fix a design with coverage n, the sets of incorrect blocks `bad` (each fixed by the
    challenges before it, with `Forced`), and the entries each reply commits. Suppose that on ONE run
    that is accepted, is outside `exception`, and exhibits for each entry along its challenges the
    entry's reference or nothing, the last selection holds no incorrect block (`explains`). Then either
    the start is not harmful, or the accepted runs are at most n for each trial, the accepted runs in
    `exception`, and β, where β² is at most the number of entries times the pairs of runs that share an
    entry and exhibit two values for it. Each term is paid once for all the stages. -/
theorem sound (coverage : Coverage d kid coins harmful n) (bad : List C → B → Prop)
    (forced : Forced d kid coins.length bad) (accepted exception : List C × Q → Prop)
    (explains : ∀ u ∈ joint coins trials, accepted u → ¬exception u →
      ¬Strays table value trials coins [] u → Clean d bad u.1) :
    ∃ β, β * β ≤ (slots table coins []).length * ((slots table coins []).map (colliding value trials)).sum ∧
      (¬harmful (bad []) ∨ hits (joint coins trials) accepted ≤
        n * trials.length + hits (joint coins trials) (fun u => accepted u ∧ exception u) + β) := by
  obtain ⟨β, small, few⟩ := strays_collide table value trials coins
  refine ⟨β, small, ?_⟩
  rcases coverage.bound bad forced trials accepted
      (fun u => (accepted u ∧ exception u) ∨ Strays table value trials coins [] u)
      (fun u mem yes none => explains u mem yes (fun e => none (.inl ⟨yes, e⟩)) fun s => none (.inr s))
    with safe | rare
  · exact .inl safe
  · exact .inr (Nat.le_trans rare (by
      have := hits.split (joint coins trials) (a := fun u => (accepted u ∧ exception u) ∨
        Strays table value trials coins [] u) (b := fun u => accepted u ∧ exception u)
        (c := Strays table value trials coins []) fun _ h => h
      omega))

end Spot
