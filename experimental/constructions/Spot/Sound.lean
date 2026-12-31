module

public import constructions.Spot.Reference
public import security.Proofs.Protocols.SPOT.Extracted

/-! What acceptance establishes, counted over the runs of the stages: one theorem for every sequence
    of stages, any prover and any base argument.

    The prover does not appear: `accepted`, `value` and `bad` are any functions of the run, so the
    prover's messages may depend on everything it has seen, and the sessions of the base argument on
    one another. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.Spot
open Verity Verity.Security Common
variable {C B Q E V : Type} {d : Design C B} {kid : B → B → Prop} {coins : List (List C)}
  {condition : (B → Prop) → Prop} {n : Nat}

/-- COUNT. Coverage with the runs it does not explain charged apart: when the initial mask meets the condition, the runs
    in `one` are at most n for each trial and those in `exception`. -/
theorem Coverage.bound (coverage : Coverage d kid coins condition n) (bad : List C → B → Prop)
    (forced : PropagatesErrors d kid coins.length bad) (trials : List Q) (one exception : List C × Q → Prop)
    (checked : ∀ u ∈ joint coins trials, one u → ¬exception u → Clean d bad u.1) :
    ¬condition (bad []) ∨
      hits (joint coins trials) one ≤ n * trials.length + hits (joint coins trials) exception := by
  by_cases meets : condition (bad [])
  · right
    rw [hits.restrict]
    refine Nat.le_trans (hits.split (b := fun u => Clean d bad u.1) (c := exception) _ fun u ⟨mem, yes⟩ =>
      Classical.byCases (fun e : exception u => .inr e) fun e => .inl (checked u mem yes e))
      (Nat.add_le_add_right ?_ _)
    show hits ((vectors coins).flatMap fun t => trials.map (Prod.mk t)) _ ≤ _
    rw [hits.columns, Nat.mul_comm, ← sum_const]
    exact sum_le _ fun _ _ => coverage bad meets forced
  · exact .inl meets

variable (table : List C → List E) (value : E → List C × Q → Option V) (trials : List Q)
  (ref : List C → List (List C) → E → Option V)

/-- **SPOT over a sequence of stages.** COUNT over the runs: every sequence of challenges under every
    trial. Fix a design with coverage n, the sets of incorrect blocks `bad` (each fixed by the
    challenges before it, with `PropagatesErrors`), the entries `table` lists after each challenge, any function of the
    challenges so far, and a reference for each that few runs depart from (`reference_few`: the runs fix one). Suppose that on ONE run that is
    accepted, is outside `exception`, and exhibits for each entry along its challenges the entry's
    reference or nothing, the last selection holds no incorrect block (`explains`). Let β count the
    runs that stray from a reference. Then β² is at most the number of entries times the pairs of runs
    that share an entry and exhibit two values for it, and either the start falls outside the condition, or the
    accepted runs are at most n for each trial, the accepted runs in `exception`, and β. Each term is
    paid once for all the stages. -/
theorem sound (coverage : Coverage d kid coins condition n) (bad : List C → B → Prop)
    (forced : PropagatesErrors d kid coins.length bad) (few : Few table value trials ref coins)
    (accepted exception : List C × Q → Prop)
    (explains : ∀ u ∈ joint coins trials, accepted u → ¬exception u →
      ¬Strays table value ref coins [] u → Clean d bad u.1) :
    let β := hits (joint coins trials) (Strays table value ref coins [])
    β * β ≤ (slots table coins []).length * ((slots table coins []).map (colliding value trials)).sum ∧
      (¬condition (bad []) ∨ hits (joint coins trials) accepted ≤
        n * trials.length + hits (joint coins trials) (fun u => accepted u ∧ exception u) + β) := by
  refine ⟨strays_collide table value trials ref coins few, ?_⟩
  rcases coverage.bound bad forced trials accepted
      (fun u => (accepted u ∧ exception u) ∨ Strays table value ref coins [] u)
      (fun u mem yes none => explains u mem yes (fun e => none (.inl ⟨yes, e⟩)) fun s => none (.inr s))
    with safe | rare
  · exact .inl safe
  · exact .inr (Nat.le_trans rare (by
      have := hits.split (joint coins trials) (a := fun u => (accepted u ∧ exception u) ∨
        Strays table value ref coins [] u) (b := fun u => accepted u ∧ exception u)
        (c := Strays table value ref coins []) fun _ h => h
      omega))

/-- COUNT. A coverage rate over the sequences of challenges is the same rate over the runs. -/
theorem allowance_joint (δ : ErrorRate) (coins : List (List C)) (trials : List Q) :
    δ.allowance (vectors coins).length * trials.length ≤ δ.allowance (joint coins trials).length := by
  rw [Nat.mul_comm, joint_length]
  exact δ.allowance_mul _ _

/-- **The rate form.** COUNT. With coverage at rate δ of the sequences of challenges, either the
    start falls outside the condition, or the accepted runs are at most the share δ of all the runs, the accepted
    runs in `exception`, and β. Divided by the number of runs: the share of accepted runs is at most
    1 − coverage, the base argument's knowledge error and the share of runs that stray, whose square
    is at most the number of entries times the share of colliding pairs. -/
theorem sound_rate {δ : ErrorRate} (coverage : Coverage d kid coins condition (δ.allowance (vectors coins).length))
    (bad : List C → B → Prop) (forced : PropagatesErrors d kid coins.length bad) (few : Few table value trials ref coins)
    (accepted exception : List C × Q → Prop)
    (explains : ∀ u ∈ joint coins trials, accepted u → ¬exception u →
      ¬Strays table value ref coins [] u → Clean d bad u.1) :
    let β := hits (joint coins trials) (Strays table value ref coins [])
    β * β ≤ (slots table coins []).length * ((slots table coins []).map (colliding value trials)).sum ∧
      (¬condition (bad []) ∨ hits (joint coins trials) accepted ≤ δ.allowance (joint coins trials).length +
        hits (joint coins trials) (fun u => accepted u ∧ exception u) + β) := by
  have total := sound table value trials ref coverage bad forced few accepted exception explains
  have rate := allowance_joint δ coins trials
  exact ⟨total.1, total.2.imp id fun rare => by omega⟩

end Constructions.Spot
