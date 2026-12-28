import constructions.Spot.Design
import security.Proofs.Protocols.Reference

/-! The references the runs fix for the commitments of every stage, and the count of the runs that
    depart from one, by induction on the stages.

    A run is a sequence of challenges and an outcome of whatever further randomness the run has: the
    base argument's coins in every session, an extractor's seed. `table h` lists the entries committed
    once the challenges h are known (`table []` holds the declaration's), and `value e u` is what run u
    exhibits for entry e, if anything. -/
set_option autoImplicit false
namespace Spot
open Verity Verity.Security
variable {C Q E V : Type}

/-- The runs whose challenges start with h, the stages `rest` remaining. -/
def extend (h : List C) (rest : List (List C)) (trials : List Q) : List (List C × Q) :=
  (runs rest).flatMap fun t => trials.map (Prod.mk (h ++ t))

/-- Every run of the stages: each sequence of challenges under each trial. -/
abbrev joint (coins : List (List C)) (trials : List Q) : List (List C × Q) := extend [] coins trials

theorem extend_cons (h : List C) (cs : List C) (rest : List (List C)) (trials : List Q) :
    extend h (cs :: rest) trials = cs.flatMap fun c => extend (h ++ [c]) rest trials := by
  show ((cs.flatMap fun c => (runs rest).map (c :: ·)).flatMap fun t => trials.map (Prod.mk (h ++ t))) = _
  rw [List.flatMap_assoc]
  congr 1
  funext c
  unfold extend
  rw [List.flatMap_map]
  simp

theorem joint_length (coins : List (List C)) (trials : List Q) :
    (joint coins trials).length = (runs coins).length * trials.length := by
  unfold joint extend
  simp only [List.length_flatMap, List.length_map]
  exact sum_const _ _

private theorem sum_flatMap {I J : Type} (l : List I) (f : I → List J) (g : J → Nat) :
    ((l.flatMap f).map g).sum = (l.map fun i => ((f i).map g).sum).sum := by
  induction l with
  | nil => rfl
  | cons i l ih => simp [ih]

variable (table : List C → List E) (value : E → List C × Q → Option V) (trials : List Q)

/-- The reference of an entry committed after the challenges h: the value the fewest of the runs
    that start with h depart from (Core's `mode`). It reads no later challenge. -/
noncomputable def reference (h : List C) (rest : List (List C)) (e : E) : Option V :=
  mode (value e) (extend h rest trials)

/-- The run exhibits, for an entry committed along its own challenges, a value other than the
    entry's reference. -/
def Strays : List (List C) → List C → List C × Q → Prop
  | [], h, u => ∃ e ∈ table h, departs (value e) (reference value trials h [] e) u
  | cs :: rest, h, u => (∃ e ∈ table h, departs (value e) (reference value trials h (cs :: rest) e) u) ∨
      ∃ c, u.1[h.length]? = some c ∧ Strays rest (h ++ [c]) u

/-- Every committed entry with the challenges it is committed after and the stages that remain. -/
def slots : List (List C) → List C → List ((List C × List (List C)) × E)
  | [], h => (table h).map (Prod.mk (h, []))
  | cs :: rest, h => (table h).map (Prod.mk (h, cs :: rest)) ++ cs.flatMap fun c => slots rest (h ++ [c])

/-- The runs that share an entry and depart from its reference. -/
noncomputable def departing (s : (List C × List (List C)) × E) : Nat :=
  hits (extend s.1.1 s.1.2 trials) (departs (value s.2) (reference value trials s.1.1 s.1.2 s.2))

/-- The ordered pairs of runs that share an entry and exhibit two values for it. Each is a pair of
    openings of one commitment: a collision, found by running the experiment twice. -/
noncomputable def colliding (s : (List C × List (List C)) × E) : Nat :=
  hits (twice (extend s.1.1 s.1.2 trials)) (collide (value s.2))

/-- COUNT. The runs that stray number at most the departures summed over the entries. -/
theorem strays_le (rest : List (List C)) (h : List C) :
    hits (extend h rest trials) (Strays table value trials rest h) ≤
      ((slots table rest h).map (departing value trials)).sum := by
  induction rest generalizing h with
  | nil =>
    refine Nat.le_trans (hits.union _ (table h) _ _ fun e _ => Nat.le_refl _) (Nat.le_of_eq ?_)
    simp [slots, departing, Function.comp_def]
  | cons cs rest ih =>
    refine Nat.le_trans (hits.split _ fun u stray => stray) ?_
    rw [slots, List.map_append, List.sum_append]
    refine Nat.add_le_add ?_ ?_
    · refine Nat.le_trans (hits.union _ (table h) _ _ fun e _ => Nat.le_refl _) (Nat.le_of_eq ?_)
      simp [departing, Function.comp_def]
    · rw [extend_cons, hits.flatMap, sum_flatMap]
      refine sum_le _ fun c _ => Nat.le_trans (hits.mono_mem _ fun u mem stray => ?_) (ih (h ++ [c]))
      obtain ⟨c', at_, stray⟩ := stray
      obtain ⟨t, -, mem⟩ := List.mem_flatMap.mp mem
      obtain ⟨q, -, rfl⟩ := List.mem_map.mp mem
      simp at at_
      rw [← at_] at stray
      exact stray

/-- COUNT. The square of the number of runs that stray is at most the number of entries times the
    colliding pairs summed over the entries. -/
theorem strays_collide (coins : List (List C)) :
    ∃ β, β * β ≤ (slots table coins []).length * ((slots table coins []).map (colliding value trials)).sum ∧
      hits (joint coins trials) (Strays table value trials coins []) ≤ β :=
  ⟨_, Nat.le_trans (sum_mul_sum_le _ _) (Nat.mul_le_mul_left _ (sum_le _ fun _ _ => mode_departs _ _)),
    strays_le table value trials coins []⟩

end Spot
