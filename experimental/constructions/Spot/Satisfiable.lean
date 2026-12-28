import constructions.Spot.Instance

/-! The hypotheses of `sound_circuit` hold together where a block is incorrect. At `Tree` every gate is
    an input, so no block is ever incorrect and the theorem's bound is never read (`Tree.never_harmful`).
    Here the same tree is over eight gates that compute the constant true, and the trace the prover
    commits is false at gate 2: the start is harmful, the prover is accepted wherever gate 2 is not
    drawn, 7 of 8 sequences of challenges, and the bound is 7. -/
set_option autoImplicit false
namespace Constructions.Spot.Tree
open Verity Verity.Security

/-- With input gates alone every block is locally correct, whatever is committed: at `Tree` the
    conclusion's first branch, that the start is not harmful, always holds. -/
theorem never_harmful (ref : List Bool → List (List Bool) → Entry D.Gate 1 → Option (List Bool)) :
    ¬∃ c, bad table ref coins blocks (fun _ _ => false) [] [c] := fun ⟨_, wrong⟩ =>
  wrong ⟨_, fun _ _ => rfl, fun _ _ => trivial⟩

end Constructions.Spot.Tree

namespace Constructions.Spot.Marked
open Verity Verity.Security

/-- Eight gates, each computing the constant true, all of them outputs. -/
def D : CircuitDescription fun _ => Unit := ⟨8, fun _ => .apply (arity := 0) () Fin.elim0, 8, id, .empty⟩

def eval : ∀ {n}, Unit → Bits n → Bool := fun _ _ => true

def blocks : Blocks D (List Bool) where
  gates b g := b <+: Tree.bits g
  parent := Tree.blocks.parent

/-- What the prover commits: false at gate 2, true elsewhere. -/
def trace : D.Trace := fun g : Fin 8 => decide (g ≠ 2)

/-- The path to gate 2. -/
def marked : List Bool := [false, true, false]

def table : List Bool → List (Entry D.Gate 1) := Tree.table

/-- The extractor: the committed trace at each single gate but gate 2, whose equation has no witness. -/
def extracted : Extracted Unit blocks Tree.commit eval Bool where
  ports _ b := [Tree.entry b]
  witness _ b := if b.length = 3 ∧ b ≠ marked then some ⟨trace, fun _ => ()⟩ else none
  holds _ b a found := by
    split at found
    · next h =>
      cases found
      refine ⟨fun (g : Fin 8) inside => ?_, fun i => match i with | ⟨0, _⟩ => rfl⟩
      have at_ : b = Tree.bits g := List.IsPrefix.eq_of_length inside (by rw [h.1]; rfl)
      show decide (g ≠ (2 : Fin 8)) = true
      refine decide_eq_true fun two => h.2 ?_
      rw [at_, two]
      rfl
    · cases found

/-- Each entry's reference is the committed trace. -/
def ref : List Bool → List (List Bool) → Entry D.Gate 1 → Option (List Bool) := fun _ _ e => some (e.1.gates.map trace)

/-- The prover is accepted where the challenges do not select gate 2. -/
def accepted (u : List Bool × Unit) : Prop := u.1 ≠ marked

theorem ported : Ported Tree.design blocks extracted Tree.coins := by
  intro cs _ S sel b hb g edge
  cases sel
  have := List.mem_singleton.mp hb
  subst this
  have inside : b <+: Tree.bits g := by
    rcases edge with (⟨h, -⟩ | ⟨-, k, -, src⟩) | ⟨h, -⟩
    · exact h
    · exact absurd (show @List.Mem (Fin 8) g [] from src) (fun m => nomatch m)
    · exact h
  exact ⟨Tree.entry b, List.mem_singleton_self _, List.mem_filter.mpr ⟨List.mem_finRange (n := 8) g, decide_eq_true inside⟩⟩

theorem tables : Tables Tree.design blocks extracted table Tree.coins where
  separate := Tree.tables.separate
  shared cs mem S sel b hb p hp := by
    cases sel
    rw [List.mem_singleton.mp hb] at hp
    rw [List.mem_singleton.mp hp]
    exact ⟨0, Nat.zero_le _, List.mem_map_of_mem mem, fun g _ m lt => absurd lt (Nat.not_lt_zero m)⟩

/-- What a run exhibits for an entry is the committed trace there, or nothing. -/
theorem value_trace {e : Entry D.Gate 1} {u : List Bool × Unit} {r : List Bool}
    (mem : r ∈ extracted.readings Tree.design u e) : r = e.1.gates.map trace := by
  obtain ⟨b, -, a, found, -, rfl⟩ := (extracted.mem_readings Tree.design).mp mem
  simp only [extracted] at found
  split at found
  · cases found; rfl
  · cases found

theorem follows (e : Entry D.Gate 1) (h : List Bool) (rest : List (List Bool)) (u : List Bool × Unit) :
    ¬departs (extracted.value Tree.design e) (ref h rest e) u := fun ⟨_, shown, differ⟩ =>
  differ (congrArg some (value_trace (List.mem_of_head? shown)))

theorem few : Few table (extracted.value Tree.design) [()] ref Tree.coins := fun s _ => by
  have : departing (extracted.value Tree.design) [()] ref s = 0 := hits.zero _ fun u _ => follows _ _ _ u
  rw [this]
  exact Nat.zero_le _

theorem strays_none : ∀ (rest : List (List Bool)) (h : List Bool) (u : List Bool × Unit),
    ¬Strays table (extracted.value Tree.design) ref rest h u
  | [], h, u => fun ⟨e, _, d⟩ => follows e h [] u d
  | _ :: rest, h, u => fun
    | .inl ⟨e, _, d⟩ => follows e h _ u d
    | .inr ⟨_, _, s⟩ => strays_none rest _ u s

/-- **The start is harmful**: the block of the first depth that holds gate 2 is incorrect at the trace the
    declaration's entries fix. -/
theorem harmful : ∃ c, bad table ref Tree.coins blocks eval [] [c] := by
  refine ⟨false, fun ⟨t, reads, right⟩ => ?_⟩
  have inside : blocks.gates [false] (2 : Fin 8) := by show [false] <+: Tree.bits 2; decide
  have edge : D.boundary (blocks.gates [false]) (2 : Fin 8) := .inr ⟨inside, .inl ⟨(2 : Fin 8), rfl⟩⟩
  have entry : Tree.entry marked ∈ table [] := List.mem_map_of_mem (by decide)
  have at_ : io table ref Tree.coins blocks 0 [] [false] (2 : Fin 8) = trace (2 : Fin 8) := by
    refine Sampled.table_at (ref := ref [] Tree.coins) (default := fun _ => false) (t := trace) (g := (2 : Fin 8)) entry
      (List.mem_filter.mpr ⟨List.mem_finRange (n := 8) 2, by decide⟩) (fun e' he' hg' => ?_) rfl
    exact Tree.tables.separate marked (by decide) _ _ ⟨0, Nat.zero_le _, entry⟩ ⟨0, Nat.zero_le _, he'⟩ (2 : Fin 8)
      (List.mem_filter.mpr ⟨List.mem_finRange (n := 8) 2, by decide⟩) hg'
  have claim : t (2 : Fin 8) = true := right (2 : Fin 8) inside
  have := (Option.some.inj (reads _ edge)).symm.trans at_
  rw [claim] at this
  revert this
  decide

end Constructions.Spot.Marked

namespace Constructions.Spot
open Verity Verity.Security Marked

private theorem marked_once (rs : List (List Bool)) (event : List Bool × Unit → Prop) (test : List Bool → Bool)
    (same : ∀ r ∈ rs, event (r, ()) ↔ test r = true) :
    hits (rs.flatMap fun t => [()].map (Prod.mk ([] ++ t))) event = rs.countP test := by
  induction rs with
  | nil => simp [hits]
  | cons r rs ih =>
    have ih := ih fun x m => same x (List.mem_cons_of_mem _ m)
    have head := same r List.mem_cons_self
    unfold hits at ih ⊢
    rw [List.flatMap_cons, List.countP_append, ih, List.countP_cons, Nat.add_comm]
    congr 1
    simp only [List.map_cons, List.map_nil, List.nil_append, List.countP_cons, List.countP_nil, Nat.zero_add,
      decide_eq_true_eq, head]

/-- **The hypotheses of `sound_circuit` hold together from a harmful start.** Three stages, coverage 1/8. The
    prover commits one incorrect gate and is accepted on 7 of the 8 runs; the bound,
    n·trials + lost + twofold + β, is 7, so it is reached and is below the number of runs. -/
theorem satisfiable :
    (Coverage Tree.design blocks.kid Tree.coins (fun bad => ∃ c, bad [c]) 7 ∧ Refined Tree.design blocks Tree.coins.length ∧
      Tables Tree.design blocks extracted table Tree.coins ∧ Ported Tree.design blocks extracted Tree.coins ∧
      Few table (extracted.value Tree.design) [()] ref Tree.coins) ∧
    (∃ c, bad table ref Tree.coins blocks eval [] [c]) ∧
    hits (joint Tree.coins [()]) accepted = 7 ∧
    7 * [()].length + hits (joint Tree.coins [()]) (fun u => accepted u ∧ extracted.lost Tree.design u) +
      hits (joint Tree.coins [()]) (extracted.twofold Tree.design table) +
      hits (joint Tree.coins [()]) (Strays table (extracted.value Tree.design) ref Tree.coins []) = 7 ∧
    (joint Tree.coins [()]).length = 8 := by
  refine ⟨⟨Tree.coverage, Tree.refined, tables, ported, few⟩, harmful, ?_, ?_, rfl⟩
  · exact (marked_once (runs Tree.coins) accepted (fun r => decide (r ≠ marked)) fun r _ => by simp [accepted]).trans (by decide)
  · rw [hits.zero _ (event := fun u => accepted u ∧ extracted.lost Tree.design u) fun u mem ⟨yes, gone⟩ => ?_,
      hits.zero _ (event := extracted.twofold Tree.design table) fun u _ ⟨e, _, v, v', hv, hv', differ⟩ =>
        differ ((value_trace hv).trans (value_trace hv').symm),
      hits.zero _ fun u _ => strays_none _ _ u]
    · rfl
    · obtain ⟨t, ht, at_⟩ := List.mem_flatMap.mp mem
      obtain ⟨q, -, rfl⟩ := List.mem_map.mp at_
      obtain ⟨b, hb, none⟩ := gone _ rfl
      rw [List.mem_singleton.mp hb] at none
      simp only [extracted] at none
      rw [ite_eq_left ⟨length_of_runs ht, yes⟩] at none
      cases none

end Constructions.Spot
