import constructions.Spot.Circuit
import security.Proofs.Protocols.SPOT.Sound

/-! Core's two-stage statements as values of `sound_circuit`: Core's `two_stage_extracted` and
    `two_stage_sound`, with Core's own statements, proved from the theorem for any stages. -/
set_option autoImplicit false
namespace Constructions.Spot
open Verity Verity.Security
variable {A R B Q : Type} {Op : Nat → Type} {Blind : Type} {width : Nat}

section Transport
variable {U U' X : Type}

theorem hits_map (l : List U) (f : U → U') (event : U' → Prop) :
    hits (l.map f) event = hits l fun u => event (f u) := by
  unfold hits
  rw [List.countP_map]
  rfl

theorem twice_map (l : List U) (f : U → U') : twice (l.map f) = (twice l).map fun p => (f p.1, f p.2) := by
  unfold twice
  simp [List.flatMap_map, List.map_flatMap, Function.comp_def]

theorem flatMap_single (l : List U) (f : U → U') : (l.flatMap fun u => [f u]) = l.map f := by
  induction l with
  | nil => rfl
  | cons u l ih => simp [ih]

theorem flatMap_empty (l : List U) : (l.flatMap fun _ => ([] : List U')) = [] := by
  induction l with
  | nil => rfl
  | cons u l ih => simp

end Transport

section Instance
variable (s : SPOT.Table A R B) {D : CircuitDescription Op} (assign : D.Gate → Option s.Child)

/-- Core's partition as blocks of two depths. -/
def coreBlocks : Blocks D (B ⊕ s.Child) where
  gates
    | .inl b => (s.partition assign).parent b
    | .inr j => (s.partition assign).child j.1 j.2
  parent
    | .inl _ => none
    | .inr j => some (.inl j.1)

/-- Core's two sets of challenges as the stages' sets. -/
def coreCoins : List (List (A ⊕ R)) := [s.first.map .inl, s.second.map .inr]

/-- A run of Core's joint experiment as a run of the stages. -/
def lift (u : (A × R) × Q) : List (A ⊕ R) × Q := ([.inl u.1.1, .inr u.1.2], u.2)

theorem runs_core : runs (coreCoins s) = s.pairs.map fun w => [.inl w.1, .inr w.2] := by
  simp [runs, coreCoins, SPOT.Table.pairs, List.flatMap_map, List.map_flatMap, Function.comp_def, flatMap_single]

theorem joint_core (trials : List Q) : joint (coreCoins s) trials = (s.joint trials).map lift := by
  unfold joint extend
  rw [runs_core]
  simp [SPOT.Table.joint, List.flatMap_map, List.map_flatMap, Function.comp_def, lift]

theorem under_core (trials : List Q) (a : A) :
    extend [.inl a] [s.second.map .inr] trials = (s.under trials a).map lift := by
  simp [extend, runs, SPOT.Table.under, SPOT.Table.row, List.flatMap_map, List.map_flatMap,
    Function.comp_def, lift, flatMap_single]

variable {s assign} {commit : Commitment Blind width} {eval : ∀ {n}, Op n → Bits n → Bool}
  (x : Sampled.Extracted s Q D assign commit eval)

/-- What Core's extractor returns, for the runs of two challenges and the children. -/
def coreExtracted : Extracted Q (coreBlocks s assign) commit eval (A ⊕ R) where
  ports cs b := match cs, b with
    | [.inl a, .inr r], .inr j => x.ports (a, r) j
    | _, _ => []
  witness u b := match u, b with
    | ([.inl a, .inr r], q), .inr j => x.witness (a, r) q j
    | _, _ => none
  holds u b := match u, b with
    | ([.inl a, .inr r], q), .inr j => fun w h => x.holds (a, r) q j w h
    | ([.inl _, .inr _], _), .inl _ => fun _ h => nomatch h
    | ([], _), _ => fun _ h => nomatch h
    | ([.inl _], _), _ => fun _ h => nomatch h
    | ([.inr _], _), _ => fun _ h => nomatch h
    | (.inr _ :: _ :: _, _), _ => fun _ h => nomatch h
    | (.inl _ :: .inl _ :: _, _), _ => fun _ h => nomatch h
    | (.inl _ :: .inr _ :: _ :: _, _), .inl _ => fun _ h => nomatch h
    | (.inl _ :: .inr _ :: _ :: _, _), .inr _ => fun _ h => nomatch h

/-- Core's two tables as the tables of the stages. -/
def coreTable (one : List (Entry D.Gate width)) (two : A → List (Entry D.Gate width)) :
    List (A ⊕ R) → List (Entry D.Gate width)
  | [] => one
  | [.inl a] => two a
  | _ => []

/-- Core's references: the value the fewest of Core's runs depart from. -/
noncomputable def coreRef (trials : List Q) :
    List (A ⊕ R) → List (List (A ⊕ R)) → Entry D.Gate width → Option (List Bool)
  | [], _, e => mode (x.value e) (s.joint trials)
  | [.inl a], _, e => mode (x.value e) (s.under trials a)
  | _, _, _ => none

open Classical in
theorem readings_core (u : (A × R) × Q) (e : Entry D.Gate width) :
    (coreExtracted x).readings (ofCore s.design) (lift u) e = x.readings u e := by
  obtain ⟨⟨a, r⟩, q⟩ := u
  unfold Extracted.readings Sampled.Extracted.readings
  show (((s.selected (a, r)).map Sum.inr).flatMap _) = _
  rw [List.flatMap_map]
  refine congrArg (fun f => List.flatMap f (s.selected (a, r))) (funext fun j => ?_)
  have same : (coreExtracted x).witness (lift ((a, r), q)) (.inr j) = x.witness (a, r) q j := rfl
  generalize (coreExtracted x).witness (lift ((a, r), q)) (.inr j) = w at same
  subst same
  cases x.witness (a, r) q j <;> rfl

theorem value_core (u : (A × R) × Q) (e : Entry D.Gate width) :
    (coreExtracted x).value (ofCore s.design) e (lift u) = x.value e u := by
  unfold Extracted.value Sampled.Extracted.value
  rw [readings_core]

theorem departs_core (l : List ((A × R) × Q)) (e : Entry D.Gate width) (r : Option (List Bool)) :
    hits (l.map lift) (departs ((coreExtracted x).value (ofCore s.design) e) r) = hits l (departs (x.value e) r) := by
  rw [hits_map]
  simp only [departs, value_core]
  rfl

theorem collide_core (l : List ((A × R) × Q)) (e : Entry D.Gate width) :
    hits (twice (l.map lift)) (collide ((coreExtracted x).value (ofCore s.design) e)) =
      hits (twice l) (collide (x.value e)) := by
  rw [twice_map, hits_map]
  simp only [collide, value_core]
  rfl

theorem mem_runs_core {cs : List (A ⊕ R)} (mem : cs ∈ runs (coreCoins s)) : ∃ a r, cs = [.inl a, .inr r] := by
  rw [runs_core] at mem
  obtain ⟨w, -, rfl⟩ := List.mem_map.mp mem
  exact ⟨w.1, w.2, rfl⟩

theorem listed_core {one : List (Entry D.Gate width)} {two : A → List (Entry D.Gate width)} {a : A}
    {e : Entry D.Gate width} (listed : Listed (coreTable (R := R) one two) [.inl a] e) : e ∈ one ++ two a := by
  obtain ⟨i, le, mem⟩ := listed
  match i, le, mem with
  | 0, _, mem => exact List.mem_append_left _ mem
  | 1, _, mem => exact List.mem_append_right _ mem

theorem refined_core : Refined (ofCore s.design) (coreBlocks s assign) (coreCoins s).length := by
  intro h c S short sel b hb
  match h, short, c, sel with
  | [], _, .inl a, sel =>
    cases sel
    obtain ⟨b, -, rfl⟩ := List.mem_map.mp hb
    refine ⟨fun g => ⟨fun ⟨k, hk⟩ => ⟨.inr ⟨b, k⟩, rfl, hk⟩, ?_⟩, ?_⟩
    · rintro ⟨b', kid, hg⟩
      match b', kid, hg with
      | .inr j, kid, hg =>
        cases kid
        exact ⟨j.2, hg⟩
    · intro b' b'' g kid' kid'' g' g''
      match b', b'', kid', kid'', g', g'' with
      | .inr j, .inr j', _, _, g', g'' => exact congrArg Sum.inr (Option.some.inj (g'.symm.trans g''))

variable (T : Sampled.Tables s D assign x.ports)

theorem tables_core :
    Tables (ofCore s.design) (coreBlocks s assign) (coreExtracted x) (coreTable (R := R) T.one T.two) (coreCoins s) where
  separate cs mem e e' he he' g hg hg' := by
    obtain ⟨a, r, rfl⟩ := mem_runs_core mem
    exact T.separate a e' (listed_core he') e (listed_core he) g hg' hg
  shared cs mem S sel b hb p hp := by
    obtain ⟨a, r, rfl⟩ := mem_runs_core mem
    cases sel
    obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hb
    rcases T.shared (a, r) j hj p hp with one | ⟨two, inside⟩
    · exact ⟨0, Nat.zero_le _, one, fun g _ m lt => absurd lt (Nat.not_lt_zero m)⟩
    · refine ⟨1, Nat.le_refl 1, two, fun g hg m lt a' at_ => ?_⟩
      have : m = 0 := by omega
      subst this
      cases at_
      exact inside g hg

theorem ported_core (ported : Sampled.Ported s D assign x.ports) :
    Ported (ofCore s.design) (coreBlocks s assign) (coreExtracted x) (coreCoins s) := by
  intro cs mem S sel b hb g edge
  obtain ⟨a, r, rfl⟩ := mem_runs_core mem
  cases sel
  obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hb
  exact ported (a, r) j g edge

theorem slots_core (one : List (Entry D.Gate width)) (two : A → List (Entry D.Gate width)) :
    slots (coreTable (R := R) one two) (coreCoins s) [] = one.map (Prod.mk ([], coreCoins s)) ++
      s.first.flatMap fun a => (two a).map (Prod.mk ([.inl a], [s.second.map .inr])) := by
  simp [slots, coreCoins, coreTable, List.flatMap_map, flatMap_empty]

theorem few_core (trials : List Q) (one : List (Entry D.Gate width)) (two : A → List (Entry D.Gate width)) :
    Few (coreTable (R := R) one two) ((coreExtracted x).value (ofCore s.design)) trials (coreRef x trials)
      (coreCoins s) := by
  intro sl mem
  rw [slots_core] at mem
  rcases List.mem_append.mp mem with mem | mem
  · obtain ⟨e, -, rfl⟩ := List.mem_map.mp mem
    show hits (joint (coreCoins s) trials) (departs ((coreExtracted x).value (ofCore s.design) e)
        (mode (x.value e) (s.joint trials))) *
      hits (joint (coreCoins s) trials) (departs ((coreExtracted x).value (ofCore s.design) e)
        (mode (x.value e) (s.joint trials))) ≤
      hits (twice (joint (coreCoins s) trials)) (collide ((coreExtracted x).value (ofCore s.design) e))
    rw [joint_core, departs_core, collide_core]
    exact mode_departs _ _
  · obtain ⟨a, -, mem⟩ := List.mem_flatMap.mp mem
    obtain ⟨e, -, rfl⟩ := List.mem_map.mp mem
    show hits (extend [Sum.inl a] [s.second.map Sum.inr] trials)
        (departs ((coreExtracted x).value (ofCore s.design) e) (mode (x.value e) (s.under trials a))) *
      hits (extend [Sum.inl a] [s.second.map Sum.inr] trials)
        (departs ((coreExtracted x).value (ofCore s.design) e) (mode (x.value e) (s.under trials a))) ≤
      hits (twice (extend [Sum.inl a] [s.second.map Sum.inr] trials))
        (collide ((coreExtracted x).value (ofCore s.design) e))
    rw [under_core, departs_core, collide_core]
    exact mode_departs _ _

/-- Core's acceptance as an event of the runs of the stages. -/
def coreAccepted (accepted : (A × R) × Q → Prop) : List (A ⊕ R) × Q → Prop
  | ([.inl a, .inr r], q) => accepted ((a, r), q)
  | _ => False

variable (trials : List Q)

theorem first_core (a : A) :
    seen (coreTable (R := R) T.one T.two) (coreRef x trials) (coreCoins s) 0 0 [.inl a] = x.first trials T.one := rfl

theorem second_core (a : A) :
    seen (coreTable (R := R) T.one T.two) (coreRef x trials) (coreCoins s) 1 0 [.inl a] =
      x.second trials T.one T.two a := by
  have unfolded : seen (coreTable (R := R) T.one T.two) (coreRef x trials) (coreCoins s) 1 0 [.inl a] =
      Sampled.table T.one (fun e => mode (x.value e) (s.joint trials))
        (Sampled.table (T.two a) (fun e => mode (x.value e) (s.under trials a)) fun _ => false) := rfl
  funext g
  rw [unfolded]
  unfold Sampled.Extracted.second
  by_cases early : ∃ e ∈ T.one, g ∈ e.1.gates
  · rw [ite_eq_left early]
    exact table_listed early
  · rw [ite_eq_right early, table_default fun e he hg => early ⟨e, he, hg⟩]
    by_cases late : ∃ e ∈ T.two a, g ∈ e.1.gates
    · exact table_listed late
    · rw [table_default fun e he hg => late ⟨e, he, hg⟩, table_default fun e he hg => late ⟨e, he, hg⟩]
      exact (table_default (default := fun _ => false) fun e he hg => early ⟨e, he, hg⟩).symm

/-- The reference trace of a child is Core's: `refine` of its two extracted traces. -/
theorem io_core (a : A) (j : s.Child) :
    io (coreTable (R := R) T.one T.two) (coreRef x trials) (coreCoins s) (coreBlocks s assign) 1 [.inl a] (.inr j) =
      Sampled.refine D ((s.partition assign).parent j.1) (x.first trials T.one) (x.second trials T.one T.two a) := by
  rw [← first_core x T trials a, ← second_core x T trials a]
  rfl

variable (accepted : (A × R) × Q → Prop)

theorem lost_core :
    hits (joint (coreCoins s) trials) (fun u => coreAccepted accepted u ∧ (coreExtracted x).lost (ofCore s.design) u) ≤
      x.lost trials accepted := by
  rw [joint_core, hits_map]
  refine hits.mono _ ?_
  rintro ⟨⟨a, r⟩, q⟩ ⟨yes, gone⟩
  obtain ⟨b, hb, none⟩ := gone _ rfl
  obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hb
  exact ⟨yes, j, hj, none⟩

theorem alone_core :
    hits (joint (coreCoins s) trials) ((coreExtracted x).twofold (ofCore s.design) (coreTable (R := R) T.one T.two)) ≤
      x.alone trials T.one T.two := by
  rw [joint_core, hits_map]
  refine hits.mono _ ?_
  rintro ⟨⟨a, r⟩, q⟩ ⟨e, listed, v, v', hv, hv', differ⟩
  rw [readings_core] at hv hv'
  exact ⟨e, listed_core listed, v, v', ⟨_, List.mem_singleton_self _, hv⟩, ⟨_, List.mem_singleton_self _, hv'⟩, differ⟩

theorem unexplained_core :
    x.unexplained trials T.one T.two accepted ≤ hits (joint (coreCoins s) trials) fun u => coreAccepted accepted u ∧
      Unexplained (ofCore s.design) (coreBlocks s assign) (coreExtracted x) (coreTable (R := R) T.one T.two)
        (coreRef x trials) (coreCoins s) u.1 := by
  rw [joint_core, hits_map]
  refine hits.mono _ ?_
  rintro ⟨⟨a, r⟩, q⟩ ⟨yes, j, hj, un⟩
  refine ⟨yes, fun S sel => ?_⟩
  cases sel
  refine ⟨.inr j, List.mem_map_of_mem hj, fun ⟨w, holds, reads⟩ => un ⟨w, holds, ?_⟩⟩
  rw [← io_core x T trials a j]
  exact reads

variable {harmful : (B → Bool) → Prop} {ε : ErrorRate}

/-- **Core's `two_stage_extracted` is a value of `sound_circuit`**: Core's statement, word for word,
    from the theorem for any stages at Core's two. -/
theorem two_stage_extracted (coverage : Security.Coverage s.design s.first s.second harmful ε)
    (ported : Sampled.Ported s D assign x.ports) :
    x.Bounded harmful ε trials T.one T.two accepted (x.lost trials accepted) := by
  have total := sound_circuit (eval := eval) (ref := coreRef x trials) (coins := coreCoins s)
    ((coverage_core coverage).kid_mono (kid' := (coreBlocks s assign).kid) fun b b' child => by
      match b', child with
      | .inr j, child => cases child; rfl)
    refined_core (tables_core x T) (ported_core x ported) trials (few_core x trials T.one T.two)
    (coreAccepted accepted)
  refine ⟨_, Nat.le_trans total.1 (Nat.mul_le_mul (Nat.le_of_eq ?_) ?_),
    Nat.le_trans (unexplained_core x T trials accepted) (Nat.le_trans total.2.1
      (Nat.add_le_add_right (Nat.add_le_add (lost_core x trials accepted) (alone_core x T trials)) _)),
    total.2.2.imp id fun rare => ?_⟩
  · rw [slots_core]
    simp [List.length_flatMap]
  · rw [slots_core, List.map_append, List.sum_append, List.map_map, sum_flatMap]
    have charged (runs : List ((A × R) × Q)) (e : Entry D.Gate width) :
        hits (twice runs) (collide (x.value e)) ≤ hits (twice runs) fun p => x.unbound [p.1, p.2] e :=
      hits.mono _ fun p ⟨r, r', hr, hr', differ⟩ =>
        ⟨r, r', ⟨p.1, List.mem_cons_self, List.mem_of_head? hr⟩,
          ⟨p.2, List.mem_cons_of_mem _ List.mem_cons_self, List.mem_of_head? hr'⟩, differ⟩
    refine Nat.add_le_add (sum_le _ fun e _ => ?_) (sum_le _ fun a _ => ?_)
    · show hits (twice (joint (coreCoins s) trials)) (collide ((coreExtracted x).value (ofCore s.design) e)) ≤ _
      rw [joint_core, collide_core]
      exact charged _ e
    · rw [List.map_map]
      refine sum_le _ fun e _ => ?_
      show hits (twice (extend [Sum.inl a] [s.second.map Sum.inr] trials))
        (collide ((coreExtracted x).value (ofCore s.design) e)) ≤ _
      rw [under_core, collide_core]
      exact charged _ e
  · have same : hits (joint (coreCoins s) trials) (coreAccepted accepted) = hits (s.joint trials) accepted := by
      rw [joint_core, hits_map]
      rfl
    have allowed : ε.allowance s.pairs.length * trials.length ≤ ε.allowance (s.joint trials).length := by
      rw [Nat.mul_comm, s.joint_length]
      exact ε.allowance_mul _ _
    have lost := lost_core x trials accepted
    have alone := alone_core x T trials
    rw [same] at rare
    change _ ≤ ε.allowance s.pairs.length * trials.length + _ + _ + _ at rare
    omega

end Instance

section Base
open Verity.Security.Sampled
universe u
variable {X C₁ C₂ Statement Witness V Coins Seed T : Type} {P : Type u}

/-- **Core's `two_stage_sound` is a value**: Core's statement, word for word. The base argument's
    knowledge count bounds the runs where extraction failed, as in Core; the rest is
    `two_stage_extracted` above. -/
theorem two_stage_sound {s : SPOT.Table A R B} {harmful : (B → Bool) → Prop} {δ : ErrorRate}
    (coverage : Security.Coverage s.design s.first s.second harmful δ) {D : CircuitDescription Op}
    {assign : D.Gate → Option s.Child}
    {eval : ∀ {n}, Op n → Bits n → Bool} {commit : Commitment Blind width}
    {relation : Statement → Witness → Prop} {baseVerifier : Coins → V} {baseRun : P → V → Statement → T}
    {ok : Statement → T → Prop} {efficient : (Statement → Seed → Extractor Coins T Witness) → Prop}
    {within : P → Statement → (Coins × Seed → Prop) → Prop}
    (base : KnowledgeSound relation baseVerifier baseRun ok efficient within)
    (d : Sampled.Design X C₁ A C₂ R s.Child Statement) (x : X)
    (needs : ∀ a r, d.selected x a r = s.selected (a, r))
    (p : Prover C₁ A C₂ R s.Child P)
    {trials : List (Coins × Seed)} {ε : A × R → s.Child → Nat}
    (counted : ∀ w ∈ s.pairs, ∀ j ∈ s.selected w, ∀ event,
      within (p.base w.1 w.2 j) (d.statement x p.first w.1 (p.second w.1) w.2 j) event → hits trials event ≤ ε w j)
    (read : Reading s D assign commit eval relation fun w j => d.statement x p.first w.1 (p.second w.1) w.2 j)
    (ported : Sampled.Ported s D assign read.ports) (tables : Sampled.Tables s D assign read.ports) :
    ∃ E, efficient E ∧
      let y := read.extracted E fun w j c =>
        baseRun (p.base w.1 w.2 j) (baseVerifier c) (d.statement x p.first w.1 (p.second w.1) w.2 j)
      let accepted := fun u : (A × R) × (Coins × Seed) =>
        accepts d ok x (run d baseRun p (verifier baseVerifier (u.1.1, u.1.2, u.2.1)) x)
      y.Bounded harmful δ trials tables.one tables.two accepted
        (s.pairs.map fun w => ((s.selected w).map fun j => ε w j).sum).sum := by
  obtain ⟨E, fast, sound⟩ := base
  refine ⟨E, fast, ?_⟩
  intro y accepted
  refine (two_stage_extracted y tables trials accepted coverage ported).mono ?_
  unfold Sampled.Extracted.lost SPOT.Table.joint
  rw [hits.rows]
  refine sum_le _ fun w hw => Nat.le_trans (hits.mono trials fun r h => ?_)
    (hits.union trials (s.selected w) _ _ fun j hj => counted w hw j hj _ (sound (p.base w.1 w.2 j) _))
  obtain ⟨good, j, hj, none⟩ := h
  exact ⟨j, hj, (accepts_run d baseRun ok p _ x).mp good j (by rw [needs]; exact hj),
    fun ⟨a, found, related⟩ => read.extracted_none E _ none ⟨a, found, related⟩⟩

end Base
end Constructions.Spot
