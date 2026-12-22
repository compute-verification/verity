import security.Proofs.Accounting.Compute.Extraction
import evidence.Examples.Circuit

/-! Two-stage SPOT over a base argument on a chain of negations, with a
    commitment that binds one bit. The base argument sends its witness:
    it is knowledge sound with no error and one rerun. For every prover,
    either the block is correct at the extracted stage-one trace or at
    most one of the two sample pairs is accepted. Then one example for
    each hypothesis of `two_stage_sound` where, without it, the conclusion
    is false. -/
set_option autoImplicit false
namespace Verity.Examples.Binding
open Security Compute PoUW
open Circuit (Op eval padded bit)

/-! ## The argument that sends its witness -/
namespace Reveal
variable {S W : Type}

def run (P : S → Option W) (_ : Unit) (s : S) : Option W := P s

def accepts (relation : S → W → Prop) (s : S) (t : Option W) : Prop := ∃ a, t = some a ∧ relation s a

def extractor (_ : S) (_ : Unit) : Extractor Unit (Option W) W := .rerun () .output

/-- Knowledge sound with no error, in the counting form `two_stage_sound`
    reads, by an extractor of one rerun. -/
theorem sound (relation : S → W → Prop) :
    KnowledgeSound relation (fun _ : Unit => ()) run (accepts relation)
      (fun E => ∀ s σ (o : Unit → Option W), (E s σ).reruns o ≤ 1)
      (fun (_ : S → Option W) (_ : S) event => hits [((), ())] event ≤ 0) := by
  refine ⟨extractor, fun _ _ _ => Nat.le_refl 1, fun P s => ?_⟩
  refine Nat.le_of_eq (List.countP_eq_zero.mpr fun r _ => ?_)
  simp only [decide_eq_true_eq]
  rintro ⟨⟨a, shown, related⟩, none⟩
  exact none ⟨a, shown, related⟩

end Reveal

/-! ## A chain of negations -/

/-- One input gate, then n negations, each of the gate before it. -/
def chain (n : Nat) : CircuitDescription Op where
  size := n + 1
  gate i := match i with
    | ⟨0, _⟩ => .input
    | ⟨k + 1, _⟩ => .apply .neg fun _ => ⟨k, Nat.lt_succ_self k⟩
  outputCount := 1
  output _ := ⟨n, Nat.lt_succ_self n⟩

section Chain
variable {n : Nat}

theorem reads (h g : (chain n).Gate) : g ∈ (chain n).sources h ↔ g.val + 1 = h.val := by
  match h with
  | ⟨0, lt⟩ =>
    have : (chain n).sources ⟨0, lt⟩ = [] := rfl
    simp [this]
  | ⟨k + 1, lt⟩ =>
    have : (chain n).sources ⟨k + 1, lt⟩ = [⟨k, Nat.lt_of_succ_lt lt⟩] := rfl
    rw [this, List.mem_singleton, Fin.ext_iff]
    exact ⟨fun h => congrArg (· + 1) h, fun h => Nat.succ.inj h⟩

theorem raw (g : (chain n).Gate) : (chain n).computed g = false ↔ g.val = 0 := by
  match g with
  | ⟨0, lt⟩ => exact ⟨fun _ => rfl, fun _ => rfl⟩
  | ⟨k + 1, lt⟩ => exact ⟨fun h => (nomatch h), fun h => (nomatch h)⟩

theorem last (g : (chain n).Gate) : (∃ i, (chain n).output i = g) ↔ g.val = n :=
  ⟨fun ⟨_, h⟩ => h ▸ rfl, fun h => ⟨⟨0, Nat.zero_lt_one⟩, Fin.ext h.symm⟩⟩

theorem follows (τ : (chain n).Trace) (g : (chain n).Gate) :
    (chain n).correctAt eval τ g ↔ ∀ h : (chain n).Gate, h.val + 1 = g.val → τ g = !τ h := by
  match g with
  | ⟨0, _⟩ => exact ⟨fun _ h hh => (nomatch hh), fun _ => trivial⟩
  | ⟨k + 1, lt⟩ =>
    simp only [CircuitDescription.correctAt, chain, eval]
    constructor
    · intro h x hx
      have : x = ⟨k, Nat.lt_of_succ_lt lt⟩ := Fin.ext (by simpa using hx)
      subst this
      exact h
    · exact fun h => h ⟨k, Nat.lt_of_succ_lt lt⟩ rfl

theorem edge (inside : (chain n).Gate → Prop) (g : (chain n).Gate) : (chain n).boundary inside g ↔
    (inside g ∧ g.val = 0) ∨ (¬inside g ∧ ∃ h : (chain n).Gate, inside h ∧ g.val + 1 = h.val) ∨
      (inside g ∧ (g.val = n ∨ ∃ h : (chain n).Gate, ¬inside h ∧ g.val + 1 = h.val)) := by
  simp only [CircuitDescription.boundary, CircuitDescription.enters, reads, raw, last, or_assoc]

/-- The commitment binds a port of one gate: its commitment fixes the
    gate's bit. -/
theorem padded_bit (p : Port (chain n).Gate) (g : (chain n).Gate) (single : p.gates = [g])
    (τ : (chain n).Trace) (r : Bool) (c : Bits 2) (h : padded p.slot (p.read τ) r = c) :
    τ g = (c ⟨1, by decide⟩ ^^ c ⟨0, by decide⟩) := by
  obtain ⟨slot, gates⟩ := p
  subst single
  have pad := congrFun h ⟨0, by decide⟩
  have value := congrFun h ⟨1, by decide⟩
  simp [padded, Port.read] at pad value
  rw [show c ⟨1, by decide⟩ = (τ g ^^ r) from value.symm, show c ⟨0, by decide⟩ = r from pad.symm]
  cases τ g <;> cases r <;> rfl

/-- The bit a one-gate entry's commitment fixes. -/
def opened (e : Entry (chain n) 2) : Bool := e.2 ⟨1, by decide⟩ ^^ e.2 ⟨0, by decide⟩

section Layout
variable {Pos Block R : Type} {b : Batch Pos Block} (x : Extracted b R (chain n) padded)
  (sound : ∀ w r j a, x.witness w r j = some a → CircuitStatement.Holds _ eval a)
  (single : ∀ w j, ∀ e ∈ x.ports w j, ∃ g, e.1.gates = [g])
include sound single

/-- With every listed port of one gate, every reading of an entry is the
    bit its commitment fixes. -/
theorem reading_bit {u : (Pos × Fin b.children) × R} {e : Entry (chain n) 2} {v : List Bool}
    (hv : v ∈ x.readings u e) : v = [opened e] := by
  obtain ⟨j, -, a, -, he, -⟩ := x.mem_readings.mp hv
  obtain ⟨g, hg⟩ := single _ j e he
  obtain ⟨τ, rfl, r, opens⟩ := x.reading_opens sound hv
  rw [hg, List.map_singleton, padded_bit e.1 g hg τ r e.2 opens]
  rfl

/-- So what any runs exhibit is binding. -/
theorem binding (runs : List ((Pos × Fin b.children) × R)) : Commitment.Binding (x.shown runs) := by
  rintro e v v' ⟨u, -, hv⟩ ⟨u', -, hv'⟩
  rw [reading_bit x sound single hv, reading_bit x sound single hv']

/-- The extracted stage-one trace on an entry some run exhibits. -/
theorem first_shown {trials : List R} {one : List (Entry (chain n) 2)} {e : Entry (chain n) 2} {g : (chain n).Gate}
    (he : e ∈ one) (hg : e.1.gates = [g]) (unique : ∀ e' ∈ one, g ∈ e'.1.gates → e' = e)
    (some : ∃ u ∈ b.joint trials, (x.value e u).isSome) : x.first trials one g = opened e :=
  x.first_at (τ := fun _ => opened e) he (by rw [hg]; exact List.mem_singleton_self g) unique some
    fun u _ v hv => by rw [reading_bit x sound single (List.mem_of_head? hv), hg]; rfl

/-- The extracted stage-one trace is false where the commitment fixes
    false, whether or not a run exhibits the entry. -/
theorem first_false {trials : List R} {one : List (Entry (chain n) 2)} {e : Entry (chain n) 2} {g : (chain n).Gate}
    (he : e ∈ one) (hg : e.1.gates = [g]) (unique : ∀ e' ∈ one, g ∈ e'.1.gates → e' = e)
    (bit : opened e = false) : x.first trials one g = false := by
  by_cases some : ∃ u ∈ b.joint trials, (x.value e u).isSome
  · rw [first_shown x sound single he hg unique some, bit]
  · refine x.first_default fun e' he' hg' u hu => ?_
    rw [unique e' he' hg']
    cases h : x.value e u with
    | none => rfl
    | some v => exact absurd ⟨u, hu, by simp [h]⟩ some

end Layout

/-- A run whose witness of a needed block lists the entry exhibits it. -/
theorem value_isSome {Pos Block R : Type} {b : Batch Pos Block} (x : Extracted b R (chain n) padded)
    {u : (Pos × Fin b.children) × R} {e : Entry (chain n) 2} {j : Block} {a} (hj : j ∈ b.needs u.1.1)
    (ha : x.witness u.1 u.2 j = some a) (he : e ∈ x.ports u.1 j) : (x.value e u).isSome := by
  have mem := x.mem_readings.mpr ⟨j, hj, a, ha, he, rfl⟩
  unfold Extracted.value
  cases h : x.readings u e with
  | nil => rw [h] at mem; cases mem
  | cons => rfl

end Chain

/-! ## SPOT over the argument, on two negations -/

abbrev two := chain 2
def g0 : two.Gate := ⟨0, by decide⟩
def g1 : two.Gate := ⟨1, by decide⟩
def g2 : two.Gate := ⟨2, by decide⟩

/-- One gate committed at the slot of its index. -/
def port {n : Nat} (g : (chain n).Gate) : Port (chain n).Gate := ⟨g.val, [g]⟩

/-- A trace with the randomness of each port. -/
abbrev Opening := two.Trace × (Nat → Bool)

def relation (s : CircuitStatement two padded) (a : Opening) : Prop := s.Holds eval ⟨a.1, fun i => a.2 i⟩

/-- One position that needs one block, refined into its two negations. -/
abbrev batch : Batch Unit Unit := ⟨[()], fun _ => [()], 2⟩

def target : Target := ⟨1, 1⟩

theorem check : sufficient batch.positions.length batch.children target = true := by decide

def parent (g : two.Gate) : Prop := g.val ≠ 0

def child (k : Fin 2) (g : two.Gate) : Prop := g.val = k.val + 1

/-- Stage one commits to the input and the output, stage two to the
    middle gate. Each child's statement lists its input and its output. -/
def ports (c₁ : Bits 2 × Bits 2) (c₂ : Bits 2) (k : Fin 2) : Ports two.Gate 2 :=
  if k.val = 0 then [(port g0, c₁.1), (port g1, c₂)] else [(port g1, c₂), (port g2, c₁.2)]

def design : Sampled.Design Unit (Bits 2 × Bits 2) Unit (Bits 2) (Fin 2) Unit (CircuitStatement two padded) where
  selected _ _ _ := [()]
  statement _ c₁ _ c₂ k _ := ⟨child k, ports c₁ c₂ k⟩

abbrev Base := CircuitStatement two padded → Option Opening

abbrev SpotProver := Sampled.Prover (Bits 2 × Bits 2) Unit (Bits 2) (Fin 2) Unit Base

/-- The selected statements are statements about the children already. -/
def reading (c₁ : Bits 2 × Bits 2) (c₂ : Unit → Bits 2) : Reading batch two padded eval relation
    (fun w j => design.statement () c₁ w.1 (c₂ w.1) w.2 j) where
  child _ k := child k
  ports w _ := ports c₁ (c₂ w.1) w.2
  witness _ _ a := ⟨a.1, fun i => a.2 i⟩
  holds _ _ _ h := h

/-- The stage-one entries. -/
def one (c₁ : Bits 2 × Bits 2) : List (Entry two 2) := [(port g0, c₁.1), (port g2, c₁.2)]

/-- The stage-two entries under a first sample. -/
def later (c₂ : Unit → Bits 2) (i : Unit) : List (Entry two 2) := [(port g1, c₂ i)]

theorem cover (g : two.Gate) : parent g ↔ ∃ k : Fin 2, child k g := by
  match g with
  | ⟨0, _⟩ => exact ⟨fun h => absurd rfl h, fun ⟨k, h⟩ => (nomatch h)⟩
  | ⟨1, _⟩ => exact ⟨fun _ => ⟨0, rfl⟩, fun _ => Nat.succ_ne_zero _⟩
  | ⟨2, _⟩ => exact ⟨fun _ => ⟨1, rfl⟩, fun _ => Nat.succ_ne_zero _⟩

theorem apart (k l : Fin 2) (g : two.Gate) (h : child k g) (h' : child l g) : k = l :=
  Fin.ext (by unfold child at h h'; omega)

theorem ported (c₁ : Bits 2 × Bits 2) (c₂ : Bits 2) (k : Fin 2) (g : two.Gate)
    (h : two.boundary (child k) g) : ∃ p ∈ ports c₁ c₂ k, g ∈ p.1.gates := by
  rw [edge] at h
  simp only [child] at h
  have hg : g = g0 ∨ g = g1 ∨ g = g2 := by
    simp only [g0, g1, g2, Fin.ext_iff]
    have := g.isLt
    change g.val < 3 at this
    omega
  have hk : k.val = 0 ∨ k.val = 1 := by omega
  rcases hk with hk | hk
  · rcases hg with rfl | rfl | rfl
    · exact ⟨(port g0, c₁.1), by simp [ports, hk], by simp [port]⟩
    · exact ⟨(port g1, c₂), by simp [ports, hk], by simp [port]⟩
    · rcases h with h | ⟨-, x, hx, hr⟩ | ⟨h, -⟩ <;> simp [g2] at * <;> omega
  · rcases hg with rfl | rfl | rfl
    · rcases h with h | ⟨-, x, hx, hr⟩ | ⟨h, -⟩ <;> simp [g0] at * <;> omega
    · exact ⟨(port g1, c₂), by simp [ports, hk], by simp [port]⟩
    · exact ⟨(port g2, c₁.2), by simp [ports, hk], by simp [port]⟩

theorem separate (c₁ : Bits 2 × Bits 2) (c₂ : Unit → Bits 2) (i : Unit) :
    ∀ e ∈ one c₁ ++ later c₂ i, ∀ e' ∈ one c₁ ++ later c₂ i,
    ∀ g ∈ e.1.gates, g ∈ e'.1.gates → e = e' := by
  intro e he e' he' g hg hg'
  simp only [one, later, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at he he'
  rcases he with (rfl | rfl) | rfl <;> rcases he' with (rfl | rfl) | rfl <;>
    first
    | rfl
    | (simp only [port, List.mem_singleton] at hg hg'; rw [hg] at hg'; exact absurd hg' (by decide))

theorem interior : ¬two.boundary parent g1 := by
  rw [edge]
  rintro (⟨-, h⟩ | ⟨h, -⟩ | ⟨-, h | ⟨x, hx, hr⟩⟩)
  · exact absurd h (by decide)
  · exact h (Nat.succ_ne_zero 0)
  · exact absurd h (by decide)
  · exact hx (by unfold parent; change 1 + 1 = x.val at hr; omega)

theorem shared (c₁ : Bits 2 × Bits 2) (c₂ : Unit → Bits 2) (w : Unit × Fin 2) (j : Unit) :
    ∀ p ∈ (reading c₁ c₂).ports w j,
      p ∈ one c₁ ∨ p ∈ later c₂ w.1 ∧ ∀ g ∈ p.1.gates, ¬two.boundary parent g := by
  intro p hp
  have middle : (port g1, c₂ w.1) ∈ later c₂ w.1 ∧
      ∀ g ∈ (port g1, c₂ w.1).1.gates, ¬two.boundary parent g :=
    ⟨List.mem_singleton_self _, fun g hg => by rw [List.mem_singleton.mp hg]; exact interior⟩
  simp only [reading, ports] at hp
  split at hp
  · rcases List.mem_cons.mp hp with rfl | hp
    · exact .inl List.mem_cons_self
    · rw [List.mem_singleton.mp hp]; exact .inr middle
  · rcases List.mem_cons.mp hp with rfl | hp
    · exact .inr middle
    · rw [List.mem_singleton.mp hp]; exact .inl (List.mem_cons_of_mem _ List.mem_cons_self)

theorem single (c₁ : Bits 2 × Bits 2) (c₂ : Unit → Bits 2) (w : Unit × Fin 2) (j : Unit) :
    ∀ e ∈ (reading c₁ c₂).ports w j, ∃ g, e.1.gates = [g] := by
  intro e he
  simp only [reading, ports] at he
  split at he <;> rcases List.mem_cons.mp he with rfl | he <;>
    first | exact ⟨_, rfl⟩ | (rw [List.mem_singleton.mp he]; exact ⟨_, rfl⟩)

/-- Both sample pairs under the one trial. -/
abbrev runs : List ((Unit × Fin 2) × (Unit × Unit)) := batch.joint [((), ())]

/-- What the extractor returns from prover P. -/
noncomputable abbrev extracted (P : SpotProver)
    (E : CircuitStatement two padded → Unit → Extractor Unit (Option Opening) Opening) :
    Extracted batch (Unit × Unit) two padded :=
  (reading P.first P.second).extracted E fun w j _ => Reveal.run (P.base w.1 w.2 j) ()
    (design.statement () P.first w.1 (P.second w.1) w.2 j)

/-- SPOT's verdict on a run of prover P. -/
def accepted (P : SpotProver) (u : (Unit × Fin 2) × (Unit × Unit)) : Prop :=
  Sampled.accepts design (Reveal.accepts relation) ()
    (Sampled.run design Reveal.run P (Sampled.verifier (fun _ : Unit => ()) (u.1.1, u.1.2, u.2.1)) ())

open Classical in
/-- **`two_stage_sound` for every prover of this protocol.** No accepted
    run has an unexplained block, and either the block is correct at the
    extracted stage-one trace or at most one of the two runs is accepted. -/
theorem sound (P : SpotProver) :
    ∃ E : CircuitStatement two padded → Unit → Extractor Unit (Option Opening) Opening,
      (∀ s σ (o : Unit → Option Opening), (E s σ).reruns o ≤ 1) ∧
      hits runs (fun u => accepted P u ∧ ∃ j ∈ batch.needs u.1.1,
          ¬Explained two eval padded (fun _ => parent) (fun _ => child) (reading P.first P.second).ports
            ((extracted P E).first [((), ())] (one P.first))
            ((extracted P E).second [((), ())] (one P.first) (later P.second)) u.1 j) = 0 ∧
      (1 ≤ (credited batch.positions batch.needs fun j => decide (incorrect two eval
          (fun g => some ((extracted P E).first [((), ())] (one P.first) g)) (fun _ => parent) j)).length ∨
        hits runs (accepted P) ≤ 1) := by
  obtain ⟨E, fast, β, small, explained, survive⟩ := two_stage_sound batch target check two eval padded relation
    (fun _ : Unit => ()) Reveal.run (Reveal.accepts relation) _ [((), ())] (fun _ _ => 0) (Reveal.sound relation)
    design () (fun _ _ => rfl) P (reading P.first P.second) (fun _ => parent) (fun _ => cover) (fun _ => apart)
    (fun w _ => ported _ _ w.2) (one P.first) (later P.second) (separate _ _) (fun w j _ => shared _ _ w j)
  obtain ⟨pairs, clean⟩ := (extracted P E).bound (trials := [((), ())])
    (binding _ ((reading P.first P.second).extracted_sound E _) (single _ _) _) (one P.first) (later P.second)
  have conflicts : hits runs (fun u => ∃ e ∈ one P.first ++ later P.second u.1.1,
      (extracted P E).conflict u e) = 0 :=
    List.countP_eq_zero.mpr fun u mem => by
      simp only [decide_eq_true_eq]
      exact fun ⟨e, _, c⟩ => clean u mem e c
  have zero : β = 0 := by
    rw [pairs, Nat.mul_zero] at small
    exact (Nat.mul_eq_zero.mp (Nat.le_zero.mp small)).elim id id
  have explained : hits runs (fun u => accepted P u ∧ ∃ j ∈ batch.needs u.1.1,
      ¬Explained two eval padded (fun _ => parent) (fun _ => child) (reading P.first P.second).ports
        ((extracted P E).first [((), ())] (one P.first))
        ((extracted P E).second [((), ())] (one P.first) (later P.second)) u.1 j) ≤
      0 + hits runs (fun u => ∃ e ∈ one P.first ++ later P.second u.1.1, (extracted P E).conflict u e) + β :=
    explained
  have survive : 1 ≤ (credited batch.positions batch.needs fun j => decide (incorrect two eval
      (fun g => some ((extracted P E).first [((), ())] (one P.first) g)) (fun _ => parent) j)).length ∨
      hits runs (accepted P) ≤ 1 * 1 + 0 +
        hits runs (fun u => ∃ e ∈ one P.first ++ later P.second u.1.1, (extracted P E).conflict u e) + β :=
    survive
  rw [conflicts, zero] at explained survive
  exact ⟨E, fast, Nat.le_zero.mp explained, survive⟩

/-- The trace with input a, middle b and output c, under no randomness. -/
def opening (a b c : Bool) : Opening := (fun g => if g.val = 0 then a else if g.val = 1 then b else c, fun _ => false)

/-- The honest prover on input true. -/
def honest : SpotProver where
  first := (bit true, bit true)
  second _ := bit false
  base _ _ _ _ := some (opening true false true)

theorem honest_accepted (u : (Unit × Fin 2) × (Unit × Unit)) : accepted honest u := by
  refine (Sampled.accepts_run _ _ _ _ _ _).mpr fun j _ => ⟨_, rfl, ?_⟩
  obtain ⟨⟨_, k⟩, _⟩ := u
  match k with
  | ⟨0, _⟩ =>
    refine ⟨fun g hg => (follows _ g).mpr fun h hh => ?_, fun i => ?_⟩
    · have hg : g.val = 1 := hg
      have : h.val = 0 := by omega
      simp [opening, hg, this]
    · match i with
      | ⟨0, _⟩ => funext b; match b with | ⟨0, _⟩ => rfl | ⟨1, _⟩ => rfl
      | ⟨1, _⟩ => funext b; match b with | ⟨0, _⟩ => rfl | ⟨1, _⟩ => rfl
  | ⟨1, _⟩ =>
    refine ⟨fun g hg => (follows _ g).mpr fun h hh => ?_, fun i => ?_⟩
    · have hg : g.val = 2 := hg
      have : h.val = 1 := by omega
      simp [opening, hg, this]
    · match i with
      | ⟨0, _⟩ => funext b; match b with | ⟨0, _⟩ => rfl | ⟨1, _⟩ => rfl
      | ⟨1, _⟩ => funext b; match b with | ⟨0, _⟩ => rfl | ⟨1, _⟩ => rfl

open Classical in
/-- Both runs of the honest prover are accepted, so its block is correct
    at the extracted stage-one trace. -/
theorem honest_survives :
    ∃ E : CircuitStatement two padded → Unit → Extractor Unit (Option Opening) Opening,
      1 ≤ (credited batch.positions batch.needs fun j => decide (incorrect two eval
        (fun g => some ((extracted honest E).first [((), ())] (one honest.first) g)) (fun _ => parent) j)).length := by
  obtain ⟨E, -, -, survive⟩ := sound honest
  refine ⟨E, survive.resolve_right fun few => ?_⟩
  have all : hits runs (accepted honest) = runs.length :=
    List.countP_eq_length.mpr fun u _ => by simpa using honest_accepted u
  rw [all] at few
  exact absurd few (by decide)

/-! ## Without each hypothesis

    The prover's stage-one commitments claim input true and output false,
    which no evaluation of two negations gives. Each example below keeps
    every hypothesis of `two_stage_extracted` but one, and its conclusion
    is false. -/

/-- Input true and output false. -/
def wrong : Bits 2 × Bits 2 := (bit true, bit false)

open Classical in
/-- The conclusion of `two_stage_extracted` on the wrong commitments, for
    a target, a table of stage-two entries, extracted witnesses and a
    verdict, under one trial. -/
def Conclusion (t : Target) (late : Unit → List (Entry two 2)) (x : Extracted batch Unit two padded)
    (accepted : (Unit × Fin 2) × Unit → Prop) : Prop :=
  ∃ β : Nat,
    β * β ≤ ((one wrong).length + (batch.positions.map fun i => (late i).length).sum) *
      x.pairs [()] (one wrong) late ∧
    hits (batch.joint [()]) (fun u => accepted u ∧ ∃ j ∈ batch.needs u.1.1,
        ¬Explained two eval padded (fun _ => parent) x.child x.ports (x.first [()] (one wrong))
          (x.second [()] (one wrong) late) u.1 j) ≤
      hits (batch.joint [()]) (fun u => accepted u ∧ ∃ j ∈ batch.needs u.1.1, x.witness u.1 u.2 j = none)
        + hits (batch.joint [()]) (fun u => ∃ e ∈ one wrong ++ late u.1.1, x.conflict u e) + β ∧
    (t.minSurvivors ≤ (credited batch.positions batch.needs fun j =>
        decide (incorrect two eval (fun g => some (x.first [()] (one wrong) g)) (fun _ => parent) j)).length ∨
      hits (batch.joint [()]) accepted ≤ [()].length * t.maxUndetected
        + hits (batch.joint [()]) (fun u => accepted u ∧ ∃ j ∈ batch.needs u.1.1, x.witness u.1 u.2 j = none)
        + hits (batch.joint [()]) (fun u => ∃ e ∈ one wrong ++ late u.1.1, x.conflict u e) + β)

/-- It is the conclusion: `two_stage_extracted` proves it from its
    hypotheses. -/
theorem conclusion (t : Target) (check : sufficient batch.positions.length batch.children t = true)
    (late : Unit → List (Entry two 2)) (x : Extracted batch Unit two padded)
    (sound : ∀ w r j a, x.witness w r j = some a → CircuitStatement.Holds _ eval a)
    (cover : ∀ j g, parent g ↔ ∃ k, x.child j k g)
    (apart : ∀ j k l g, x.child j k g → x.child j l g → k = l)
    (ported : ∀ w j g, two.boundary (x.child j w.2) g → ∃ p ∈ x.ports w j, g ∈ p.1.gates)
    (separate : ∀ i, ∀ e ∈ one wrong ++ late i, ∀ e' ∈ one wrong ++ late i, ∀ g ∈ e.1.gates, g ∈ e'.1.gates → e = e')
    (shared : ∀ w, ∀ j ∈ batch.needs w.1, ∀ p ∈ x.ports w j,
      p ∈ one wrong ∨ p ∈ late w.1 ∧ ∀ g ∈ p.1.gates, ¬two.boundary parent g)
    (accepted : (Unit × Fin 2) × Unit → Prop) : Conclusion t late x accepted :=
  two_stage_extracted batch t check two eval padded [()] x sound (fun _ => parent) cover apart ported (one wrong)
    late separate shared accepted

/-- The block is incorrect at every trace with input true and output
    false. -/
theorem incorrect_parent (first : two.Trace) (input : first g0 = true) (output : first g2 = false) :
    incorrect two eval (fun g => some (first g)) (fun _ : Unit => parent) () := by
  rintro ⟨τ, agree, ok⟩
  have e0 := agree g0 ((edge _ _).mpr (.inr (.inl ⟨fun h => h rfl, g1, Nat.succ_ne_zero 0, rfl⟩)))
  have e2 := agree g2 ((edge _ _).mpr (.inr (.inr ⟨Nat.succ_ne_zero 1, .inl rfl⟩)))
  have c1 := (follows τ g1).mp (ok g1 (Nat.succ_ne_zero 0)) g0 rfl
  have c2 := (follows τ g2).mp (ok g2 (Nat.succ_ne_zero 1)) g1 rfl
  simp only [input, output, Option.some.injEq] at e0 e2
  rw [← e2, c1, ← e0] at c2
  exact absurd c2 (by decide)

open Classical in
/-- The conclusion is false once some run exhibits the input entry, no
    accepted run lost a witness and more runs are accepted than the
    target lets go undetected. -/
theorem refute (t : Target) (late : Unit → List (Entry two 2)) (x : Extracted batch Unit two padded)
    (accepted : (Unit × Fin 2) × Unit → Prop)
    (sound : ∀ w r j a, x.witness w r j = some a → CircuitStatement.Holds _ eval a)
    (single : ∀ w j, ∀ e ∈ x.ports w j, ∃ g, e.1.gates = [g])
    (input : ∃ u ∈ batch.joint [()], (x.value (port g0, bit true) u).isSome)
    (kept : ∀ u, accepted u → ∀ j, x.witness u.1 u.2 j ≠ none)
    (positive : 0 < t.minSurvivors) (many : t.maxUndetected < hits (batch.joint [()]) accepted) :
    ¬Conclusion t late x accepted := by
  rintro ⟨β, small, -, survive⟩
  obtain ⟨pairs, clean⟩ := x.bound (trials := [()]) (binding x sound single _) (one wrong) late
  have zero : β = 0 := by
    rw [pairs, Nat.mul_zero] at small
    exact (Nat.mul_eq_zero.mp (Nat.le_zero.mp small)).elim id id
  have conflicts : hits (batch.joint [()]) (fun u => ∃ e ∈ one wrong ++ late u.1.1, x.conflict u e) = 0 :=
    List.countP_eq_zero.mpr fun u mem => by
      simp only [decide_eq_true_eq]
      exact fun ⟨e, _, c⟩ => clean u mem e c
  have lost : hits (batch.joint [()]) (fun u => accepted u ∧ ∃ j ∈ batch.needs u.1.1, x.witness u.1 u.2 j = none) = 0 :=
    List.countP_eq_zero.mpr fun u _ => by
      simp only [decide_eq_true_eq]
      exact fun ⟨ok, j, _, gone⟩ => kept u ok j gone
  have unique (g : two.Gate) (e : Entry two 2) (he : e ∈ one wrong) (hg : e.1.gates = [g]) :
      ∀ e' ∈ one wrong, g ∈ e'.1.gates → e' = e := fun e' he' hg' =>
    separate wrong (fun _ => bit false) () e' (List.mem_append_left _ he') e (List.mem_append_left _ he) g hg'
      (by rw [hg]; exact List.mem_singleton_self g)
  have first0 : x.first [()] (one wrong) g0 = true :=
    first_shown x sound single List.mem_cons_self rfl (unique g0 _ List.mem_cons_self rfl) input
  have first2 : x.first [()] (one wrong) g2 = false :=
    first_false x sound single (List.mem_cons_of_mem _ List.mem_cons_self) rfl
      (unique g2 _ (List.mem_cons_of_mem _ List.mem_cons_self) rfl) rfl
  rcases survive with enough | rare
  · have none : (credited batch.positions batch.needs fun j => decide (incorrect two eval
        (fun g => some (x.first [()] (one wrong) g)) (fun _ => parent) j)).length = 0 := by
      simp [credited, batch]
      exact incorrect_parent _ first0 first2
    omega
  · rw [lost, conflicts, zero] at rare
    simp only [List.length_cons, List.length_nil] at rare
    omega

/-- Children, their ports and the trace each child's witness shows, if
    it has one, as what an extractor returned. -/
def layout (child : Fin 2 → two.Gate → Prop) (ports : Fin 2 → Ports two.Gate 2)
    (shows : Fin 2 → Option (Bool × Bool × Bool)) : Extracted batch Unit two padded where
  child _ := child
  ports w _ := ports w.2
  witness w _ _ := (shows w.2).map fun v => ⟨(opening v.1 v.2.1 v.2.2).1, fun _ => false⟩

section Layout
variable {child : Fin 2 → two.Gate → Prop} {ports : Fin 2 → Ports two.Gate 2}
  {shows : Fin 2 → Option (Bool × Bool × Bool)}

theorem layout_sound (holds : ∀ k v, shows k = some v →
    CircuitStatement.Holds (⟨child k, ports k⟩ : CircuitStatement two padded) eval
      ⟨(opening v.1 v.2.1 v.2.2).1, fun _ => false⟩) :
    ∀ w r j a, (layout child ports shows).witness w r j = some a → CircuitStatement.Holds _ eval a := by
  intro w r j a h
  obtain ⟨v, hv, rfl⟩ := Option.map_eq_some_iff.mp h
  exact holds _ v hv

theorem layout_input (v : Bool × Bool × Bool) (first : shows 0 = some v) (listed : (port g0, bit true) ∈ ports 0) :
    ∃ u ∈ batch.joint [()], ((layout child ports shows).value (port g0, bit true) u).isSome :=
  ⟨(((), (⟨0, by decide⟩ : Fin 2)), ()), by decide, value_isSome _ (j := ()) (List.mem_singleton_self _)
    (show (shows 0).map _ = _ by rw [first]; rfl) listed⟩

theorem layout_kept (accepted : (Unit × Fin 2) × Unit → Prop) (shown : ∀ u, accepted u → shows u.1.2 ≠ none) :
    ∀ u, accepted u → ∀ j, (layout child ports shows).witness u.1 u.2 j ≠ none := fun u ok _ gone =>
  shown u ok (Option.map_eq_none_iff.mp gone)

end Layout

/-- The commitment to one gate of a trace under no randomness. -/
theorem commits {n : Nat} (g : (chain n).Gate) (τ : (chain n).Trace) :
    padded (port g).slot ((port g).read τ) false = bit (τ g) := by
  funext b
  match b with
  | ⟨0, _⟩ => rfl
  | ⟨1, _⟩ => simp [padded, bit, port, Port.read]

theorem both_accepted : hits (batch.joint [()]) (fun _ => True) = 2 :=
  List.countP_eq_length.mpr fun _ _ => by simp

/-- A child's own equation at a trace. -/
theorem negates (a b c : Bool) (k : Fin 2) (ok : k.val = 0 ∧ b = !a ∨ k.val = 1 ∧ c = !b) (g : two.Gate)
    (hg : child k g) : two.correctAt eval (opening a b c).1 g := by
  refine (follows _ g).mpr fun h hh => ?_
  have hg : g.val = k.val + 1 := hg
  rcases ok with ⟨hk, rfl⟩ | ⟨hk, rfl⟩
  · have : h.val = 0 := by omega
    simp [opening, hg, hk, this]
  · have : h.val = 1 := by omega
    simp [opening, hg, hk, this]

/-! ### The target's check -/

/-- The honest layout of the wrong commitments. The second child has no
    witness, and the prover is accepted only on the first. -/
def stopped : Extracted batch Unit two padded :=
  layout child (ports wrong (bit false)) fun k => if k.val = 0 then some (true, false, false) else none

/-- A target that lets no pair go undetected fails the check, and the one
    accepted run refutes the conclusion. Every other hypothesis holds as
    for `sound`. -/
theorem without_check : sufficient batch.positions.length batch.children ⟨1, 0⟩ = false ∧
    ¬Conclusion ⟨1, 0⟩ (later fun _ => bit false) stopped (fun u => u.1.2.val = 0) := by
  refine ⟨by decide, refute _ _ _ _ (layout_sound fun k v hv => ?_) (fun w j => single wrong (fun _ => bit false) w j)
    (layout_input (true, false, false) rfl List.mem_cons_self)
    (layout_kept _ fun u ok => by simp [ok]) Nat.zero_lt_one ?_⟩
  · match k with
    | ⟨0, _⟩ =>
      cases hv
      refine ⟨negates _ _ _ _ (.inl ⟨rfl, rfl⟩), fun i => ?_⟩
      match i with
      | ⟨0, _⟩ => exact commits g0 _
      | ⟨1, _⟩ => exact commits g1 _
    | ⟨1, _⟩ => cases hv
  · have one : hits (batch.joint [()]) (fun u => u.1.2.val = 0) = 1 :=
      (hits.count (batch.joint [()]) (event := fun u => u.1.2.val = 0) (fun u => u.1.2.val == 0)
        fun u => by simp).trans rfl
    exact Nat.lt_of_lt_of_eq Nat.zero_lt_one one.symm

/-! ### Every boundary gate in a port -/

/-- Each child lists only the stage-one entry it touches, and the middle
    gate is in no port. Each child has a witness, with different middle
    bits. -/
def unported : Extracted batch Unit two padded :=
  layout child (fun k => if k.val = 0 then [(port g0, bit true)] else [(port g2, bit false)])
    fun k => if k.val = 0 then some (true, false, false) else some (true, true, false)

/-- The middle gate is on the first child's boundary and in none of its
    ports, and both runs are accepted with the block incorrect. -/
theorem without_ported :
    ¬(∀ w j g, two.boundary (unported.child j w.2) g → ∃ p ∈ unported.ports w j, g ∈ p.1.gates) ∧
    ¬Conclusion target (fun _ => []) unported (fun _ => True) := by
  refine ⟨fun ported => ?_, refute _ _ _ _ (layout_sound fun k v hv => ?_) (fun w j e he => ?_)
    (layout_input (true, false, false) rfl List.mem_cons_self)
    (layout_kept _ fun u _ h => by split at h <;> cases h) Nat.zero_lt_one
    (Nat.lt_of_lt_of_eq (Nat.lt_succ_self 1) both_accepted.symm)⟩
  · obtain ⟨p, hp, hg⟩ := ported ((), ⟨0, by decide⟩) () g1 ((edge _ _).mpr (.inr (.inr ⟨rfl, (.inr ⟨g2, fun h => (nomatch h), rfl⟩)⟩)))
    cases List.mem_singleton.mp hp
    exact absurd (List.mem_singleton.mp hg) (by decide)
  · match k with
    | ⟨0, _⟩ =>
      cases hv
      refine ⟨negates _ _ _ _ (.inl ⟨rfl, rfl⟩), fun i => ?_⟩
      match i with
      | ⟨0, _⟩ => exact commits g0 _
    | ⟨1, _⟩ =>
      cases hv
      refine ⟨negates _ _ _ _ (.inr ⟨rfl, rfl⟩), fun i => ?_⟩
      match i with
      | ⟨0, _⟩ => exact commits g2 _
  · simp only [unported, layout] at he
    split at he <;> rw [List.mem_singleton.mp he] <;> exact ⟨_, rfl⟩

/-! ### Children that cover the block -/

/-- The second child claims no gate. Its statement lists the middle and
    output entries and holds at the committed values. -/
def uncovered : Extracted batch Unit two padded :=
  layout (fun k g => k.val = 0 ∧ g.val = 1) (ports wrong (bit false)) fun _ => some (true, false, false)

/-- The output gate is in the block and in no child, and both runs are
    accepted with the block incorrect. -/
theorem without_cover : ¬(∀ j g, parent g ↔ ∃ k, uncovered.child j k g) ∧
    ¬Conclusion target (later fun _ => bit false) uncovered (fun _ => True) := by
  refine ⟨fun cover => ?_, refute _ _ _ _ (layout_sound fun k v hv => ?_)
    (fun w j => single wrong (fun _ => bit false) w j)
    (layout_input (true, false, false) rfl List.mem_cons_self)
    (layout_kept _ fun u _ => by simp) Nat.zero_lt_one (Nat.lt_of_lt_of_eq (Nat.lt_succ_self 1) both_accepted.symm)⟩
  · obtain ⟨k, -, h⟩ := (cover () g2).mp (Nat.succ_ne_zero 1)
    exact absurd h (by decide)
  · cases hv
    match k with
    | ⟨0, _⟩ =>
      refine ⟨fun g hg => negates true false false 0 (.inl ⟨rfl, rfl⟩) g hg.2, fun i => ?_⟩
      match i with
      | ⟨0, _⟩ => exact commits g0 _
      | ⟨1, _⟩ => exact commits g1 _
    | ⟨1, _⟩ =>
      refine ⟨fun g hg => absurd hg.1 (Nat.succ_ne_zero 0), fun i => ?_⟩
      match i with
      | ⟨0, _⟩ => exact commits g1 _
      | ⟨1, _⟩ => exact commits g2 _

/-! ### One entry for each gate, listed by every statement that reads it -/

/-- The second child commits to the middle gate again, as true. Each
    child has a witness and no entry is ever read two ways. -/
def split : Extracted batch Unit two padded :=
  layout child (fun k => if k.val = 0 then [(port g0, bit true), (port g1, bit false)]
      else [(port g1, bit true), (port g2, bit false)])
    fun k => if k.val = 0 then some (true, false, false) else some (true, true, false)

/-- Whatever the table of stage-two entries, both runs are accepted with
    the block incorrect. A table that lists both commitments to the middle
    gate puts it in two entries, and a table that lists one leaves a
    statement's port in no entry. -/
theorem without_shared (late : Unit → List (Entry two 2)) :
    ¬((∀ i, ∀ e ∈ one wrong ++ late i, ∀ e' ∈ one wrong ++ late i, ∀ g ∈ e.1.gates, g ∈ e'.1.gates → e = e') ∧
      ∀ w, ∀ j ∈ batch.needs w.1, ∀ p ∈ split.ports w j,
        p ∈ one wrong ∨ p ∈ late w.1 ∧ ∀ g ∈ p.1.gates, ¬two.boundary parent g) ∧
    ¬Conclusion target late split (fun _ => True) := by
  refine ⟨fun ⟨separate, shared⟩ => ?_, refute _ _ _ _ (layout_sound fun k v hv => ?_) (fun w j e he => ?_)
    (layout_input (true, false, false) rfl List.mem_cons_self)
    (layout_kept _ fun u _ h => by split at h <;> cases h) Nat.zero_lt_one
    (Nat.lt_of_lt_of_eq (Nat.lt_succ_self 1) both_accepted.symm)⟩
  · have listed (k : Fin 2) (c : Bits 2) (h : (port g1, c) ∈ split.ports ((), k) ()) :
        (port g1, c) ∈ one wrong ++ late () := by
      rcases shared ((), k) () (List.mem_singleton_self _) _ h with h | h
      · exact List.mem_append_left _ h
      · exact List.mem_append_right _ h.1
    have same := separate () _ (listed 0 (bit false) (List.mem_cons_of_mem _ List.mem_cons_self)) _
      (listed 1 (bit true) List.mem_cons_self) g1 List.mem_cons_self List.mem_cons_self
    have := congrFun (congrArg Prod.snd same) ⟨1, by decide⟩
    exact absurd this (by decide)
  · match k with
    | ⟨0, _⟩ =>
      cases hv
      refine ⟨negates _ _ _ _ (.inl ⟨rfl, rfl⟩), fun i => ?_⟩
      match i with
      | ⟨0, _⟩ => exact commits g0 _
      | ⟨1, _⟩ => exact commits g1 _
    | ⟨1, _⟩ =>
      cases hv
      refine ⟨negates _ _ _ _ (.inr ⟨rfl, rfl⟩), fun i => ?_⟩
      match i with
      | ⟨0, _⟩ => exact commits g1 _
      | ⟨1, _⟩ => exact commits g2 _
  · simp only [split, layout] at he
    split at he <;> rcases List.mem_cons.mp he with rfl | he <;>
      first | exact ⟨_, rfl⟩ | (rw [List.mem_singleton.mp he]; exact ⟨_, rfl⟩)

/-! ### Children that are apart -/

abbrev three := chain 3
def h0 : three.Gate := ⟨0, by decide⟩
def h1 : three.Gate := ⟨1, by decide⟩
def h2 : three.Gate := ⟨2, by decide⟩
def h3 : three.Gate := ⟨3, by decide⟩

/-- Three negations refined into the first two and the last two, which
    share the middle negation. Stage one claims input true and output
    true. The first child lists the input and its output, the second its
    input and the output, and each computes the shared gate inside, to a
    different bit. -/
def overlap : Extracted batch Unit three padded where
  child _ k g := if k.val = 0 then g.val = 1 ∨ g.val = 2 else g.val = 2 ∨ g.val = 3
  ports w _ := if w.2.val = 0 then [(port h0, bit true), (port h2, bit true)]
    else [(port h1, bit true), (port h3, bit true)]
  witness w _ _ := some ⟨fun g => if w.2.val = 0 then decide (g.val ≠ 1) else decide (g.val ≠ 2), fun _ => false⟩

theorem overlap_sound : ∀ w r j a, overlap.witness w r j = some a → CircuitStatement.Holds _ eval a := by
  rintro ⟨_, k⟩ r j a h
  cases h
  match k with
  | ⟨0, _⟩ =>
    refine ⟨fun g hg => (follows _ g).mpr fun h hh => ?_, fun i => ?_⟩
    · rcases (show g.val = 1 ∨ g.val = 2 from hg) with hg | hg
      · have : h.val = 0 := by omega
        simp [hg, this]
      · have : h.val = 1 := by omega
        simp [hg, this]
    · match i with
      | ⟨0, _⟩ => exact commits h0 _
      | ⟨1, _⟩ => exact commits h2 _
  | ⟨1, _⟩ =>
    refine ⟨fun g hg => (follows _ g).mpr fun h hh => ?_, fun i => ?_⟩
    · rcases (show g.val = 2 ∨ g.val = 3 from hg) with hg | hg
      · have : h.val = 1 := by omega
        simp [hg, this]
      · have : h.val = 2 := by omega
        simp [hg, this]
    · match i with
      | ⟨0, _⟩ => exact commits h1 _
      | ⟨1, _⟩ => exact commits h3 _

open Classical in
/-- The children cover the block and share a gate. Every other
    hypothesis holds, both runs are accepted with no witness lost, and the
    block is incorrect at the extracted stage-one trace: the survivors
    bound of `two_stage_extracted` fails. -/
theorem without_apart :
    (∀ j g, g.val ≠ 0 ↔ ∃ k, overlap.child j k g) ∧
    ¬(∀ j k l g, overlap.child j k g → overlap.child j l g → k = l) ∧
    ¬∃ β : Nat, β * β ≤ 4 * overlap.pairs [()] [(port h0, bit true), (port h3, bit true)]
        (fun _ => [(port h1, bit true), (port h2, bit true)]) ∧
      (target.minSurvivors ≤ (credited batch.positions batch.needs fun j => decide (incorrect three eval
          (fun g => some (overlap.first [()] [(port h0, bit true), (port h3, bit true)] g))
          (fun _ g => g.val ≠ 0) j)).length ∨
        hits (batch.joint [()]) (fun _ => True) ≤ [()].length * target.maxUndetected
          + hits (batch.joint [()]) (fun u => True ∧ ∃ j ∈ batch.needs u.1.1, overlap.witness u.1 u.2 j = none)
          + hits (batch.joint [()]) (fun u => ∃ e ∈ [(port h0, bit true), (port h3, bit true)] ++
              [(port h1, bit true), (port h2, bit true)], overlap.conflict u e) + β) := by
  have single : ∀ w j, ∀ e ∈ overlap.ports w j, ∃ g, e.1.gates = [g] := by
    intro w j e he
    simp only [overlap] at he
    split at he <;> rcases List.mem_cons.mp he with rfl | he <;>
      first | exact ⟨_, rfl⟩ | (rw [List.mem_singleton.mp he]; exact ⟨_, rfl⟩)
  refine ⟨fun _ g => ?_, fun apart => ?_, ?_⟩
  · constructor
    · intro hg
      have := g.isLt
      change g.val < 4 at this
      by_cases g.val = 3
      · exact ⟨1, .inr ‹_›⟩
      · exact ⟨0, show g.val = 1 ∨ g.val = 2 by omega⟩
    · rintro ⟨k, hk⟩
      simp only [overlap] at hk
      split at hk <;> omega
  · exact absurd (apart () 0 1 h2 (.inr rfl) (.inl rfl)) (by decide)
  rintro ⟨β, small, survive⟩
  obtain ⟨pairs, clean⟩ := overlap.bound (trials := [()]) (binding overlap overlap_sound single _)
    [(port h0, bit true), (port h3, bit true)] fun _ => [(port h1, bit true), (port h2, bit true)]
  have zero : β = 0 := by
    rw [pairs, Nat.mul_zero] at small
    exact (Nat.mul_eq_zero.mp (Nat.le_zero.mp small)).elim id id
  have conflicts : hits (batch.joint [()]) (fun u => ∃ e ∈ [(port h0, bit true), (port h3, bit true)] ++
      [(port h1, bit true), (port h2, bit true)], overlap.conflict u e) = 0 :=
    List.countP_eq_zero.mpr fun u mem => by
      simp only [decide_eq_true_eq]
      exact fun ⟨e, _, c⟩ => clean u mem e c
  have lost : hits (batch.joint [()]) (fun u => True ∧ ∃ j ∈ batch.needs u.1.1, overlap.witness u.1 u.2 j = none) = 0 :=
    List.countP_eq_zero.mpr fun u _ => by
      simp only [decide_eq_true_eq]
      exact fun ⟨_, j, _, gone⟩ => (nomatch gone)
  have first0 : overlap.first [()] [(port h0, bit true), (port h3, bit true)] h0 = true :=
    first_shown overlap overlap_sound single List.mem_cons_self rfl
      (fun e' he' hg' => by
        rcases List.mem_cons.mp he' with rfl | he'
        · rfl
        · rw [List.mem_singleton.mp he'] at hg'
          exact absurd (List.mem_singleton.mp hg') (by decide))
      ⟨(((), (⟨0, by decide⟩ : Fin 2)), ()), by decide,
        value_isSome overlap (j := ()) (List.mem_singleton_self _) rfl List.mem_cons_self⟩
  have first3 : overlap.first [()] [(port h0, bit true), (port h3, bit true)] h3 = true :=
    first_shown overlap overlap_sound single (List.mem_cons_of_mem _ List.mem_cons_self) rfl
      (fun e' he' hg' => by
        rcases List.mem_cons.mp he' with rfl | he'
        · exact absurd (List.mem_singleton.mp hg') (by decide)
        · exact List.mem_singleton.mp he')
      ⟨(((), (⟨1, by decide⟩ : Fin 2)), ()), by decide,
        value_isSome overlap (j := ()) (List.mem_singleton_self _) rfl (List.mem_cons_of_mem _ List.mem_cons_self)⟩
  have bad : incorrect three eval (fun g => some (overlap.first [()] [(port h0, bit true), (port h3, bit true)] g))
      (fun _ : Unit => fun g : three.Gate => g.val ≠ 0) () := by
    rintro ⟨τ, agree, ok⟩
    have e0 := agree h0 ((edge _ _).mpr (.inr (.inl ⟨fun h => h rfl, h1, Nat.succ_ne_zero 0, rfl⟩)))
    have e3 := agree h3 ((edge _ _).mpr (.inr (.inr ⟨Nat.succ_ne_zero 2, .inl rfl⟩)))
    have c1 := (follows τ h1).mp (ok h1 (Nat.succ_ne_zero 0)) h0 rfl
    have c2 := (follows τ h2).mp (ok h2 (Nat.succ_ne_zero 1)) h1 rfl
    have c3 := (follows τ h3).mp (ok h3 (Nat.succ_ne_zero 2)) h2 rfl
    simp only [first0, first3, Option.some.injEq] at e0 e3
    rw [← e3, c2, c1, ← e0] at c3
    exact absurd c3 (by decide)
  rcases survive with enough | rare
  · have none : (credited batch.positions batch.needs fun j => decide (incorrect three eval
        (fun g => some (overlap.first [()] [(port h0, bit true), (port h3, bit true)] g))
        (fun _ g => g.val ≠ 0) j)).length = 0 := by
      simp [credited]
      exact bad
    rw [none] at enough
    exact absurd enough (by decide)
  · rw [lost, conflicts, zero, both_accepted] at rare
    exact absurd rare (by decide)

/-! ### A knowledge-sound base argument -/

/-- The second child's statement over the wrong commitments has no
    witness: its ports fix middle false and output false. -/
theorem no_witness (a : (⟨child 1, ports wrong (bit false) 1⟩ : CircuitStatement two padded).Witness) :
    ¬CircuitStatement.Holds _ eval a := by
  intro h
  have step := (follows a.trace g2).mp (h.1 g2 rfl) g1 rfl
  have middle := padded_bit (port g1) g1 rfl a.trace _ (bit false) (h.2 ⟨0, by decide⟩)
  have output := padded_bit (port g2) g2 rfl a.trace _ (bit false) (h.2 ⟨1, by decide⟩)
  rw [middle, output] at step
  exact absurd step (by decide)

/-- With a base verifier that accepts every transcript, the prover of
    the wrong commitments is accepted on both runs. Whatever the
    extractor, the first bound of `two_stage_sound` fails at knowledge
    error zero: the run that selects the second child is accepted and
    unexplained, with no conflict and no collision to charge. -/
theorem without_knowledge (E : CircuitStatement two padded → Unit → Extractor Unit Unit Opening) :
    let y := (reading wrong fun _ => bit false).extracted E fun _ _ _ => ()
    let accepted := fun u : (Unit × Fin 2) × (Unit × Unit) => Sampled.accepts design (fun _ (_ : Unit) => True) ()
      (Sampled.run design (fun (_ _ : Unit) _ => ()) ⟨wrong, fun _ => bit false, fun _ _ _ => ()⟩
        (Sampled.verifier (fun _ : Unit => ()) (u.1.1, u.1.2, u.2.1)) ())
    ¬∃ β : Nat,
      β * β ≤ ((one wrong).length + (batch.positions.map fun i => (later (fun _ => bit false) i).length).sum) *
        y.pairs [((), ())] (one wrong) (later fun _ => bit false) ∧
      hits runs (fun u => accepted u ∧ ∃ j ∈ batch.needs u.1.1,
          ¬Explained two eval padded (fun _ => parent) (fun _ => child) (reading wrong fun _ => bit false).ports
            (y.first [((), ())] (one wrong)) (y.second [((), ())] (one wrong) (later fun _ => bit false)) u.1 j) ≤
        0 + hits runs (fun u => ∃ e ∈ one wrong ++ later (fun _ => bit false) u.1.1, y.conflict u e) + β := by
  intro y accepted
  rintro ⟨β, small, explained⟩
  obtain ⟨pairs, clean⟩ := y.bound (trials := [((), ())])
    (binding y ((reading wrong fun _ => bit false).extracted_sound E _) (single wrong fun _ => bit false) _)
    (one wrong) (later fun _ => bit false)
  have zero : β = 0 := by
    rw [pairs, Nat.mul_zero] at small
    exact (Nat.mul_eq_zero.mp (Nat.le_zero.mp small)).elim id id
  have conflicts : hits runs (fun u => ∃ e ∈ one wrong ++ later (fun _ => bit false) u.1.1, y.conflict u e) = 0 :=
    List.countP_eq_zero.mpr fun u mem => by
      simp only [decide_eq_true_eq]
      exact fun ⟨e, _, c⟩ => clean u mem e c
  rw [conflicts, zero] at explained
  refine absurd (List.countP_eq_zero.mp (Nat.le_zero.mp explained) (((), 1), ((), ())) (by decide)) ?_
  simp only [decide_eq_true_eq, Classical.not_not]
  exact ⟨(Sampled.accepts_run _ _ _ _ _ _).mpr fun _ _ => trivial, (), List.mem_singleton_self _,
    fun ⟨a, holds, _⟩ => no_witness a holds⟩

end Verity.Examples.Binding
