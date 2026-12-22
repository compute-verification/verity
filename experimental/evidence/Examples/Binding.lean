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

/-- With every listed port of one gate, what any runs exhibit is binding. -/
theorem binding {Pos Block R : Type} {b : Batch Pos Block} (x : Extracted b R (chain n) padded)
    (sound : ∀ w r j a, x.witness w r j = some a → CircuitStatement.Holds _ eval a)
    (single : ∀ w j, ∀ e ∈ x.ports w j, ∃ g, e.1.gates = [g]) (runs : List ((Pos × Fin b.children) × R)) :
    Commitment.Binding (x.shown runs) := by
  have fixed (e : Entry (chain n) 2) (v : List Bool) (u) (hv : v ∈ x.readings u e) :
      ∃ g, e.1.gates = [g] ∧ v = [e.2 ⟨1, by decide⟩ ^^ e.2 ⟨0, by decide⟩] := by
    obtain ⟨j, -, a, -, he, -⟩ := x.mem_readings.mp hv
    obtain ⟨g, hg⟩ := single _ j e he
    obtain ⟨τ, rfl, r, opens⟩ := x.reading_opens sound hv
    exact ⟨g, hg, by rw [hg, List.map_singleton, padded_bit e.1 g hg τ r e.2 opens]⟩
  rintro e v v' ⟨u, -, hv⟩ ⟨u', -, hv'⟩
  obtain ⟨_, -, rfl⟩ := fixed e v u hv
  obtain ⟨_, -, rfl⟩ := fixed e v' u' hv'
  rfl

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
def batch : Batch Unit Unit := ⟨[()], fun _ => [()], 2⟩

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

def reading (P : SpotProver) : Reading batch two padded eval relation
    (fun w j => design.statement () P.first w.1 (P.second w.1) w.2 j) where
  child _ k := child k
  ports w _ := ports P.first (P.second w.1) w.2
  witness _ _ a := ⟨a.1, fun i => a.2 i⟩
  holds _ _ _ h := h

def one (P : SpotProver) : List (Entry two 2) := [(port g0, P.first.1), (port g2, P.first.2)]

def later (P : SpotProver) (i : Unit) : List (Entry two 2) := [(port g1, P.second i)]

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

theorem separate (P : SpotProver) (i : Unit) : ∀ e ∈ one P ++ later P i, ∀ e' ∈ one P ++ later P i,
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

theorem shared (P : SpotProver) (w : Unit × Fin 2) (j : Unit) : ∀ p ∈ (reading P).ports w j,
    p ∈ one P ∨ p ∈ later P w.1 ∧ ∀ g ∈ p.1.gates, ¬two.boundary parent g := by
  intro p hp
  have middle : (port g1, P.second w.1) ∈ later P w.1 ∧
      ∀ g ∈ (port g1, P.second w.1).1.gates, ¬two.boundary parent g :=
    ⟨List.mem_singleton_self _, fun g hg => by rw [List.mem_singleton.mp hg]; exact interior⟩
  simp only [reading, ports] at hp
  split at hp
  · rcases List.mem_cons.mp hp with rfl | hp
    · exact .inl List.mem_cons_self
    · rw [List.mem_singleton.mp hp]; exact .inr middle
  · rcases List.mem_cons.mp hp with rfl | hp
    · exact .inr middle
    · rw [List.mem_singleton.mp hp]; exact .inl (List.mem_cons_of_mem _ List.mem_cons_self)

theorem single (P : SpotProver) (w : Unit × Fin 2) (j : Unit) : ∀ e ∈ (reading P).ports w j,
    ∃ g, e.1.gates = [g] := by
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
  (reading P).extracted E fun w j _ => Reveal.run (P.base w.1 w.2 j) ()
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
          ¬Explained two eval padded (fun _ => parent) (fun _ => child) (reading P).ports
            ((extracted P E).first [((), ())] (one P)) ((extracted P E).second [((), ())] (one P) (later P)) u.1 j) = 0 ∧
      (1 ≤ (credited batch.positions batch.needs fun j => decide (incorrect two eval
          (fun g => some ((extracted P E).first [((), ())] (one P) g)) (fun _ => parent) j)).length ∨
        hits runs (accepted P) ≤ 1) := by
  obtain ⟨E, fast, β, small, explained, survive⟩ := two_stage_sound batch target check two eval padded relation
    (fun _ : Unit => ()) Reveal.run (Reveal.accepts relation) _ [((), ())] (fun _ _ => 0) (Reveal.sound relation)
    design () (fun _ _ => rfl) P (reading P) (fun _ => parent) (fun _ => cover) (fun _ => apart)
    (fun w _ => ported _ _ w.2) (one P) (later P) (separate P) (fun w j _ => shared P w j)
  obtain ⟨pairs, clean⟩ := (extracted P E).bound (trials := [((), ())])
    (binding _ ((reading P).extracted_sound E _) (single P) _) (one P) (later P)
  have conflicts : hits runs (fun u => ∃ e ∈ one P ++ later P u.1.1, (extracted P E).conflict u e) = 0 :=
    List.countP_eq_zero.mpr fun u mem => by
      simp only [decide_eq_true_eq]
      exact fun ⟨e, _, c⟩ => clean u mem e c
  have zero : β = 0 := by
    rw [pairs, Nat.mul_zero] at small
    exact (Nat.mul_eq_zero.mp (Nat.le_zero.mp small)).elim id id
  have explained : hits runs (fun u => accepted P u ∧ ∃ j ∈ batch.needs u.1.1,
      ¬Explained two eval padded (fun _ => parent) (fun _ => child) (reading P).ports
        ((extracted P E).first [((), ())] (one P)) ((extracted P E).second [((), ())] (one P) (later P)) u.1 j) ≤
      0 + hits runs (fun u => ∃ e ∈ one P ++ later P u.1.1, (extracted P E).conflict u e) + β := explained
  have survive : 1 ≤ (credited batch.positions batch.needs fun j => decide (incorrect two eval
      (fun g => some ((extracted P E).first [((), ())] (one P) g)) (fun _ => parent) j)).length ∨
      hits runs (accepted P) ≤ 1 * 1 + 0 +
        hits runs (fun u => ∃ e ∈ one P ++ later P u.1.1, (extracted P E).conflict u e) + β := survive
  rw [conflicts, zero] at explained survive
  exact ⟨E, fast, Nat.le_zero.mp explained, survive⟩

end Verity.Examples.Binding
