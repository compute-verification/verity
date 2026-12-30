module

public import verity.circuits.Evaluation
public import verity.circuits.Query

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

namespace Verity.CircuitDescription

variable {Op : Nat → Type} (d e : CircuitDescription Op)

theorem grows.trans {a b c : CircuitDescription Op} (ab : a.grows b) (bc : b.grows c) :
    a.grows c := by
  obtain ⟨i,gi,ti,j,oj⟩ := ab
  obtain ⟨k,gk,tk,l,ol⟩ := bc
  refine ⟨Nat.le_trans i k,fun x => (gi x).trans (gk _),?_,Nat.le_trans j l,fun x => ?_⟩
  · have mapped := (ti.map (Fin.castLE k)).trans tk
    rw [List.map_map] at mapped
    exact mapped
  exact (congrArg (Fin.castLE k) (oj x)).trans (ol _)

def earlier (m : Nat) (i : d.Gate) : Fin (d.size + (e.size - m)) :=
  i.castLE (Nat.le_add_right _ _)

variable {m : Nat} (pins : Fin m → d.Gate)

def later (j : e.Gate) : Fin (d.size + (e.size - m)) :=
  if h : j.val < m then d.earlier e m (pins ⟨j.val,h⟩)
  else ⟨d.size + (j.val - m),by omega⟩

/-- Agreement on the shared inputs is necessary and sufficient to form
    one trace. This includes traces with incorrect gates. -/
theorem trace_iff {V : Type} (h : m ≤ e.size) (τ : d.Gate → V) (σ : e.Gate → V) :
    (∃ ρ : Fin (d.size + (e.size - m)) → V,
      ρ ∘ d.earlier e m = τ ∧ ρ ∘ d.later e pins = σ) ↔
      ∀ j : Fin m, σ (j.castLE h) = τ (pins j) := by
  constructor
  · rintro ⟨ρ,rfl,rfl⟩ j
    simp [later,j.isLt]
  · intro agree
    refine ⟨fun g => if old : g.val < d.size then τ ⟨g.val,old⟩
                   else σ ⟨m + (g.val - d.size),by omega⟩, ?_, ?_⟩
    · funext i
      simp [earlier,i.isLt]
    · funext j
      by_cases old : j.val < m
      · simpa [later,old,earlier] using (agree ⟨j.val,old⟩).symm
      · simp [later,old,Nat.not_lt.mpr (Nat.le_add_right d.size (j.val - m))]
        congr 1
        ext
        simp; omega

private def reindex (j : e.Gate) (k : Nat) (atK : k = d.size + (j.val - m)) :
    Verity.Gate Op k :=
  match e.gate j with
  | .input => .input
  | .apply op src => .apply op fun i =>
      let g := (src i).castLE (Nat.le_of_lt j.isLt)
      ⟨(d.later e pins g).val,by
        have small : g.val < j.val := (src i).isLt
        unfold later
        split
        · exact Nat.lt_of_lt_of_le (pins _).isLt (by omega)
        · simp; omega⟩

private def rewire {G H : Type} (f : G → H) (keep : G → Bool) :
    Subcircuits G → Subcircuits H
  | .empty => .empty
  | .leaf ops outs =>
    if ops.all keep then .leaf (ops.map f) (outs.map f) else .empty
  | .group child => .group fun i => rewire f keep (child i)

/-- Prefix paths by the side of the composition. A pin is a reference
    to an existing wire. It contributes no positions to the new range. -/
private def appendCalls (d e : CircuitDescription Op) {m : Nat} (pins : Fin m → d.Gate) :
    List Call :=
  let offset := fun i => d.size + (i - m)
  let wire := fun i => if h : i < m then (pins ⟨i,h⟩).val else offset i
  (d.calls.map fun c => { c with path := 0 :: c.path }) ++
    (e.calls.map fun c => { c with
      path := 1 :: c.path, start := offset c.start,
      stop := offset c.stop, inputs := c.inputs.map wire, outputs := c.outputs.map wire })

/-- Feed a prefix of inputs from existing gates, without copying their values.
    A query on the second circuit cannot claim an old source as its operation. -/
def append (h : m ≤ e.size) (_valid : ∀ j : Fin m, e.gate (j.castLE h) = .input) :
    CircuitDescription Op where
  size := d.size + (e.size - m)
  gate k :=
    if old : k.val < d.size then d.gate ⟨k.val,old⟩
    else d.reindex e pins ⟨m + (k.val - d.size),by omega⟩ k.val (by simp; omega)
  outputCount := d.outputCount + e.outputCount
  output j :=
    if old : j.val < d.outputCount then d.earlier e m (d.output ⟨j.val,old⟩)
    else d.later e pins (e.output ⟨j.val - d.outputCount,by omega⟩)
  calls := appendCalls d e pins
  tests := d.tests.map (d.earlier e m) ++ e.tests.map (d.later e pins)
  parts := .group fun side : Fin 2 =>
    if side == 0 then rewire (d.earlier e m) (fun _ => true) d.parts
    else rewire (d.later e pins) (fun j => m ≤ j.val) e.parts

variable (h : m ≤ e.size) (valid : ∀ j : Fin m, e.gate (j.castLE h) = .input)

private theorem gate_earlier (i : d.Gate) :
    (d.append e pins h valid).gate (d.earlier e m i) = d.gate i := by
  simp [append,earlier,i.isLt]

theorem grows_append : d.grows (d.append e pins h valid) := by
  refine ⟨Nat.le_add_right _ _, fun i => (d.gate_earlier e pins h valid i).symm,
    List.prefix_append _ _, Nat.le_add_right _ _, ?_⟩
  intro j
  simp [append,earlier,j.isLt]

private theorem gate_later (j : e.Gate) (fresh : m ≤ j.val) :
    (d.append e pins h valid).gate (d.later e pins j) =
      d.reindex e pins j _ (by simp [later, Nat.not_lt.mpr fresh]) := by
  have index : ∀ h, (⟨m + (j.val - m),h⟩ : e.Gate) = j :=
    by intro; ext; simp; omega
  simp [append,later,Nat.not_lt.mpr fresh,Nat.not_lt.mpr (Nat.le_add_right d.size (j.val - m)),index]

variable {V : Type} (eval : ∀ {n}, Op n → (Fin n → V) → V)
  (τ : (d.append e pins h valid).Gate → V)

/-- Both equivalences are local, including on an incorrect trace. -/
theorem correct_earlier (i : d.Gate) :
    (d.append e pins h valid).correctAt eval τ (d.earlier e m i) ↔
      d.correctAt eval (τ ∘ d.earlier e m) i := by
  unfold correctAt
  rw [d.gate_earlier e pins h valid]
  cases d.gate i <;> rfl

theorem correct_later (j : e.Gate) (fresh : m ≤ j.val) :
    (d.append e pins h valid).correctAt eval τ (d.later e pins j) ↔
      e.correctAt eval (τ ∘ d.later e pins) j := by
  unfold correctAt
  rw [d.gate_later e pins h valid j fresh]
  unfold reindex
  cases e.gate j <;> rfl

/-- Start with one copy. Each subsequent copy takes its first width inputs
    from gates of the preceding copy. Links are newest first. The second
    result locates the last copy's gates in the whole circuit. -/
def unroll {Link : Type} (step : CircuitDescription Op) {width : Nat}
    (next : Link → Fin width → step.Gate) (fits : width ≤ step.size)
    (inputs : ∀ j : Fin width, step.gate (j.castLE fits) = .input) :
    List Link → (c : CircuitDescription Op) × (step.Gate → c.Gate)
  | [] => ⟨step, id⟩
  | link :: past =>
    let prev := unroll step next fits inputs past
    let wire := prev.2 ∘ next link
    ⟨prev.1.append step wire fits inputs, prev.1.later step wire⟩

/-- Extending a circuit cannot change any earlier value when inputs
    already delivered agree. This says nothing about freshness of coins. -/
theorem prefix_values (growth : d.grows e) (x : d.Gate → V) (y : e.Gate → V) :
    ∃ le : d.size ≤ e.size, (∀ g, d.computed g = false → x g = y (g.castLE le)) →
      d.evaluate eval x = e.evaluate eval y ∘ Fin.castLE le := by
  obtain ⟨le,gates,_⟩ := growth
  refine ⟨le,fun same => d.evaluate_eq eval x _ ?_ ?_⟩
  · intro g
    have ok := e.evaluate_correct eval y (g.castLE le)
    unfold correctAt at ok ⊢
    rw [← gates g] at ok
    cases hgate : d.gate g <;> rw [hgate] at ok <;> exact ok
  · intro g input
    exact (same g input).trans (e.evaluate_input eval y (g.castLE le)
      (by cases hg : d.gate g <;> simp [computed, ← gates g,hg] at input ⊢)).symm

end Verity.CircuitDescription
