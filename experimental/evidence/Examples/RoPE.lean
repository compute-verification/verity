module

public import verity.circuits.Repeat

@[expose] public section

/- 32 independent NeoX RoPE heads with D = 64. Each gate carries
   one BF16 word. This describes the wiring only. -/
namespace Verity.Example.RoPE

inductive Op : Nat → Type where
  | low : Op 4
  | high : Op 4

/-- Three arrays in the circuit. Each contains 32 heads of 64 words. -/
def gate (h : Fin 32) (p : Fin 3) (w : Fin 64) : Fin 6144 :=
  ⟨2048 * p.val + 64 * h.val + w.val, by omega⟩

def rotation (j : Fin 2048) : Op 4 := if j.val % 64 < 32 then .low else .high

/-- Both halves read x[i], x[i+32], cos[i], sin[i], in that order. -/
def operand (j : Fin 2048) (a : Fin 4) : Fin 4096 :=
  ⟨2048 * (a.val / 2) + 64 * (j.val / 64) + 32 * (a.val % 2) + j.val % 32, by omega⟩

def outputs (h : Fin 32) := (List.finRange 64).map (gate h 2)

def circuit : CircuitDescription Op :=
  { Repeat.map rotation operand with
    parts := .group fun h : Fin 32 => .leaf (outputs h) (outputs h) }

def source (h : Fin 32) (w : Fin 64) (a : Fin 4) :=
  gate h ⟨a.val / 2,by omega⟩ ⟨32 * (a.val % 2) + w.val % 32,by omega⟩

private theorem layout (h : Fin 32) (w : Fin 64) :
    let j : Fin 2048 := ⟨64 * h.val + w.val,by omega⟩
    circuit.gate (gate h 2 w) = .apply (rotation j)
      (fun a => (operand j a).castLE (by simp [gate]; omega)) ∧
    (fun a => (operand j a).castLE (by change 4096 ≤ 6144; decide)) = source h w := by
  let j : Fin 2048 := ⟨64 * h.val + w.val,by omega⟩
  have out : gate h 2 w = Repeat.result 4096 j := by ext; simp [gate,Repeat.result,j]; omega
  have eq := (Repeat.addresses (u := 4096) (arity := fun _ => 4) rotation
    (fun j a => (operand j a).castLE (by omega)) (Repeat.result 4096) j).2
  refine ⟨?_,?_⟩
  · have atGate (g : Fin 6144) (e : g = Repeat.result 4096 j) (le : 4096 ≤ g.val) :
        circuit.gate g = .apply (rotation j) (fun a => (operand j a).castLE le) := by
      subst g
      exact eq
    exact atGate _ out (by simp [gate]; omega)
  · funext a
    apply Fin.ext
    simp [operand,source,gate]
    omega

private theorem word (h : Fin 32) (w : Fin 64) :
    circuit.computed (gate h 2 w) = true ∧
    circuit.sources (gate h 2 w) = List.ofFn (source h w) := by
  obtain ⟨eq,args⟩ := layout h w
  unfold CircuitDescription.computed CircuitDescription.sources
  rw [eq]
  exact ⟨rfl,congrArg List.ofFn args⟩

theorem correct_word {V : Type} (f : ∀ {n}, Op n → (Fin n → V) → V)
    (τ : Fin 6144 → V) (h : Fin 32) (w : Fin 64) :
    circuit.correctAt f τ (gate h 2 w) ↔
    τ (gate h 2 w) = f (if w.val < 32 then Op.low else Op.high) (fun a => τ (source h w a)) := by
  obtain ⟨eq,args⟩ := layout h w
  unfold CircuitDescription.correctAt
  rw [eq,← args]
  have mod : (64*h.val+w.val)%64 = w.val := by omega
  simp only [rotation,mod,Fin.castLE]
  rfl

theorem ports (h : Fin 32) : (circuit.query [h.val]).map (fun b => (b.inputs,b.outputs)) =
    some ((List.finRange 64).flatMap fun w => List.ofFn (source h w),outputs h) := by
  have found : circuit.locate [h.val] = some (outputs h,outputs h) := by simp [CircuitDescription.locate,SelectionTree.find,circuit,h.isLt];rfl
  have distinct : (outputs h).Nodup := by
    apply List.pairwise_map.mpr
    apply (List.nodup_finRange 64).imp
    intro a b ne e
    exact ne (Fin.ext (Nat.add_left_cancel (congrArg Fin.val e)))
  have ops : (outputs h).all circuit.computed = true := by
    apply List.all_eq_true.mpr
    intro g hg
    obtain ⟨w,_,rfl⟩ := List.mem_map.mp hg
    exact (word h w).1
  have outs : (outputs h).all (outputs h).contains = true :=
    List.all_eq_true.mpr fun g hg => by simpa using hg
  have uses : (outputs h).flatMap circuit.sources =
      (List.finRange 64).flatMap fun w => List.ofFn (source h w) := by
    refine (List.flatMap_map (gate h 2) (fun g => circuit.sources g) (List.finRange 64)).trans ?_
    exact congrArg (fun f => (List.finRange 64).flatMap f) (funext fun w => (word h w).2)
  unfold CircuitDescription.query
  rw [found]
  dsimp only
  split
  case isFalse bad => exact (bad ⟨distinct,ops,outs⟩).elim
  simp only [uses]
  apply congrArg (fun l => some (l,outputs h))
  apply List.filter_eq_self.mpr
  intro g hg
  obtain ⟨w,_,hw⟩ := List.mem_flatMap.mp hg
  obtain ⟨a,rfl⟩ := List.mem_ofFn.mp hw
  change (!(outputs h).contains (source h w a)) = true
  simp [outputs,source,gate]
  intro i
  omega

/-- Three rows per head in the fixture. Flock places them in head order. -/
def row (h : Fin 32) (p : Fin 3) : Fin 96 := ⟨3 * h.val + p.val,by omega⟩

def project {α : Type} {k : Nat} (ids : Fin k → Fin 32) (openings : Fin 96 → α) :
    Fin k → Fin 3 → α :=
  fun i p => openings (row (ids i) p)

def read {α : Type} (h : Fin 32) (rows : Fin 3 → Fin 64 → α) (g : Fin 6144) : Option α :=
  if g.val / 64 % 32 == h.val then
    some (rows ⟨g.val / 2048,by omega⟩ ⟨g.val % 64, by omega⟩)
  else none

theorem read_project {α : Type} {k : Nat} (ids : Fin k → Fin 32) (words : Fin 96 → Fin 64 → α)
    (i : Fin k) (h : Fin 32) (p : Fin 3) (w : Fin 64) :
    read (ids i) (project ids words i) (gate h p w) =
      if h = ids i then some (words (row h p) w) else none := by
  have head : (gate h p w).val / 64 % 32 = h.val := by simp [gate]; omega
  simp only [read,head,beq_iff_eq,Fin.val_inj]
  split
  · subst h
    congr 1
    unfold project row gate
    congr 2 <;> simp <;> omega
  · rfl

end Verity.Example.RoPE
