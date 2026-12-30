module

public import verity.protocols.Message
public import verity.protocols.accounting.compute.Nominations
public import security.Proofs.Examples.Boolean

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

/- Four products over one-bit operands. This illustrates salt dependence
   and correction only. It establishes no physical work or credit. -/
namespace Verity.Salted

open Binary

def right (j : Fin 4) : Fin 19 := ⟨1+j.val, by omega⟩
def salt : Fin 19 := 5
def noisy : Fin 19 := 6
def witness (j : Fin 4) : Fin 19 := ⟨7+j.val, by omega⟩
def mask (j : Fin 4) : Fin 19 := ⟨11+j.val, by omega⟩
def resultGate (j : Fin 4) : Fin 19 := ⟨15+j.val, by omega⟩

private def binary {n : Nat} (op : Op 2) (x y : Fin n) : Gate Op n :=
  .apply op fun i => if i == 0 then x else y

def circuit : CircuitDescription Op where
  size := 19
  gate g :=
    if h : g.val < 6 then .input
    else if i : g.val = 6 then binary .add ⟨0, by omega⟩ ⟨5, by omega⟩
    else if k : g.val < 11 then binary .mul ⟨6, by omega⟩ ⟨g.val-6, by omega⟩
    else if l : g.val < 15 then binary .mul ⟨5, by omega⟩ ⟨g.val-10, by omega⟩
    else binary .add ⟨g.val-8, by omega⟩ ⟨g.val-4, by omega⟩
  outputCount := 4
  output := resultGate
  parts := .group fun i : Fin 5 =>
    if h : i.val < 4 then
      let g := witness ⟨i.val,h⟩
      .leaf [g] [g]
    else .group fun j : Fin 4 =>
      .leaf [noisy,witness j,mask j,resultGate j] [resultGate j]

theorem addresses (j : Fin 4) :
    circuit.query [j.val] = some ⟨[witness j].contains,[noisy,right j],[witness j]⟩ := by
  match j with
  | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ => rfl

/-- The raw and correction products both read the right operand. The
    noise and mask both read the salt. All internal wires disappear. -/
theorem product_ports (j : Fin 4) :
    (circuit.query [4,j.val]).map (fun b => (b.inputs,b.outputs)) =
      some ([(0 : Fin 19),salt,right j,salt,right j],[resultGate j]) := by
  match j with
  | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ => rfl

def raw (x y s : Bool) := xor x s && y

def trace (x : Bool) (r : Fin 4 → Bool) (s : Bool) : Fin 19 → Bool := fun g =>
  if h : g.val = 0 then x else if i : g.val < 5 then r ⟨g.val-1,by omega⟩
  else if k : g.val = 5 then s else if l : g.val = 6 then xor x s
  else if m : g.val < 11 then raw x (r ⟨g.val-7,by omega⟩) s
  else if n : g.val < 15 then s && r ⟨g.val-11,by omega⟩
  else
    let y := r ⟨g.val-15,by omega⟩
    xor (raw x y s) (s && y)

/-- These four computations belong to the product. Its inputs may be
    outputs from earlier periods and carry separate obligations. -/
def onProduct (p : circuit.Gate → Prop) (j : Fin 4) :=
  p noisy ∧ p (witness j) ∧ p (mask j) ∧ p (resultGate j)

def correct (τ : Fin 19 → Bool) (j : Fin 4) :=
  onProduct (circuit.correctAt eval τ) j

/-- The local equations depend on just the salt and six values. -/
abbrev equations (σ x y noisy raw mask out : Bool) : Prop :=
  noisy = xor x σ ∧ raw = (noisy && y) ∧ mask = (σ && y) ∧ out = xor raw mask

theorem equations.product {σ x y n w m z : Bool} (h : equations σ x y n w m z) :
    z = (x && y) := by
  obtain ⟨u,t,v,o⟩ := h
  rw [o,t,u,v]
  cases x <;> cases σ <;> cases y <;> rfl

theorem correct_iff (τ : Fin 19 → Bool) (j : Fin 4) : correct τ j ↔
    equations (τ salt) (τ 0) (τ (right j)) (τ noisy) (τ (witness j))
      (τ (mask j)) (τ (resultGate j)) := by
  match j with
  | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ => rfl

theorem honest (x : Bool) (r : Fin 4 → Bool) (s : Bool) (j : Fin 4) :
    correct (trace x r s) j := by
  rw [correct_iff]
  match j with
  | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ => exact ⟨rfl,rfl,rfl,rfl⟩

theorem product (τ : Fin 19 → Bool) (j : Fin 4) (h : correct τ j) :
    τ (resultGate j) = (τ 0 && τ (right j)) :=
  ((correct_iff _ _).mp h).product

/-- The declaration cannot choose the wiring of this fixed circuit.
    `addresses` and `correct_iff` establish the raw ports and correction.
    Only a raw multiplication path can nominate work. -/
private def isRawProduct (p : List Nat) (_ : SubcircuitDescription circuit.Gate) : Bool :=
  match p with
  | [j] => j < 4
  | _ => false

def work (paths : List (List Nat)) := Compute.checkNominations circuit isRawProduct paths

theorem work_iff (paths : List (List Nat)) :
    work paths = true ↔ paths.Nodup ∧ ∀ p ∈ paths, ∃ j : Fin 4, p = [j.val] := by
  unfold work
  constructor
  · intro ok
    have distinct := of_decide_eq_true (Bool.and_eq_true_iff.mp ok).2
    refine ⟨(List.pairwise_map.mp distinct).imp (fun eq same => eq (by rw [same])),?_⟩
    intro p hp
    obtain ⟨_,_,_,found⟩ := Compute.nominated _ _ _ ok p hp
    unfold isRawProduct at found
    split at found
    · exact ⟨⟨_,of_decide_eq_true found⟩,rfl⟩
    · contradiction
  · rintro ⟨unique,valid⟩
    unfold Compute.checkNominations
    simp only [Bool.and_eq_true, List.all_eq_true, List.forall_mem_map,
      decide_eq_true_eq, List.nodup_iff_pairwise_ne, List.pairwise_map]
    constructor
    · intro p hp
      obtain ⟨j,rfl⟩ := valid p hp
      simp [addresses,isRawProduct,j.isLt]
    · apply List.Pairwise.imp_of_mem _ unique
      intro p q hp hq ne
      obtain ⟨i,rfl⟩ := valid p hp
      obtain ⟨j,rfl⟩ := valid q hq
      simp [addresses,isRawProduct,i.isLt,j.isLt,witness]
      intro same
      have val : 7+i.val = 7+j.val := congrArg Fin.val (List.cons.inj same).1
      exact ne (by simp; omega)

/-- A nomination fixes the raw operands, witness gate and corresponding
    output. The two value equations still require local correctness. -/
theorem nominated {paths : List (List Nat)} (ok : work paths = true) {p : List Nat} (hp : p ∈ paths) :
    ∃ j : Fin 4, p = [j.val] ∧
      circuit.query p = some ⟨[witness j].contains,[noisy,right j],[witness j]⟩ ∧
      circuit.output j = resultGate j ∧ ∀ τ : Fin 19 → Bool, correct τ j →
        τ (witness j) = raw (τ 0) (τ (right j)) (τ salt) ∧
        τ (circuit.output j) = (τ 0 && τ (right j)) := by
  obtain ⟨j,rfl⟩ := ((work_iff paths).mp ok).2 p hp
  refine ⟨j,rfl,addresses j,rfl,fun τ valid => ⟨?_,product τ j valid⟩⟩
  obtain ⟨u,t,_⟩ := (correct_iff τ j).mp valid
  rw [t,u]
  rfl

/-- With four nominations every raw product is present, in any order. -/
theorem coverage {paths : List (List Nat)} (ok : (paths.length == 4 && work paths) = true)
    (j : Fin 4) : [j.val] ∈ paths := by
  obtain ⟨len,ok⟩ := Bool.and_eq_true_iff.mp ok
  obtain ⟨unique,valid⟩ := (work_iff paths).mp ok
  apply Decidable.byContradiction
  intro missing
  have five := List.nodup_cons.mpr ⟨missing,unique⟩
  have bound := five.length_le_of_subset (l₂ := (List.finRange 4).map (fun i => [i.val])) (by
    intro p hp
    rcases List.mem_cons.mp hp with rfl | inside
    · exact List.mem_map_of_mem (List.mem_finRange j)
    obtain ⟨i,rfl⟩ := valid p inside
    exact List.mem_map_of_mem (List.mem_finRange i))
  simp [beq_iff_eq.mp len] at bound

/-- Incorrect raw product or peeled output at this position. -/
def M (τ : Bits 19) (j : Fin 4) : Prop :=
  ¬ (τ noisy = xor (τ 0) (τ salt) ∧
     τ (witness j) = (τ noisy && τ (right j)) ∧
     τ (resultGate j) = (τ 0 && τ (right j)))

end Verity.Salted
