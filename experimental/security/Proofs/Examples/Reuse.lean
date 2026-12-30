module

public import verity.circuits.Evaluation
public import security.Proofs.Training.Cost
public import security.Proofs.Examples.Boolean

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

/- A six-term binary dot feeds two one-term dots. All inputs are free.
   The last block spends four gates on one selected bit, paying one import. -/
set_option autoImplicit false
namespace Verity.Learning.Training.Reuse
open Verity.Complexity Verity.Binary CircuitDescription

def circuit : CircuitDescription Op where
  size := 29
  gate
    | ⟨13,_⟩ => .apply .mul (fun k => if k = 0 then 0 else 1)
    | ⟨14,_⟩ => .apply .add (fun k => if k = 0 then 13 else 12)
    | ⟨15,_⟩ => .apply .mul (fun k => if k = 0 then 2 else 3)
    | ⟨16,_⟩ => .apply .add (fun k => if k = 0 then 15 else 14)
    | ⟨17,_⟩ => .apply .mul (fun k => if k = 0 then 4 else 5)
    | ⟨18,_⟩ => .apply .add (fun k => if k = 0 then 17 else 16)
    | ⟨19,_⟩ => .apply .mul (fun k => if k = 0 then 6 else 7)
    | ⟨20,_⟩ => .apply .add (fun k => if k = 0 then 19 else 18)
    | ⟨21,_⟩ => .apply .mul (fun k => if k = 0 then 8 else 9)
    | ⟨22,_⟩ => .apply .add (fun k => if k = 0 then 21 else 20)
    | ⟨23,_⟩ => .apply .mul (fun k => if k = 0 then 10 else 11)
    | ⟨24,_⟩ => .apply .add (fun k => if k = 0 then 23 else 22)
    | ⟨25,_⟩ => .apply .mul (fun k => if k = 0 then 24 else 0)
    | ⟨26,_⟩ => .apply .add (fun k => if k = 0 then 25 else 12)
    | ⟨27,_⟩ => .apply .mul (fun k => if k = 0 then 24 else 1)
    | ⟨28,_⟩ => .apply .add (fun k => if k = 0 then 27 else 12)
    | _ => .input
  outputCount := 2
  output i := if i = 0 then 26 else 28

scoped instance instNeZeroNatSizeOpCircuit : NeZero circuit.size := ⟨by decide⟩

abbrev Run := Fin 12 → Bool

def free (w : Run) (i : Fin 14) :=
  if h : i.val < 12 then w ⟨i.val,h⟩ else decide (i.val = 13)

def name (g : circuit.Gate) : Fin 14 := ⟨g.val % 14,by omega⟩
def input (w : Run) := free w ∘ name
def block (g : circuit.Gate) : Fin 4 := ⟨(g.val - 13)/4,by
  have h : g.val < 29 := g.isLt
  omega⟩
def selected : Words circuit := [[24]]

/-- Both gates in each MAC have the same three input words. -/
def ports (g : circuit.Gate) : Words circuit :=
  if g.val < 13 then [] else
  if bound : g.val < 25 then
    let i := (g.val - 13) / 2
    [[⟨2*i,by change _ < 29; omega⟩],[⟨2*i+1,by change _ < 29; omega⟩],
      [⟨12+2*i,by change _ < 29; omega⟩]]
  else [[24],[if g.val < 27 then 0 else 1],[12]]

theorem layout :
    circuit.policy (fun _ => true) block 4 1 = true ∧
    circuit.computedGates.length = 16 ∧
    (circuit.chargedSources (fun _ => true) block 3) = [24] ∧
    ((circuit.blockGates block 3).filter (touches circuit ports selected)).length = 4 ∧
    (bits circuit selected).length = 1 := by decide

private def flip (i : Fin 12) : Run := fun j => decide (j ≠ i)

/-- All twelve free inputs matter to bit 24. -/
private theorem changes (i : Fin 12) :
    circuit.evaluate eval (input (fun _ => true)) 24 ≠
      circuit.evaluate eval (input (flip i)) 24 := by
  revert i
  decide +kernel

def value (w : Run) (_ : Fin 1) := circuit.evaluate eval (input w) 24

/-- Even a different four-gate binary decoder needs a bit. -/
theorem price (k : Nat) : (free ⟶[eval, (fun _ => True), 4, k] value) ↔ 1 ≤ k := by
  refine ⟨?_, fun le => relax eval _ (raw eval _ free value 4) (Nat.le_refl _) le⟩
  intro run
  by_cases enough : 1 ≤ k
  · exact enough
  have zero : k = 0 := by omega
  subst k
  obtain ⟨d,h,feed,out,valid⟩ := (no_message eval (fun _ => True)).mp run
  let used := out 0 :: d.computedGates.flatMap d.sources
  have volume (gs : List d.Gate) : (gs.flatMap d.sources).length ≤ gs.length * 2 := by
    induction gs with
    | nil => simp
    | cons g gs ih =>
      have a : (d.sources g).length ≤ 2 := by
        unfold CircuitDescription.sources
        cases d.gate g with
        | input => simp
        | apply op src => cases op <;> simp
      rw [List.flatMap_cons,List.length_append,List.length_cons]
      omega
  have len : used.length ≤ 9 := by
    have := volume d.computedGates
    simp only [used,List.length_cons]
    omega
  have agree (x y : d.Trace) (same : ∀ g ∈ used, x g = y g) :
      d.evaluate eval x ∘ out = d.evaluate eval y ∘ out := by
    have point (g : d.Gate) (vis : g ∈ used) : d.evaluate eval x g = d.evaluate eval y g := by
      induction g using (measure (fun i : d.Gate => i.val)).wf.induction with
      | h g ih =>
        have a := d.evaluate_correct eval x g
        have b := d.evaluate_correct eval y g
        unfold correctAt at a b
        cases op : d.gate g with
        | input =>
          have raw : d.computed g = false := by simp [computed,op]
          rw [d.evaluate_input eval x g raw,d.evaluate_input eval y g raw,same g vis]
        | apply oper src =>
          rw [op] at a b
          rw [a,b]
          apply congrArg (eval oper)
          funext i
          apply ih _ (src i).isLt
          apply List.mem_cons_of_mem
          exact List.mem_flatMap.mpr ⟨g,by simp [CircuitDescription.computedGates,computed,op],by
            simp only [sources,op]; exact List.mem_ofFn.mpr ⟨i,rfl⟩⟩
    funext i
    rw [show i = 0 by omega]
    exact point _ (List.mem_cons_self ..)
  have sub : (List.finRange 12).map (Fin.castLE (by decide : 12 ≤ 14)) ⊆ used.map feed := by
    intro a ha
    obtain ⟨i,_,rfl⟩ := List.mem_map.mp ha
    apply Decidable.byContradiction
    intro missing
    have same := agree (free (fun _ => true) ∘ feed) (free (flip i) ∘ feed) (by
      intro g hv
      have ne : feed g ≠ Fin.castLE (by decide : 12 ≤ 14) i := fun e =>
        missing (List.mem_map.mpr ⟨g,hv,e⟩)
      simp only [Function.comp_apply,free]
      split
      · simp [flip]; exact fun eq => ne (Fin.ext (congrArg (fun t : Fin 12 => t.val) eq))
      · rfl)
    rw [valid _ trivial,valid _ trivial] at same
    exact changes i (congrFun same 0)
  have unique : ((List.finRange 12).map (Fin.castLE (by decide : 12 ≤ 14))).Nodup := by decide
  have lower := unique.length_le_of_subset sub
  rw [List.length_map,List.length_map,List.length_finRange] at lower
  omega

theorem hard : Joint eval (fun _ => True) free circuit input 4 1 1 selected := by
  intro S sub k decoder
  have eq : bits circuit S ⊆ [24] := by
    intro a ha
    obtain ⟨w,hw,h⟩ := List.mem_flatten.mp (List.mem_eraseDups.mp ha)
    have ew : w = [24] := List.mem_singleton.mp (sub hw)
    exact ew ▸ h
  have nd : (bits circuit S).Nodup :=
    by
      suffices ∀ xs : List circuit.Gate, xs.eraseDups.Nodup from this _
      intro xs
      induction xs using (measure List.length).wf.induction with
      | h xs ih =>
        cases xs with
        | nil => simp
        | cons a ys =>
          rw [List.eraseDups_cons, List.nodup_cons]
          exact ⟨by simp, ih _ (Nat.lt_succ_of_le (List.length_filter_le ..))⟩
  have bound := nd.length_le_of_subset eq
  simp only [List.length_singleton] at bound
  simp only [Nat.one_mul]
  by_cases z : (bits circuit S).length = 0
  · omega
  have i : Fin (bits circuit S).length := ⟨0,by omega⟩
  have e : (bits circuit S).get i = 24 := List.mem_singleton.mp (eq (List.get_mem _ _))
  apply Nat.le_trans bound
  apply (price k).mp
  have pick := project eval (fun _ => True) decoder (fun _ : Fin 1 => i)
  simp only [Function.comp_def,e] at pick
  exact pick

/-- The example meets the operand claim for four of the sixteen gates.
    No claim about the training difficulty of the function is needed. -/
theorem coverage : Hardness eval (fun _ => True) free circuit input ports 4 1 1 4 True := by
  intro _
  refine ⟨selected,?_,by decide,hard⟩
  intro u hu
  have e : u = [24] := List.mem_singleton.mp hu
  rw [e]
  exact List.mem_flatMap.mpr ⟨25,by decide,by decide⟩

/-- At rate 1/4, every block including the last obeys the occupied-gate cap. -/
theorem occupied : ∀ j, 4 * (circuit.chargedSources (fun _ => true) block j).length ≤
    (circuit.blockGates block j).length := by decide

/-- Same hard bit, two real MACs. Even one gate per bit is too optimistic. -/
theorem reuse_needed {r : Nat} (bound : Packed circuit block ports selected r (fun _ => 0)) :
    4 ≤ r := by
  obtain ⟨S,sub,seen,used,rest⟩ := bound 3
  have upper : (bits circuit S).length ≤ 1 := by
    have h := local_bound eval (fun _ => True) free circuit input block 3 hard sub seen
      (fun _ read visible => local_cost eval (fun _ => True) free circuit (fun _ => true)
        block 3 input name (fun _ _ _ _ _ => rfl) layout.1 read visible)
    simpa using h
  let work := (circuit.blockGates block 3).filter (touches circuit ports selected)
  have split := (List.filter_append_perm (touches circuit ports S) work).length_eq
  rw [List.length_append,show work.length = 4 from layout.2.2.2.1] at split
  have cap := Nat.le_trans used (Nat.mul_le_mul_left r upper)
  rw [Nat.mul_one] at cap
  unfold work at split
  change _ ≤ 0 at rest
  omega

/-- Move just the two final XORs into a separate block. Each reads the
    preceding product, not the hard multiplicand. The MAC annotation stays. -/
def split (g : circuit.Gate) : Fin 5 :=
  if g = 26 ∨ g = 28 then 4 else (block g).castSucc

theorem split_layout :
    circuit.policy (fun _ => true) split 4 2 = true ∧
    circuit.blockGates split 4 = [26,28] ∧
    circuit.chargedSources (fun _ => true) split 4 = [25,27] := by decide

private theorem hidden_bit : ¬ Visible circuit split 4 24 := by
  unfold Visible
  rw [split_layout.2.1]
  simp only [List.mem_cons,List.not_mem_nil,or_false]
  rintro (h | ⟨g,h,src⟩)
  · exact (by decide : ¬ ((24 : circuit.Gate) = 26 ∨ (24 : circuit.Gate) = 28)) h
  rcases h with rfl | rfl <;> revert src <;> decide

/-- Even unlimited reuse cannot charge these two gates by local visibility. -/
theorem spill_needed {r : Nat} {miss : Fin 5 → Nat}
    (bound : Packed circuit split ports selected r miss) : 2 ≤ miss 4 := by
  obtain ⟨S,sub,seen,_,rest⟩ := bound 4
  have empty : S = [] := by
    cases S with
    | nil => rfl
    | cons u us =>
      have e : u = [24] := List.mem_singleton.mp (sub (by simp))
      exact (hidden_bit (seen 24 (List.mem_eraseDups.mpr
        (List.mem_flatten.mpr ⟨u,by simp,by simp [e]⟩)))).elim
  rw [empty] at rest
  exact rest

end Verity.Learning.Training.Reuse
