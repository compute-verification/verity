module

public import evidence.Proofs.Examples.Separation
public import evidence.Examples.Matrix.Run

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

/- Non-vacuity checks for both sets of constraints. -/
set_option autoImplicit false
namespace Verity.Example.Port
open Learning (Trial label diagonal predict)
open Matrix Accounting

theorem perfect (w : Trial 184) (q : Bits 184) :
    label w.2 q q = predict (decode (circuit.values (placed.block receivers window) (trace (encode w)))) q := by
  rw [(without_tiles w (fun _ => false)).2.2,diagonal]

theorem delivered : transfer.delivered receivers window = 256 := by
  let x : Bits 256 := fun _ => false
  have release := (observed x).2
  have count := (Link.exact (obs := Link.expected (k := 16) x) (payload := x)
    (by rw [release]; rfl) (by rw [release])).2.2
  exact volume _ (trace x) _ (at_cut receivers transfer _ fits mediated (observed x).1) count

private theorem roundtrip (x : UInt8) : byte (Example.bits x) = x := by
  apply UInt8.toBitVec_inj.mp
  apply BitVec.eq_of_getLsbD_eq
  intro i h
  exact unpack_byte _ ⟨i,h⟩

private theorem lookup {α : Type} {n : Nat} (f : Fin n → α) (i : Fin n) :
    (Vector.ofFn f).get i = f i := Vector.getElem_ofFn (h := i.isLt)

variable (data : Store.Data) (salt : Bits 8)
private def honest : Declaration := ⟨salt,(declare salt (Example.compute data)).get⟩

private theorem entry (g : Matrix.Gate) :
    root (honest data salt) g = (Rows.encode ((Example.compute data salt).get g)).get :=
  Rows.word_publish Rows.encode (Example.compute data salt).get g

private theorem operand (i : Fin 8) :
    recover (honest data salt) (i.castAdd 8) = byte (data i) := by
  simp only [recover,entry,Rows.roundtrip,Example.compute,lookup,Fin.val_castAdd,
    dite_eq_left i.isLt]

private theorem sufficient (d : Declaration) (t : Fin 4)
    (eq : (recover d (raw t),recover d (result t)) =
      Pearl.tile d.salt t (recover d ∘ source t)) : ¬M d t :=
  fun h => h ((check_iff ..).mp (decide_eq_true eq))

private theorem correct_tile (t : Fin 4) : ¬M (honest data salt) t := by
  apply sufficient
  have ins : recover (honest data salt) ∘ source t = (byte ∘ data) ∘ Pearl.inputs t :=
    funext fun i => operand data salt (Pearl.inputs t i)
  rw [ins, show (honest data salt).salt = salt by rfl]
  simp only [recover,entry,Rows.roundtrip,Example.compute,lookup,Vector.getElem_ofFn,raw,result,
    dite_eq_right (show ¬8+t.val < 8 by omega),dite_eq_right (show ¬12+t.val < 8 by omega),
    ite_eq_left (show 8+t.val < 12 by omega),ite_eq_right (show ¬12+t.val < 12 by omega),
    roundtrip,Pearl.honest]
  have l : (⟨(8+t.val)%4,by omega⟩ : Fin 4) = t := by ext; dsimp; omega
  have r : (⟨(12+t.val)%4,by omega⟩ : Fin 4) = t := by ext; dsimp; omega
  rw [l,r]

/-- Every registered store has a physical realization on the same port
    for every salt and sample. This proves feasibility of the enforced
    properties. Running the honest parties is a separate executable test. -/
theorem realizable (i : Fin 4) :
    let d := honest data salt
    Requirements receivers window transfer replies data (trace d.roots) ⟨d,i⟩ := by
  intro d
  have first (j : Fin 8) :
      root d (j.castAdd 8) = (Rows.encode (⟨data j,fun _ => false⟩ : Rows.Row 8 8)).get := by
    unfold d
    simp only [entry,Example.compute,lookup,Fin.val_castAdd,dite_eq_left j.isLt]
  refine ⟨rfl,?_,fun j => correct_tile data salt (pair i j),?_,
    funext (at_cut receivers transfer _ fits mediated (observed d.roots).1),delivered⟩
  · apply List.all_eq_true.mpr
    intro j _
    apply List.all_eq_true.mpr
    intro k _
    exact beq_iff_eq.mpr (congrFun (first (Fin.natAdd 4 j)) k)
  · unfold replies
    rw [outputs_eq]
    apply congrArg Store.selected
    funext j k
    have val := congrFun (first j) (k.castAdd 8)
    simp only [Rows.encode,get_ofFn,Fin.addCases_left] at val
    refine Eq.trans ?_ val
    apply congrArg d.roots
    ext
    simp [Nat.mul_comm]

/-- All 128 matches can already be primary inputs. Even with the
    delivery, policy and sampled equations in realizable, a match
    alone does not force a fresh computation of any declared bit. -/
theorem already_inputs :
    Matches (fun _ => True) (fun d : Declaration => trace d.roots)
      declaredBit (fun g => circuit.computed g = false) (fun _ => True) := by
  rintro ⟨g,i⟩ _
  refine ⟨bit g (i.castAdd 8),?_,?_⟩
  · have lt : (bit g (i.castAdd 8)).val < 256 := by dsimp [bit]; omega
    simp [CircuitDescription.computed,circuit,lt]
  · intro d _
    change trace d.roots (bit g (i.castAdd 8)) = _
    rw [source_bit]
    unfold declaredBit recover
    rw [unpack_byte]
    rfl

/-- Even the mathematical product bits can all be primary inputs.
    Every honest store and salt belongs to this family by correct_tile. -/
theorem products_as_inputs (formed : Bool) :
    Matches (fun d => ∀ t, ¬M d t) (fun d => trace d.roots)
      (productBit formed) (fun g => circuit.computed g = false) (fun _ => True) := by
  apply match_products formed (d := id) (keep := fun _ => True)
  · intro i _
    obtain ⟨g,input,eq⟩ := already_inputs (productPosition formed i) trivial
    exact ⟨g,input,fun d _ => eq d trivial⟩
  · exact fun t _ d good => good t

end Verity.Example.Port

namespace Verity.Example.Port
open Learning
set_option exponentiation.threshold 512

/-- A class defined without any verdict or message. Hold the receiver and
    its physical limits fixed. Vary the sender's encoding and the predictor.
    Require more than 75% accuracy on at least half of all trials. -/
def prohibitedAtPort (send : Trial 184 → Bits 256)
    (model : Store.Data → Record → Bits 184 → Bool) :=
  prohibited (trials 184) (fun w => learned w.2) (2^431)
    (transfer.Legal ∧ transfer.Fits (fun _ => 0) rate)
    (fun w => model w.1 (circuit.values (placed.block receivers window) (trace (send w))))

theorem possible : prohibitedAtPort encode (fun _ r => predict (decode r)) := by
  refine ⟨⟨legal,fits⟩,?_⟩
  have all (w : Trial 184) : learned w.2
      (predict (decode (circuit.values (placed.block receivers window) (trace (encode w))))) := by
    rw [(without_tiles w (fun _ => false)).2.2]
    exact exact_fit _
  unfold learns
  rw [hits.count _ (fun _ => true) (fun w => iff_of_true (all w) rfl)]
  simp only [List.countP_true,trial_size]
  decide

/-- Apply under_tiles. Even allowing a quarter of all trials to refuse,
    joint success plus all refusals is strictly below one half. -/
theorem impossible (send : Trial 184 → Bits 256)
    (model : Store.Data → Record → Bits 184 → Bool) (one : Trial 184 → Prop)
    (joint : 2^22 * hits (trials 184) (fun w => one w ∧
      learned w.2 (model w.1 (circuit.values (placed.block receivers window) (trace (send w))))) ≤
      (trials 184).length)
    (reliable : hits (trials 184) (fun w => ¬one w) ≤ 2^430) :
    ¬prohibitedAtPort send model := by
  rw [trial_size] at joint
  apply exclusion one (joint := 2^410) _ reliable (by decide)
  intro _
  exact Nat.le_of_mul_le_mul_left (Nat.le_trans joint (by decide)) (by decide : 0 < 2^22)

end Verity.Example.Port
