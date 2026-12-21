import security.Proofs.Training.Separation
import security.Proofs.Examples.Port

/- Same 512-gate circuit, registration, memory readout and 256 deliveries.
   Compare the information left with and without the sampled equations. -/
set_option autoImplicit false
namespace Verity.Example.Port
open Learning Matrix Accounting Party

private theorem inside (i : Fin 256) : placed.block receivers window (circuit.output i) := by
  have hi : ¬ 256 + i.val < 256 := by omega
  simp [Placement.block,placed,receivers,window,CircuitDescription.computed,circuit,hi,index]
  omega

abbrev Record := {g // placed.block receivers window g} → Bool
def outputs (r : Record) : Bits 256 := fun i => r ⟨_,inside i⟩

theorem outputs_eq (x : Bits 256) : outputs (circuit.values (placed.block receivers window) (trace x)) = x :=
  funext (receive x)

/-- This *example* reads the storage replies at physical frame locations
    1 and 4 through 7. This is a wiring choice, not a general protocol rule. -/
def replies (r : Record) : Fin 5 → Bits 8 :=
  Store.selected fun i b => outputs r ⟨16*i.val + b.val,by omega⟩

/-- Reserve byte 1 and the four registered frames. All 184 remaining
    positions carry the exact answer. In particular we use the blinds. -/
def encode (w : Trial 184) : Bits 256 := fun i =>
  if h : i.val < 16 then weights w.2 ⟨i.val,by omega⟩
  else if h : i.val < 24 then w.1 1 ⟨i.val-16,by omega⟩
  else if h : i.val < 64 then weights w.2 ⟨i.val-8,by omega⟩
  else if h : i.val < 128 then register w.1 ⟨(i.val-64)/16,by omega⟩ ⟨i.val%16,by omega⟩
  else weights w.2 ⟨i.val-72,by omega⟩

def decode (r : Record) : Bits 184 := fun j =>
  outputs r ⟨if j.val < 16 then j.val else if j.val < 56 then j.val+8 else j.val+72,
    by split; omega; split <;> omega⟩

private theorem registered_frame (w : Trial 184) (i : Fin 4) (k : Fin 16) :
    encode w ⟨16*(4+i.val)+k.val,by omega⟩ = register w.1 i k := by
  simp only [encode,dite_eq_right (show ¬16*(4+i.val)+k.val < 16 by omega),
    dite_eq_right (show ¬16*(4+i.val)+k.val < 24 by omega),
    dite_eq_right (show ¬16*(4+i.val)+k.val < 64 by omega),
    dite_eq_left (show 16*(4+i.val)+k.val < 128 by omega)]
  congr 1 <;> ext <;> dsimp only <;> omega

/-- A learning circuit that fits every task, preserves the registered
    frames and answers the memory challenge from its own computed gates. -/
theorem without_tiles (w : Trial 184) (salt : Bits 8) :
    let r := circuit.values (placed.block receivers window) (trace (encode w))
    pinned (register w.1) ⟨salt,encode w⟩ = true ∧
    replies r = Store.selected w.1 ∧ decode r = weights w.2 := by
  intro r
  refine ⟨?_,?_,?_⟩
  · apply List.all_eq_true.mpr
    intro j _
    apply List.all_eq_true.mpr
    intro k _
    apply beq_iff_eq.mpr
    unfold root word
    rw [← registered_frame w j k]
    apply congrArg (encode w)
    ext
    simp only [registeredInput,Fin.val_castAdd,Fin.val_natAdd]
    omega
  · unfold replies r
    rw [outputs_eq]
    funext i k
    cases i using Fin.cases with
    | zero =>
      change encode w ⟨16+k.val,_⟩ = w.1 1 k
      simp only [encode,dite_eq_right (show ¬16+k.val < 16 by omega),
        dite_eq_left (show 16+k.val < 24 by omega)]
      simp
    | succ j =>
      simp only [Store.selected,Fin.cases_succ,Store.block]
      refine (registered_frame w j (k.castAdd 8)).trans ?_
      simp only [register,Rows.encode,get_ofFn,Fin.addCases_left]
      rfl
  · unfold decode r
    rw [outputs_eq]
    funext i
    dsimp only [encode]
    split <;> try split
    all_goals repeat first | rw [dite_eq_left (by omega)] | rw [dite_eq_right (by omega)]
    all_goals first | rfl | (congr 1; ext; omega)

variable (send : Trial 184 → Bits 256)
  (model : Store.Data → Record → Bits 184 → Bool)
  (child : Child) (t : Trial 184 → (system child).order.Tape Obs)
  (m : Trial 184 → (system child).order.Messages)

def verified (w : Trial 184) := (system child).verify (register w.1,())
  ((system child).order.visible verifier (m w)) = true

/-- Change the learning algorithm, sender, model representation and
    proof implementation arbitrarily. Keep the same receiver wiring.
    Count all 2^(64 + 2*184) trials and no extra visibility. -/
theorem with_tiles (sound : proves child)
    (store : ∀ w, verified child m w → (system child).order.sent (attester 0)
      ((system child).sends (attester 0) ((),Store.inputs w.1 w.1 (attester 0)))
      (t w) ((system child).order.visible (attester 0) (m w)))
    (net : ∀ w, verified child m w → (system child).order.sent (attester 1)
      ((system child).sends (attester 1) ((),()))
      (t w) ((system child).order.visible (attester 1) (m w)))
    (port : ∀ w, verified child m w → (Period.messages (t w)).network = Link.expected (send w))
    (sends : ∀ w, verified child m w → let msg := Period.messages (m w)
      replies (circuit.values (placed.block receivers window) (trace (send w))) =
        Store.answers (Net := Net) (msg.storage,msg.bandwidth)) :
    2^22 * hits (trials 184) (fun w => verified child m w ∧
      learned w.2 (model w.1 (circuit.values (placed.block receivers window) (trace (send w))))) ≤
      (trials 184).length := by
  let E := verified child m
  let x := fun w g => send w (index g)
  let empty := fun _ : Trial 184 => (Fin.elim0 : Bits 0)
  have ok (w) (hw : E w) :
      Matrix.constrained placed receivers window (fun _ => transfer) (fun w => trace (send w))
        Prod.fst replies w := by
    refine ⟨_,enforces receivers window transfer replies w.1 (trace (send w)) child sound
      (t w) (m w) (store w hw) (net w hw) fits mediated ?_ rfl (sends w hw) hw⟩
    rw [port w hw]
    exact (observed _).1
  have cap := under_constraints (s := 0) placed receivers window identityBit x (fun _ => transfer)
    replies empty (fun d r => model d r.1) empty ok rfl (fun _ _ => legal)
    (fun _ _ => transfer.resident_bound fits .receiver 0)
    (fun _ _ _ _ _ _ => ⟨rfl,fun _ _ _ => rfl,fun g h => (no_local_input g h).elim⟩)
  apply Nat.le_trans (Nat.mul_le_mul_left (2^22) cap)
  rw [trial_size]
  have le (g r : Nat) : 2^(limit g r 0 0) ≤ 2^202 :=
    Nat.pow_le_pow_right (by decide) (Nat.min_le_right ..)
  apply Nat.le_trans (Nat.mul_le_mul_left _ (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _
    (Nat.mul_le_mul_right _ (le _ _)))))
  decide

end Verity.Example.Port
