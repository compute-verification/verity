import security.Proofs.Accounting.Program
import security.Proofs.Accounting.Receiver
import security.Proofs.Training.Joint

set_option autoImplicit false
namespace Verity.Learning
open Accounting Matrix

/-- One fixed task, arbitrary realized circuits. Auxiliary information
    includes retained state, control, addresses, timing and bypasses
    insofar as they affect the two observations beyond the frames. -/
theorem adaptive {Op : Nat → Type} {L A : Type} {d K : Nat} {E : Trial d → Prop}
    {C : Trial d → CircuitDescription Op}
    (p : ∀ w, Placement (C w) L) (devices : L → Prop) (ticks : Std.Rco Nat) (copies : ∀ w, Pebbling (p w))
    (τ : ∀ w, (C w).Trace) (read : ∀ w, Readout ((p w).block devices ticks))
    (ok : ∀ w, E w → Security.enforced (Requirements devices ticks (copies w) (read w) w.1) (τ w))
    (aux : Trial d → A) (cap : possibilities E aux K)
    (predict : Trial d → Bits d → Bool)
    (determined : ∀ u v, E u → E v →
      incoming devices ticks.lower (copies u) (τ u) = incoming devices ticks.lower (copies v) (τ v) → aux u = aux v →
      read u ((C u).values ((p u).block devices ticks) (τ u)) = read v ((C v).values ((p v).block devices ticks) (τ v)) ∧
      (u.1 = v.1 → predict u = predict v)) :
    hits (trials d) (fun w => E w ∧ learned w.2 (predict w)) ≤
      ((2^202 * K) * 2^24) * 2^d := by
  obtain ⟨_,frames,correct⟩ := channels p devices ticks copies τ Prod.fst read ok
  apply commonRecord.bound
  apply from_replies _ (frames.pair cap) _ correct predict
  · exact fun u v hu hv e => (determined u v hu hv (Prod.mk.inj e).1 (Prod.mk.inj e).2).1
  · exact fun u v hu hv e => (determined u v hu hv (Prod.mk.inj e).1 (Prod.mk.inj e).2).2

/-- Supply the joint observation premise of adaptive or from_program
    one tick at a time. The two decoders are fixed across runs. Only
    the predictor additionally gets the store. Charge the initial list
    and the stream of other inputs together, including visible lengths. -/
theorem local_observations {Op : Nat → Type} {L A Y : Type} {d : Nat}
    {C : Trial d → CircuitDescription Op} {p : ∀ w, Placement (C w) L}
    (devices : L → Prop) (start : Nat) (copies : ∀ w, Pebbling (p w))
    (τ : ∀ w, (C w).Trace) (extra : Trial d → Fin 32 → A) (out : Trial d → Fin 32 → Y)
    (step : Fin 32 → List Bool → List Bool → A → List Bool × Y)
    {E : Trial d → Prop}
    (runs : ∀ w, E w → (copies w).follows devices start (τ w) (extra w) (out w) step)
    (answers : (Fin 32 → Y) → Fin 5 → Bits 8)
    (model : Store.Data → (Fin 32 → Y) → Bits d → Bool)
    {reply : Trial d → Fin 5 → Bits 8} {predict : Trial d → Bits d → Bool}
    (reads : ∀ w, E w → reply w = answers (out w))
    (uses : ∀ w, E w → predict w = model w.1 (out w)) :
    let aux := fun w => ((copies w).stored devices start (τ w),extra w)
    ∀ u v, E u → E v →
      incoming devices start (copies u) (τ u) = incoming devices start (copies v) (τ v) →
      aux u = aux v → reply u = reply v ∧ (u.1 = v.1 → predict u = predict v) := by
  intro aux u v hu hv frames same
  obtain ⟨initial,inputs⟩ := Prod.mk.inj same
  have h := by_tick (p := p) devices start copies τ extra out step runs hu hv
    (k := 32) (Nat.le_refl _) initial (fun i _ => congrFun frames i)
    (fun i _ => congrFun inputs i)
  have eq : out u = out v := funext fun i => h.2 i i.isLt
  rw [reads u hu,reads v hv,uses u hu,uses v hv,eq]
  exact ⟨rfl,fun e => by rw [e]⟩

/-- Fix the code once, vary the initial bits and the interaction.
    Count on the original trial list. On a refusal there is no obligation
    to supply a completed trajectory. Only E uses the path data. -/
theorem from_program {Op : Nat → Type} {L A : Type} {n K : Nat}
    (eval : ∀ {k}, Op k → Bits k → Bool) (P : Program Op n)
    (initial : Trial 184 → Fin n → Program.Initial × Bool)
    (fresh : Trial 184 → Nat → List Program.Fresh)
    (child : Child) (sound : proves child)
    (t : Trial 184 → (system child).order.Tape Obs)
    (m : Trial 184 → (system child).order.Messages)
    (q : Trial 184 → Program.State eval) (E : Trial 184 → Prop)
    (real : ∀ w, E w → Program.Realizes eval P (initial w) (fresh w) (system child)
      (others w.1) (t w) (m w) (q w))
    (one : ∀ w, E w → (system child).verify (register w.1,())
      ((system child).order.visible .verifier (m w)) = true)
    (p : ∀ w, Placement (Program.unroll (q w)) L) (devices : L → Prop) (ticks : Std.Rco Nat)
    (copies : ∀ w, Pebbling (p w)) (read : ∀ w, Readout ((p w).block devices ticks))
    {a b : L} {space : L → Nat} {rate : L → L → Nat}
    (fits : ∀ w, E w → (copies w).Fits space rate)
    (cut : Mediated devices rate a b)
    (tap : ∀ w, E w → sees (copies w) (q w).history.value a b ticks.lower
      (Period.messages (t w)).network)
    (duration : ticks.upper = ticks.lower + 32)
    (produced : ∀ w, E w → let msg := Period.messages (m w)
      read w ((Program.unroll (q w)).values ((p w).block devices ticks) (q w).history.value) =
        Store.answers (Net := Net) (msg.storage,msg.bandwidth))
    (aux : Trial 184 → A) (cap : possibilities E aux K)
    (predict : Trial 184 → Bits 184 → Bool)
    (determined : ∀ u v, E u → E v →
      incoming devices ticks.lower (copies u) (q u).history.value = incoming devices ticks.lower (copies v) (q v).history.value →
      aux u = aux v →
      read u ((Program.unroll (q u)).values ((p u).block devices ticks) (q u).history.value) = read v ((Program.unroll (q v)).values ((p v).block devices ticks) (q v).history.value) ∧
      (u.1 = v.1 → predict u = predict v)) :
    2^22 * hits (trials 184) (fun w => E w ∧ learned w.2 (predict w)) ≤
      K * (trials 184).length := by
  have bound := adaptive p devices ticks copies (fun w => (q w).history.value) read (E := E)
    (fun w hw => program_enforces devices ticks (copies w) (read w) sound (real w hw) (one w hw)
      (fits w hw) cut (tap w hw) duration (produced w hw)) aux cap predict determined
  apply Nat.le_trans (Nat.mul_le_mul_left _ bound)
  rw [trial_size]
  apply Nat.le_of_eq
  simp only [Nat.mul_comm,Nat.mul_left_comm]

end Verity.Learning
