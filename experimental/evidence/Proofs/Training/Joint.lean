module

public import security.Proofs.Task
public import security.Proofs.Composition
public import evidence.Proofs.Training.Bounds
public import evidence.Proofs.Accounting.Receiver

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

/- Only the number of possible observations and the memory replies
   they determine matter for this task. -/
set_option autoImplicit false
namespace Verity.Learning
open Accounting Matrix
variable {d : Nat} {E : Trial d → Prop}

private def unusedBytes (s : Store.Data) : Fin 3 → Bits 8 :=
  fun i => s (if i = 0 then 0 else if i = 1 then 2 else 3)

private theorem restore {s z : Store.Data} (eq : Store.selected s = Store.selected z)
    (rest : unusedBytes s = unusedBytes z) : s = z := by
  funext i
  match i with
  | ⟨0,_⟩ => exact congrFun rest 0
  | ⟨1,_⟩ => exact congrFun eq 0
  | ⟨2,_⟩ => exact congrFun rest 1
  | ⟨3,_⟩ => exact congrFun rest 2
  | ⟨4,_⟩ => exact congrFun eq 1
  | ⟨5,_⟩ => exact congrFun eq 2
  | ⟨6,_⟩ => exact congrFun eq 3
  | ⟨7,_⟩ => exact congrFun eq 4

/-- Check for vacuity before claiming a training exclusion. Even with
    all labels free, the five bytes need room in the receiver. -/
theorem service {K : Type} {seen : Trial d → K} {B : Nat}
    (cap : possibilities E seen (2^B)) (answers : K → Fin 5 → Bits 8)
    (correct : ∀ w, E w → answers (seen w) = Store.selected w.1) :
    hits (trials d) E ≤ (2^B * 2^24) * (2^d * 2^d) := by
  have aux : possibilities E (fun w => unusedBytes w.1) (2^24) :=
    patterns E _ (2^8) (fun _ => bits E _)
  have free := (bits E (fun w => w.2.1)).pair (bits E (fun w => w.2.2))
  apply ((cap.pair aux).pair free).count _ (trial_unique d)
  intro u v hu hv same
  obtain ⟨h,labels⟩ := Prod.mk.inj same
  obtain ⟨eq,rest⟩ := Prod.mk.inj h
  exact Prod.ext (restore ((correct u hu).symm.trans
    ((congrArg answers eq).trans (correct v hv))) rest) labels

/-- The two storage replies and the bandwidth opening share byte six.
    These are facts available by the final reply, with a fixed challenge.
    An earlier receipt alone need not determine the opening. -/
theorem final_record {R : Type} {N : Nat} (record : Trial d → R) (cap : possibilities E record N)
    (f : Trial d → Bits d → Bool)
    (reads : ∀ u v, E u → E v → record u = record v → (u.1 1,u.1 6) = (v.1 1,v.1 6))
    (opening : ∀ u v, E u → E v → record u = record v →
      ∀ j, u.1 (Store.block 1 j) = v.1 (Store.block 1 j))
    (model : ∀ u v, E u → E v → record u = record v → u.1 = v.1 → f u = f v) :
    commonRecord E f N (2^24) := by
  have extra : possibilities E (fun w => unusedBytes w.1) (2^24) :=
    patterns E _ (2^8) (fun _ => bits E _)
  have unit : possibilities E (fun _ => ()) 1 := ⟨[()],by decide,fun _ _ => by simp⟩
  rw [← Nat.mul_one N]
  refine from_communication record (fun _ => ()) (fun s => (s 1,s 6))
    (fun s j => s (Store.block 1 j)) _ cap unit
    (fun u v hu hv e _ => reads u v hu hv e)
    (fun u v hu hv e _ => funext (opening u v hu hv e)) extra ?_
    (fun u v hu hv e _ => model u v hu hv e)
  intro u v _ _ r o z
  apply restore _ z
  funext i
  cases i using Fin.cases with
  | zero => exact congrArg Prod.fst r
  | succ j => exact congrFun o j

/-- The transcript supplies both observations. The same record, plus
    the store, must determine the predictor. -/
theorem from_replies {K : Type} {N : Nat}
    (record : Trial d → K) (cap : possibilities E record N)
    (reply : Trial d → Fin 5 → Bits 8)
    (correct : ∀ w, E w → reply w = Store.selected w.1)
    (predict : Trial d → Bits d → Bool)
    (answers : ∀ u v, E u → E v → record u = record v → reply u = reply v)
    (fixed : ∀ u v, E u → E v → record u = record v → u.1 = v.1 → predict u = predict v) :
    commonRecord E predict N (2^24) := by
  have sel (u v : Trial d) (a : E u) (b : E v) (eq : record u = record v) :=
    (correct u a).symm.trans ((answers u v a b eq).trans (correct v b))
  refine final_record record cap predict ?_ ?_ fixed
  · intro u v hu hv e
    exact Prod.ext (congrFun (sel u v hu hv e) 0) (congrFun (sel u v hu hv e) 3)
  · exact fun u v hu hv e j => congrFun (sel u v hu hv e) j.succ

/-- Addresses one and six and the opening at four through seven
    identify five bytes. The other three cost 24 bits of ambiguity. -/
theorem five {K : Type} {seen : Trial d → K} {N : Nat}
    (cap : possibilities E seen N) (answers : K → Fin 5 → Bits 8)
    (correct : ∀ w, E w → answers (seen w) = Store.selected w.1)
    (model : Store.Data → K → Bits d → Bool) :
    hits (trials d) (fun w => E w ∧ learned w.2 (model w.1 (seen w))) ≤
      (N * 2^24) * 2^d := by
  apply commonRecord.bound
  exact from_replies seen cap (answers ∘ seen) correct _
    (fun _ _ _ _ eq => congrArg answers eq)
    (fun _ _ _ _ eq st => by rw [st,eq])

variable {Op : Nat → Type} {C : CircuitDescription Op} {L : Type}
    (p : Placement C L) (devices : L → Prop) (ticks : Std.Rco Nat)
    (eval : ∀ {i}, Op i → Bits i → Bool) (x : Trial d → C.Trace)
    {f : Nat} (bypass : Trial d → Bits f)
    (model : Store.Data → (({g // p.block devices ticks g} → Bool) × Bits f) → Bits d → Bool)

/-- The prohibited class 𝒞₋ for this experiment. Vary C and its placement
    and interfaces with the task, input convention and caps fixed. The
    chosen devices and deadline select the block charged for the task. -/
def forbidden (maxOps allowed required : Nat) : Prop :=
  prohibited (trials d) (fun w => target allowed w.2) required
    (C.work (p.block devices ticks) (fun _ => 1) ≤ maxOps)
    (fun w => model w.1 (C.values (p.block devices ticks) (C.evaluate eval (x w)),bypass w))

local notation "observed" => (fun w : Trial d => C.values (p.block devices ticks) (C.evaluate eval (x w)))
local notation "cost" => (C.work (p.block devices ticks) (fun _ => 1))

/-- Consume the two conclusions of Matrix.receiver_limit.
    The task sees the same block that supplied the five bytes. -/
theorem joint {B δ : Nat} (one : Trial d → Prop)
    (answers : Readout (p.block devices ticks))
    (accounted : possibilities E observed (2^B) ∧
      ∀ w, E w → answers (observed w) = Store.selected w.1)
    (miss : hits (trials d) (fun w => one w ∧ ¬E w) ≤ δ) :
    Task.Joint (trials d) Prod.snd one (fun w => model w.1 (observed w,bypass w)) learned
      (δ + ((2^B * 2^f) * 2^24) * 2^d) (trials d).length := by
  apply Task.joint_count.mpr
  have limit := five (accounted.1.pair (bits E bypass)) (answers ∘ Prod.fst) accounted.2 model
  apply Security.sound (actual := fun w => (w.2,model w.1 (observed w,bypass w)))
    (prohibited := fun z => learned z.1 z.2) miss
  exact Nat.le_trans (hits.mono _ fun _ h => h.2) limit

/-- If the budget is too small for the target success frequency,
    a reliable implementation cannot belong to 𝒞₋. -/
theorem rule_out {δ : Nat} (one : Trial d → Prop)
    (answers : Readout (p.block devices ticks))
    (bound : Nat → Nat) (mono : ∀ a b, a ≤ b → bound a ≤ bound b)
    (accounted : possibilities E observed (2^(bound cost)) ∧
      ∀ w, E w → answers (observed w) = Store.selected w.1)
    (miss : hits (trials d) (fun w => one w ∧ ¬E w) ≤ δ)
    (maxOps allowed required refusals : Nat)
    (reliable : hits (trials d) (fun w => ¬one w) ≤ refusals)
    (margin : 4*allowed < 2^d)
    (gap : δ + ((2^(bound maxOps) * 2^f) * 2^24) * 2^d + refusals < required) :
    ¬forbidden p devices ticks eval x bypass model maxOps allowed required := by
  apply exclusion _ _ reliable gap
  intro small
  have limit := Task.joint_count.mp (joint p devices ticks eval x bypass model one answers accounted miss)
  have le := mono _ _ small
  apply Nat.le_trans _ (Nat.le_trans limit (Nat.add_le_add_left
    (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _
      (Nat.pow_le_pow_right (by decide : 0 < 2) le)))) _))
  exact hits.mono _ (fun _ h => ⟨h.1,strict margin h.2⟩)

end Verity.Learning
