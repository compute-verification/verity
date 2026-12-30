module

public import evidence.Proofs.Training.Shared
public import evidence.Proofs.Accounting.Memory

@[expose] public section

/- Alternative experiments using fresh challenges. The runnable matrix
   period uses fixed challenges, analyzed separately in Accounting.Fixed. -/
set_option autoImplicit false
namespace Verity.Learning
open Accounting
variable {d c : Nat} {Op : Nat → Type} {C : CircuitDescription Op} {L : Type}
  {p : Placement C L} (q : Pebbling p) (devices : L → Prop) (ticks : Std.Rco Nat) (legal : q.Legal)
  (eval : ∀ {k}, Op k → Bits k → Bool) (side : Trial d → Bits c)
  (model : Store.Data → ({g // p.block devices ticks g} → Bool) → Bits d → Bool)

include legal in
/-- PoUS. Sample one of eight addresses after a common past. Count both a
    correct, timely response and a good predictor at the reply deadline. -/
theorem storage (x : Trial d → Fin 8 → C.Trace)
    (past : ∀ w g, C.computed g = false → p.tick g < ticks.lower → ∀ i, x w i g = x w 0 g)
    (fresh : ∀ u v, side u = side v → ∀ i g, p.supplied devices ticks g → x u i g = x v i g)
    (reply : Fin 8 → ({g // p.block devices ticks g} → Bool) → Bits 8)
    (one : Trial d → Fin 8 → Prop)
    (verified : ∀ w i, one w i → ∃ t, Store.checkRead (Store.audit w.1)
      t 0 (Store.encodeAddress i) (reply i (C.values (p.block devices ticks) (C.evaluate eval (x w i)))) = true) :
    let B := (q.resident devices ticks.lower).length + q.delivered devices ticks + (q.later devices ticks).length*7 + c
    hits (product (trials d) (List.finRange 8)) (fun z => one z.1 z.2 ∧
      learned z.1.2 (model z.1.1 (C.values (p.block devices ticks) (C.evaluate eval (x z.1 z.2))))) ≤
        7*(trials d).length + 2^B * 2^d := by
  classical
  intro B
  let record := fun w i => C.values (p.block devices ticks) (C.evaluate eval (x w i))
  let pass := fun w i => decide (one w i ∧ learned w.2 (model w.1 (record w i)))
  let E := fun w => PoUS.high 0 (pass w) = true
  have all (w) (h : E w) (i : Fin 8) :
      one w i ∧ learned w.2 (model w.1 (record w i)) := by
    have enough := of_decide_eq_true h
    have le := List.countP_le_length (l := List.finRange 8) (p := pass w)
    have eq : (List.finRange 8).countP (pass w) = (List.finRange 8).length := by
      rw [List.length_finRange] at le ⊢
      omega
    exact of_decide_eq_true (List.countP_eq_length.mp eq i (List.mem_finRange i))
  have cap := q.probes (m := 7) devices ticks legal eval x E side
    (fun w _ => past w) (fun u v _ _ => fresh u v)
  have exactRead (w) (hw : E w) (i : Fin 8) : reply i (record w i) = w.1 i :=
    Store.read_value (verified w i (all w hw i).1).choose_spec
  have high : hits (trials d) E ≤ 2^B * 2^d :=
    shared_all cap (fun u v hu hv eq => funext fun i =>
      (exactRead u hu i).symm.trans
        ((congrArg (reply i) (congrFun eq i)).trans (exactRead v hv i)))
      (fun data recs => model data (recs 0)) (fun w hw => (all w hw 0).2)
  rw [hits.count (trials d) (PoUS.high 0 ∘ pass) (event := E) (fun _ => Iff.rfl)] at high
  rw [hits.count _ (event := fun z : Trial d × Fin 8 => one z.1 z.2 ∧
    learned z.1.2 (model z.1.1 (record z.1 z.2))) (fun z => pass z.1 z.2)
    (fun _ => decide_eq_true_iff.symm)]
  exact Nat.le_trans (Storage.one_read (trials d) pass 0)
    (by rw [Nat.one_mul]; exact Nat.add_le_add_left high _)

include legal in
/-- PoUB. A fixed seed and one fresh position. The receipt and learned
    representation share the earlier deadline. Later openings are free. -/
theorem bandwidth (x : Trial d → C.Trace)
    (fresh : ∀ u v, side u = side v → ∀ g, p.supplied devices ticks g → x u g = x v g)
    (publish : ({g // p.block devices ticks g} → Bool) → Bits 146)
    (seed : Bits 8) (one : Trial d → Bool → Prop)
    (verified : ∀ w j, one w j → ∃ t v, Store.checkPass (Store.audit w.1)
      t seed (publish (C.values (p.block devices ticks) (C.evaluate eval (x w)))) (fun _ => j) v = true) :
    let B := (q.resident devices ticks.lower).length + q.delivered devices ticks + c
    hits (product (trials d) [false,true]) (fun z => one z.1 z.2 ∧
      learned z.1.2 (model z.1.1 (C.values (p.block devices ticks) (C.evaluate eval (x z.1))))) ≤
        (trials d).length + (2^B * 2^d) * 2^48 := by
  classical
  intro B
  let record := fun w => C.values (p.block devices ticks) (C.evaluate eval (x w))
  let pass := fun w j => decide (one w j ∧ learned w.2 (model w.1 (record w)))
  have cap := q.window devices ticks legal eval x (Store.both pass) side (fun u v _ _ => fresh u v)
  have bound := Store.receipt_bound (trials d) (trial_unique d) seed
    (fun w => (record w,w.2.1)) (publish ∘ record) pass
    (fun w j good => verified w j (of_decide_eq_true good).1)
    (cap.pair (bits (Store.both pass) (fun w => w.2.1)))
    (fun _ _ _ _ eq => congrArg publish (Prod.mk.inj eq).1) (by
      intro u v hu hv eq same
      obtain ⟨atCut,left⟩ := Prod.mk.inj eq
      have ok : learned u.2 (model u.1 (record u)) := (of_decide_eq_true (hu false)).2
      rw [same,atCut] at ok
      exact recover (left := true) left (identifies ok (of_decide_eq_true (hv false)).2))
  rw [hits.count _ (event := fun z : Trial d × Bool => one z.1 z.2 ∧
    learned z.1.2 (model z.1.1 (record z.1))) (fun z => pass z.1 z.2)
    (fun _ => decide_eq_true_iff.symm)]
  exact Nat.le_trans (Store.fresh_position (trials d) pass) (Nat.add_le_add_left bound _)

end Verity.Learning
