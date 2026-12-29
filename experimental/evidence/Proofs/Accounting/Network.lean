module

public import security.Definitions.Complexity
public import security.Proofs.Accounting.Capacity
public import evidence.Proofs.Accounting.Traffic

/-! A measured port sits at the receiving end of a directed link. It
reports a queue's releases. Its private observation is the ordered batch
offered at each tick. The security argument connects that observation
to actual copies, without expanding the auditor's own circuit. -/

@[expose] public section

namespace Verity.Matrix
open Accounting
variable {Op : Nat → Type} {C : CircuitDescription Op} {L : Type} {p : Placement C L}
  {space : L → Nat} {rate : L → L → Nat} {a b : L}

variable {k : Nat}

def payload (frames : List (Bits k)) := frames.flatMap List.ofFn

/-- Physical observation premise at a named port. The origin and tick
    resolution have to agree with the hardware clock. No claim about D. -/
def sees (q : Pebbling p) (τ : C.Trace) (a b : L) (start : Nat) (obs : Link.Observation k) :=
  ∀ i : Fin 32, (q.link a b (start+i.val)).map (fun d => τ d.gate) = payload (obs i)

/-- Relate a measured port to the entire cut using the topology and
    the link limits. Each arrival has one slot, including repeated bits. -/
theorem at_cut (devices : L → Prop) (q : Pebbling p) (τ : C.Trace)
    (fits : q.Fits space rate) (cut : Mediated devices rate a b)
    {start : Nat} {obs : Link.Observation k} (tap : sees q τ a b start obs) (i : Fin 32) :
    (q.incoming devices (start+i.val)).map τ = payload (obs i) :=
  q.ingress devices τ fits cut (tap i)

/-- The report fixes all incoming values and their timing only with
    coverage. Gate sets and placements may vary across inputs. -/
theorem ingress {W : Type} {D : W → CircuitDescription Op}
    {place : ∀ w, Placement (D w) L} (devices : L → Prop) (start : Nat)
    (q : ∀ w, Pebbling (place w)) (τ : ∀ w, (D w).Trace) (obs : W → Link.Observation k)
    (fits : ∀ w, (q w).Fits space rate) (cut : Mediated devices rate a b)
    (tap : ∀ w, sees (q w) (τ w) a b start (obs w)) :
    obs ⟶[∞,0] (fun w (i : Fin 32) => ((q w).incoming devices (start+i.val)).map (τ w)) := by
  intro u v same
  funext i
  exact (at_cut devices _ _ (fits u) cut (tap u) i).trans
    ((congrArg (fun r : Link.Observation k => payload (r i)) same).trans
      (at_cut devices _ _ (fits v) cut (tap v) i).symm)

theorem volume {G : Type} (incoming : Fin 32 → List G) (τ : G → Bool) (obs : Link.Observation k)
    (each : ∀ i, (incoming i).map τ = payload (obs i))
    (frames : (List.ofFn obs).flatten.length = 16) :
    (List.ofFn incoming).flatten.length = 16*k := by
  have scale (xs : List (Bits k)) : (payload xs).length = xs.length * k := by
    induction xs with
    | nil => simp [payload]
    | cons x xs ih =>
      unfold payload at *
      rw [List.flatMap_cons,List.length_append,List.length_ofFn,ih,List.length_cons,Nat.succ_mul]
      exact Nat.add_comm _ _
  have sizes : (List.length ∘ incoming) = fun i => (obs i).length * k := by
    funext i
    exact (List.length_map (f := τ) (as := incoming i)).symm.trans
      ((congrArg List.length (each i)).trans (scale _))
  have total (xs : List (List (Bits k))) :
      (xs.map fun l => l.length * k).sum = xs.flatten.length * k := by
    induction xs with
    | nil => simp
    | cons x xs ih => simp [ih,Nat.add_mul]
  rw [List.length_flatten,List.map_ofFn,sizes]
  have eq := total (List.ofFn obs)
  rw [frames,List.map_ofFn] at eq
  exact eq

/-- Selected commitments determine the whole payload, including empty ticks. -/
theorem frames (d : Declaration) (i : Fin 32) :
    payload (Link.expected (k := 16) d.roots i) =
      (Link.label i).toList.flatMap (fun g => List.ofFn (root d g)) := by
  unfold Link.expected Link.scheduled
  cases Link.label i <;> rfl

open Classical in
/-- Ingress through any other directed link, in the same tick. -/
noncomputable def elsewhere (devices : L → Prop) (q : Pebbling p) (a b : L) (t : Nat) :=
  (q.moves t).filter fun d => decide (¬devices d.src ∧ devices d.dst ∧ ¬(d.src = a ∧ d.dst = b))

/-- Even with several paths, a separate total ingress limit bounds
    deliveries on the other paths. Include the declared slots exactly once. -/
theorem residual (devices : L → Prop) (firstTick : Nat) (q : Pebbling p) (τ : C.Trace)
    (outside : ¬devices a) (inside : devices b) {obs : Link.Observation k}
    (tap : sees q τ a b firstTick obs) (i : Fin 32) (limit : Nat)
    (budget : (q.incoming devices (firstTick + i.val)).length ≤ limit) :
    (elsewhere devices q a b (firstTick + i.val)).length + (payload (obs i)).length ≤ limit := by
  classical
  have size := congrArg List.length (tap i)
  rw [List.length_map] at size
  rw [← size]
  apply Nat.le_trans _ budget
  unfold Pebbling.incoming Pebbling.link elsewhere
  rw [List.length_map]
  generalize q.moves (firstTick + i.val) = ds
  induction ds with
  | nil => simp
  | cons d ds ih =>
    simp only [List.filter_cons,decide_eq_true_eq]
    by_cases onPort : d.src = a ∧ d.dst = b
    · have crosses : ¬devices d.src ∧ devices d.dst :=
        ⟨onPort.1.symm ▸ outside,onPort.2.symm ▸ inside⟩
      rw [ite_eq_right (fun h => h.2.2 onPort),ite_eq_left onPort,ite_eq_left crosses,
        List.length_cons,List.length_cons]
      omega
    · rw [ite_eq_right onPort]
      by_cases crosses : ¬devices d.src ∧ devices d.dst
      · rw [ite_eq_left ⟨crosses.1,crosses.2,onPort⟩,ite_eq_left crosses,
          List.length_cons,List.length_cons]
        omega
      · rw [ite_eq_right (fun h => crosses ⟨h.1,h.2.1⟩),ite_eq_right crosses]
        exact ih

/-- The released registration constructor fixes the padding on four bytes. -/
theorem generated_registration {W : Type} (E : W → Prop) (data : W → Store.Data) :
    possibilities E (fun w => register (data w)) (2^32) := by
  have h := patterns E (fun w (i : Fin 4) => data w (Fin.natAdd 4 i)) (2^8) (fun _ => bits E _)
  apply h.map (fun d j => (Rows.encode (⟨d j,fun _ => false⟩ : Rows.Row 8 8)).get)
  intro _ _
  rfl

/-- The actual ordered bits that entered the selected devices in n consecutive periods. -/
noncomputable def arrivals (devices : L → Prop) (firstTick : Nat) (n : Nat) (q : Pebbling p) (τ : C.Trace) :=
  fun i : Fin n => q.arrived devices (firstTick + 32*i.val) 32 τ

end Verity.Matrix
