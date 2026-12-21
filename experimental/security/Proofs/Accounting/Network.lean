import security.Proofs.Accounting.Capacity
import security.Proofs.Accounting.Traffic

/-! A measured port sits at the receiving end of a directed link. It
reports a queue's releases. Its private observation is the ordered batch
offered at each tick. The security argument connects that observation
to actual copies, without expanding the auditor's own circuit. -/

namespace Verity.Matrix
open Accounting Party
variable {Op : Nat → Type} {C : CircuitDescription Op} {L : Type} {p : Placement C L}
  {space : L → Nat} {rate : L → L → Nat} {a b : L}

def payload (frames : List (Bits 16)) := frames.flatMap List.ofFn

/-- Physical observation premise at a named port. The origin and tick
    resolution have to agree with the hardware clock. No claim about D. -/
def sees (q : Pebbling p) (τ : C.Trace) (a b : L) (start : Nat) (obs : Net) :=
  ∀ i : Fin 32, (q.link a b (start+i.val)).map (fun d => τ d.gate) = payload (obs i)

/-- Relate a measured port to the entire cut using the topology and
    the link limits. Each arrival has one slot, including repeated bits. -/
theorem at_cut (devices : L → Prop) (q : Pebbling p) (τ : C.Trace)
    (fits : q.Fits space rate) (cut : Mediated devices rate a b)
    {start : Nat} {obs : Net} (tap : sees q τ a b start obs) (i : Fin 32) :
    (q.incoming devices (start+i.val)).map τ = payload (obs i) :=
  q.ingress devices τ fits cut (tap i)

theorem volume {G : Type} (incoming : Fin 32 → List G) (τ : G → Bool) (obs : Net)
    (each : ∀ i, (incoming i).map τ = payload (obs i))
    (frames : (List.ofFn obs).flatten.length = 16) :
    (List.ofFn incoming).flatten.length = 256 := by
  have scale (xs : List (Bits 16)) : (payload xs).length = xs.length * 16 := by
    induction xs with
    | nil => rfl
    | cons x xs ih =>
      unfold payload at *
      rw [List.flatMap_cons,List.length_append,List.length_ofFn,ih,List.length_cons,Nat.succ_mul]
      omega
  have sizes : (List.length ∘ incoming) = fun i => (obs i).length * 16 := by
    funext i
    exact (List.length_map (f := τ) (as := incoming i)).symm.trans
      ((congrArg List.length (each i)).trans (scale _))
  have total (xs : List (List (Bits 16))) :
      (xs.map fun l => l.length * 16).sum = xs.flatten.length * 16 := by
    induction xs with
    | nil => rfl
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

/-- The observed port carries the commitments selected by the decoder,
    even if other links exist. -/
theorem port (child : Child) (reg : Registration)
    (t : (system child).order.Tape Obs) (m : (system child).order.Messages)
    (net : (system child).order.sent (attester 1) ((system child).sends (attester 1) ((),()))
      t ((system child).order.visible (attester 1) m))
    (ok : (system child).verify (reg,()) ((system child).order.visible verifier m) = true)
    (q : Pebbling p) (τ : C.Trace) (start : Nat)
    (tap : sees q τ a b start (Period.messages t).network) :
    let d := (request child ((system child).order.visible verifier m)).declaration
    pinned reg d = true ∧
      (∀ i : Fin 32, q.carries τ a b (start+i.val) (Link.label i).toList
        (fun g => List.ofFn (root d g))) ∧
      (List.ofFn fun i : Fin 32 => q.link a b (start+i.val)).flatten.length = 256 := by
  intro d
  obtain ⟨pin,matchGrid,count⟩ := traffic child reg t m net ok
  have seen : sees q τ a b start (Link.expected d.roots) := matchGrid ▸ tap
  exact ⟨pin,fun i => (seen i).trans (frames d i),volume _ (fun d => τ d.gate) _ tap count⟩

open Classical in
/-- Ingress through any other directed link, in the same tick. -/
noncomputable def elsewhere (devices : L → Prop) (q : Pebbling p) (a b : L) (t : Nat) :=
  (q.moves t).filter fun d => decide (¬devices d.src ∧ devices d.dst ∧ ¬(d.src = a ∧ d.dst = b))

/-- Even with several paths, a separate total ingress limit bounds
    deliveries on the other paths. Include the declared slots exactly once. -/
theorem residual (devices : L → Prop) (firstTick : Nat) (q : Pebbling p) (τ : C.Trace)
    (outside : ¬devices a) (inside : devices b) {obs : Net}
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

/-- A verdict and an authentic network report determine both the bits
    and the volume of all arrivals through this cut. No storage attester,
    proof-soundness premise or prescribed prover behavior is used. -/
theorem network (child : Child) (reg : Registration)
    (t : (system child).order.Tape Obs) (m : (system child).order.Messages)
    (net : (system child).order.sent (attester 1) ((system child).sends (attester 1) ((),()))
      t ((system child).order.visible (attester 1) m))
    (ok : (system child).verify (reg,()) ((system child).order.visible verifier m) = true)
    (devices : L → Prop) (ticks : Std.Rco Nat) (q : Pebbling p) (τ : C.Trace)
    (fits : q.Fits space rate) (cut : Mediated devices rate a b)
    (tap : sees q τ a b ticks.lower (Period.messages t).network)
    (duration : ticks.upper = ticks.lower + 32) :
    let d := (request child ((system child).order.visible verifier m)).declaration
    pinned reg d = true ∧
    (∀ i : Fin 32, ticks.lower+i.val < ticks.upper ∧
      (q.incoming devices (ticks.lower+i.val)).map τ = payload (Link.expected (k := 16) d.roots i)) ∧
    q.delivered devices ticks = 256 := by
  intro d
  obtain ⟨pin,carried,count⟩ := port child reg t m net ok q τ ticks.lower tap
  refine ⟨pin,fun i => ⟨by omega,?_⟩,?_⟩
  · exact q.ingress devices τ fits cut ((carried i).trans (frames d i).symm)
  · unfold Pebbling.delivered Pebbling.received
    rw [show ticks.upper - ticks.lower = 32 by omega]
    simpa only [List.length_flatten,List.map_ofFn,Function.comp_def,
      q.all_incoming devices fits cut,List.length_map] using count

/-- The released registration constructor fixes the padding on four bytes. -/
theorem generated_registration {W : Type} (E : W → Prop) (data : W → Store.Data) :
    possibilities E (fun w => register (data w)) (2^32) := by
  have h := patterns E (fun w (i : Fin 4) => data w (Fin.natAdd 4 i)) (2^8) (fun _ => bits E _)
  apply h.map (fun d j => (Rows.encode (⟨d j,fun _ => false⟩ : Rows.Row 8 8)).get)
  intro _ _
  rfl

variable {W : Type} {s r c n : Nat}

/-- The actual ordered bits that entered the selected devices in n consecutive periods. -/
noncomputable def arrivals (devices : L → Prop) (firstTick : Nat) (n : Nat) (q : Pebbling p) (τ : C.Trace) :=
  fun i : Fin n => q.arrived devices (firstTick + 32*i.val) 32 τ

variable {circuit : W → CircuitDescription Op} {place : ∀ w, Placement (circuit w) L}

/-- A shared registration is charged once. No hypothesis about the computation
    of the receiver, or about which gate each arrival stands for, is needed here. -/
theorem ingress_bound (devices : L → Prop) (firstTick : Nat) (E : W → Prop)
    (run : ∀ w, Pebbling (place w)) (τ : ∀ w, (circuit w).Trace)
    (child : Child) (reg : W → Registration) (cost : possibilities E reg (2^r))
    (t : W → Fin n → (system child).order.Tape Obs) (m : W → Fin n → (system child).order.Messages)
    (net : ∀ w, E w → ∀ i, (system child).order.sent (attester 1)
      ((system child).sends (attester 1) ((),())) (t w i)
      ((system child).order.visible (attester 1) (m w i)))
    (ok : ∀ w, E w → ∀ i, (system child).verify (reg w,())
      ((system child).order.visible verifier (m w i)) = true)
    (fits : ∀ w, E w → (run w).Fits space rate)
    (cut : Mediated devices rate a b)
    (tap : ∀ w, E w → ∀ i : Fin n, sees (run w) (τ w) a b (firstTick + 32*i.val)
      (Period.messages (t w i)).network) :
    possibilities E (fun w => arrivals devices firstTick n (run w) (τ w)) (2^(r+192*n)) := by
  let d := fun w i => (request child ((system child).order.visible verifier (m w i))).declaration
  let obs := fun w i => (Period.messages (t w i)).network
  have cap := traffic_bound E reg d obs cost (fun w h i => by
    have res := traffic child (reg w) (t w i) (m w i) (net w h i) (ok w h i)
    exact ⟨res.1,res.2.1⟩)
  apply cap.map (fun record i j => payload (record i j))
  intro w h
  funext i j
  exact at_cut devices _ _ (fits w h) cut (tap w h i) j

private theorem equal_at_tick (devices : L → Prop) (firstTick : Nat)
    (run : ∀ w, Pebbling (place w)) (τ : ∀ w, (circuit w).Trace) {u v : W}
    (same : arrivals devices firstTick n (run u) (τ u) = arrivals devices firstTick n (run v) (τ v))
    (t : Fin (32*n)) :
    (run u).arrived devices firstTick (32*n) (τ u) t =
    (run v).arrived devices firstTick (32*n) (τ v) t := by
  let i : Fin n := ⟨t.val / 32,by omega⟩
  let j : Fin 32 := ⟨t.val % 32,by omega⟩
  have eq : firstTick + t.val = firstTick + 32*i.val + j.val := by dsimp [i,j]; omega
  unfold Pebbling.arrived
  rw [eq]
  exact congrFun (congrFun same i) j

/-- The same observation over consecutive periods, indexed by tick. This
    lets one receiver carry its memory across all periods, with no reset.
    Neither the gates nor their placements need agree across runs. -/
theorem consecutive (devices : L → Prop) (firstTick : Nat) (E : W → Prop)
    (run : ∀ w, Pebbling (place w)) (τ : ∀ w, (circuit w).Trace) {M : Nat}
    (cap : possibilities E (fun w => arrivals devices firstTick n (run w) (τ w)) M) :
    possibilities E (fun w => (run w).arrived devices firstTick (32*n) (τ w)) M := by
  apply cap.determines
  intro u v _ _ same
  funext t
  exact equal_at_tick devices firstTick run τ same t

/-- Connect the bound on actual incoming bits to every computed value
    inside the receiver. Boundary coverage follows from a legal pebbling.
    The remaining layout hypothesis concerns addresses and local inputs. -/
theorem receiver_bound (devices : L → Prop) (ticks : Std.Rco Nat) (E : W → Prop) (run : W → Pebbling p)
    (eval : ∀ {k}, Op k → Bits k → Bool) (x : W → C.Trace)
    (duration : ticks.upper = ticks.lower + 32*n)
    (cap : possibilities E (fun w => arrivals devices ticks.lower n (run w) (C.evaluate eval (x w))) (2^(r+192*n)))
    (legal : ∀ w, E w → (run w).Legal)
    (memory : ∀ w, E w → ((run w).resident devices ticks.lower).length ≤ s)
    (side : W → Bits c)
    (layout : Pebbling.explained devices ticks run (fun w => C.evaluate eval (x w)) E
      (fun w => arrivals devices ticks.lower n (run w) (C.evaluate eval (x w))) side) :
    possibilities E (fun w => C.values (p.block devices ticks) (C.evaluate eval (x w))) (2^(s+(r+192*n)+c)) := by
  let state := fun w => Pebbling.contents s ((run w).resident devices ticks.lower) (C.evaluate eval (x w))
  apply Accounting.block_bound C (p.block devices ticks) eval x state _ side cap
  apply Pebbling.coverage devices ticks run _ _ side legal memory layout
  intro u v hu hv same time lo hi
  let t : Fin (32*n) := ⟨time - ticks.lower,by omega⟩
  have eq := equal_at_tick (place := fun _ => p) devices ticks.lower run
    (fun w => C.evaluate eval (x w)) same t
  simpa only [Pebbling.arrived,t,Nat.add_sub_of_le lo] using eq

section
variable {t j h : Nat} (p : Placement C L) (devices : L → Prop) (ticks : Std.Rco Nat)
    (eval : ∀ {i}, Op i → Bits i → Bool) {event : W → Prop} (data : W → C.Trace)
    (run : W → Pebbling p)
    (child : Child) (registration : W → Registration) (cost : possibilities event registration (2^j))
    (tape : W → Fin t → (system child).order.Tape Obs)
    (m : W → Fin t → (system child).order.Messages)
    (net : ∀ w, event w → ∀ i, (system child).order.sent (attester 1)
      ((system child).sends (attester 1) ((),())) (tape w i)
      ((system child).order.visible (attester 1) (m w i)))
    (verified : ∀ w, event w → ∀ i, (system child).verify (registration w,())
      ((system child).order.visible verifier (m w i)) = true)
    (limits : ∀ w, event w → (run w).Fits space rate)
    (cut : Mediated devices rate a b)
    (tap : ∀ w, event w → ∀ i : Fin t, sees (run w) (C.evaluate eval (data w)) a b
      (ticks.lower + 32*i.val) (Period.messages (tape w i)).network)
    (duration : ticks.upper = ticks.lower + 32*t)
    (legal : ∀ w, event w → (run w).Legal)
    (memory : ∀ w, event w → ((run w).resident devices ticks.lower).length ≤ s)
    (extra : W → Bits h)
    (layout : Pebbling.explained devices ticks run (fun w => C.evaluate eval (data w)) event
      (fun w => arrivals devices ticks.lower t (run w) (C.evaluate eval (data w))) extra)

include cost net verified limits cut tap duration legal memory layout in
/-- Across periods the shared registration is charged once. Only the
    retained state, the ordered deliveries and other inputs can vary. -/
theorem period_bound :
    possibilities event (fun w => C.values (p.block devices ticks) (C.evaluate eval (data w))) (2^(s+(j+192*t)+h)) := by
  have cap := ingress_bound devices ticks.lower event run (fun w => C.evaluate eval (data w)) child registration cost
    tape m net verified limits cut tap
  exact receiver_bound devices ticks event run eval data duration cap legal memory extra layout

end

end Verity.Matrix
