module

public import security.Proofs.Unroll
public import security.Proofs.Accounting.Local
public import security.Proofs.Accounting.Coverage

/-! What can a receiver distinguish when the unrolled circuit, placement
and deliveries vary with the inputs? Count observable choices, including
empty ticks. Address information beyond the bit lists must be charged. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Accounting
variable {W : Type} {E : W → Prop} {s n K M : Nat}

/-- Silence, zero and one are three distinct observations for s = 1. -/
theorem variable_width (v : W → List Bool) (length : ∀ w, E w → (v w).length ≤ s) :
    possibilities E v (2^(s+1)-1) := by
  induction s generalizing v with
  | zero =>
    refine ⟨[[]],by decide,fun w hw => List.mem_singleton.mpr ?_⟩
    exact List.length_eq_zero_iff.mp (Nat.eq_zero_of_le_zero (length w hw))
  | succ s ih =>
    obtain ⟨xs,hx,used⟩ := ih (fun w => (v w).tail) (by
      intro w hw
      have := length w hw
      simp only [List.length_tail]
      omega)
    refine ⟨[] :: (xs.map (List.cons false) ++ xs.map (List.cons true)),?_,?_⟩
    · simp only [List.length_cons,List.length_append,List.length_map]
      rw [Nat.pow_succ 2 (s+1)]
      have := Nat.two_pow_pos (s+1)
      omega
    · intro w hw
      have mem := used w hw
      cases h : v w with
      | nil => simp
      | cons b bs =>
        change (v w).tail ∈ xs at mem
        rw [h] at mem
        change bs ∈ xs at mem
        cases b <;> simp [mem]

/-- When the width is fixed independently of the run there is no length charge. -/
theorem fixed_width (v : W → List Bool) (length : ∀ w, E w → (v w).length = s) :
    possibilities E v (2^s) := by
  apply (bits E (fun w (i : Fin s) => (v w)[i.val]?.getD false)).determines
  intro u w hu hw same
  apply List.ext_getElem ((length u hu).trans (length w hw).symm)
  intro i hi hj
  have := congrFun same ⟨i,by rw [← length u hu]; exact hi⟩
  simpa [List.getElem?_eq_getElem hi,List.getElem?_eq_getElem hj] using this

open Program in
/-- A decoder for the decisions and the unroller together recover the circuit.
    The bound permits any fixed decoder, regardless of its cost. -/
theorem wiring_of_advice (F : Description) (C : W → Computation BitOp)
    (ran : ∀ w, E w → ∃ x, F.execute x = some (C w))
    (decode : BitVec s → Option Word)
    (covers : ∀ w, E w → ∃ a, decode a = some (C w).decisions) :
    possibilities E (fun w => (C w).circuit) (2^s) := by
  apply (recovery_iff ..).mp
  refine ⟨fun a => ((decode a).bind F.unroll).map Sigma.fst, ?_⟩
  intro w hw
  obtain ⟨_,ok⟩ := ran w hw
  obtain ⟨a,eq⟩ := covers w hw
  refine ⟨a, ?_⟩
  change ((decode a).bind F.unroll).map Sigma.fst = _
  rw [eq,Option.bind,Description.unroll_execute ok]
  rfl

open Program in
/-- Even if the number of tests varies, at most s decisions select at
    most 2^s wirings. This counts circuits and tested wires jointly.
    The input values themselves can still vary within each wiring. -/
theorem wiring_bound (F : Description) (C : W → Computation BitOp)
    (ran : ∀ w, E w → ∃ x, F.execute x = some (C w))
    (tests : ∀ w, E w → (C w).circuit.tests.length ≤ s) :
    possibilities E (fun w => (C w).circuit) (2^s) := by
  let pad (w : W) := (C w).decisions ++ List.replicate (s - (C w).circuit.tests.length) false
  have size (w : W) (hw : E w) : (pad w).length = s := by
    simpa [pad,Computation.decisions,CircuitDescription.decisions] using Nat.add_sub_of_le (tests w hw)
  letI : Nonempty (CircuitDescription BitOp) := ⟨⟨0,(fun i => Fin.elim0 i),0,Fin.elim0,.empty,[],[]⟩⟩
  apply (fixed_width pad size).determines
  intro u v hu hv same
  obtain ⟨_,a⟩ := ran u hu
  obtain ⟨_,b⟩ := ran v hv
  have pre (w : W) : (C w).decisions <+: pad w := List.prefix_append _ _
  rcases List.prefix_or_prefix_of_prefix (same ▸ pre u : _ <+: pad v) (pre v) with h | h
  · have eq := Description.wiring a b h
    exact eq.1
  · have eq := Description.wiring b a h
    exact eq.1.symm

variable {Op : Nat → Type} {L A Y : Type} {C : W → CircuitDescription Op}
  {p : ∀ w, Placement (C w) L} {space : L → Nat} {rate : L → L → Nat}
  {a b : L}

/-- Initial storage and all other inputs. If the two are correlated,
    a tighter joint count can be supplied directly to observations. -/
theorem initial_inputs (b : L) (start : Nat) (q : ∀ w, Pebbling (p w))
    (τ : ∀ w, (C w).Trace) (fits : ∀ w, E w → (q w).Fits space rate)
    {extra : W → A} (aux : possibilities E extra K) :
    possibilities E (fun w => ((q w).stored (· = b) start (τ w),extra w))
      ((2^(space b+1)-1)*K) := by
  refine (variable_width _ ?_).pair aux
  intro w hw
  simpa only [Pebbling.stored,List.length_map] using (q w).resident_bound (fits w hw) b start

/-- Every delivered bit and its tick at a device with one possible ingress. -/
theorem arrivals_bound (start n : Nat) (q : ∀ w, Pebbling (p w))
    (τ : ∀ w, (C w).Trace) (fits : ∀ w, E w → (q w).Fits space rate)
    (cut : Mediated (· = b) rate a b) :
    possibilities E (fun w => (q w).arrived (· = b) start n (τ w)) ((2^(rate a b+1)-1)^n) := by
  apply patterns
  intro i
  apply variable_width
  intro w hw
  simp only [Pebbling.arrived,List.length_map,
    (q w).all_incoming _ (fits w hw) cut]
  exact (fits w hw).2 _ _ _

/-- Charge initial storage once and carry the final storage alongside
    the whole output. Intermediate copies add no independent choices. -/
theorem observations [Nonempty Y] (devices : L → Prop) (start : Nat)
    (q : ∀ w, Pebbling (p w)) (τ : ∀ w, (C w).Trace)
    (extra : W → Fin n → A) (out : W → Fin n → Y)
    (step : Fin n → List Bool → List Bool → A → List Bool × Y)
    (runs : ∀ w, E w → (q w).follows devices start (τ w) (extra w) (out w) step)
    (aux : possibilities E (fun w => ((q w).stored devices start (τ w),extra w)) K)
    (traffic : possibilities E (fun w => (q w).arrived devices start n (τ w)) M) :
    possibilities E (fun w => (out w,(q w).stored devices (start+n) (τ w))) (K*M) := by
  apply (aux.pair traffic).determines
  intro u v hu hv same
  obtain ⟨eq,packets⟩ := Prod.mk.inj same
  obtain ⟨initial,inputs⟩ := Prod.mk.inj eq
  have h := by_tick (p := p) devices start q τ extra out step runs hu hv
    (k := n) (Nat.le_refl _) initial (fun i _ => congrFun packets i)
    (fun i _ => congrFun inputs i)
  exact Prod.ext (funext fun i => h.2 i i.isLt) h.1

/-- Compare alternative probes of the same stored state. Each choice
    may unroll a different continuation. Count the table of later arrivals
    jointly, using patterns if only separate bounds are available. -/
theorem alternatives {m : Nat} [Nonempty Y]
    {circuit : W → Fin m → CircuitDescription Op}
    {place : ∀ w i, Placement (circuit w i) L}
    (devices : L → Prop) (start : Nat)
    (q : ∀ w i, Pebbling (place w i)) (τ : ∀ w i, (circuit w i).Trace)
    (initial : W → List Bool) (extra : W → Fin m → Fin n → A)
    (out : W → Fin m → Fin n → Y)
    (step : Fin m → Fin n → List Bool → List Bool → A → List Bool × Y)
    (past : ∀ w, E w → ∀ i, (q w i).stored devices start (τ w i) = initial w)
    (runs : ∀ w, E w → ∀ i, (q w i).follows devices start (τ w i) (extra w i) (out w i) (step i))
    (aux : possibilities E (fun w => (initial w,extra w)) K)
    (traffic : possibilities E (fun w i => (q w i).arrived devices start n (τ w i)) M) :
    possibilities E out (K*M) := by
  apply (aux.pair traffic).determines
  intro u v hu hv same
  obtain ⟨eq,packets⟩ := Prod.mk.inj same
  obtain ⟨shared,inputs⟩ := Prod.mk.inj eq
  funext i j
  have h := by_tick (p := fun w => place w i) devices start (fun w => q w i)
    (fun w => τ w i) (fun w => extra w i) (fun w => out w i) (step i)
    (fun w hw => runs w hw i) hu hv (k := n) (Nat.le_refl _)
    ((past u hu i).trans (shared.trans (past v hv i).symm))
    (fun t _ => congrFun (congrFun packets i) t)
    (fun t _ => congrFun (congrFun inputs i) t)
  exact h.2 j j.isLt

end Verity.Accounting
