import security.Proofs.Correspondence
import security.Proofs.Transfer.Bound
import security.Proofs.Transfer.Splice
import security.Proofs.Accounting.Capacity

/-! Apply the static theorem to the distinct circuits actually selected
by one Core program. Bounds on any one circuit use the original input law.
No correctness or task bound is conditioned on reaching a branch. -/
set_option autoImplicit false
namespace Verity.Transfer.Dataflow
open Verity Program InputComplexity Classical
abbrev Net := CircuitDescription BitOp
abbrev Run := Computation BitOp
variable {W I J Y O A D H Z : Type}

private def inputs (d : Net) : List d.InputGate :=
  (List.finRange d.size).filterMap fun i =>
    if h : d.computed i = false then some ⟨i,h⟩ else none

private theorem input_mem (d : Net) (i : d.InputGate) : i ∈ inputs d := by
  exact List.mem_filterMap.mpr ⟨i.val,List.mem_finRange _,by simp [i.property]⟩

private noncomputable def offset (d : Net) (i : d.InputGate) : Nat :=
  (List.getElem?_of_mem (input_mem d i)).choose

private noncomputable def feed (d : Net) (zero : I) (ports : List I) (g : d.Gate) : I :=
  if h : d.computed g = false then ports[offset d ⟨g,h⟩]?.getD zero else zero

/-- The same input wiring works on every run of the same shape, even
when the program reads inputs between gates. -/
private theorem replay (d : Net) (x : I → Bool) (zero : I) (ports : List I)
    (values : d.InputGate → Bool) (choices : List d.Gate)
    (same : (Computation.mk d values choices).inputBits = ports.map x) :
    d.evaluate BitOp.eval (x ∘ feed d zero ports) =
      (Computation.mk d values choices).trace BitOp.eval := by
  have e : (inputs d).map values = ports.map x := by
    rw [← same]
    unfold inputs Computation.inputBits
    rw [List.map_filterMap]
    apply congrArg (fun f => (List.finRange d.size).filterMap f)
    funext i
    split <;> rfl
  apply d.evaluate_congr
  intro i hi
  let j : d.InputGate := ⟨i,hi⟩
  have pos : (inputs d)[offset d j]? = some j :=
    (List.getElem?_of_mem (input_mem d j)).choose_spec
  have found := congrArg (fun l => l[offset d j]?) e
  simp only [List.getElem?_map,pos,Option.map_some] at found
  simp only [Function.comp_apply,feed,dite_eq_left hi]
  change x (ports[offset d j]?.getD zero) = values j
  cases h : ports[offset d j]? <;> simp [h] at found ⊢
  exact found.symm

/-- A readout can depend on the circuit, never on the value of a wire.
None permits programs with a different output shape off the good event. -/
abbrev Read (O : Type) := (d : Net) → O → Option d.Gate

abbrev observed (p : Read O) (c : Run) (v : O → Bool) :=
  Materialized (c.trace BitOp.eval) v (p c.circuit)

/-- Once the shape and input layout agree, a readout selects the same
    sources throughout the family. Apply this to both T and the private answer. -/
private theorem on_shape {E : W → Prop} {d : Net} {C : W → Run} {X : W → I → Bool}
    {p : Read O} {v : W → O → Bool} {ports : List I}
    (zero : I) (live : ∃ w, E w)
    (shape : ∀ w, E w → (C w).circuit = d)
    (layout : ∀ w, E w → (C w).inputBits = ports.map (X w))
    (seen : ∀ w, E w → observed p (C w) (v w)) :
    Matches E (trace d (feed d zero ports) X) v (fun _ => True) (fun _ => True) := by
  apply match_inputs (source := p d) (fun _ _ _ => trivial) live
  intro w hw
  have eq := shape w hw
  have yes := seen w hw
  have inputs := layout w hw
  subst d
  generalize C w = c at inputs yes ⊢
  obtain ⟨d,values,choices⟩ := c
  unfold trace
  rw [replay d (X w) zero ports values choices inputs]
  exact yes

variable {ws : List W} {hs : List H} {xs : List A} {X : W → I → Bool} {T : W → J → Bool}
  {task : W → A} {data : A → D → Bool} {Q : A → (Y → Bool) → Prop}
  {G α δ den err scale N s : Nat} {b : Cost}

/-- Count the possible shapes on the good event. A sharper bound than
the number of branch strings can be supplied when paths reconverge. -/
theorem across {E : W → Prop} {C : W → Run} {y : W → Y → Bool}
    (zero : I) (ports : List I) (pin : Read J) (answer : Read Y)
    (layout : ∀ w, E w → (C w).inputBits = ports.map (X w))
    (checked : ∀ w, E w → observed pin (C w) (T w))
    (output : ∀ w, E w → observed answer (C w) (y w))
    (cover : Verity.Accounting.possibilities E (fun w => (C w).circuit) N)
    (cap : ∀ w, E w → (C w).circuit.computedGates.length ≤ G)
    (simple : ∀ (d : Net) (f : d.Gate → I) (r : Y → d.Gate) (F : W → Prop),
      d.computedGates.length ≤ G →
      Matches F (trace d f X) T (fun _ => True) (fun _ => True) →
      α * ws.length < den * hits ws F →
      InformationalSimplicity ws task xs data b F (fun w => trace d f X w ∘ r))
    (ban : Task.Hard xs (Within data · b) Q δ den) :
    den * hits ws (fun w => E w ∧ Q (task w) (y w)) ≤ N * max α δ * ws.length := by
  let num := max α δ
  let onPath (d : Net) (w : W) := E w ∧ (C w).circuit = d
  let win (d : Net) (w : W) := onPath d w ∧ Q (task w) (y w)
  have each (d : Net) : den * hits ws (win d) ≤ num*ws.length := by
    by_cases live : ∃ w, onPath d w
    · have shape : ∀ w, onPath d w → (C w).circuit = d := fun _ h => h.2
      have inputs : ∀ w, onPath d w → (C w).inputBits = ports.map (X w) :=
        fun w h => layout w h.1
      have m := on_shape zero live shape inputs (p := pin) (v := T) (fun w h => checked w h.1)
      obtain ⟨r,pr⟩ := pins (C := d) (feed := feed d zero ports) (X := X)
        (on_shape zero live shape inputs (p := answer) (v := y) (fun w h => output w h.1))
      obtain ⟨w,hw,eq⟩ := live
      have size := cap w hw
      rw [eq] at size
      refine Nat.le_trans (Nat.mul_le_mul_left _ (hits.mono ws ?_))
        (on_matches ban (simple d (feed d zero ports) r _ size m))
      exact fun t h => ⟨h.1, (pr t h.1).symm ▸ h.2⟩
    · have no : win d = (fun _ => False) := by
        funext w
        exact propext ⟨fun hit => live ⟨w,hit.1⟩,False.elim⟩
      simp [no,hits]
  obtain ⟨ds,len,mem⟩ := cover
  have union (l : List Net) : den * hits ws (fun w => ∃ d ∈ l, win d w) ≤ l.length*num*ws.length := by
    induction l with
    | nil => simp [hits]
    | cons d ds ih =>
      have split := hits.split ws (a := fun w => ∃ i ∈ d::ds, win i w)
        (b := win d) (c := fun w => ∃ i ∈ ds, win i w) (fun w hit => by simpa using hit)
      refine Nat.le_trans (Nat.mul_le_mul_left _ split) ?_
      rw [Nat.mul_add,List.length_cons,Nat.succ_mul,Nat.add_mul,Nat.add_comm _ (num * ws.length)]
      exact Nat.add_le_add (each d) ih
  exact Nat.le_trans (Nat.mul_le_mul_left _ (hits.mono ws
    (fun w hit => ⟨_,mem w hit.1,⟨hit.1,rfl⟩,hit.2⟩)))
    (Nat.le_trans (union ds) (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ len)))

/-- Closed Core programs. For each visible tape choose one program and
one layout of the input word including the two initial constants. The
shape may now vary with the input. Failed runs may be outside E.
The query error is paid once, outside the union over circuits. -/
theorem by_unrolling {accept : W → H → Prop} {view : W → H → Z} {E : Z → W → Prop}
    {C : Z → W → Run} {y : Z → W → Y → Bool}
    (P : Z → Description) (input : Z → W → Word)
    (zero : I) (ports : Z → List I) (pin : Z → Read J) (answer : Z → Read Y)
    (layout : ∀ z w, (ports z).map (X w) = false :: true :: input z w)
    (ran : ∀ z w, E z w → (P z).unroll (input z w) = some (C z w))
    (tests : ∀ z w, E z w → (C z w).choices.length ≤ s)
    (checked : ∀ z w, E z w → observed (pin z) (C z w) (T w))
    (output : ∀ z w, E z w → observed (answer z) (C z w) (y z w))
    (independent : IndependentView hs view)
    (error : AcceptedOutside ws hs accept view E err scale)
    (cap : ∀ z w, E z w → (C z w).circuit.computedGates.length ≤ G)
    (simple : ∀ (d : Net) (f : d.Gate → I) (r : Y → d.Gate) (F : W → Prop),
      d.computedGates.length ≤ G →
      Matches F (trace d f X) T (fun _ => True) (fun _ => True) →
      α * ws.length < den * hits ws F →
      InformationalSimplicity ws task xs data b F (fun w => trace d f X w ∘ r))
    (ban : Task.Hard xs (Within data · b) Q δ den) :
    Task.Joint (pairs ws hs) (fun p => task p.1) (fun p => accept p.1 p.2)
      (fun p => y (view p.1 p.2) p.1) Q (2^s * max α δ * scale + err*den) (den*scale) := by
  apply lift_bound (win := fun z w => Q (task w) (y z w)) independent error
  intro z
  have shapes := Verity.Accounting.wiring_bound (P z) (C z)
    (fun w h => ⟨_,ran z w h⟩) (tests z)
  exact across zero (ports z) (pin z) (answer z)
    (fun w ok => (Description.inputs (ran z w ok)).trans (layout z w).symm)
    (checked z) (output z) (shapes.map Prod.fst (fun _ _ => rfl))
    (cap z) simple ban

/-- Core charges each reached test and each emitted bit as work.
A budget on total work is a conservative bound on NANDs. -/
theorem gate_budget (c : Run) {G : Nat} (bound : c.work ≤ G) :
    c.circuit.computedGates.length ≤ G := by
  unfold Computation.work at bound
  omega

end Verity.Transfer.Dataflow
