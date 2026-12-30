module

public import security.Proofs.Examples.Transfer.SameInputs
public import security.Proofs.Transfer.Survivors
public import security.Proofs.Transfer.Dataflow

/-! Sample a bank of XORs. For each selected XOR check all four NAND
    values. Different positions can be wrong on different inputs.
    The prover fixes the report before the sample. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.SameInputs
open Verity Program InputComplexity FullHash SPOT
variable {t s k h e r a : Nat} {xs : List (Data t)} {C : CircuitDescription BitOp}

def sampledBudget (t s k h : Nat) : Cost :=
  let B := 4*(3*t-k)+s+16*(11*h-1)
  ⟨4,2,4*k+B,2*k+2*B⟩

open Classical in
noncomputable def wrong (report : Data t → Checked t → Bool) (w : Data t) (i : Pair t) :=
  decide (¬∀ j, report w (i,j) = T w (i,j))

/-- The declared function restricted to the chosen XORs. -/
def selected (js : List (Pair t)) (w : Data t) (j : {i // i ∈ js} × Fin 4) :=
  T w (j.1.val,j.2)

/-- The transfer needs only a joint size bound on the matching inputs. -/
theorem partial_transfer {Y : Type} (pos : 0 < t) (u : Uniform xs) (high : 0 < h)
    (js : List (Pair t)) (nd : js.Nodup) (len : js.length = k)
    ⦃E : Data t → Prop⦄ ⦃g : Data t → Y → Bool⦄
    (run : Size id (Complexity.joint (selected js) g) (12*t+s) E)
    (large : xs.length < 2^h * hits xs E) :
    DistributionalComm xs id xs id (sampledBudget t s k h) E g := by
  have : Nonempty (V t) := ⟨⟨0,pos⟩,false,0⟩
  let A := {j // j ∈ js}
  let pick : A → Pair t := Subtype.val
  letI : Listed A := ⟨js.attach,List.mem_attach _⟩
  have charged := selected_sources pick (fun _ _ h => Subtype.ext h) js.attach (Parents.attach_nd nd) u high
  have low := XorBlocks.simple (row ∘ pick) (col ∘ pick) js.attach (List.mem_attach js)
  rw [List.length_attach,len] at charged low
  have residual := charged.residual (B := 4*(3*t-k)+s+16*(11*h-1))
    run (by simpa using large) (by omega)
  have simple := DistributionalComm.of_low
    (List.length_pos_of_mem (u.full (fun _ => false))) low
  exact simple.recover (b := sampledBudget t s k h) (fun _ _ => trivial) residual
    (by simp [sampledBudget]) (by simp [sampledBudget]) (by simp only [sampledBudget]; omega) (by simp only [sampledBudget]; omega)

/-- A report is fixed before the sample. For each sample, at most
    2^d wirings suffice to produce the report and private outputs jointly.
    The wiring may depend on the input. Each extra bit d strengthens the
    per-wiring requirement by one bit, with no change to the audit. -/
theorem sampled_choices {I : Type} {d : Nat} (pos : 0 < t) (u : Uniform xs) (high : 0 < h)
    (enough : 3*t ≤ r*(e+1)) (le : k+e ≤ 3*t)
    (ratio : 3*t-e ≤ 2^a*(3*t-e-k))
    (room : s+3*(3*t-k)+28*(11*(h+a*e+d)-1) < 6*t)
    (report : Data t → Checked t → Bool)
    (out : List (Pair t) × Unit → Data t → Private t → Bool)
    (pick : List (Pair t) × Unit → Data t → I)
    (few : ∀ z, Accounting.possibilities (fun _ => True) (pick z) (2^d))
    (run : ∀ z i, (∃ w, pick z w = i) → Size id (Complexity.joint report (out z)) (12*t+s) (fun w => pick z w = i)) :
    Task.Joint (pairs xs (pairs (draws (jobs t) (r*h)) [()])) Prod.fst
      (fun p => ∀ j ∈ p.2.1, wrong report p.1 j ≠ true)
      (fun p => out p.2 p.1) Q 2 (2^h) := by
  have stronger : 0 < h+a*e+d := by omega
  have hard := private_hard (b := sampledBudget t s k (h+a*e+d)) u stronger
    (by simp [sampledBudget]) (by simp only [sampledBudget]; omega)
  apply audit_subsets (task := id) (Q := Q) (ws := xs) (k := k) (ℓ := 3*t-e) (e := e) (a := a) (jobs t)
    (pairs_unique (List.nodup_finRange _) (List.nodup_finRange _))
    (by rw [job_count]; omega) (by rw [job_count]; omega) high
    (by rw [job_count]; omega) (by omega) ratio (wrong report) out
  intro js nd len _ E z
  have fixed (i : I) (live : ∃ w, E w ∧ pick z w = i) :
      Size id (Complexity.joint (selected js) (out z)) (12*t+s)
        (fun w => E w ∧ pick z w = i) := by
    obtain ⟨w,_,hi⟩ := live
    obtain ⟨D,cap,feed,read,eq⟩ := run z i ⟨w,hi⟩
    refine ⟨D,cap,feed,Sum.elim (fun j => read (.inl (j.1.val,j.2))) (fun j => read (.inr j)),?_⟩
    rintro w ⟨hw,hi⟩
    funext j
    cases j with
    | inr l => exact congrFun (eq w hi) (.inr l)
    | inl j =>
      have good := hw j.1.val j.1.property
      have matchRow : ∀ l, report w (j.1.val,l) = T w (j.1.val,l) := by simpa [wrong] using good
      exact (congrFun (eq w hi) (.inl (j.1.val,j.2))).trans (matchRow j.2)
  have bound := on_wirings (task := id) (α := 1) (E := E) (g := out z)
    ((few z).restrict (fun _ _ => trivial)) fixed
    (fun ⦃_ _⦄ run large => partial_transfer (s := s) pos u stronger js nd len run (by simpa using large)) hard
  rw [Nat.add_comm (h+a*e) d, Nat.pow_add, Nat.mul_assoc, Nat.max_self, Nat.mul_one] at bound
  exact Nat.le_of_mul_le_mul_left bound (Nat.pow_pos (by decide))

/-- Sample r*h XORs with replacement. A fixed circuit uses one wiring. -/
theorem sampled_security (pos : 0 < t) (u : Uniform xs) (high : 0 < h)
    (fits : C.computedGates.length ≤ 12*t+s)
    (enough : 3*t ≤ r*(e+1)) (le : k+e ≤ 3*t)
    (ratio : 3*t-e ≤ 2^a*(3*t-e-k))
    (room : s+3*(3*t-k)+28*(11*(h+a*e)-1) < 6*t)
    (feed : C.Gate → V t) (pin : Checked t → C.Gate)
    (out : List (Pair t) × Unit → Private t → C.Gate) :
    let report := fun x => trace C feed id x ∘ pin
    Task.Joint (pairs xs (pairs (draws (jobs t) (r*h)) [()])) Prod.fst
      (fun p => ∀ j ∈ p.2.1, wrong report p.1 j ≠ true)
      (fun p => trace C feed id p.1 ∘ out p.2) Q 2 (2^h) := by
  intro report
  refine sampled_choices (d := 0) (s := s) (a := a) (e := e) (k := k) pos u high
    enough le ratio room report (fun z w => trace C feed id w ∘ out z)
    (fun _ _ => ()) (fun _ => ⟨[()],by decide,fun _ _ => by simp⟩) ?_
  intro z _ _
  exact joint_size (C := C) (feed := feed) fits
    (fun j _ => ⟨pin j,trivial,fun _ _ => rfl⟩)
    (fun j _ => ⟨out z j,trivial,fun _ _ => rfl⟩)

/-- At fixed security, the sample count is independent of t.
    The ordinary XOR computation uses 12t of the 14t allowed gates. -/
theorem fixed_samples (u : Uniform xs) (high : 0 < h) (scale : 1024*h ≤ t)
    (fits : C.computedGates.length ≤ 14*t)
    (feed : C.Gate → V t) (pin : Checked t → C.Gate)
    (out : List (Pair t) × Unit → Private t → C.Gate) :
    let report := fun x => trace C feed id x ∘ pin
    Task.Joint (pairs xs (pairs (draws (jobs t) (1536*h)) [()])) Prod.fst
      (fun p => ∀ j ∈ p.2.1, wrong report p.1 j ≠ true)
      (fun p => trace C feed id p.1 ∘ out p.2) Q 2 (2^h) := by
  exact sampled_security (r := 1536) (a := 2) (s := 2*t)
    (e := t/512) (k := 3*(3*t-t/512)/4)
    (by omega) u high (by omega) (by omega) (by omega) (by simp only [show 2^2 = 4 by decide]; omega) (by omega) feed pin out

/-- Core starts with two literal bits. The XOR lower bound starts
    with only data. From any x compute ¬x, NAND(¬x,x) = 1, then 0. -/
private theorem literals (pos : 0 < t) :
    Size (id : Data t → Data t) (withConstants id) 3 := by
  let p : Fin 1 → V t := fun _ => (⟨0,pos⟩,false,0)
  let a := appendNand id p p
  let q : Fin 1 → Fin 1 ⊕ V t := Sum.inl
  let b := appendNand a q (Sum.inr ∘ p)
  let one : Fin 1 → Fin 1 ⊕ Fin 1 ⊕ V t := Sum.inl
  have work := Complexity.compose_direct BitOp.eval _
    (Complexity.compose_direct BitOp.eval _ (parallel id p p) (parallel a q (Sum.inr ∘ p)))
    (parallel b one one)
  let read : Bool ⊕ V t → Fin 1 ⊕ Fin 1 ⊕ Fin 1 ⊕ V t :=
    Sum.elim (fun v => if v then .inr (.inl 0) else .inl 0) (Sum.inr ∘ Sum.inr ∘ Sum.inr)
  have eq : (fun w => appendNand b one one w ∘ read) = withConstants (id : Data t → Data t) := by
    funext w i
    rcases i with v|i
    · cases v <;>
        simp [read,one,a,b,q,appendNand,nand,withConstants]
    · rfl
  rw [← eq]
  exact select work read

/-- The same sample count suffices for a Core program making d binary
    decisions, provided t ≥ 1024(h+d). Its report must be independent
    of the sample. Only the private output and the wiring may vary with it. -/
theorem sampled_dataflow {d : Nat} (u : Uniform xs) (high : 0 < h)
    (scale : 1024*(h+d) ≤ t)
    (report : Data t → Checked t → Bool)
    (out : List (Pair t) × Unit → Data t → Private t → Bool)
    (P : List (Pair t) × Unit → Description)
    (ports : List (Pair t) × Unit → List (V t))
    (run : List (Pair t) × Unit → Data t → Dataflow.Run)
    (pin : List (Pair t) × Unit → Dataflow.Read (Checked t))
    (read : List (Pair t) × Unit → Dataflow.Read (Private t))
    (ran : ∀ z w, (P z).execute ((ports z).map w) = some (run z w))
    (tests : ∀ z w, (run z w).circuit.tests.length ≤ d)
    (fits : ∀ z w, (run z w).circuit.computedGates.length + 3 ≤ 14*t)
    (checked : ∀ z w, Dataflow.observed (pin z) (run z w) (report w))
    (output : ∀ z w, Dataflow.observed (read z) (run z w) (out z w)) :
    Task.Joint (pairs xs (pairs (draws (jobs t) (1536*h)) [()])) Prod.fst
      (fun p => ∀ j ∈ p.2.1, wrong report p.1 j ≠ true)
      (fun p => out p.2 p.1) Q 2 (2^h) := by
  refine sampled_choices (r := 1536) (a := 2) (s := 2*t) (d := d)
    (e := t/512) (k := 3*(3*t-t/512)/4)
    (by omega) u high (by omega) (by omega) (by simp only [show 2^2 = 4 by decide]; omega)
    (by omega) report out (fun z w => (run z w).circuit) ?_ ?_
  · intro z
    exact (Accounting.wiring_bound (E := fun _ => True) (P z) (run z)
      (fun w _ => ⟨_,ran z w⟩) (fun w _ => tests z w))
  intro z i live
  let X := withConstants (id : Data t → Data t)
  let layout : List (Bool ⊕ V t) := .inl false :: .inl true :: (ports z).map Sum.inr
  have inputs (w : Data t) (_ : True) : (run z w).inputBits = layout.map (X w) := by
    rw [Description.inputs (ran z w)]
    simp [X,layout,withConstants,Function.comp_def]
  have circuit := Dataflow.joint_on_wiring (E := fun _ => True) (X := X) (C := run z)
    (T := report) (y := out z) (G := 14*t-3) (.inl false) layout (pin z) (read z) (fun w _ => Description.valid (ran z w)) inputs
    (fun w _ => checked z w) (fun w _ => output z w)
    (fun w _ => Nat.le_sub_of_add_le (fits z w)) i
    (by obtain ⟨w,ok⟩ := live; exact ⟨w,trivial,ok⟩)
  have joint := Complexity.compose_direct BitOp.eval (fun w => True ∧ (run z w).circuit = i)
    ((literals (t := t) (by omega)).restrict (fun _ _ => trivial)) circuit
  obtain ⟨D,c,f,p,eq⟩ := joint
  exact ⟨D,by omega,f,p,fun w hw => eq w ⟨trivial,hw⟩⟩

end Verity.Transfer.SameInputs
