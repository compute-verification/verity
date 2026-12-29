module

public import security.Proofs.Examples.Transfer.SameInputs
public import security.Proofs.Transfer.Survivors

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

/-- Transfer from agreement on a given set of k XORs to simplicity
    of the actual trace on the whole matching family. -/
theorem partial_transfer (pos : 0 < t) (u : Uniform xs) (high : 0 < h)
    (fits : C.computedGates.length ≤ 12*t+s)
    (feed : C.Gate → V t) (pin : Checked t → C.Gate)
    (js : List (Pair t)) (nd : js.Nodup) (len : js.length = k)
    {E : Data t → Prop}
    (ok : ∀ w, E w → ∀ i ∈ js, wrong (fun x => trace C feed id x ∘ pin) w i ≠ true)
    (large : xs.length < 2^h * hits xs E) :
    InformationalSimplicity xs id xs id (sampledBudget t s k h) E (trace C feed id) := by
  have : Nonempty (V t) := ⟨⟨0,pos⟩,false,0⟩
  let A := {j // j ∈ js}
  let pick : A → Pair t := Subtype.val
  letI : Listed A := ⟨js.attach,List.mem_attach _⟩
  let F := XorBlocks.values (row ∘ pick) (col ∘ pick)
  have agree : Matches E (trace C feed id) F (fun _ => True) (fun _ => True) := by
    rintro ⟨i,j⟩ _
    refine ⟨pin (i.val,j),trivial,?_⟩
    intro w hw
    have good := ok w hw i.val i.property
    have eq : ∀ k, trace C feed id w (pin (i.val,k)) = T w (i.val,k) := by
      simpa [wrong] using good
    exact eq j
  have charged := selected_sources pick (fun _ _ h => Subtype.ext h) js.attach (Parents.attach_nd nd) u high
  have low := XorBlocks.simple (row ∘ pick) (col ∘ pick) js.attach (List.mem_attach js)
  rw [List.length_attach,len] at charged low
  have residual := charged.residual (C := C) (feed := feed) (B := 4*(3*t-k)+s+16*(11*h-1))
    agree (by simpa using large) (by omega)
  have simple := InformationalSimplicity.of_low
    (List.length_pos_of_mem (u.full (fun _ => false))) low
  exact simple.recover (b := sampledBudget t s k h) (fun _ _ => trivial) residual
    (by simp [sampledBudget]) (by simp [sampledBudget]) (by simp only [sampledBudget]; omega) (by simp only [sampledBudget]; omega)

/-- Sample r*h XORs with replacement. k is a proof parameter only. -/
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
  have stronger : 0 < h+a*e := by omega
  have hard := private_hard (b := sampledBudget t s k (h+a*e)) u stronger (by simp [sampledBudget])
    (by simp only [sampledBudget]; omega)
  apply audit_subsets (task := id) (k := k) (ℓ := 3*t-e) (e := e) (a := a) (jobs t)
    (pairs_unique (List.nodup_finRange _) (List.nodup_finRange _))
    (by rw [job_count]; omega) (by rw [job_count]; omega) high
    (by rw [job_count]; omega) (by omega) ratio (wrong report)
    (fun z w => trace C feed id w ∘ out z) hard
  intro js nd len _ E large z
  exact (partial_transfer pos u stronger fits feed pin js nd len
    (E := E) (fun _ m => m) large).select (out z)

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

end Verity.Transfer.SameInputs
