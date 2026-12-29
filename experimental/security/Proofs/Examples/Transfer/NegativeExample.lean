import security.Proofs.Examples.Transfer.EdgeExample
import security.Proofs.Examples.Transfer.SampledProducts
import security.Proofs.Protocols.Replacement

/-! An ideal report is fixed before uniform checks with replacement.
Only sampled entries need to be correct for the verifier to accept.
The report has actual pins. We assume neither a concrete commitment
scheme nor a mechanism to extract those pins from a digest. -/
set_option autoImplicit false
namespace Verity.Transfer.NegativeExample
open Verity Program FullHash InputComplexity EdgeProducts SPOT
open EdgeExample (Vertex left right apart distinct incident degree covers vertices edges)
open Outer (Addr)
open Positive (ids length_ids distinct_ids)

theorem tail (h : Nat) (pos : 0 < h) :
    2^h * (2^h * 31^(44*h-1+1)) ≤ 1 * 32^(44*h-1+1) := by
  have one : 2 * 31^22 ≤ 32^22 := by decide
  have many := Nat.pow_le_pow_left one (h+h)
  rw [Nat.mul_pow,← Nat.pow_mul,← Nat.pow_mul] at many
  rw [show 44*h-1+1 = 22*(h+h) by omega,← Nat.mul_assoc,← Nat.pow_add,Nat.one_mul]
  exact many

abbrev cap (t m : Nat) := 4*(t*(2*m))+t*(m*m)
abbrev slack (t m e h : Nat) := 4*(t*(2*m))+(4*(44*h-1)*(m+1)+88*e)
def budget (t m e h q : Nat) : Cost :=
  let g := 3*slack t m e h+q
  ⟨1,2,g,2*g⟩

def samples (t m k : Nat) := pairs (draws (ids t m) k) [()]

variable {t m e r w q h n : Nat} {C : CircuitDescription BitOp}

def accepts (port : Vertex t m → Fin n ⊕ Bool)
    (report : Draw (Vertex t m) n → Addr t m → Bool)
    (a : Draw (Vertex t m) n) (z : List (Addr t m) × Unit) :=
  ∀ j ∈ z.1, report a j = !(T port left right a j)

/-- A fixed report. A subsequent verifier sample may affect which
    counters or wires form the private answer. No proof error here. -/
theorem marginals (pos : 0 < t*(m*m)) (enough : t*(m*m) ≤ r*(e+1))
    (security : 0 < h) (many : h ≤ q)
    (fits : C.computedGates.length ≤ cap t m)
    (port : Vertex t m → Fin (w*q) ⊕ Bool)
    (wide : (budget t m e h q).kTot + q < (q-h+1)*w)
    {xs : List (Bits (w*q))} {rs : List (Vertex t m → Bool)}
    (data : Uniform xs) (coins : Uniform rs)
    (feed : List (Addr t m) × Unit → C.Gate → Ports (Vertex t m) (w*q))
    (pin : List (Addr t m) × Unit → Addr t m → C.Gate)
    (output : List (Addr t m) × Unit → Fin q → C.Gate)
    (report : Draw (Vertex t m) (w*q) → Addr t m → Bool)
    (before : ∀ z a, trace C (feed z) X a ∘ pin z = report a) :
    let runs := pairs (pairs xs rs) (samples t m (r*h))
    2^h * hits runs (fun p => accepts port report p.1 p.2) ≤ 2 * runs.length ∨
    2^h * hits runs (fun p => trace C (feed p.2) X p.1 ∘ output p.2 = parity w q p.1.1)
      ≤ runs.length := by
  have positive := List.length_pos_of_mem (data.full (fun _ => false))
  have hard := parity_partial (b := budget t m e h q) (w := w) (r := q) data many wide
  have coverage := coverage_repeated (fun _ => 1) (ids t m) (by rwa [length_ids]) e r h
    (by rwa [length_ids]) security
  let bad (a : Draw (Vertex t m) (w*q)) (_ : List (Addr t m)) (j : Addr t m) (_ : Fin 1) :=
    report a j ≠ !(T port left right a j)
  have main := sampled_negative (C := C) (s := slack t m e h) (scale := 1) (err := 0)
    port left right apart distinct incident degree covers (ids t m) distinct_ids coins positive
    (show 44*h-1+1 ≤ 44*h by omega) (tail h security) (by rw [length_ids]; unfold cap at fits; unfold slack; omega)
    (Nat.le_refl _ : 1 ≤ (budget t m e h q).cLoc)
    (Nat.le_refl _ : 2 ≤ (budget t m e h q).kLoc)
    (Nat.le_refl _) (Nat.le_refl _) hard feed pin output report before coverage bad
    (fun _ _ _ _ _ wrong => ⟨0,of_decide_eq_true wrong⟩)
    (accepts port report) (fun _ _ => False)
    (fun a z ok _ => selected_all.mpr (fun j hj _ no => no (ok j hj)))
    (by simp [hits])
  intro runs
  rcases main with pass|task
  · left
    change (2^h*(2^h*1))*_ ≤ (1*(2^h*1)+(1*1+0*2^h)*2^h)*_ at pass
    simp only [Nat.mul_one,Nat.one_mul,Nat.zero_mul,Nat.add_zero] at pass
    rw [Nat.mul_assoc,← Nat.two_mul,Nat.mul_comm 2,Nat.mul_assoc] at pass
    exact Nat.le_of_mul_le_mul_left pass (Nat.pow_pos (by decide))
  · right
    rwa [Nat.one_mul] at task


abbrev tiles := 16384
abbrev side := 4096
abbrev tolerance := 2^25-1
abbrev batch := 2^13
abbrev widthQ := 2^29
abbrev count := 128
abbrev size := widthQ * count
abbrev J := Addr tiles side
abbrev V := Vertex tiles side
abbrev Sample := List J × Unit

theorem honest_accepts (port : Vertex t m → Fin n ⊕ Bool) :
    ∃ C : CircuitDescription BitOp, C.computedGates.length ≤ cap t m ∧
    ∃ (feed : C.Gate → Ports (Vertex t m) n) (pin : Addr t m → C.Gate),
      ∀ a z, accepts port (fun w => trace C feed X w ∘ pin) a z := by
  obtain ⟨C,sz,f,p,ok⟩ := negative port left right
  rw [vertices,edges] at sz
  exact ⟨C,sz,f,p,fun w _ j _ => congrFun (ok w trivial) j⟩

theorem task_fits : raw ⟶[BitOp.eval,fun _ => True,cap tiles side] parity widthQ count := by
  obtain ⟨C,cost,f,r,eq⟩ := parity_alone widthQ count
  exact ⟨C,Nat.le_trans cost (by decide),f,r,eq⟩

theorem populated :
    ∃ (xs : List (Bits size)) (rs : List (V → Bool)),
      Uniform xs ∧ Uniform rs ∧ 0 < (pairs (pairs xs rs) (samples tiles side (batch*64))).length := by
  obtain ⟨xs,data⟩ := exists_uniform (Bits size)
  obtain ⟨rs,coins⟩ := exists_uniform (V → Bool)
  refine ⟨xs,rs,data,coins,?_⟩
  simp only [pairs_length,samples,draws_length,length_ids]
  apply Nat.mul_pos (Nat.mul_pos (List.length_pos_of_mem (data.full (fun _ => false)))
    (List.length_pos_of_mem (coins.full (fun _ => false))))
  exact Nat.mul_pos (Nat.pow_pos (by decide)) (by decide)

/-- Sample N/524288 positions with replacement. Both the sampled check and
    parity can be solved perfectly in isolation. Joint success has
    probability at most 2^(-63) over task input, masks and sample. -/
theorem end_to_end (fits : C.computedGates.length ≤ cap tiles side)
    (port : V → Fin size ⊕ Bool)
    {xs : List (Bits size)} {rs : List (V → Bool)}
    (data : Uniform xs) (coins : Uniform rs)
    (feed : Sample → C.Gate → Ports V size) (pin : Sample → J → C.Gate)
    (output : Sample → Fin count → C.Gate)
    (report : Draw V size → J → Bool)
    (before : ∀ z a, trace C (feed z) X a ∘ pin z = report a) :
    Task.Joint (pairs (pairs xs rs) (samples tiles side (batch*64))) (fun p => p.1.1)
      (fun p => accepts port report p.1 p.2) (fun p => trace C (feed p.2) X p.1 ∘ output p.2)
      (fun x y => y = parity widthQ count x) 2 (2^64) := by
  have h := marginals (t := tiles) (m := side) (r := batch) (e := tolerance)
    (q := count) (h := 64) (w := widthQ) (by decide) (by decide) (by decide) (by decide)
    fits port (by decide) data coins feed pin output report before
  apply joint_of_either (a := 2) (b := 1)
  rw [Nat.one_mul]
  exact h

end Verity.Transfer.NegativeExample
