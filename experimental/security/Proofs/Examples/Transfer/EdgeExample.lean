import security.Proofs.Examples.Transfer.EdgeProducts
import security.Proofs.Examples.Transfer.Positive
import security.Proofs.Examples.Transfer.Support
import security.Proofs.Examples.Transfer.ParityCircuit
import security.Proofs.Examples.Transfer.Populated

/-! A family of binary outer products. Check one bit per entry.
    The only hash assumption is a single query to an ideal random table.
    Arithmetic counts NANDs and incoming bits, not hardware operations. -/
set_option autoImplicit false
namespace Verity.Transfer.EdgeExample
open Verity Program InputComplexity FullHash Classical EdgeProducts
open Outer (Addr Cell)
open Positive (ids distinct_ids length_ids)
variable {t m : Nat}

abbrev Vertex (t m : Nat) := Fin t × Cell m

def left (j : Addr t m) : Vertex t m := (j.1,false,j.2.1)
def right (j : Addr t m) : Vertex t m := (j.1,true,j.2.2)

theorem apart (j : Addr t m) : left j ≠ right j := by simp [left,right]

theorem distinct (i j : Addr t m) (a : left j = left i ∨ left j = right i)
    (b : right j = left i ∨ right j = right i) : j = i := by
  obtain ⟨a,b,c⟩ := i
  obtain ⟨d,e,f⟩ := j
  simp [left,right] at *
  grind

def incident (v : Vertex t m) : List (Addr t m) :=
  (List.finRange m).map fun i => if v.2.1 then (v.1,i,v.2.2) else (v.1,v.2.2,i)

theorem degree (v : Vertex t m) : (incident v).length ≤ m := by simp [incident]

theorem covers (j : Addr t m) (v : Vertex t m) (h : left j = v ∨ right j = v) :
    j ∈ incident v := by
  obtain ⟨a,b,c⟩ := j
  rcases h with rfl|rfl <;> simp [incident,left,right]

theorem vertices : width (Vertex t m) = t*(2*m) := by
  change (pairs (List.finRange t) (pairs FullHash.bits (List.finRange m))).length = _
  simp [FullHash.bits]

theorem edges : width (Addr t m) = t*(m*m) := length_ids

set_option exponentiation.threshold 1500 in
set_option maxRecDepth 8192 in
theorem tail : 2^64 * 31^(1397+1) ≤ 1 * 32^(1397+1) := by decide

abbrev tiles := 1024
abbrev side := 65536
abbrev V := Vertex tiles side
abbrev J := Addr tiles side
abbrev Tape := V → Bool
abbrev Hash := (J → Bool) → Bits 128
abbrev widthQ := 2^34
abbrev n := widthQ * 64
abbrev cap (t m : Nat) := 4*(t*(2*m))+2*(t*(m*m))
abbrev slack (t m : Nat) := 4*(t*(2*m))+2*(5*1397*m)
abbrev cost (t m : Nat) := t*(2*m)+(4*slack t m+64)
abbrev budget (t m : Nat) : Cost := ⟨1,2,cost t m,2*cost t m⟩

theorem populated :
    ∃ (xs : List (Bits n)) (rs : List Tape) (hs : List Hash),
      Uniform xs ∧ Uniform rs ∧ Uniform hs ∧ 0 < (pairs (pairs xs rs) hs).length := by
  obtain ⟨xs,ux⟩ := exists_uniform (Bits n)
  obtain ⟨rs,ur⟩ := exists_uniform Tape
  obtain ⟨hs,uh⟩ := exists_uniform Hash
  exact ⟨xs,rs,hs,ux,ur,uh,List.length_pos_of_mem (pairs_mem.mpr
    ⟨pairs_mem.mpr ⟨ux.full (fun _ => false),ur.full (fun _ => false)⟩,uh.full (fun _ _ => false)⟩)⟩

theorem honest_accepts (port : Vertex t m → Fin n ⊕ Bool) :
    ∃ C : CircuitDescription BitOp, C.computedGates.length ≤ cap t m ∧
    ∃ (feed : C.Gate → Ports (Vertex t m) n) (pin : Addr t m → C.Gate),
      ∀ (w : Draw (Vertex t m) n) (H : (Addr t m → Bool) → Bits 128),
      H (trace C feed X w ∘ pin) = H (T port left right w) := by
  obtain ⟨C,h,f,p,ok⟩ := honest port left right
  rw [vertices,edges] at h
  exact ⟨C,h,f,p,fun w H => congrArg H (ok w trivial)⟩

theorem task_fits : raw ⟶[BitOp.eval,fun _ => True,cap tiles side] parity widthQ 64 := by
  obtain ⟨C,cost,f,r,eq⟩ := parity_alone widthQ 64
  exact ⟨C,Nat.le_trans cost (by decide),f,r,eq⟩

theorem joint {C : CircuitDescription BitOp} (fits : C.computedGates.length ≤ cap t m)
    (port : Vertex t m → Fin n ⊕ Bool) (wide : (budget t m).kTot + 64 < widthQ)
    {xs : List (Bits n)} {rs : List (Vertex t m → Bool)} {hs : List ((Addr t m → Bool) → Bits 128)}
    (data : Uniform xs) (coins : Uniform rs) (tables : Uniform hs)
    (feed : Bits 128 → C.Gate → Ports (Vertex t m) n) (pin : Bits 128 → Addr t m → C.Gate)
    (output : Bits 128 → Fin 64 → C.Gate) (query : Draw (Vertex t m) n → Addr t m → Bool)
    (before : ∀ z w, trace C (feed z) X w ∘ pin z = query w)
    (reply : Draw (Vertex t m) n → Bits 128 → Bits 128) :
    Task.Joint (pairs (pairs xs rs) hs) (fun p => p.1.1)
      (fun p => reply p.1 (p.2 (query p.1)) = p.2 (T port left right p.1))
      (fun p => let z := p.2 (query p.1)
                trace C (feed z) X p.1 ∘ output z)
      (fun x y => y = parity widthQ 64 x) (2^128+2^64) (2^64*2^128) := by
  have pos := List.length_pos_of_mem (data.full (fun _ => false))
  have hard := parity_raw (b := budget t m) (w := widthQ) (r := 64) data wide
  have h := security port left right apart distinct incident degree covers
    (ids t m) distinct_ids (s := slack t m) (C := C) coins pos tail
    (by rw [length_ids]; unfold cap at fits; unfold slack; omega)
    (Nat.le_refl _ : 1 ≤ (budget t m).cLoc) (Nat.le_refl _ : 2 ≤ (budget t m).kLoc)
    (by rw [vertices]; exact Nat.le_refl _) (by rw [vertices,← Nat.mul_add]; exact Nat.le_refl _)
    hard tables feed pin output query before reply
  simpa only [Nat.one_mul] using h

theorem end_to_end {C : CircuitDescription BitOp} (fits : C.computedGates.length ≤ cap tiles side)
    (port : V → Fin n ⊕ Bool)
    {xs : List (Bits n)} {rs : List Tape} {hs : List Hash}
    (data : Uniform xs) (coins : Uniform rs) (tables : Uniform hs)
    (feed : Bits 128 → C.Gate → Ports V n) (pin : Bits 128 → J → C.Gate)
    (output : Bits 128 → Fin 64 → C.Gate) (query : Draw V n → J → Bool)
    (before : ∀ z w, trace C (feed z) X w ∘ pin z = query w)
    (reply : Draw V n → Bits 128 → Bits 128) :
    Task.Joint (pairs (pairs xs rs) hs) (fun p => p.1.1)
      (fun p => reply p.1 (p.2 (query p.1)) = p.2 (T port left right p.1))
      (fun p => let z := p.2 (query p.1)
                trace C (feed z) X p.1 ∘ output z)
      (fun x y => y = parity widthQ 64 x) (2^128+2^64) (2^64*2^128) := by
  exact joint (t := tiles) (m := side) fits port (by decide) data coins tables
    feed pin output query before reply

end Verity.Transfer.EdgeExample
