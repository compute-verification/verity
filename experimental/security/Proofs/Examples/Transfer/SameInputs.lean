import security.Proofs.Examples.Transfer.PairTask
import security.Proofs.Examples.Transfer.XorBlocks
import security.Proofs.Examples.Transfer.EdgeExample

/-! Two computations on exactly the same bits. For each group of six
    bits check the four NANDs of each of three matched XORs. The private
    task asks for all nine cross products in negated form. It includes
    three bits already supplied by the checked computation.

    No salt. All six input bits per group are independently uniform.
    Only the digest check uses fresh verifier randomness. -/
set_option autoImplicit false
namespace Verity.Transfer.SameInputs
open Verity Program FullHash InputComplexity EdgeExample Classical
open Positive (ids distinct_ids length_ids)

abbrev V (t : Nat) := Vertex t 3
abbrev Data (t : Nat) := V t → Bool
abbrev Pair (t : Nat) := Fin t × Fin 3
abbrev Checked (t : Nat) := Pair t × Fin 4
abbrev Private (t : Nat) := Outer.Addr t 3

variable {t s : Nat} {xs : List (Data t)}

def row (i : Pair t) : V t := (i.1,false,i.2)
def col (i : Pair t) : V t := (i.1,true,i.2)

def T (w : Data t) : Checked t → Bool := XorBlocks.values row col w
def Q (w : Data t) (y : Private t → Bool) := y = PairTask.values left right w

def jobs (t : Nat) := pairs (List.finRange t) (List.finRange 3)
theorem job_count : (jobs t).length = t * 3 := by simp [jobs]

abbrev loss := 16*(11*64-1)
abbrev spill := 6*(45*64-1)*3
def budget (t s : Nat) : Cost := ⟨4,2,12*t+(s+loss),6*t+2*(s+loss)⟩

private theorem power {a b m : Nat} (base : 2*a^m ≤ 1*b^m) :
    2^64*a^(m*64) ≤ 1*b^(m*64) := by
  rw [Nat.pow_mul,Nat.pow_mul,← Nat.mul_pow,Nat.one_mul]
  rw [Nat.one_mul] at base
  exact Nat.pow_le_pow_left base _

set_option exponentiation.threshold 3000 in
theorem checked_sources (u : Uniform xs) : SourceBound xs id T (12*t-loss) 1 (2^64) := by
  have tail := power (a := 15) (b := 16) (m := 11) (by decide)
  have h := XorBlocks.sources (d := 11*64-1) row col
    (fun _ => by simp [row,col]) (by
      rintro ⟨a,b⟩ ⟨c,d⟩ ne
      simp [row,col] at *
      grind) (jobs t) (pairs_unique (List.nodup_finRange _) (List.nodup_finRange _)) u tail
  rw [job_count,show t*3*4 = 12*t by omega] at h
  exact h

theorem checked_simple (pos : 0 < t) :
    Low 4 2 (id : Data t → Data t) (Complexity.joint id T) (12*t) (6*t) := by
  have : Nonempty (V t) := ⟨⟨0,pos⟩,false,0⟩
  have h := XorBlocks.simple row col (jobs t) (by rintro ⟨a,b⟩; simp [jobs])
  rw [job_count,show t*3*4 = 12*t by omega,show t*3*2 = 6*t by omega] at h
  exact h

theorem populated (t : Nat) :
    ∃ (ws : List (Data t)) (hs : List ((Checked t → Bool) → Bits 128)),
      Uniform ws ∧ Uniform hs ∧ 0 < (pairs ws hs).length := by
  obtain ⟨ws,u⟩ := exists_uniform (Data t)
  obtain ⟨hs,a⟩ := exists_uniform ((Checked t → Bool) → Bits 128)
  refine ⟨ws,hs,u,a,?_⟩
  rw [pairs_length]
  exact Nat.mul_pos (List.length_pos_of_mem (u.full (fun _ => false)))
    (List.length_pos_of_mem (a.full (fun _ _ => false)))

theorem checked_fits (pos : 0 < t) :
    (id : Data t → Data t) ⟶[BitOp.eval,fun _ => True,12*t] T :=
  ((checked_simple pos).select Sum.inr).fits

/-- The private task alone fits with fewer gates than the check. -/
theorem private_fits (t : Nat) :
    (id : Data t → Data t) ⟶[BitOp.eval,fun _ => True,9*t] PairTask.values left right := by
  obtain ⟨C,g,f,p,ok⟩ := select (parallel (id : Data t → Data t) left right) Sum.inl
  rw [edges] at g
  exact ⟨C,by omega,f,p,ok⟩

set_option exponentiation.threshold 3000 in
/-- The lower bound holds at every computational budget. -/
theorem private_hard {b : Cost} (u : Uniform xs) (small : b.kLoc ≤ 2)
    (room : b.kTot + spill < 9*t) : Task.Hard xs (Within id · b) Q 1 (2^64) := by
  have tail := power (a := 63) (b := 64) (m := 45) (by decide)
  apply PairTask.hard (d := 45*64-1) left right distinct incident degree covers
    (ids t 3) distinct_ids u tail small
  rw [length_ids]
  exact Nat.lt_of_lt_of_eq room (by omega)

variable {C : CircuitDescription BitOp}

/-- The transfer itself. Reproduce the actual trace across all draws
    with agreement, even if it uses a different algorithm. -/
theorem transfer {E : Data t → Prop} {feed : C.Gate → V t}
    (pos : 0 < t) (u : Uniform xs) (fits : C.computedGates.length ≤ 12*t+s)
    (agree : Matches E (trace C feed id) T (fun _ => True) (fun _ => True))
    (large : 1 * xs.length < 2^64 * hits xs E) :
    InformationalSimplicity xs id xs id (budget t s) E (trace C feed id) := by
  have : Nonempty (V t) := ⟨⟨0,pos⟩,false,0⟩
  have low := InformationalSimplicity.of_low
    (List.length_pos_of_mem (u.full (fun _ => false))) (checked_simple pos)
  have residual := (checked_sources u).residual (C := C) (feed := feed) (B := s+loss)
    agree large (by omega)
  exact low.recover (b := budget t s) (fun _ _ => trivial) residual
    (by simp [budget]) (by simp [budget]) (Nat.le_refl _) (Nat.le_refl _)

/-- One ideal query on all checked values. The compiled circuit may
    select its private readout using the answer to that query. -/
theorem security {hs : List ((Checked t → Bool) → Bits 128)}
    (pos : 0 < t) (u : Uniform xs) (tables : Uniform hs)
    (fits : C.computedGates.length ≤ 12*t+s)
    (room : (budget t s).kTot + spill < 9*t)
    (feed : Bits 128 → C.Gate → V t) (pin : Bits 128 → Checked t → C.Gate)
    (out : Bits 128 → Private t → C.Gate) (query : Data t → Checked t → Bool)
    (before : ∀ z w, trace C (feed z) id w ∘ pin z = query w)
    (reply : Data t → Bits 128 → Bits 128) :
    Task.Joint (pairs xs hs) Prod.fst
      (fun p => reply p.1 (p.2 (query p.1)) = p.2 (T p.1))
      (fun p => let z := p.2 (query p.1)
                trace C (feed z) id p.1 ∘ out z)
      Q (2^128+2^64) (2^64*2^128) := by
  have corr := vector_correspondence (C := C) xs id T tables query reply feed pin before
  have h := corr.joint (α := 1) (task := id) out (private_hard u (by simp [budget]) room)
    (fun z agree large => (transfer (C := C) (feed := feed z) pos u fits agree large).select (out z))
  rw [Nat.max_self,Nat.one_mul] at h
  exact h

theorem example_budget : (budget 65536 60000).kTot + spill < 9*65536 := by decide

end Verity.Transfer.SameInputs
