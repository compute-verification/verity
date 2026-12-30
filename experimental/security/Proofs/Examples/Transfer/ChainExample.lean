module

public import security.Proofs.Examples.Transfer.UniformChain
public import security.Proofs.Examples.Transfer.Support
public import security.Proofs.Examples.Transfer.ParityCircuit
public import security.Proofs.Examples.Transfer.Populated

/-! On the same wiring, compare independent fair inputs with tests
    designed to make one fresh bit pivotal. The private task and
    budgets agree. Only the final bit of each chain is reported. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.NandChain.Example
open Verity Program Classical InputComplexity
open FullHash (raw parity wires)
abbrev d := 1023
abbrev rows := 65536
abbrev probes := 4
abbrev width := 32768
abbrev outputs := 128
abbrev task := width*outputs
abbrev cap := d*rows
abbrev leaves := rows*(d+1)
abbrev lost := 2*(d+1)*probes*64
abbrev support := lost+outputs
abbrev budget : Cost := ⟨cap,support,cap,support⟩
abbrev R := Sensitivity.Draw (Fin rows) (Fin (d+1)) (Fin probes)
abbrev X := Bits task
abbrev V := Leaf rows d

theorem populated : ∃ (xs : List X) (rs : List R) (us : List (V → Bool)),
    Uniform xs ∧ Uniform rs ∧ Uniform us ∧
      0 < xs.length ∧ 0 < rs.length ∧ 0 < us.length := by
  obtain ⟨xs,a⟩ := FullHash.exists_uniform X
  obtain ⟨rs,b⟩ := FullHash.exists_uniform R
  obtain ⟨us,c⟩ := FullHash.exists_uniform (V → Bool)
  exact ⟨_,_,_,a,b,c,List.length_pos_of_mem (a.full (fun _ => false)),
    List.length_pos_of_mem (b.full (fun _ => ((0,true),0))),
    List.length_pos_of_mem (c.full (fun _ => true))⟩

def data {Z : Type} (v : Z → V → Bool) (w : X × Z) := Sum.elim (raw w.1) (v w.2)

theorem alone {Z : Type} (v : Z → V → Bool) :
    data v ⟶[BitOp.eval,fun _ => True,width*(4*outputs)]
      (fun w => parity width outputs w.1) := by
  have start : data v ⟶[BitOp.eval,fun _ => True,0] (fun w => raw w.1) :=
    wires _ Sum.inl
  obtain ⟨C,le,f,r,ok⟩ := FullHash.parity_alone width outputs
  have solve : (fun w : X × Z => raw w.1) ⟶[BitOp.eval,fun _ => True,width*(4*outputs)]
      (fun w => parity width outputs w.1) := ⟨C,le,f,r,fun w h => ok w.1 h⟩
  have all := Complexity.compose_direct BitOp.eval _ start solve
  rwa [Nat.zero_add] at all

def answer (r : V → Bool) (i : Fin rows) := state (fun j => r (i,j)) d

theorem honest {Z : Type} (v : Z → V → Bool) :
    data v ⟶[BitOp.eval,fun _ => True,cap] (fun w => answer (v w.2)) :=
  exact_cost _

abbrev suffixLength := 80
abbrev start : Fin (d+1) := ⟨d-suffixLength,by decide⟩
def predict (r : V → Bool) (i : Fin rows) :=
  suffix start (fun j => r (i,j)) suffixLength
abbrev cheap := suffixLength*rows+width*(4*outputs)

theorem numbers : cap = 67043328 ∧ support = 524416 ∧
    cheap*3 < cap ∧ (leaves-lost-rows)*100 > 99*cap := by decide

/-- With uniform inputs the circuit also solves the private task
    perfectly and misses any of the answers with probability ≤2^-64. -/
theorem uniform {us : List (V → Bool)} (u : Uniform us) :
    (data id ⟶[BitOp.eval,fun _ => True,cheap] Complexity.joint
      (fun w => predict w.2) (fun w => parity width outputs w.1)) ∧
    2^64 * hits us (fun r => answer r ≠ predict r) ≤ us.length := by
  constructor
  · exact Complexity.together BitOp.eval _
      (evaluate (data id) start suffixLength (by decide)) (alone id)
  have a := uniform_error (k := suffixLength) u start (by decide)
  have b : hits us (fun r => answer r ≠ predict r) ≤
      hits us (fun r => ∃ i, answer r i ≠ predict r i) :=
    hits.mono us (fun _ h => byContradiction fun no =>
      h (funext fun i => not_not.mp (fun bad => no ⟨i,bad⟩)))
  apply Nat.le_of_mul_le_mul_left _ (show 0 < rows by decide)
  rw [← Nat.mul_assoc,show rows * 2^64 = 2^suffixLength by decide]
  exact Nat.le_trans (Nat.mul_le_mul_left _ b) a

/-- Under the pivotal tests, check each final output independently
    with probability 1/4. No intermediate values are requested. -/
theorem joint {xs : List X} {rs : List R} {C : CircuitDescription BitOp}
    (x : Uniform xs) (r : Uniform rs) (room : C.computedGates.length ≤ cap)
    (feed : C.Gate → Input task rows d) (pin : Fin rows → C.Gate)
    (out : R → Fin outputs → C.Gate) :
    let val := trace C feed (data (Sensitivity.input test))
    Task.Joint (pairs xs rs) Prod.fst
      (fun p => ∀ i, (p.2 i).2 = 0 →
        val p (pin i) = answer (Sensitivity.input test p.2) i)
      (fun p => val p ∘ out p.2) (fun x y => y = parity width outputs x) 1 (2^64) := by
  let alpha := pairs (pairs (List.finRange (d+1)) FullHash.bits) (List.finRange probes)
  have len : alpha.length = (d+1)*2*probes := by
    simp [alpha,show FullHash.bits.length = 2 by decide]
  have all (s) : s ∈ alpha := pairs_mem.mpr
    ⟨pairs_mem.mpr ⟨List.mem_finRange _,FullHash.Listed.all _⟩,List.mem_finRange _⟩
  have need := parity_partial (w := width) (r := outputs) (h := 64) (b := budget)
    x (by decide) (by decide)
  refine Sensitivity.joint (C := C) (a := 64) (D := leaves-lost) test
    (fun _ u => state u d) stable (fun _ => sensitive) (List.finRange rows) (List.finRange (d+1))
    List.mem_finRange (List.nodup_finRange _) (List.nodup_finRange _) 0 all
    (by rw [len]; decide) r (by rw [len,List.length_finRange,List.length_finRange]; decide)
    Sum.inr (fun _ _ => rfl) need room room ?_ ?_ feed pin out
  all_goals
    rw [List.length_finRange]
    exact Nat.le_trans (Nat.add_le_add_right
      (Nat.add_le_add_right room rows) outputs) (by decide)

end Verity.Transfer.NandChain.Example
