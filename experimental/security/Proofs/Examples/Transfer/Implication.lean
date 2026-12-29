module

public import security.Proofs.Examples.Transfer.OneCold
public import security.Proofs.Examples.Transfer.Populated
public import security.Proofs.Transfer.Sources

/-! Tight gate accounting and a cheap distribution of checked answers
    can coexist with substantial success on a task requiring many inputs. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.OneCold
open Verity Program InputComplexity Classical FullHash
variable {m : Nat} {rs : List (R m)}

abbrev W (m : Nat) := Fin m × R m
abbrev Port (m : Nat) := (Fin m ⊕ Bool) ⊕ Fin m × Bool
def target (w : W m) := T w.2
def first (w : W m) (i : Fin m) := nand (w.2 (i,false)) (u w.1 i)
def report (w : W m) (i : Fin m) := nand (first w i) (w.2 (i,true))
def answer (w : W m) (p : Cell m 2) : Bool :=
  if p.2 = 0 then w.2 (p.1,false) else first w p.1

def agrees (w : W m) := report w = target w

/-- Two NANDs per implication. The same circuit returns the private answer
    by selecting its input bits and first-layer gates. -/
theorem actual : (@X m) ⟶[BitOp.eval,fun _ => True,2*m] Complexity.joint report answer := by
  let a (i : Fin m) : Port m := .inr (i,false)
  let b (i : Fin m) : Port m := .inr (i,true)
  let c (i : Fin m) : Port m := .inl (.inl i)
  let picked (p : Cell m 2) : Fin m ⊕ (Fin m ⊕ Port m) :=
    if p.2 = 0 then .inr (.inr (a p.1)) else .inr (.inl p.1)
  have both := Complexity.compose_direct BitOp.eval _ (parallel X a c)
    (parallel _ Sum.inl (Sum.inr ∘ b))
  have len : width (Fin m) = m := List.length_finRange
  rw [len] at both
  rw [Nat.two_mul]
  obtain ⟨C,size,f,r,ok⟩ := select both (Sum.elim Sum.inl picked)
  refine ⟨C,size,f,r,?_⟩
  intro w _
  rw [ok w trivial]
  funext p
  rcases p with i|p
  · rfl
  · by_cases h : p.2 = 0 <;> simp [picked,h,Complexity.joint,answer] <;> rfl

/-- The comparison can choose an independent seed. All the declared
    work depends only on that seed, so each circuit just selects inputs
    and literals. The prover must still compute T after it sees r. -/
theorem simple (pos : 0 < m) (coins : Uniform rs) :
    InformationalSimplicity (pairs (List.finRange m) rs) Prod.fst (List.finRange m)
      (FixedGates.data u) ⟨1,2,0,0⟩ (fun _ => True) (Complexity.joint X target) := by
  refine ⟨_,rs,fun r x => (x,r),?_,?_,?_⟩
  · rw [pairs_length,List.length_finRange]
    exact Nat.mul_pos (List.length_pos_of_mem (coins.full (fun _ => false))) pos
  · intro E
    rw [swap rs _ _]
    simp [Nat.mul_comm]
  intro r
  let D := FixedGates.data (@u m)
  let layout : Port m ⊕ Fin m → Fin m ⊕ Bool :=
    Sum.elim (Sum.elim id (fun v => .inr (r v))) (fun i => .inr (T r i))
  have h := make (n := 0) Fin.elim0 Fin.elim0 D Listed.items Listed.all
  have eq : (fun x => layer Fin.elim0 Fin.elim0 D x ∘ Sum.inr ∘ layout) =
      (Complexity.joint X target ∘ fun x => (x,r)) := by
    funext x p
    rcases p with (i|v)|j <;> rfl
  have g := select h (Sum.inr ∘ layout)
  rw [eq] at g
  exact ⟨fun _ => rfl,(Low.of_gates (by decide) (by decide) g).reproducible _⟩

theorem pass_iff (w : W m) :
    agrees w ↔ ¬(w.2 (w.1,false) = true ∧ w.2 (w.1,true) = true) := by
  constructor
  · intro ok
    have := congrFun (show report w = target w from ok) w.1
    cases h : w.2 (w.1,false) <;> cases j : w.2 (w.1,true) <;>
      simp [target,report,first,T,u,nand,h,j] at this ⊢
  · intro good
    funext i
    by_cases e : i = w.1
    · subst i
      cases h : w.2 (w.1,false) <;> cases j : w.2 (w.1,true) <;>
        simp [target,report,first,T,u,nand,h,j] at good ⊢
    · cases h : w.2 (i,false) <;> simp [target,report,first,T,u,nand,e,h]

theorem succeeds (w : W m) :
    Q w.1 (answer w) ↔ w.2 (w.1,false) = true := by
  constructor
  · intro yes
    simpa [answer] using (yes w.1).mpr rfl 0
  intro h i
  constructor
  · intro both
    have r : w.2 (i,false) = true := both 0
    have a : first w i = true := both 1
    by_cases e : i = w.1
    · exact e
    simp [first,u,nand,r,e] at a
  · rintro rfl j
    simp [answer,h,first,nand,u]

/-- The two selected bits give four equiprobable patterns, even after
    taking one fixed task input. -/
theorem four (coins : Uniform rs) (x : Fin m) (a b : Bool) :
    4 * hits rs (fun r => r (x,false) = a ∧ r (x,true) = b) = rs.length := by
  let change (c d : Bool) (r : R m) (p : Fin m × Bool) :=
    if p.1 = x then r p ^^ (if p.2 then d else c) else r p
  have eq (c d : Bool) :
      hits rs (fun r => r (x,false) = c ∧ r (x,true) = d) =
      hits rs (fun r => r (x,false) = a ∧ r (x,true) = b) := by
    have back : ∀ r, change (a ^^ c) (b ^^ d) (change (a ^^ c) (b ^^ d) r) = r := by
      intro r
      funext p
      by_cases e : p.1 = x <;> simp [change,e]
    have step := permute (coins.perm _ back)
      (fun r => r (x,false) = a ∧ r (x,true) = b)
    rw [← step]
    apply List.countP_congr
    intro r _
    simp only [change,ite_true,Bool.false_eq_true,ite_false,decide_eq_true_eq]
    have logic : ∀ p q a b c d : Bool, (p = c ∧ q = d) ↔
        (p ^^ (a ^^ c)) = a ∧ (q ^^ (b ^^ d)) = b := by decide
    exact logic _ _ _ _ _ _
  have split (l : List (R m)) :
      hits l (fun r => r (x,false) = true ∧ r (x,true) = true) +
      hits l (fun r => r (x,false) = true ∧ r (x,true) = false) +
      hits l (fun r => r (x,false) = false ∧ r (x,true) = true) +
      hits l (fun r => r (x,false) = false ∧ r (x,true) = false) = l.length := by
    induction l with
    | nil => rfl
    | cons r l ih =>
      cases h : r (x,false) <;> cases j : r (x,true) <;>
        simp [hits,h,j] at ih ⊢ <;> omega
  have full := split rs
  rw [eq true true,eq true false,eq false true,eq false false] at full
  omega

theorem joint (coins : Uniform rs) :
    4 * hits (pairs (List.finRange m) rs) (fun w => agrees w ∧ Q w.1 (answer w)) =
      (pairs (List.finRange m) rs).length := by
  have win (w : W m) : (agrees w ∧ Q w.1 (answer w)) ↔
      w.2 (w.1,false) = true ∧ w.2 (w.1,true) = false := by
    rw [pass_iff,succeeds]
    cases w.2 (w.1,false) <;> cases w.2 (w.1,true) <;> decide
  simp only [win]
  rw [count_rows,pairs_length]
  generalize List.finRange m = l
  induction l with
  | nil => simp
  | cons x l ih =>
    simp only [List.map_cons,List.sum_cons,List.length_cons,Nat.mul_add,Nat.succ_mul l.length]
    rw [four coins,ih,Nat.add_comm]

/-- This is an obstruction to transferring a low input bound even
    restricted to the draws on which the declared answer is exact. -/
theorem required (pos : 0 < m) (coins : Uniform rs) {b : Cost}
    (cheap : InformationalSimplicity (pairs (List.finRange m) rs) Prod.fst (List.finRange m)
      (FixedGates.data u) b agrees answer) :
    m ≤ 4 * (b.kTot + 3) := by
  have count := cheap.bound low
  have populated : 0 < (pairs (List.finRange m) rs).length := by
    rw [pairs_length,List.length_finRange]
    exact Nat.mul_pos pos (List.length_pos_of_mem (coins.full (fun _ => false)))
  apply Nat.le_of_mul_le_mul_right _ populated
  have left := Nat.mul_le_mul_left 4 count
  rw [Nat.mul_left_comm 4 m,joint coins,← Nat.mul_assoc] at left
  exact left

set_option exponentiation.threshold 400 in
set_option maxRecDepth 4096 in
/-- With the same numerical hypotheses used by FixedGates except for
    the task distribution, the advertised input bound would be 12,695.
    The prover's actual private answer needs at least 1,048,573. -/
theorem gap {rs : List (R (2^22))} (coins : Uniform rs) :
    (∀ x, ComputationalHardness rs (fun r => X (x,r)) T
      (2*(2^22)-4224) 1 256) ∧
    (256 * 3^(23+1) ≤ 4^(23+1)) ∧
    (∀ b : Cost, b.kTot ≤ 12695 →
      Task.Hard (List.finRange (2^22)) (Within (FixedGates.data u) · b) (@Q (2^22) 2) 1 256) ∧
    (∀ b : Cost, InformationalSimplicity (pairs (List.finRange (2^22)) rs) Prod.fst
      (List.finRange (2^22)) (FixedGates.data u) b agrees answer → 1048573 ≤ b.kTot) := by
  refine ⟨hard (d := 352) coins (by decide),by decide,?_,?_⟩
  · intro b le y cheap
    have h := low (k := 2) y cheap
    rw [List.length_finRange] at h ⊢
    omega
  · intro b cheap
    have := required (by decide) coins cheap
    omega

end Verity.Transfer.OneCold
