module

public import security.Proofs.Transfer.Bound
public import security.Proofs.Transfer.Sources
public import security.Proofs.Examples.Transfer.Correspondence
public import security.Proofs.Examples.Transfer.Honest
public import security.Proofs.Examples.Transfer.Masks

/-! Full hashing of the six NANDs per dot product. The initial XORs
that generate the effective operands lie outside the checked vector. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.Salted
open Verity Program InputComplexity FullHash Classical
variable {t m n d num den h : Nat} {Y : Type} {C : CircuitDescription BitOp}

abbrev Draw (t m n : Nat) := Bits n × Tape t m
def X (w : Draw t m n) := inputs w.1 w.2
def T (row : Row t n) (w : Draw t m n) := required (shift row w.1 w.2)

variable (row : Row t n) {xs : List (Bits n)} {rs : List (Tape t m)}

/-- Apply the bound on distinct computed query wires at each input,
then average over inputs. -/
theorem sources (coins : Uniform rs) (tail : den * 15^(d+1) ≤ num * 16^(d+1)) :
    SourceBound (pairs xs rs) X (T row)
      (t*(m*6)-d*(m*6+(2+m*2))) num den := by
  intro E C feed pin ok lt
  let P : Prover C t m n := ⟨feed,pin⟩
  have each (x : Bits n) : den * hits rs (fun r => E (x,r)) ≤ num * rs.length := by
    rw [← permute (coins.perm (shift row x) (cancel row x)) (fun r => E (x,r))]
    have sub := hits.mono rs (a := fun s => E (x, shift row x s)) (b := P.correct row x) (by
      intro s hs
      have eq := ok _ hs
      change P.answer x (shift row x s) = required (shift row x (shift row x s)) at eq
      rw [cancel] at eq
      exact eq)
    have lo : 16^(d+1) * hits rs (P.correct row x) ≤ 15^(d+1) * rs.length := by
      apply Nat.le_of_not_lt
      intro high
      have cost := forced P row x coins d high
      change (used C P.pin).length < _ at lt
      omega
    refine Nat.le_trans (Nat.mul_le_mul_left _ sub) ?_
    apply Nat.le_of_mul_le_mul_left _ (Nat.pow_pos (by decide : 0 < 16) (n := d+1))
    rw [Nat.mul_left_comm]
    refine Nat.le_trans (Nat.mul_le_mul_left den lo) ?_
    rw [← Nat.mul_assoc,← Nat.mul_assoc,Nat.mul_comm _ num]
    exact Nat.mul_le_mul_right _ tail
  have avg := bound_rows xs rs E (fun _ => True) den (num * rs.length)
    (fun x _ => by simpa using each x)
  simpa [hits,Nat.mul_left_comm] using avg

/-- Apply the count at perfect success to the *honest* circuit.
At most eight NANDs per tile are left uncovered by the hashed vector.
The full-trace lemma then applies to every alternative implementation. -/
theorem reuse (coins : Uniform rs) : LimitedReuse (@X t m n) (T row) (8*t) := by
  obtain ⟨R,P,size,ok⟩ := honest t m n row
  let x : Bits n := fun _ => false
  have all (s) : P.correct row x s := by
    unfold Prover.correct
    rw [ok,cancel]
  have high : 15^(0+1) * rs.length < 16^(0+1) * hits rs (P.correct row x) := by
    have pos := List.length_pos_of_mem (coins.full (fun _ _ => false))
    have eq : P.correct row x = fun _ => True := funext fun s => propext ⟨fun _ => trivial,fun _ => all s⟩
    rw [eq]
    simp only [hits,decide_true,List.countP_true]
    omega
  have lower := forced P row x coins 0 high
  have ref : ∀ w, trace R P.feed X w ∘ P.pin = T row w := fun w => ok w.1 w.2
  apply limited_of_trace R P.feed P.pin ref
  obtain ⟨D,c,f,r,same⟩ := splice R P.feed P.pin X (T row) (fun _ => True)
    (fun w _ => ref w) id
  rw [Nat.mul_add,Nat.mul_comm t 8] at size
  exact ⟨D,by omega,f,r,same⟩

/-- Fix an effective tape, then calculate the original challenge with
at most two negations per tile. The required values become constants. -/
theorem simple {c k : Nat} (coins : Uniform rs) (data : 0 < xs.length)
    (hc : 1 ≤ c) (hk : 2 ≤ k) :
    InformationalSimplicity (pairs xs rs) Prod.fst xs raw ⟨c,k,2*t,2*(2*t)⟩
      (fun _ => True) (Complexity.joint X (T row)) := by
  let s (r : Tape t m) (x : Bits n) := (x,shift row x r)
  have pos := List.length_pos_of_mem (coins.full (fun _ _ => false))
  refine ⟨Tape t m,rs,s,by rw [pairs_length]; exact Nat.mul_pos pos data,?_,?_⟩
  · intro E
    rw [swap rs xs,count_rows,count_rows,pairs_length,pairs_length,Nat.mul_comm rs.length]
    have eq : (fun x => hits rs (fun r => E (s r x))) = fun x => hits rs (fun r => E (x,r)) :=
      funext fun x => permute (coins.perm (shift row x) (cancel row x)) (fun r => E (x,r))
    exact congrArg (fun f => xs.length * rs.length * (xs.map f).sum) eq
  · intro r
    refine ⟨fun _ => rfl,(Low.of_gates hc hk ?_).reproducible _⟩
    let pick : Port t m n ⊕ Index t m → Literal t n
      | .inl (.inl i) => .inr (.inr i)
      | .inl (.inr (i,.inl b)) =>
        if r i (.inl b) then if b then .inl i else .inr (.inl i)
        else .inr (.inr (.inl (row i b)))
      | .inl (.inr (i,.inr p)) => .inr (.inr (.inr (r i (.inr p))))
      | .inr j => .inr (.inr (.inr (required r j)))
    have eq : (fun x => literals row x ∘ pick) =
        fun x => Complexity.joint X (T row) (s r x) := by
      funext x p
      rcases p with (i|⟨i,b|v⟩)|j
      · rfl
      · cases a : r i (.inl b) <;> cases b <;>
          simp [pick,literals,raw,Complexity.joint,X,s,inputs,shift,a]
      · rfl
      · simp [pick,literals,raw,Complexity.joint,T,s,cancel]
    rw [show Complexity.joint X (T row) ∘ s r = _ from eq.symm]
    exact select (negations row (fun _ => True)) pick

/-- The stronger bound on the sources lets us omit the eight-gate reuse
    allowance. The initial XORs still count in the actual circuit size. -/
theorem hash_everything (coins : Uniform rs) (data : 0 < xs.length)
    (tail : den * 15^(d+1) ≤ num * 16^(d+1))
    {B : Nat} (room : C.computedGates.length ≤ t*(m*6) - d*(m*6+(2+m*2)) + B)
    {b : Cost} (hc : 1 ≤ b.cLoc) (hk : 2 ≤ b.kLoc)
    (work : 2*t+B ≤ b.cTot) (bits : 2*(2*t)+2*B ≤ b.kTot)
    {Q : Bits n → (Y → Bool) → Prop} (ban : Task.Hard xs (Within raw · b) Q num den)
    {hs : List ((Index t m → Bool) → Bits h)} (tables : Uniform hs)
    (P : Bits h → Prover C t m n) (output : Bits h → Y → C.Gate)
    (query : Draw t m n → Index t m → Bool)
    (before : ∀ z w, (P z).answer w.1 w.2 = query w)
    (reply : Draw t m n → Bits h → Bits h) :
    Task.Joint (pairs (pairs xs rs) hs) (fun p => p.1.1)
      (fun p => reply p.1 (p.2 (query p.1)) = p.2 (T row p.1))
      (fun p => let z := p.2 (query p.1)
                (P z).trace p.1.1 p.1.2 ∘ output z)
      Q (num*2^h+den) (den*2^h) := by
  have corr := vector_correspondence (C := C) (pairs xs rs) X (T row) tables query reply
    (fun z => (P z).feed) (fun z => (P z).pin) before
  have answer := corr.joint (α := num) (task := Prod.fst) output ban (fun z agree large =>
    let rest := (sources row (xs := xs) coins tail).residual
      (feed := (P z).feed) (B := B) agree large room
    ((simple row coins data hc hk).recover (b := b) (fun _ _ => trivial)
      rest hc hk work bits).select (output z))
  rw [Nat.max_self,Nat.one_mul] at answer
  exact answer

end Verity.Transfer.Salted
