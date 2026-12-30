module

public import security.Proofs.Examples.Transfer.RowCircuit
public import security.Proofs.Examples.Transfer.ApproximatePairs
public import security.Proofs.Examples.Transfer.SameInputs
public import security.Proofs.Examples.Transfer.ConditionalPairs

/-! The private task asks for every ordinary scalar NAND in the
    unmasked product. Every task input is used by the declared matrices.
    No separate input string is needed. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.Transfer.LongDot.Raw
open Verity Program Classical InputComplexity
open Shared (Line)
open FullHash (raw Listed width select parallel)
open Positive (ids distinct_ids length_ids)
variable {t m n h a : Nat}

abbrev Term (t m n : Nat) := Cell t m × Fin n

/-- Pack one independent bit per operand, with no extra data bits. -/
theorem packed (t m n : Nat) :
    ∃ key : Line t m n → Fin (t*(2*(m*n))), Function.Injective key := by
  have size : width (Line t m n) = t*(2*(m*n)) := by
    change (pairs (List.finRange t) (pairs FullHash.bits
      (pairs (List.finRange m) (List.finRange n)))).length = _
    simp [show FullHash.bits.length = 2 by decide]
  rw [← size]
  let l := Listed.items (I := Line t m n)
  have has (p : Line t m n) := List.get_of_mem (show p ∈ l from Listed.all p)
  refine ⟨fun p => (has p).choose,?_⟩
  intro p q eq
  exact (has p).choose_spec.symm.trans ((congrArg l.get eq).trans (has q).choose_spec)

def pos (s : Bool) (j : Term t m n) : Line t m n :=
  (j.1.1,s,Shared.axis j.1 s,j.2)

variable (key : Line t m n → Fin h)

def port : Layout t m n h := Sum.inl ∘ key
def A := key ∘ pos false
def B := key ∘ pos true
def target := PairTask.values (A key) (B key)

theorem alone : raw ⟶[BitOp.eval,fun _ => True,t*(m*m)*n] target key := by
  have w : width (Term t m n) = t*(m*m)*n := by
    change (pairs (ids t m) (List.finRange n)).length = _
    simp [length_ids]
  rw [← w]
  exact select (parallel raw (Sum.inl ∘ A key) (Sum.inl ∘ B key)) Sum.inl

private theorem apart (inj : Function.Injective key) (j : Term t m n) :
    A key j ≠ B key j := by
  intro eq
  have h : pos false j = pos true j := inj eq
  simp [pos] at h

private theorem distinct (inj : Function.Injective key) (i j : Term t m n)
    (x : A key j = A key i ∨ A key j = B key i)
    (y : B key j = A key i ∨ B key j = B key i) : j = i := by
  rcases x with x|x <;> rcases y with y|y <;>
    have p := inj x <;> have q := inj y <;> simp [pos,Shared.axis] at p q <;> grind

private def affected (v : Line t m n) :=
  (List.finRange m).map fun j =>
    ((v.1,if v.2.1 then (j,v.2.2.1) else (v.2.2.1,j)),v.2.2.2)

private noncomputable def incident (i : Fin h) : List (Term t m n) :=
  if h : ∃ v, key v = i then affected h.choose else []

private theorem degree (i : Fin h) : (incident key i).length ≤ m := by
  unfold incident
  split <;> simp [affected]

private theorem covers (inj : Function.Injective key) (j : Term t m n)
    (v : Fin h) (e : A key j = v ∨ B key j = v) : j ∈ incident key v := by
  have all (p : Line t m n) : incident key (key p) = affected p := by
    have ex : ∃ z, key z = key p := ⟨p,rfl⟩
    simp only [incident,ex,dite_true]
    rw [inj ex.choose_spec]
  rcases e with rfl|rfl <;> simp [A,B,all,affected,pos,Shared.axis]

def terms (t m n : Nat) := pairs (ids t m) (List.finRange n)

theorem length_terms : (terms t m n).length = t*(m*m)*n := by simp [terms,length_ids]

theorem sources {xs : List (Bits h)} (data : Uniform xs) (inj : Function.Injective key)
    (ha : 0 < a) : SourceBound xs raw (target key) (t*(m*m)*n - 4*(11*a-1)*m) 1 (2^a) := by
  rw [← length_terms]
  apply PairTask.conditional_sources (d := 11*a-1) (A key) (B key) raw (distinct key inj)
    (incident key) (degree key) (covers key inj) (terms t m n)
    (pairs_unique distinct_ids (List.nodup_finRange _)) _ data.patterns (SameInputs.tail4 ha)
  rintro i _ (v|b)
  · refine ⟨[v],by simp,?_,fun w z eq => eq v (by simp)⟩
    simp only [List.mem_singleton]
    exact fun h => apart key inj i (h.1.trans h.2.symm)
  exact ⟨[],by simp,by simp,by intros; rfl⟩

/-- Even an unlimited gate budget does not remove the communication
    requirement when each block receives at most two bits. -/
theorem hard {xs : List (Bits h)} (data : Uniform xs) (inj : Function.Injective key)
    (ha : 0 < a) {b : Cost} (localCap : b.kLoc ≤ 2)
    (total : b.kTot + 2*(4*(11*a-1)*m) < 2*(t*(m*m)*n)) :
    Task.Hard xs (Within id · b) (fun w y => y = target key w) 1 (2^a) :=
  PairTask.hard (A key) (B key) (apart key inj) (distinct key inj)
    (incident key) (degree key) (covers key inj) (terms t m n)
    (pairs_unique distinct_ids (List.nodup_finRange _)) data (SameInputs.tail4 ha)
    localCap (by rwa [length_terms])

theorem terms_unique : (terms t m n).Nodup :=
  pairs_unique distinct_ids (List.nodup_finRange _)

/-- Even a moving set of f errors permits few shared sources for
    this collection of products on independent uniform operand bits. -/
theorem approximate {xs : List (Bits h)} (data : Uniform xs) (inj : Function.Injective key)
    (ha : 0 < a) {f : Nat} {C : CircuitDescription BitOp}
    (feed : C.Gate → Fin h ⊕ Bool) (read : Term t m n → C.Gate)
    (high : xs.length < 2^a * hits xs (fun x =>
      (terms t m n).countP (fun i => decide (trace C feed raw x (read i) ≠ target key x i)) ≤ f)) :
    t*(m*m)*n ≤ (used C read).length + 3*(45*a-1)*m + 9*f := by
  have tail : 2^a * 63^(45*a) ≤ 64^(45*a) := by
    rw [Nat.pow_mul,Nat.pow_mul,← Nat.mul_pow]
    exact Nat.pow_le_pow_left (by decide) _
  rw [← length_terms]
  refine PairTask.approximate_sources (X := raw) (r := 9) (A key) (B key)
    (distinct key inj) (incident key) (degree key) (covers key inj) _ terms_unique
    ?_ data.patterns feed read ?_
  · rintro (v|b)
    · exact .inr ⟨v,fun _ => rfl⟩
    · exact .inl ⟨b,fun _ => rfl⟩
  rw [show 45*a-1+1 = 45*a by omega]
  apply Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_left high (Nat.pow_pos (by decide)))
  rw [← Nat.mul_assoc,Nat.mul_comm _ (2^a)]
  exact Nat.mul_le_mul_right _ tail

end Verity.Transfer.LongDot.Raw
