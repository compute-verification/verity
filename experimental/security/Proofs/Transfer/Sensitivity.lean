module

public import security.Proofs.Transfer.Finite
public import security.Proofs.Protocols.Replacement

/-! Independent evaluations of a Boolean function. For each argument
    pick a pair of inputs differing only there and giving different
    answers. Choose an argument uniformly and then one endpoint fairly.
    Every omitted argument costs success probability, even when the
    prover can process all evaluations together. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.Transfer.Sensitivity
open Verity Classical SPOT
variable {I J A : Type} {rs : List (I → A)} {alphabet : List A}

def avoids (l : List (I × A)) (z : I → A) := ∀ p ∈ l, z p.1 ≠ p.2

private noncomputable def exchange (i : I) (a b : A) (z : I → A) (j : I) :=
  if j = i then if z j = a then b else if z j = b then a else z j else z j

/-- Among draws avoiding l, a symbol still allowed in one coordinate
    is at least as frequent there as every other symbol. -/
private theorem popular (unif : Uniform rs)
    (full : ∀ a, a ∈ alphabet) {l : List (I × A)} {i : I} {b : A}
    (fresh : (i,b) ∉ l) :
    hits rs (avoids l) ≤ alphabet.length * hits rs (fun z => avoids l z ∧ z i = b) := by
  let E := fun a (z : I → A) => avoids l z ∧ z i = a
  have one (a : A) : hits rs (E a) ≤ hits rs (E b) := by
    have back : ∀ z, exchange i a b (exchange i a b z) = z := by
      intro z
      funext j
      by_cases h : j = i
      · subst j
        by_cases e : z i = a
        · by_cases f : b = a <;> simp [exchange,e,f]
        by_cases f : z i = b <;> simp [exchange,e,f]
      simp [exchange,h]
    rw [← permute (unif.perm _ back) (E b)]
    apply hits.mono
    rintro z ⟨ok,eq⟩
    refine ⟨?_,by simp [exchange,eq]⟩
    rintro ⟨j,x⟩ hj
    by_cases h : j = i
    · subst j
      have ne : b ≠ x := fun same => fresh (same.symm ▸ hj)
      simpa [exchange,eq] using ne
    simpa [exchange,h] using ok (j,x) hj
  have bound := hits.union rs alphabet E (fun _ => hits rs (E b)) (fun i _ => one i)
  rw [List.map_const',List.sum_replicate_nat] at bound
  exact Nat.le_trans (hits.mono rs (fun z h => ⟨z i,full _,h,rfl⟩)) bound

theorem avoid_bound (unif : Uniform rs)
    (full : ∀ a, a ∈ alphabet)
    (l : List (I × A)) (nd : l.Nodup) :
    alphabet.length^l.length * hits rs (avoids l) ≤
      (alphabet.length-1)^l.length * rs.length := by
  induction l with
  | nil => simpa using (show hits rs (avoids []) ≤ rs.length from List.countP_le_length)
  | cons p l ih =>
    obtain ⟨i,b⟩ := p
    obtain ⟨fresh,uniq⟩ := List.nodup_cons.mp nd
    have a := popular unif full fresh
    have eq : hits rs (avoids l) = hits rs (fun z => avoids l z ∧ z i = b) +
        hits rs (avoids ((i,b)::l)) := by
      clear ih a unif
      induction rs with
      | nil => rfl
      | cons z zs prev =>
        simp only [hits,List.countP_cons,decide_eq_true_eq] at prev ⊢
        have step : avoids ((i,b)::l) z ↔ z i ≠ b ∧ avoids l z := by simp [avoids]
        by_cases h : avoids l z <;> by_cases e : z i = b <;> simp only [step,h,e,and_true,and_false,ne_eq,not_true_eq_false,not_false_eq_true,ite_true,ite_false] <;> omega
    have one : alphabet.length * hits rs (avoids ((i,b)::l)) ≤
        (alphabet.length-1) * hits rs (avoids l) := by
      rw [Nat.sub_mul,Nat.one_mul]
      have combined := congrArg (alphabet.length * ·) eq
      rw [Nat.mul_add] at combined
      omega
    rw [List.length_cons,Nat.pow_succ,Nat.mul_assoc]
    apply Nat.le_trans (Nat.mul_le_mul_left _ one)
    rw [Nat.mul_left_comm,Nat.pow_succ',Nat.mul_assoc (alphabet.length-1) _ rs.length]
    exact Nat.mul_le_mul_left _ (ih uniq)


/-- One symbol at each coordinate is removed for each missing input.
    With a*n missing inputs and n symbols per coordinate, the surviving
    fraction is at most 2^(-a). -/
theorem avoid_many (unif : Uniform rs)
    (full : ∀ a, a ∈ alphabet) (pos : 0 < alphabet.length)
    {l : List (I × A)} (nd : l.Nodup) {a : Nat} (many : alphabet.length*a ≤ l.length) :
    2^a * hits rs (avoids l) ≤ rs.length := by
  let m := alphabet.length*a
  let f := l.take m
  have len : f.length = m := by simp [f,List.length_take,show m ≤ l.length from many]
  have all := avoid_bound unif full f nd.take
  rw [len] at all
  have bound := repeated_bound (a := alphabet.length-1) (N := alphabet.length)
    pos (by rw [show alphabet.length - (alphabet.length-1) = 1 by omega,Nat.mul_one]; exact Nat.le_refl _)
    (by omega) a
  have sub : hits rs (avoids l) ≤ hits rs (avoids f) :=
    hits.mono _ fun _ ok p h => ok p (List.mem_of_mem_take h)
  apply Nat.le_of_mul_le_mul_left _ (Nat.pow_pos (n := m) pos)
  rw [Nat.mul_left_comm]
  apply Nat.le_trans (Nat.mul_le_mul_left _ (Nat.le_trans (Nat.mul_le_mul_left _ sub) all))
  rw [← Nat.mul_assoc,Nat.mul_comm (2^a)]
  exact Nat.mul_le_mul_right _ bound

/-- A bit marking which member of the pair was drawn and an independent
    inspection choice. Only the symbol h₀ requires a correct reply. -/
abbrev Draw (I J H : Type) := I → (J × Bool) × H

variable {H : Type} {draws : List (Draw I J H)} {h₀ : H}

private noncomputable def erase (h₀ : H) (vs : List (I × J)) (z : Draw I J H) : Draw I J H :=
  fun i => (( (z i).1.1, if (i,(z i).1.1) ∈ vs ∨ (z i).2 ≠ h₀ then
    (z i).1.2 else false),(z i).2)

/-- If a successful reply is determined by the seen positions,
    erasing all unseen and inspected endpoint bits loses no information
    on successful draws. A single injection covers simultaneous guesses. -/
theorem erase_bound (coins : Uniform draws) (h₀ : H)
    (l vs : List (I × J)) (miss : ∀ p ∈ l, p ∉ vs)
    (F : Draw I J H → Prop) (test : J → Bool → J → Bool)
    (stable : ∀ j b c k, k ≠ j → test j b k = test j c k)
    (det : ∀ z w, F z → F w →
      (∀ p ∈ vs, test (z p.1).1.1 (z p.1).1.2 p.2 =
        test (w p.1).1.1 (w p.1).1.2 p.2) →
      ∀ i, (z i).2 = h₀ → (w i).2 = h₀ → (z i).1.1 = (w i).1.1 →
        (z i).1.2 = (w i).1.2) :
    hits draws F ≤ hits draws (avoids (l.map fun p => (p.1,(p.2,true),h₀))) := by
  let g := erase h₀ vs
  have inj (z w) (hz : F z) (hw : F w) (eq : g z = g w) : z = w := by
    have first (i) : (z i).1.1 = (w i).1.1 := congrArg (fun y => (y i).1.1) eq
    have last (i) : (z i).2 = (w i).2 := congrArg (fun y => (y i).2) eq
    have keep (i) (h : (i,(z i).1.1) ∈ vs ∨ (z i).2 ≠ h₀) :
        (z i).1.2 = (w i).1.2 := by
      have b := congrArg (fun y => (y i).1.2) eq
      simpa only [g,erase,← first,← last,ite_eq_left h] using b
    have fix (p : I × J) (hp : p ∈ vs) :
        test (z p.1).1.1 (z p.1).1.2 p.2 = test (w p.1).1.1 (w p.1).1.2 p.2 := by
      rw [← first]
      by_cases h : p.2 = (z p.1).1.1
      · have mem : (p.1,(z p.1).1.1) ∈ vs := by rwa [← h]
        rw [keep _ (.inl mem)]
      exact stable _ _ _ _ h
    funext i
    refine Prod.ext (Prod.ext (first i) ?_) (last i)
    by_cases h : (z i).2 = h₀
    · exact det z w hz hw fix i h ((last i).symm.trans h) (first i)
    exact keep i (.inr h)
  let good := draws.filter (fun z => decide (F z))
  have nd : good.Nodup := coins.unique.filter _
  have uniq : (good.map g).Nodup := by
    apply List.pairwise_map.mpr
    refine nd.imp_of_mem ?_
    intro z w hz hw ne e
    exact ne (inj z w (of_decide_eq_true (List.mem_filter.mp hz).2)
      (of_decide_eq_true (List.mem_filter.mp hw).2) e)
  unfold hits
  rw [List.countP_eq_length_filter,List.countP_eq_length_filter,← List.length_map (f := g)]
  apply uniq.length_le_of_subset
  intro z hz
  obtain ⟨w,_,rfl⟩ := List.mem_map.mp hz
  refine List.mem_filter.mpr ⟨coins.full _,decide_eq_true ?_⟩
  intro p hp
  obtain ⟨⟨i,j⟩,mem,rfl⟩ := List.mem_map.mp hp
  have absent := miss (i,j) mem
  intro eq
  have a : (w i).1.1 = j := congrArg (fun x => x.1.1) eq
  have b : (w i).2 = h₀ := congrArg Prod.snd eq
  have hi : (g w i).1.2 = true := congrArg (fun x => x.1.2) eq
  simp [g,erase,a,b,absent] at hi


/-- For d leaves, one inspection per t rows in expectation and
    success above 2^(-a), fewer than 2dta leaf positions are unseen. -/
theorem required (coins : Uniform draws) (h₀ : H)
    {symbols : List ((J × Bool) × H)}
    (full : ∀ s, s ∈ symbols) (pos : 0 < symbols.length)
    {a : Nat} {F : Draw I J H → Prop} (high : draws.length < 2^a * hits draws F)
    (test : J → Bool → J → Bool)
    (stable : ∀ j b c k, k ≠ j → test j b k = test j c k)
    (l vs : List (I × J)) (nd : l.Nodup)
    (det : ∀ z w, F z → F w →
      (∀ p ∈ vs, test (z p.1).1.1 (z p.1).1.2 p.2 =
        test (w p.1).1.1 (w p.1).1.2 p.2) →
      ∀ i, (z i).2 = h₀ → (w i).2 = h₀ → (z i).1.1 = (w i).1.1 →
        (z i).1.2 = (w i).1.2) :
    l.length < vs.length + symbols.length*a := by
  let lost := l.filter fun p => decide (p ∉ vs)
  let seen := l.filter fun p => decide (p ∈ vs)
  have split : l.length = seen.length + lost.length := by
    simpa [List.countP_eq_length_filter,seen,lost] using
      List.length_eq_countP_add_countP (fun p => decide (p ∈ vs)) (l := l)
  have size : seen.length ≤ vs.length :=
    (show seen.Nodup from nd.filter _).length_le_of_subset
      (fun _ h => of_decide_eq_true (List.mem_filter.mp h).2)
  let bad (p : I × J) := (p.1,(p.2,true),h₀)
  have unique : (lost.map bad).Nodup := by
    apply List.pairwise_map.mpr
    refine (show lost.Nodup from nd.filter _).imp ?_
    rintro ⟨i,j⟩ ⟨k,w⟩ ne eq
    simp [bad] at eq
    exact ne (by simp [eq])
  have erase := erase_bound coins h₀ lost vs
    (fun p h => of_decide_eq_true (List.mem_filter.mp h).2) F test stable det
  apply Nat.lt_of_not_ge
  intro few
  have many : symbols.length*a ≤ (lost.map bad).length := by
    rw [List.length_map]
    omega
  exact Nat.not_lt_of_ge (Nat.le_trans (Nat.mul_le_mul_left _ erase)
    (avoid_many coins full pos unique many)) high

end Verity.Transfer.Sensitivity
