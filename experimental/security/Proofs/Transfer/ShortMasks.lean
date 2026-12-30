module

public import security.Proofs.Transfer.Density
public import security.Proofs.Transfer.Cover
public import security.Proofs.Protocols.Replacement

/-! Short random seeds for local tests. Fix a public list of bit vectors.
    XOR a random subset of them. If every nonempty set of at most d
    coordinates has odd parity on some vector, the result has uniform
    marginals up to order d. A counting argument supplies the list. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.Transfer.ShortMasks
open Verity Classical SPOT
variable {V W : Type}

def parity (r : V → Bool) : List V → Bool
  | [] => false
  | i::l => r i ^^ parity r l

/-- One independent fair bit per public row. Duplicated outcomes retain
    their multiplicities. -/
def masks : List (V → Bool) → List (V → Bool)
  | [] => [fun _ => false]
  | r::rows =>
    let s := masks rows
    s ++ s.map (fun a i => r i ^^ a i)

theorem length (rows : List (V → Bool)) : (masks rows).length = 2^rows.length := by
  induction rows with
  | nil => rfl
  | cons r rows ih => simp [masks,ih,Nat.pow_succ,Nat.mul_two]

private theorem linear (l : List V) (r a : V → Bool) :
    parity (fun i => r i ^^ a i) l = (parity r l ^^ parity a l) := by
  induction l with
  | nil => rfl
  | cons i l ih =>
    simp only [parity,ih]
    exact (show ∀ x y z w : Bool, ((x ^^ y) ^^ (z ^^ w)) = ((x ^^ z) ^^ (y ^^ w))
      by decide) _ _ _ _

private def Fair (ws : List W) (f : W → Bool) := ∀ b : Bool,
  2 * hits ws (fun w => f w = b) = ws.length

private theorem balanced (rows : List (V → Bool)) (l : List V)
    (odd : ∃ r ∈ rows, parity r l = true) :
    Fair (masks rows) (fun a => parity a l) := by
  induction rows with
  | nil => simp at odd
  | cons r rows ih =>
    intro b
    have clean (us : List (V → Bool)) : hits us (fun a => parity a l = b) =
        us.countP (fun a => decide (parity a l = b)) := hits.count _ _ (by simp)
    rw [clean]
    simp only [masks,List.length_append,List.length_map,List.countP_append,
      List.countP_map,Function.comp_def,linear]
    cases test : parity r l
    · have rest : ∃ a ∈ rows, parity a l = true := by
        obtain ⟨a,mem,p⟩ := odd
        rcases List.mem_cons.mp mem with rfl|m
        · simp [test] at p
        exact ⟨a,m,p⟩
      have eq := ih rest b
      rw [clean] at eq
      simp [Nat.mul_add,eq]
    · suffices ∀ as : List (V → Bool),
          as.countP (fun a => decide (parity a l = b)) +
          as.countP (fun a => decide ((true ^^ parity a l) = b)) = as.length by
        exact (congrArg (2 * ·) (this (masks rows))).trans (Nat.two_mul _)
      intro as
      induction as with
      | nil => rfl
      | cons a as prev =>
        rw [List.countP_cons,List.countP_cons,List.length_cons]
        cases b <;> cases parity a l <;> simp at prev ⊢ <;> omega

/-- Conditioning on one fair bit preserves balance of another when
    their parity is also fair. -/
private theorem restrict {ws : List W} {f g : W → Bool}
    (hf : Fair ws f) (hg : Fair ws g) (both : Fair ws (fun w => f w ^^ g w))
    (b : Bool) : Fair (ws.filter (fun w => f w == b)) g := by
  intro c
  have count (l : List W) :
      2 * hits (l.filter (fun w => f w == b)) (fun w => g w = c) +
      hits l (fun w => (f w ^^ g w) = !(b ^^ c)) =
      hits l (fun w => f w = b) + hits l (fun w => g w = c) := by
    induction l with
    | nil => rfl
    | cons w l ih =>
      cases b <;> cases c <;> cases hf : f w <;> cases hg : g w <;>
        simp [hits,hf,hg] at ih ⊢ <;> omega
  have eq : (ws.filter (fun w => f w == b)).length = hits ws (fun w => f w = b) := by
    rw [← List.countP_eq_length_filter]
    exact (hits.count _ _ (by simp)).symm
  have one := hf b
  have two := hg c
  have three := both (!(b ^^ c))
  have h := count ws
  dsimp only at three
  omega

private theorem pattern {rs : List (V → Bool)} (l : List V) (nd : l.Nodup)
    (law : ∀ p : List V, p.Nodup → p ≠ [] → p ⊆ l → Fair rs (fun r => parity r p))
    (v : V → Bool) :
    2^l.length * hits rs (fun r => ∀ i ∈ l, r i = v i) = rs.length := by
  induction l generalizing rs with
  | nil => simp [hits]
  | cons i l ih =>
    obtain ⟨free,uniq⟩ := List.nodup_cons.mp nd
    have one : Fair rs (fun r => r i) := by
      simpa [parity] using law [i] (by simp) (by simp) (by simp)
    let next := rs.filter (fun r => r i == v i)
    have half : 2*next.length = rs.length := by
      unfold next
      rw [← List.countP_eq_length_filter]
      exact (hits.count rs (fun r => r i == v i) (event := fun r => r i = v i)
        (by simp)) ▸ one (v i)
    have sub := ih (rs := next) uniq (by
      intro p nodup ne mem
      have other := law p nodup ne (fun _ h => List.mem_cons_of_mem _ (mem h))
      have more := law (i::p) (List.nodup_cons.mpr ⟨fun h => free (mem h),nodup⟩)
        (by simp) (List.cons_subset_cons _ mem)
      exact restrict one other more (v i))
    have eq : hits rs (fun r => ∀ j ∈ i::l, r j = v j) =
        hits next (fun r => ∀ j ∈ l, r j = v j) := by
      unfold next hits
      rw [List.countP_filter]
      exact List.countP_congr (fun _ _ => by simp [and_comm])
    rw [eq,List.length_cons,Nat.pow_succ,Nat.mul_comm _ 2,Nat.mul_assoc,sub,half]

theorem patterns {d : Nat} {rows : List (V → Bool)}
    (odd : ∀ l : List V, l.Nodup → l ≠ [] → l.length ≤ d → ∃ r ∈ rows, parity r l = true) :
    PatternBound (masks rows) id d 1 := by
  intro l nd size F fixed
  rw [Nat.one_mul]
  by_cases yes : ∃ w, F w
  · obtain ⟨w,h⟩ := yes
    have eq := pattern (rs := masks rows) l nd (fun p un ne sub =>
      balanced _ _ (odd p un ne (Nat.le_trans (un.length_le_of_subset sub) size))) w
    exact Nat.le_trans (Nat.mul_le_mul_left _ (hits.mono _ (fun z hz i hi => fixed i hi z w hz h)))
      (Nat.le_of_eq eq)
  have no (w) : ¬F w := fun h => yes ⟨w,h⟩
  simp [hits,no]

private theorem equal_on (l : List V) {x y : V → Bool}
    (same : ∀ i ∈ l, x i = y i) : parity x l = parity y l := by
  induction l with
  | nil => rfl
  | cons v l ih =>
    simp only [parity,same v (by simp),ih (fun _ h => same _ (List.mem_cons_of_mem _ h))]

theorem fair_row {rs : List (V → Bool)} (coins : Uniform rs)
    (l : List V) (nd : l.Nodup) (ne : l ≠ []) :
    2 * rs.countP (fun r => !(parity r l)) = rs.length := by
  cases l with
  | nil => contradiction
  | cons i l =>
    have free := (List.nodup_cons.mp nd).1
    let flip (r : V → Bool) (j : V) := if j = i then !r j else r j
    have turn (r) : parity (flip r) (i::l) = !(parity r (i::l)) := by
      have eq := equal_on l (x := flip r) (y := r) (fun j hj =>
        ite_eq_right (show j ≠ i from fun e => free (e ▸ hj)))
      simp only [parity,eq,flip,ite_true]
      cases r i <;> cases parity r l <;> rfl
    have perm := coins.perm flip (fun r => funext fun j => by by_cases e : j = i <;> simp [flip,e])
    have eq := perm.countP_eq (fun r => parity r (i::l))
    rw [List.countP_map] at eq
    have h : (fun r => parity r (i::l)) ∘ flip = fun r => !(parity r (i::l)) := funext turn
    rw [h] at eq
    have sum (as : List (V → Bool)) :
        as.countP (fun r => parity r (i::l)) + as.countP (fun r => !(parity r (i::l))) =
        as.length := by
      induction as with
      | nil => rfl
      | cons a as ih =>
        rw [List.countP_cons,List.countP_cons,List.length_cons]
        cases parity a (i::l) <;> simp <;> omega
    rw [Nat.two_mul,eq]
    simpa only [eq] using sum rs

private theorem listed (vs : List V) (full : ∀ v, v ∈ vs) (d : Nat)
    (l : List V) (le : l.length ≤ d) :
    l ∈ (draws (none :: vs.map some) d).map (List.filterMap id) := by
  induction d generalizing l with
  | zero =>
    have := List.eq_nil_of_length_eq_zero (by omega : l.length = 0)
    simp [this,draws]
  | succ d ih =>
    let add (i : Option V) (t : List V) (hi : i ∈ none :: vs.map some)
        (ht : t.length ≤ d) (eq : (i.toList ++ t) = l) : l ∈
        (draws (none :: vs.map some) (d+1)).map (List.filterMap id) := by
      obtain ⟨r,mem,rfl⟩ := List.mem_map.mp (ih t ht)
      apply List.mem_map.mpr
      exact ⟨i::r,List.mem_flatMap.mpr ⟨i,hi,List.mem_map_of_mem mem⟩,
        by cases i <;> simpa using eq⟩
    cases l with
    | nil => exact add none [] (by simp) (by simp) rfl
    | cons i t => exact add (some i) t (by simp [full]) (by simpa using le) rfl

/-- Pick the public rows once. For any nonempty set of coordinates each
    random row has odd parity with probability one half. Union bound over
    lists of length at most d, padded using one extra symbol. -/
theorem short {rs : List (V → Bool)} (coins : Uniform rs)
    (vs : List V) (full : ∀ v, v ∈ vs) {d b : Nat}
    (room : (vs.length+1)^d < 2^b) :
    ∃ rows : List (V → Bool), rows.length = b ∧ PatternBound (masks rows) id d 1 := by
  let tests := (draws (none :: vs.map some) d).map (List.filterMap id)
  let choices := draws rs b
  let fails (l : List V) (rows : List (V → Bool)) :=
    l.Nodup ∧ l ≠ [] ∧ ∀ r ∈ rows, parity r l ≠ true
  have rare (l) (_ : l ∈ tests) : 2^b * hits choices (fails l) ≤ choices.length := by
    by_cases good : l.Nodup ∧ l ≠ []
    · have ok (p : List (V → Bool)) : fails l p ↔ p.all (fun r => !(parity r l)) = true := by
        simp [fails,good.1,good.2,List.all_eq_true]
      rw [hits.count choices _ ok,draws_count,← Nat.mul_pow,fair_row coins _ good.1 good.2]
      exact Nat.le_of_eq (draws_length rs b).symm
    have no (p) : ¬fails l p := fun h => good ⟨h.1,h.2.1⟩
    simp [hits,no]
  have count := count_by_cover (h := 1) tests (fun rows => ∃ l ∈ tests, fails l rows)
    fails (by rintro _ ⟨l,m,h⟩; exact hits_of_witness m h) rare
  have positive : 0 < choices.length := by
    rw [draws_length]
    exact Nat.pow_pos (List.length_pos_of_mem (coins.full (fun _ => false)))
  have small : tests.length < 2^b := by simpa [tests,draws_length] using room
  rw [Nat.one_mul] at count
  have someGood : ∃ rows ∈ choices, ¬∃ l ∈ tests, fails l rows := by
    apply byContradiction
    intro no
    have all (rows) (mem : rows ∈ choices) : ∃ l ∈ tests, fails l rows :=
      byContradiction fun h => no ⟨rows,mem,h⟩
    have eq : hits choices (fun rows => ∃ l ∈ tests, fails l rows) = choices.length :=
      List.countP_eq_length.mpr fun w h => by simp [all w h]
    rw [eq] at count
    exact Nat.not_le_of_gt (Nat.mul_lt_mul_of_pos_right small positive) count
  obtain ⟨rows,mem,ok⟩ := someGood
  have len (n) (l : List (V → Bool)) (m : l ∈ draws rs n) : l.length = n := by
    induction n generalizing l with
    | zero => simp [draws] at m; simp [m]
    | succ n ih =>
      obtain ⟨r,_,h⟩ := List.mem_flatMap.mp m
      obtain ⟨z,hz,rfl⟩ := List.mem_map.mp h
      simp [ih z hz]
  refine ⟨rows,len _ _ mem,patterns ?_⟩
  intro l nd ne le
  apply byContradiction
  intro no
  exact ok ⟨l,listed vs full d l le,nd,ne,fun r hr h => no ⟨r,hr,h⟩⟩

end Verity.Transfer.ShortMasks
