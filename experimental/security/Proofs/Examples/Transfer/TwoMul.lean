module

public import security.Proofs.Transfer.Declared
public import security.Proofs.Complexity.Prepared
public import security.Proofs.Finite
meta import security.Proofs.Transfer.Declared
meta import security.Proofs.Finite

/-! Two one-bit products with a shared weight. Fix the weight and the
    activations before the three independent challenge bits. All arithmetic
    is over the field of two elements.

    The declared function f selects masked products from the second output
    of forcedMul. For any selection of distinct products, hardness and sources
    fix the input, and simplicity fixes the challenge. At zero operands tight
    attains the lower bound for both products. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.Transfer.TwoMul
open Program InputComplexity

abbrev Input := Bool × Bool
abbrev Challenge := Input × Bool
def bit (x : Input) (i : Bool) : Bool := if i then x.2 else x.1

def forcedMul (w : Bool) (x : Input) (r : Challenge) :=
  let b := w ^^ r.2
  let T i := (bit x i ^^ bit r.1 i) && b
  let Y i := T i ^^ (bit x i && r.2) ^^ (bit r.1 i && b)
  (Y, T)

theorem correct (w : Bool) (x : Input) (r : Challenge) :
    (forcedMul w x r).1 = fun i => bit x i && w := by
  funext i
  simp only [forcedMul]
  cases bit x i <;> cases bit r.1 i <;> cases w <;> cases r.2 <;> rfl

def challenges : List Challenge := pairs (pairs [false,true] [false,true]) [false,true]

-- A circuit can freely select inputs, constants and challenge bits.
def inputs := FixedGates.inputs bit (fun r : Challenge => Sum.elim (bit r.1) (fun _ : Unit => r.2))
abbrev Port := (Bool ⊕ Bool) ⊕ (Bool ⊕ Unit)

section Row
variable {w : Bool} {x : Input} {E : Challenge → Prop}

/-- A row with more than 3/4 success can omit at most one challenge. -/
private theorem witness (often : 3 * challenges.length < 4 * hits challenges E)
    (p : Challenge → Bool) (many : challenges.countP (fun r => !(p r)) ≤ 6) :
    ∃ r, E r ∧ p r = true := by
  apply Classical.byContradiction
  intro no
  have cap := hits.mono (b := fun r => (!p r) = true) challenges
    (fun r er => by cases h : p r with
                    | false => rfl
                    | true => exact False.elim (no ⟨r,er,h⟩))
  rw [hits.count _ (fun r => !(p r)) (fun _ => Iff.rfl)] at cap
  have : challenges.length = 8 := rfl
  omega

private theorem fresh (often : 3 * challenges.length < 4 * hits challenges E)
    (w : Bool) (x : Input) (i : Bool) (a : Port) :
    ∃ r, E r ∧ (forcedMul w x r).2 i ≠ inputs (x,r) a := by
  obtain ⟨r,er,h⟩ := witness often (fun r => (forcedMul w x r).2 i != inputs (x,r) a) (by
    rcases x with ⟨u,v⟩
    rcases a with ((a|a)|(a|⟨⟩)) <;>
      simp only [inputs,FixedGates.inputs,FixedGates.data,Sum.elim_inl,Sum.elim_inr,id_eq] <;>
      revert i u v w <;> try revert a
    all_goals decide +kernel)
  exact ⟨r,er,by simpa using h⟩

private theorem separate (often : 3 * challenges.length < 4 * hits challenges E)
    (w : Bool) (x : Input) (i j : Bool) (ne : i ≠ j) :
    ∃ r, E r ∧ (forcedMul w x r).2 i ≠ (forcedMul w x r).2 j := by
  obtain ⟨r,er,h⟩ := witness often (fun r => (forcedMul w x r).2 i != (forcedMul w x r).2 j) (by
    rcases x with ⟨u,v⟩
    revert u v w i j
    decide +kernel)
  exact ⟨r,er,by simpa using h⟩

/-- A primary input that is ever low can be low when the product is low. -/
private theorem low (often : 3 * challenges.length < 4 * hits challenges E)
    (w : Bool) (x : Input) (i : Bool) (a : Port) (r : Challenge) (h : inputs (x,r) a = false) :
    ∃ z, E z ∧ inputs (x,z) a = false ∧ (forcedMul w x z).2 i = false := by
  obtain ⟨z,ez,hz⟩ := witness often (fun z => !(inputs (x,z) a || (forcedMul w x z).2 i)) (by
    rcases x with ⟨u,v⟩
    rcases a with ((a|a)|(a|⟨⟩)) <;> simp only [inputs,FixedGates.inputs,FixedGates.data,
      Sum.elim_inl,Sum.elim_inr,id_eq] at h ⊢
    · revert u v w i a
      decide +kernel
    · subst a
      revert u v w i
      decide +kernel
    · clear h
      revert u v w i a
      decide +kernel
    · clear h
      revert u v w i
      decide +kernel)
  exact ⟨z,ez,by simpa using hz⟩

variable {C : CircuitDescription BitOp} {feed : C.Gate → Port}

private theorem paid (often : 3 * challenges.length < 4 * hits challenges E)
    {i : Bool} {p : C.Gate}
    (ok : ∀ r, E r → trace C feed inputs (x,r) p = (forcedMul w x r).2 i) :
    p ∈ C.computedGates := by
  refine List.mem_filter.mpr ⟨List.mem_finRange _,Bool.eq_true_of_ne_false ?_⟩
  intro input
  obtain ⟨r,er,ne⟩ := fresh often w x i (feed p)
  exact ne ((ok _ er).symm.trans (C.evaluate_input _ _ _ input))

/-- On a high output pick a low parent. It is high whenever the output
is low. The row test above rules out every primary input as this parent. -/
private theorem parent (often : 3 * challenges.length < 4 * hits challenges E)
    {i : Bool} {p : C.Gate} {r : Challenge}
    (ok : ∀ z, E z → trace C feed inputs (x,z) p = (forcedMul w x z).2 i)
    (er : E r) (on : (forcedMul w x r).2 i = true) :
    ∃ q ∈ C.computedGates, trace C feed inputs (x,r) q = false ∧
      ∀ z, E z → (forcedMul w x z).2 i = false → trace C feed inputs (x,z) q = true := by
  have comp := (List.mem_filter.mp (paid often ok)).2
  cases e : C.gate p with
  | input => simp [CircuitDescription.computed,e] at comp
  | apply op src =>
    cases op
    let q (j : Fin 2) := (src j).castLE (Nat.le_of_lt p.isLt)
    have eq z (h : E z) : (forcedMul w x z).2 i =
        !(trace C feed inputs (x,z) (q 0) && trace C feed inputs (x,z) (q 1)) := by
      rw [← ok z h]
      have step := C.evaluate_correct BitOp.eval (inputs (x,z) ∘ feed) p
      simp only [CircuitDescription.correctAt,e,BitOp.eval] at step
      exact step
    have pick : ∃ j : Fin 2, trace C feed inputs (x,r) (q j) = false := by
      rw [eq r er] at on
      by_cases h : trace C feed inputs (x,r) (q 0) = false
      · exact ⟨0,h⟩
      exact ⟨1,by simpa [Bool.eq_true_of_ne_false h] using on⟩
    obtain ⟨j,hj⟩ := pick
    have high z (ez : E z) (off : (forcedMul w x z).2 i = false) :
        trace C feed inputs (x,z) (q j) = true := by
      rw [eq z ez] at off
      simp only [Bool.not_eq_false',Bool.and_eq_true] at off
      have split : j = 0 ∨ j = 1 := (show ∀ k : Fin 2, k = 0 ∨ k = 1 from by decide) j
      rcases split with rfl|rfl
      · exact off.1
      · exact off.2
    refine ⟨q j,List.mem_filter.mpr ⟨List.mem_finRange _,Bool.eq_true_of_ne_false ?_⟩,hj,high⟩
    intro primary
    obtain ⟨z,ez,off,h⟩ := low often w x i (feed (q j)) r
      ((C.evaluate_input BitOp.eval (inputs (x,r) ∘ feed) _ primary).symm.trans hj)
    exact Bool.noConfusion ((high z ez h).symm.trans
      ((C.evaluate_input _ _ _ primary).trans off))

/-- Separate the outputs on one successful challenge. On it the first
parent is low, while every parent of the other output is high. On a
common zero both parents are high, separating them from both outputs. -/
private theorem four (often : 3 * challenges.length < 4 * hits challenges E)
    {i j : Bool} {a b : C.Gate}
    (left : ∀ z, E z → trace C feed inputs (x,z) a = (forcedMul w x z).2 i)
    (right : ∀ z, E z → trace C feed inputs (x,z) b = (forcedMul w x z).2 j)
    {r : Challenge} (er : E r) (hi : (forcedMul w x r).2 i = true)
    (lo : (forcedMul w x r).2 j = false) : 4 ≤ C.computedGates.length := by
  obtain ⟨z,ez,on⟩ := fresh often w x j (.inl (.inr false))
  obtain ⟨u,eu,off⟩ := witness often (fun z =>
    !((forcedMul w x z).2 i || (forcedMul w x z).2 j)) (by
      clear left right hi lo on
      rcases x with ⟨a,b⟩
      revert a b w i j
      decide +kernel)
  simp only [Bool.not_eq_true',Bool.or_eq_false_iff] at off
  obtain ⟨p,hp,pr,ph⟩ := parent often left er hi
  obtain ⟨q,hq,_,qh⟩ := parent often right ez (Bool.eq_true_of_ne_false on)
  have ab : a ≠ b := fun e => Bool.noConfusion
    (((left r er).trans hi).symm.trans ((congrArg (trace C feed inputs (x,r)) e).trans
      ((right r er).trans lo)))
  have pq : p ≠ q := by
    rintro rfl
    exact Bool.noConfusion (pr.symm.trans (qh r er lo))
  have diff (k l : C.Gate) (hk : trace C feed inputs (x,u) k = false)
      (hl : trace C feed inputs (x,u) l = true) : k ≠ l := by
    rintro rfl
    exact Bool.noConfusion (hk.symm.trans hl)
  have ua k := diff a k ((left u eu).trans off.1)
  have ub k := diff b k ((right u eu).trans off.2)
  have up := ph u eu off.1
  have uq := qh u eu off.2
  have nd : [a,b,p,q].Nodup := by
    simp [ab,pq,ua p up,ua q uq,ub p up,ub q uq]
  exact nd.length_le_of_subset (by
    intro k hk
    simp only [List.mem_cons,List.not_mem_nil,or_false] at hk
    rcases hk with rfl|rfl|rfl|rfl
    · exact paid often left
    · exact paid often right
    · exact hp
    · exact hq)

end Row

variable {n : Nat} (w : Bool) (J : Fin n → Bool)

/-- Any selection of distinct products needs one computed source each. -/
theorem sources (distinct : Function.Injective J) (x : Input) :
    SourceBound challenges (fun r => inputs (x,r))
      (fun r => (forcedMul w x r).2 ∘ J) n 3 4 := by
  intro E C feed pin ok small
  apply Nat.le_of_not_lt
  intro often
  have bound := count_sources (C := C) (feed := feed) (pin := pin)
    (X := fun r => inputs (x,r)) (T := fun r => (forcedMul w x r).2 ∘ J)
    (E := E) (F := E) ok (fun _ h => h) (List.finRange n) (List.nodup_finRange n)
    (fun i _ j _ same => distinct (by
      apply Classical.byContradiction
      intro ne
      obtain ⟨r,er,diff⟩ := separate often w x _ _ ne
      exact diff (same r er)))
    (fun i _ p same => by
      obtain ⟨r,er,diff⟩ := fresh often w x (J i) p
      exact diff (same r er))
  rw [List.length_finRange] at bound
  exact Nat.not_le_of_lt small bound

/-- Across the eight challenges, success strictly above 3/4 needs two
NANDs per selected product. The entire circuit can depend on x and w. -/
theorem hardness (distinct : Function.Injective J) (x : Input) :
    SizeLowerBound challenges (fun r => inputs (x,r))
      (fun r => (forcedMul w x r).2 ∘ J) (2*n) 3 4 := by
  rintro E cost ⟨C,size,feed,pin,ok⟩ small
  apply Nat.le_of_not_lt
  intro often
  have wire i r (er : E r) : trace C feed inputs (x,r) (pin i) = (forcedMul w x r).2 (J i) :=
    congrFun (ok r er) i
  have cap : n ≤ 2 := by
    have nd : ((List.finRange n).map J).Nodup := (List.nodup_finRange n).map J (fun _ _ h e => h (distinct e))
    have sub : (List.finRange n).map J ⊆ [false,true] := by
      intro b _
      cases b <;> simp
    simpa using nd.length_le_of_subset sub
  by_cases pair : 2 ≤ n
  · let i : Fin n := ⟨0,by omega⟩
    let j : Fin n := ⟨1,by omega⟩
    obtain ⟨r,er,ne⟩ := separate often w x (J i) (J j) (fun eq =>
      Nat.zero_ne_one (congrArg Fin.val (distinct eq)))
    have cost : 4 ≤ C.computedGates.length := by
      cases a : (forcedMul w x r).2 (J i) <;> cases b : (forcedMul w x r).2 (J j)
      · exact False.elim (ne (a.trans b.symm))
      · exact four often (wire j) (wire i) er b a
      · exact four often (wire i) (wire j) er a b
      · exact False.elim (ne (a.trans b.symm))
    omega
  · let i : Fin n := ⟨0,by omega⟩
    obtain ⟨r,er,ne⟩ := fresh often w x (J i) (.inl (.inr false))
    have on := Bool.eq_true_of_ne_false (show (forcedMul w x r).2 (J i) ≠ false from ne)
    obtain ⟨p,hp,h,_⟩ := parent often (wire i) er on
    have diff : pin i ≠ p := by
      intro eq
      rw [← eq,wire _ _ er,on] at h
      contradiction
    have nd : [pin i,p].Nodup := by simp [diff]
    have sub : [pin i,p] ⊆ C.computedGates := by
      intro j hj
      simp only [List.mem_cons,List.not_mem_nil,or_false] at hj
      rcases hj with rfl|rfl
      · exact paid often (wire i)
      · exact hp
    have two : 2 ≤ C.computedGates.length := nd.length_le_of_subset sub
    omega

/-- Even unlimited bits prepared from the operands cannot improve
    the NAND lower bound on any fixed operand row. -/
theorem prepared (distinct : Function.Injective J) {E : Input × Challenge → Prop}
    {cost b : Nat} (run : Complexity.Prepared BitOp.eval E Prod.fst inputs
      (fun t => (forcedMul w t.1 t.2).2 ∘ J) cost b)
    (small : cost < 2*n) (x : Input) :
    4 * hits challenges (fun r => E (x,r)) ≤ 3 * challenges.length := by
  have row := run.pullback (early := fun _ => x) (F := fun r => E (x,r))
    (fun r => (x,r)) id (fun _ h => h) (fun _ _ => rfl)
  exact hardness w J distinct x _ cost
    (row.fixed x (fun _ _ => rfl) (fun v => .inl (.inr v)) (fun _ _ => rfl)) small

section Column

-- Inputs 0 and 1, the two constants, then the two negations.
private abbrev flips : CircuitDescription BitOp where
  size := 6
  gate
    | ⟨4,_⟩ => .apply .nand (fun _ => 0)
    | ⟨5,_⟩ => .apply .nand (fun _ => 1)
    | _ => .input
  outputCount := 2
  output := fun i => if i.val = 0 then 4 else 5

private def feedFlips (i : flips.Gate) : Bool ⊕ Bool :=
  if i.val < 2 then .inl (i.val == 1) else .inr (i.val == 3)

private def readInput (r : Challenge) : Port → flips.Gate :=
  Sum.elim (Sum.elim (fun i => if i then 1 else 0) (fun b => if b then 3 else 2))
    (fun i => if inputs ((false,false),r) (.inr i) then 3 else 2)

private def readProduct (w : Bool) (r : Challenge) (i : Bool) : flips.Gate :=
  if w == r.2 then 2
  else if bit r.1 i then (if i then 5 else 4) else (if i then 1 else 0)

/-- For a fixed challenge each product is zero, a workload bit, or its
negation. The same circuit also supplies every original input wire. -/
theorem simplicity (r : Challenge) {k : Nat} (hk : 1 ≤ k) :
    Comm (FixedGates.data bit)
      (fun x => Sum.elim (inputs (x,r)) ((forcedMul w x r).2 ∘ J)) ⟨1,k,2,2⟩ := by
  refine ⟨2,2,Nat.le_refl _,Nat.le_refl _,
    .circuit flips [([4],[0]),([5],[1])] (by decide) feedFlips ?_
      (Sum.elim (readInput r) (readProduct w r ∘ J)) ?_⟩
  · refine ⟨List.Perm.refl _,by decide,?_⟩
    intro b hb
    simp only [List.mem_cons,List.not_mem_nil,or_false] at hb
    rcases hb with rfl|rfl
    all_goals
      refine ⟨Nat.le_refl 1,hk,?_⟩
      intro i hi
      obtain rfl := List.mem_singleton.mp hi
      intro j hj
      exact .inr (.inl (by revert j; decide +kernel))
  · rintro ⟨a,b⟩
    funext j
    rcases r with ⟨⟨s,t⟩,u⟩
    rcases j with (((i|i)|(i|i))|j)
    all_goals simp only [Function.comp_apply,Sum.elim_inl,Sum.elim_inr]
    all_goals try (revert a b s t u i; decide +kernel)
    · cases i
      revert a b s t u
      decide +kernel
    · generalize J j = i
      revert a b s t u w i
      decide +kernel

end Column

def both (i : Fin 2) : Bool := i.val == 1

theorem both_distinct : Function.Injective both := by
  intro i j
  revert i j
  decide

/-- The uniform lower bound is sharp. At zero operands, NAND each
activation challenge with the shared challenge, then invert both results. -/
theorem tight :
    fits BitOp.eval (fun _ => True) (fun r => inputs ((false,false),r))
      (fun r => (forcedMul false (false,false) r).2 ∘ both) 4 := by
  let C : CircuitDescription BitOp :=
    { size := 7
      gate := fun
        | ⟨3,_⟩ => .apply .nand (fun j => if j = 0 then 0 else 2)
        | ⟨4,_⟩ => .apply .nand (fun j => if j = 0 then 1 else 2)
        | ⟨5,_⟩ => .apply .nand (fun _ => 3)
        | ⟨6,_⟩ => .apply .nand (fun _ => 4)
        | _ => .input
      outputCount := 2
      output := fun i => if i.val = 0 then 5 else 6 }
  let feed (i : C.Gate) : Port :=
    .inr (if i.val < 2 then .inl (i.val == 1) else .inr ())
  refine ⟨C, Nat.le_refl _, feed, C.output, ?_⟩
  rintro ⟨⟨s,t⟩,u⟩ _
  funext i
  unfold feed C
  revert s t u i
  decide +kernel

/-- At zero operands, the same selection that costs two NANDs per product
    needs just one unrestricted bit per product. Count bits and gates at
    unit price. The all-bits solution attains the bound on every challenge. -/
theorem total (distinct : Function.Injective J) {E : Challenge → Prop}
    (often : 3 * challenges.length < 4 * hits challenges E) (budget : Nat) :
    (∃ c b, c+b ≤ budget ∧ Complexity.Prepared BitOp.eval E id
      (fun r => inputs ((false,false),r))
      (fun r => (forcedMul false (false,false) r).2 ∘ J) c b) ↔ n ≤ budget := by
  let X := fun r => inputs ((false,false),r)
  let T := fun r => (forcedMul false (false,false) r).2 ∘ J
  constructor
  · rintro ⟨c,b,le,run⟩
    have fit : Size X T 4 := by
      apply tight.readout (fun i => if J i then 1 else 0) (Nat.le_refl _)
      intro r _
      funext i
      change (forcedMul _ _ r).2 (both (if J i then 1 else 0)) = (forcedMul _ _ r).2 (J i)
      cases J i <;> rfl
    have lower := (source_iff_zero fit).mp (sources false J distinct (false,false))
    exact Nat.le_trans (Nat.le_of_not_gt fun small =>
      Nat.not_le_of_gt often (lower E _ run.to_wires small)) le
  · intro le
    exact ⟨0,n,by omega,Complexity.Prepared.unrestricted.mpr (Complexity.raw BitOp.eval E X T 0)⟩

#guard let (Y,T) := forcedMul true (true,false) ((true,true),false)
       (List.ofFn (Y ∘ both), List.ofFn (T ∘ both)) == ([true,false],[false,true])

example (x : Input) : SizeLowerBound challenges (fun r => inputs (x,r))
    (fun r => (forcedMul w x r).2 ∘ both) 4 3 4 :=
  hardness w both both_distinct x

end Verity.Transfer.TwoMul
