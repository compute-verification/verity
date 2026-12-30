module

public import security.Proofs.Examples.Transfer.Reads
public import security.Proofs.Examples.Boolean

/-! Exact complexity of two masked reads. The address map may reuse a bit.
    At the minimum gate count, even arbitrary preprocessing must supply each
    requested bit directly. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.TwoReads
open Reads

abbrev Address := Fin 2 → Fin 2
def f (a : Address) := response (fun _ => false) a

/-- The k bits can be any functions of the data fixed before the challenges.
    One circuit with at most w AND or XOR gates must be exact on all draws. -/
def feasible {J : Type} (y : Draw 2 2 → J → Bool) (k w : Nat) : Prop :=
  ∃ save : Bits 2 → Bits k, inputs 2 save ⟶[Binary.eval,fun _ => True,w] y

variable {a : Address} {k w : Nat} {save : Bits 2 → Bits k}

theorem build {J : Type} {y : Draw 2 2 → J → Bool} {n : Nat} (hw : n ≤ w) (save : Bits 2 → Bits k)
    (left right : Fin n → Port k 2) (out : J → Fin n ⊕ Port k 2)
    (ok : ∀ x : Draw 2 2, ∀ j,
      Sum.elim (fun i => inputs 2 save x (left i) ^^ inputs 2 save x (right i))
        (inputs 2 save x) (out j) = y x j) :
    feasible y k w := by
  obtain ⟨C,le,feed,read,law⟩ := Complexity.binaryLayer Binary.eval .add left right
    (inputs 2 save) (inputPorts _ _) inputCover
  refine ⟨save,C,Nat.le_trans le hw,feed,read ∘ out,fun x hx => ?_⟩
  change (C.evaluate _ _ ∘ read) ∘ out = _
  rw [law x hx]
  exact funext (ok x)

/-- With only the declared responses required, one saved bit suffices
    exactly when the two addresses coincide. -/
theorem alone (a : Address) (k w : Nat) :
    feasible (f a) k w ↔ 1 ≤ k ∧ 2 ≤ w ∧ (a 0 = a 1 ∨ 2 ≤ k) := by
  constructor
  · rintro ⟨save,run⟩
    obtain ⟨diff,new⟩ := fresh (fun _ => false) a save (full 2 2)
    have gates : 2 ≤ w := by simpa using run.lower _ diff new
    have bit : 1 ≤ k := by
      cases k with
      | succ k => omega
      | zero =>
        obtain ⟨C,_,feed,read,ok⟩ := run
        let x : Draw 2 2 := (fun _ => false, fun _ => false)
        let y : Draw 2 2 := (fun _ => true, fun _ => false)
        have same : inputs 2 save x = inputs 2 save y := by
          funext i; cases i with
          | inl j => exact Fin.elim0 j
          | inr _ => rfl
        have eq := ok x trivial
        rw [same,ok _ trivial] at eq
        exact absurd (congrFun eq 0) (by simp [x,y,f,response])
    refine ⟨bit,gates,?_⟩
    by_cases same : a 0 = a 1
    · exact .inl same
    have all (i : Fin 2) : ∃ j, a j = i := by
      by_cases h : a 0 = i
      · exact ⟨0,h⟩
      · exact ⟨1,by omega⟩
    exact .inr (Reads.necessary (fun _ => false) a save (full 2 2) all
      ((Complexity.no_message Binary.eval _).mpr run)).1
  · rintro ⟨hk,hw,same|space⟩
    · apply build hw (fun x _ => x (a 0)) (fun i => .inr (.inl i))
        (fun _ => .inl ⟨0,by omega⟩) Sum.inl
      intro x
      rw [Fin.forall_fin_two]
      simp [inputs,f,response,same]
    · exact (Reads.split k 0 _).mp (passiveAttainable (fun _ => false) a
        Binary.Op.add (fun _ => rfl) space hw)

private def base : Draw 2 2 := (fun _ => true, fun _ => false)
private def flip (i : Fin 2) : Draw 2 2 := (base.1, fun j => decide (i = j))

/-- If only the raw challenge can change at an input, the gate must
    XOR it with the requested data bit. -/
private theorem operand (i : Fin 2) (op : Binary.Op 2) (v : Draw 2 2 → Bits 2)
    (changes : ∀ j, v base j ≠ v (flip i) j → ∀ x, v x j = x.2 i)
    (eq : ∀ x, Binary.eval op (v x) = f a x i) :
    ∃ j, ∀ x, v x j = x.1 (a i) := by
  have high : Binary.eval op (v base) = true := eq base
  have low : Binary.eval op (v (flip i)) = false := by simp [eq,f,response,flip,base]
  have diff : v base 0 ≠ v (flip i) 0 ∨ v base 1 ≠ v (flip i) 1 := by
    apply Classical.byContradiction
    intro h
    have same : v base = v (flip i) := funext (Fin.forall_fin_two.mpr (by simp_all))
    simp [same,low] at high
  rcases diff with h | h
  · have raw := changes 0 h
    cases op with
    | mul => simp [Binary.eval,raw,base] at high
    | add => exact ⟨1,fun x => by simpa [Binary.eval,raw,f,response] using eq x⟩
  · have raw := changes 1 h
    cases op with
    | mul => simp [Binary.eval,raw,base] at high
    | add => exact ⟨0,fun x => by simpa [Binary.eval,raw,f,response,Bool.xor_comm (v x 0)] using eq x⟩

/-- The two response gates exhaust the budget. Every requested data bit
    must already occur on a saved input wire. Only the declared outputs
    are specified, and preprocessing can choose any representation. -/
theorem optimal {C : CircuitDescription Binary.Op} {feed : C.Gate → Port k 2}
    (q : Fin 2 → C.Gate) (cap : C.computedGates.length ≤ 2)
    (ok : ∀ x, C.evaluate Binary.eval (inputs 2 save x ∘ feed) ∘ q = f a x) :
    (∀ i, ∃ j, ∀ d, save d j = d (a i)) ∧
      ∀ p, C.computed p = true → ∃ i, p = q i := by
  let val (x : Draw 2 2) := C.evaluate Binary.eval (inputs 2 save x ∘ feed)
  have answer (x i) : val x (q i) = f a x i := congrFun (ok x) i
  have raw (p : C.Gate) (hp : C.computed p = false) (x) :
      val x p = inputs 2 save x (feed p) := C.evaluate_input _ _ p hp
  have paid (i) : q i ∈ C.computedGates := by
    refine List.mem_filter.mpr ⟨List.mem_finRange _,?_⟩
    cases h : C.computed (q i) with
    | true => rfl
    | false =>
      exact False.elim ((fresh (fun _ => false) a save (full 2 2)).2 i (List.mem_finRange _)
        ⟨_,fun x _ => (raw _ h x).symm.trans (answer x i)⟩)
  have ne : q 0 ≠ q 1 := by
    intro e
    have h := answer (flip 0) 0
    rw [e,answer] at h
    contradiction
  have pair : [q 0,q 1] ⊆ C.computedGates := by simp [List.cons_subset,paid]
  -- The two response wires exhaust the gate budget.
  have only (p : C.Gate) (hp : C.computed p = true) : ∃ i, p = q i := by
    apply Classical.byContradiction
    intro no
    have mem : p ∈ C.computedGates := List.mem_filter.mpr ⟨List.mem_finRange _,hp⟩
    have nd : [p,q 0,q 1].Nodup := by
      simp [ne,show p ≠ q 0 from fun e => no ⟨0,e⟩,show p ≠ q 1 from fun e => no ⟨1,e⟩]
    have le : 3 ≤ C.computedGates.length :=
      nd.length_le_of_subset (List.cons_subset.mpr ⟨mem,pair⟩)
    omega
  -- A nonzero function of the data alone must come from a saved bit.
  have saved (p : C.Gate) (b : Bits 2 → Bool) (one : ∃ d, b d = true)
      (law : ∀ x, val x p = b x.1) : ∃ j, ∀ d, save d j = b d := by
    cases hp : C.computed p with
    | true =>
      obtain ⟨i,rfl⟩ := only p hp
      have h := (law base).symm.trans (answer base i)
      have t := (law (flip i)).symm.trans (answer (flip i) i)
      simp [f,response,flip,base] at h t
      exact absurd h (by simp [t])
    | false =>
      have eq (x) := (raw _ hp x).symm.trans (law x)
      cases src : feed p with
      | inl j => exact ⟨j,fun d => by simpa [src,inputs] using eq (d,base.2)⟩
      | inr j =>
        obtain ⟨d,hd⟩ := one
        have := eq (d,base.2)
        cases j <;> simp [src,inputs,base,hd] at this
  -- Before response i, only its challenge wire changes on this pair of draws.
  have changes (i) (p : C.Gate) (prior : p.val < (q i).val) (diff : val base p ≠ val (flip i) p) :
      ∀ x, val x p = x.2 i := by
    cases hp : C.computed p with
    | true =>
      obtain ⟨l,e⟩ := only _ hp
      have h : i ≠ l := by
        rintro rfl
        exact Nat.ne_of_lt prior (congrArg Fin.val e)
      simp [e,answer,f,response,flip,base,h] at diff
    | false =>
      rw [raw _ hp,raw _ hp] at diff
      intro x
      rw [raw _ hp]
      rcases port : feed p with u | (u | u) <;> simp [port,inputs,flip,base] at diff ⊢
      exact congrArg x.2 diff.symm
  refine ⟨?_, only⟩
  · intro i
    have hc := (List.mem_filter.mp (paid i)).2
    cases gate : C.gate (q i) with
    | input => simp [CircuitDescription.computed,gate] at hc
    | apply op src =>
      have law (x) := C.evaluate_correct Binary.eval (inputs 2 save x ∘ feed) (q i)
      simp only [CircuitDescription.correctAt,gate] at law
      cases op <;> (
        let parent (j : Fin 2) := (src j).castLE (Nat.le_of_lt (q i).isLt)
        obtain ⟨j,he⟩ := operand (a := a) i _ (fun x j => val x (parent j))
          (fun j => changes i _ (src j).isLt)
          (fun x => (law x).symm.trans (answer x i))
        exact saved _ _ ⟨fun _ => true,rfl⟩ he)

end Verity.Transfer.TwoReads
