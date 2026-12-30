module

public import security.Proofs.Transfer.Bound
public import security.Proofs.Transfer.LimitedReuse
public import security.Proofs.Transfer.Reuse

/-! With the same work and three emitted bits, a single choice can double success.
Force ¬a, and ask privately for (¬a, ¬b, a XOR b) on two fair, independent bits. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.Transfer.Choice
open Verity Program InputComplexity
abbrev Pair := Bool × Bool
abbrev Port := Bool ⊕ Bool
def draws : List Pair := [(false,false),(false,true),(true,false),(true,true)]
def X (x : Pair) : Port → Bool := Sum.elim id fun j => if j then x.2 else x.1
def T (x : Pair) (_ : Unit) := !x.1
inductive Slot where
  | first | second | third
  deriving DecidableEq
open Slot
def goal (x : Pair) : Slot → Bool
  | first => !x.1
  | second => !x.2
  | third => x.1 ^^ x.2
def Q (x : Pair) (y : Slot → Bool) := y = goal x
def budget : Cost := ⟨1,2,2,4⟩

private theorem primary (i : Port) (j : Slot) :
    hits draws (fun x => X x i = goal x j) ≤ 2 := by
  rcases i with (i|i) <;> cases i <;> cases j <;>
    simp [hits,draws,X,goal]

private theorem missing (E : Pair → Prop) (large : 2 < hits draws E) (j : Slot) :
    ¬∃ i, ∀ x, E x → X x i = goal x j := by
  rintro ⟨i,ok⟩
  exact Nat.not_le_of_lt large (Nat.le_trans (hits.mono _ ok) (primary i j))

theorem hard : SizeLowerBound draws X T 1 1 2 := by
  intro E a small lt
  suffices hits draws E ≤ 2 by rw [show draws.length = 4 by rfl]; omega
  apply Nat.le_of_not_lt
  intro big
  have lo := small.lower [()] (by simp [DistinctOn]) (fun _ _ => missing E big first)
  exact Nat.not_lt_of_le lo lt

theorem prohibited : Task.Hard draws (Comm X · budget) Q 1 2 := by
  intro out cheap
  let E := fun x => Q x (out x)
  suffices hits draws E ≤ 2 by
    change 2 * hits draws E ≤ 1 * 4
    omega
  apply Nat.le_of_not_lt
  intro large
  obtain ⟨g,k,size,_,low⟩ := cheap
  obtain ⟨C,c,f,r,ok⟩ := low.fits
  have fits' : X ⟶[BitOp.eval,E,2] goal :=
    ⟨C,Nat.le_trans c size,f,r,fun x hx => (ok x trivial).trans hx⟩
  have neq (i j : Slot) (different : i ≠ j) : ∃ x, E x ∧ goal x i ≠ goal x j := by
    apply Classical.byContradiction
    intro bad
    have atMost : hits draws (fun x => goal x i = goal x j) ≤ 2 := by
      cases i <;> cases j <;> first | contradiction | simp [hits,draws,goal]
    apply Nat.not_le_of_lt large
    exact Nat.le_trans (hits.mono _ (fun x hx =>
      Classical.byContradiction fun ne => bad ⟨x,hx,ne⟩)) atMost
  have diff : DistinctOn E goal [first,second,third] := by
    refine List.Pairwise.cons (fun j hj => neq _ _ ?_) (List.Pairwise.cons (fun j hj => neq _ _ ?_) (List.pairwise_singleton _ _))
    · intro e; subst j; simp at hj
    · intro e; subst j; simp at hj
  have lo := fits'.lower _ diff (fun j _ => missing E large j)
  contradiction

/-- Compute ¬a once. When b is high, emit (¬a,0,¬a).
Otherwise emit (¬a,1,a). The first output goes to the check. -/
def program : Description :=
  ⟨[(4,.result [1,2]),(4,.result [0,3])],
    .input (.input (.nand 2 2 (.cond 3 0 1 [0,1,2,4]
      (.output 4 (.output 5 (.output 6 (.result [])))))))⟩

def run (x : Pair) := (program.run [x.1,x.2]).map fun h =>
  (h.2.sent,h.2.operations,h.2.choices.length,h.2.work)

theorem all_inputs : ∀ a b : Bool,
    run (a,b) = some ([T (a,b) (), goal (a,b) second, goal (a,b) third],1,1,5) := by decide

private abbrev ref : CircuitDescription BitOp where
  size := 5
  gate
    | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ => .input
    | ⟨4,_⟩ => .apply .nand (fun _ => 2)
  outputCount := 0
  output := Fin.elim0

private def wire (i : ref.Gate) : Port :=
  if i.val < 2 then .inl (i.val == 1) else .inr (i.val == 3)
private def pick : Port ⊕ Unit → ref.Gate :=
  Sum.elim (Sum.elim (fun b => if b then 1 else 0) (fun b => if b then 3 else 2)) (fun _ => 4)
private theorem computes (x : Pair) :
    ref.evaluate BitOp.eval (X x ∘ wire) ∘ pick = Complexity.joint X T x := by
  funext i
  rcases i with (i|i)
  · rcases i with (i|i) <;> cases i <;>
      exact ref.evaluate_input _ (X x ∘ wire) (pick _) (by decide)
  · have h := ref.evaluate_correct BitOp.eval (X x ∘ wire) 4
    change ref.evaluate BitOp.eval (X x ∘ wire) 4 =
      !(ref.evaluate BitOp.eval (X x ∘ wire) 2 && ref.evaluate BitOp.eval (X x ∘ wire) 2) at h
    rw [ref.evaluate_input _ _ 2 (by decide)] at h
    change ref.evaluate BitOp.eval (X x ∘ wire) 4 = !x.1
    rw [h]
    simp [X,wire]

private theorem cheap : Low 1 2 X (Complexity.joint X T) 1 2 :=
  Low.of_gates (by decide) (by decide) ⟨ref,by decide,wire,pick,fun x _ => computes x⟩

theorem simple : DistributionalComm draws id draws X ⟨1,2,1,2⟩
    (fun _ => True) (Complexity.joint X T) :=
  .of_low (by decide) cheap

theorem reuse : LimitedReuse X T 0 := by
  apply full_trace ref wire (fun _ => 4) (fun x => congrArg (· ∘ Sum.inr) (computes x))
  intro i hi
  have m : i ∈ ref.computedGates := List.mem_filter.mpr ⟨List.mem_finRange _,hi⟩
  rw [show ref.computedGates = [4] by decide] at m
  exact ⟨(),(List.mem_singleton.mp m).symm⟩

/-- When both tasks need the same input-dependent value, zero loss
    still lets the prover return both answers for one NAND. From the
    input alone, a zero-gate circuit is correct at most half the time. -/
theorem shared_answer :
    LimitedReuse X T 0 ∧ Size X (Complexity.joint T T) 1 ∧
    Task.Hard draws (fun y => Size X y 0) (fun x y => y = T x) 1 2 := by
  refine ⟨reuse,?_,hard.task_bound (by decide)⟩
  have one : Size X T 1 := (cheap.select Sum.inr).fits
  exact one.of_projection id (fun _ _ => rfl)

/-- With one fixed wiring, even two NANDs can satisfy the check and
    the private task on at most half the draws. Compare all_inputs,
    where the second unit of work can instead select the output wires. -/
theorem fixed_wiring (C : CircuitDescription BitOp) (size : C.computedGates.length ≤ 2)
    (feed : C.Gate → Port) (pin : C.Gate) (read : Slot → C.Gate) :
    Task.Joint draws id (fun w => trace C feed X w pin = T w ())
      (fun w => trace C feed X w ∘ read) Q 1 2 := by
  have agree : Matches (fun w => trace C feed X w pin = T w ())
      (trace C feed X) T (fun _ => True) (fun _ => True) :=
    fun _ _ => ⟨pin,trivial,fun _ h => h⟩
  apply on_matches (α := 1) (task := id) (ws := draws) (out := fun w => trace C feed X w ∘ read)
    (E := fun w => trace C feed X w pin = T w ()) prohibited
  intro large
  exact reuse.transfer (B := 1) (b := budget) hard simple
    (by decide : 2 + 0 ≤ 1 + 1) (by decide) (by decide) (by decide) (by decide)
    (joint_size size agree (fun j _ => ⟨read j,trivial,fun _ _ => rfl⟩)) large

/-- The best static score is attained by outputting (¬a,1,a). -/
theorem attainable : ∃ y, Comm X y budget ∧ hits draws (fun x => Q x (y x)) = 2 := by
  let r : Slot → Port ⊕ Unit
    | first => .inr ()
    | second => .inl (.inl true)
    | third => .inl (.inr false)
  let y := fun x => Complexity.joint X T x ∘ r
  refine ⟨y,⟨1,2,by decide,by decide,cheap.select r⟩,?_⟩
  have success : ∀ x, Q x (y x) ↔ x.2 = false := by
    intro x
    constructor
    · intro yes
      have h : true = !x.2 := congrFun yes second
      simpa using h
    · intro h
      funext i
      cases i <;> simp [y,Complexity.joint,X,T,r,goal,h]
  simp [hits,draws,success]

end Verity.Transfer.Choice
