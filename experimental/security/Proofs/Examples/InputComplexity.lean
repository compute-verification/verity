module

public import security.Proofs.InputComplexity.Search

/-! Two copies answer two different questions about the same input. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.Example.InputComplexity
open Program Verity.InputComplexity

private def emit (wires : List Nat) : Body :=
  wires.foldr Body.output (.result [])

/-- Only the addresses depend on b. Two deliveries to distinct positions
    determine the order of the answer bits. The address bit and its negation
    are emitted by the same computation as the payloads. -/
private def swap : Description :=
  let sender : Body := .nand 2 2 (emit [0, 1,2,0, 1,1,0,1,0, 1,3,0, 1,1,0,1,1])
  let recipient := emit [1,0,0,2]
  ⟨[(3,sender),(3,recipient)], .input (.input (.cond 2 0 1 [0,1,3] (.result [])))⟩

theorem computed_destinations (b : Bool) :
    Run swap [[]] [[b]] ⟨[b,!b],⟨19,2,29,6⟩,4⟩ :=
  ((runWithin_iff (b := .limits 19 6)).mp (by cases b <;> decide +kernel)).1

/-- Skipped positions need no placeholder copies. A repeated destination
    receives both payloads, including when a nearer one is inserted later. -/
theorem sparse_delivery :
    deliver [] [(10^9,[true]),(1,[true]),(10^9,[false])] =
      [(1,[true]),(10^9-2,[true,false])] := by decide +kernel

theorem truncated_address :
    runWithin ⟨[],.input (emit [0,1])⟩ (.limits 10 4) [[]] [[]] = none := by decide +kernel

/-- On [0,b], send [1,b] to the next copy. On [1,b],
    answer [!b,b]. Both use the same two-bit input format. -/
private def F : Description :=
  ⟨[(3, emit [0,0,1,1,0,1,2]), (3, .nand 1 2 (emit [1,1,0,3,2]))],
    .input (.input (.cond 2 0 1 [0,1,3] (.result [])))⟩

private def result (b : Bool) : Result := ⟨[!b,b],⟨8,2,15,4⟩,3⟩

theorem two_copies (b : Bool) : Run F [[]] [[b]] (result b) :=
  ((runWithin_iff (b := .limits 8 4)).mp (by cases b <;> decide +kernel)).1

/-- Longer advice would leave unread bits. -/
private theorem only {z : List Word} {b : Bool} {r : Result} (h : Run F z [[b]] r) :
    r = result b := by
  obtain ⟨z,rfl⟩ := List.length_eq_one_iff.mp h.1
  cases z with
  | nil => exact Run.deterministic h (two_copies b)
  | cons u us =>
    have extra (a d : Bool) (t : Word) : F.run (true :: a :: d :: t) = none := by rfl
    have no : F.run (frame (u :: us) ++ [b]) = none := by
      simp only [frame,List.length_cons,number,List.cons_append]
      cases e : us.length / 2 <;> simp only [number,List.cons_append] <;> apply extra
    have run : Executes F [(0,frame (u :: us) ++ [b])] r := h.2
    cases run with
    | step ran _ _ => rw [no] at ran; contradiction

/-- The first bit is available. The second is hidden. -/
private def draws : List (Bool × Bool) :=
  [(false,false), (false,true), (true,false), (true,true)]
private def x (w : Bool × Bool) : List Word := [[w.1]]
private def answer (w : Bool × Bool) : Word := [!w.1, w.1]
private def R (w : Bool × Bool) (y : Word) := y.head? = some (!w.1)
private def guess (w : Bool × Bool) (y : Word) := y[1]? == some w.2
private def Q (w : Bool × Bool) (y : Word) := guess w y = true

private theorem forced : ¬Solves F draws x R 1 (fun r => r.cost.cLoc ≤ 8 ∧ r.compute < 3) := by
  rintro ⟨z,h⟩
  have no : 1 ≤ hits draws (fun _ => False) := by
    refine Nat.le_trans h (hits.mono _ ?_)
    rintro w ⟨r,run,⟨_,low⟩,_⟩
    rw [only run] at low
    exact Nat.lt_irrefl 3 low
  simp [hits,draws] at no

private theorem half : hits draws (fun w => Q w (answer w)) = 2 := by
  rw [hits.count draws (fun w => w.1 == w.2) (by simp [Q,guess,answer])]
  decide

private theorem hard : ¬IC_le F 8 draws x Q 3 14 := by
  rintro ⟨z,h⟩
  have three : 3 ≤ hits draws (fun w => Q w (answer w)) := by
    refine Nat.le_trans h (hits.mono _ ?_)
    rintro w ⟨r,run,_,solved⟩
    rw [only run] at solved
    exact solved
  rw [half] at three; contradiction

private theorem model : Realizes F 8 x (fun _ => True ∧ True) answer 17 := by
  exact ⟨[[]],fun w _ => ⟨result w.1,two_copies w.1,rfl,by simp [bits,initial,result,frame,number,x]⟩⟩

private theorem account : Security.Sound (fun _ => True) (id : Bool × Bool → _)
    (fun _ => ¬True) (fun ev => hits draws ev ≤ 0) := by
  simp [Security.Sound,hits,draws]

theorem attainable : IC_le F 8 draws x Q 2 (17-3) := by
  apply input_bound_of_joint (N := 3) (R := R) (target := fun _ => True) (ε := 0) account model
    (fun _ _ _ => rfl) forced
  simp [half]

theorem excluded : Task.Joint draws id (fun _ => True) answer Q (0 + 0 + 2) draws.length :=
  excludes (R := R) (target := fun _ => True) (N := 3) (ε := 0) (η := 2) account model
    (fun _ _ _ => rfl) forced hard

/-- The joint computation gives an upper bound of 14. The exact threshold is four,
    including two bits delivered internally. -/
theorem exact_inputs : IC_le F 8 draws x Q 2 4 ∧ ¬IC_le F 8 draws x Q 1 3 := by
  unfold Q
  rw [IC_le_iff, IC_le_iff, ← search_iff, ← search_iff]
  decide +kernel

/- A lower bound on total cost alone is insufficient. The very same
   program can do three NANDs or read three more bits at the same price. -/
private def choice : Description :=
  ⟨[(2, .nand 0 0 (.nand 2 2 (.nand 3 3 (emit [1,0,0,4])))),
    (2, .input (.input (.input (emit [1,0,0,4]))))],
    .input (.cond 2 0 1 [0,1] (.result []))⟩

private theorem compute_it : Run choice [[]] [[]] ⟨[true],⟨8,1,8,1⟩,4⟩ :=
  ((runWithin_iff (b := .limits 8 1)).mp (by decide +kernel)).1

private theorem supply_it (b : Bool) : Run choice [[b]] [[]] ⟨[b],⟨5,4,5,4⟩,1⟩ :=
  ((runWithin_iff (b := .limits 8 4)).mp (by cases b <;> decide +kernel)).1

/-- Every successful execution costs nine including initial delivery.
    Even exact optimality leaves a choice of one or four input bits. -/
theorem optimal :
    (∀ z r, Run choice z [[]] r → r.cost.cTot + bits (initial z [[]]) = 9) ∧
    Run choice [[]] [[]] ⟨[true],⟨8,1,8,1⟩,4⟩ ∧ Run choice [[true]] [[]] ⟨[true],⟨5,4,5,4⟩,1⟩ := by
  refine ⟨?_,compute_it,supply_it true⟩
  intro z r run
  obtain ⟨z,rfl⟩ := List.length_eq_one_iff.mp run.1
  match z with
  | [] => rw [Run.deterministic run compute_it]; simp [bits,initial,frame,number]
  | [b] => rw [Run.deterministic run (supply_it b)]; simp [bits,initial,frame,number]
  | a :: b :: t =>
    have extra (i j k l : Bool) (v : Word) :
        choice.run (true :: i :: j :: k :: l :: v) = none := by rfl
    have no : choice.run (frame (a :: b :: t) ++ []) = none := by
      simp only [List.append_nil,frame,List.length_cons,number,List.cons_append]
      cases e : (t.length + 1) / 2 <;> simp only [number,List.cons_append,List.nil_append]
      · apply extra
      · rename_i i
        cases h : i / 2 <;> simp only [number,List.cons_append] <;> apply extra
    have ran : Executes choice [(0,frame (a :: b :: t) ++ [])] r := run.2
    cases ran with
    | step ran _ _ => rw [no] at ran; contradiction

/-- Picking advice after the draw would let the program answer either
    way on an empty task input. No fixed advice can do this. -/
theorem order_matters :
    (∀ b, ∃ z r, Run choice z [[]] r ∧ r.output = [b]) ∧
    ¬(∃ z, ∀ b, ∃ r, Run choice z [[]] r ∧ r.output = [b]) := by
  refine ⟨fun b => ⟨[[b]],_,supply_it b,rfl⟩,?_⟩
  rintro ⟨z,h⟩
  obtain ⟨_,a,ha⟩ := h false
  obtain ⟨_,b,hb⟩ := h true
  rw [Run.deterministic a b,hb] at ha
  contradiction

private def left (_ : Unit) (y : Word) := y[0]? == some false
private def right (_ : Unit) (y : Word) := y[1]? == some false
private def pair (_ : Unit) : List Word := [[],[]]

/-- Each of two independent outputs can be made false for five input
    bits. Achieving both requires supplying advice to both ports. -/
theorem separate_budgets :
    profile choice [()] pair (fun w y => left w y = true) 1 (.limits 8 5) ∧
    profile choice [()] pair (fun w y => right w y = true) 1 (.limits 8 5) ∧
    ¬profile choice [()] pair (fun w y => (left w y && right w y) = true) 1 (.limits 8 7) ∧
    profile choice [()] pair (fun w y => (left w y && right w y) = true) 1 (.limits 8 8) := by
  rw [← search_iff,← search_iff,← search_iff,← search_iff]
  decide +kernel

/-- One arbitrary-length input, supplied one bit per port. Each copy
    reads an empty advice frame and a bit, then emits the framed bit. -/
private def bitCopy : Description := ⟨[],.input (.input (emit [1,0,0,3]))⟩

theorem identity (bs : Word) :
    ∃ r, Run bitCopy (bs.map fun _ => []) (bs.map fun b => [b]) r ∧
      r.output = bs ∧ r.cost.fits ⟨4,2,4*bs.length,2*bs.length⟩ := by
  induction bs with
  | nil => exact ⟨.empty,⟨rfl,.done⟩,rfl,by simp [Cost.fits,Result.empty]⟩
  | cons b bs ih =>
    obtain ⟨r,⟨_,run⟩,out,bounds⟩ := ih
    have step : ∃ h, bitCopy.run [false,b] = some h ∧ h.2.sent = frame [b] ∧ h.2.workWithOutputs = 4 := by
      cases b <;> exact ⟨_,rfl,by decide +kernel,by decide +kernel⟩
    obtain ⟨h,ran,send,work⟩ := step
    refine ⟨r.prepend [false,b] [b] h,⟨by simp,?_⟩,by simp [Result.prepend,out],?_⟩
    · simp only [initial,List.zipWith_cons_cons,contiguous,List.map_cons,show frame [] = [false] by simp [frame,number],List.cons_append,List.nil_append]
      apply Executes.step (messages := []) (out := [b]) ran (by simpa [emission] using send)

      exact run
    · simp only [Cost.fits,Result.prepend,Cost.prepend,work,List.length_cons,List.length_nil] at bounds ⊢
      omega

/-- One draw does more work, the other reads more bits. -/
private def trade : Description :=
  ⟨[(2,.nand 0 0 (emit [1,0,0,2])), (2,.input (emit [1,0,0,2]))],
    .input (.input (.cond 3 0 1 [0,1] (.result [])))⟩

private def data (w : Bool) : List Word := if w then [[true,true]] else [[false]]
private def yes (_ : Bool) (y : Word) : Bool := y == [true]

/-- One strategy succeeds twice under a per-draw constraint, even though
    neither of the two fixed budgets covers both draws. -/
theorem varying_costs :
    let a : Cost := ⟨6,2,6,2⟩
    let b : Cost := ⟨5,3,5,3⟩
    Solves trade [false,true] data (fun w y => yes w y = true) 2
      (fun r => r.cost.fits a ∨ r.cost.fits b) ∧
    ¬profile trade [false,true] data (fun w y => yes w y = true) 2 a ∧
    ¬profile trade [false,true] data (fun w y => yes w y = true) 2 b := by
  intro a b
  refine ⟨⟨[[]],?_⟩,by rw [← search_iff]; decide +kernel,by rw [← search_iff]; decide +kernel⟩
  have all : 2 ≤ hits [false,true] (fun _ => True) := by simp [hits]
  apply Nat.le_trans all
  apply hits.mono
  intro w _
  cases w
  · obtain ⟨ok,fits⟩ := (runWithin_iff (F := trade) (b := a) (z := [[]])
      (x := data false) (r := ⟨[true],a,2⟩)).mp (by decide +kernel)
    exact ⟨_,ok,.inl fits,rfl⟩
  · obtain ⟨ok,fits⟩ := (runWithin_iff (F := trade) (b := b) (z := [[]])
      (x := data true) (r := ⟨[true],b,1⟩)).mp (by decide +kernel)
    exact ⟨_,ok,.inr fits,rfl⟩

end Verity.Example.InputComplexity
