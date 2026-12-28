import security.Proofs.InputComplexity

/-! Two copies answer two different questions about the same input. -/
set_option autoImplicit false
namespace Verity.Example.InputComplexity
open Program Verity.InputComplexity

private def emit (wires : List Nat) : Body :=
  wires.foldr Body.output (.result [])

/-- On [0,b], send [1,b] to the next copy. On [1,b],
    answer [!b,b]. Both use the same two-bit input format. -/
private def F : Description :=
  ⟨[(3, emit [0,1,1,0,1,2]), (3, .nand 1 2 (emit [1,1,0,3,2]))],
    .input (.input (.cond 2 0 1 [0,1,3] (.result [])))⟩

private def result (b : Bool) : Result := ⟨[!b,b],4,3,14⟩

private def measured (f : Description) (x : Word) :=
  (f.run x).map fun h => (h.2.operations + h.2.choices.length, h.2.work, h.2.sent)

private theorem step {f : Description} {x out : Word} {xs msgs : List Word}
    {r : Result} {n w c : Nat}
    (run : measured f x = some (n, w, (out :: msgs).flatMap frame))
    (fits : w ≤ c) (tail : Executes f c (deliver xs msgs) r) :
    Executes f c (x :: xs) ⟨out ++ r.output, x.length+r.inputs,n+r.compute,w+r.work⟩ := by
  obtain ⟨h,ok,eq⟩ := Option.map_eq_some_iff.mp run
  obtain ⟨rfl,rfl,sent⟩ := Prod.mk.inj eq |>.imp_right Prod.mk.inj
  exact Executes.step ok fits sent tail

theorem two_copies (b : Bool) : Run F 7 [] [b] (result b) := by
  unfold Run
  simp [frame,number]
  have last : Executes F 7 [[true,b]] ⟨[!b,b],2,2,7⟩ :=
    step (x := [true,b]) (xs := []) (out := [!b,b]) (msgs := []) (n := 2) (w := 7)
      (by simp [frame,number] <;> rfl) (by decide) Executes.done
  exact step (x := [false,b]) (xs := []) (out := []) (msgs := [[true,b]]) (n := 1) (w := 7)
    (by simp [frame,number] <;> rfl) (by decide) last

/-- Longer advice would leave unread bits. -/
private theorem only {z : Word} {b : Bool} {r : Result} (h : Run F 7 z [b] r) :
    r = result b := by
  cases z with
  | nil => exact Executes.deterministic h (two_copies b)
  | cons u us =>
    have extra (a d : Bool) (t : Word) : F.run (true :: a :: d :: t) = none := by rfl
    have no : F.run (frame (u :: us) ++ [b]) = none := by
      simp only [frame,List.length_cons,number,List.cons_append]
      cases e : us.length / 2 <;> simp only [number,List.cons_append] <;> apply extra
    cases h with
    | step ran _ _ _ => rw [no] at ran; contradiction

/-- The first bit is available. The second is hidden. -/
private def draws : List (Bool × Bool) :=
  [(false,false), (false,true), (true,false), (true,true)]
private def x (w : Bool × Bool) : Word := [w.1]
private def answer (w : Bool × Bool) : Word := [!w.1, w.1]
private def R (w : Bool × Bool) (y : Word) := y.head? = some (!w.1)
private def Q (w : Bool × Bool) (y : Word) := y[1]? = some w.2

private theorem forced : ¬Solves F 7 draws x R 1 (fun r => r.compute < 3) := by
  rintro ⟨z,h⟩
  have no : 1 ≤ hits draws (fun _ => False) := by
    refine Nat.le_trans h (hits.mono _ ?_)
    rintro w ⟨r,run,low,_⟩
    rw [only run] at low
    exact Nat.lt_irrefl 3 low
  simp [hits,draws] at no

private theorem half : hits draws (fun w => Q w (answer w)) = 2 := by
  rw [hits.count draws (fun w => w.1 == w.2) (by simp [Q,answer])]
  decide

private theorem hard : ¬IC_le F 7 draws x Q 3 13 := by
  rintro ⟨z,h⟩
  have three : 3 ≤ hits draws (fun w => Q w (answer w)) := by
    refine Nat.le_trans h (hits.mono _ ?_)
    rintro w ⟨r,run,_,solved⟩
    rw [only run] at solved
    exact solved
  rw [half] at three; contradiction

private theorem model : Realizes F 7 x (fun _ => True ∧ True) answer 16 := by
  exact ⟨[],fun w _ => ⟨result w.1,two_copies w.1,rfl,by simp [result,frame,number,x]⟩⟩

private theorem account : Security.Sound (fun _ => True) (id : Bool × Bool → _)
    (fun _ => ¬True) (fun ev => hits draws ev ≤ 0) := by
  simp [Security.Sound,hits,draws]

theorem attainable : IC_le F 7 draws x Q 2 (16-3) := by
  apply transfer (N := 3) (R := R) (target := fun _ => True) (ε := 0) account model
    (fun _ _ _ => rfl) forced
  simp [half]

theorem excluded : hits draws (fun w => True ∧ Q w (answer w)) ≤ 0 + 0 + 2 :=
  excludes (R := R) (target := fun _ => True) (N := 3) (ε := 0) (η := 2) account model
    (fun _ _ _ => rfl) forced hard

/-- The transfer gives an upper bound of 13. The exact threshold is four,
    including two bits delivered internally. -/
theorem exact_inputs : IC_le F 7 draws x Q 2 4 ∧ ¬IC_le F 7 draws x Q 1 3 := by
  constructor
  · refine ⟨[],?_⟩
    apply Nat.le_trans (Nat.le_of_eq half.symm)
    apply hits.mono
    exact fun w ok => ⟨result w.1,two_copies w.1,Nat.le_refl 4,ok⟩
  · rintro ⟨z,h⟩
    have no : 1 ≤ hits draws (fun _ => False) := by
      refine Nat.le_trans h (hits.mono _ ?_)
      rintro w ⟨r,run,low,_⟩
      rw [only run] at low
      exact Nat.not_succ_le_self 3 low
    simp [hits,draws] at no

/- A lower bound on total cost alone is insufficient. The very same
   program can do three NANDs or read three more bits at the same price. -/
private def choice : Description :=
  ⟨[(2, .nand 0 0 (.nand 2 2 (.nand 3 3 (emit [1,0,0,4])))),
    (2, .input (.input (.input (emit [1,0,0,4]))))],
    .input (.cond 2 0 1 [0,1] (.result []))⟩

private theorem compute_it : Run choice 8 [] [] ⟨[true],1,4,8⟩ := by
  simp [Run,frame,number]
  exact step (x := [false]) (xs := []) (out := [true]) (msgs := []) (n := 4) (w := 8)
    (by simp [frame,number] <;> rfl) (by decide) Executes.done

private theorem supply_it (b : Bool) : Run choice 8 [b] [] ⟨[b],4,1,5⟩ := by
  simp [Run,frame,number]
  exact step (x := [true,false,false,b]) (xs := []) (out := [b]) (msgs := []) (n := 1) (w := 5)
    (by simp [frame,number] <;> rfl) (by decide) Executes.done

/-- Every successful execution costs nine including initial delivery.
    Even exact optimality leaves a choice of one or four input bits. -/
theorem optimal :
    (∀ z r, Run choice 8 z [] r → r.work + (frame z).length = 9) ∧
    Run choice 8 [] [] ⟨[true],1,4,8⟩ ∧ Run choice 8 [true] [] ⟨[true],4,1,5⟩ := by
  refine ⟨?_,compute_it,supply_it true⟩
  intro z r run
  match z with
  | [] => rw [Executes.deterministic run compute_it]; simp [frame,number]
  | [b] => rw [Executes.deterministic run (supply_it b)]; simp [frame,number]
  | a :: b :: t =>
    have extra (i j k l : Bool) (v : Word) :
        choice.run (true :: i :: j :: k :: l :: v) = none := by rfl
    have no : choice.run (frame (a :: b :: t) ++ []) = none := by
      simp only [List.append_nil,frame,List.length_cons,number,List.cons_append]
      cases e : (t.length + 1) / 2 <;> simp only [number,List.cons_append,List.nil_append]
      · apply extra
      · rename_i i
        cases h : i / 2 <;> simp only [number,List.cons_append] <;> apply extra
    cases run with
    | step ran _ _ _ => rw [no] at ran; contradiction

/-- Picking advice after the draw would let the program answer either
    way on an empty task input. No fixed advice can do this. -/
theorem order_matters :
    (∀ b, ∃ z r, Run choice 8 z [] r ∧ r.output = [b]) ∧
    ¬(∃ z, ∀ b, ∃ r, Run choice 8 z [] r ∧ r.output = [b]) := by
  refine ⟨fun b => ⟨[b],_,supply_it b,rfl⟩,?_⟩
  rintro ⟨z,h⟩
  obtain ⟨_,a,ha⟩ := h false
  obtain ⟨_,b,hb⟩ := h true
  rw [Executes.deterministic a b,hb] at ha
  contradiction

end Verity.Example.InputComplexity
