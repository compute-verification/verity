import constructions.FlockTyped.Turns

/-! A conversation's run against any prover, on Core's execution: each move's run (`moveRun`), the moves' in order
(`talkModel`, `play_talk`), and the order law: the messages up to the prover's i-th turn read only the draws before
it (`talk_order`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds Rounds.Execution

variable (σ : Strategy) (input : Nat → Provider Ask Id)

/-- The wires a piece leaves: the coins so far, the claim, and its messages. -/
def outs {k : Nat} (q c : Option Message) (ys : Fin k → Option Message) : State ⊕ Fin k → Option Message :=
  Sum.elim (fun | .question => q | .claim => c) ys

/-- One move's run against σ from the log h with the coins so far q and the claim c, its prover's turns from r and its
draws from k: the coins and the claim after it, its messages, and the log. -/
def moveRun : (t : Move) → Nat → Nat → Option Message → Option Message → Log →
    (Option Message × Option Message × (Fin t.sends → Option Message)) × Log
  | .send, _, _, q, c, h =>
    let y := ([q].mapM id).bind fun xs => σ (delivered prover h ++ [xs])
    ((q, c, fun _ => y), h ++ [.turn (nextTurn h prover) prover ([q].mapM id) y])
  | .draw bits, _, k, q, c, h =>
    let z := ([q].mapM id).bind ((drawAction k bits).respond (m := Id) (input (nextTurn h verifier)))
    ((z, c, Fin.elim0), h ++ [.turn (nextTurn h verifier) verifier ([q].mapM id) z])
  | .rounds n bits, _, k, q, c, h =>
    loopRun σ prover verifier input bits n (fun i => Ask.coins (k + i)) (fun _ claim _ _ => some claim) q c h

/-- The moves' runs, one after another. -/
def talkModel : (ts : List Move) → Nat → Nat → Option Message → Option Message → Log →
    (Option Message × Option Message × (Fin (sends ts) → Option Message)) × Log
  | [], _, _, q, c, h => ((q, c, Fin.elim0), h)
  | t :: ts, r, k, q, c, h =>
    let a := moveRun σ input t r k q c h
    let b := talkModel ts (r + t.sends) (k + t.draws) a.1.1 a.1.2.1 a.2
    ((b.1.1, b.1.2.1, Fin.addCases a.1.2.2 b.1.2.2), b.2)

theorem fold_send (r : Nat) (x : State ⊕ Empty → Option Message) (h : Log) :
    (σ.play prover input (sendPiece r) x).run h =
      let a := moveRun σ input .send r 0 (x (.inl .question)) (x (.inl .claim)) h
      (outs a.1.1 a.1.2.1 a.1.2.2, a.2) := by
  simp only [Strategy.play, interactFlow, sendPiece, Dataflow.foldActions_action, Dataflow.foldActions_ret, StateT.run_bind, StateT.run_pure]
  simp only [record_own (p := prover) σ input (Local.read prover (Ask.reply r) fun m _ => some m) rfl]
  refine Prod.ext (funext fun s => ?_) rfl
  rcases s with (_ | _) | _ <;> rfl

theorem fold_draw (k bits : Nat) (x : State ⊕ Empty → Option Message) (h : Log) :
    (σ.play prover input (drawPiece k bits) x).run h =
      let a := moveRun σ input (.draw bits) 0 k (x (.inl .question)) (x (.inl .claim)) h
      (outs a.1.1 a.1.2.1 a.1.2.2, a.2) := by
  simp only [Strategy.play, interactFlow, drawPiece, Dataflow.foldActions_action, Dataflow.foldActions_ret, StateT.run_bind, StateT.run_pure]
  simp only [record_other (p := prover) σ input (drawAction k bits) verifier_ne_prover]
  refine Prod.ext (funext fun s => ?_) rfl
  rcases s with (_ | _) | i
  · rfl
  · rfl
  · exact i.elim0

theorem fold_rounds (r k n bits : Nat) (x : State ⊕ Empty → Option Message) (h : Log) :
    (σ.play prover input (roundsPiece r k n bits) x).run h =
      let a := moveRun σ input (.rounds n bits) r k (x (.inl .question)) (x (.inl .claim)) h
      (outs a.1.1 a.1.2.1 a.1.2.2, a.2) := by
  simp only [Strategy.play, interactFlow, roundsPiece, Dataflow.foldActions_comp, Dataflow.foldActions_rewire, Dataflow.foldActions_ret,
    StateT.run_bind, StateT.run_pure]
  have key := fun y => play_sumcheck σ input verifier_ne_prover bits n (fun i => Ask.reply (r + i))
    (fun i => Ask.coins (k + i)) (fun _ m _ => some m) (fun _ claim _ _ => some claim) y h
  simp only [Strategy.play, interactFlow] at key
  rw [key]
  refine Prod.ext (funext fun s => ?_) rfl
  rcases s with (_ | _) | _ <;> rfl

theorem fold_seq {a b : Nat} (f : Piece a) (g : Piece b) (x : State ⊕ Empty → Option Message) (h : Log) :
    (σ.play prover input (seqPiece f g) x).run h =
      let y := (σ.play prover input f x).run h
      let z := (σ.play prover input g (y.1 ∘ Sum.elim Sum.inl Empty.elim)).run y.2
      (Sum.elim (z.1 ∘ Sum.inl) (Fin.addCases (y.1 ∘ Sum.inr) (z.1 ∘ Sum.inr)), z.2) := by
  simp only [Strategy.play, interactFlow, seqPiece]
  rw [Dataflow.foldActions_comp]
  simp only [StateT.run_bind, Dataflow.foldActions_comp_withInput]
  simp only [Dataflow.foldActions_ret, Dataflow.foldActions_rewire, StateT.run_pure]
  refine Prod.ext (funext fun s => ?_) rfl
  rcases s with s | i
  · rfl
  · refine Fin.addCases (fun j => ?_) (fun j => ?_) i
    · dsimp only [bind, pure]
      simp only [Function.comp_apply, Sum.elim_inl, Sum.elim_inr, Fin.addCases_left]
    · dsimp only [bind, pure]
      simp only [Function.comp_apply, Sum.elim_inr, Fin.addCases_right]

theorem fold_move (t : Move) (r k : Nat) (x : State ⊕ Empty → Option Message) (h : Log) :
    (σ.play prover input (t.piece r k) x).run h =
      let a := moveRun σ input t r k (x (.inl .question)) (x (.inl .claim)) h
      (outs a.1.1 a.1.2.1 a.1.2.2, a.2) := by
  cases t with
  | send => exact fold_send σ input r x h
  | draw bits => exact fold_draw σ input k bits x h
  | rounds n bits => exact fold_rounds σ input r k n bits x h

/-- **The run of the moves is their runs one after another.** -/
theorem fold_talk : ∀ (ts : List Move) (r k : Nat) (x : State ⊕ Empty → Option Message) (h : Log),
    (σ.play prover input (talk r k ts) x).run h =
      let a := talkModel σ input ts r k (x (.inl .question)) (x (.inl .claim)) h
      (outs a.1.1 a.1.2.1 a.1.2.2, a.2)
  | [], r, k, x, h => by
    refine Prod.ext (funext fun s => ?_) rfl
    rcases s with (_ | _) | i
    · rfl
    · rfl
    · exact i.elim0
  | t :: ts, r, k, x, h => by
    refine (fold_seq σ input (t.piece r k) (talk (r + t.sends) (k + t.draws) ts) x h).trans ?_
    rw [fold_move]
    dsimp only
    rw [fold_talk ts]
    refine Prod.ext (funext fun s => ?_) rfl
    rcases s with (_ | _) | i
    · rfl
    · rfl
    · refine Fin.addCases (fun j => ?_) (fun j => ?_) i
      · show Fin.addCases (motive := fun _ => Option Message) _ _ (Fin.castAdd (sends ts) j) =
          Fin.addCases (motive := fun _ => Option Message) _ _ (Fin.castAdd (sends ts) j)
        rw [Fin.addCases_left, Fin.addCases_left]
        rfl
      · show Fin.addCases (motive := fun _ => Option Message) _ _ (Fin.natAdd t.sends j) =
          Fin.addCases (motive := fun _ => Option Message) _ _ (Fin.natAdd t.sends j)
        rw [Fin.addCases_right, Fin.addCases_right]
        rfl

/-! ## The order -/

section order
variable {σ} {input input' : Nat → Provider Ask Id}

/-- The two inputs answer the verifier's draws from k on, k + n excluded, alike. -/
def Agree (input input' : Nat → Provider Ask Id) (k n : Nat) : Prop :=
  ∀ t j, k ≤ j → j < k + n → input t (Ask.coins j) = input' t (Ask.coins j)

theorem loopRun_congr (width : Nat) : ∀ (n : Nat) (coins : Fin n → Ask verifier Message)
    (check : Fin n → Message → Message → Message → Option Message) (q c : Option Message) (h : Log),
    (∀ t (j : Fin n), input t (coins j) = input' t (coins j)) →
    loopRun σ prover verifier input width n coins check q c h = loopRun σ prover verifier input' width n coins check q c h
  | 0, _, _, _, _, _, _ => rfl
  | n + 1, coins, check, q, c, h, agree => by
    have first : roundRun σ prover verifier input (coins 0) width (check 0) q c h =
        roundRun σ prover verifier input' (coins 0) width (check 0) q c h := by
      simp only [roundRun, respond_coin (coins 0) _ (agree _ 0), respond_check (input := input) (input' := input')]
    rw [loopRun_succ, loopRun_succ, first]
    dsimp only
    rw [loopRun_congr width n _ _ _ _ _ fun t j => agree t j.succ]

/-- A move's run reads the inputs only at its own draws. -/
theorem moveRun_congr (t : Move) (r k : Nat) (q c : Option Message) (h : Log) (agree : Agree input input' k t.draws) :
    moveRun σ input t r k q c h = moveRun σ input' t r k q c h := by
  cases t with
  | send => rfl
  | draw bits =>
    have same : (drawAction k bits).respond (m := Id) (input (nextTurn h verifier)) =
        (drawAction k bits).respond (m := Id) (input' (nextTurn h verifier)) := by
      funext xs
      simp only [Local.respond, drawAction, Local.ofFn, PrivateInput.respond]
      rw [agree _ k (Nat.le_refl k) (by simp [Move.draws])]
    simp only [moveRun, same]
  | rounds n bits =>
    exact loopRun_congr bits n _ _ q c h fun t j => agree t (k + j) (Nat.le_add_right k j) (by
      simp only [Move.draws]; omega)

theorem Agree.shift {k n m : Nat} (agree : Agree input input' k (m + n)) : Agree input input' (k + m) n :=
  fun t j lo hi => agree t j (by omega) (by omega)

theorem Agree.left {k n m : Nat} (agree : Agree input input' k (m + n)) : Agree input input' k m :=
  fun t j lo hi => agree t j lo (by omega)

/-- **The moves' messages up to the prover's i-th turn read only the draws before it**: two inputs that answer those
alike give the same messages at every turn up to the i-th. -/
theorem talk_fixed : ∀ (ts : List Move) (r k : Nat) (q c : Option Message) (h : Log) (i : Nat),
    Agree input input' k (drawsBefore ts i) →
    ∀ j : Fin (sends ts), j.val ≤ i →
      (talkModel σ input ts r k q c h).1.2.2 j = (talkModel σ input' ts r k q c h).1.2.2 j
  | [], _, _, _, _, _, _, _, j, _ => j.elim0
  | t :: ts, r, k, q, c, h, i, agree, j, le => by
    by_cases inside : i < t.sends
    · have lt : j.val < t.sends := Nat.lt_of_le_of_lt le inside
      have eq : j = Fin.castAdd (sends ts) ⟨j.val, lt⟩ := Fin.ext rfl
      show Fin.addCases (motive := fun _ => Option Message) _ _ j = Fin.addCases (motive := fun _ => Option Message) _ _ j
      rw [eq, Fin.addCases_left, Fin.addCases_left]
      cases t with
      | send => rfl
      | draw bits => exact absurd inside (by simp [Move.sends])
      | rounds n bits =>
        have before : drawsBefore (.rounds n bits :: ts) i = i := by simp [drawsBefore, inside]
        rw [before] at agree
        exact (fixed_loop (σ := σ) (input := input) (input' := input') (width := bits) verifier_ne_prover n
          (fun i => Ask.coins (k + i)) (fun _ claim _ _ => some claim) q c h i
          (fun t j lt => agree t (k + j) (Nat.le_add_right k j) (by omega))).1 ⟨j.val, lt⟩ le
    · have before : drawsBefore (t :: ts) i = t.draws + drawsBefore ts (i - t.sends) := by
        simp [drawsBefore, inside]
      rw [before] at agree
      have first := moveRun_congr (σ := σ) t r k q c h agree.left
      show Fin.addCases (motive := fun _ => Option Message) _ _ j = Fin.addCases (motive := fun _ => Option Message) _ _ j
      by_cases early : j.val < t.sends
      · have eq : j = Fin.castAdd (sends ts) ⟨j.val, early⟩ := Fin.ext rfl
        rw [eq, Fin.addCases_left, Fin.addCases_left, first]
      · have eq : j = Fin.natAdd t.sends ⟨j.val - t.sends, by have := j.isLt; simp only [sends] at this; omega⟩ :=
          Fin.ext (by simp; omega)
        rw [eq, Fin.addCases_right, Fin.addCases_right, first]
        exact talk_fixed ts (r + t.sends) (k + t.draws) _ _ _ (i - t.sends) agree.shift _ (by simp; omega)

end order

end Constructions.FlockTyped

namespace Constructions.FlockTyped
open Verity Rounds Rounds.Execution

theorem mapM_zero {X : Type} (f : Fin 0 → Option X) : Vector.mapM id (Vector.ofFn f) = some #v[] := by
  have : Vector.ofFn f = (⟨#[], rfl⟩ : Vector (Option X) 0) := Vector.ext fun i h => absurd h (Nat.not_lt_zero _)
  rw [this, Vector.mapM_mk_empty]
  rfl

theorem fold_blank (σ : Strategy) (input : Nat → Provider Ask Id) (h : Log) :
    (σ.play prover input blank Empty.elim).run h = (fun _ => some [], h) := by
  simp only [Strategy.play, interactFlow, blank, Dataflow.foldActions_compute, Dataflow.foldActions_ret,
    StateT.run_bind, StateT.run_pure, localResults, mapM_zero]
  refine Prod.ext (funext fun s => ?_) ?_
  · rcases s with _ | e
    · rfl
    · exact e.elim
  · rfl

/-- The messages of a conversation's run are the moves' model from no coins, an empty claim and an empty log. -/
theorem talkRun_eq (ts : List Move) (σ : Strategy) (d : List Message) :
    talkRun ts σ d = (talkModel σ (coinInput d) ts 0 0 (some []) (some []) []).1.2.2 := by
  funext i
  simp only [talkRun, Strategy.play, interactFlow, Dataflow.foldActions_comp, StateT.run_bind]
  have b := fold_blank σ (coinInput d) []
  simp only [Strategy.play, interactFlow] at b
  rw [b]
  dsimp only [bind, pure]
  have t := fold_talk σ (coinInput d) ts 0 0 (fun _ => some []) []
  simp only [Strategy.play, interactFlow] at t
  rw [t]
  rfl

/-- **(b) The order** (`OrderLaw`). -/
theorem order_law : OrderLaw := by
  intro ts σ d d' i same j le
  rw [talkRun_eq, talkRun_eq]
  refine talk_fixed ts 0 0 _ _ [] i (fun t j _ hi => ?_) j le
  have hj : j < drawsBefore ts i := by omega
  show d[j]? = d'[j]?
  rw [← List.getElem?_take_of_lt hj, same, List.getElem?_take_of_lt hj]

end Constructions.FlockTyped
