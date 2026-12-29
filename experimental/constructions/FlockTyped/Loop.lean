import constructions.FlockTyped.Sumcheck
import security.Proofs.Dataflow
import security.Proofs.Protocols.Strategy

/-! The loop's run against any prover, on Core's execution (`Strategy.play`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds Rounds.Execution

variable {I : Inputs} {p v : Party} {T : Type} {n : Nat}

theorem record_own (σ : Strategy) (input : Nat → Provider I Id) {k : Nat} (op : Action I k) (own : op.party = p)
    (args : Option (List Message)) (h : Log) :
    (σ.record p input op args).run h =
      (args.bind fun xs => σ (delivered p h ++ [xs]), h ++ [.turn (nextTurn h p) p args
        (args.bind fun xs => σ (delivered p h ++ [xs]))]) := by
  simp [Strategy.record, own, StateT.run]

theorem record_other (σ : Strategy) (input : Nat → Provider I Id) {k : Nat} (op : Action I k) (other : op.party ≠ p)
    (args : Option (List Message)) (h : Log) :
    (σ.record p input op args).run h =
      (args.bind (op.respond (m := Id) (input (nextTurn h op.party))), h ++ [.turn (nextTurn h op.party) op.party args
        (args.bind (op.respond (m := Id) (input (nextTurn h op.party))))]) := by
  simp [Strategy.record, other, StateT.run]

/-- One round against the strategy σ, from the log h with question q and claim c: the next question, the claim and
the reply, and the log. -/
def roundRun (σ : Strategy) (p v : Party) (input : Nat → Provider I Id) (coins : I v Message) (width : Nat)
    (check : Message → Message → Message → Option Message) (q c : Option Message) (h : Log) :
    (Option Message × Option Message × Option Message) × Log :=
  let y := ([q].mapM id).bind fun xs => σ (delivered p h ++ [xs])
  let h₁ := h ++ [.turn (nextTurn h p) p ([q].mapM id) y]
  let r := ([q, y].mapM id).bind ((coinAction v coins width).respond (m := Id) (input (nextTurn h₁ v)))
  let h₂ := h₁ ++ [.turn (nextTurn h₁ v) v ([q, y].mapM id) r]
  let z := ([c, y, r].mapM id).bind ((checkAction (I := I) v check).respond (m := Id) (input (nextTurn h₂ v)))
  ((r, z, y), h₂ ++ [.turn (nextTurn h₂ v) v ([c, y, r].mapM id) z])

theorem round_run (σ : Strategy) (input : Nat → Provider I Id) (hv : v ≠ p) (request : I p T) (coins : I v Message)
    (width : Nat) (reply : T → Message → Option Message) (check : Message → Message → Message → Option Message)
    (x : State ⊕ Empty → Option Message) (h : Log) :
    ((round request coins width reply check).foldActions (fun op args => σ.record p input op ((List.ofFn args).mapM id))
        (fun f => localResults f) (branch (fun op => op) select) x).run h =
      let ((q, c, y), h') := roundRun σ p v input coins width check (x (.inl .question)) (x (.inl .claim)) h
      (Sum.elim (fun | .question => q | .claim => c) (fun _ => y), h') := by
  simp only [round, Dataflow.foldActions_action, Dataflow.foldActions_ret, StateT.run_bind, StateT.run_pure]
  simp only [record_own (p := p) σ input (Action.reply p request reply) rfl,
    record_other σ input (coinAction v coins width) hv, record_other σ input (checkAction v check) hv]
  refine Prod.ext (funext fun s => ?_) rfl
  rcases s with (_ | _) | _ <;> rfl

/-- n rounds against σ: the last question and claim, each round's reply, and the log. -/
def loopRun (σ : Strategy) (p v : Party) (input : Nat → Provider I Id) (width : Nat) :
    (n : Nat) → (Fin n → I v Message) → (Fin n → Message → Message → Message → Option Message) →
      Option Message → Option Message → Log → (Option Message × Option Message × (Fin n → Option Message)) × Log
  | 0, _, _, q, c, h => ((q, c, Fin.elim0), h)
  | n + 1, coins, check, q, c, h =>
    let ((q₁, c₁, y), h₁) := roundRun σ p v input (coins 0) width (check 0) q c h
    let ((q', c', ys), h') := loopRun σ p v input width n (fun i => coins i.succ) (fun i => check i.succ) q₁ c₁ h₁
    ((q', c', Fin.cases y ys), h')

theorem iterate_run (σ : Strategy) (input : Nat → Provider I Id) (hv : v ≠ p) (width : Nat) :
    ∀ (n : Nat) (request : Fin n → I p T) (coins : Fin n → I v Message) (reply : Fin n → T → Message → Option Message)
      (check : Fin n → Message → Message → Message → Option Message) (x : Dataflow.Batch State n Empty → Option Message)
      (h : Log),
    (Dataflow.iterateM (fun i => (round (request i) (coins i) width (reply i) (check i)).foldActions
        (fun op args => σ.record p input op ((List.ofFn args).mapM id)) (fun f => localResults f)
        (branch (fun op => op) select)) x).run h =
      let ((q, c, ys), h') := loopRun σ p v input width n coins check (x (.inl .question)) (x (.inl .claim)) h
      (Sum.elim (fun | .question => q | .claim => c) (fun z => ys z.1), h') := by
  intro n
  induction n with
  | zero =>
    intro request coins reply check x h
    refine Prod.ext (funext fun s => ?_) rfl
    rcases s with (_ | _) | ⟨i, _⟩
    · rfl
    · rfl
    · exact i.elim0
  | succ n ih =>
    intro request coins reply check x h
    simp only [Dataflow.iterateM, StateT.run_bind, round_run σ input hv, ih, StateT.run_pure]
    refine Prod.ext (funext fun s => ?_) rfl
    rcases s with (_ | _) | ⟨⟨_ | i, _⟩, _⟩ <;> rfl

/-- **The run of the loop** against any prover σ is `loopRun`. -/
theorem play_sumcheck (σ : Strategy) (input : Nat → Provider I Id) (hv : v ≠ p) (width : Nat) (n : Nat)
    (request : Fin n → I p T) (coins : Fin n → I v Message) (reply : Fin n → T → Message → Option Message)
    (check : Fin n → Message → Message → Message → Option Message) (x : Dataflow.Batch State n Empty → Option Message)
    (h : Log) :
    ((σ.play p input (sumcheck request coins width reply check) x).run h) =
      let ((q, c, ys), h') := loopRun σ p v input width n coins check (x (.inl .question)) (x (.inl .claim)) h
      (Sum.elim (fun | .question => q | .claim => c) (fun z => ys z.1), h') := by
  simp only [Strategy.play, interactFlow, sumcheck, Dataflow.scan, Dataflow.foldActions_loop, Dataflow.foldActions_ret,
    StateT.run_bind, Function.comp_id, iterate_run σ input hv, StateT.run_pure]
  rfl

end Constructions.FlockTyped
