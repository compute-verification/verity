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

/-- One round against the prover σ, from the log h with question q and claim c: the next question, the claim and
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

theorem loopRun_succ (σ : Strategy) (input : Nat → Provider I Id) (width n : Nat) (coins : Fin (n + 1) → I v Message)
    (check : Fin (n + 1) → Message → Message → Message → Option Message) (q c : Option Message) (h : Log) :
    loopRun σ p v input width (n + 1) coins check q c h =
      let a := roundRun σ p v input (coins 0) width (check 0) q c h
      let b := loopRun σ p v input width n (fun i => coins i.succ) (fun i => check i.succ) a.1.1 a.1.2.1 a.2
      ((b.1.1, b.1.2.1, Fin.cases a.1.2.2 b.1.2.2), b.2) := rfl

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

/-! ## What the prover is delivered -/

section delivered
variable {σ : Strategy} {input input' : Nat → Provider I Id} {width : Nat}

theorem delivered_other (hv : v ≠ p) (k : Nat) (args : Option (List Message)) (y : Option Message) :
    delivered p [.turn k v args y] = [] := by
  rcases args with _ | xs <;> simp [delivered, hv]

theorem delivered_round (hv : v ≠ p) (coins : I v Message) (check : Message → Message → Message → Option Message)
    (q c : Option Message) (h : Log) :
    delivered p (roundRun σ p v input coins width check q c h).2 =
      delivered p h ++ (q.map fun q => [[q]]).getD [] := by
  simp only [roundRun, Strategy.delivered_append, delivered_other hv, List.append_nil]
  rcases q with _ | q <;> simp [delivered]

theorem extends_loop : ∀ (n : Nat) (coins : Fin n → I v Message) (check : Fin n → Message → Message → Message → Option Message)
    (q c : Option Message) (h : Log), ∃ t, (loopRun σ p v input width n coins check q c h).2 = h ++ t
  | 0, _, _, _, _, h => ⟨[], (List.append_nil h).symm⟩
  | n + 1, coins, check, q, c, h => by
    obtain ⟨t, e⟩ := extends_loop n (fun i => coins i.succ)
      (fun i => check i.succ) (roundRun σ p v input (coins 0) width (check 0) q c h).1.1
      (roundRun σ p v input (coins 0) width (check 0) q c h).1.2.1 (roundRun σ p v input (coins 0) width (check 0) q c h).2
    obtain ⟨u, eu⟩ : ∃ u, (roundRun σ p v input (coins 0) width (check 0) q c h).2 = h ++ u :=
      ⟨_, by simp only [roundRun, List.append_assoc]; rfl⟩
    exact ⟨u ++ t, by rw [loopRun_succ]; exact e.trans (by rw [eu, List.append_assoc])⟩

/-- Once the question is missing, nothing more is asked or drawn: the rest of the run does not read the inputs. -/
theorem missing_loop : ∀ (n : Nat) (coins : Fin n → I v Message)
    (check : Fin n → Message → Message → Message → Option Message) (c : Option Message) (h : Log),
    loopRun σ p v input width n coins check none c h = loopRun σ p v input' width n coins check none c h
  | 0, _, _, _, _ => rfl
  | n + 1, coins, check, c, h => by
    have r : ∀ (input : Nat → Provider I Id) c, roundRun σ p v input (coins 0) width (check 0) none c h =
        ((none, none, none), h ++ [.turn (nextTurn h p) p none none] ++
          [.turn (nextTurn (h ++ [.turn (nextTurn h p) p none none]) v) v none none] ++
          [.turn (nextTurn (h ++ [.turn (nextTurn h p) p none none] ++
            [.turn (nextTurn (h ++ [.turn (nextTurn h p) p none none]) v) v none none]) v) v none none]) := by
      intro input c; rcases c with _ | c <;> rfl
    rw [loopRun_succ, loopRun_succ, r input c, r input' c]
    dsimp only
    rw [missing_loop n]

theorem respond_coin (coins : I v Message) (k : Nat) (same : input k coins = input' k coins) :
    (coinAction v coins width).respond (m := Id) (input k) = (coinAction v coins width).respond (input' k) := by
  funext xs
  simp only [Action.respond, coinAction, Action.ofFn, PrivateInput.respond]
  rw [same]

/-- The check reads no input. -/
theorem respond_check (check : Message → Message → Message → Option Message) (k : Nat) :
    (checkAction (I := I) v check).respond (m := Id) (input k) = (checkAction v check).respond (input' k) := rfl

/-- **Round i's reply and everything delivered to the prover through its (i+1)-th turn are fixed by the coins of
rounds before i**: two runs of one prover whose inputs answer those coins alike agree on them, whatever the coins of
round i and later. -/
theorem fixed_loop (hv : v ≠ p) : ∀ (n : Nat) (coins : Fin n → I v Message)
    (check : Fin n → Message → Message → Message → Option Message) (q c : Option Message) (h : Log) (i : Nat),
    (∀ k (j : Fin n), j.val < i → input k (coins j) = input' k (coins j)) →
    (∀ j : Fin n, j.val ≤ i →
      (loopRun σ p v input width n coins check q c h).1.2.2 j = (loopRun σ p v input' width n coins check q c h).1.2.2 j) ∧
    (delivered p (loopRun σ p v input width n coins check q c h).2).take ((delivered p h).length + i + 1) =
      (delivered p (loopRun σ p v input' width n coins check q c h).2).take ((delivered p h).length + i + 1)
  | 0, _, _, _, _, _, _, _ => ⟨fun j => j.elim0, rfl⟩
  | n + 1, coins, check, none, c, h, i, _ => by
    have same : loopRun σ p v input width (n + 1) coins check none c h =
        loopRun σ p v input' width (n + 1) coins check none c h := missing_loop _ _ _ _ _
    rw [same]
    exact ⟨fun _ _ => rfl, rfl⟩
  | n + 1, coins, check, some q, c, h, 0, _ => by
    have d₁ : delivered p (roundRun σ p v input (coins 0) width (check 0) (some q) c h).2 =
        delivered p h ++ [[q]] := delivered_round hv _ _ _ _ _
    have d₁' : delivered p (roundRun σ p v input' (coins 0) width (check 0) (some q) c h).2 =
        delivered p h ++ [[q]] := delivered_round hv _ _ _ _ _
    obtain ⟨t, e⟩ := extends_loop (σ := σ) (width := width) (input := input) n (fun i => coins i.succ)
      (fun i => check i.succ) (roundRun σ p v input (coins 0) width (check 0) (some q) c h).1.1
      (roundRun σ p v input (coins 0) width (check 0) (some q) c h).1.2.1
      (roundRun σ p v input (coins 0) width (check 0) (some q) c h).2
    obtain ⟨t', e'⟩ := extends_loop (σ := σ) (width := width) (input := input') n (fun i => coins i.succ)
      (fun i => check i.succ) (roundRun σ p v input' (coins 0) width (check 0) (some q) c h).1.1
      (roundRun σ p v input' (coins 0) width (check 0) (some q) c h).1.2.1
      (roundRun σ p v input' (coins 0) width (check 0) (some q) c h).2
    refine ⟨fun j hj => ?_, ?_⟩
    · have : j = 0 := Fin.ext (by rw [Fin.val_zero]; omega)
      subst this
      rfl
    · rw [loopRun_succ, loopRun_succ]
      dsimp only
      rw [e, e', Strategy.delivered_append, Strategy.delivered_append, d₁, d₁', Nat.add_zero,
        List.append_assoc, List.append_assoc, List.take_length_add_append, List.take_length_add_append]
      rfl
  | n + 1, coins, check, some q, c, h, i + 1, agree => by
    have first : roundRun σ p v input (coins 0) width (check 0) (some q) c h =
        roundRun σ p v input' (coins 0) width (check 0) (some q) c h := by
      simp only [roundRun, respond_coin (coins 0) _ (agree _ 0 (Nat.succ_pos i)), respond_check (input := input) (input' := input')]
    have d₁ : delivered p (roundRun σ p v input (coins 0) width (check 0) (some q) c h).2 = delivered p h ++ [[q]] :=
      delivered_round hv _ _ _ _ _
    obtain ⟨rest, deliv⟩ := fixed_loop hv n (fun j => coins j.succ) (fun j => check j.succ)
      (roundRun σ p v input (coins 0) width (check 0) (some q) c h).1.1
      (roundRun σ p v input (coins 0) width (check 0) (some q) c h).1.2.1
      (roundRun σ p v input (coins 0) width (check 0) (some q) c h).2 i
      (fun k j hj => agree k j.succ (by simp; omega))
    rw [d₁] at deliv
    simp only [loopRun]
    rw [← first]
    refine ⟨fun j hj => ?_, ?_⟩
    · cases j using Fin.cases with
      | zero => rfl
      | succ j => exact rest j (by simp at hj; omega)
    · simpa [Nat.add_assoc, Nat.add_comm 1] using deliv

theorem mapM_three {a b d : Option Message} {f : List Message → Option Message} (ok : ([a, b, d].mapM id).bind f ≠ none) :
    ∃ x y z, a = some x ∧ b = some y ∧ d = some z ∧ f [x, y, z] ≠ none := by
  rcases a with _ | x <;> rcases b with _ | y <;> rcases d with _ | z <;> simp_all [List.mapM_cons]

/-- A claim that comes out of a round came in to it. -/
theorem claim_missing : ∀ (n : Nat) (coins : Fin n → I v Message)
    (check : Fin n → Message → Message → Message → Option Message) (q : Option Message) (h : Log),
    (loopRun σ p v input width n coins check q none h).1.2.1 = none
  | 0, _, _, _, _ => rfl
  | n + 1, coins, check, q, h => by
    rw [loopRun_succ]
    exact claim_missing n _ _ _ _

/-- **A last claim means every round's reply came and was checked**: for any prover, if the run yields a claim, each
round's reply is a message on which that round's check yields a claim. -/
theorem replies_of_claim : ∀ (n : Nat) (coins : Fin n → I v Message)
    (check : Fin n → Message → Message → Message → Option Message) (q c : Option Message) (h : Log),
    (loopRun σ p v input width n coins check q c h).1.2.1 ≠ none →
      ∀ j, ∃ m c' r, (loopRun σ p v input width n coins check q c h).1.2.2 j = some m ∧ (check j c' m r).isSome
  | 0, _, _, _, _, _, _, j => j.elim0
  | n + 1, coins, check, q, c, h, ok, j => by
    rw [loopRun_succ] at ok ⊢
    dsimp only at ok ⊢
    have came : (roundRun σ p v input (coins 0) width (check 0) q c h).1.2.1 ≠ none := fun no => ok (by
      rw [show (roundRun σ p v input (coins 0) width (check 0) q c h).1.2.1 = none from no]
      exact claim_missing _ _ _ _ _)
    cases j using Fin.cases with
    | zero =>
      obtain ⟨c', m, r', -, hm, -, hz⟩ := mapM_three came
      exact ⟨m, c', r', hm, Option.isSome_iff_ne_none.mpr hz⟩
    | succ j => exact replies_of_claim n _ _ _ _ _ ok j

end delivered

end Constructions.FlockTyped

/-! ## The graph's behaviour, for any prover -/

namespace Constructions.FlockTyped
open Verity Rounds Rounds.Execution
variable {I : Inputs} {p v : Party} {T E A : Type} {n : Nat}

/-- **The empty loop**: with no rounds the question and the claim come back unchanged and nothing is sent. -/
theorem sumcheck_empty (σ : Strategy) (input : Nat → Provider I Id) (hv : v ≠ p) (width : Nat)
    (request : Fin 0 → I p T) (coins : Fin 0 → I v Message) (reply : Fin 0 → T → Message → Option Message)
    (check : Fin 0 → Message → Message → Message → Option Message) (x : Dataflow.Batch State 0 Empty → Option Message) :
    let run := (σ.play p input (sumcheck request coins width reply check) x).run []
    run.1 (.inl .question) = x (.inl .question) ∧ run.1 (.inl .claim) = x (.inl .claim) ∧ run.2 = [] := by
  simp only [play_sumcheck σ input hv]
  exact ⟨rfl, rfl, rfl⟩

/-- **Timing.** For any prover σ, round i's reply is σ on what was delivered to it through its (i+1)-th turn (Core's
`Strategy.answers_reply`), and those deliveries, with every reply of rounds up to i, are the same in any two runs whose
inputs answer the coins of the rounds before i alike: no coin of round i or later reaches them. -/
theorem sumcheck_fixed (σ : Strategy) (input input' : Nat → Provider I Id) (hv : v ≠ p) (width : Nat)
    (request : Fin n → I p T) (coins : Fin n → I v Message) (reply : Fin n → T → Message → Option Message)
    (check : Fin n → Message → Message → Message → Option Message) (x : Dataflow.Batch State n Empty → Option Message)
    (i : Nat) (agree : ∀ k (j : Fin n), j.val < i → input k (coins j) = input' k (coins j)) :
    let g := sumcheck request coins width reply check
    (∀ j : Fin n, j.val ≤ i →
      ((σ.play p input g x).run []).1 (.inr (j, ())) = ((σ.play p input' g x).run []).1 (.inr (j, ()))) ∧
    (delivered p ((σ.play p input g x).run []).2).take (i + 1) =
      (delivered p ((σ.play p input' g x).run []).2).take (i + 1) ∧
    (σ.answers p input g x).reply i = (σ.answers p input' g x).reply i := by
  intro g
  have same := fixed_loop (σ := σ) (input := input) (input' := input') (width := width) hv n coins check
    (x (.inl .question)) (x (.inl .claim)) [] i agree
  simp only [delivered, List.filterMap_nil, List.length_nil, Nat.zero_add] at same
  have deliv : (delivered p ((σ.play p input g x).run []).2).take (i + 1) =
      (delivered p ((σ.play p input' g x).run []).2).take (i + 1) := by
    simp only [g, play_sumcheck σ _ hv]
    exact same.2
  refine ⟨fun j hj => ?_, deliv, ?_⟩
  · simp only [g, play_sumcheck σ _ hv]
    exact same.1 j hj
  · rw [Strategy.answers_reply, Strategy.answers_reply, deliv]

/-- **A malformed or missing reply ends the loop without a claim**, for any prover: if round j's reply is missing, or
is a message that does not decode as a pair, the run yields no claim. -/
theorem loop_refused (σ : Strategy) (input : Nat → Provider I Id) (hv : v ≠ p) (coin : Codec E) (width : Nat)
    (pair : Codec (E × E)) (claim : Codec A) (request : Fin n → I p T) (coins : Fin n → I v Message)
    (answer : Fin n → T → List E → Option (E × E)) (next : Fin n → A → E × E → E → A)
    (x : Dataflow.Batch State n Empty → Option Message) (j : Fin n)
    (bad : ∀ m, ((σ.play p input (loop coin width pair claim request coins answer next) x).run []).1 (.inr (j, ())) =
      some m → pair.decode m = none) :
    ((σ.play p input (loop coin width pair claim request coins answer next) x).run []).1 (.inl .claim) = none := by
  simp only [loop, play_sumcheck σ input hv] at bad ⊢
  apply Classical.byContradiction
  intro ok
  obtain ⟨m, c', r, at_, some⟩ := replies_of_claim (σ := σ) (input := input) _ _ _ _ _ _ ok j
  have no := bad m at_
  simp [no] at some

end Constructions.FlockTyped
