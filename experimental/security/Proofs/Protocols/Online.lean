module

public import security.Proofs.Protocols.Preservation
public import security.Proofs.Protocols.Transfer

/-! From ordinary outer soundness to a legal inner prover. This is a
    sufficient construction for preserving soundness. It makes no claim
    about extracting a witness for the original public instance. -/

@[expose] public section
set_option autoImplicit false
namespace Rounds.Recursion.Online
open Verity Verity.Security Normalized Evidence
variable {I : Inputs} {p v : Party} {n k i : Nat}
    {ss : List (Slot I p v)} {commit : Commit} {decode : Decoder} {send reply : Strategy}
    {pub plain ds ms ws : List Message} {rs : Tape}

private theorem head_eq {x y : Message} {tail : List Message}
    (ran : fill reply ss (plain ++ [x]) rs rs = some (plain ++ y :: tail)) : x = y := by
  have h := extends_input reply ran
  obtain ⟨more,eq⟩ := h
  simp only [List.append_assoc,List.singleton_append,List.append_cancel_left_eq,
    List.cons.injEq] at eq
  exact eq.1

private theorem playback
    (policy : ∀ past, reply (plain ++ past) = next send decode ss k pub past)
    (sent : fill send ss pub rs rs = some (pub ++ ds))
    (opened : restore (fun s : Slot I p v => s.challenge?.isSome) (fun _ => true)
      commit ss i k ds ws = some ms) :
    Agrees decode ss k pub ds ms ↔ fill reply ss plain rs rs = some (plain ++ ms) := by
  induction ss generalizing rs plain pub ds ws ms i k with
  | nil =>
    simp [restore] at opened
    obtain ⟨⟨rfl,_⟩,rfl⟩ := opened
    simp [Agrees,fill]
  | cons slot ss ih =>
    cases slot with
    | challenge =>
      cases rs with
      | nil => contradiction
      | cons c rs =>
        cases ds with
        | nil => simp [restore] at opened
        | cons d ds =>
          simp [restore,Slot.challenge?] at opened
          obtain ⟨ms,rest,rfl⟩ := opened
          simp only [fill,ite_self] at sent ⊢
          obtain rfl := head_eq sent
          simp only [Agrees,true_and]
          have step := ih (pub := pub ++ [c]) (plain := plain ++ [c])
            (fun past => by simpa [next] using policy (c :: past))
            (by simpa using sent) rest
          simpa using step
    | reply =>
      cases ds with
      | nil => simp [restore] at opened
      | cons d ds =>
        match ws with
        | [] | [_] => simp [restore,Slot.challenge?] at opened
        | x :: r :: ws =>
          simp [restore,Slot.challenge?] at opened
          obtain ⟨_,ms,rest,rfl⟩ := opened
          cases eq : send pub with
          | none => simp [fill,eq] at sent
          | some y =>
            simp only [fill,eq,Option.bind_some] at sent
            obtain rfl := head_eq sent
            have step := ih (plain := plain ++ [x]) (pub := pub ++ [y])
              (fun past => by simpa [next,eq] using policy (x :: past))
              (by simpa using sent) rest
            have first : reply plain = decode pub k y := by simpa [next,eq] using policy []
            rw [Agrees,step,fill,first]
            cases ans : decode pub k y with
            | none => simp
            | some z =>
              simp only [Option.bind_some,Option.some.injEq]
              constructor
              · rintro ⟨rfl,yes⟩
                simpa using yes
              · intro yes
                obtain rfl := head_eq yes
                exact ⟨rfl,by simpa using yes⟩

/-- Exact criterion for replaying this opening with this decoder. -/
theorem reduce_iff (sent : fill send ss pub rs rs = some (pub ++ ds))
    (opened : restore (fun s : Slot I p v => s.challenge?.isSome) (fun _ => true)
      commit ss i 0 ds ws = some ms) :
    fill (reduce send decode ss pub) ss pub rs rs = some (pub ++ ms) ↔
      Agrees decode ss 0 pub ds ms :=
  (playback (fun past => by simp [reduce]) sent opened).symm

/-- Information-theoretic binding is exactly the existence of a decoder
    that works for *all* openings. There is no efficiency assertion. -/
theorem binding_iff :
    (∀ j, Commitment.Binding (fun d x => ∃ r, commit j x r = d)) ↔
      ∃ read : Nat → Message → Option Message, ∀ j x r,
        read j (commit j x r) = some x := by
  constructor
  · intro bind
    have factors := factors_iff (fun _ : Nat × Message × Message => True)
      (fun w => (w.1,commit w.1 w.2.1 w.2.2)) (fun w => w.2.1)
    obtain ⟨post,ok⟩ := factors.mpr (by
      rintro ⟨j,x,r⟩ ⟨i,y,b⟩ _ _ h
      obtain ⟨rfl,eq⟩ := Prod.mk.inj h
      exact bind j _ _ _ ⟨r,eq⟩ ⟨b,rfl⟩)
    exact ⟨fun j d => post (j,d),fun j x r => ok (j,x,r) trivial⟩
  · rintro ⟨read,ok⟩ j _ x y ⟨r,rfl⟩ ⟨b,eq⟩
    exact Option.some.inj ((ok j x r).symm.trans
      ((congrArg (read j) eq.symm).trans (ok j y b)))

theorem agrees_of_decoder
    (correct : ∀ history j x r, decode history j (commit j x r) = some x)
    (opened : restore (fun s : Slot I p v => s.challenge?.isSome) (fun _ => true)
      commit ss i k ds ws = some ms) : Agrees decode ss k pub ds ms := by
  induction ss generalizing pub i k ds ws ms with
  | nil =>
    simp [restore] at opened
    obtain ⟨⟨rfl,_⟩,rfl⟩ := opened
    trivial
  | cons slot ss ih =>
    cases ds with
    | nil => cases slot <;> simp [restore,Slot.challenge?] at opened
    | cons d ds =>
      cases slot with
      | challenge =>
        simp [restore,Slot.challenge?] at opened
        obtain ⟨ms,rest,rfl⟩ := opened
        exact ⟨rfl,ih rest⟩
      | reply =>
        match ws with
        | [] | [_] => simp [restore,Slot.challenge?] at opened
        | x :: r :: ws =>
          simp [restore,Slot.challenge?] at opened
          obtain ⟨rfl,ms,rest,rfl⟩ := opened
          exact ⟨correct _ _ _ _,ih rest⟩

variable {source : Protocol I (Fin n) Unit (.publicCoin p v)} {key : Nat → I p Message}
    {a : Protocol.Concealed I p v n} {outer : Protocol.Outer I} {g : Protocol I (Fin n) Unit}
    {inputs : Fin n → Message} {answers : Execution.Answers I}

/-- Ordinary soundness of the outer proof gives existence. Simultaneous
    decodability of its openings turns existence into online replies. -/
theorem selected_of_opened
    (concealed : (Normalize.schedule source).conceal key commit = .ok a)
    (built : a.recurse outer = .ok g)
    (correct : ∀ history j x r, decode history j (commit j x r) = some x)
    (ok : Opened a answers inputs) :
    Selected (Normalize.schedule source) commit decode inputs (statement a answers inputs) := by
  obtain ⟨ds,ws,ms,read,rest,valid⟩ := ok.transcript concealed built
  refine ⟨ds,ws,ms,?_,rest,valid,agrees_of_decoder correct rest⟩
  rw [Slots.statement_eq concealed built]
  simp only [read,Option.map_some]

/-- The inner verifier reads active messages only. The auxiliary tape is
    fixed before the experiment. Include both its size and the cost of
    replaying the commitment strategy in the admissibility predicate. -/
def wins (source : Protocol I (Fin n) Unit (.publicCoin p v)) (inputs : Fin n → Message)
    (prover : Strategy × Tape) (challenges : Tape) :=
  let b := Normalize.schedule source
  ∃ xs, fill prover.1 b.slots (List.ofFn inputs) challenges prover.2 = some xs ∧
    (Normalize.replay source inputs).run (b.project xs) = some ((fun _ => [true]),[])

/-- Compare scores using one source strategy on all challenge tapes.
    Only surviving statements must be generated by the online sender.
    Neither the masks nor an outer witness need to be computed by it. -/
theorem compare (source : Protocol I (Fin n) Unit (.publicCoin p v)) (inputs : Fin n → Message)
    (samples : Nat → List Message) (available : ∀ w, samples w ≠ [])
    (send : Strategy) (decode : Decoder) (commit : Commit)
    (passes : Tape → Prop) (δ : Nat) :
    let b := Normalize.schedule source
    let ts := tapes samples b.slots
    let reply := reduce send decode b.slots (List.ofFn inputs)
    Transfers ts δ passes (fun rs => Selected b commit decode inputs
      (fill send b.slots (List.ofFn inputs) rs rs)) →
    ∃ aux ∈ ts, hits ts passes ≤ hits ts (wins source inputs (reply,aux)) + δ := by
  intro b ts reply transfer
  obtain ⟨aux,mem,le⟩ := Normalized.simulate_padded samples reply source (List.ofFn inputs)
    List.length_ofFn available (fun _ => True)
  have empty : (fun i : Fin n => (List.ofFn inputs)[i.val]?.getD []) = inputs := by
    funext i
    simp
  rw [empty] at le
  simp only [and_true] at le
  refine ⟨aux,mem,Nat.le_trans (hits.split ts ?_) (Nat.add_le_add le transfer)⟩
  intro rs yes
  by_cases chosen : Selected b commit decode inputs (fill send b.slots (List.ofFn inputs) rs rs)
  · obtain ⟨ds,ws,ms,sent,rest,ok,agree⟩ := chosen
    exact .inl ⟨_,(reduce_iff sent rest).mpr agree,b.canonical_of_decide _ ok,ok⟩
  · exact .inr ⟨yes,chosen⟩

variable {Q : Type}

/-- The local sufficient condition. Each prover q has one commitment
    strategy and one decoder. The error budget permits losing statements
    that cannot be opened consistently. A construction chooses its own
    legal inner prover class. -/
theorem preserves (source : Protocol I (Fin n) Unit (.publicCoin p v)) (inputs : Fin n → Message)
    (samples : Nat → List Message) (available : ∀ w, samples w ≠ [])
    (legal : Strategy × Tape → Prop) (passes : Q → Tape → Prop) (commit : Commit)
    (δ : Nat) :
    let b := Normalize.schedule source
    let ts := tapes samples b.slots
    (∀ q, ∃ send decode,
      (∀ aux ∈ ts, legal (reduce send decode b.slots (List.ofFn inputs),aux)) ∧
      Transfers ts δ (passes q) (fun rs => Selected b commit decode inputs
        (fill send b.slots (List.ofFn inputs) rs rs))) →
    Preserves (fun p : Subtype legal => hits ts (wins source inputs p.val))
      (fun q => hits ts (passes q)) δ := by
  intro b ts admissible
  apply Preserves.of_comparison
  intro q
  obtain ⟨send,decode,ok,selected⟩ := admissible q
  obtain ⟨aux,mem,le⟩ := compare source inputs samples available send decode commit _ _ selected
  exact ⟨⟨_,ok aux mem⟩,le⟩

/-- One way to discharge the local condition on Core's actual statement.
    Fix all other tapes. The causal sender must match the real statement
    on the issued challenges whenever the outer guarantee applies. -/
theorem preserves_of_decoder
    (concealed : (Normalize.schedule source).conceal key commit = .ok a)
    (built : a.recurse outer = .ok g) (inputs : Fin n → Message)
    (samples : Nat → List Message) (available : ∀ w, samples w ≠ [])
    (legal : Strategy × Tape → Prop) (passes : Q → Tape → Prop) (δ : Nat)
    (play : Q → Tape → Execution.Answers I) (send : Q → Strategy)
    (correct : ∀ history j x r, decode history j (commit j x r) = some x) :
    let b := Normalize.schedule source
    let ts := tapes samples b.slots
    (∀ q aux, aux ∈ ts → legal (reduce (send q) decode b.slots (List.ofFn inputs),aux)) →
    (∀ q rs, rs ∈ ts → passes q rs → Opened a (play q rs) inputs →
      fill (send q) b.slots (List.ofFn inputs) rs rs = statement a (play q rs) inputs) →
    (∀ q, Transfers ts δ (passes q) (fun rs => Opened a (play q rs) inputs)) →
    Preserves (fun p : Subtype legal => hits ts (wins source inputs p.val))
      (fun q => hits ts (passes q)) δ := by
  intro b ts feasible causal sound
  apply preserves source inputs samples available legal passes commit δ
  intro q
  refine ⟨send q,decode,feasible q,(sound q).map ?_⟩
  intro rs mem yes ok
  rw [causal q rs mem yes ok]
  exact selected_of_opened concealed built correct ok

/-- With unrestricted source strategies, perfect binding suffices.
    Use the actual routed verifier decision, including its final action.
    No knowledge extractor is assumed for either protocol. -/
theorem preserves_of_binding
    (concealed : (Normalize.schedule source).conceal key commit = .ok a)
    (built : a.recurse outer = .ok g) (inputs : Fin n → Message)
    (samples : Nat → List Message) (available : ∀ w, samples w ≠ [])
    (binding : ∀ j, Commitment.Binding (fun d x => ∃ r, commit j x r = d))
    (play : Q → Tape → Execution.Answers I) (send : Q → Strategy) (δ : Nat) :
    let b := Normalize.schedule source
    let ts := tapes samples b.slots
    let passes := fun q rs =>
      let result := (Execution.play (play q rs) g (some ∘ inputs)).run []
      Verity.Properties.decision p v result.1 result.2 = some true
    (∀ q rs, rs ∈ ts → passes q rs → Opened a (play q rs) inputs →
      fill (send q) b.slots (List.ofFn inputs) rs rs = statement a (play q rs) inputs) →
    (∀ q, Transfers ts δ (passes q) (fun rs => Opened a (play q rs) inputs)) →
    Preserves (fun prover => hits ts (wins source inputs prover))
      (fun q => hits ts (passes q)) δ := by
  intro b ts passes causal sound
  obtain ⟨read,ok⟩ := binding_iff.mp binding
  have compareScores := preserves_of_decoder (decode := fun _ => read)
    concealed built inputs samples available (fun _ => True) passes δ play send
    (fun _ => ok) (fun _ _ _ => trivial) causal sound
  exact fun bound inner => compareScores bound (fun p => inner p.val)

end Rounds.Recursion.Online
