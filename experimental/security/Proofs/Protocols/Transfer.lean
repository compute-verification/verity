module

public import security.Proofs.Protocols.Routing
public import security.Definitions.Protocols.Commitment
public import security.Proofs.Period

/-! Transfer guarantees on the original runs. A different prover with
    the same distribution of messages need not do the same work. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Security
namespace Transfers
variable {W : Type} {runs : List W} {δ ε : Nat} {A B C : W → Prop}

/-- The exception count is the least additive price of preserving every
    joint failure bound. The single test outside B witnesses necessity. -/
theorem iff_events :
    Transfers runs δ A B ↔ ∀ bad : W → Prop,
      hits runs (fun w => A w ∧ bad w) ≤ hits runs (fun w => B w ∧ bad w) + δ := by
  constructor
  · intro h bad
    refine Nat.le_trans (hits.split runs ?_) (Nat.add_le_add (Nat.le_refl _) h)
    rintro w ⟨a,f⟩
    by_cases b : B w
    · exact .inl ⟨b,f⟩
    · exact .inr ⟨a,b⟩
  · intro h
    specialize h (fun w => ¬ B w)
    have empty : hits runs (fun w => B w ∧ ¬ B w) = 0 := by simp [hits]
    rw [empty,Nat.zero_add] at h
    exact h

theorem of_imp (h : ∀ w ∈ runs, A w → B w) : Transfers runs 0 A B := by
  unfold Transfers
  rw [hits.restrict]
  have no (w) : ¬ (w ∈ runs ∧ A w ∧ ¬ B w) :=
    fun t => t.2.2 (h w t.1 t.2.1)
  simp [hits,no]

theorem trans (ab : Transfers runs δ A B) (bc : Transfers runs ε B C) :
    Transfers runs (δ + ε) A C := by
  rw [Nat.add_comm]
  exact Nat.le_trans (iff_events.mp ab (fun w => ¬ C w)) (Nat.add_le_add_right bc _)

theorem map (ab : Transfers runs δ A B) (h : ∀ w ∈ runs, A w → B w → C w) :
    Transfers runs δ A C := by
  unfold Transfers at *
  rw [hits.restrict] at *
  exact Nat.le_trans (hits.mono runs
    (fun w t => ⟨t.1,t.2.1,fun b => t.2.2 (h w t.1 t.2.1 b)⟩)) ab

/-- Keep the original trace, including a missing replay. -/
theorem sound {T : Type} {actual : W → T} {failure : T → Prop}
    (ab : Transfers runs δ A B)
    (inner : Sound B actual failure (fun event => hits runs event ≤ ε)) :
    Sound A actual failure (fun event => hits runs event ≤ δ + ε) := by
  rw [Nat.add_comm]
  exact Nat.le_trans (iff_events.mp ab (failure ∘ actual)) (Nat.add_le_add_right inner _)

/-- A guarantee about a whole family can use the common surviving runs.
    It may depend jointly on them and need not be monotone. -/
theorem family {k : Nat} {result : Prop} (ab : Transfers runs δ A B)
    (many : k + δ < hits runs A)
    (use : ∀ E : W → Prop, (∀ w, E w → w ∈ runs ∧ A w ∧ B w) →
      k < hits runs E → result) : result := by
  let E := fun w => w ∈ runs ∧ A w ∧ B w
  apply use E (fun _ h => h)
  have le : hits runs A ≤ hits runs E + δ := by
    rw [hits.restrict runs A]
    refine Nat.le_trans (hits.split runs ?_) (Nat.add_le_add (Nat.le_refl _) ab)
    rintro w ⟨mem,a⟩
    by_cases b : B w
    · exact .inl ⟨mem,a,b⟩
    · exact .inr ⟨a,b⟩
  omega

end Transfers

/-- A response can be reconstructed from an actual observation exactly
    when it is constant on each surviving observation class. The function
    here need not be efficient. Use this for information-theoretic bounds
    against arbitrary postprocessing, never as an efficient extractor. -/
theorem factors_iff {W O Y : Type} (E : W → Prop) (obs : W → O) (value : W → Y) :
    (∃ post : O → Option Y, ∀ w, E w → post (obs w) = some (value w)) ↔
    ∀ u v, E u → E v → obs u = obs v → value u = value v := by
  classical
  constructor
  · rintro ⟨post,h⟩ u v a b eq
    exact Option.some.inj ((h u a).symm.trans ((congrArg post eq).trans (h v b)))
  · intro same
    let post := fun o => if h : ∃ v, E v ∧ obs v = o then some (value h.choose) else none
    refine ⟨post,fun w hw => ?_⟩
    have h : ∃ v, E v ∧ obs v = obs w := ⟨w,hw,rfl⟩
    simp only [post,dite_eq_left h]
    exact congrArg some (same _ _ h.choose_spec.1 hw h.choose_spec.2)

end Verity.Security

namespace Rounds.Recursion.Evidence
open Verity Verity.Security Normalized
variable {I : Inputs} {p v : Party} {n k : Nat} {commit : Commit}
  {slots : List (Slot I p v)} {log : Log}

theorem aligned_of_binding
    (binding : ∀ j, Commitment.Binding (fun d x => ∃ r, commit j x r = d))
    (actual : Sourced commit slots k log) : Aligned commit slots k log := by
  induction slots generalizing k log with
  | nil => trivial
  | cons slot ss ih =>
    unfold Sourced at actual
    cases slot with
    | challenge =>
      cases log <;> try contradiction
      rename_i e _
      cases e <;> try contradiction
      exact ih actual
    | reply =>
      match log with
      | .turn .. :: .turn .. :: .turn .. :: log =>
        rw [ForCommits] at actual
        refine And.intro ?_ (ih actual.2)
        intro d hd x r eq
        obtain ⟨y,b,m,_,opening⟩ := actual.1 d hd
        rw [binding k d y x ⟨b,opening⟩ ⟨r,eq⟩] at m
        exact m
      | [] | [.turn ..] | [.turn ..,.turn ..] | .choice .. :: _
      | .turn .. :: .choice .. :: _ | .turn .. :: .turn .. :: .choice .. :: _ => contradiction

private theorem restore_raw {ds ws xs : List Message} {i : Nat}
    (agree : Aligned commit slots k log) (read : messages .sealed slots log = some ds)
    (opened : restore (fun s : Slot I p v => s.challenge?.isSome) (fun _ => true)
      commit slots i k ds ws = some xs) :
    messages .raw slots log = some xs := by
  induction slots generalizing k log i ds ws xs with
  | nil =>
    cases read
    simp [restore] at opened
    rw [opened.2]; rfl
  | cons slot ss ih =>
    unfold Aligned at agree
    cases slot with
    | challenge =>
      cases log <;> try contradiction
      rename_i e _
      cases e <;> try contradiction
      simp [messages,Option.bind_eq_some_iff] at read
      obtain ⟨m,eq,ms,tail,rfl⟩ := read
      simp [restore,Slot.challenge?] at opened
      obtain ⟨ys,rest,rfl⟩ := opened
      simp [messages,eq,ih agree tail rest]
    | reply =>
      match log with
      | .turn .. :: .turn .. :: .turn .. :: log =>
        rw [ForCommits] at agree
        simp [messages,Option.bind_eq_some_iff] at read
        obtain ⟨d,eq,ds,tail,rfl⟩ := read
        match ws with
        | [] | [_] => simp [restore,Slot.challenge?] at opened
        | x :: r :: ws =>
          simp [restore,Slot.challenge?] at opened
          obtain ⟨good,ys,rest,rfl⟩ := opened
          simp [messages,agree.1 d eq x r good,ih agree.2 tail rest]
      | [] | [.turn ..] | [.turn ..,.turn ..] | .choice .. :: _
      | .turn .. :: .choice .. :: _ | .turn .. :: .turn .. :: .choice .. :: _ => contradiction

variable {source : Protocol (Port I p v) (Fin n) Unit} {inputs : Fin n → Message}
    {a : Protocol.Concealed I p v n} {key : Nat → I p Message}
    {outer : Protocol.Outer I} {g : Protocol (Local I) (Fin n) Unit}

/-- What recursion always recovers on a sound run. There need be no
    physical wire holding ms. In particular a construction may reason
    directly about the sealed observations ds. -/
theorem Opened.transcript
    (concealed : (Normalize.schedule source).conceal key commit = .ok a)
    (built : a.recurse outer = .ok g) {answers : Execution.Answers I}
    (ok : Opened a answers inputs) :
    let h := ((Execution.play answers g (some ∘ inputs)).run []).2
    ∃ ds w ms, messages .sealed (Normalize.schedule source).slots h = some ds ∧
      restore (fun s : Slot I p v => s.challenge?.isSome) (fun _ => true)
        commit (Normalize.schedule source).slots n 0 ds w = some ms ∧
      (Normalize.schedule source).decide (List.ofFn inputs ++ ms) = true := by
  intro h
  obtain ⟨s,w,pub,check⟩ := ok
  rw [Slots.statement_eq concealed built] at pub
  obtain ⟨ds,read,rfl⟩ := Option.map_eq_some_iff.mp pub
  rw [check_graph concealed,Option.any_eq_true] at check
  obtain ⟨xs,opened,valid⟩ := check
  have len : (List.ofFn inputs).length = n := List.length_ofFn
  simp only [Normalized.openTranscript,← len,List.take_left,List.drop_left] at opened
  simp [guard,Option.bind_eq_some_iff] at opened
  obtain ⟨ms,rest,rfl⟩ := opened
  exact ⟨ds,w,ms,read,rest,valid⟩

/-- At this interface the extractor need only establish that the actual
    public statement has a checked opening. The alignment condition is
    what connects *that* opening back to the prover's earlier actions. -/
theorem accepted_of_opened
    (built : recurse key commit outer source = .ok g) {answers : Execution.Answers I}
    (ok : ∃ a, (Normalize.schedule source).conceal key commit = .ok a ∧ Opened a answers inputs) :
    let h := ((Execution.play answers g (some ∘ inputs)).run []).2
    Aligned commit (Normalize.schedule source).slots 0 h → Accepted (Normalize.schedule source) inputs h := by
  intro h agree
  obtain ⟨a,concealed,opened⟩ := ok
  unfold recurse at built
  rw [concealed] at built
  obtain ⟨ds,w,ms,read,rest,valid⟩ := opened.transcript concealed (g := g) (outer := outer) built
  exact ⟨ms,restore_raw agree read rest,valid⟩

theorem Accepted.replay (ok : Accepted (Normalize.schedule source) inputs log) :
    ∃ ms, messages .raw (Normalize.schedule source).slots log = some ms ∧
      (Normalize.replay source inputs).run ((Normalize.schedule source).project (List.ofFn inputs ++ ms)) =
        some ((fun _ => [true]),[]) := by
  obtain ⟨ms,read,good⟩ := ok
  have replay := Normalize.erase source _ ((Normalize.schedule source).canonical_of_decide _ good) good
  have fix : (fun i : Fin n => (List.ofFn inputs ++ ms)[i.val]?.getD []) = inputs := by
    funext i
    simp [List.getElem?_append_left,i.isLt]
  rw [fix] at replay
  exact ⟨ms,read,replay⟩

/-- No resampling. The two exceptional events are charged on the very
    same original runs, including aborts. Public parameters may vary by
    run, e.g. a fresh ideal oracle. A can include a surrounding verdict. -/
theorem transfer_recurse {W : Type} {runs : List W} {δ ε : Nat} {A : W → Prop}
    {source : W → Protocol (Port I p v) (Fin n) Unit} {inputs : W → Fin n → Message}
    {g : W → Protocol (Local I) (Fin n) Unit}
    {answers : W → Execution.Answers I} {key : W → Nat → I p Message}
    {commit : W → Commit} {outer : W → Protocol.Outer I}
    (built : ∀ w, recurse (key w) (commit w) (outer w) (source w) = .ok (g w))
    (sound : Transfers runs δ A (fun w => ∃ a,
      (Normalize.schedule (source w)).conceal (key w) (commit w) = .ok a ∧ Opened a (answers w) (inputs w))) :
    let log := fun w => ((Execution.play (answers w) (g w) (some ∘ inputs w)).run []).2
    Transfers runs ε A (fun w => Aligned (commit w) (Normalize.schedule (source w)).slots 0 (log w)) →
    Transfers runs (δ + ε) A (fun w => Accepted (Normalize.schedule (source w)) (inputs w) (log w)) := by
  intro log aligned
  refine Nat.le_trans (hits.split runs ?_) (Nat.add_le_add sound aligned)
  rintro w ⟨yes,bad⟩
  by_cases ok : ∃ a, (Normalize.schedule (source w)).conceal (key w) (commit w) = .ok a ∧
      Opened a (answers w) (inputs w)
  · exact .inr ⟨yes,fun h => bad (accepted_of_opened (built w) ok h)⟩
  · exact .inl ⟨yes,ok⟩

open Verity.Properties

/-- The construction's assumption refers to the actual computation of
    the fixed program on the *recursive* execution. A missing program replay
    does not witness any enforcement set. -/
theorem sound_actual {W : Type} {runs : List W} {δ ε η : Nat}
    {Op : Nat → Type} {z : Nat} (eval : ∀ {m}, Op m → Bits m → Bool)
    (P : Program Op z) (trial : W → RunInputs I z) (target : Computation Op → Prop)
    {source : Protocol (Port I p v) (Fin 0) Unit} {g : Protocol (Local I) (Fin 0) Unit}
    (built : recurse key commit outer source = .ok g) :
    let result := fun w => Verity.Properties.observe eval g p v P (trial w)
    let pass := fun w => (result w).verdict = some true
    let actual := fun w => (result w).actual
    let failure := fun c => ¬ witnessed target c
    let log := fun w => ((trial w).run p g).2
    Transfers runs δ pass (fun w => ∃ a, (Normalize.schedule source).conceal key commit = .ok a ∧
      Opened a ((trial w).answers p) Fin.elim0) →
    Transfers runs ε pass (fun w => Aligned commit (Normalize.schedule source).slots 0 (log w)) →
    Sound (fun w => Accepted (Normalize.schedule source) Fin.elim0 (log w)) actual failure
      (fun event => hits runs event ≤ η) →
    Sound pass actual failure (fun event => hits runs event ≤ δ + ε + η) := by
  intro result pass actual failure log proof aligned inner
  have empty : (some ∘ (Fin.elim0 : Fin 0 → Message)) = Fin.elim0 := by
    funext i; exact Fin.elim0 i
  have h := transfer_recurse (source := fun _ : W => source)
    (inputs := fun _ => Fin.elim0) (g := fun _ => g) (commit := fun _ => commit)
    (key := fun _ => key) (outer := fun _ => outer) (answers := fun w => (trial w).answers p)
    (ε := ε) (fun _ => built) proof
  simp only [empty] at h
  exact (h aligned).sound inner

end Rounds.Recursion.Evidence
