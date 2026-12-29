import security.Properties.Schedule
import security.Proofs.Protocols.Privacy
import security.Proofs.Protocols.Conceal

set_option autoImplicit false
namespace Rounds.Recursion
open Verity.Security

namespace Schedule

variable {commit : Commit} {coins : List Message} {δ : Nat}
    {single : (Message → Bool) → Prop} {early : (PrefixView → Bool) → Prop}

/-- Replace future sends first. The current replacement thus needs only
    ordinary hiding of two equal-width messages under one fresh draw. -/
theorem hidden
    {d : Nat} {tree : Schedule} {real : Tape → PrefixView}
    (wire : Follows commit coins d tree real)
    (closed : Hiding commit coins δ single early d tree) :
    Close early (loss coins δ d)
      ((tapes coins d).map real) ((tapes coins d).map (sample commit tree)) := by
  induction d generalizing tree real <;> cases tree
  case zero.send => contradiction
  case succ.send d ih k w next =>
    rw [Follows] at wire
    obtain ⟨m,rfl,wire⟩ := wire
    rw [Hiding] at closed
    have tail := Close.average (fun r mem => ih (wire r mem) (closed.2.2 _))
    have head := Close.continueWith (tests := early) (tapes coins d)
      (fun c => sample commit (next c)) (closed.1 m rfl) closed.2.1
    simp only [List.flatMap_map] at head
    rw [loss,tapes]
    simp only [List.map_flatMap,List.map_map,Function.comp_def,sample]
    exact tail.trans head
  all_goals
    rename_i h
    rw [List.map_congr_left (g := sample commit (.stop h)) (fun rs mem => by
      rw [Follows] at wire
      exact (wire rs mem).trans (by cases rs <;> rfl))]
    simp [Close]

/-- In probability units the loss is at most d times the single-send
    advantage. Cross-multiplication also covers depth zero. -/
theorem loss_eq (coins : List Message) (δ d : Nat) :
    coins.length * loss coins δ d = (tapes coins d).length * (d * δ) := by
  induction d with
  | zero => simp [loss]
  | succ d ih =>
    rw [loss,Nat.mul_add,ih,tapes,List.length_flatMap]
    simp only [List.length_map,List.map_const',List.sum_replicate_nat,
      Nat.succ_mul,Nat.mul_add,Nat.mul_assoc]

end Schedule

open Schedule
variable {I : Inputs} {p v : Party} {n : Nat}
    {source : Interaction I p v (Fin n) Unit} {key : Nat → I p Message}
    {commit : Commit} {a : Graph.Concealed I p v n}

/-- A canonical opening of the delivered statement plus perfect source
    completeness suffices. The verifier may choose every challenge. -/
theorem ready_of_replay (built : (normalize source).conceal key commit = .ok a)
    {state : Prefix a} {s w xs : List Message}
    (pub : (prefixView a state).2 = some s)
    (priv : (List.ofFn (state.1 ∘ Sum.inr)).mapM id = some w)
    (opened : (normalize source).openTranscript commit s w = some xs)
    (canonical : (normalize source).canonical xs = true)
    (accepted : (Normalize.replay source (fun i => xs[i.val]?.getD [])).run
      ((normalize source).project xs) = some ((fun _ => [true]),[])) :
    ready a state :=
  ⟨s,w,pub,priv,(relation_iff source commit s w built).mpr ⟨xs,opened,canonical,accepted⟩⟩

/-- Privacy for a public schedule of bounded depth. The deterministic
    obligations concern individual runs, with no prefix-distribution
    hypothesis. ZK is needed only for well-formed, true statements and
    must preserve the auditor's prior state. -/
theorem private_adaptive {A X T : Type} {outer : Graph.Outer I} {g : Graph I n}
    (concealed : (normalize source).conceal key commit = .ok a)
    (built : a.recurse outer = .ok g)
    (auditor : A → Auditor) (supported : X → Prop) (inputs : Fin n → Message)
    (coins : List Message) (d : Nat) (ts : List T)
    (first : X → Tape → Supply I) (supply : X → Tape → T → Supply I)
    (tree : A → Schedule) (valid : List Message → Bool)
    (honest : X → List Message → Prop)
    (skips : Nat) (reject : A → View → List Message → View)
    (zkSim : A → View → List Message → T → View)
    (single : (Message → Bool) → Prop) (early : (PrefixView → Bool) → Prop)
    (tests : (View → Bool) → Prop) (efficient : List View → Prop) (δ ε : Nat)
    (hides : ∀ i, Hiding commit coins δ single early d (tree i))
    (perfect : ∀ x, supported x → ∀ xs, honest x xs →
      (Normalize.replay source (fun i => xs[i.val]?.getD [])).run
        ((normalize source).project xs) = some ((fun _ => [true]),[])) :
    let rs := tapes coins d
    let before := fun i x r => run v a.body (auditor i) (first x r) (start inputs)
    let after := fun i x r t => (run v (outer a.publicSize a.privateSize a.check)
      (auditor i) (supply x r t) (before i x r)).2.2
    let sim := resume valid skips reject zkSim
    (∀ i, efficient ((rs.map (sample commit (tree i))).flatMap fun h => ts.map (sim i h))) →
    (∀ i test, tests test → ∀ t ∈ ts, early (fun h => test (sim i h t))) →
    (∀ i x, supported x → ∀ r ∈ rs, ∀ t ∈ ts,
      run v a.body (auditor i) (supply x r t) (start inputs) = before i x r) →
    (∀ i x, supported x → Follows commit coins d (tree i)
      (fun r => prefixView a (before i x r))) →
    (∀ i x, supported x → ∀ r ∈ rs, ∀ s, (prefixView a (before i x r)).2 = some s →
      valid s = true → ∃ w xs,
        (List.ofFn ((before i x r).1 ∘ Sum.inr)).mapM id = some w ∧
        (normalize source).openTranscript commit s w = some xs ∧
        (normalize source).canonical xs = true ∧ honest x xs) →
    (∀ i x, supported x → ∀ r ∈ rs, ∀ s, (prefixView a (before i x r)).2 = some s →
      valid s = true → ready a (before i x r) →
      Close tests ε (ts.map (after i x r)) (ts.map (zkSim i (before i x r).2.2 s))) →
    (∀ i x, supported x → ∀ r ∈ rs, ∀ s, (prefixView a (before i x r)).2 = some s →
      valid s = false → ∀ t ∈ ts, after i x r t = reject i (before i x r).2.2 s) →
    (∀ i x, supported x → ∀ r ∈ rs, (prefixView a (before i x r)).2 = none →
      ∀ t ∈ ts, after i x r t = List.replicate skips .skip ++ (before i x r).2.2) →
    Private (Dist := List) (fun i x => views v g (auditor i) inputs rs ts (supply x))
      supported efficient (Close tests (rs.length * ε + ts.length * loss coins δ d)) := by
  intro rs before after sim small closed stable wire opens zk malformed blocked
  have continuation : ∀ i x, supported x → ∀ r ∈ rs,
      Close tests ε (ts.map (after i x r)) (ts.map (sim i (prefixView a (before i x r)))) := by
    intro i x hx r hr
    cases pub : (prefixView a (before i x r)).2 with
    | none =>
      rw [List.map_congr_left (g := sim i (prefixView a (before i x r))) (fun t ht => by
        simp only [sim,resume,pub]
        exact blocked i x hx r hr pub t ht)]
      simp [Close]
    | some s =>
      cases ok : valid s with
      | false =>
        rw [List.map_congr_left (g := sim i (prefixView a (before i x r))) (fun t ht => by
          simp only [sim,resume,pub,ok,Bool.false_eq_true,↓reduceIte]
          exact malformed i x hx r hr s pub ok t ht)]
        simp [Close]
      | true =>
        obtain ⟨w,xs,priv,opened,canon,h⟩ := opens i x hx r hr s pub ok
        have ready' := ready_of_replay concealed pub priv opened canon (perfect x hx xs h)
        have eq : sim i (prefixView a (before i x r)) = zkSim i (before i x r).2.2 s := by
          funext t
          simp only [sim,resume,pub,ok,↓reduceIte]
          rfl
        rw [eq]
        exact zk i x hx r hr s pub ok ready'
  exact private_recurse built auditor supported inputs rs ts first supply tests early efficient
    (loss coins δ d) ε (fun i => rs.map (sample commit (tree i))) sim small closed stable
    (fun i x hx => hidden (wire i x hx) (hides i))
    (fun i x hx r hr _ => continuation i x hx r hr)
    (fun i x hx r hr _ => continuation i x hx r hr)

end Rounds.Recursion
