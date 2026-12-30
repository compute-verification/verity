module

public import security.Proofs.Protocols.Slots

/-! Perfect completeness at the actual boundary. Fix a supported input.
    A draw can include both parties' tapes, with arbitrary correlations. -/

@[expose] public section
set_option autoImplicit false
namespace Rounds.Recursion
open Verity
variable {I : Inputs} {p v : Party} {n : Nat} {a : Protocol.Concealed I p v n}
    {outer : Protocol.Outer I} {g : Protocol (Local I) (Fin n) Unit} {inputs : Fin n → Message}

/-- No validity or soundness assumption. Scope forces a missing statement
    to block the final verdict. On complete statements only the continuations
    reached in the honest experiment matter. -/
theorem perfect_iff {W : Type} (built : a.recurse outer = .ok g)
    (inputs : Fin n → Message) (draws : List W)
    (verifier : W → Auditor) (supply : W → Supply I) :
    let boundary := fun w => run v a.body (verifier w) (supply w) (start inputs)
    let proof := outer a.publicSize a.privateSize a.check
    (∀ w ∈ draws, (run v g (verifier w) (supply w) (start inputs)).1 () = some [true]) ↔
    (∀ w ∈ draws, ∃ s, (prefixView a (boundary w)).2 = some s) ∧
    (∀ w ∈ draws, ∀ s, (prefixView a (boundary w)).2 = some s →
      (run v proof (verifier w) (supply w) (boundary w)).1 () = some [true]) := by
  intro boundary proof
  have pipe : g = proof.comp a.body := by
    simp only [Protocol.Concealed.recurse,Bind.bind,Except.bind,pure,Except.pure] at built
    repeat' first | contradiction | split at built
    all_goals cases built; rfl
  simp only [pipe,run_comp]
  constructor
  · intro ok
    refine ⟨?_,fun w hw _ _ => ok w hw⟩
    intro w hw
    cases pub : (prefixView a (boundary w)).2 with
    | some s => exact ⟨s,rfl⟩
    | none =>
      have bad := (outer_blocked built (verifier w) (supply w) (boundary w) pub).1
      exact absurd (bad.symm.trans (ok w hw)) (by simp)
  · rintro ⟨present,ok⟩ w hw
    obtain ⟨s,pub⟩ := present w hw
    exact ok w hw s pub

namespace Slots
open Normalized Schedule
variable {ss : Layout I p v} {commit : Commit} {randomness : List Message}
    {audit : Auditor} {supply : Supply I} {k : Nat} {h : Channel}
    {xs ws ms : List Message} {real : Schedule.Tape → Prefix a}

/-- Extract the honest verifier tape from a generated exchange, including
    inactive challenges. -/
def challenges : Layout I p v → List Message → List Message
  | [], _ | _, [] => []
  | .challenge .. :: tail, c :: rest => c :: challenges tail rest
  | .reply .. :: tail, _ :: rest => challenges tail rest

/-- Walk just the selected honest path. Preserve the exact messages and
    masks as well as their public commitments. -/
private theorem deliver
    (route : Routed a commit randomness audit supply ss k h xs ws real)
    (generated : Generated supply ss k xs ms)
    (issue : ∀ (log : View) args j c, log.length = h.log.length + j →
      (challenges ss ms)[j]? = some c → audit log args = some c)
    {rs : Schedule.Tape} (mem : rs ∈ Schedule.tapes randomness (depth ss)) (i : Nat) :
    ∃ ds bs, (prefixView a (real rs)).2 = some (h.statement ++ ds) ∧
      witness a (real rs) = some (ws ++ bs) ∧
      restore (fun s : Slot I p v => s.challenge?.isSome) (fun _ => true)
        commit ss i k ds bs = some ms := by
  induction ss generalizing k h xs ws ms real rs i with
  | nil =>
    obtain rfl := List.mem_singleton.mp mem
    obtain rfl := generated
    exact ⟨[],[],by simp [route.1],by simp [route.2],rfl⟩
  | cons slot ss ih =>
    cases ms with
    | nil => cases slot <;> contradiction
    | cons m ms =>
      cases slot with
      | reply width req active f =>
        rw [Generated] at generated
        rw [Routed,generated.1] at route
        simp only [depth,List.countP_cons,Slot.challenge?,
          Option.isNone_none,ite_true] at mem
        obtain ⟨r,hr,rest⟩ := List.mem_flatMap.mp mem
        obtain ⟨tape,ht,rfl⟩ := List.mem_map.mp rest
        obtain ⟨ds,bs,pub,priv,opened⟩ :=
          ih (route r hr) generated.2 issue ht (i+1)
        refine ⟨commit k m r :: ds,m :: r :: bs,?_,?_,?_⟩
        · simpa [Channel.send] using pub
        · simpa using priv
        · simp [restore,Slot.challenge?]; exact opened
      | challenge slot active =>
        rw [Generated] at generated
        have ans := issue h.log h.pending 0 m rfl rfl
        rw [Routed,ans] at route
        have next : ∀ (log : View) args j c, log.length = (h.answer m).log.length + j →
            (challenges ss ms)[j]? = some c → audit log args = some c := by
          intro log args j c len atJ
          exact issue log args (j+1) c (by simp [Channel.answer] at len; omega) atJ
        obtain ⟨ds,bs,pub,priv,opened⟩ := ih route generated.2 next mem (i+1)
        exact ⟨m :: ds,bs,by simpa [Channel.answer] using pub,priv,
          by simp [restore,Slot.challenge?]; exact opened⟩

/-- No commitment security assumption. Supplying the requested masks is
    enough because the verifier checks the same commitment function.
    Source completeness is needed only for the selected honest draw. -/
theorem ready_generated {source : Protocol (Send I p v) (Fin n) Unit} {key : Nat → I p Message}
    (concealed : (Normalize.schedule source).conceal key commit = .ok a)
    (inputs : Fin n → Message) {first : Schedule.Tape → Supply I}
    (feed : Feeds supply key 0 (depth (Normalize.schedule source).slots) first)
    {rs : Schedule.Tape} (mem : rs ∈ Schedule.tapes randomness (depth (Normalize.schedule source).slots))
    (generated : Generated supply (Normalize.schedule source).slots 0 (List.ofFn inputs) ms)
    (issue : ∀ (log : View) args c,
      (challenges (Normalize.schedule source).slots ms)[log.length]? = some c → audit log args = some c)
    (inner : (Normalize.replay source inputs).run
      ((Normalize.schedule source).project (List.ofFn inputs ++ ms)) = some ((fun _ => [true]),[])) :
    ready a (run v a.body audit (first rs) (start inputs)) := by
  have route := routed (randomness := randomness) concealed audit inputs feed
  obtain ⟨ds,bs,pub,priv,opened⟩ := deliver route generated (fun log args j c len atJ =>
    issue log args c (by simpa [len,initial] using atJ)) mem n
  have len : (List.ofFn inputs).length = n := List.length_ofFn
  refine ready_of_replay (xs := List.ofFn inputs ++ ms) concealed pub priv ?_ ?_ ?_
  · simp only [initial,Normalized.openTranscript,← len,List.take_left,List.drop_left]
    simp [guard,opened]
  · unfold Normalized.canonical
    simpa only [len] using canonical generated
  · have same : (fun i : Fin n => (List.ofFn inputs ++ ms)[i.val]?.getD []) = inputs := by
      funext i
      simp [List.getElem?_append_left,i.isLt]
    rw [same]
    exact inner

end Slots

/-- Apply ready_generated at each honest draw. The outer completeness
    obligation uses the reached state, including any correlation between
    the two phases. No claim about unreachable witnesses is needed. -/
theorem perfect_of_ready {W : Type} (built : a.recurse outer = .ok g)
    (inputs : Fin n → Message) (draws : List W)
    (verifier : W → Auditor) (supply : W → Supply I) :
    let boundary := fun w => run v a.body (verifier w) (supply w) (start inputs)
    let proof := outer a.publicSize a.privateSize a.check
    (∀ w ∈ draws, ready a (boundary w)) →
    (∀ w ∈ draws, ready a (boundary w) →
      (run v proof (verifier w) (supply w) (boundary w)).1 () = some [true]) →
    ∀ w ∈ draws, (run v g (verifier w) (supply w) (start inputs)).1 () = some [true] := by
  intro boundary proof valid complete
  apply (perfect_iff built inputs draws verifier supply).mpr
  refine ⟨?_,fun w hw _ _ => complete w hw (valid w hw)⟩
  intro w hw
  obtain ⟨s,_,pub,_⟩ := valid w hw
  exact ⟨s,pub⟩

end Rounds.Recursion
