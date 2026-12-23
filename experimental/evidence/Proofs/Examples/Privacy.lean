import security.Proofs.Protocols.Privacy
import verity.protocols.proof.Normalize

/-! One private bit selects whether to send a second reply. This finite
    example isolates privacy. XOR masks do not bind and the test prover
    reports its own check. Neither mechanism establishes soundness. -/
set_option autoImplicit false
namespace Rounds.Examples.Privacy
open Verity.Security Recursion

inductive Input : Inputs where
  | secret : Input "P" Message
  | mask (i : Nat) : Input "P" Message
  | challenge : Input "V" Message

private def graph : Interaction Input "P" "V" (Fin 0) Unit :=
  .step (.reply 1 .secret fun x _ => some x) #v[] <|
  .step (.challenge (.challenge,1)) #v[0] <|
  .cond (k := 1) 0
    (.step (.reply 1 .secret fun x _ => some x) #v[] (.ret fun _ => 2))
    (.ret fun _ => 0)
    (.apply (n := 2) (.compute fun xs => [xs 0 == xs 1])
      (fun i => if i == 0 then .inl 0 else .inr 0) (.ret Sum.inr))

private def a : Concealed Input "P" "V" 0 :=
  let fixed := normalize graph
  ((conceal "P" "V" fixed.protocol (fixed.verifierRounds (by decide))
    .mask (fun _ m r => List.zipWith Bool.xor m r)).toOption.get (by rfl))

private def outer : Outer Input := fun next s w check =>
  [⟨"P",s ++ w,.none,fun _ xs => some [check (xs.take s.length) (xs.drop s.length)],false⟩,
   verdict "V" (s ++ [next]) (fun xs => xs.getLast? == some [true])]

private def protocol := (recurse a outer).toOption.get (by rfl)

-- Keep the statement and replies fixed. Changing the opening coins,
-- omitting a coin or adding a trailing field must fail.
#guard
  let s := [[true],[false],[false]]
  let w := [[true],[false],[true],[true]]
  a.check s w && !a.check s (w.set 1 [true]) && !a.check s w.dropLast && !a.check s (w ++ [[]])

-- An otherwise well-scoped proof may not start before its statement.
#guard !(recurse a fun _ s _ _ =>
  [⟨"P",[],.none,fun _ _ => some [],false⟩,verdict "V" s fun _ => true]).toOption.isSome

private abbrev Masks := Bool × Bool
private def tapes : List Masks := [(false,false),(false,true),(true,false),(true,true)]

private def give (x : Bool) (r : Masks) : Supply Input := fun _ {_ _} req =>
  match req with
  | .secret => some [x]
  | .mask i => some [if i == 0 then r.1 else r.2]
  | .challenge => none

private def actual (audit : Auditor) (x : Bool) (r : Masks) :=
  run "V" a.rounds audit (give x r) (#[],[])

-- The simulator chooses both commitments directly. It gives the first
-- to the auditor before learning the challenge it will have to answer.
private def fake (audit : Auditor) (c : Masks) : PrefixView :=
  let reply := audit 3 [] [[c.1]]
  ([(3,[[c.1]],reply)],reply.map fun m => [[c.1],m,[c.2]])

private def after (audit : Auditor) (x : Bool) (r : Masks) (d : Option Message) :=
  let c := [x ^^ r.1]
  run "V" (a.rounds.drop 4) audit (give x r)
    (#[some [x],some [r.1],some c,d],[(3,[c],d)])

private theorem issued (audit : Auditor) (x : Bool) (r : Masks) :
    actual audit x r = after audit x r (audit 3 [] [[x ^^ r.1]]) := by
  with_unfolding_all rfl

private theorem hidden (audit : Auditor) (x : Bool) (r : Masks) :
    prefixView a (actual audit x r) = fake audit (x ^^ r.1,x ^^ r.2) := by
  rw [issued]
  unfold fake
  dsimp only
  cases audit 3 [] [[x ^^ r.1]] <;> cases x <;> with_unfolding_all rfl

private theorem masks (audit : Auditor) (x : Bool) :
    Close (fun _ => True) 0 (tapes.map fun r => prefixView a (actual audit x r))
      (tapes.map (fake audit)) := by
  have perm : (tapes.map fun r => (x ^^ r.1,x ^^ r.2)).Perm tapes := by
    cases x
    · exact List.Perm.refl _
    · exact List.reverse_perm tapes
  have same := perm.map (fake audit)
  simp only [List.map_map,Function.comp_def,←hidden] at same
  exact ⟨same.length_eq,fun test _ => by rw [same.countP_eq test]; simp⟩

private def step (audit : Auditor) (log : View) (s : List Message) (ok : Bool) : View :=
  let args := s ++ [[ok]]
  (8,args,audit 8 log args) :: log

private def finish (audit : Auditor) (log : View) (s : List Message) (_ : Unit) : View :=
  step audit log s (s[1]?.any fun c => c.length == 1)

private def opened (x : Bool) (r : Masks) := [[x],[r.1],[x],[r.2]]
private def statement (x : Bool) (r : Masks) (m : Message) := [[x ^^ r.1],m,[x ^^ r.2]]

private theorem report (audit : Auditor) (x : Bool) (r : Masks) (m : Message) :
    (run "V" (a.proof outer) audit (give x r) (after audit x r (some m))).2 =
      step audit [(3,[[x ^^ r.1]],some m)] (statement x r m)
        (a.check (statement x r m) (opened x r)) := by
  cases x <;> with_unfolding_all rfl

private theorem answer (x : Bool) (r : Masks) (m : Message) :
    a.check (statement x r m) (opened x r) = (m.length == 1) := by
  have openedOK : Recursion.openTranscript "V" (normalize graph).protocol 0
      (fun _ m r => List.zipWith Bool.xor m r) (statement x r m) (opened x r) =
      some [[x],m,[x]] := by
    obtain ⟨b,c⟩ := r
    cases x <;> cases b <;> cases c <;> with_unfolding_all rfl
  change Recursion.relation "V" (normalize graph).protocol 0
    (fun _ m r => List.zipWith Bool.xor m r) (statement x r m) (opened x r) = _
  rw [Recursion.relation,openedOK]
  change ((some [(normalize graph).canonical [[x],m,[x]] &&
    (normalize graph).decide [[x],m,[x]]] : Option Message) == some [true]) = _
  have agree : (normalize graph).decide [[x],m,[x]] = true := by
    cases x <;> with_unfolding_all rfl
  rw [agree,Bool.and_true]
  cases m with
  | nil => cases x <;> with_unfolding_all rfl
  | cons b bs => cases bs <;> cases x <;> with_unfolding_all rfl

private theorem last (audit : Auditor) (x : Bool) (r : Masks) :
    (run "V" (a.proof outer) audit (give x r) (actual audit x r)).2 =
      resume (finish audit) (prefixView a (actual audit x r)) () := by
  rw [hidden,issued]
  unfold fake
  dsimp only
  cases audit 3 [] [[x ^^ r.1]] with
  | none => with_unfolding_all rfl
  | some m => rw [report,answer]; rfl

def simulate (audit : Auditor) (_ : Unit) :=
  (tapes.map (fake audit)).flatMap fun h => [()].map (resume (finish audit) h)

/-- Every adaptive auditor, including one sending a malformed string
    or aborting in response to the first commitment. As in the top-level
    definition, efficiency of the displayed simulator is a separate premise. -/
theorem private_bit {A : Type} (auditor : A → Auditor) (efficient : (Unit → List View) → Prop)
    (small : ∀ i, efficient (simulate (auditor i))) :
    Private (Dist := List)
      (fun audit (_ : Unit) (x : Bool) =>
        views "V" protocol a.rounds.length (auditor audit) (Fin.elim0 : Fin 0 → Message)
          tapes [()] (give x) (fun r _ => give x r))
      (fun _ _ => True) efficient (Close (fun _ => True) 0) := by
  refine private_recurse (a := a) (outer := outer) (g := protocol) (by rfl)
    (fun i _ => auditor i) (fun _ _ => True) (fun _ => Fin.elim0) tapes [()] (fun _ x => give x)
    (fun _ x r _ => give x r) (fun _ => True) (fun _ => True) efficient 0 0
    (fun i _ => tapes.map (fake (auditor i))) (fun i _ => finish (auditor i)) small
    (by intros; trivial) (fun i _ x _ => masks (auditor i) x) ?_ ?_
  all_goals
    intro i u x _ r _
    let audit := auditor i
    have same := last audit x r
    intros
    change Close (fun _ => True) 0 [(run "V" (a.proof outer) audit (give x r)
      (actual audit x r)).2] [resume (finish audit) (prefixView a (actual audit x r)) ()]
    rw [same]
    simp [Close]

-- Withhold the second reply's input. An inactive branch still supplies
-- padding. The two secrets are then distinguishable just by counting turns.
private def interrupted (x : Bool) : Nat :=
  let prover : Masks → Supply Input := fun r i {_ _} q =>
    if i == 4 then none else give x r i q
  let logs := views "V" protocol a.rounds.length (fun _ _ _ => some [true])
    (Fin.elim0 : Fin 0 → Message) tapes [()] prover (fun r _ => give x r)
  logs.countP (fun log => log.length == 2)

#guard interrupted false == 4 && interrupted true == 0

end Rounds.Examples.Privacy
