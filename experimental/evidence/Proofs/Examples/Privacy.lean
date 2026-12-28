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

private def a : Graph.Concealed Input "P" "V" 0 :=
  ((normalize graph).conceal .mask (fun _ m r => List.zipWith Bool.xor m r)).toOption.get (by rfl)

private def outer : Graph.Outer Input := fun s w check =>
  .apply (n := s+w) ⟨"P",.none,fun _ xs => some [check (xs.take s) (xs.drop s)]⟩
    (Fin.addCases Sum.inl Sum.inr) <|
  .apply (n := s+1) (.test "V" fun xs => xs.getLast? == some [true])
    (Fin.addCases (Sum.inl ∘ Sum.inl) (fun _ => .inr ())) (.ret Sum.inr)

private def protocol := (a.recurse outer).toOption.get (by rfl)

-- Keep the statement and replies fixed. Changing the opening coins,
-- omitting a coin or adding a trailing field must fail.
#guard
  let s := [[true],[false],[false]]
  let w := [[true],[false],[true],[true]]
  a.check s w && !a.check s (w.set 1 [true]) && !a.check s w.dropLast && !a.check s (w ++ [[]])

-- An otherwise well-scoped proof may not start before its statement.
#guard !(a.recurse fun s _ _ =>
  .apply (n := 0) ⟨"P",.none,fun _ _ => some []⟩ Fin.elim0 <|
  .apply (n := s) (.test "V" fun _ => true) (Sum.inl ∘ Sum.inl) (.ret Sum.inr)).toOption.isSome

private abbrev Masks := Bool × Bool
private def tapes : List Masks := [(false,false),(false,true),(true,false),(true,true)]

private def give (x : Bool) (r : Masks) : Supply Input := fun _ {_ _} req =>
  match req with
  | .secret => some [x]
  | .mask i => some [if i == 0 then r.1 else r.2]
  | .challenge => none

private def actual (audit : Auditor) (x : Bool) (r : Masks) :=
  run "V" a.body audit (give x r) (start Fin.elim0)

-- The simulator chooses both commitments directly. It gives the first
-- to the auditor before learning the challenge it will have to answer.
private def fake (audit : Auditor) (c : Masks) : PrefixView :=
  let reply := audit [] [[c.1]]
  ([.action [[c.1]] reply],reply.map fun m => [[c.1],m,[c.2]])

private def after (x : Bool) (r : Masks) (d : Option Message) :=
  actual (fun _ _ => d) x r

-- Local expressions have no channel effects, even with missing inputs.
private theorem local_pure {n : Nat} {K : Type} (f : WireFn n K) :
    localResults (m := StateM (Nat × View)) f = fun args =>
      pure (localResults (m := Id) f args).run := by
  funext args
  unfold localResults
  split <;> rfl

private theorem observed (audit : Auditor) (x : Bool) (r : Masks) :
    (actual audit x r).2.2 = [.action [[x ^^ r.1]] (audit [] [[x ^^ r.1]])] := by
  simp only [actual,run,interactFlow,local_pure]
  cases x <;> with_unfolding_all rfl

-- Compare the seven message slots directly. The private turn count
-- depends on the challenge and is irrelevant to the auditor.
set_option maxHeartbeats 550000 in
private theorem issued (audit : Auditor) (x : Bool) (r : Masks) :
    (actual audit x r).1 = (after x r (audit [] [[x ^^ r.1]])).1 := by
  funext z
  cases z with
  | inl i =>
    change Fin 3 at i
    match i with
    | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ => with_unfolding_all rfl
  | inr i =>
    change Fin 4 at i
    match i with
    | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ => with_unfolding_all rfl

private theorem hidden (audit : Auditor) (x : Bool) (r : Masks) :
    prefixView a (actual audit x r) = fake audit (x ^^ r.1,x ^^ r.2) := by
  unfold prefixView
  rw [observed,issued]
  unfold fake
  dsimp only
  cases audit [] [[x ^^ r.1]] <;> cases x <;> with_unfolding_all rfl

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
  .action args (audit log args) :: log

private def finish (audit : Auditor) (h : PrefixView) (_ : Unit) : View :=
  match h.2 with
  | none => .skip :: h.1
  | some s => step audit h.1 s (s[1]?.any fun c => c.length == 1)

private def opened (x : Bool) (r : Masks) := [[x],[r.1],[x],[r.2]]
private def statement (x : Bool) (r : Masks) (m : Message) := [[x ^^ r.1],m,[x ^^ r.2]]

private theorem report (i : Nat) (audit : Auditor) (x : Bool) (r : Masks) (m : Message) :
    (run "V" (outer a.publicSize a.privateSize a.check) audit (give x r)
        ((after x r (some m)).1,i,[.action [[x ^^ r.1]] (some m)])).2.2 =
      step audit [.action [[x ^^ r.1]] (some m)] (statement x r m)
        (a.check (statement x r m) (opened x r)) := by
  cases x <;> with_unfolding_all rfl

private theorem answer (x : Bool) (r : Masks) (m : Message) :
    a.check (statement x r m) (opened x r) = (m.length == 1) := by
  have openedOK : (normalize graph).openTranscript
      (fun _ m r => List.zipWith Bool.xor m r) (statement x r m) (opened x r) =
      some [[x],m,[x]] := by
    obtain ⟨b,c⟩ := r
    cases x <;> cases b <;> cases c <;> with_unfolding_all rfl
  change ((normalize graph).openTranscript (fun _ m r => List.zipWith Bool.xor m r)
    (statement x r m) (opened x r)).any (normalize graph).decide = _
  rw [openedOK,Option.any_some]
  cases m with
  | nil => cases x <;> with_unfolding_all rfl
  | cons b bs => cases bs <;> cases x <;> with_unfolding_all rfl

private theorem last (audit : Auditor) (x : Bool) (r : Masks) :
    (run "V" (outer a.publicSize a.privateSize a.check) audit (give x r) (actual audit x r)).2.2 =
      finish audit (prefixView a (actual audit x r)) () := by
  have fields (s : Prefix a) : s = (s.1,s.2.1,s.2.2) := rfl
  rw [hidden,fields (actual audit x r),issued,observed]
  unfold fake
  dsimp only
  cases audit [] [[x ^^ r.1]] with
  | none => with_unfolding_all rfl
  | some m => rw [report,answer]; rfl

private theorem identical {α : Type} {u v : α} (e : u = v) :
    Close (fun _ => True) 0 [u] [v] := by
  rw [e]
  simp [Close]

private theorem continuation (audit : Auditor) (x : Bool) (r : Masks) :
    Close (fun _ => True) 0
      ([()].map fun _ => (run "V" (outer a.publicSize a.privateSize a.check) audit
        (give x r) (run "V" a.body audit (give x r) (start Fin.elim0))).2.2)
      ([()].map (finish audit (prefixView a (run "V" a.body audit (give x r) (start Fin.elim0))))) := by
  rw [List.map_singleton,List.map_singleton]
  simpa only [actual] using identical (last audit x r)

private theorem composed : a.recurse outer = .ok protocol := by rfl

def simulate (audit : Auditor) :=
  (tapes.map (fake audit)).flatMap fun h => [()].map (finish audit h)

/-- Every adaptive auditor, including one sending a malformed string
    or aborting in response to the first commitment. As in the top-level
    definition, efficiency of the displayed simulator is a separate premise. -/
theorem private_bit {A : Type} (auditor : A → Auditor) (efficient : List View → Prop)
    (small : ∀ i, efficient (simulate (auditor i))) :
    Private (Dist := List)
      (fun audit (x : Bool) =>
        views "V" protocol (auditor audit) (Fin.elim0 : Fin 0 → Message)
          tapes [()] (fun r _ => give x r))
      (fun _ => True) efficient (Close (fun _ => True) 0) := by
  refine private_recurse (a := a) (outer := outer) (g := protocol) composed
    auditor (fun _ : Bool => True) Fin.elim0 tapes [()] give
    (fun x r _ => give x r) (fun _ => True) (fun _ => True) efficient 0 0
    (fun i => tapes.map (fake (auditor i))) (fun i => finish (auditor i)) small
    (by intros; trivial) (by intros; rfl) (fun i x _ => masks (auditor i) x)
    ?_ ?_
  all_goals
    intro i x _ r _ _
    dsimp only
    exact continuation (auditor i) x r

-- Withhold the second reply's input. An inactive branch still supplies
-- padding. The two secrets are then distinguishable just by counting turns.
private def interrupted (x : Bool) : Nat :=
  let prover : Masks → Supply Input := fun r i {_ _} q =>
    if i == 3 then none else give x r i q
  let logs := views "V" protocol (fun _ _ => some [true])
    (Fin.elim0 : Fin 0 → Message) tapes [()] (fun r _ => prover r)
  logs.countP (fun log => log.countP (fun | .action .. => true | _ => false) == 2)

#guard interrupted false == 4 && interrupted true == 0

end Rounds.Examples.Privacy
