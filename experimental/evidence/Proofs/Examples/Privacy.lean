module

public import security.Definitions.Correspondence
public import security.Proofs.Protocols.Stopping
meta import security.Definitions.Correspondence
meta import security.Proofs.Protocols.Stopping

/-! One private bit selects whether to request a second challenge. This finite
    example isolates privacy. XOR masks do not bind and the test prover
    reports its own check. Neither mechanism establishes soundness. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Rounds.Examples.Privacy
open Verity.Security Recursion

inductive Input : Inputs where
  | secret : Input "P" Message
  | send : Input "P" Unit
  | mask (i : Nat) : Input "P" Message
  | challenge : Input "V" Message

private def graph : Protocol (Send Input "P" "V") (Fin 0) Unit :=
  .step (.prover 1 .secret fun x _ => some x) #v[] <|
  .step (.verifier (.challenge,1)) #v[0] <|
  .cond (K := Fin 1) 0
    (.step (.prover 1 .secret fun x _ => some x) #v[] <|
      .step (.verifier (.challenge,1)) #v[2] (.ret fun _ => 2))
    (.ret fun _ => 0)
    (.letOp (.compute (n := 2) (WireFn.single fun xs => [xs 0 == xs 1]))
      (fun i => if i == 0 then .inl 0 else .inr 0) (.ret Sum.inr))

private def mask : Commit := fun _ m r => List.zipWith Bool.xor m r

private def a : Protocol.Concealed Input "P" "V" 0 :=
  ((Normalize.schedule graph).conceal .mask mask).toOption.get (by rfl)

private def outer : Protocol.Outer Input := fun s w check =>
  .letOp (.action (n := s+w) (.atParty "P" .none (fun _ xs => some [check (xs.take s) (xs.drop s)])))
    (Fin.addCases Sum.inl Sum.inr) <|
  .letOp (.action (n := s+1) (.test "V" fun xs => xs.getLast? == some [true]))
    (Fin.addCases (Sum.inl ∘ Sum.inl) (fun _ => .inr ())) (.ret Sum.inr)

private def protocol := (a.recurse outer).toOption.get (by rfl)

-- Keep the statement and replies fixed. Changing the opening randomness,
-- omitting a mask or adding a trailing field must fail.
#guard
  let s := [[true],[false],[false],[true]]
  let w := [[true],[false],[true],[true]]
  a.check s w && !a.check s (w.set 1 [true]) && !a.check s w.dropLast && !a.check s (w ++ [[]])

-- An otherwise well-scoped proof may not start before its statement.
#guard !(a.recurse fun s _ _ =>
  .letOp (.action (n := 0) (.atParty "P" .none (fun _ _ => some []))) Fin.elim0 <|
  .letOp (.action (n := s) (.test "V" fun _ => true)) (Sum.inl ∘ Sum.inl) (.ret Sum.inr)).toOption.isSome

open Schedule

private def randomness : List Message := [[false],[true]]

private def source (x : Bool) : Supply Input := fun _ {_ _} req =>
  match req with
  | .secret => some [x]
  | .send => some ()
  | _ => none

private def blind (_ : Nat) (r : Message) : Provider Input Id := fun {_ _} req =>
  match req with
  | .mask _ => some r
  | _ => none

private theorem put (i : Nat) (r : Message) : blind i r (.mask i) = some r := rfl

private def give (x : Bool) := Slots.prefixSupply (source x) blind

private def actual (audit : Auditor) (x : Bool) (r : Tape) :=
  run "V" a.body audit (give x r) (start Fin.elim0)

open Verity

private theorem pair {r : Tape} (h : r ∈ tapes randomness 2) : ∃ u v, r = [[u],[v]] := by
  simp [tapes,randomness] at h
  rcases h with rfl | rfl | rfl | rfl <;> simp

private def witness (st : Prefix a) := (List.ofFn (st.1 ∘ Sum.inr)).mapM id

private def layout : Slots.Layout Input "P" "V" :=
  let active := fun xs : List Message => true && xs[0]?.getD [] == [true]
  [.reply 1 .secret (fun _ => true) (fun x _ => some x),
   .challenge (.challenge,1) (fun _ => true),
   .reply 1 .secret active (fun x _ => some x),
   .challenge (.challenge,1) active]

private theorem layout_eq : (Normalize.schedule graph).slots = layout := by rfl

private def tree (audit : Auditor) := Slots.schedule audit layout 0 (Slots.initial [])

private theorem concealed : (Normalize.schedule graph).conceal .mask mask = .ok a := by rfl
private theorem composed : a.recurse outer = .ok protocol := by rfl

private theorem total (x : Bool) :
    Slots.Total (source x) (Normalize.schedule graph).slots 0 [] := by
  have localRule : Slots.TotalReplies (source x) graph := by
    simp [Slots.TotalReplies,graph,Dataflow.Program.step,Dataflow.Program.actions_action,Dataflow.Program.actions_cond,
      Dataflow.Program.actions_ret,Dataflow.Program.actions_rewire,Slots.TotalReply,Send.prover,Send.verifier,source,Message.sized]
    intro _ mem
    cases mem
  exact localRule.normalize Fin.elim0

private theorem routed (audit : Auditor) (x : Bool) :
    Slots.Routed a mask randomness audit (source x) (Normalize.schedule graph).slots 0
      (Slots.initial []) [] [] (actual audit x) :=
  Slots.routed concealed audit Fin.elim0 (Slots.feeds put (source x) _)

private theorem one (k : Nat) (m : Message) (len : m.length = 1) :
    Close (fun _ => True) 0 (randomness.map (mask k m)) (randomness.map (mask k [false])) := by
  obtain ⟨b,rfl⟩ := List.length_eq_one_iff.mp len
  have perm : (randomness.map (mask k [b])).Perm (randomness.map (mask k [false])) := by
    cases b
    · exact List.Perm.refl _
    · exact List.Perm.swap _ _ []
  exact ⟨perm.length_eq,fun test _ => by rw [perm.countP_eq test]; simp⟩

private theorem masks (audit : Auditor) :
    Hiding mask randomness 0 (fun _ => True) (fun _ => True) 2 (tree audit) := by
  apply Slots.statistical (ss := layout) audit (Slots.initial []) 0
  intro w hw
  change w ∈ [1,1] at hw
  simp at hw
  subst w
  exact one

theorem private_prefix (audit : Auditor) (x : Bool) :
    Close (fun _ => True) 0
      ((tapes randomness 2).map fun r => prefixView a (actual audit x r))
      ((tapes randomness 2).map (sample mask (tree audit))) :=
  Slots.private_conceal concealed audit Fin.elim0 put (total x) (masks audit)

private theorem fields (audit : Auditor) (x : Bool) (r : Tape) (hr : r ∈ tapes randomness 2)
    (s : List Message) (pub : (prefixView a (actual audit x r)).2 = some s) :
    ∃ u v m n, s = [[x ^^ u],m,[x ^^ v],n] ∧
      witness (actual audit x r) = some [[x],[u],[x],[v]] := by
  obtain ⟨u,v,rfl⟩ := pair hr
  have route := routed audit x
  rw [layout_eq,layout,Slots.Routed] at route
  have mem (b : Bool) : [b] ∈ randomness := by cases b <;> simp [randomness]
  specialize route [u] (mem u)
  rw [Slots.Routed] at route
  split at route
  · rw [route [[v]] (by cases v <;> simp [Slots.depth,Normalized.Slot.challenge?,tapes,randomness])] at pub
    contradiction
  · rename_i m _
    rw [Slots.Routed] at route
    have on : Slots.answer (source x) 1 1 .secret
        (fun xs => true && xs[0]?.getD [] == [true]) (fun y _ => some y) [[x],m] =
          some [x] := by cases x <;> rfl
    erw [on] at route
    specialize route [v] (mem v)
    rw [Slots.Routed] at route
    split at route
    · rw [route [] (by exact List.mem_singleton_self _)] at pub
      contradiction
    · rename_i n _
      rw [Slots.Routed] at route
      rw [route.1] at pub
      exact ⟨u,v,m,n,(Option.some.inj pub).symm,route.2⟩

private def step (audit : Auditor) (log : View) (s : List Message) (ok : Bool) : View :=
  let args := s ++ [[ok]]
  .action args (audit log args) :: log

private def valid := Slots.sized layout

private def result (audit : Auditor) (f : Supply Input) (st : Prefix a) :=
  (run "V" (outer a.publicSize a.privateSize a.check) audit f st).2.2

private theorem report (audit : Auditor) (f : Supply Input) (st : Prefix a) :
    result audit f st =
      match (prefixView a st).2, witness st with
      | some s, some w => step audit st.2.2 s (a.check ((s ++ w).take 4) ((s ++ w).drop 4))
      | _, _ => .skip :: st.2.2 := by
  let pub := List.ofFn (st.1 ∘ Sum.inl)
  let priv := List.ofFn (st.1 ∘ Sum.inr)
  let output := fun (i : Nat) (reply : Option Message) =>
    (observe "V" audit f (.test (n := 5) "V" fun xs => xs.getLast? == some [true])
      ((pub ++ [reply]).mapM id) (i,st.2.2)).2.2
  change output (st.2.1 + ((pub ++ priv).mapM id).isSome.toNat)
    (((pub ++ priv).mapM id).bind (fun xs => some [a.check (xs.take 4) (xs.drop 4)])) =
    match pub.mapM id, priv.mapM id with
      | some s, some w => step audit st.2.2 s (a.check ((s ++ w).take 4) ((s ++ w).drop 4))
      | _, _ => .skip :: st.2.2
  dsimp only [output]
  simp only [List.mapM_append]
  cases pub.mapM id <;> cases priv.mapM id <;> rfl

private theorem restore_ok (x u v : Bool) (m n : Message) :
    (Normalize.schedule graph).openTranscript mask [[x ^^ u],m,[x ^^ v],n] [[x],[u],[x],[v]] =
      some [[x],m,[x],n] := by
  cases x <;> cases u <;> cases v <;> with_unfolding_all rfl

private theorem verdict (x : Bool) (m n : Message) :
    (Normalize.schedule graph).decide [[x],m,[x],n] = ((m.length == 1) && (n.length == 1)) := by
  cases m with
  | nil => cases x <;> with_unfolding_all rfl
  | cons b bs =>
    cases bs with
    | cons => cases x <;> with_unfolding_all rfl
    | nil =>
      cases n with
      | nil => cases x <;> with_unfolding_all rfl
      | cons c cs => cases cs <;> cases x <;> with_unfolding_all rfl

private theorem complete (audit : Auditor) (f : Supply Input) (x : Bool) (r : Tape) (hr : r ∈ tapes randomness 2)
    (s : List Message) (pub : (prefixView a (actual audit x r)).2 = some s) :
    result audit f (actual audit x r) =
      step audit (actual audit x r).2.2 s (valid s) := by
  obtain ⟨u,v,m,n,rfl,priv⟩ := fields audit x r hr s pub
  rw [report,pub,priv]
  change step _ _ _ (a.check [[x ^^ u],m,[x ^^ v],n] [[x],[u],[x],[v]]) = _
  simp only [check_graph concealed,restore_ok,Option.any_some,verdict]
  simp only [valid,layout,Slots.sized,Bool.and_true]

private def honest (x : Bool) (xs : List Message) :=
  ∃ b c : Bool, xs = [[x],[b],[x],[c]]

private theorem generated (x : Bool) (xs : List Message)
    (good : Slots.Generated (source x) (Normalize.schedule graph).slots 0 [] xs) : honest x xs := by
  rw [layout_eq,layout] at good
  match xs with
  | [] | [_] | [_,_] | [_,_,_] => simp [Slots.Generated] at good
  | m :: b :: n :: c :: rest =>
    simp only [Slots.Generated] at good
    obtain ⟨hm,hb,hn,hc,rfl⟩ := good
    change some [x] = some m at hm
    cases hm
    have eq : [x] = n := by
      cases x <;> exact Option.some.inj hn
    subst n
    obtain ⟨b,rfl⟩ := List.length_eq_one_iff.mp hb
    obtain ⟨c,rfl⟩ := List.length_eq_one_iff.mp hc
    exact ⟨b,c,rfl⟩

-- The active transcript really does contain one or two challenges.
theorem challenge_count (x : Bool) (xs : List Message) (h : honest x xs) :
    ((Normalize.schedule graph).project xs).countP (fun e => e.1.isSome) =
      if x then 2 else 1 := by
  obtain ⟨b,c,rfl⟩ := h
  cases x <;> with_unfolding_all rfl

private theorem perfect (x : Bool) (xs : List Message) (h : honest x xs) :
    (Normalize.replay graph Fin.elim0).run
      ((Normalize.schedule graph).project xs) = some ((fun _ => [true]),[]) := by
  obtain ⟨b,c,rfl⟩ := h
  have ok := (verdict x [b] [c]).trans (show _ = true from rfl)
  have accepted := (Normalize.replay_iff graph _ ((Normalize.schedule graph).canonical_of_decide _ ok)).mp ok
  have empty (f : Fin 0 → Message) : f = Fin.elim0 := by funext i; exact Fin.elim0 i
  rwa [empty (fun i => [[x],[b],[x],[c]][i.val]?.getD [])] at accepted

private def reject (audit : Auditor) (log : View) (s : List Message) := step audit log s false
private def accept (audit : Auditor) (log : View) (s : List Message) (_ : Unit) :=
  step audit log s true

def simulate (audit : Auditor) :=
  ((tapes randomness 2).map (sample mask (tree audit))).flatMap fun h =>
    [()].map (resume valid 1 reject accept audit h)

private def joint (x : Bool) (r : Tape) (_ : Unit) :=
  Slots.combined (Normalize.schedule graph).slots (give x r) (source x)

/-- Both challenges may be malformed or refused, and each can depend on
    everything delivered so far. The simulator never gets the private bit. -/
theorem private_bit {A : Type} (auditor : A → Auditor) (efficient : List View → Prop)
    (small : ∀ i, efficient (simulate (auditor i))) :
    Private (Dist := List)
      (fun i (x : Bool) =>
        views "V" protocol (auditor i) (Fin.elim0 : Fin 0 → Message)
          (tapes randomness 2) [()] (joint x))
      (fun _ => True) efficient (Close (fun _ => True) 0) := by
  refine Slots.private_normalize concealed composed auditor (fun _ : Bool => True) Fin.elim0
    randomness [()] source blind put (fun x _ _ => source x)
    (reject ∘ auditor) (accept ∘ auditor) (fun _ => True) (fun _ => True)
    (fun _ => True) efficient 0 0 (fun i => masks (auditor i))
    (fun x _ ms good => perfect x ms (generated x ms good))
    (fun x _ => total x) small (by intros; trivial)
    ?_ ?_
  all_goals dsimp only [Function.comp_apply]
  · intro i x _ r hr s pub ok _
    have eq := complete (auditor i) (joint x r ()) x r hr s pub
    change valid s = true at ok
    rw [ok] at eq
    dsimp only [result,actual,joint,give] at eq
    simp only [List.map_singleton,accept,eq]
    simp [Close]
  · intro i x _ r hr s pub bad t _
    have eq := complete (auditor i) (joint x r ()) x r hr s pub
    change valid s = false at bad
    rw [bad] at eq
    dsimp only [result,actual,joint,give] at eq
    exact eq


-- A malformed first challenge causes the final batch to fail at reply
-- one for false and reply two for true. Both replies are available for
-- a well-sized challenge. No challenge follows this last batch.
private def batch : Protocol (Send Input "P" "V") (Fin 0) Unit :=
  .step (.verifier (.challenge,1)) #v[] <|
  .step (.prover 1 .secret fun x xs =>
    if (xs 0).length == 1 || x == [true] then some x else none) #v[0] <|
  .step (.prover 1 .secret fun x xs =>
    if (xs 0).length == 1 then some x else none) #v[0] <|
  .letOp (.compute (n := 0) (WireFn.single fun _ => [true])) Fin.elim0 (.ret Sum.inr)

private def batchLayout : Slots.Layout Input "P" "V" :=
  [.challenge (.challenge,1) (fun _ => true),
   .reply 1 .secret (fun _ => true) (fun x xs =>
     if (xs[0]?.getD []).length == 1 || x == [true] then some x else none),
   .reply 1 .secret (fun _ => true) (fun x xs =>
     if (xs[0]?.getD []).length == 1 then some x else none)]

theorem same_batch (x : Bool) (cs : Nat → Option Message) :
    Slots.stopAt (source x) cs (Normalize.schedule batch).slots 0 0 [] =
      if (cs 0).any (fun m => m.length == 1) then none else some 0 := by
  rw [show (Normalize.schedule batch).slots = batchLayout from rfl,batchLayout,Slots.stopAt]
  cases h : cs 0 with
  | none => rfl
  | some m =>
    by_cases ok : m.length = 1 <;> cases x <;>
      simp [Slots.stopAt,Slots.answer,Slots.skips,Normalized.Slot.challenge?,source,ok,Message.sized]

private def hiddenBatch : Protocol.Concealed Input "P" "V" 0 :=
  ((Normalize.schedule batch).conceal .mask mask).toOption.get (by rfl)

/-- Even without total replies, both secrets have the same actual prefix
    law for every adaptive auditor. The final failure is visible. -/
theorem partial_batch (audit : Auditor) :
    Leakage.Invariant (fun _ : Bool => True) (fun x =>
      (tapes randomness 2).map fun r => prefixView hiddenBatch
        (run "V" hiddenBatch.body audit (give x r) (start Fin.elim0))) := by
  apply (scripts_iff "V" hiddenBatch.body Fin.elim0 (prefixView hiddenBatch) Prod.fst
    (fun _ => rfl) (tapes randomness 2) give (fun _ => True)).mpr _ audit
  intro cs
  have built : (Normalize.schedule batch).conceal .mask mask = .ok hiddenBatch := rfl
  have eq := Slots.stopping_iff built Fin.elim0 [()] randomness (by decide) (fun _ : Bool => True)
    (fun x _ => source x) (fun x _ => give x) (fun x _ _ _ => Slots.feeds put (source x) _)
    (by
      intro w hw j m len
      change w ∈ [1,1] at hw
      simp at hw
      rw [hw] at len
      rw [hw]
      exact Leakage.exact_iff_perm.mp (one j m len)) cs
  dsimp only at eq
  simp only [List.flatMap_cons,List.flatMap_nil,List.append_nil,List.map_map,
    Function.comp_def] at eq
  apply eq.mpr
  intro x _ y _
  simp only [List.map_singleton,List.ofFn_zero,same_batch]
  exact .refl _

-- Withhold only the second private reply, leaving the padding randomness
-- available. Even the second challenge now distinguishes the branches.
private def withheld (x : Bool) : Supply Input := fun i {_ _} q =>
  if i == 1 then none else source x i q

private def missing (x : Bool) := Slots.prefixSupply (withheld x) blind

theorem missing_stop (x : Bool) :
    Slots.stopAt (withheld x) (fun _ => some [true]) (Normalize.schedule graph).slots 0 0 [] =
      if x then some 1 else none := by
  cases x <;> rfl

private def reached : View → Bool
  | .action .. :: _ => true
  | _ => false

theorem distinguish (x u v : Bool) :
    reached (run "V" a.body (fun _ _ => some [true]) (missing x [[u],[v]])
      (start Fin.elim0)).2.2 = !x := by
  cases x <;> with_unfolding_all rfl

private def interrupted (audit : Auditor) (x : Bool) :=
  views "V" protocol audit (Fin.elim0 : Fin 0 → Message)
    (tapes randomness 2) [()] (fun r _ => missing x r)

private def probe : Auditor := fun _ _ => some [true]
private def test (log : View) := reached log.tail

-- The last outer observation is always present, even on a skip. Dropping
-- it recovers the second verifier turn without parsing a commitment.
private theorem outer_tail (audit : Auditor) (supply : Supply Input) (st : Prefix a) :
    (run "V" (outer a.publicSize a.privateSize a.check) audit supply st).2.2.tail = st.2.2 := by
  have eq := report audit supply st
  unfold result at eq
  rw [eq]
  split <;> rfl

private theorem probe_view (x u v : Bool) :
    test (run "V" protocol probe (missing x [[u],[v]]) (start Fin.elim0)).2.2 = !x := by
  have eq : protocol = (outer a.publicSize a.privateSize a.check).comp a.body := by rfl
  simp only [test,eq,run_comp,outer_tail]
  unfold probe
  exact distinguish x u v

private theorem deliveries (x : Bool) :
    (interrupted probe x).countP test = if x then 0 else 4 := by
  let f := fun r => (run "V" protocol probe (missing x r) (start Fin.elim0)).2.2
  have eq : interrupted probe x = (tapes randomness 2).map f := by
    simp only [interrupted,views,List.map_singleton,← List.map_eq_flatMap,f]
  rw [eq,List.countP_map]
  have each : ∀ r ∈ tapes randomness 2, (test ∘ f) r = !x := by
    intro r hr
    obtain ⟨u,v,rfl⟩ := pair hr
    simp only [Function.comp_apply,f,probe_view]
  cases x
  · rw [List.countP_eq_length.mpr each]; rfl
  · exact List.countP_eq_zero.mpr (fun r hr => by rw [each r hr]; decide)

/-- Even an unbounded simulator needs error at least one half. -/
theorem missing_input_lower_bound {efficient : List View → Prop} {error : Nat}
    (h : Private (Dist := List) interrupted (fun _ => True) efficient
      (Close (fun _ => True) error)) : 2 ≤ error := by
  obtain ⟨_,_,same⟩ := h probe
  have left := (same false trivial).2 test trivial
  have right := (same true trivial).2 test trivial
  rw [deliveries] at left right
  simp only [Bool.false_eq_true,↓reduceIte] at left right
  omega

namespace Bridge
-- One operation supplies the useful wire and the response together.
-- The same rule is reused at both nodes. The operand is a prior reply.
inductive Op : Nat → Type where
  | echo : Op 1

def echo (c : Message) (args : Fin 1 → Message) : Message × Message :=
  (args 0,List.zipWith Bool.xor (args 0) c)

def rule : ∀ {k}, Op k → Protocol (Send Input "P" "V") (Fin k) Unit
  | _, .echo => Protocol.challenged (.challenge,1) .send 1 echo

def node : Dataflow.Program (Instruction Op WireFn) Empty (Fin 1) (Fin 1) :=
  .letOp (.action .echo) id (.ret fun _ => .inr ())

def load : Protocol (Send Input "P" "V") (Fin 0) (Fin 1) :=
  .letOp (.action (n := 0) (.prover 1 .secret fun x _ => some x)) Fin.elim0 (.ret fun _ => .inr ())

def done : Protocol (Send Input "P" "V") (Fin 1) Unit :=
  .letOp (.compute (WireFn.single fun _ => [true])) id (.ret Sum.inr)

def inner := done.comp (((node.comp node).expand (Dataflow.Program.implement rule)).comp load)

theorem replay {X Y : Type} (g : Dataflow.Program (Instruction Op WireFn) Empty X Y) (args : X → Message) :
    Normalize.replay (g.expand (Dataflow.Program.implement rule)) args =
      Normalize.replayWith (I := Input) (v := "V")
        (fun op => match op with
          | .echo => Normalize.challengedStep (.challenge,1) 1 echo) g args := by
  apply Normalize.replay_expand
  intro k op xs
  cases op
  exact Normalize.replay_challenged_eq _ _ _ _ _

theorem total (x : Bool) : Slots.Total (source x) (Normalize.schedule inner).slots 0 [] := by
  have init : Slots.TotalReplies (source x) load := by
    simp [Slots.TotalReplies,load,Dataflow.Program.actions_action,Dataflow.Program.actions_ret,Slots.TotalReply,
      Send.prover,source,Message.sized]
  have last : Slots.TotalReplies (source x) done := by
    exact .compute _ _ (.ret _)
  have body : Slots.TotalReplies (source x) ((node.comp node).expand (Dataflow.Program.implement rule)) := by
    apply Slots.TotalReplies.expand
    rintro ⟨k,op⟩ _
    cases op
    exact Slots.TotalReplies.challenged _ _ _ _ (fun _ => rfl)
  exact ((init.comp body).comp last).normalize Fin.elim0

private def hidden := ((Normalize.schedule inner).conceal .mask mask).toOption.get (by rfl)

-- With zero masks the first commitment fixes the operand. Changing
-- both the response and its commitment still fails the inner check.
#guard
  let s := [[true],[false],[true],[true],[false]]
  let w := [[true],[false],[true],[false],[false],[false]]
  hidden.check s w && !hidden.check (s.set 4 [true]) (w.set 4 [true])

set_option maxHeartbeats 500000 in
theorem private_echo (audit : Auditor) (x : Bool) :
    let ss := (Normalize.schedule inner).slots
    let rs := tapes randomness (Slots.depth ss)
    Close (fun _ => True) 0
      (rs.map fun r => prefixView hidden
        (run "V" hidden.body audit (give x r) (start Fin.elim0)))
      (rs.map (sample mask (Slots.schedule audit ss 0 (Slots.initial [])))) := by
  have built : (Normalize.schedule inner).conceal .mask mask = .ok hidden := rfl
  refine Slots.private_conceal (randomness := randomness) (δ := 0) built audit Fin.elim0 put (total x)
    (Slots.statistical _ _ _ ?_)
  intro w hw
  change w ∈ [1,1,1] at hw
  simp at hw
  subst w
  exact one

end Bridge

namespace Product

-- One multiplication over F₂. Both public operands are wired before
-- the challenge. Replay checks the raw response, with no trace claim.
def mul (a b s t : Bool) : Bool × Bool :=
  let product := (a ^^ s) && (b ^^ t)
  (product ^^ (a && t) ^^ (s && b) ^^ (s && t), product)

def compute (c : Message) (args : Fin 2 → Message) : Message × Message :=
  match args 0, args 1, c with
  | [a], [b], [s,t] =>
    let pair := mul a b s t
    ([pair.1],[pair.2])
  | _, _, _ => ([],[])

def node : Protocol (Send Input "P" "V") (Fin 2) Unit :=
  Protocol.challenged (.challenge,2) .send 1 compute

theorem checked (a b s t r : Bool) :
    (Normalize.replay node #v[[a],[b]].get).run
      [(some (.challenge,2),[s,t]),(none,[r])] =
      if r = ((a ^^ s) && (b ^^ t)) then some ((fun _ => [a && b]),[]) else none := by
  have correct : (mul a b s t).1 = (a && b) := by
    cases a <;> cases b <;> cases s <;> cases t <;> rfl
  rw [node,Normalize.replay_challenged]
  change (if [s,t].length = 2 ∧ [r].length = 1 ∧ [r] = [(mul a b s t).2] then
    some ((fun _ => [(mul a b s t).1]),[]) else none) = _
  rw [correct]
  simp [mul]

/-- A fixed eligible source is an assumption about the actual prover.
    Replay identifies the value at that source on the entire family. -/
theorem correspondence {G : Type} (a b : Bool) (τ : Bool × Bool → G → Bool)
    (eligible : G → Prop) (response : Bool × Bool → Bool)
    (wire : ∃ i, eligible i ∧ ∀ c, τ c i = response c)
    (passes : ∀ c, (Normalize.replay node #v[[a],[b]].get).run
      [(some (.challenge,2),[c.1,c.2]),(none,[response c])] = some ((fun _ => [a && b]),[])) :
    Matches (fun _ => True) τ (fun c (_ : Unit) => (mul a b c.1 c.2).2)
      eligible (fun _ => True) := by
  obtain ⟨i,ok,source⟩ := wire
  intro _ _
  refine ⟨i,ok,?_⟩
  rintro ⟨s,t⟩ _
  specialize passes (s,t)
  rw [checked] at passes
  rw [source]
  split at passes
  · rename_i h
    exact h
  · contradiction

-- The constant zero response succeeds on three challenges. Restricted
-- to these successes the required bit is already a constant.
theorem three_of_four :
    let cs := [(false,false),(false,true),(true,false),(true,true)]
    (cs.filter fun c => (mul false false c.1 c.2).2 == false) =
      [(false,false),(false,true),(true,false)] := by decide

end Product

namespace Opaque

-- A scope-correct wrapper can suppress every delivery, even when the
-- prefix completed. Thus the decoder really is a separate hypothesis.
private def inner : Protocol (Send Input "P" "V") (Fin 0) Unit :=
  .letOp (.action (n := 0) (.prover 1 .secret fun x _ => some x)) Fin.elim0 (.ret Sum.inr)

private def hidden := ((Normalize.schedule inner).conceal .mask mask).toOption.get (by rfl)

private def silent : Protocol.Outer Input := fun s _ _ =>
  .letOp (.action (n := s) (.atParty "P" .none (fun _ _ => none))) Sum.inl <|
  .letOp (.action (n := s+1) (.test "V" fun _ => false))
    (Fin.addCases (Sum.inl ∘ Sum.inl) (fun _ => .inr ())) (.ret Sum.inr)

private def wrapped := (hidden.recurse silent).toOption.get (by rfl)
private def provider (x : Bool) : Supply Input := if x then source true else fun _ {_ _} _ => none

theorem same_view (audit : Auditor) (x : Bool) (r : Message) :
    (run "V" wrapped audit (Slots.prefixSupply (provider x) blind [r]) (start Fin.elim0)).2.2 =
      [.skip] := by
  cases x <;> with_unfolding_all rfl

theorem different_stop (cs : Nat → Option Message) :
    Slots.stopAt (provider true) cs (Normalize.schedule inner).slots 0 0 [] = none ∧
    Slots.stopAt (provider false) cs (Normalize.schedule inner).slots 0 0 [] = some 0 :=
  ⟨rfl,rfl⟩

end Opaque
end Rounds.Examples.Privacy
