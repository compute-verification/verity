import security.Proofs.Protocols.Slots

/-! One private bit selects whether to request a second challenge. This finite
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
    (.step (.reply 1 .secret fun x _ => some x) #v[] <|
      .step (.challenge (.challenge,1)) #v[2] (.ret fun _ => 2))
    (.ret fun _ => 0)
    (.apply (n := 2) (.compute fun xs => [xs 0 == xs 1])
      (fun i => if i == 0 then .inl 0 else .inr 0) (.ret Sum.inr))

private def mask : Commit := fun _ m r => List.zipWith Bool.xor m r

private def a : Graph.Concealed Input "P" "V" 0 :=
  ((normalize graph).conceal .mask mask).toOption.get (by rfl)

private def outer : Graph.Outer Input := fun s w check =>
  .apply (n := s+w) ⟨"P",.none,fun _ xs => some [check (xs.take s) (xs.drop s)]⟩
    (Fin.addCases Sum.inl Sum.inr) <|
  .apply (n := s+1) (.test "V" fun xs => xs.getLast? == some [true])
    (Fin.addCases (Sum.inl ∘ Sum.inl) (fun _ => .inr ())) (.ret Sum.inr)

private def protocol := (a.recurse outer).toOption.get (by rfl)

-- Keep the statement and replies fixed. Changing the opening coins,
-- omitting a coin or adding a trailing field must fail.
#guard
  let s := [[true],[false],[false],[true]]
  let w := [[true],[false],[true],[true]]
  a.check s w && !a.check s (w.set 1 [true]) && !a.check s w.dropLast && !a.check s (w ++ [[]])

-- An otherwise well-scoped proof may not start before its statement.
#guard !(a.recurse fun s _ _ =>
  .apply (n := 0) ⟨"P",.none,fun _ _ => some []⟩ Fin.elim0 <|
  .apply (n := s) (.test "V" fun _ => true) (Sum.inl ∘ Sum.inl) (.ret Sum.inr)).toOption.isSome

open Schedule

private def coins : List Message := [[false],[true]]

private def give (x : Bool) (r : Tape) : Supply Input := fun _ {_ _} req =>
  match req with
  | .secret => some [x]
  | .mask i => r[i]?
  | .challenge => none

private def actual (audit : Auditor) (x : Bool) (r : Tape) :=
  run "V" a.body audit (give x r) (start Fin.elim0)

private def first (c : Message) (d : Option Message) : View := [.action [c] d]

private def second (audit : Auditor) (c b : Message) (d : Option Message) : PrefixView :=
  let log := first c d
  match d with
  | none => (.skip :: log,none)
  | some m =>
    let e := audit log [m,b]
    (.action [m,b] e :: log,[some c,some m,some b,e].mapM id)

open Verity

-- Factor the first four actions and the initial local binding out of run.
private def cut {Y : Type}
    (body : Dataflow (Action Input) WireFn (Fin 0) Y) :
    Σ X : Type, Dataflow (Action Input) WireFn (Fin 0) X × Dataflow (Action Input) WireFn X Y :=
  match body with
  | .letMany f i (.apply b j (.apply c k (.apply e l (.apply g m rest)))) =>
    ⟨_,.letMany f i (.apply b j (.apply c k (.apply e l (.apply g m (.ret id))))),rest⟩
  | _ => ⟨_,.ret id,body⟩

private theorem split_run {Y : Type} (body : Dataflow (Action Input) WireFn (Fin 0) Y)
    (audit : Auditor) (supply : Supply Input) :
    run "V" body audit supply (start Fin.elim0) =
      run "V" (cut body).2.2 audit supply
        (run "V" (cut body).2.1 audit supply (start Fin.elim0)) := by
  generalize h : cut body = parts
  unfold cut at h
  split at h <;> subst parts <;> rfl

private def delivered (x u : Bool) (d : Option Message) : Recursion.State (cut a.body).1 :=
  let env := Sum.elim (some ∘ (Fin.elim0 : Fin 0 → Message)) (fun _ : Unit => some [true])
  let env := Sum.elim env (fun _ : Unit => some [x])
  let env := Sum.elim env (fun _ : Unit => some [u])
  let env := Sum.elim env (fun _ : Unit => some [x ^^ u])
  (Sum.elim env (fun _ : Unit => d),3,first [x ^^ u] d)

private def afterFirst (audit : Auditor) (x u v : Bool) (d : Option Message) : Prefix a :=
  run "V" (cut a.body).2.2 audit (give x [[u],[v]]) (delivered x u d)

private theorem issued (audit : Auditor) (x u v : Bool) :
    actual audit x [[u],[v]] =
      afterFirst audit x u v (audit [] [[x ^^ u]]) := by
  unfold actual afterFirst
  rw [split_run]
  apply congrArg (run "V" (cut a.body).2.2 audit (give x [[u],[v]]))
  with_unfolding_all rfl

private theorem observed (audit : Auditor) (x u v : Bool) (d : Option Message) :
    prefixView a (afterFirst audit x u v d) =
      second audit [x ^^ u] [x ^^ v] d := by
  cases d <;> cases x <;> with_unfolding_all rfl

private theorem bit {m : Message} (h : m ∈ coins) : ∃ b, m = [b] := by
  simp [coins] at h
  rcases h with rfl | rfl <;> simp

private theorem pair {r : Tape} (h : r ∈ tapes coins 2) : ∃ u v, r = [[u],[v]] := by
  simp [tapes,coins] at h
  rcases h with rfl | rfl | rfl | rfl <;> simp

private def witness (st : Prefix a) := (List.ofFn (st.1 ∘ Sum.inr)).mapM id

private theorem opened (audit : Auditor) (x u v : Bool) (m : Message) :
    witness (afterFirst audit x u v (some m)) = some [[x],[u],[x],[v]] := by
  cases x <;> with_unfolding_all rfl

private def layout : Slots.Layout Input "P" "V" :=
  let active := fun xs : List Message => true && xs[0]?.getD [] == [true]
  [.reply 1 .secret (fun _ => true) (fun x _ => some x),
   .challenge (.challenge,1) (fun _ => true),
   .reply 1 .secret active (fun x _ => some x),
   .challenge (.challenge,1) active]

private theorem layout_eq : (normalize graph).slots = layout := by rfl

private def tree (audit : Auditor) := Slots.schedule audit layout 0 (Slots.initial [])

private theorem routed (audit : Auditor) (x : Bool) :
    Slots.Routed a mask coins audit (give x []) (normalize graph).slots 0
      (Slots.initial []) [] [] (actual audit x) := by
  rw [layout_eq,layout,Slots.Routed]
  refine ⟨[x],rfl,?_⟩
  intro r hr
  obtain ⟨u,rfl⟩ := bit hr
  rw [Slots.Routed]
  simp only [Slots.Channel.send,Slots.initial,List.nil_append]
  rw [show mask 0 [x] [u] = [x ^^ u] from rfl]
  cases h : audit [] [[x ^^ u]] with
  | none =>
    intro rs mem
    obtain ⟨_,v,eq⟩ := pair (r := [u] :: rs) (by
      rw [tapes]
      exact List.mem_flatMap.mpr ⟨[u],hr,List.mem_map.mpr ⟨rs,mem,rfl⟩⟩)
    have := (List.cons.inj eq).2
    subst rs
    rw [issued,h,observed]
    rfl
  | some m =>
    dsimp only
    rw [Slots.Routed]
    refine ⟨[x],by cases x <;> rfl,?_⟩
    intro b hb
    obtain ⟨v,rfl⟩ := bit hb
    rw [Slots.Routed]
    split
    · rename_i e
      intro rs mem
      obtain rfl := List.mem_singleton.mp mem
      rw [issued,h,observed]
      change audit (first [x ^^ u] (some m)) [m,[x ^^ v]] = none at e
      simp only [second,e]
      rfl
    · rename_i n e
      rw [Slots.Routed,issued,h,observed]
      change audit (first [x ^^ u] (some m)) [m,[x ^^ v]] = some n at e
      simp only [second,e]
      exact ⟨rfl,opened audit x u v m⟩

private theorem follows (audit : Auditor) (x : Bool) :
    Follows mask coins 2 (tree audit) (fun r => prefixView a (actual audit x r)) :=
  Slots.follows (routed audit x)

private theorem one (k : Nat) (m : Message) (len : m.length = 1) :
    Close (fun _ => True) 0 (coins.map (mask k m)) (coins.map (mask k [false])) := by
  obtain ⟨b,rfl⟩ := List.length_eq_one_iff.mp len
  have perm : (coins.map (mask k [b])).Perm (coins.map (mask k [false])) := by
    cases b
    · exact List.Perm.refl _
    · exact List.Perm.swap _ _ []
  exact ⟨perm.length_eq,fun test _ => by rw [perm.countP_eq test]; simp⟩

private theorem masks (audit : Auditor) :
    Hiding mask coins 0 (fun _ => True) (fun _ => True) 2 (tree audit) := by
  apply Slots.statistical (ss := layout) audit (Slots.initial []) 0
  intro w hw
  change w ∈ [1,1] at hw
  simp at hw
  subst w
  exact one

theorem private_prefix (audit : Auditor) (x : Bool) :
    Close (fun _ => True) 0
      ((tapes coins 2).map fun r => prefixView a (actual audit x r))
      ((tapes coins 2).map (sample mask (tree audit))) :=
  hidden (follows audit x) (masks audit)

private theorem fields (audit : Auditor) (x : Bool) (r : Tape) (hr : r ∈ tapes coins 2)
    (s : List Message) (pub : (prefixView a (actual audit x r)).2 = some s) :
    ∃ u v m n, s = [[x ^^ u],m,[x ^^ v],n] ∧
      witness (actual audit x r) = some [[x],[u],[x],[v]] := by
  obtain ⟨u,v,rfl⟩ := pair hr
  rw [issued,observed] at pub
  rw [issued]
  cases h : audit [] [[x ^^ u]] with
  | none => rw [h] at pub; contradiction
  | some m =>
    rw [h] at pub
    let log := first [x ^^ u] (some m)
    change [some [x ^^ u],some m,some [x ^^ v],audit log [m,[x ^^ v]]].mapM id = some s at pub
    cases e : audit log [m,[x ^^ v]] with
    | none => rw [e] at pub; contradiction
    | some n =>
      rw [e] at pub
      exact ⟨u,v,m,n,(Option.some.inj pub).symm,opened audit x u v m⟩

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
    (normalize graph).openTranscript mask [[x ^^ u],m,[x ^^ v],n] [[x],[u],[x],[v]] =
      some [[x],m,[x],n] := by
  cases x <;> cases u <;> cases v <;> with_unfolding_all rfl

private theorem verdict (x : Bool) (m n : Message) :
    (normalize graph).decide [[x],m,[x],n] = ((m.length == 1) && (n.length == 1)) := by
  cases m with
  | nil => cases x <;> with_unfolding_all rfl
  | cons b bs =>
    cases bs with
    | cons => cases x <;> with_unfolding_all rfl
    | nil =>
      cases n with
      | nil => cases x <;> with_unfolding_all rfl
      | cons c cs => cases cs <;> cases x <;> with_unfolding_all rfl

private theorem concealed : (normalize graph).conceal .mask mask = .ok a := by rfl
private theorem composed : a.recurse outer = .ok protocol := by rfl

private theorem complete (audit : Auditor) (x : Bool) (r : Tape) (hr : r ∈ tapes coins 2)
    (s : List Message) (pub : (prefixView a (actual audit x r)).2 = some s) :
    result audit (give x r) (actual audit x r) =
      step audit (actual audit x r).2.2 s (valid s) := by
  obtain ⟨u,v,m,n,rfl,priv⟩ := fields audit x r hr s pub
  rw [report,pub,priv]
  change step _ _ _ (a.check [[x ^^ u],m,[x ^^ v],n] [[x],[u],[x],[v]]) = _
  simp only [check_graph concealed,restore_ok,Option.any_some,verdict]
  simp only [valid,layout,Slots.sized,Bool.and_true]

private def honest (x : Bool) (xs : List Message) :=
  ∃ b c : Bool, xs = [[x],[b],[x],[c]]

private theorem generated (x : Bool) (xs : List Message)
    (good : Slots.Generated (give x []) (normalize graph).slots 0 [] xs) : honest x xs := by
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
    ((normalize graph).project xs).countP (fun e => e.1.isSome) =
      if x then 2 else 1 := by
  obtain ⟨b,c,rfl⟩ := h
  cases x <;> with_unfolding_all rfl

private theorem perfect (x : Bool) (xs : List Message) (h : honest x xs) :
    (Normalize.replay graph Fin.elim0).run
      ((normalize graph).project xs) = some ((fun _ => [true]),[]) := by
  obtain ⟨b,c,rfl⟩ := h
  have ok := (verdict x [b] [c]).trans (show _ = true from rfl)
  have accepted := (Normalize.replay_iff graph _ ((normalize graph).canonical_of_decide _ ok)).mp ok
  have empty (f : Fin 0 → Message) : f = Fin.elim0 := by funext i; exact Fin.elim0 i
  rwa [empty (fun i => [[x],[b],[x],[c]][i.val]?.getD [])] at accepted

private def reject (audit : Auditor) (log : View) (s : List Message) := step audit log s false
private def accept (audit : Auditor) (log : View) (s : List Message) (_ : Unit) :=
  step audit log s true

def simulate (audit : Auditor) :=
  ((tapes coins 2).map (sample mask (tree audit))).flatMap fun h =>
    [()].map (resume valid 1 reject accept audit h)

/-- Both challenges may be malformed or refused, and each can depend on
    everything delivered so far. The simulator never gets the private bit. -/
theorem private_bit {A : Type} (auditor : A → Auditor) (efficient : List View → Prop)
    (small : ∀ i, efficient (simulate (auditor i))) :
    Private (Dist := List)
      (fun i (x : Bool) =>
        views "V" protocol (auditor i) (Fin.elim0 : Fin 0 → Message)
          (tapes coins 2) [()] (fun r _ => give x r))
      (fun _ => True) efficient (Close (fun _ => True) 0) := by
  refine Slots.private_normalize concealed composed auditor (fun _ : Bool => True) Fin.elim0
    coins [()] (fun x => give x []) give (fun x r _ => give x r) 1
    (reject ∘ auditor) (accept ∘ auditor) (fun _ => True) (fun _ => True)
    (fun _ => True) efficient 0 0 (fun i => masks (auditor i))
    (fun x _ ms good => perfect x ms (generated x ms good))
    (fun i x _ => routed (auditor i) x) small (by intros; trivial) (by intros; rfl)
    ?_ ?_ ?_
  all_goals dsimp only [Function.comp_apply]
  · intro i x _ r hr s pub ok _
    have eq := complete (auditor i) x r hr s pub
    change valid s = true at ok
    rw [ok] at eq
    dsimp only [result,actual] at eq
    simp only [List.map_singleton,accept,eq]
    simp [Close]
  · intro i x _ r hr s pub bad t _
    have eq := complete (auditor i) x r hr s pub
    change valid s = false at bad
    rw [bad] at eq
    dsimp only [result,actual] at eq
    exact eq
  · intro i x _ r _ missing t _
    have eq := report (auditor i) (give x r) (actual (auditor i) x r)
    dsimp only [result,actual] at eq
    rw [missing] at eq
    rw [eq]
    rfl

-- Withhold only the second private reply, leaving the padding coins
-- available. Even the second challenge now distinguishes the branches.
private def missing (x : Bool) (r : Tape) : Supply Input := fun i {_ _} q =>
  if i == 3 then none else give x r i q

private def reached : View → Bool
  | .action .. :: _ => true
  | _ => false

theorem distinguish (x u v : Bool) :
    reached (run "V" a.body (fun _ _ => some [true]) (missing x [[u],[v]])
      (start Fin.elim0)).2.2 = !x := by
  rw [split_run]
  have eq : run "V" (cut a.body).2.1 (fun _ _ => some [true]) (missing x [[u],[v]])
      (start Fin.elim0) = delivered x u (some [true]) := by with_unfolding_all rfl
  rw [eq]
  cases x <;> with_unfolding_all rfl

private def interrupted (audit : Auditor) (x : Bool) :=
  views "V" protocol audit (Fin.elim0 : Fin 0 → Message)
    (tapes coins 2) [()] (fun r _ => missing x r)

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
  have eq : protocol = a.body.pipe (outer a.publicSize a.privateSize a.check) := by rfl
  simp only [test,eq,run_pipe,outer_tail]
  unfold probe
  exact distinguish x u v

private theorem deliveries (x : Bool) :
    (interrupted probe x).countP test = if x then 0 else 4 := by
  let f := fun r => (run "V" protocol probe (missing x r) (start Fin.elim0)).2.2
  have eq : interrupted probe x = (tapes coins 2).map f := by
    simp only [interrupted,views,List.map_singleton,← List.map_eq_flatMap,f]
  rw [eq,List.countP_map]
  have each : ∀ r ∈ tapes coins 2, (test ∘ f) r = !x := by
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

end Rounds.Examples.Privacy
