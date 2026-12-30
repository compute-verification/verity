module

public import security.Properties.Slots
public import security.Proofs.Protocols.Conceal

/-! Correctness of the concealed compiler for the actual auditor channel. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Rounds.Recursion.Slots
open Verity Normalized Protocol
variable {I : Inputs} {p v : Party} {n s w k : Nat} {X Y : Type}
    {ss : Layout I p v} {a : Protocol.Concealed I p v n} {commit : Commit}
    {key : Nat → I p Message} {ports : Ports X}
    {randomness : List Message} {audit : Auditor} {supply : Supply I}

private abbrev Body (I : Inputs) (X : Type) (s w : Nat) :=
  Protocol I X (Fin s ⊕ Fin w)

private def read (env : X → Option Message) (refs : List X) := (refs.map env).mapM id

private def extend (env : X → Option Message) (m : Option Message) :=
  Sum.elim env (fun _ : Unit => m)

private theorem step {j : Nat} {op : Protocol.Op I .any j} {args : Fin j → X}
    {rest : Protocol I (X ⊕ Unit) Y}
    {env : X → Option Message} {i : Nat} {log : View} :
    run v (.letOp (.action op) args rest) audit supply (env,i,log) =
      let out := observe v audit supply op ((List.ofFn (env ∘ args)).mapM id) (i,log)
      run v rest audit supply (extend env out.1,out.2) := by
  rfl

private theorem fetch (env : X → Option Message) (l : List X) :
    (List.ofFn (env ∘ l.get)).mapM id = read env l := by
  have h : List.ofFn l.get = l := by
    apply List.ext_getElem <;> simp
  rw [← List.map_ofFn,h]
  rfl

private theorem output (env : X → Option Message) (l : List X) (h : s = l.length) :
    (List.ofFn (env ∘ (l.get ∘ Fin.cast h))).mapM id = read env l := by
  subst s
  exact fetch env l

private theorem initial_read (inputs : Fin n → Message) :
    read (some ∘ inputs) (List.finRange n) = some (List.ofFn inputs) := by
  have h : (List.finRange n).map (some ∘ inputs) = (List.ofFn inputs).map some := by
    apply List.ext_getElem <;> simp
  unfold read
  rw [h]
  generalize List.ofFn inputs = l
  induction l <;> simp_all

private theorem append {l : List X} {lift : X → Y}
    {env : X → Option Message} {env' : Y → Option Message}
    (eq : env' ∘ lift = env) (tail : List Y) :
    read env' (l.map lift ++ tail) = (do
      let xs ← read env l
      let ys ← read env' tail
      pure (xs ++ ys)) := by
  rw [read,List.map_append,List.map_map,eq,List.mapM_append]
  rfl

theorem combined_first {first late : Supply I} {j : Nat} (hj : j < 3 * depth ss) :
    @combined I p v ss first late j = @first j := by
  funext q α req
  simp [combined,hj]

theorem feeds {blind : Nat → Message → Provider I Id}
    (put : ∀ j r, blind j r (key j) = some r) (source : Supply I) (d : Nat) :
    Feeds source key 0 d (prefixSupply source blind) := by
  constructor
  · intro rs j _ α req
    simp [prefixSupply]
  · intro rs j _ r hr
    simp [prefixSupply,show (3*j+1)/3 = j by omega, show (3*j+1)%3 = 1 by omega,hr,put]

private theorem advance {first : Schedule.Tape → Supply I} {d : Nat}
    (feed : Feeds supply key k (d+1) first) (r : Message) :
    Feeds supply key (k+1) d (fun rs => first (r :: rs)) := by
  constructor
  · intro rs j hj α req
    rw [show k+1+j = k+(j+1) by omega]
    exact feed.reply (r :: rs) (j+1) (by omega) req
  · intro rs j hj u hu
    rw [show k+1+j = k+(j+1) by omega]
    exact feed.blindAt (r :: rs) (j+1) (by omega) u hu

private theorem blocked {body : Body I X a.publicSize a.privateSize}
    (built : routeSlots key commit a.publicSize a.privateSize ss k ports = .ok body)
    (ne : p ≠ v) (audit : Auditor) (supply : Supply I)
    {env : X → Option Message} (i : Nat) (log : View)
    (hist : read env ports.history = none) (pub : read env ports.statement = none)
    (wait : read env ports.pending = none) :
    prefixView a (run v body audit supply (env,i,log)) =
      (List.replicate (skips ss) .skip ++ log,none) := by
  induction ss generalizing X k i log with
  | nil =>
    rw [routeSlots] at built
    split at built <;> try contradiction
    split at built <;> try contradiction
    rename_i hs hw
    cases built
    exact Prod.ext rfl ((output _ _ hs).trans pub)
  | cons slot ss ih =>
    cases slot with
    | challenge slot active =>
      simp only [routeSlots,Slot.action,Bind.bind,Except.bind,pure,Except.pure] at built
      split at built <;> try contradiction
      rename_i rest eq
      cases built
      rw [step,fetch,wait]
      have next := ih eq (env := extend env none) i (.skip :: log)
      simp only [Ports.challenge,append (env := env) (env' := extend env none)
        (lift := Sum.inl) rfl,hist,pub] at next
      have len : skips (.challenge slot active :: ss) = skips ss + 1 := by
        simp [skips,Slot.challenge?]
      rw [len,List.replicate_succ']
      simp only [List.append_assoc,List.singleton_append]
      simp only [observe,Protocol.Op.party_atParty,beq_self_eq_true,ite_true]
      exact next rfl rfl rfl
    | reply width req active f =>
      simp only [routeSlots,Slot.action,Bind.bind,Except.bind,pure,Except.pure] at built
      split at built <;> try contradiction
      rename_i rest eq
      cases built
      rw [step,fetch,hist]
      let env' := extend (extend (extend env none) none) none
      have next := ih eq (env := env') i log
      simp only [Ports.reply,append (env := env) (env' := env')
        (lift := fun x => Sum.inl (Sum.inl (Sum.inl x))) rfl,hist,pub,wait] at next
      have len : skips (.reply width req active f :: ss) = skips ss := by simp [skips,Slot.challenge?]
      rw [len]
      simp only [step,observe,Protocol.Op.party_atParty,Protocol.Op.ofFn,beq_eq_false_iff_ne.mpr ne,Bool.false_eq_true,ite_false]
      exact next rfl rfl rfl

private theorem send {α : Type} {width : Nat} {req : I p α}
    {active : List Message → Bool} {f : α → List Message → Option Message}
    {env : X → Option Message} {xs : List Message} {m r : Message} {log : View}
    {rest : Protocol I (((X ⊕ Unit) ⊕ Unit) ⊕ Unit) Y}
    {first : Supply I}
    (ne : p ≠ v) (hist : read env ports.history = some xs)
    (good : answer supply k width req active f xs = some m)
    (ask : first (3*k) req = supply k req) (blindAt : first (3*k+1) (key k) = some r) :
    let reply : Protocol.Op I .any ports.history.length := (.atParty p (.whenActive req active) (fun x ms =>
      match x with
      | none => some (List.replicate width false)
      | some y => (f y ms).bind (Message.sized width)))
    let sample : Protocol.Op I .any 1 := (.atParty p (.ask (key k)) (fun x _ => some x))
    let bindReply : Protocol.Op I .any 2 := .ofFn p .none fun _ vs => some (commit k (vs 0) (vs 1))
    run v (.letOp (.action reply) ports.history.get (.letOp (.action sample) (fun _ => .inr ())
      (.letOp (.action bindReply) #v[Sum.inl (.inr ()), .inr ()].get rest))) audit first (env,3*k,log) =
      run v rest audit first
        (extend (extend (extend env (some m)) (some r)) (some (commit k m r)),3*(k+1),log) := by
  intro reply sample bindReply
  have eq : reply.respond (first (3*k)) xs = some m := by
    simp only [reply,Protocol.Op.respond,PrivateInput.respond]
    rw [answer,← ask] at good
    split <;> rename_i h <;> simp only [h] at good <;> exact good
  have blind : sample.respond (first (3*k+1)) [m] = some r := by
    change (first (3*k+1) (key k)).bind (fun x => some x) = some r
    rw [blindAt]
    rfl
  rw [step,fetch,hist]
  have party : reply.party = p := rfl
  simp only [observe,party,beq_eq_false_iff_ne.mpr ne,Bool.false_eq_true,ite_false,
    Option.bind,eq]
  change run v (.letOp (.action sample) _ _) audit first (extend env (some m),3*k+1,log) = _
  rw [step]
  have party' : sample.party = p := rfl
  simp only [observe,party',beq_eq_false_iff_ne.mpr ne,Bool.false_eq_true,ite_false]
  change run v (.letOp (.action bindReply) _ _) audit first
    (extend (extend env (some m)) (sample.respond (first (3*k+1)) [m]),3*k+2,log) = _
  rw [blind,step,show 3*(k+1) = 3*k+2+1 by omega]
  have party'' : bindReply.party = p := rfl
  simp only [observe,party'',beq_eq_false_iff_ne.mpr ne,Bool.false_eq_true,ite_false]
  rfl

private theorem deliveries {body : Body I X a.publicSize a.privateSize}
    (built : routeSlots key commit a.publicSize a.privateSize ss k ports = .ok body)
    (ne : p ≠ v) {first : Schedule.Tape → Supply I} {env : X → Option Message}
    {h : Channel} {xs ws : List Message}
    (feed : Feeds supply key k (depth ss) first)
    (hist : read env ports.history = some xs) (pub : read env ports.statement = some h.statement)
    (priv : read env ports.witness = some ws) (wait : read env ports.pending = some h.pending) :
    Routed a commit randomness audit supply ss k h xs ws
      (fun rs => run v body audit (first rs) (env,3*k,h.log)) := by
  induction ss generalizing X k first h xs ws with
  | nil =>
    rw [routeSlots] at built
    split at built <;> try contradiction
    split at built <;> try contradiction
    rename_i hs hw
    cases built
    exact ⟨Prod.ext rfl ((output _ _ hs).trans pub),(output _ _ hw).trans priv⟩
  | cons slot ss ih =>
    cases slot with
    | reply width req active f =>
      simp only [routeSlots,Slot.action,Bind.bind,Except.bind,pure,Except.pure] at built
      split at built <;> try contradiction
      rename_i rest eq
      cases built
      rw [show depth (.reply width req active f :: ss) = depth ss + 1 by
        simp [depth,Slot.challenge?]] at feed
      rw [Routed]
      split
      · rename_i refused
        intro rs _
        have ask := feed.reply rs 0 (by omega) req
        rw [Nat.add_zero] at ask
        have fail : (Protocol.Op.respond (n := ports.history.length)
            (.atParty p (.whenActive req active) (fun x ms => match x with
              | none => some (List.replicate width false)
              | some y => (f y ms).bind (Message.sized width))) (first rs (3*k)) xs) = none := by
          simp only [Protocol.Op.respond,PrivateInput.respond]
          rw [answer,← ask] at refused
          split <;> rename_i h <;> simp only [h] at refused <;> exact refused
        rw [step,fetch,hist]
        simp only [observe,Protocol.Op.party_atParty,beq_eq_false_iff_ne.mpr ne,Bool.false_eq_true,ite_false,
          show ∀ f : List Message → Option Message, (some xs).bind f = f xs from fun _ => rfl]
        erw [fail]
        let env' := extend (extend (extend env none) none) none
        have next := blocked eq ne audit (first rs) (env := env') (3*k+1) h.log
        simp only [Ports.reply,append (env := env) (env' := env')
          (lift := fun x => Sum.inl (Sum.inl (Sum.inl x))) rfl,hist,pub,wait] at next
        simp only [step,observe,Protocol.Op.party_atParty,Protocol.Op.ofFn,beq_eq_false_iff_ne.mpr ne,Bool.false_eq_true,ite_false]
        exact next rfl rfl rfl
      rename_i m ok
      intro r _
      let env' := extend (extend (extend env (some m)) (some r)) (some (commit k m r))
      have next := ih eq (env := env') (h := h.send (commit k m r)) (xs := xs ++ [m]) (ws := ws ++ [m,r])
        (advance feed r)
      simp only [Ports.reply,Channel.send,append (env := env) (env' := env')
        (lift := fun x => Sum.inl (Sum.inl (Sum.inl x))) rfl,hist,pub,priv,wait] at next
      refine Eq.mpr (congrArg (Routed a commit randomness audit supply ss (k+1)
        (h.send (commit k m r)) (xs ++ [m]) (ws ++ [m,r])) ?_) (next rfl rfl rfl rfl)
      funext rs
      exact send ne hist ok (feed.reply (r :: rs) 0 (by omega) req)
        (feed.blindAt (r :: rs) 0 (by omega) r rfl)
    | challenge slot active =>
      simp only [routeSlots,Slot.action,Bind.bind,Except.bind,pure,Except.pure] at built
      split at built <;> try contradiction
      rename_i rest eq
      cases built
      rw [show depth (.challenge slot active :: ss) = depth ss by simp [depth,Slot.challenge?]] at feed
      rw [Routed]
      simp only [step,fetch,wait,observe,Protocol.Op.party_atParty,beq_self_eq_true,ite_true]
      split
      · rename_i refused
        intro rs _
        rw [refused]
        apply blocked eq ne
        all_goals
          simp only [Ports.challenge,append (env := env) (env' := extend env none)
            (lift := Sum.inl) rfl,hist,pub]
          rfl
      · rename_i m issued
        rw [issued]
        apply ih eq feed
        all_goals
          simp only [Ports.challenge,Channel.answer,append (env := env) (env' := extend env (some m))
            (lift := Sum.inl) rfl,hist,pub]
          first | rfl | (rw [read,List.map_map]; exact priv)

private theorem compiled {b : Normalized I p v n} (built : b.conceal key commit = .ok a) :
    p ≠ v ∧ routeSlots key commit a.publicSize a.privateSize b.slots 0
      ⟨List.finRange n,List.finRange n,[],List.finRange n⟩ = .ok a.body := by
  simp only [Normalized.conceal,Bind.bind,Except.bind,pure,Except.pure] at built
  repeat' first | contradiction | split at built
  all_goals
    cases built
    constructor
    · simp_all
    · assumption

/-- The actual graph routes every opening and challenge as specified,
    for any auditor. No totality or hiding assumption is needed. -/
theorem routed {b : Normalized I p v n} (built : b.conceal key commit = .ok a)
    (audit : Auditor) (inputs : Fin n → Message) {first : Schedule.Tape → Supply I}
    (feed : Feeds supply key 0 (depth b.slots) first) :
    Routed a commit randomness audit supply b.slots 0 (initial (List.ofFn inputs))
      (List.ofFn inputs) [] (fun rs => run v a.body audit (first rs) (start inputs)) := by
  obtain ⟨ne,eq⟩ := compiled built
  exact deliveries eq ne feed (initial_read inputs) (initial_read inputs) rfl (initial_read inputs)

private theorem route_counts {body : Body I X s w}
    (built : routeSlots key commit s w ss k ports = .ok body) (ne : p ≠ v) :
    body.actions.length = 3 * depth ss + skips ss ∧
      verifierTurns v body.actions = skips ss := by
  induction ss generalizing X k with
  | nil =>
    rw [routeSlots] at built
    repeat' first | contradiction | split at built
    cases built
    exact ⟨rfl,rfl⟩
  | cons slot ss ih =>
    cases slot <;>
      simp only [routeSlots,Slot.action,Bind.bind,Except.bind,pure,Except.pure] at built <;>
      split at built <;> try contradiction
    all_goals
      rename_i eq
      cases built
      obtain ⟨len,turns⟩ := ih eq
      unfold verifierTurns at turns
      simp [Dataflow.actions_action,len,verifierTurns,turns,Protocol.Op.ofFn,ne,depth,skips,
        Slot.challenge?] at * <;> omega

/-- Exact reserved action counts. These count operation nodes, including
    skips. They do not price local work or recomputation. -/
theorem conceal_counts {b : Normalized I p v n} (built : b.conceal key commit = .ok a) :
    a.body.actions.length = 3 * depth b.slots + skips b.slots ∧
      verifierTurns v a.body.actions = skips b.slots :=
  route_counts (compiled built).2 (compiled built).1

-- The compiler emits only actions and a return. Count prover actions
-- syntactically, even those skipped on a particular execution.
private inductive Budget (v : Party) : {X : Type} →
    Protocol I X Y → Nat → Prop where
  | ret {X : Type} {refs : Y → X} : Budget v (.ret refs) 0
  | ask {X : Type} {n : Nat} {op : Protocol.Op I .any n} {args : Fin n → X} {rest d} :
    op.party = v → Budget v rest d → Budget v (.letOp (.action op) args rest) d
  | send {X : Type} {n : Nat} {op : Protocol.Op I .any n} {args : Fin n → X} {rest d} :
    Budget v rest d → Budget v (.letOp (.action op) args rest) (d+1)

private theorem budget {body : Body I X s w}
    (built : routeSlots key commit s w ss k ports = .ok body) :
    Budget v body (3 * depth ss) := by
  induction ss generalizing X k with
  | nil =>
    rw [routeSlots] at built
    repeat' first | contradiction | split at built
    cases built
    exact .ret
  | cons slot ss ih =>
    cases slot <;>
      simp only [routeSlots,Slot.action,Bind.bind,Except.bind,pure,Except.pure] at built <;>
      split at built <;> try contradiction
    · rename_i eq
      cases built
      simp only [depth,List.countP_cons,Slot.challenge?,Option.isNone_none,ite_true,Nat.mul_succ]
      exact .send (.send (.send (ih eq)))
    · rename_i eq
      cases built
      simp [depth,Slot.challenge?]
      exact .ask rfl (ih eq)

private theorem independent {body : Protocol I X Y} {d : Nat}
    (bound : Budget v body d) (other : Supply I) {i : Nat}
    (agree : ∀ j, j < i+d → @supply j = @other j) (env : X → Option Message) (log : View) :
    run v body audit supply (env,i,log) = run v body audit other (env,i,log) := by
  induction bound generalizing i log with
  | ret => rfl
  | @ask _ _ op args rest d party _ ih =>
    rw [step,step]
    simp only [observe,party,beq_self_eq_true,ite_true]
    cases (List.ofFn (env ∘ args)).mapM id <;> exact ih agree _ _
  | @send _ _ op args rest d _ ih =>
    rw [step,step]
    have eq := agree i (by omega)
    simp only [observe,eq]
    split
    · cases (List.ofFn (env ∘ args)).mapM id <;> exact ih (i := i) (fun j hj => agree j (by omega)) _ _
    · apply ih
      intro j hj
      cases h : (List.ofFn (env ∘ args)).mapM id <;> rw [h] at hj <;> simp at hj <;> apply agree <;> omega

/-- The outer tape may change the provider arbitrarily after the last
    reserved prover action, even when the auditor stops early. -/
theorem stable {b : Normalized I p v n} (built : b.conceal key commit = .ok a)
    (audit : Auditor) (inputs : Fin n → Message) {first joint : Supply I}
    (agree : ∀ j, j < 3 * depth b.slots → @joint j = @first j) :
    run v a.body audit joint (start inputs) = run v a.body audit first (start inputs) :=
  independent (budget (compiled built).2) first (i := 0) (by simpa using agree) _ _

private theorem fits (key : Nat → I p Message) (commit : Commit) (ss : Layout I p v)
    (ports : Ports X) (k : Nat) (hs : s = ports.statement.length + ss.length)
    (hw : w = ports.witness.length + 2 * depth ss) :
    ∃ body, routeSlots key commit s w ss k ports = .ok body := by
  induction ss generalizing X k with
  | nil =>
    simp [depth] at hs hw
    simp [routeSlots,hs,hw]
  | cons slot ss ih =>
    cases slot with
    | reply width req active f =>
      obtain ⟨body,eq⟩ := ih ports.reply (k+1)
        (by simp [Ports.reply,hs]; omega)
        (by simp [Ports.reply,hw,depth,Slot.challenge?]; omega)
      simp [routeSlots,eq,Bind.bind,Except.bind,pure,Except.pure]
    | challenge slot active =>
      obtain ⟨body,eq⟩ := ih ports.challenge k
        (by simp [Ports.challenge,hs]; omega)
        (by simp [Ports.challenge,hw,depth,Slot.challenge?])
      simp [routeSlots,eq,Bind.bind,Except.bind,pure,Except.pure]

/-- No additional syntactic admissibility test on the inner argument. -/
theorem conceal_iff (b : Normalized I p v n) (key : Nat → I p Message) (commit : Commit) :
    (∃ a, b.conceal key commit = .ok a) ↔ p ≠ v := by
  refine ⟨fun ⟨_,h⟩ => (compiled h).1,fun ne => ?_⟩
  obtain ⟨body,eq⟩ := fits (s := n+b.slots.length) (w := 2 * depth b.slots) key commit
    b.slots ⟨List.finRange n,List.finRange n,[],List.finRange n⟩ 0 (by simp) (by simp)
  unfold depth at eq
  simp [Normalized.conceal,ne,eq,Bind.bind,Except.bind,pure,Except.pure]

open Evidence

private def concatenate (pre rest : Option (List Message)) : Option (List Message) := do
  return (← pre) ++ (← rest)

private theorem snoc (pre : Option (List Message)) (m : Option Message)
    (rest : Option (List Message)) :
    concatenate (concatenate pre ([m].mapM id)) rest =
      concatenate pre (do return (← m) :: (← rest)) := by
  cases pre <;> cases m <;> cases rest <;> simp [concatenate]

/-- The public output wires select the actual commitment and challenge
    deliveries. No honesty assumption on *any* of the three prover actions. -/
private theorem delivered {body : Body I X s w} {answers : Execution.Answers I}
    {env : X → Option Message} {log : Log} {out : Fin s ⊕ Fin w → Option Message}
    (built : routeSlots key commit s w ss k ports = .ok body)
    (played : Execution.Played answers body env log out) (suffix : Log) :
    (List.ofFn (out ∘ Sum.inl)).mapM id =
      concatenate (read env ports.statement) (messages .sealed ss (log ++ suffix)) := by
  induction ss generalizing X k log with
  | nil =>
    rw [routeSlots] at built
    split at built <;> try contradiction
    split at built <;> try contradiction
    rename_i hs hw
    cases built
    obtain ⟨rfl,rfl⟩ := Execution.Played.ret.mp played
    change (List.ofFn (env ∘ (ports.statement.get ∘ Fin.cast hs))).mapM id = _
    rw [output]
    simp [messages,concatenate]
  | cons slot ss ih =>
    cases slot <;>
      simp only [routeSlots,Slot.action,Bind.bind,Except.bind,pure,Except.pure] at built <;>
      split at built <;> try contradiction
    · rename_i eq
      cases built
      obtain ⟨_,_,rfl,r1⟩ := Execution.Played.step.mp played
      obtain ⟨_,_,rfl,r2⟩ := Execution.Played.step.mp r1
      obtain ⟨_,_,rfl,r3⟩ := Execution.Played.step.mp r2
      rw [ih eq r3]
      simp only [Ports.reply,List.cons_append,messages]
      rw [append (env := env) (lift := fun x => Sum.inl (Sum.inl (Sum.inl x))) rfl]
      exact snoc _ _ _
    · rename_i eq
      cases built
      obtain ⟨_,_,rfl,r1⟩ := Execution.Played.step.mp played
      rw [ih eq r1]
      simp only [Ports.challenge,List.cons_append,messages]
      rw [append (env := env) (lift := Sum.inl) rfl]
      exact snoc _ _ _

theorem statement_eq {b : Normalized I p v n} {outer : Protocol.Outer I} {g : Protocol I (Fin n) Unit}
    (concealed : b.conceal key commit = .ok a) (built : a.recurse outer = .ok g)
    (answers : Execution.Answers I) (inputs : Fin n → Message) :
    let log := ((Execution.play answers g (some ∘ inputs)).run []).2
    statement a answers inputs = (messages .sealed b.slots log).map (List.ofFn inputs ++ ·) := by
  have pipe : g = (outer a.publicSize a.privateSize a.check).comp a.body := by
    simp only [Protocol.Concealed.recurse,Bind.bind,Except.bind,pure,Except.pure] at built
    repeat' first | contradiction | split at built
    all_goals cases built; rfl
  let pre := (Execution.play answers a.body (some ∘ inputs)).run []
  obtain ⟨suffix,eq⟩ := Execution.play_extends answers
    (outer a.publicSize a.privateSize a.check) pre.1 pre.2
  have log : ((Execution.play answers g (some ∘ inputs)).run []).2 = pre.2 ++ suffix := by
    rw [pipe]
    simp only [Execution.play,interactFlow,Dataflow.foldActions_comp]
    exact eq
  have main := delivered (compiled concealed).2 (Execution.played answers a.body (some ∘ inputs)) suffix
  rw [initial_read] at main
  dsimp only
  rw [log]
  refine main.trans ?_
  change concatenate (some (List.ofFn inputs)) (messages .sealed b.slots (pre.2 ++ suffix)) = _
  cases messages .sealed b.slots (pre.2 ++ suffix) <;> rfl

end Rounds.Recursion.Slots
