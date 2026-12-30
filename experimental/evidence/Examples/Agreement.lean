module

public import evidence.Proofs.Reference.Matrix
public import security.Proofs.Protocols.Policy
public import evidence.Examples.Rounds.Period

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

namespace Rounds.Examples.Matrix
open Verity Verity.Matrix

theorem pinnedInputs (d : Commitments) (reg : Registration) (eq : right reg = registered d) :
    Security.Registered reg (fun i : Fin 8 => registeredAt (i.castAdd 8)) (inputRoot d) := by
  intro g i h
  have hg := (registeredAt_iff _ _).mp h
  have same : g = Fin.natAdd 4 i := Fin.ext (congrArg (@Fin.val 16) hg)
  subst g
  change List.ofFn (pack fun i => Vector.ofFn (reg i)).get =
    List.ofFn (pack fun i : Fin 4 => Vector.ofFn (inputRoot d (Fin.natAdd 4 i))).get at eq
  have decoded := congrArg (unpack 64) eq
  simp only [unpack_ofFn,Option.some.injEq] at decoded
  have e := congrArg (fun x => Verity.word (n := 4) (w := 16) x i) decoded
  simpa only [word_pack,get_ofFn] using e.symm

theorem workProduct (d : Commitments) (xs : List Message) (ok : checkWork batch.positions d xs = true) :
    ∃ (s f a r : Message) (q : Bits 2) (i : Fin 4) (salt : Bits 8) (formed : Bits 64),
      xs = [s,f,a,r] ∧ unpack 2 a = some q ∧ batch.positions[(first q).val]? = some i ∧
      unpack 8 s = some salt ∧ unpack 64 f = some formed ∧
      value (Verity.word (n := 4) formed i) = (Pearl.honest salt (byte ∘ operands d) i).1 ∧
      value (outputRoot d i) = result (operands d) i := by
  unfold checkWork at ok
  split at ok <;> try contradiction
  rename_i s f a r
  split at ok <;> try contradiction
  rename_i salt formed i reply eq
  have tileEq := of_decide_eq_true (Bool.and_eq_true_iff.mp ok).2
  have product := Pearl.checkTile_correct (Bool.and_eq_true_iff.mp ok).2
  have words := List.all_eq_true.mp (Bool.and_eq_true_iff.mp ok).1
  simp only [bind,Option.bind_eq_some_iff,Option.pure_def,Option.some.injEq,Prod.mk.injEq] at eq
  obtain ⟨_,hs,_,hf,q,hq,j,pick,_,_,rfl,rfl,rfl,_⟩ := eq
  refine ⟨s,f,a,r,q,j,_,_,rfl,hq,pick,hs,hf,?_⟩
  have same (k : Fin 6) := congrArg (unpack 16) (eq_of_beq (words k (List.mem_finRange _)))
  simp only [unpack_ofFn,Option.some.injEq] at same
  constructor
  · have raw := congrArg Prod.fst tileEq
    simp only [Function.comp_apply] at raw
    rw [← same 4] at raw
    refine raw.trans ?_
    apply congrArg (fun x => (Pearl.tile _ j x).1)
    funext k
    apply congrArg value
    simpa only [Fin.addCases_left,Function.comp_apply] using (same (k.castAdd 2)).symm
  simp only [Function.comp_apply] at product
  rw [← same 5,← same 0,← same 1,← same 2,← same 3] at product
  exact product

theorem sampledStep (d : Commitments) (xs : List Message) (ok : checkFrames d xs = true) :
    ∃ a m b u w i mid, xs = [a,m,[b],u,w] ∧ selected a = some i ∧ unpack 16 m = some mid ∧
      let t := tile (operands d) i
      if b then t 1 * t 3 + value mid = value (outputRoot d i)
      else t 0 * t 2 = value mid := by
  unfold checkFrames at ok
  split at ok <;> try contradiction
  rename_i a m b u w
  split at ok <;> try contradiction
  rename_i i mid eq
  simp only [bind,Option.bind_eq_some_iff,Option.pure_def,Option.some.injEq,Prod.mk.injEq] at eq
  obtain ⟨i,hi,mid,hm,rfl,rfl⟩ := eq
  refine ⟨a,m,b,u,w,i,mid,rfl,hi,hm,?_⟩
  have arith := eq_of_beq (Bool.and_eq_true_iff.mp ok).2
  cases b
  · let t := tile (operands d) i
    change t 0 * t 2 + 0 = value mid at arith
    simpa using arith
  · exact arith
open Verity.Properties

set_option maxRecDepth 4096 in
/-- One four-party period with the transparent base argument. -/
def direct : RoundList Input := combined.toOption.get (by with_unfolding_all rfl)

/-- Positions here belong to the children. The compiler supplies their
    locations in the joint history. Each child reads the declaration at 0. -/
private def schedules := audits.bind fun gs =>
  gs.mapM fun (name,g) => (lower g).map fun rs => (name,rs)
private def labelled := schedules.toOption.get (by with_unfolding_all rfl)
private def checksList := labelled.map Prod.snd
private def auditIndex (name : String) := 2 + (labelled.map Prod.fst).idxOf name
-- Count the preceding turns, then the siblings still active on this turn.
-- The proofs below check every address against the emitted schedule.
private def position (lengths : List Nat) (k : Nat) : Nat → Nat
  | 0 => 0
  | i+1 => 1 + (lengths.map (min i)).sum + ((lengths.take k).filter (· > i)).length

private def atChild := position (1 :: proof.length :: checksList.map List.length)
def spotAt := atChild 1
def regAt := atChild (auditIndex "registration")
def workAt := atChild (auditIndex "compute")
def memoryAt := atChild (auditIndex "memory")
def linkAt := atChild (auditIndex "network")

-- The two memory checks share a single attester input under the declaration.
private def probe (k i : Nat) :=
  let children := [(lower space).toOption.get (by rfl), (lower bandwidth).toOption.get (by rfl)]
  memoryAt (1 + position (children.map List.length) k i)
def readAt := probe 0
def passAt := probe 1

private theorem singleton {m : History} {i : Nat} {b : Message} {xs : List Message}
    (read : [i].mapM (fun j => m[j]?.join) = some xs) (ok : (xs == [b]) = true) :
    m[i]?.join = some b := by
  have eq := eq_of_beq ok
  subst xs
  cases h : m[i]?.join <;> simp [List.mapM_cons,h] at read ⊢
  exact read

def passes (m : History) (ids : List Nat) (check : List Message → Bool) :=
  ∃ xs, ids.mapM (fun j => m[j]?.join) = some xs ∧ check xs = true

def timed {X : Type} {n : Nat} (t : RunInputs Input n) (m : History)
    (i : Nat) (req : Input "A" X) (ids : List Nat) (f : X → Store.Data → List Message → Bool)
    (rows : Store.Data) :=
  ∃ x, t.input i req = some x ∧ passes m ids (f x rows)

private theorem measured {X : Type} {n : Nat} (t : RunInputs Input n) {m : History}
    (ran : Program.play direct "P" t.input t.reply = .ok m)
    {rows : Store.Data} (read : m[memoryAt 1]?.join.bind readStore = some rows)
    (i : Nat) (req : Input "A" X) (ids : List Nat) (f : X → Store.Data → List Message → Bool)
    (wire : direct[i]? = some ⟨"A",memoryAt 1 :: ids,.ask req,
      fun x xs => some [onStatement readStore (f x) xs],false⟩)
    (yes : m[i]?.join = some [true]) : timed t m i req ids f rows := by
  obtain ⟨x,got,xs,args,ok⟩ := supplied t ran (by decide : ("A" : Party) ≠ "P") wire yes
  rw [List.mapM_cons] at args
  cases h : m[memoryAt 1]?.join <;> cases rest : ids.mapM (fun j => m[j]?.join) <;> simp [h,rest] at args
  subst xs
  simp only [h,Option.bind_some] at read
  exact ⟨x,got,_,rest,by simpa [onStatement,read] using ok⟩

/-- Facts established together by one decision. -/
structure Checks {n : Nat} (t : RunInputs Input n) (m : History) (d : Commitments) : Prop where
  played : Program.play direct "P" t.input t.reply = .ok m
  declared : m[0]?.join.bind readCommitments = some d
  spot : passes m [spotAt 1,spotAt 2,spotAt 3,spotAt 4,spotAt 5] (checkFrames d)
  work : passes m [workAt 1,workAt 2,workAt 3,workAt 4] (checkWork batch.positions d)
  policy : Security.Within circuit (fun g => (registeredAt g).isSome = true)
    (fun g => (⟨g.val % 4 / 2,by omega⟩ : Fin 2)) 4 2
  registration : ∃ reg, t.input (regAt 1) Input.registration = some reg ∧
    Security.Registered reg (fun i : Fin 8 => registeredAt (i.castAdd 8)) (inputRoot d)
  stored : m[memoryAt 1]?.join.bind readStore = some (operands d)
  firstRead : timed t m (readAt 3) (.read 0) [readAt 1,readAt 2] (checkRead 0) (operands d)
  secondRead : timed t m (readAt 6) (.read 1) [readAt 4,readAt 5] (checkRead 1) (operands d)
  bandwidth : timed t m (passAt 5) .pass [passAt 1,passAt 2,passAt 3,passAt 4] checkPass (operands d)
  link : ∃ obs, t.input (linkAt 1) Input.traffic = some obs ∧
    let window := Link.release 2 (some []) obs
    window.carry.isSome = true ∧ window.grid = Link.scheduled d

def decisionRound := direct.length - 1
private def joined := (direct[decisionRound]?.map Round.dependencies).getD []

set_option maxRecDepth 4096 in
theorem decisionIndex : fixtureDecision direct "P" "V" 0 = some decisionRound := by with_unfolding_all rfl

set_option maxRecDepth 2048 in
/-- Follow the verdict to each child in the same play. An interleaving
    changes the physical positions without changing the local claims. -/
theorem agreement {n : Nat} {Op : Nat → Type} (eval : ∀ {k}, Op k → Bits k → Bool)
    (P : Program Op n) (t : RunInputs Input n)
    (yes : (fixtureObserve eval direct "P" "V" 0 P t).verdict = some true) :
    ∃ m d, Checks t m d := by
  obtain ⟨j,m,which,ran,pos⟩ := fixturePositive eval P t yes
  rw [decisionIndex] at which
  cases which
  have v : ("V" : Party) ≠ "P" := by decide
  have all := conjuncts t ran v (ids := joined) (label := true) (by with_unfolding_all rfl) pos
  have top (k i : Nat) (h : joined.contains (atChild k (1+i)) = true) :=
    all _ (List.contains_iff_mem.mp h)
  have computeOk := conjuncts t ran v (ids := [workAt 5,workAt 6]) (label := false)
    (by with_unfolding_all rfl) (top (auditIndex "compute") 6 (by with_unfolding_all rfl))
  have memoryOk := conjuncts t ran v (ids := [passAt 6,readAt 8,memoryAt 16]) (label := false)
    (by with_unfolding_all rfl) (top (auditIndex "memory") 16 (by with_unfolding_all rfl))
  obtain ⟨d,read,h⟩ := checked t ran v (select := readCommitments) (check := checkFrames)
    (d := 0) (ids := [spotAt 1,spotAt 2,spotAt 3,spotAt 4,spotAt 5]) (label := false)
    (by with_unfolding_all rfl) (top 1 5 (by with_unfolding_all rfl))
  have atD (i : Nat) (ids : List Nat) (f : Commitments → List Message → Bool)
      (wire : direct[i]? = some {verdict "V" (0 :: ids) (onStatement readCommitments f) with output := false})
      (ok : m[i]?.join = some [true]) : passes m ids (f d) :=
    (checked t ran v wire).at_input read ok
  have pass := conjuncts t ran v (ids := [passAt 5]) (label := false)
    (by with_unfolding_all rfl) (memoryOk (passAt 6) (by simp))
  have probes := conjuncts t ran v (ids := [readAt 7]) (label := false)
    (by with_unfolding_all rfl) (memoryOk (readAt 8) (by simp))
  have reads := conjuncts t ran (by decide : ("A" : Party) ≠ "P") (ids := [readAt 3,readAt 6]) (label := false)
    (by with_unfolding_all rfl) (probes (readAt 7) (by simp))
  obtain ⟨_,args,ok⟩ := atD (memoryAt 16) [memoryAt 1] (fun s xs => xs == [storeRoots s])
    (by with_unfolding_all rfl) (memoryOk (memoryAt 16) (by simp))
  have storeRead : m[memoryAt 1]?.join.bind readStore = some (operands d) := by
    rw [singleton args ok]
    exact same_store d
  refine ⟨m,d,ran,read,h,atD (workAt 5) [workAt 1,workAt 2,workAt 3,workAt 4] (checkWork batch.positions)
    (by with_unfolding_all rfl) (computeOk (workAt 5) (by simp)),?_,?_,storeRead,
    measured t ran storeRead (readAt 3) (.read 0) [readAt 1,readAt 2] (checkRead 0) (by with_unfolding_all rfl) (reads (readAt 3) (by simp)),
    measured t ran storeRead (readAt 6) (.read 1) [readAt 4,readAt 5] (checkRead 1) (by with_unfolding_all rfl) (reads (readAt 6) (by simp)),
    measured t ran storeRead (passAt 5) .pass [passAt 1,passAt 2,passAt 3,passAt 4] checkPass (by with_unfolding_all rfl) (pass (passAt 5) (by simp)),?_⟩
  · have wire : direct[atChild 0 1]? = some
        {(verdict "V" [0] fun xs => xs.head?.any permitted) with output := false} := by
      with_unfolding_all rfl
    obtain ⟨xs,args,accept⟩ := answered t ran wire v (top 0 0 (by with_unfolding_all rfl))
    change [0].mapM (fun j => m[j]?.join) = some xs at args
    change some [xs.head?.any permitted] = some [true] at accept
    cases seen : m[0]?.join <;> simp [List.mapM_cons,seen] at args
    subst xs
    have valid := (List.cons.inj (Option.some.inj accept)).1
    exact Verity.Properties.policy circuit _ _ 4 2 (Bool.and_eq_true_iff.mp valid).2
  · obtain ⟨_,args,ok⟩ := atD (regAt 2) [regAt 1] (fun s xs => xs == [registered s])
      (by with_unfolding_all rfl) (top (auditIndex "registration") 1 (by with_unfolding_all rfl))
    obtain ⟨reg,got,_,_,sent⟩ := supplied t ran v (req := Input.registration)
      (ids := []) (label := false) (f := fun reg _ => some (right reg))
      (by with_unfolding_all rfl) (singleton args ok)
    exact ⟨reg,got,pinnedInputs d reg (Option.some.inj sent)⟩
  · obtain ⟨xs,args,ok⟩ := atD (linkAt 2) [linkAt 1] (fun s xs => match xs with
        | [r] => checkTraffic s r
        | _ => false) (by with_unfolding_all rfl) (top (auditIndex "network") 1 (by with_unfolding_all rfl))
    cases e : m[linkAt 1]?.join <;> simp [List.mapM_cons,e] at args
    subst xs
    obtain ⟨obs,got,_,_,sent⟩ := supplied t ran (by decide : ("N" : Party) ≠ "P")
      (req := Input.traffic) (ids := []) (label := false) (f := fun o _ => some (List.ofFn (Link.report o).get))
      (by with_unfolding_all rfl) e
    cases Option.some.inj sent
    refine ⟨obs,got,(Link.measured d obs).mp ?_⟩
    change checkTraffic d (List.ofFn (Link.report obs).get) = true at ok
    unfold checkTraffic at ok
    rw [unpack_ofFn] at ok
    exact ok

end Rounds.Examples.Matrix
