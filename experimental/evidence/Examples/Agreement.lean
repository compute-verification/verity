import security.Proofs.Conjunction
import security.Proofs.Protocols.Policy
import evidence.Examples.Rounds.Period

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

/-- One four-party period with the transparent base argument. -/
def direct : Protocol Input := combined.toOption.get (by with_unfolding_all rfl)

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
    {rows : Store.Data} (read : m[5]?.join.bind readStore = some rows)
    (i : Nat) (req : Input "A" X) (ids : List Nat) (f : X → Store.Data → List Message → Bool)
    (wire : direct[i]? = some ⟨"A",5 :: ids,.ask req,
      fun x xs => some [onStatement readStore (f x) xs],false⟩)
    (yes : m[i]?.join = some [true]) : timed t m i req ids f rows := by
  obtain ⟨x,got,xs,args,ok⟩ := supplied t ran (by decide : ("A" : Party) ≠ "P") wire yes
  rw [List.mapM_cons] at args
  cases h : m[5]?.join <;> cases rest : ids.mapM (fun j => m[j]?.join) <;> simp [h,rest] at args
  subst xs
  simp only [h,Option.bind_some] at read
  exact ⟨x,got,_,rest,by simpa [onStatement,read] using ok⟩

/-- Facts established together by one decision. -/
structure Checks {n : Nat} (t : RunInputs Input n) (m : History) (d : Commitments) : Prop where
  played : Program.play direct "P" t.input t.reply = .ok m
  declared : m[0]?.join.bind readCommitments = some d
  spot : passes m [2,7,12,15,18] (checkFrames d)
  work : passes m [4,9,13,16] (checkWork batch.positions d)
  policy : Security.Within circuit (fun g => (registeredAt g).isSome = true)
    (fun g => (⟨g.val % 4 / 2,by omega⟩ : Fin 2)) 4 2
  registration : ∃ reg, t.input 3 Input.registration = some reg ∧
    Security.Registered reg (fun i : Fin 8 => registeredAt (i.castAdd 8)) (inputRoot d)
  stored : m[5]?.join.bind readStore = some (operands d)
  firstRead : timed t m 23 (.read 0) [10,17] (checkRead 0) (operands d)
  secondRead : timed t m 30 (.read 1) [26,28] (checkRead 1) (operands d)
  bandwidth : timed t m 29 .pass [14,20,25,27] checkPass (operands d)
  link : ∃ obs, t.input 6 Input.traffic = some obs ∧
    let window := Link.release 2 (some []) obs
    window.carry.isSome = true ∧ window.grid = Link.scheduled d

theorem decisionIndex : decision direct "P" "V" 0 = some 36 := by with_unfolding_all rfl

set_option maxRecDepth 2048 in
/-- The schedule numbers below belong to the compiled example. The proof
    checks each function and each dependency against the actual rounds. -/
theorem agreement {n : Nat} {Op : Nat → Type} (eval : ∀ {k}, Op k → Bits k → Bool)
    (P : Program Op n) (t : RunInputs Input n)
    (yes : (observe eval direct "P" "V" 0 P t).verdict = some true) :
    ∃ m d, Checks t m d := by
  obtain ⟨j,m,atDecision,ran,one⟩ := positive eval P t yes
  have : j = 36 := Option.some.inj (atDecision.symm.trans decisionIndex)
  subst j
  have v : ("V" : Party) ≠ "P" := by decide
  have top := conjuncts t ran v (ids := [1,8,11,21,24,35]) (label := true) (by with_unfolding_all rfl) one
  have computeOk := conjuncts t ran v (ids := [19,22]) (label := false)
    (by with_unfolding_all rfl) (top 24 (by decide))
  have memoryOk := conjuncts t ran v (ids := [31,33,34]) (label := false)
    (by with_unfolding_all rfl) (top 35 (by decide))
  obtain ⟨d,read,h⟩ := checked t ran v (select := readCommitments) (check := checkFrames)
    (i := 21) (d := 0) (ids := [2,7,12,15,18]) (label := false) (by with_unfolding_all rfl) (top 21 (by decide))
  have atD (i : Nat) (ids : List Nat) (f : Commitments → List Message → Bool)
      (wire : direct[i]? = some {verdict "V" (0 :: ids) (onStatement readCommitments f) with output := false})
      (ok : m[i]?.join = some [true]) : passes m ids (f d) :=
    (checked t ran v wire).at_input read ok
  have pass := conjuncts t ran v (ids := [29]) (label := false)
    (by with_unfolding_all rfl) (memoryOk 31 (by decide))
  have probes := conjuncts t ran v (ids := [32]) (label := false)
    (by with_unfolding_all rfl) (memoryOk 33 (by decide))
  have reads := conjuncts t ran (by decide : ("A" : Party) ≠ "P") (ids := [23,30]) (label := false)
    (by with_unfolding_all rfl) (probes 32 (by decide))
  obtain ⟨_,args,ok⟩ := atD 34 [5] (fun s xs => xs == [storeRoots s])
    (by with_unfolding_all rfl) (memoryOk 34 (by decide))
  have storeRead : m[5]?.join.bind readStore = some (operands d) := by
    rw [singleton args ok]
    exact same_store d
  refine ⟨m,d,ran,read,h,atD 19 [4,9,13,16] (checkWork batch.positions)
    (by with_unfolding_all rfl) (computeOk 19 (by decide)),?_,?_,storeRead,
    measured t ran storeRead 23 (.read 0) [10,17] (checkRead 0) (by with_unfolding_all rfl) (reads 23 (by decide)),
    measured t ran storeRead 30 (.read 1) [26,28] (checkRead 1) (by with_unfolding_all rfl) (reads 30 (by decide)),
    measured t ran storeRead 29 .pass [14,20,25,27] checkPass (by with_unfolding_all rfl) (pass 29 (by decide)),?_⟩
  · obtain ⟨xs,_,ok⟩ := answered t ran (i := 1)
      (r := {verdict "V" [0] (fun xs => xs.head?.any permitted) with output := false})
      (by with_unfolding_all rfl) v (top 1 (by decide))
    change some [xs.head?.any permitted] = some [true] at ok
    obtain ⟨_,_,valid⟩ := (Option.any_eq_true ..).mp (List.cons.inj (Option.some.inj ok)).1
    exact Verity.Properties.policy circuit _ _ 4 2 (Bool.and_eq_true_iff.mp valid).2
  · obtain ⟨_,args,ok⟩ := atD 8 [3] (fun s xs => xs == [registered s])
      (by with_unfolding_all rfl) (top 8 (by decide))
    obtain ⟨reg,got,_,_,sent⟩ := supplied t ran v (req := Input.registration)
      (ids := []) (label := false) (f := fun reg _ => some (right reg))
      (by with_unfolding_all rfl) (singleton args ok)
    exact ⟨reg,got,pinnedInputs d reg (Option.some.inj sent)⟩
  · obtain ⟨xs,args,ok⟩ := atD 11 [6] (fun s xs => match xs with
        | [r] => checkTraffic s r
        | _ => false) (by with_unfolding_all rfl) (top 11 (by decide))
    cases e : m[6]?.join <;> simp [List.mapM_cons,e] at args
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
