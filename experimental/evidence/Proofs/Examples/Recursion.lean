module

import all Init.Data.Vector.Basic
import all Init.Data.Array.Basic
public import evidence.Constructions.Subset
public import evidence.Examples.Rounds.Period
public import security.Proofs.Protocols.Recursion
public import security.Proofs.Protocols.Padding
public import verity.runtime.Runtime
meta import evidence.Constructions.Subset
meta import evidence.Examples.Rounds.Period
meta import security.Proofs.Protocols.Recursion
meta import security.Proofs.Protocols.Padding
meta import verity.runtime.Runtime

/-! The matrix SPOT prefix. Fix all prover inputs and randomness. The
    stage-two reply can be any function of the first sample, including
    an abort. No condition on the final verdict enters the experiment. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Rounds.Examples.Matrix
open Verity Verity.Matrix Verity.Security

private abbrev Coins := Fin 4 × Fin 2

private def supplyCoins (w : Coins) : Provider Input Id
  | _, _, .stageOne => some (firstBits w.1)
  | _, _, .stageTwo => some [w.2 == 1]
  | _, _, _ => none

theorem sampleIdentity : ∀ i : Fin 4, ∀ j : Fin 2,
    design.decode (firstBits i) [j == 1] = some (i,j) ∧ selected (firstBits i) = some i := by
  decide

private def answers (w : Coins) : Execution.Answers Input :=
  ⟨"P",fun _ => supplyCoins w,fun _ => none⟩

theorem firstCoins (d : Message) :
    PublicCoins design.pairs 2 (fun _ => some ())
      (fun w => Execution.answer (answers w) 0 (.issue (n := 1) "V" (.stageOne,2)) (some [d])) := by
  apply (publicCoins_iff design.pairs (fun _ => some ()) Input.stageOne 2
    (fun _ => some [d]) answers (fun _ => 0) (by intro; exact (by decide : ("V" : String) ≠ "P")) (by intros; rfl)).mpr
  intro _ r
  change hits design.pairs (fun w => some () = some () ∧
      some (firstBits w.1) = some (List.ofFn r)) * 2^2 =
    hits design.pairs (fun _ => some () = some ())
  rw [hits.count _ (fun w => firstBits w.1 == List.ofFn r) (by simp),
    hits.count _ (fun _ => true) (by simp)]
  have repr : List.ofFn r = [r 0,r 1] := rfl
  rw [repr]
  cases r 0 <;> cases r 1 <;> decide

theorem secondCoins (reply : Fin 4 → Option Message) :
    PublicCoins design.pairs 1 (fun w => (reply w.1).map (Prod.mk w.1))
      (fun w => Execution.answer (answers w) 2 (.issue (n := 1) "V" (.stageTwo,1)) ((reply w.1).map (fun m => [m]))) := by
  apply (publicCoins_iff design.pairs (fun w => (reply w.1).map (Prod.mk w.1))
    Input.stageTwo 1 (fun w => (reply w.1).map (fun m => [m])) answers (fun _ => 2) (by intro; exact (by decide : ("V" : String) ≠ "P")) ?_).mpr
  · refine PublicCoins.product (n := 1) design.first design.second
      (fun a => (reply a).map (Prod.mk a)) (fun b => [b == 1]) rfl ?_
    intro r
    rw [hits.count _ (fun b => [b == 1] == List.ofFn r) (by simp)]
    have repr : List.ofFn r = [r 0] := rfl
    rw [repr]
    cases r 0 <;> decide
  · intro w
    cases reply w.1 <;> rfl

-- Copying a fair bit from stage one has the correct width and marginal
-- distribution. Once the first challenge is known it is predictable.
theorem reused :
    let bit := fun w : Coins => some [decide (w.1.val ≥ 2)]
    PublicCoins design.pairs 1 (fun _ => some ()) bit ∧
    ¬PublicCoins design.pairs 1 (fun w => some w.1) bit := by
  dsimp only
  constructor
  · intro _ r
    rw [hits.count _ (fun w => [decide (w.1.val ≥ 2)] == List.ofFn r) (by simp),
        hits.count _ (fun _ => true) (by simp)]
    have repr : List.ofFn r = [r 0] := rfl
    rw [repr]
    cases r 0 <;> decide
  · intro ok
    have bound := ok 0 (fun _ => true)
    rw [hits.count _ (fun _ => false) (by
      intro w
      simp only [Option.some.injEq, Bool.false_eq_true, iff_false, not_and]
      intro eq
      rw [eq]
      decide), hits.count _ (fun w => w.1 == 0) (by simp)] at bound
    exact (by decide : ¬ 0 * 2^1 = 2) bound

-- The declaration is 192 bits. Every successful inner transcript also
-- has two challenges, one intermediate commitment and two proof frames.
private theorem width {n : Nat} {xs : Message} {x : Verity.Bits n}
    (ok : unpack n xs = some x) : xs.length = n := by
  simp only [unpack, List.size_toArray] at ok
  split at ok
  · assumption
  · contradiction

theorem frameWidths {xs : List Message}
    (ok : onStatement readCommitments checkFrames xs = true) :
    xs.map List.length = [192,2,16,1,256,256] := by
  cases xs with
  | nil => contradiction
  | cons d rest =>
    simp only [onStatement,readCommitments] at ok
    cases root : unpack (12*16) d with
    | none => simp [root] at ok
    | some z =>
      simp only [root,Option.any_some] at ok
      unfold checkFrames at ok
      split at ok <;> try contradiction
      rename_i a t b u w
      split at ok <;> try contradiction
      rename_i i mid picked
      simp only [bind,Option.bind_eq_some_iff,Option.pure_def,Option.some.injEq,Prod.mk.injEq] at picked
      obtain ⟨i,hi,mid,et,rfl,rfl⟩ := picked
      have ea : (unpack 2 a).isSome := by
        cases e : unpack 2 a with
        | none => simp [selected,e] at hi
        | some => rfl
      obtain ⟨_,ea⟩ := Option.isSome_iff_exists.mp ea
      have full : ∀ y ∈ [u,w], (unpack 256 y).isSome := by
        intro y mem
        apply Classical.byContradiction; intro missing
        have e : unpack 256 y = none := by simpa using missing
        simp only [List.mem_cons,List.not_mem_nil,or_false] at mem
        rcases mem with rfl | rfl <;>
          simp [e] at ok
      obtain ⟨_,eu⟩ := Option.isSome_iff_exists.mp (full u (by simp))
      obtain ⟨_,ew⟩ := Option.isSome_iff_exists.mp (full w (by simp))
      simp [width root,width ea,width et,width eu,width ew]

end Rounds.Examples.Matrix

-- A correctly sized challenge can exhaust a bounded rejection sampler.
-- Perfect completeness needs a total selector over the public coin space.
open Verity.SPOT in
#guard
  let sample := fun n => subset n 1 ⟨Array.replicate (challengeBytes n 1) 255⟩
  (sample 3).isNone && (sample 4).isSome

namespace Rounds.Examples

-- The first reply aborts. The second has no dependency on it.
private def independent : Protocol (Send Data "P" "V") (Fin 0) Unit :=
  .letOp (.action (n := 0) (.prover 1 .bit fun _ _ => none)) Fin.elim0 <|
  .letOp (.action (n := 0) (.prover 1 .bit fun x _ => some x)) Fin.elim0 (.ret Sum.inr)

private def answer : Provider Data (Except String) :=
  fun {_ _} q => match q with | .bit => pure (some [true])

/-- A fixed verifier schedule does not imply equal behavior on abort.
    Direct execution can return the independent reply. The normalized
    transcript requires every earlier message to reach the verdict. -/
theorem independent_abort :
    ((runFlow (Protocol.direct independent) answer (fun _ _ => pure ()) Fin.elim0).map
      (fun out => out ())) = .ok (some [true]) ∧
    (let g := normalize independent
     (runFlow g answer (fun _ _ => pure ()) Fin.elim0).map (fun out => out ())) = .ok none :=
  by with_unfolding_all exact ⟨rfl,rfl⟩

-- Both arms request the same bit key. The statement chooses the arm
-- before either bit arrives. The reserved slots get independent bits.
namespace Selection
open Verity Verity.Security

private def src : Protocol (Send Data "P" "V") (Fin 1) Unit :=
  .cond (K := Fin 1) 0
    (.letOp (.action (n := 0) (.verifier (.bit,1))) Fin.elim0 (.ret fun _ => .inr ()))
    (.letOp (.action (n := 0) (.verifier (.bit,1))) Fin.elim0 (.ret fun _ => .inr ()))
    (.ret fun _ => .inr 0)
private def a := Normalize.schedule src

-- A deterministic verifier calculation is fine as the final verdict.
-- Publishing it in place of a forwarded challenge violates normal form.
example : Normal "P" "V" (normalize src) := normalize_normal src (by decide)

example :
    let test : Local Data 1 := .test "V" fun _ => true
    let g : Protocol (Local Data) (Fin 1) Unit :=
      .letOp (.action test) id (.letOp (.action test) (fun _ => .inr ()) (.ret Sum.inr))
    ¬Normal "P" "V" g := by
  intro test g h
  obtain ⟨_,_,eq⟩ := (h.verifier (a := ⟨1,test⟩) (by
    simp [g,Dataflow.Program.actions_action,Dataflow.Program.actions_ret])).mp rfl
  let asks (op : Local Data 1) := match op with | .atParty _ .none _ => false | _ => true
  exact Bool.false_ne_true (congrArg asks eq)

-- The graph forwards a bit. Its law depends on the supplied inputs.
private def released (b : Bool) : Option Message :=
  let supply : Provider Data Id := fun {_ _} req => match req with
    | .bit => some [b]
  let out := runFlow (Protocol.direct src) supply (fun _ _ => pure ()) (fun _ => some [true])
  out.run ()

theorem publicCoins_depends_on_supply :
    PublicCoins [false,true] 1 (fun _ => some ()) released ∧
    ¬PublicCoins [false,false] 1 (fun _ => some ()) released := by
  have forwards : released = (fun b => some [b]) := by
    funext b
    with_unfolding_all rfl
  rw [forwards]
  constructor
  · intro _ r
    rw [hits.count _ (fun b => [b] == List.ofFn r) (by simp),
        hits.count _ (fun _ => true) (by simp), show List.ofFn r = [r 0] by rfl]
    cases r 0 <;> decide
  · intro fair
    have eq := fair () (fun _ => true)
    rw [show List.ofFn (fun _ : Fin 1 => true) = [true] by rfl,
        hits.count _ (fun b => b) (by simp), hits.count _ (fun _ => true) (by simp)] at eq
    contradiction

-- A malformed selector disables the live branch. Both padded
-- challenges still run and the verifier explicitly rejects.
theorem malformed_selector :
    let give : Provider Data Id := fun {_ _} req => match req with
      | .bit => some [true]
    let live := runFlow (Protocol.direct src) give (fun _ _ => pure ()) (fun _ => some [])
    let padded := runFlow a.graph give (fun _ _ => pure ()) (fun _ => some [])
    live.run () = none ∧ padded.run () = some [false] := by
  with_unfolding_all exact ⟨rfl,rfl⟩

private abbrev W := Bool × Bool
private def runs : List W := [(false,false),(false,true),(true,false),(true,true)]
private def msgs (b : Bool) (w : W) : List Message := [[b],[w.1],[w.2]]
private def side (_ : Nat) (_ : W) := ()

theorem projected (b : Bool) (w : W) : a.projectedChallenges (msgs b w) = [if b then [w.1] else [w.2]] := by
  cases b <;> with_unfolding_all rfl

-- A challenge is selected even if the run stops just before it arrives.
theorem before_release :
    a.locate 1 0 [[true]] = some 1 ∧ a.locate 1 0 [[false]] = none ∧
    a.locate 1 0 [[false],[true]] = some 2 := by
  with_unfolding_all exact ⟨rfl,rfl,rfl⟩

theorem uniform (b : Bool) : PublicCoins runs 1 (a.selected 1 0 (msgs b) side)
    (fun w => (a.projectedChallenges (msgs b w))[0]?) := by
  apply Normalized.publicCoins
  intro i prior r
  rw [hits.count _ (fun w => (a.before 1 (msgs b) side i w == some prior) &&
        ((msgs b w)[i]? == some (List.ofFn r))) (by simp),
      hits.count _ (fun w => a.before 1 (msgs b) side i w == some prior) (by simp),
      show List.ofFn r = [r 0] by rfl]
  match i with
  | 0 => rfl
  | 1 =>
    change (runs.countP (fun w => (some ([[b]],()) == some prior) && ([w.1] == [r 0]))) * 2 ^ 1 =
      runs.countP (fun _ => some ([[b]],()) == some prior)
    cases r 0 <;> cases (some ([[b]],()) == some prior) <;> decide
  | 2 =>
    change (runs.countP (fun w => (some ([[b],[w.1]],()) == some prior) && ([w.2] == [r 0]))) * 2 ^ 1 =
      runs.countP (fun w => some ([[b],[w.1]],()) == some prior)
    simp only [runs,List.countP_cons,List.countP_nil]
    cases r 0 <;> cases (some ([[b],[true]],()) == some prior) <;>
      cases (some ([[b],[false]],()) == some prior) <;> decide
  | k+3 =>
    have no : ∀ w, a.before 1 (msgs b) side (k+3) w = none := by
      intro w
      cases k with
      | zero => with_unfolding_all rfl
      | succ k => simp [Normalized.before, msgs,show ¬ k.succ + 3 ≤ 3 by omega]
    simp [no]

-- On the false arm the first challenge is padding. A prover can
-- still see it and abort when it is zero. Always substituting zero
-- for unused challenges would lose every accepting transcript.
private def withReply := Normalize.schedule (Verity.Dataflow.Program.comp (.letOp (.action (n := 0) (.prover 1 .bit fun x _ => some x)) Fin.elim0 (.ret fun _ => .inr ())) src.withInput)

private def respond (xs : List Message) : Option Message :=
  if xs[1]? == some [true] then some [true] else none

private def accepts (rs ds : Normalized.Tape) : Bool :=
  (Normalized.fill respond withReply.slots [[false]] rs ds).any fun xs =>
    withReply.decide xs

theorem padding_matters :
    let ts := Normalized.tapes (fun _ => [[false],[true]]) withReply.slots
    ts.countP (fun rs => accepts rs rs) = 2 ∧
    ts.countP (fun rs => accepts rs [[false],[false]]) = 0 ∧
    ts.countP (fun rs => accepts rs [[true],[false]]) = 4 := by
  with_unfolding_all exact ⟨rfl,rfl,rfl⟩

end Selection

open Verity Verity.Security in
/-- If two independent bits are available and we keep the first when
    it is true and the second otherwise, the result is true on three
    of four runs. This choice is too late for PublicCoins.select. -/
theorem late_selection :
    let runs := [(false,false),(false,true),(true,false),(true,true)]
    let chosen := fun w : Bool × Bool => if w.1 then w.1 else w.2
    PublicCoins runs 1 (fun _ => some ()) (fun w => some [w.1]) ∧
    PublicCoins runs 1 (fun w => some w.1) (fun w => some [w.2]) ∧
    hits runs (fun w => chosen w = true) = 3 ∧
    ¬PublicCoins runs 1 (fun _ => some ()) (fun w => some [chosen w]) := by
  intro runs chosen
  refine ⟨?_,?_,?_,?_⟩
  · intro _ r
    rw [hits.count _ (fun w => [w.1] == List.ofFn r) (by simp),
        hits.count _ (fun _ => true) (by simp),show List.ofFn r = [r 0] by rfl]
    cases r 0 <;> decide
  · intro h r
    rw [hits.count _ (fun w => w.1 == h && [w.2] == List.ofFn r) (by simp),
        hits.count _ (fun w => w.1 == h) (by simp),show List.ofFn r = [r 0] by rfl]
    cases h <;> cases r 0 <;> decide
  · rw [hits.count _ chosen (by simp)]
    rfl
  · intro fair
    have h := fair () (fun _ => true)
    rw [hits.count _ (fun w => chosen w) (by
      intro w
      change some () = some () ∧ some [chosen w] = some [true] ↔ chosen w = true
      simp), hits.count _ (fun _ => true) (by simp)] at h
    exact (by decide : ¬ 3 * 2^1 = 4) h

end Rounds.Examples
