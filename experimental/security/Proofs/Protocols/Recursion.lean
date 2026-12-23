import security.Definitions.Protocols.Recursion
import security.Proofs.Finite
import verity.protocols.Composition
import verity.protocols.proof.Recursion
import verity.protocols.proof.SPOT
import verity.protocols.accounting.compute.PoUW
import verity.runtime.Runtime

set_option autoImplicit false
namespace Verity.Security
open Rounds (Party Inputs Message Provider challenge)

variable {I : Inputs} {v : Party} {n : Nat}

/-- Dispatch waits for every dependency and checks the width. For every
    possible challenge, the event of sending it is exactly the event of
    reaching the request and receiving those bits from the provider. -/
theorem challenge_issued (ids : List Nat) (key : I v Message)
    (read : Nat → Option Message) (provide : Provider I Id) (r : Bits n) :
    (challenge v ids (key,n)).run provide read = some (List.ofFn r) ↔
      (ids.mapM read).isSome ∧ provide key = some (List.ofFn r) := by
  simp only [Rounds.Round.run, Rounds.Round.dispatch, Rounds.Round.respond, challenge]
  cases ids.mapM read with
  | none => simp
  | some xs =>
    change (provide key : Option Message).bind (fun bits => if bits.length = n then some bits else none) =
      some (List.ofFn r) ↔ true = true ∧ (provide key : Option Message) = some (List.ofFn r)
    cases (provide key : Option Message) with
    | none => simp
    | some bits =>
      by_cases length : bits.length = n
      · simp [Id,length]
      · have ne : bits ≠ List.ofFn r := fun eq => length (eq ▸ List.length_ofFn)
        simp [Id,length,ne]

/-- For the same pre-release history, the run has public coins exactly
    when the source does. No independence assumption about the prover's
    replies after the challenge is needed. -/
theorem publicCoins_iff {Run H : Type} (runs : List Run) (before : Run → Option H)
    (ids : List Nat) (key : I v Message) (width : Nat)
    (read : Run → Nat → Option Message) (provide : Run → Provider I Id)
    (reached : ∀ w, (before w).isSome = (ids.mapM (read w)).isSome) :
    PublicCoins runs width before (fun w => (challenge v ids (key,width)).run (provide w) (read w)) ↔
    PublicCoins runs width before (fun w => provide w key) := by
  unfold PublicCoins
  apply forall_congr'; intro h
  apply forall_congr'; intro r
  have same : (fun w => before w = some h ∧
      (challenge v ids (key,width)).run (provide w) (read w) = some (List.ofFn r)) =
      (fun w => before w = some h ∧ provide w key = some (List.ofFn r)) := by
    funext w
    apply propext
    rw [challenge_issued]
    rw [← reached]
    exact ⟨fun x => ⟨x.1,x.2.2⟩, fun x => ⟨x.1,by rw [x.1]; rfl,x.2⟩⟩
  rw [same]

/-- Fix everything before a slot and give each prefix all possible
    continuations. The prefix may already determine an abort. -/
theorem PublicCoins.product {A B H : Type} (past : List A) (fresh : List B)
    (before : A → Option H) (encode : B → Message)
    (size : fresh.length = 2^n)
    (once : ∀ r : Bits n, hits fresh (fun b => encode b = List.ofFn r) = 1) :
    PublicCoins (past.flatMap fun a => fresh.map (Prod.mk a)) n
      (fun w => before w.1) (fun w => some (encode w.2)) := by
  intro h r
  have each := once r
  rw [hits.count fresh (fun b => decide (encode b = List.ofFn r)) (by simp)] at each
  unfold hits at *
  induction past with
  | nil => simp
  | cons a rest ih =>
    rw [List.flatMap_cons,List.countP_append,List.countP_append,Nat.add_mul,ih]
    congr 1
    by_cases ready : before a = some h
    · simp [List.countP_map, Function.comp_def, ready, size, each]
    · simp [List.countP_map, Function.comp_def, ready]

/-- An active challenge can occupy different slots on different runs.
    Decide whether to keep each slot from its own pre-release history.
    Retain the index and the full history, including unused earlier coins.
    The equivalence rules out selecting a slot after seeing its bits. -/
theorem PublicCoins.select {Run J H : Type} {runs : List Run} {width : Nat}
    {before : J → Run → Option H} {coin : J → Run → Option Message}
    (fresh : ∀ j, PublicCoins runs width (before j) (coin j))
    (keep : J → H → Bool) (active : Run → Option (J × H))
    (whenActive : ∀ w j h, active w = some (j,h) ↔ before j w = some h ∧ keep j h = true) :
    PublicCoins runs width active (fun w => (active w).bind fun (j,_) => coin j w) := by
  rintro ⟨j,h⟩ bits
  by_cases use : keep j h = true
  · have prior : (fun w => active w = some (j,h)) = (fun w => before j w = some h) := by
      funext w
      simp [whenActive,use]
    have event : (fun w => active w = some (j,h) ∧
        (active w).bind (fun (i,_) => coin i w) = some (List.ofFn bits)) =
        (fun w => before j w = some h ∧ coin j w = some (List.ofFn bits)) := by
      funext w
      by_cases e : active w = some (j,h)
      · simp [e,((whenActive w j h).mp e).1]
      · have absent : before j w ≠ some h := fun a => e ((whenActive w j h).mpr ⟨a,use⟩)
        simp [e,absent]
    rw [event,prior]
    exact fresh j h bits
  · have skipped (w : Run) : active w ≠ some (j,h) :=
      fun e => use ((whenActive w j h).mp e).2
    simp [hits,skipped]

end Verity.Security

namespace Rounds
variable {I : Inputs} {p v : Party} {X : Type}

/-- SPOT prepends two challenges to the entire base argument schedule.
    The witness and the choice of intermediate commitments do not enter it. -/
theorem spot_schedule (separate : p ≠ v) (witness : I p X)
    (first second : I v Message × Nat) (commit : X → Message → Option Message)
    (base : Nat → List Nat → List Nat → Protocol I)
    {schedule : List (I v Message × Nat)}
    (rest : VerifierRounds (base 4 [1,3] [0,1,2,3]) v schedule) :
    VerifierRounds (spot p v witness first second commit base) v (first :: second :: schedule) := by
  change VerifierRounds ([challenge v [0] first, reply p witness 1 commit, challenge v [2] second] ++
    base 4 [1,3] [0,1,2,3]) v (first :: second :: schedule)
  have ne : base 4 [1,3] [0,1,2,3] ≠ [] := by
    intro empty
    obtain ⟨args,f,h⟩ := rest.2.2
    simp [empty] at h
  obtain ⟨len,agree,args,f,last⟩ := rest
  refine ⟨?_,?_,args,f,?_⟩
  · simp [List.dropLast_cons_of_ne_nil ne,challenge,reply,Action.reply,Action.ofFn,Action.wire,separate,len]
  · simp [List.dropLast_cons_of_ne_nil ne,challenge,reply,Action.reply,Action.ofFn,Action.wire,separate]
    exact agree
  · simp [List.getLast?_cons,last]

theorem pouw_schedule (separate : p ≠ v) (witness : I p X)
    (salt sample : I v Message × Nat) (form : X → Message → Option Message)
    (opening : X → Message → Message → Option Message) (check : List Message → Bool)
    {g : Protocol I} (built : lower (pouw p v witness salt sample form opening check) = .ok g) :
    VerifierRounds g v [salt,sample] := by
  change (Except.ok [challenge v [0] salt, reply p witness 1 form,
    challenge v [2] sample, (Action.reply₂ p witness opening).wire (fun i => if i.val == 0 then 1 else 3),
    verdict v [0,1,2,3,4] check] : Except String _) = Except.ok g at built
  cases built
  refine ⟨?_,?_,_,check,rfl⟩ <;>
    simp [reply,Action.reply,Action.reply₂,Action.ofFn,Action.wire,challenge,separate,List.dropLast]

end Rounds
