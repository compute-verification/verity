import evidence.Constructions.Flock.Verifier.Equal

/-! Plain Flock's deployed verifier, on one table, is the session's steps
    at the plain variant. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open Lean (Json)
open Verity.Local

theorem throw_bind {α β : Type} (e : String) (f : α → Except String β) :
    ((throw e : Except String α) >>= f) = throw e := rfl

theorem refuse_bind {β : Type} (c : Prop) [Decidable c] (e : String) (f : Unit → Except String β) :
    ((if c then throw e else pure ()) >>= f) = if c then throw e else f () := by
  split <;> rfl

theorem plain_rep (comm : Comm) (assoc : Assoc) (spec : SessionSpec) (st : Setup) (sch : _root_.Flock.Schedule) (pad r : Nat) (sess : RunRecord)
    (files : Array ByteArray) :
    _root_.Flock.verifyRep spec st sch sess 0 r files[r]! = repCheck plain spec st (sch,pad) r sess files := by
  unfold _root_.Flock.verifyRep repCheck streamOf repName consumed rootOk shapeOf
  simp only [← plain_decode]
  simp only [plain,throw_bind,ite_bind,StateT.run_bind,StateT.run_pure,plain_opening,bind_assoc,pure_bind,map_eq_pure_bind]
  cases Array.find? _ sess.streams with
  | none => rfl
  | some stream =>
    refine bind_congr fun extras => bind_congr fun p => ite_congr rfl (fun _ => rfl) fun _ => ?_
    rw [plain_sumchecks_run comm assoc st p _ _ fun _ _ _ _ => rfl]
    exact bind_congr fun red => bind_congr fun sw => bind_congr fun op => rfl

theorem mapM_one {α β : Type} (f : α → Except String β) (a : α) :
    Array.mapM f #[a] = f a >>= fun b => pure #[b] := by
  simp [Array.mapM_eq_mapM_toList]

theorem plain_one (comm : Comm) (assoc : Assoc) (spec : SessionSpec) (st : Setup) (record : String) (proofs : Array ByteArray) :
    _root_.Flock.verify spec #[st] record proofs = sessionCheck plain spec st record proofs := by
  unfold _root_.Flock.verify verifyFiles sessionCheck oneTable publicsOk countOk listedOk receivedOk sameCap
  simp only [throw_bind,refuse_bind,List.size_toArray,List.length_cons,List.length_nil,Nat.zero_add,pure_bind,bind_assoc,mapM_one]
  cases fast100 st.m <;> simp [plain_rep comm assoc spec st _ 0,throw_bind]
  repeat' first | same_step | (split <;> rfl)

/-- Plain Flock's decision is the evaluation of the decision's graph. -/
theorem plain_decide (comm : Comm) (assoc : Assoc) (s : Setting) (messages : List Rounds.Message) :
    decide plain s messages = decisionWith Plain.ops s messages :=
  (decide_eq_check plain s messages).trans
    (check_eq_deployed plain Plain.ops _root_.Flock.verify
      (by funext p sample text proofs; exact Plain.verify_eq p sample text proofs) (plain_one comm assoc) s messages)

/-- The graph Core runs with the decision's dataflow in place of the
    black box is the graph every theorem about plain Flock is stated for. -/
theorem plain_graph (comm : Comm) (assoc : Assoc) (s : Setting) : graphWith Plain.ops s (decide plain) = graphWith Plain.ops s := by
  have same : decide plain = decisionWith Plain.ops := by
    funext s messages
    exact plain_decide comm assoc s messages
  rw [same]

end Verity.Flock.Argument.Verifier
