import Proofs.Constructions.FlockTyped.DrawsBack

/-! The response read back from its messages: each format reads back what it writes, in front of anything
(`Reads`), so each reader of `Conversation.lean` reads one message a value (`Replied`), and `readSession` reads the
response of the schedule's lengths back from `sessionMessages` (`readSession_back`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

/-! ## One message a value -/

section said
variable {X Y : Type}

theorem replied_listM (r : Replies X) (w : X → Message) (each : ∀ x, Replied r [w x] x) :
    ∀ (xs : List X), Replied (listM r xs.length) (xs.map w) xs
  | [] => reads_pure _
  | x :: xs => fun rest => by
    have tail := replied_listM r w each xs rest
    have first := each x ((xs.map w) ++ rest)
    simp only [List.singleton_append] at first
    simp only [listM, List.length_cons, StateT.run_bind, List.map_cons, List.cons_append, first, tail,
      StateT.run_pure, Option.bind_eq_bind, Option.bind_some]
    rfl

/-- A list read value by value, value i by `body (k + i)`, its messages reading its index. -/
theorem replied_mapM_idx {F : Type} (body : Nat → Replies F) (w : Nat → F → List Message) :
    ∀ (fs : List F) (k : Nat), (∀ i (h : i < fs.length), Replied (body (k + i)) (w (k + i) fs[i]) fs[i]) →
      Replied ((List.range' k fs.length).mapM body) ((fs.zipIdx k).flatMap fun p => w p.2 p.1) fs
  | [], _, _ => reads_pure _
  | f :: fs, k, each => fun rest' => by
    have first := each 0 (by simp) (((fs.zipIdx (k + 1)).flatMap fun p => w p.2 p.1) ++ rest')
    simp only [Nat.add_zero, List.getElem_cons_zero] at first
    have tail := replied_mapM_idx body w fs (k + 1) (fun i h => by
      have := each (i + 1) (by simp; omega)
      simpa [Nat.add_assoc, Nat.add_comm 1] using this) rest'
    simp only [List.length_cons, List.range'_succ, List.mapM_cons, List.zipIdx_cons, List.flatMap_cons,
      StateT.run_bind, List.append_assoc, first, tail, StateT.run_pure, Option.bind_eq_bind, Option.bind_some]
    rfl

theorem Replied.all {r : Replies X} {ms : List Message} {x : X} (a : Replied r ms x) : r.all ms = some x := by
  have h := a []
  rw [List.append_nil] at h
  unfold Replies.all
  rw [show r ms = some (x, []) from h]

end said

end Constructions.FlockTyped
