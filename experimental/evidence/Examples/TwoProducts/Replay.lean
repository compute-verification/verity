import evidence.Examples.TwoProducts.ExchangeProofs
import security.Proofs.Dataflow
set_option autoImplicit false
namespace Demo
open Rounds Normalize Verity
variable {A B C : Type}

private theorem some_bind {α β : Type} (a : α) (k : α → Option β) :
    (some a >>= k) = k a := rfl

/-- Core replay runs both interactions in order on the same transcript. -/
theorem replay_pipe {I : Inputs} {prover verifier : Party}
    (p : Interaction I prover verifier A B) (q : Interaction I prover verifier B C) (x : A → Message) :
    replay (p.pipe q) x = (replay p x >>= replay q) := by
  unfold replay
  rw [Dataflow.foldM_pipe]

abbrev publicState (x : Message) (ok : Bool) : Fin 2 → Message := #v[x, [ok]].get

theorem replay_round (expected : Reply) (x : Message) (ok : Bool) (c r : Message)
    (rest : Transcript Input "V") :
    (replay (round c.length r.length expected) (publicState x ok)).run
      ((some (.challenge,c.length), c) :: (none,r) :: rest) =
      some (publicState x (ok && expected x c == some r),rest) := by
  classical
  let tag : Option (Input "V" Message × Nat) := some (.challenge, c.length)
  simp only [round, Dataflow.step, replay, Dataflow.foldM, Dataflow.foldM_rewire, StateT.run_bind]
  conv =>
    lhs; lhs
    change (do
      guard (tag = tag ∧ c.length = c.length)
      pure (c, (none, r) :: rest))
    simp [guard]
  rw [some_bind]
  conv =>
    lhs; lhs
    change (do
      guard ((none : Option (Input "V" Message × Nat)) = none ∧ r.length = r.length)
      pure (r, rest))
    simp [guard]
  rw [some_bind]
  refine congrArg (fun value => some (value, rest)) ?_
  funext i
  cases i using Fin.cases with
  | zero => rfl
  | succ j => cases j using Fin.cases with
    | zero => cases ok <;> rfl
    | succ j => exact Fin.elim0 j

theorem replay_finish (p : Round) (x : Message) (ts : Transcript Input "V") :
    (replay (finish p) (fun _ => x)).run ts =
      ((replay p (publicState x true)).run ts).map (fun (y, tail) => (fun _ => y 1, tail)) := by
  simp only [finish, Dataflow.step, replay, Dataflow.foldM, Dataflow.foldM_rewire,
    Dataflow.foldM_pipe, StateT.run_bind]
  conv => lhs; lhs; change some ([true], ts)
  rw [some_bind]
  have init : (Sum.elim (fun _ : Fin 1 => x) (fun _ : Unit => [true])) ∘
      (fun j : Fin 2 => if h : j.val < 1 then Sum.inl ⟨j.val, h⟩ else Sum.inr ()) =
        publicState x true := by
    funext i
    cases i using Fin.cases with
    | zero => rfl
    | succ j => cases j using Fin.cases with
      | zero => rfl
      | succ j => exact Fin.elim0 j
  rw [init]
  change ((replay p (publicState x true)).run ts >>= fun z => some (fun _ => z.1 1, z.2)) =
    ((replay p (publicState x true)).run ts).map (fun z => (fun _ => z.1 1, z.2))
  cases (replay p (publicState x true)).run ts <;> rfl

theorem replay_digest {Y : Type} {w : Nat} (f : Triple → Triple → Y × Digest w)
    (x c : Triple) (ok : Bool) (d : Digest w) (rest : Transcript Input "V") :
    (replay (digestRound f) (publicState (pack x) ok)).run
      ((some (.challenge,3), pack c) :: (none,encode d) :: rest) =
      some (publicState (pack x) (ok && (encode (f x c).2 == encode d)), rest) := by
  have h := replay_round (honest f) (pack x) ok (pack c) (encode d) rest
  rw [encode_length] at h
  exact h

/-- Sequential checks may use different functions and digest widths. -/
theorem pair_iff {Y Z : Type} {w k : Nat}
    (f : Triple → Triple → Y × Digest w) (g : Triple → Triple → Z × Digest k)
    (x c d : Triple) (a : Digest w) (b : Digest k) :
    (replay (finish ((digestRound f).pipe (digestRound g))) (fun _ => pack x)).run
      [(some (.challenge, 3), pack c), (none, encode a),
       (some (.challenge, 3), pack d), (none, encode b)] =
      some (fun _ => [true], []) ↔ a = (f x c).2 ∧ b = (g x d).2 := by
  rw [replay_finish, replay_pipe, StateT.run_bind, replay_digest, some_bind]
  dsimp only
  rw [replay_digest]
  change some ((fun _ : Unit => [true && (encode (f x c).2 == encode a) &&
    (encode (g x d).2 == encode b)]), ([] : Transcript Input "V")) = _ ↔ _
  simp [funext_iff]
  exact and_congr eq_comm eq_comm

end Demo
