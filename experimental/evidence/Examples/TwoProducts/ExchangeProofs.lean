import evidence.Examples.TwoProducts.Exchange
import security.Proofs.Protocols.Normalize
set_option autoImplicit false
namespace Demo
open Rounds
variable {Y : Type} {w : Nat} (f : Triple → Triple → Y × Digest w)

@[simp] theorem encode_length (d : Digest w) : (encode d).length = w :=
  List.length_ofFn

@[simp] theorem encode_eq {a b : Digest w} : encode a = encode b ↔ a = b := by
  refine ⟨fun eq => ?_, fun eq => congrArg encode eq⟩
  have bits : BitVec.ofFin a = BitVec.ofFin b := by
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    have same := congrArg (fun m => m[i]?) eq
    simp only [encode, List.getElem?_ofFn, hi, ↓reduceDIte, Option.some.injEq] at same
    exact same
  exact congrArg BitVec.toFin bits

/-- A reached prover can choose the reply after seeing both messages. -/
theorem play_eq (x c : Triple) (send : Reply) :
    play (finish (digestRound f)) x c send =
      ((send (pack x) (pack c)).bind (Move.sized w)).map
        (fun r => [encode (f x c).2 == r]) := by
  let verdict : Move Input "P" "V" 4 :=
    .compute fun xs => [xs 1 == [true] && honest f (xs 0) (xs 2) == some (xs 3)]
  let finish := fun r => match [some (pack x), some [true], some (pack c), r].mapM id with
    | none => (none : Option Message)
    | some xs => verdict.action.respond (provider (pack c) send (fun _ => [])) xs
  change finish ((send (pack x) (pack c)).bind (Move.sized w)) = _
  cases (send (pack x) (pack c)).bind (Move.sized w) <;> rfl

theorem honest_accepts (x c : Triple) :
    play (finish (digestRound f)) x c (honest f) = some [true] := by
  rw [play_eq]
  change (Move.sized w (encode (f x c).2)).map _ = _
  simp [Move.sized]

/-- Connect arbitrary typed replies, including refusal, to the actual graph. -/
theorem accept_iff (x c : Triple) (r : Option (Digest w)) :
    play (finish (digestRound f)) x c (fun _ _ => r.map encode) = some [true] ↔
      r = some (f x c).2 := by
  rw [play_eq]
  cases r with
  | none => simp
  | some d => simp [Move.sized]; exact eq_comm

theorem canonical (x c : Triple) (d : Digest w) : (normalize (finish (digestRound f))).canonical [pack x, pack c, encode d] = true := by
  change (true && (true && ((((encode d).length == w) && true) && true))) = true
  simp

theorem normalized_iff (x c : Triple) (d : Digest w) :
    (normalize (finish (digestRound f))).decide [pack x, pack c, encode d] = true ↔
      d = (f x c).2 := by
  change ((normalize (finish (digestRound f))).canonical [pack x, pack c, encode d] &&
    (true && ([some (encode (f x c).2) == some (encode d)] == [true]))) = true ↔ _
  rw [canonical]
  simp
  exact eq_comm

/-- Use Core's replay theorem to check the same challenge and response in
    the original interaction, including the sender tags and message widths. -/
theorem replay_iff (x c : Triple) (d : Digest w) :
    (Normalize.replay (finish (digestRound f)) (fun _ => pack x)).run
      [(some (.challenge, 3), pack c), (none, encode d)] =
        some (fun _ => [true], []) ↔ d = (f x c).2 := by
  have h := Normalize.replay_iff (finish (digestRound f)) _ (canonical f x c d)
  have eq : (fun i : Fin 1 => [pack x, pack c, encode d][i.val]?.getD []) =
      (fun _ => pack x) := by funext i; cases i using Fin.cases <;> simp
  rw [eq] at h
  exact h.symm.trans (normalized_iff f x c d)

end Demo
