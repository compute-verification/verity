import security.Proofs.Interaction
import verity.protocols.accounting.compute.PoUW

/-! A deviating prover runs through Core's runtime unchanged. Its rounds
    stop only for inputs they require, and each request gets the answer of
    its own occurrence. -/
set_option autoImplicit false
namespace Rounds.Examples.Deviation

inductive Request : Party → Type → Type where
  | witness : Request "P" Bool
  | salt : Request "V" Message
  | sample : Request "V" Message

/-- Registered workload, salt, commitment, sample, opening, verdict. The
    verdict compares the opening with the commitment. -/
def audit : Protocol Request :=
  ⟨"V", [], .none, fun _ _ => some [true], false⟩ ::
    pouw "P" "V" .witness .salt .sample (fun x _ => some [x]) (fun x _ _ => some [x])
      fun xs => match xs with
        | [_, _, c, _, o] => c == o
        | _ => false

def answers : Supply Request := fun {_ _} r _ => match r with
  | .witness => some true
  | .salt => some [false]
  | .sample => some [true]

def verdict (A : Strategy) : Option (Option Message) :=
  (audit.played "P" A answers).map (·[5]?.join)

-- The prover holds the salt when it commits, and both challenges and its
-- own commitment when it opens.
#guard audit.known "P" 2 == [1] && audit.known "P" 4 == [1,2,3]
-- Honest, a faithful deviation, and an opening that contradicts the commitment.
#guard (audit.trial answers).map (·[5]?.join) == some (some [true])
#guard verdict (fun _ _ _ => some [true]) == some (some [true])
#guard verdict (fun i _ _ => some [i == 2]) == some (some [false])
-- A strategy can recall its commitment, but not a sample it has yet to see.
#guard verdict (fun i _ memory => if i == 2 then some [false] else memory 2) == some (some [true])
#guard verdict (fun i _ memory => if i == 2 then some [(memory 3).isSome] else some [false]) ==
  some (some [true])
-- The verifier's view never holds the prover's witness, only its messages.
#guard (audit.trial answers).map (audit.view "V") ==
  some [some [true], some [false], some [true], some [true], some [true], some [true]]

theorem audit_honest : audit.Implements "P" (audit.honest answers) answers := by
  apply Protocol.honest_implements rfl
  rintro i ⟨_,_,x,_,_⟩ _ _ n xs
  cases x with
  | none => rfl
  | ask q => cases q <;> rfl

/-! ## Independent rounds after an abort -/

/-- V aborts at 0. P requires 0 at 1, and requires nothing at 2. -/
def aborted : Protocol Request :=
  [⟨"V", [], .none, fun _ _ => none, false⟩,
   ⟨"P", [0], .none, fun _ _ => some [true], false⟩,
   ⟨"P", [], .none, fun _ _ => some [true], false⟩]

def constant : Strategy := fun _ _ _ => some [true]

#guard aborted.valid
#guard aborted.trial answers == some #[none, none, some [true]]
#guard aborted.played "P" constant answers == some #[none, none, some [true]]
-- P remembers that 0 was released to it, and finds it absent.
#guard aborted.known "P" 2 == [0,1]
#guard aborted.played "P" (fun _ _ memory => some [(memory 0).isSome, (memory 1).isSome]) answers ==
  some #[none, none, some [false,false]]

/-- P now requires at 2 what it sent at 1, so the abort reaches 2 as well. -/
def dependent : Protocol Request :=
  aborted.take 2 ++ [⟨"P", [1], .none, fun _ _ => some [true], false⟩]

#guard dependent.valid
#guard dependent.trial answers == some #[none, none, none]
#guard dependent.played "P" constant answers == some #[none, none, none]

private theorem constant_follows (last : List Nat) (supply : Supply Request) :
    Protocol.Follows (aborted.take 2 ++ [⟨"P", last, .none, fun _ _ => some [true], false⟩])
      "P" constant supply := by
  intro i r e mine n xs memory
  match i with
  | 0 => simp [aborted] at e; subst e; simp at mine
  | 1 => simp [aborted] at e; subst e; rfl
  | 2 => simp [aborted] at e; subst e; rfl
  | _+3 => simp [aborted] at e

/-- The constant strategy reproduces Core's history in both graphs. -/
theorem independent_same (supply : Supply Request) : aborted.Implements "P" constant supply :=
  (constant_follows [] supply).implements rfl

theorem dependent_same (supply : Supply Request) : dependent.Implements "P" constant supply :=
  (constant_follows [1] supply).implements rfl

/-! ## Repeated private requests -/

inductive Coin : Party → Type → Type where
  | coin : Coin "V" Message

/-- The n-th coin V asks for. -/
def coins (c : Nat → Option Message) : Supply Coin := fun {_ _} r n => match r with
  | .coin => c n

/-- V asks for the same coin type twice. -/
def twice : Protocol Coin := [challenge "V" [] .coin, challenge "V" [] .coin]

/-- P aborts, so V's first request is never reached and its second is. -/
def skipping : Protocol Coin :=
  [⟨"P", [], .none, fun _ _ => none, false⟩, challenge "V" [0] .coin, challenge "V" [] .coin]

#guard [false,true].all fun a => [false,true].all fun b =>
  twice.trial (coins fun n => [[a],[b]][n]?) == some #[some [a], some [b]]
#guard twice.trial (coins fun n => if n = 0 then none else some [true]) ==
  some #[none, some [true]]
#guard skipping.trial (coins fun n => some [n == 0]) == some #[none, none, some [true]]

/-- **Fresh.** Two occurrences get two answers, available or not. -/
theorem fresh (c : Nat → Option Message) : twice.trial (coins c) = some #[c 0, c 1] := by
  rw [Protocol.trial_steps rfl]
  cases h₀ : c 0 <;> cases h₁ : c 1 <;>
    simp [Protocol.steps, twice, challenge, Round.step, Round.reply, Round.count, Counts.next,
      coins, h₀, h₁]

/-- **Unavailable.** The first occurrence is used up and its message is
    absent. The second is unaffected. -/
theorem unavailable (c : Nat → Option Message) (h : c 0 = none) :
    twice.trial (coins c) = some #[none, c 1] := h ▸ fresh c

/-- **Skipped.** A request behind an absent dependency uses no occurrence. -/
theorem skipped (c : Nat → Option Message) :
    skipping.trial (coins c) = some #[none, none, c 0] := by
  rw [Protocol.trial_steps rfl]
  cases h₀ : c 0 <;>
    simp [Protocol.steps, skipping, challenge, Round.step, Round.reply, Round.count, coins, h₀]

/-- **Replay.** A supply that ignores the occurrence reuses the challenge. -/
theorem replayed (c : Option Message) : twice.trial (coins fun _ => c) = some #[c, c] := fresh _

/-- Two fresh bits, each pair on exactly one trial. -/
def pairs : Experiment Coin (Bool × Bool) where
  trials := [(false,false),(false,true),(true,false),(true,true)]
  uniform := by simp [Verity.uniform]
  answer t := coins fun n => [[t.1],[t.2]][n]?

/-- Every pair of answers has probability 1/4. -/
theorem pairs_uniform (a b : Bool) :
    Verity.hits pairs.trials (fun t => twice.trial (pairs.answer t) = some #[some [a], some [b]]) = 1 ∧
      pairs.trials.length = 4 := by
  refine ⟨?_, rfl⟩
  rw [Verity.hits.count _ (fun t => t == (a,b))]
  · cases a <;> cases b <;> rfl
  · rintro ⟨c,d⟩
    show twice.trial (coins _) = _ ↔ _
    rw [fresh]
    simp

end Rounds.Examples.Deviation
