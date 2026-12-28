import constructions.Registration.Protocol
import security.Proofs.Protocols.Strategy

/-! Runs by evaluation. The prover has no turn in the graph: it chooses the log and the
    declaration, so the honest prover is a chained log and a declaration that cites it, and the
    strategy is any. -/
set_option autoImplicit false
namespace Constructions.Registration.Toy
open Verity Rounds Rounds.Execution

/-- No party has a private input. -/
def NoInput : Inputs := fun _ _ => Empty

def bits (w n : Nat) : Message := (List.range w).map n.testBit
def nat (m : Message) : Nat := m.foldr (fun b n => b.toNat + 2 * n) 0
/-- The numbers a message spells, w bits each. -/
def words (w : Nat) (m : Message) : Option (List Nat) :=
  if m.length % w = 0 then some ((List.range (m.length / w)).map fun i => nat ((m.drop (i * w)).take w)) else none

/-- An entry is the head it names and a value, four bits each; a digest is four bits; the state is
    the values registered. A value is registered once, a log registers something, and a
    declaration cites values. -/
def scheme : Scheme (Nat × Nat) (List Nat) (Option (Nat × Nat)) Nat where
  hash
    | none => 0
    | some (p, v) => (3 * v + 7 * p + 1) % 16
  genesis := none
  text := some
  previous := (·.1)
  start := []
  admit s e := if e.2 ∈ s then none else some (e.2 :: s)
  complete s := !s.isEmpty
  cited s d := (words 4 d).any fun vs => vs.all (· ∈ s)
  read m := (words 4 m).bind fun
    | ws => if ws.length % 2 = 0 then some ((List.range (ws.length / 2)).map fun i => (ws[2 * i]!, ws[2 * i + 1]!)) else none
  text_inj _ _ := Option.some.inj
  genesis_ne _ := nofun

/-- The honest log of some values: each entry names the digest of the one before. -/
def chained (values : List Nat) : List (Nat × Nat) :=
  (values.foldl (fun (acc : List (Nat × Nat) × Nat) v => (acc.1 ++ [(acc.2, v)], scheme.hash (some (acc.2, v))))
    ([], scheme.hash none)).1

def spell (log : List (Nat × Nat)) : Message := log.flatMap fun e => bits 4 e.1 ++ bits 4 e.2

/-- The verdict of a run on a log and a declaration, against a prover that answers nothing. -/
def verdict (log declaration : Message) : Option Message :=
  ((Strategy.play (I := NoInput) (fun _ => none) "prover" (fun _ {_ _} i => nomatch i)
    (graph scheme "verifier") fun i => some (if i = 0 then log else declaration)).run []).1 ()

-- A chained log of two values, and a declaration that cites the second: accepted.
#guard verdict (spell (chained [5, 9])) (bits 4 9) == some [true]
-- A declaration that cites nothing is accepted on any accepted log.
#guard verdict (spell (chained [5, 9])) [] == some [true]
-- A declaration that cites a value the log does not register: rejected.
#guard verdict (spell (chained [5, 9])) (bits 4 7) == some [false]
-- A second entry that names another head than the first's digest: rejected.
#guard verdict (spell [(0, 5), (3, 9)]) (bits 4 9) == some [false]
-- A value registered twice, an empty log, and a message that spells no log: rejected.
#guard verdict (spell (chained [5, 5])) (bits 4 5) == some [false]
#guard verdict [] [] == some [false]
#guard verdict [true] [] == some [false]

end Constructions.Registration.Toy
