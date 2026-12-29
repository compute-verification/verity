import constructions.ForcedReads.Sound
import constructions.PearlPlus.Correct

/-! Two honest executions on Core's message graphs, with small deterministic challenges. -/
set_option autoImplicit false
namespace Constructions.Examples
open Common

namespace Reads
open ForcedReads

-- Open every read, including both reads made before the change of key.
def S : Scheme := {Toy.scheme with sample := fun _ n => List.range n}
def passes : List (List Event) := [[.write 0, .read, .read, .rekey 0, .read], [.read]]
def plan : Witness := ⟨fun _ => 42, fun _ => 11, fun _ => 0⟩
def challenges (i : Nat) := [5,7,7,6,7,0,8,0].getD i 0
def prover := honestPasses S passes plan
def E := S.codec.encode 5 42
def E' := S.codec.rekey 5 E 6

#eval [S.codec.read S.hash 5 E 7, S.codec.read S.hash 6 E' 7]
#guard passVerdict S passes prover challenges == some [true]
#guard E' == S.codec.encode 6 42 && E' != E

-- Each opening uses the encoding held at the time of that read.
def messages := (passTranscript S passes prover challenges).map fun m => m.map (dec 64)
#guard messages[13]? == some (some [42,11,E, 42,11,E, 42,11,E'])
#guard messages[18]? == some (some [42,11,E'])

-- An old digest at the first read after the key change must fail.
#guard passVerdict S passes (fun h =>
  if h.length == 7 then some (word 64 (S.hash 7 E)) else prover h) challenges == some [false]

-- The block choice in pass two precedes its read challenge.
example (P : Rounds.Execution.Strategy) (u v : Nat → Nat) (same : ∀ i : Fin 6, u i = v i) :
    passLogAt S passes P u 15 = passLogAt S passes P v 15 :=
  pass_messages_fixed S passes P 15 6 (by decide) (funext same)
end Reads

namespace Matmul
open PearlPlus

-- Two calls with a common identity matrix. A row's last word is its blind.
def w : Witness where
  operands := [[[1,0,91],[0,1,92]]]
  calls := [(0,[2,2,2],[[3,1,81],[1,5,82]]), (0,[2,2,2],[[2,6,83],[5,3,84]])]
  blind i := [1000 + i]

def σ := Toy.scheme.salt (unword Toy.c1) (w.operands.map Toy.scheme.commit)
def results := (w.inputs Toy.scheme).map fun x => (Toy.useful.g x σ).map Prod.fst
def run := verdict Toy.scheme 32 32 (honest Toy.scheme w) (w.declaration Toy.scheme) Toy.c1

#eval results
#guard results == [some [3,1,1,5], some [2,6,5,3]]
#guard run Toy.c2 == some [true]
#guard run (word 31 6) == none

-- A valid opening can be over its bound. Keep that flag even when the graph accepts.
def overLimit : Scheme := {Toy.scheme with within := fun _ _ _ => false}
#guard verdict overLimit 32 32 (honest overLimit w) (w.declaration overLimit) Toy.c1 Toy.c2 == some [true]
#guard (do
  let ticket ← w.form overLimit Toy.c1
  let openings ← w.openings overLimit Toy.c1 Toy.c2
  verdicts overLimit (w.declaration overLimit) Toy.c1 ticket Toy.c2 openings) == some [false,false,false]
end Matmul
end Constructions.Examples
