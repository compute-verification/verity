module

public import constructions.PoUS.Protocol
public import constructions.Common.Commit
meta import constructions.PoUS.Protocol
meta import constructions.Common.Commit

/-! The encoder, the honest prover on Core's execution, and runs by evaluation at toy parameters. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.PoUS
open Common Rounds Rounds.Execution

/-- The encoding a scheme decodes: the memory word that holds a payload word at an address under a
    salt. A word that decodes is the encoding of what it holds, so a payload and a salt have ONE
    encoded memory. -/
structure Encoder {α : Type} (S : Scheme α) where
  encode : α → Nat → α → α
  encode_decode : ∀ salt i c x, S.decode salt i c = some x → encode salt i x = c

/-- The encoded memory of a payload under a salt. -/
def Encoder.memory {α : Type} {S : Scheme α} (E : Encoder S) (salt : α) (W : List α) : List α :=
  W.mapIdx fun i x => E.encode salt i x

/-- **The encoded memory decodes to its payload**, where every encoding decodes (`decodes`, the law of the codec
    that `Encoder` leaves out). ONE payload and salt. Its converse is `one_memory`. -/
theorem Encoder.correct {α : Type} {S : Scheme α} (E : Encoder S)
    (decodes : ∀ salt i x, S.decode salt i (E.encode salt i x) = some x) (salt : α) (W : List α) :
    payload S salt (E.memory salt W) = some W := by
  have e : (E.memory salt W).mapIdx (fun i x => S.decode salt i x) = W.map some := by
    apply List.ext_getElem?
    intro i
    cases h : W[i]? <;> simp [Encoder.memory,h,decodes]
  rw [payload,e,mapM_map_some]

/-- The attester's inputs by its turn's number: an address, then the clock, each probe. The honest
    store is absent: the prover is a `Strategy`. -/
def inputs (S : Scheme Nat) (address : Nat → Nat) (clock : Nat → Nat × Nat) (i : Nat) : Provider Ask Id := fun
  | .address _ => some (word S.width (address (i / 2)))
  | .clock _ => some (clock (i / 2))
  | .store _ => none

/-- The honest prover, answering from the messages of its latest turn. -/
def honest (S : Scheme Nat) (salt : Nat) (M : List Nat) : Strategy :=
  .turns fun _ xs => (honestReply salt M (xs.map (dec S.width))).map (enc S.width)

/-- The verdict of a prover's run on the declaration `c`. -/
def verdict (S : Scheme Nat) (σ : Strategy) (c : Nat) (input : Nat → Provider Ask Id) : Option Message :=
  outcome σ "prover" input (enc S.width [c]) (graph S "prover" "attester" "verifier")

namespace Toy

/-- Toy parameters: eight words, three probes, a limit of 5 ticks. A memory word is its payload word
    plus a pad of the salt and the address. -/
def pad (salt i : Nat) : Nat := 1000 * (salt + 1) + 37 * i

def scheme : Scheme Nat :=
  ⟨8,3,5,fun salt i c => if pad salt i ≤ c then some (c - pad salt i) else none,
    fun x => (x * x + 11) % 1000003,fun c W => Common.Toy.mix W == c,32⟩

def encoder : Encoder scheme :=
  ⟨fun salt i x => x + pad salt i,fun salt i c x h => by
    simp only [scheme] at h
    split at h
    · cases h; omega
    · cases h⟩

def W : List Nat := [3,1,4,1,5,9,2,6]
def M : List Nat := encoder.memory 2 W

/-- The toy memory decodes to its payload. -/
theorem correct : payload scheme 2 M = some W :=
  encoder.correct (fun salt i x => by simp [scheme,encoder]) 2 W

def address (j : Nat) : Nat := (5 * j + 3) % 8
def onTime (j : Nat) : Nat × Nat := (100 * j,100 * j + 4)

-- An honest run is accepted.
#guard verdict scheme (honest scheme 2 M) (Common.Toy.mix W) (inputs scheme address onTime) = some [true]

-- A reply the attester reads after the limit is rejected.
#guard verdict scheme (honest scheme 2 M) (Common.Toy.mix W)
  (inputs scheme address fun j => if j = 1 then (100,106) else onTime j) = some [false]

-- A wrong word at one address is rejected.
#guard verdict scheme (fun d => (honest scheme 2 M d).map fun m =>
  if d.length = 3 then enc 32 [77] else m) (Common.Toy.mix W) (inputs scheme address onTime) = some [false]

-- A memory that does not decode to the declared payload is refused at setup: the run has no verdict.
#guard verdict scheme (honest scheme 2 (M.set 4 0)) (Common.Toy.mix W) (inputs scheme address onTime) = none

-- Core's graph of the probes gives the same verdicts on the memory's digests.
def coreRun (σ : Strategy) (clock : Nat → Nat × Nat) : Option Message :=
  outcome σ "prover" (inputs scheme address clock) (enc 32 (M.map scheme.digest))
    (coreProbes scheme "prover" "attester" "verifier")
def reader (M : List Nat) : Strategy := .turns fun _ => fun
  | [m] => match dec 32 m with
    | [i] => M[i]?.map fun x => enc 32 [x]
    | _ => none
  | _ => none
#guard coreRun (reader M) onTime = some [true]
#guard coreRun (reader M) (fun j => if j = 1 then (100,106) else onTime j) = some [false]
#guard coreRun (reader (M.set 0 77)) onTime = some [false]

end Toy
end Constructions.PoUS
