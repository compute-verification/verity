module

import all Init.Data.Array.Basic
public import verity.protocols.proof.SPOT

/-! SPOT over a sequence of stages, as one recursive function in Core's protocol language.

    A stage is the verifier's challenge and then the prover's reply to it. With no stage left the base
    argument runs on the statements the messages so far select. The base argument and the selection are
    parameters: SPOT reads neither. The stages are a build-time sequence, so Core's language needs no
    new primitive. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.Spot
open Verity Rounds

variable {I : Inputs} {p v : Party} {X : Type}

/-- The prover's reply in a stage: its width in bits, and the message as a function of the prover's
    private input and every earlier message, the declaration first. -/
structure Reply (X : Type) where
  width : Nat
  message : X → List Message → Option Message

/-- One stage: the verifier's challenge, then the prover's reply. The stage that closes the selection
    has no reply of its own: what follows it is the base argument. -/
structure Stage (I : Inputs) (v : Party) (X : Type) where
  challenge : I v Message × Nat
  reply : Option (Reply X)

/-- The number of messages once the stages have run after i earlier messages. -/
def scope {I : Inputs} {v : Party} {X : Type} : List (Stage I v X) → Nat → Nat
  | [], i => i
  | ⟨_, none⟩ :: rest, i => scope rest (i + 1)
  | ⟨_, some _⟩ :: rest, i => scope rest (i + 1 + 1)

/-- Every wire in scope, in order. -/
def wires (i : Nat) : Vector (Fin i) i := Vector.ofFn id

/-- The stages in order. Each challenge waits for the latest message, the commitment it samples, and
    each reply reads every message before it. -/
def stages (witness : I p X) : (ss : List (Stage I v X)) → (i : Nat) → Fin i →
    Protocol I (Fin i) (Fin (scope ss i)) (.publicCoin p v)
  | [], _, _ => .ret id
  | ⟨c, none⟩ :: rest, i, latest =>
    .step (.challenge c) #v[latest] <| stages witness rest (i + 1) (Fin.last i)
  | ⟨c, some r⟩ :: rest, i, latest =>
    .step (.challenge c) #v[latest] <|
      .step (.reply r.width witness fun x xs => r.message x (List.ofFn xs)) (wires (i + 1)) <|
        stages witness rest (i + 1 + 1) (Fin.last (i + 1))

/-- SPOT over a sequence of stages and any base argument. The graph's input is the declaration. The
    requests are a function of the messages in order: the declaration, then each stage's challenge
    and reply. -/
def spot (witness : I p X) (ss : List (Stage I v X))
    (select : List Message → Option (List Message))
    (capacity : Nat) (argument : Fin capacity → Protocol I (Fin 1) (Fin 1) (.publicCoin p v)) :
    Protocol I (Fin 1) Unit (.publicCoin p v) :=
  (checkStatements (fun xs => select (List.ofFn xs)) capacity argument).comp (stages witness ss 1 0)

section Core
variable {A R B : Type}

/-- The stages of Core's `Rounds.spot`: the first challenge and the commitment to the children of the
    blocks it selects, then the challenge that closes the selection. -/
def coreStages (first second : I v Message × Nat) (width : Nat)
    (commit : X → A → List B → Option Message)
    (design : Message → Option ((n : B → Nat) × SPOT.SamplingDesign A R n))
    (readFirst : Message → Option A) : List (Stage I v X) :=
  [⟨first, some ⟨width, fun x xs => match xs with
      | [d, a] => do
        let ⟨_,s⟩ ← design d
        let a ← readFirst a
        commit x a (s.stageOne a)
      | _ => none⟩⟩,
   ⟨second, none⟩]

/-- The requests of Core's `Rounds.spot` as a function of the messages in order. -/
def coreSelect (design : Message → Option ((n : B → Nat) × SPOT.SamplingDesign A R n))
    (readFirst : Message → Option A) (readSecond : Message → Option R)
    (encode : Message → Message → A → B → Nat → Option Message)
    (batchWidth : Option Nat) : List Message → Option (List Message)
  | [d, first, reply, second] =>
    spotRequests design readFirst readSecond encode batchWidth d first reply second
  | _ => none

/-- Core's `Rounds.spot` is `spot` at its two stages. -/
theorem spot_core (witness : I p X) (first second : I v Message × Nat)
    (width : Nat) (commit : X → A → List B → Option Message)
    (design : Message → Option ((n : B → Nat) × SPOT.SamplingDesign A R n))
    (readFirst : Message → Option A) (readSecond : Message → Option R)
    (encode : Message → Message → A → B → Nat → Option Message)
    (capacity : Nat) (argument : Fin capacity → Protocol I (Fin 1) (Fin 1) (.publicCoin p v))
    (batchWidth : Option Nat) :
    Rounds.spot witness first second width commit design readFirst readSecond encode capacity
        argument batchWidth =
      spot witness (coreStages first second width commit design readFirst)
        (coreSelect design readFirst readSecond encode batchWidth) capacity argument := (rfl)

end Core
end Constructions.Spot
