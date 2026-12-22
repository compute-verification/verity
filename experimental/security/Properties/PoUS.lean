import security.Definitions.Goals
import security.Definitions.Finite
import security.Definitions.Protocols.PoUS
import security.Properties.Interaction
import verity.protocols.accounting.memory.PoUS

/-! PoUS's top layer over Core's rounds. The construction is Core's `pous`:
    k reads, each an address the memory attester draws, the prover's
    answer and the attester's reading of the true block and of the time
    the answer took; then one report bit to the verifier. A prover is a
    program of a model fixed before it, so the bits it keeps between
    reads, its queries to ω and the time each answer takes come from the
    model, and the attester's clock reads the model's time. W and pp are
    free to the prover, as in the deployed audit game; the query bound and
    the deadline exclude re-encoding a block from them. The construction's
    numbers (the state bound, the query bound, the error) are parameters
    of the statements. -/
set_option autoImplicit false
namespace Verity.Properties.PoUS
open Rounds
open Verity.PoUS (Primitive Encoding)

abbrev prover : Party := "prover"
abbrev attester : Party := "memory"
abbrev verifier : Party := "verifier"

/-- What each party asks for. The prover: its store. The memory attester:
    the address of read i, and for read i the true block, which its tag
    stands for, with the time the answer took. -/
inductive Request {M : Primitive} (e : Encoding M) (k : Nat) : Inputs where
  | store : Request e k prover e.Code
  | address (i : Fin k) : Request e k attester Rounds.Message
  | reading (i : Fin k) : Request e k attester (Bits e.ℓ × Nat)

/-- What a program uses on one trial, as its model reports, per read: the
    bits it keeps when the read arrives (after setup, for the first), its
    queries to ω while answering, and the time the answer takes. -/
structure Usage (k : Nat) where
  kept : Fin k → Nat
  queries : Fin k → Nat
  elapsed : Fin k → Nat

/-- One audit: an encoding, k reads on a-bit addresses, the deadline the
    attester's clock enforces, and for each W the experiment: every trial
    (ω, the encoder's coins, the k indices) exactly once, with the store and
    the addresses it answers. -/
structure Audit where
  M : Primitive
  e : Encoding M
  k : Nat
  a : Nat
  deadline : Nat
  experiment : Bits e.n → Experiment (Request e k) (e.Outcome k)

namespace Audit
variable (c : Audit)

/-- PoUS's models. A program sees the setup (ω and the encoder's coins)
    whole; what it uses of it is the model's report. -/
abbrev Model := Rounds.Model (c.M.Ω × c.e.Coins) (c.e.Outcome c.k) (Usage c.k)

def setup (t : c.e.Outcome c.k) : c.M.Ω × c.e.Coins := (t.1, t.2.1)

def address (j : Fin c.e.B) : Rounds.Message := List.ofFn fun i : Fin c.a => j.val.testBit i.val

def index (q : Rounds.Message) : Nat := q.zipIdx.foldl (fun n (b, i) => if b then n + 2 ^ i else n) 0

/-- The honest answer: the addressed block of the store. -/
def read (C : c.e.Code) (q : Rounds.Message) : Option Rounds.Message :=
  if h : index q < c.e.B then some (List.ofFn (C ⟨_, h⟩)) else none

def protocol : Protocol (Request c.e c.k) :=
  pous prover attester verifier c.k .store .address .reading c.read
    fun _ (block, elapsed) _ r => r == List.ofFn block && decide (elapsed ≤ c.deadline)

/-- The memory attester's clock. Read i's reading is the true block at the
    trial's i-th index, which its tag stands for, and the time the model
    reports for that answer in this run. -/
def clock (W : Bits c.e.n) : Measurement (Request c.e c.k) prover verifier (c.e.Outcome c.k) (Usage c.k) where
  measured := fun {_ _} r => match r with
    | Request.reading _ => true
    | _ => false
  attested := fun {_ _} r h => by cases r <;> first | exact Bool.noConfusion h | decide
  reading := fun t u {_ _} r _ => match r with
    | Request.reading i => some ((c.e.encode W t.1 t.2.1).2 (t.2.2 i), u.elapsed i)
    | _ => none

variable {c} (Mo : c.Model)

/-- ⟨P,V⟩ = 1 when the program plays the prover on one trial, and the
    attester's readings are the times the model reports for that program
    on that trial. -/
def accepted (W : Bits c.e.n) (prog : Mo.Program) (t : c.e.Outcome c.k) : Prop :=
  Mo.Accepted (c.experiment W) (c.clock W) c.setup (fun _ => c.protocol) prog t

/-- On every trial each answer makes at most Q queries to ω. -/
def Bounded (prog : Mo.Program) (Q : Nat) : Prop :=
  ∀ t i, (Mo.usage prog t).queries i ≤ Q

/-- **Soundness.** For every W and program within Q queries per answer,
    being accepted while keeping at most S₀ bits at every read has
    probability at most ε. Deployed: S₀ = ⌊ρ·|C|⌋ + λ·B and ε = δ + 2^-128. -/
def Sound (S₀ Q : Nat) (ε : Rat) : Prop :=
  ∀ W prog, Bounded Mo prog Q →
    Security.Sound (accepted Mo W prog) (Mo.usage prog) (fun u => ∀ i, u.kept i ≤ S₀)
      ((c.experiment W).atMost ε)

/-- **Completeness and usefulness.** The store decodes to W and is compact.
    One program per W implements the prover's rounds within Q queries per
    answer, and is accepted on every trial while keeping more than S₀ bits
    at every read. -/
def Useful (honest : Bits c.e.n → Mo.Program) (S₀ Q : Nat) (X : Rat) : Prop :=
  c.e.Decodes ∧ c.e.Compact X ∧ ∀ W, Bounded Mo (honest W) Q ∧
    Mo.Implements (c.experiment W) (c.clock W) c.setup (fun _ => c.protocol) (honest W) ∧
    Security.Useful (accepted Mo W (honest W)) (Mo.usage (honest W)) (fun u => ∀ i, S₀ < u.kept i)
      ((c.experiment W).atMost 0)

/-- **Privacy toward the verifier only.** Against the honest program, the
    verifier's view (the attester's report and its own verdict) is a
    function of its verdict. PoUS claims no privacy toward the memory
    attester, which sees the addressed blocks of the code and the time of
    each answer (trusted-device). -/
def Private (honest : Bits c.e.n → Mo.Program)
    (efficient : (Option Rounds.Message → Option (List (Option Rounds.Message))) → Prop) : Prop :=
  ∀ W, Security.Private (Auditor := Unit) (Dist := Id)
    (fun _ t => (c.protocol.trial ((c.clock W).supply (c.experiment W) t (Mo.usage (honest W) t))).map
      (c.protocol.view verifier))
    (fun _ t => (c.protocol.trial ((c.clock W).supply (c.experiment W) t (Mo.usage (honest W) t))).bind fun h =>
      c.protocol.outputs.getLast?.bind fun i => h[i]?.join)
    efficient Eq

end Audit
end Verity.Properties.PoUS
