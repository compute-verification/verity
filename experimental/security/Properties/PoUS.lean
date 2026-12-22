import security.Definitions.Goals
import security.Definitions.Protocols.PoUS
import verity.protocols.accounting.memory.PoUS
import verity.runtime.Runtime

/-! PoUS as a construction over `Exchange.pous`, and the properties it is to
    satisfy. Exchange's runtime is the only execution model: a prover is any
    local algorithm at its endpoint, and the memory attester and verifier are
    the schedule's own projections. The memory attester is the auditor's
    device (trusted-device); the verifier sees only its one-bit report.
    PoUS's own numbers (the state bound and the error) are fields of the
    construction; Goals' properties take them as arbitrary bounds. -/
set_option autoImplicit false
namespace Verity.PoUS
open Exchange (prover verifier memoryAttester roles assign Local)

variable {M : Primitive} (e : Encoding M)

/-- The prover's input. W and pp are free; the state is what it kept after
    setup, of any length; ω is reachable only by queries. -/
structure Holding where
  values : Bits e.n
  publicPart : Bits e.t
  state : List Bool
  oracle : M.Query → M.Answer

/-- The memory attester's input: the true blocks, which its per-block tags
    stand for, and the k indices it draws. -/
structure Audit (k : Nat) where
  code : e.Code
  indices : Fin k → Fin e.B

abbrev Inputs (k : Nat) : Exchange.Inputs := roles (Holding e) Unit (Audit e k) Unit

/-- Index j as an a-bit address. -/
def address (a : Nat) (j : Fin e.B) : Bits a := fun i => j.val.testBit i.val

/-- k sequential timed reads. Read i asks for the attester's i-th index and
    passes when the answer is that block. `read` is the honest prover's
    answer from its holding; no other party's endpoint reads it. -/
def protocol (k a : Nat) (read : Holding e → Bits a → Bits e.ℓ) : Exchange.Script (Inputs e k) Unit :=
  Exchange.pous k (fun i => pure fun x : Audit e k => some (address e a (x.indices i)))
    (fun q x => Thunk.pure (read x q))
    (fun i => pure fun _ r x => (List.finRange e.ℓ).all fun b => r b == x.code (x.indices i) b)

/-- What one setup gives each party: the prover keeps A₁'s output, and the
    attester the code and its draws. -/
def setup {k : Nat} (W : Bits e.n) (A₁ : e.Preprocessor) (o : e.Outcome k) :
    Holding e × Audit e k :=
  let (pp, C) := e.encode W o.1 o.2.1
  (⟨W, pp, A₁ W pp C o.1, M.answer o.1⟩, ⟨C, o.2.2⟩)

/-- The verifier's local record, if Core accepts the schedule. -/
abbrev Transcript := Option Exchange.State

def passes (t : Transcript) : Prop := ∃ s, t = some s ∧ s.verdict = some true

/-- Run any prover endpoint P on its holding against the schedule's own
    memory attester and verifier. Keep the verifier's record. -/
def run {k : Nat} (p : Exchange.Protocol (Inputs e k) verifier) (P : Local (Holding e))
    (inputs : Holding e × Audit e k) : Transcript :=
  let result : Except String Exchange.Run := do
    p.validate [prover, memoryAttester, verifier]
    Exchange.interact p.rounds verifier
      [⟨prover, P⟩, ⟨memoryAttester, p.project memoryAttester⟩, ⟨verifier, p.project verifier⟩]
      (fun q _ => assign inputs.1 () inputs.2 () q) (fun _ _ => none)
  result.toOption.map (·.localState verifier)

/-- One PoUS construction: an encoding, k reads on a-bit addresses, how the
    honest prover keeps and reads the code, the deadline, the experiment, and
    the numbers it claims: no prover holding at most `bound` bits passes with
    probability above num/den. -/
structure Construction where
  M : Primitive
  e : Encoding M
  k : Nat
  a : Nat
  keep : e.Code → List Bool
  read : Holding e → Bits a → Bits e.ℓ
  /-- The deadline: endpoints that answer every read in time. The cost
      model that defines it (queries to ω per read) is the construction's. -/
  timely : Local (Holding e) → Prop
  /-- Setups and draws, with repetition as weight. -/
  runs : List (e.Outcome k)
  bound : Nat
  num : Nat
  den : Nat

namespace Construction
variable (c : Construction)

def schedule : Exchange.Protocol (Inputs c.e c.k) verifier := Exchange.build (protocol c.e c.k c.a c.read)

/-- The honest prover: the schedule's projection, keeping the code. -/
def honest : Local (Holding c.e) := c.schedule.project prover

def keeper : c.e.Preprocessor := fun _ _ C _ => c.keep C

/-- The state is useful: it is a kept code that decodes to the held W. -/
def useful (h : Holding c.e) : Prop :=
  ∃ C, h.state = c.keep C ∧ c.e.decode h.publicPart C h.oracle = h.values

/-- Soundness. For every W, preprocessing and timely prover, passing while
    holding at most `bound` bits has probability at most num/den. -/
def Sound : Prop :=
  ∀ (W : Bits c.e.n) (A₁ : c.e.Preprocessor) (P : Local (Holding c.e)), c.timely P →
    Security.Sound (fun o => passes (run c.e c.schedule P (setup c.e W A₁ o)))
      (fun o => (setup c.e W A₁ o).1.state.length) (· ≤ c.bound) (atMost c.runs c.num c.den)

/-- Completeness and usefulness. The honest prover is timely, and on every
    W and run it passes while holding a code that decodes to W. -/
def Useful : Prop :=
  c.timely c.honest ∧ ∀ W : Bits c.e.n,
    Security.Useful (fun o => passes (run c.e c.schedule c.honest (setup c.e W c.keeper o)))
      (fun o => (setup c.e W c.keeper o).1) c.useful (fun event => hits c.runs event = 0)

/-- Privacy toward the verifier. Its record is a function of the verdict
    alone. Every verifier is the honest one: it sends nothing in PoUS. -/
def Private (efficient : (Option Bool → Transcript) → Prop) : Prop :=
  Security.Private (Auditor := Unit) (Dist := Id)
    (fun _ (x : Bits c.e.n × c.e.Outcome c.k) =>
      run c.e c.schedule c.honest (setup c.e x.1 c.keeper x.2))
    (fun _ x => (run c.e c.schedule c.honest (setup c.e x.1 c.keeper x.2)).bind (·.verdict))
    efficient Eq

/-- PoUS's guarantee at the construction's numbers: the store is useful and
    compact, and the audit is sound, complete and private. -/
def Secure (expansionNum expansionDen : Nat) (efficient : (Option Bool → Transcript) → Prop) : Prop :=
  c.e.Decodes ∧ c.e.Compact expansionNum expansionDen ∧ (∀ C, c.bound < (c.keep C).length) ∧
    c.Sound ∧ c.Useful ∧ c.Private efficient

end Construction
end Verity.PoUS
