module

public import constructions.Network.Protocol
public import constructions.Common.Words
public import constructions.Common.Commit
public import security.Proofs.Protocols.Strategy
meta import constructions.Network.Protocol
meta import constructions.Common.Words
meta import constructions.Common.Commit
meta import security.Proofs.Protocols.Strategy

/-! The honest attester and the honest prover as functions of what they have seen, at a toy scheme,
    and runs of the graph by evaluation. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.Network
open Rounds Rounds.Execution Common
open Common.Toy (mix signature)

/-- The honest attester's report of a window whose ingress and egress rows it saw: it commits each
    direction's rows and signs their head, and certifies the three records. -/
def attest (S : Scheme) (p : Params S) (sign : S.Key → Stamp S.Word → S.Word → S.Sig) (record wiring : S.Word)
    (w : Nat) (ingress egress : List (List Bool)) : Option (ExecutionPhase S) :=
  (entryAt p w).map fun e =>
    let cert := fun d => (⟨record, sign e.key (e.stamp d w) record⟩ : Certificate S)
    let rows := fun d rs => (⟨S.commit rs, wiring,
      sign e.key (e.stamp d w) (S.head (e.stamp d w) p.schedule wiring (S.commit rs))⟩ : Rows S)
    ⟨[cert .ingress, cert .egress, cert .fails], [rows .ingress ingress, rows .egress egress]⟩

namespace Toy

/-- A stamp as one number. -/
def code (st : Stamp Nat) : Nat :=
  st.session * 100 + (match st.end with | .ingress => 0 | .egress => 1 | .fails => 2) * 10 + st.window

def sign (k : Nat) (st : Stamp Nat) (dg : Nat) : Nat := signature.sign k [code st, dg]

/-- Toy primitives over numbers, by `Common`'s toy hash and signature. A registration is the sequence of
    the pairs of a root and a domain it names, each hashed. -/
@[reducible] def scheme : Scheme where
  Word := Nat
  Key := Nat
  Sig := Nat
  Reg := List Nat
  verify k st dg sig := signature.verify k [code st, dg] sig
  head st schedule wiring root := mix [code st, schedule, wiring, root]
  domain st schedule := mix [code st, schedule]
  commit rows := mix (rows.map fun r => unword (r ++ [true]))
  id reg := mix reg
  names reg root dom := reg.contains (mix [root, dom])

def executionPhases : Nat → List Nat → Option (List (ExecutionPhase scheme))
  | _, [] => some []
  | f+1, d₁ :: s₁ :: d₂ :: s₂ :: d₃ :: s₃ :: r₁ :: w₁ :: t₁ :: r₂ :: w₂ :: t₂ :: rest =>
    (executionPhases f rest).map (⟨[⟨d₁, s₁⟩, ⟨d₂, s₂⟩, ⟨d₃, s₃⟩], [⟨r₁, w₁, t₁⟩, ⟨r₂, w₂, t₂⟩]⟩ :: ·)
  | _, _ => none

def answersOf : Nat → List Nat → Option (List (Answer scheme))
  | _, [] => some []
  | f+1, i :: ok :: u :: rest => (answersOf f rest).map (⟨i, ok == 1, u⟩ :: ·)
  | _, _ => none

def pairs : List Nat → List (List Nat)
  | a :: b :: rest => [a, b] :: pairs rest
  | _ => []

/-- The toy wire, in words of 32 bits. A declaration is the number of windows, two numbers a window, then one a compute
    audit; the answers are the number of windows, then three numbers an answer. -/
def reader : Reader scheme where
  declaration m := match dec 32 m with
    | n :: ws => some ⟨pairs (ws.take (2 * n)), (ws.drop (2 * n)).map ([·])⟩
    | [] => none
  report m := executionPhases (dec 32 m).length (dec 32 m)
  answers m := match dec 32 m with
    | n :: ws => (answersOf ws.length ws).map fun as => ⟨as.take n, as.drop n⟩
    | [] => none

def encExecutionPhase (x : ExecutionPhase scheme) : List Nat :=
  x.certificates.flatMap (fun c => [c.digest, c.signature]) ++ x.rows.flatMap fun r => [r.root, r.wiring, r.signature]

/-- One session of key 5 from window 3 on; the period is window 4; a scan of 9 units. -/
def params : Params scheme := ⟨[⟨5, 2, 3⟩], 4, 1, 77, 9⟩

inductive Ask : Inputs where
  | seen : Ask "attester" (List (List Bool) × List (List Bool))
  | work : Ask "prover" Unit
  | coin : Ask "verifier" Message

/-- The attester's message: its report of the period's one window. -/
def observe (rows : List (List Bool) × List (List Bool)) : Message :=
  enc 32 (((attest scheme params sign 8 0 4 rows.1 rows.2).map encExecutionPhase).getD [])

/-- The honest prover's declaration: the window's registration names the report's two roots under
    their domains, and one compute audit is registered. -/
def declare (report : Message) : Option Message := do
  let [x] ← reader.report report | none
  let [i, o] := x.rows | none
  let e ← entryAt params 4
  some (enc 32 [1, mix [i.root, scheme.domain (e.stamp .ingress 4) params.schedule],
    mix [o.root, scheme.domain (e.stamp .egress 4) params.schedule], 42])

/-- The honest prover's answers: each audit accepted for its registration. -/
def answer (ms : List Message) : Option Message := do
  let [_, d, _] := ms | none
  let d ← reader.declaration d
  some (enc 32 (1 :: (d.windows.flatMap fun reg => [scheme.id reg, 1, 9]) ++
    d.audits.flatMap fun reg => [scheme.id reg, 1, 0]))

def protocol : Protocol (Local Ask) (Fin 0) Unit :=
  graph reader params "attester" "prover" "verifier" Ask.seen observe Ask.work (fun _ => declare) (Ask.coin, 8)
    fun _ => answer

/-- The honest prover: its first turn declares, its second answers. -/
def honest : Strategy := fun d => match d with
  | [[report]] => declare report
  | [_, ms] => answer ms
  | _ => none

/-- What the attester saw, and the verifier's coins. -/
def inputs (rows : List (List Bool) × List (List Bool)) (_ : Nat) : Provider Ask Id := fun
  | .seen => some rows
  | .work => some ()
  | .coin => some (List.replicate 8 true)

def traffic : List (List Bool) × List (List Bool) := ([[true, false], [], [true]], [[false], [true, true]])

/-- The verdict of a prover's run. -/
def verdict (σ : Strategy) : Option Message :=
  ((σ.play "prover" (inputs traffic) protocol nofun).run []).1 ()

-- An honest run is accepted.
#guard verdict honest = some [true]

-- A prover whose registration names another root is rejected.
#guard verdict (fun d => match d with
  | [[report]] => (declare report).map fun m => enc 32 ((dec 32 m).set 1 0)
  | _ => honest d) = some [false]

-- A prover whose answer is for another registration is rejected.
#guard verdict (fun d => match d with
  | [_, ms] => (answer ms).map fun m => enc 32 ((dec 32 m).set 1 0)
  | _ => honest d) = some [false]

-- A prover that sends no declaration is not accepted.
#guard verdict (fun _ => none) = none

end Toy
end Constructions.Network
